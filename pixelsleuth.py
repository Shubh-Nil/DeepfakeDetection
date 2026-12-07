"""Single-image adapter for the released Pixel Sleuth (EDD) checkpoints.

The detector needs a separately published classifier-head state dict in addition
to its LoRA adapter. Never run with a randomly initialized head.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path


BASE_MODEL = "facebook/dinov3-vit7b16-pretrain-lvd1689m"
ADAPTER_REPO = "xzzzzzzzzzzzzzz/edd_data_detection"
COMPLEX_MODEL = "xzzzzzzzzzzzzzz/edd_complex_model"
SIMPLE_MODEL = "xzzzzzzzzzzzzzz/edd_concise_model"


def _release_gpu(torch):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _classify(image, classifier_weights: Path) -> float:
    """Return the published detector's sigmoid fake score for one image."""
    if not classifier_weights.is_file():
        raise FileNotFoundError(
            f"Pixel Sleuth classifier head is missing: {classifier_weights}. "
            "The linked release contains LoRA adapters but no _classifiers.pth "
            "file. Supply the matching four-head state dict; inference with an "
            "untrained head is invalid."
        )

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from torch import nn
    from transformers import AutoImageProcessor, AutoModel

    if not torch.cuda.is_available():
        raise RuntimeError("Pixel Sleuth's DINOv3-7B detector requires a CUDA GPU.")

    # The original adapter config names an inaccessible training-machine path.
    # Load its public DINOv3 base explicitly, then attach the released adapter.
    adapter_root = Path(snapshot_download(
        repo_id=ADAPTER_REPO, allow_patterns=["ckpts/official/adapter*"]
    )) / "ckpts/official"
    processor = AutoImageProcessor.from_pretrained(BASE_MODEL)
    backbone = AutoModel.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, device_map="auto"
    )
    backbone = PeftModel.from_pretrained(backbone, str(adapter_root)).eval()

    # Matches detection/networks/dinov3_7b.py in the authors' repository:
    # four heads are saved, and only the last is used at inference.
    heads = nn.ModuleList([
        nn.Sequential(
            nn.Dropout(0.2), nn.Linear(24576, 1024), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(1024, 1),
        ) for _ in range(4)
    ])
    state = torch.load(classifier_weights, map_location="cpu", weights_only=True)
    heads.load_state_dict(state, strict=True)
    head = heads[-1].to("cuda", dtype=torch.float32).eval()

    inputs = processor(images=image.convert("RGB"), return_tensors="pt")
    pixels = inputs["pixel_values"].to("cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        hidden = backbone(pixels, output_hidden_states=True).hidden_states[-1]
        cls = hidden[:, :1]
        registers = hidden[:, 1:5]
        patch_mean = hidden[:, 5:].mean(dim=1, keepdim=True)
        features = torch.cat((cls, registers, patch_mean), dim=1).flatten(1)
        score = torch.sigmoid(head(features.float())).item()
    del head, heads, backbone, processor
    _release_gpu(torch)
    return float(score)


def _explain(image, label: str, model_id: str, simple: bool) -> str:
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("Pixel Sleuth's Qwen3-VL explanation models require a CUDA GPU.")
    processor = AutoProcessor.from_pretrained(
        model_id, min_pixels=224 * 224, max_pixels=1024 * 1024
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
    ).eval()
    answer = _generate_explanation(image, label, processor, model, simple)
    del model, processor
    _release_gpu(torch)
    return answer


def _generate_explanation(image, label, processor, model, simple):
    import torch

    instruction = (
        "Write a simple reason explaining why it is real or fake. "
        "Use visible details in plain language and do not invent details."
        if simple else
        "Provide a detailed explanation, including the visible entities and "
        "claims that support the real/fake judgment. Do not invent evidence."
    )
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image.convert("RGB")},
        {"type": "text", "text": f"The label for this image is {label.lower()}. {instruction}"},
    ]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt"
    ).to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=160 if simple else 384, do_sample=False
        )
    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    answer = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
    if not answer:
        raise RuntimeError("Explanation model returned an empty response")
    return answer


def _explain_pair_shared(image, label):
    """Use the public Pixel Sleuth complex model for two audience styles."""
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("Pixel Sleuth explanations require a CUDA GPU.")
    processor = AutoProcessor.from_pretrained(
        COMPLEX_MODEL, min_pixels=224 * 224, max_pixels=1024 * 1024
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        COMPLEX_MODEL, dtype=torch.bfloat16, device_map="auto",
        attn_implementation="sdpa"
    ).eval()
    try:
        detailed = _generate_explanation(image, label, processor, model, False)
        simple = _generate_explanation(image, label, processor, model, True)
    finally:
        del model, processor
        _release_gpu(torch)
    return detailed, simple


def predict(image, classifier_weights: Path | None = None,
            detector: str = "pixelsleuth",
            official_simple: bool = False) -> dict:
    """Run detection and both explanation stages for one image."""
    if image is None:
        raise ValueError("Provide an image first.")
    if min(image.size) < 32:
        raise ValueError("Image must be at least 32 pixels on each side.")
    if detector == "pixelsleuth":
        if classifier_weights is None:
            raise ValueError("--classifier-weights is required for Pixel Sleuth detection")
        score = _classify(image, Path(classifier_weights))
        label = "Fake" if score > 0.5 else "Real"
        score_fields = {
            "fake_score": round(score, 4),
            "score_note": "Detector sigmoid score; not calibrated as a probability",
        }
        detector_name = "Pixel Sleuth DINOv3-7B + released LoRA + classifier head"
    elif detector == "omnidfa":
        from inference import predict as omni_predict
        detection = omni_predict(image)
        label = detection["prediction"]
        score_fields = {
            "real_similarity": detection["real_similarity"],
            "real_threshold": detection["real_threshold"],
            "score_note": "OmniDFA cosine score; not calibrated as a probability",
        }
        detector_name = "OmniDFA (hybrid mode; Pixel Sleuth explanations)"
    else:
        raise ValueError(f"Unknown detector: {detector}")
    if official_simple:
        complex_text = _explain(image, label, COMPLEX_MODEL, simple=False)
        simple_text = _explain(image, label, SIMPLE_MODEL, simple=True)
        simple_source = SIMPLE_MODEL
    else:
        complex_text, simple_text = _explain_pair_shared(image, label)
        simple_source = f"{COMPLEX_MODEL} (plain-language prompt)"
    return {
        "prediction": label,
        **score_fields,
        "simple_explanation": simple_text,
        "complex_explanation": complex_text,
        "detector": detector_name,
        "explainer": COMPLEX_MODEL,
        "simplifier": simple_source,
    }


def main():
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--detector", choices=["pixelsleuth", "omnidfa"],
                        default="pixelsleuth")
    parser.add_argument("--classifier-weights", type=Path,
                        help="Matching Pixel Sleuth four-head _classifiers.pth file")
    parser.add_argument("--official-simple", action="store_true",
                        help="Use the separately gated Pixel Sleuth concise model")
    args = parser.parse_args()
    with Image.open(args.image) as image:
        result = predict(image, args.classifier_weights, args.detector,
                         args.official_simple)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
