"""Single-image inference for the official OmniDFA zero-shot checkpoint."""

from __future__ import annotations

import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import dill
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from timm import create_model
from timm.layers import Mlp
from torch import nn
from torchvision import transforms


ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "models/omnidfa/manifest.json").read_text())
CHECKPOINT_NAME = "OmniDFA_zero_shot_epoch[40].pth"


class TwinNeXt(nn.Module):
    """Architecture from the authors' model/model.py, without weight downloads."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone1 = create_model("convnext_small", pretrained=False, num_classes=0)
        self.backbone2 = create_model("convnext_small", pretrained=False, num_classes=0)
        self.mlp = Mlp(
            in_features=self.backbone1.num_features + self.backbone2.num_features,
            hidden_features=512,
            out_features=128,
        )

    def forward(self, crop: torch.Tensor, global_image: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat((self.backbone1(crop), self.backbone2(global_image)), dim=1))


def _checkpoint_path() -> Path:
    local = ROOT / "models/omnidfa" / CHECKPOINT_NAME
    if local.is_file():
        return local
    return Path(
        hf_hub_download(
            repo_id=MANIFEST["model_repo"],
            filename=CHECKPOINT_NAME,
            revision=MANIFEST["revision"],
        )
    )


def _verify_checkpoint(path: Path) -> None:
    expected = MANIFEST["checkpoints"][CHECKPOINT_NAME]
    if path.stat().st_size != expected["bytes"]:
        raise RuntimeError(f"Unexpected checkpoint size: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected["sha256"]:
        raise RuntimeError(f"Checkpoint SHA-256 mismatch: {path}")


@lru_cache(maxsize=1)
def load_detector() -> tuple[TwinNeXt, torch.Tensor, float, torch.device]:
    path = _checkpoint_path()
    _verify_checkpoint(path)
    # The authors saved this trusted, hash-checked checkpoint with dill.
    checkpoint = torch.load(path, map_location="cpu", pickle_module=dill, weights_only=False)
    model = TwinNeXt()
    model.load_state_dict(checkpoint["model"], strict=True)
    center = checkpoint["cl_model"]["center_real"].detach().float()
    threshold = float(checkpoint["cl_model"]["cosine_threshold"].item())
    del checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    return model, F.normalize(center.to(device), dim=0), threshold, device


def _prepare_image(image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    image = ImageOps.exif_transpose(image).convert("RGB")
    # The authors' validation pipeline upsamples the short side to at least 256,
    # then creates a 224 crop and a 224 resized view. Center crops make the demo
    # repeatable; their evaluation uses random crops/resampling.
    if min(image.size) < 256:
        scale = 256 / min(image.size)
        image = image.resize(tuple(round(side * scale) for side in image.size), Image.Resampling.BILINEAR)
    crop = transforms.CenterCrop(224)(image)
    global_image = transforms.CenterCrop(224)(
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR)(image)
    )
    to_tensor = transforms.ToTensor()
    return to_tensor(crop).unsqueeze(0), to_tensor(global_image).unsqueeze(0)


def predict(image: Image.Image) -> dict[str, float | int | str]:
    if image is None:
        raise ValueError("Upload an image first.")
    width, height = image.size
    if width < 32 or height < 32:
        raise ValueError("Please use an image at least 32 × 32 pixels.")
    model, center, threshold, device = load_detector()
    crop, global_image = _prepare_image(image)
    started = time.perf_counter()
    with torch.inference_mode():
        feature = F.normalize(model(crop.to(device), global_image.to(device)).float(), dim=-1)
        similarity = float(torch.matmul(feature, center).item())
    margin = similarity - threshold
    prediction = "Real" if margin >= 0 else "Fake"
    # Fraction of the available cosine range beyond the threshold. This is a
    # visual decision-strength indicator, NOT a calibrated class probability.
    available_range = (1 - threshold) if margin >= 0 else (threshold + 1)
    strength = min(100.0, max(0.0, 100 * abs(margin) / available_range))
    return {
        "prediction": prediction,
        "decision_strength_percent": round(strength, 1),
        "real_similarity": round(similarity, 4),
        "real_threshold": round(threshold, 4),
        "signed_margin": round(margin, 4),
        "inference_seconds": round(time.perf_counter() - started, 2),
        "image_width": width,
        "image_height": height,
        "device": str(device),
        "model": "OmniDFA zero-shot",
    }
