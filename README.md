---
title: Real or AI-generated? · OmniDFA
emoji: 🖼️
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
python_version: "3.10"
preload_from_hub:
  - xzzzzzzzzzzzzzz/edd_complex_model
---

# DeepfakeDetection demo

Upload an image to see a **Real/Fake** decision from the [OmniDFA](https://github.com/teheperinko541/OmniDFA) zero-shot checkpoint. The app shows its real-image cosine similarity, saved decision threshold, signed margin, decision strength, inference time, and image size. The decision-strength percentage is a heuristic distance from the threshold; **it is not a calibrated probability**. A single image cannot provide accuracy, precision, or recall metrics.

The app downloads only the [official zero-shot checkpoint](https://huggingface.co/MoeNew/OmniDFA) on first use and verifies its SHA-256 against `models/omnidfa/manifest.json`. Local checkpoints are used when present. The dataset examples come from [OmniFake](https://huggingface.co/datasets/MoeNew/OmniFake). The authors' [validation code](https://github.com/teheperinko541/OmniDFA/blob/main/datasets/omnifake.py) uses random crops; this demo uses center crops so a repeated upload gives the same result.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

The first start can take time while the ~1.2 GB checkpoint downloads and loads. A CPU Space can also take several seconds per image.

## Deploy

This repository contains a Gradio Space entry point. The existing GitHub Actions workflow syncs pushes to `main` to the `ShubhranilB/DeepfakeDetection` Hugging Face Space when `HF_TOKEN` is configured.

## Pixel Sleuth single-image pipeline (optional)

`pixelsleuth.py` adapts the released [EDD / Pixel Sleuth](https://github.com/oceanflowlab/EDD) detection and explanation stages to one image. It returns a Real/Fake prediction, the detector's raw sigmoid score, and separate simple and complex explanations as JSON. It does not require downloading XPlainVerse for inference.

The detector needs **both** the [released LoRA adapter](https://huggingface.co/xzzzzzzzzzzzzzz/edd_data_detection/tree/main/ckpts/official) and a matching four-head `_classifiers.pth` state dict. The linked release currently lists the adapter but not the classifier head. The script refuses to run without that head; a random head would produce invalid predictions. The [DINOv3-7B base](https://huggingface.co/facebook/dinov3-vit7b16-pretrain-lvd1689m) and [concise explanation model](https://huggingface.co/xzzzzzzzzzzzzzz/edd_concise_model) also require accepting their Hugging Face access terms. A CUDA GPU and substantial memory/storage are needed.

Once the matching head is available and model access is granted:

```bash
pip install -r requirements-pixelsleuth.txt
hf auth login
python pixelsleuth.py path/to/image.jpg --classifier-weights path/to/model_classifiers.pth
```

While the classifier head remains unavailable, the following **hybrid** runs the existing OmniDFA detector with Pixel Sleuth's public complex explanation model. By default, it asks that same model for both a detailed and a plain-language answer. The output explicitly names OmniDFA as the detector and identifies the source of each explanation:

```bash
python pixelsleuth.py path/to/image.jpg --detector omnidfa
```

After access to the separately gated concise checkpoint is granted, add `--official-simple` to use that model for the plain-language answer. The hosted Space offers the public-model hybrid as a separate action. Its first request must load a large Qwen model, so it can be slow. The generated explanations describe visual evidence for the given label; they are not a pixel-accurate manipulation mask, and they should be checked for visible support before use.
