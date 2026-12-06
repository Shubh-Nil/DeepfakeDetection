---
title: Real or AI-generated? · OmniDFA
emoji: 🖼️
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
python_version: "3.10"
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
