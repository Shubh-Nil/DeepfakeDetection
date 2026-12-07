"""Hugging Face Spaces Gradio entry point."""

from pathlib import Path

import gradio as gr

try:
    import spaces
except ImportError:
    # The ZeroGPU decorator is provided by Hugging Face; local runs do not need it.
    class _LocalSpaces:
        @staticmethod
        def GPU(function=None, **_kwargs):
            return function if function is not None else (lambda wrapped: wrapped)

    spaces = _LocalSpaces()

from inference import load_detector, predict


ROOT = Path(__file__).resolve().parent
EXAMPLES = [
    str(ROOT / "data/demo/real/00de2351f8ad08ef_fodb_D02_img_orig_0103.jpg"),
    str(ROOT / "data/demo/fake/FLUX_Dev/8cac8490ee3b328d_c4c96a92aae1b8806a176b82c64fca50.png"),
    str(ROOT / "data/demo/fake/DALLE_3/31e1705629385429_OpenDatasets_1162407746059120711.png"),
]

# ZeroGPU prepares CUDA placement during startup, before it allocates a real GPU.
load_detector()


@spaces.GPU
def analyze(image):
    try:
        result = predict(image)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    summary = (
        f"## Prediction: {result['prediction']}\n"
        f"**Decision strength:** {result['decision_strength_percent']:.1f}% "
        "(distance from the model threshold; not a calibrated probability)"
    )
    return summary, result


@spaces.GPU(duration=120)
def explain_image(image):
    from pixelsleuth import predict as hybrid_predict

    try:
        result = hybrid_predict(image, detector="omnidfa")
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    summary = (
        f"## Prediction: {result['prediction']}\n"
        "OmniDFA made the decision. Pixel Sleuth's public explanation model "
        "described the image for that label."
    )
    return (summary, result["simple_explanation"],
            result["complex_explanation"], result)


with gr.Blocks(title="Real or AI-generated? · OmniDFA") as demo:
    gr.Markdown(
        "# Real or AI-generated?\n"
        "Upload one image to run the OmniDFA zero-shot detector. "
        "It tests whether the image resembles the model's learned real-image center."
    )
    with gr.Row():
        image = gr.Image(type="pil", label="Image", sources=["upload", "clipboard"])
        with gr.Column():
            summary = gr.Markdown("Upload an image and select **Analyze image**.")
            details = gr.JSON(label="Model score and image details")
    button = gr.Button("Analyze image", variant="primary")
    button.click(analyze, inputs=image, outputs=[summary, details])
    gr.Markdown("## Explain the image\nThe first request may be slow while the large explanation model loads. The plain-language answer currently uses the public complex model with a simpler prompt; the separate concise checkpoint requires access.")
    explain_button = gr.Button("Analyze with visual explanation")
    simple_explanation = gr.Textbox(label="Plain-language explanation", lines=4)
    complex_explanation = gr.Textbox(label="Detailed explanation", lines=8)
    explanation_details = gr.JSON(label="Models and scores")
    explain_button.click(
        explain_image, inputs=image,
        outputs=[summary, simple_explanation, complex_explanation, explanation_details],
    )
    gr.Examples(examples=EXAMPLES, inputs=image, label="Try an example")
    gr.Markdown(
        "**How to read the result:** A real-similarity score at or above the saved "
        "threshold predicts Real; below it predicts Fake. The decision-strength "
        "percentage is a scale of the score's distance from that threshold, not a "
        "probability or a validated confidence estimate. Results are for research/demo use."
    )


if __name__ == "__main__":
    demo.launch()
