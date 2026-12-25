"""Interactive demo: draw or upload a handwritten character and get the top-5 predictions.

    python app.py --model outputs/cnn_augmented.keras
Tip: draw centered with a steady stroke in the middle of the canvas.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
from pathlib import Path

try:
    import gradio as gr
except ImportError:
    raise SystemExit(
        "\n[Error] The 'gradio' package is not installed in your Python environment.\n"
        "Please run:\n"
        "    pip install gradio\n"
        "or install all dependencies:\n"
        "    pip install -r requirements.txt\n"
    )

import numpy as np

from common import preprocess_image

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_path(p: str | Path) -> Path:
    path = Path(p)
    if path.exists():
        return path
    if (SCRIPT_DIR / path).exists():
        return SCRIPT_DIR / path
    return path


def to_gray(img) -> np.ndarray | None:
    """Accepts what Gradio hands over (ndarray, RGBA ndarray, or editor dict) -> 2-D uint8 or None."""
    if img is None:
        return None
    if isinstance(img, dict):
        img = img.get("composite")
        if img is None:
            return None
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[2] == 4:  # RGBA: paint transparent pixels white
        alpha = arr[..., 3:4].astype(np.float32) / 255.0
        arr = arr[..., :3] * alpha + 255.0 * (1.0 - alpha)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=-1)
    return arr.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="outputs/cnn_augmented.keras")
    ap.add_argument("--classes", default="outputs/class_names.json")
    ap.add_argument("--lite", action="store_true", help="use the lightweight LiteRT model runtime")
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    args = ap.parse_args()

    model_path = resolve_path(args.model)
    classes_path = resolve_path(args.classes)

    if not model_path.exists():
        raise SystemExit(
            f"Error: model file not found at {model_path}.\n"
            f"Please train a model first using: python train.py"
        )
    if not classes_path.exists():
        raise SystemExit(
            f"Error: class names file not found at {classes_path}.\n"
            f"Please prepare data or train first."
        )

    print(f"Loading model from {model_path} ...")
    if args.lite:
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            raise SystemExit(
                "The LiteRT runtime is not installed. Run: pip install -r requirements-render.txt"
            )

        interpreter = Interpreter(model_path=str(model_path), num_threads=1)
        interpreter.allocate_tensors()
        input_detail = interpreter.get_input_details()[0]
        output_detail = interpreter.get_output_details()[0]
        size = int(input_detail["shape"][1])
        inference_lock = threading.Lock()

        def predict_probabilities(x):
            data = x
            if np.issubdtype(input_detail["dtype"], np.integer):
                scale, zero_point = input_detail["quantization"]
                if scale:
                    data = np.round(data / scale + zero_point)
            data = data.astype(input_detail["dtype"], copy=False)
            with inference_lock:
                interpreter.set_tensor(input_detail["index"], data)
                interpreter.invoke()
                probs = interpreter.get_tensor(output_detail["index"])[0]
            if np.issubdtype(output_detail["dtype"], np.integer):
                scale, zero_point = output_detail["quantization"]
                if scale:
                    probs = (probs.astype(np.float32) - zero_point) * scale
            return probs
    else:
        try:
            from tensorflow import keras
        except ImportError:
            raise SystemExit(
                "TensorFlow is not installed. Install the project dependencies with: "
                "pip install -r requirements.txt"
            )
        model = keras.models.load_model(model_path)
        size = model.input_shape[1]

        def predict_probabilities(x):
            return model.predict(x, verbose=0)[0]

    class_names = json.loads(classes_path.read_text(encoding="utf-8"))

    def predict_drawn(img):
        gray = to_gray(img)
        if gray is None:
            return {}, None
        # Use dilate=True on drawn inputs to match real scanned pen stroke thickness
        preprocessed = preprocess_image(gray, size=size, dilate=True)
        if preprocessed.max() < 1:
            return {}, preprocessed
        x = preprocessed.astype("float32")[None, ..., None]
        probs = predict_probabilities(x)
        top = np.argsort(probs)[::-1][:5]
        predictions = {class_names[i]: float(probs[i]) for i in top}
        return predictions, preprocessed

    def predict_uploaded(img):
        gray = to_gray(img)
        if gray is None:
            return {}, None
        preprocessed = preprocess_image(gray, size=size, dilate=False)
        if preprocessed.max() < 1:
            return {}, preprocessed
        x = preprocessed.astype("float32")[None, ..., None]
        probs = predict_probabilities(x)
        top = np.argsort(probs)[::-1][:5]
        predictions = {class_names[i]: float(probs[i]) for i in top}
        return predictions, preprocessed

    brush = None
    if hasattr(gr, "Brush"):
        brush = gr.Brush(default_size=16, colors=["#000000"], color_mode="fixed")
    sketch_kwargs = {"brush": brush} if brush is not None else {}

    with gr.Blocks(title="Bangla OCR - Character Recognition") as demo:
        gr.Markdown(
            "# 🇧🇩 Bangla Handwritten Character Recognition\n"
            "Recognizes 84 isolated Bangla characters (10 digits, 50 basic letters, 24 compound ligatures).\n"
            "Draw a character or upload an image to view top-5 predicted characters with model confidence."
        )

        with gr.Tab("✏️ Draw Character"):
            with gr.Row():
                with gr.Column(scale=3):
                    pad = gr.Sketchpad(label="Draw here (centered, clear strokes)", **sketch_kwargs)
                    btn_draw = gr.Button("🔍 Predict Character", variant="primary")
                with gr.Column(scale=2):
                    out_draw_label = gr.Label(num_top_classes=5, label="Top 5 Predictions")
                    out_draw_preview = gr.Image(label="Processed CNN Input (64x64)", image_mode="L")
            btn_draw.click(predict_drawn, inputs=pad, outputs=[out_draw_label, out_draw_preview])

        with gr.Tab("📁 Upload Image"):
            with gr.Row():
                with gr.Column(scale=3):
                    up = gr.Image(type="numpy", label="Upload scanned / photographed character")
                    btn_up = gr.Button("🔍 Predict Character", variant="primary")
                with gr.Column(scale=2):
                    out_up_label = gr.Label(num_top_classes=5, label="Top 5 Predictions")
                    out_up_preview = gr.Image(label="Processed CNN Input (64x64)", image_mode="L")
            btn_up.click(predict_uploaded, inputs=up, outputs=[out_up_label, out_up_preview])

    demo.launch(
        share=args.share,
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
    )


if __name__ == "__main__":
    main()
