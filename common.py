"""Shared helpers.

`preprocess_image` is used by BOTH the dataset builder and the web demo, so
training data and user input are always normalised in exactly the same way.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

IMG_SIZE = 64


def load_gray(path) -> np.ndarray:
    """Read any image file as a 2-D uint8 grayscale array."""
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def preprocess_image(
    gray: np.ndarray, size: int = IMG_SIZE, margin: float = 0.12, dilate: bool = False
) -> np.ndarray:
    """Raw grayscale image (H, W) -> clean (size, size) uint8 array.

    Steps
    1. Make the ink bright on a dark background (auto-detects dark-on-light scans).
    2. Stretch contrast to the full 0-255 range.
    3. Crop to the bounding box of the ink.
    4. Pad to a square (keeps the aspect ratio, no distortion) with a small margin.
    5. Optionally dilate stroke (ideal for thin digital canvas drawings).
    6. Resize to size x size.
    """
    g = np.asarray(gray, dtype=np.float32)
    if g.ndim != 2:
        raise ValueError("preprocess_image expects a 2-D grayscale array")

    if np.median(g) > 127:  # background is light -> invert so ink = bright
        g = 255.0 - g
    g -= g.min()
    peak = g.max()
    if peak < 1:
        return np.zeros((size, size), dtype=np.uint8)
    g = g / peak * 255.0

    # Capture strokes down to 20% intensity so fine pen trails are preserved
    ys, xs = np.where(g > 0.20 * 255)
    if len(ys) == 0:
        return np.zeros((size, size), dtype=np.uint8)
    g = g[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    h, w = g.shape
    side = max(h, w)
    pad = int(round(side * margin))
    canvas = np.zeros((side + 2 * pad, side + 2 * pad), dtype=np.float32)
    top = pad + (side - h) // 2
    left = pad + (side - w) // 2
    canvas[top : top + h, left : left + w] = g

    canvas_img = Image.fromarray(canvas.astype(np.uint8))
    if dilate:
        canvas_img = canvas_img.filter(ImageFilter.MaxFilter(3))

    img = canvas_img.resize((size, size), Image.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def setup_bangla_font():
    """Point matplotlib at an installed Bengali font so labels don't render as boxes."""
    import matplotlib
    from matplotlib import font_manager

    wanted = [
        "Noto Sans Bengali",
        "Kalpurush",
        "SolaimanLipi",
        "Siyam Rupali",
        "Nirmala UI",
        "Lohit Bengali",
        "Vrinda",
        "Shonar Bangla",
    ]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in wanted:
        if name in installed:
            matplotlib.rcParams["font.family"] = name
            return name
    return None


if __name__ == "__main__":
    font = setup_bangla_font()
    print(f"Bangla font detected: {font or 'None (defaulting to system fallback)'}")
    dummy = np.full((100, 100), 255, dtype=np.uint8)
    dummy[30:70, 45:55] = 0  # vertical black bar
    processed = preprocess_image(dummy)
    print(f"Image preprocessing check: input shape (100, 100) -> output shape {processed.shape}, range [{processed.min()}, {processed.max()}] - OK")
