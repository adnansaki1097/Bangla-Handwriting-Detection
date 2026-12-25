"""Writes a tiny stand-in dataset (scikit-learn's 1,797 handwritten Latin digits) in the same
folder-per-class layout, so you can check the whole pipeline works BEFORE downloading the real
Bangla dataset.  These are NOT Bangla characters - this is only a smoke test.

    python make_demo_data.py
    python prepare_data.py --data-dir data_demo --out outputs/demo.npz
    python train.py --data outputs/demo.npz --out outputs_demo --epochs 5 --compare
"""
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.datasets import load_digits

root = Path("data_demo")
digits = load_digits()
for i, (img, label) in enumerate(zip(digits.images, digits.target)):
    folder = root / str(label)
    folder.mkdir(parents=True, exist_ok=True)
    arr = (img / 16.0 * 255).astype(np.uint8)
    Image.fromarray(arr).resize((64, 64), Image.BICUBIC).save(folder / f"{i:05d}.png")
print(f"Wrote {len(digits.target)} images to {root}/")
