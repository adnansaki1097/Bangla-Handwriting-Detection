"""Turn a folder-per-class image dataset into one compressed .npz with train/val/test splits.

Automatically detects BanglaLekha-Isolated (or a standard 'data/' directory) and applies
character labels.

Expected layout (folder name = class):
    BanglaLekha-Isolated/Images/
        1/  img001.png img002.png ...
        2/  ...
        ...
    OR
    data/
        0/  ...
        1/  ...

Usage:
    python prepare_data.py                                           # auto-detects BanglaLekha-Isolated
    python prepare_data.py --data-dir BanglaLekha-Isolated/Images    # explicit path
    python prepare_data.py --max-per-class 100                      # fast check (~1-2 min)
    python prepare_data.py --label-map banglalekha_labels.json      # readable Bengali character names
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from common import IMG_SIZE, load_gray, preprocess_image

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SCRIPT_DIR = Path(__file__).resolve().parent


def _worker(job):
    path, size = job
    try:
        return preprocess_image(load_gray(path), size)
    except Exception:  # unreadable / corrupt file -> skipped
        return None


def _natural_key(folder: Path):
    n = folder.name
    return (0, int(n), "") if n.isdigit() else (1, 0, n)


def find_data_dir(requested: str | None = None) -> Path:
    """Finds the dataset folder, auto-detecting BanglaLekha-Isolated if no path is given."""
    candidates: list[Path] = []
    if requested:
        candidates.extend([
            Path(requested),
            SCRIPT_DIR / requested,
            Path(requested) / "Images",
            SCRIPT_DIR / requested / "Images",
        ])

    candidates.extend([
        SCRIPT_DIR / "BanglaLekha-Isolated" / "Images",
        Path("BanglaLekha-Isolated/Images"),
        Path("bangla_ocr/BanglaLekha-Isolated/Images"),
        SCRIPT_DIR / "BanglaLekha-Isolated",
        Path("BanglaLekha-Isolated"),
        Path("bangla_ocr/BanglaLekha-Isolated"),
        SCRIPT_DIR / "data",
        Path("data"),
        Path("bangla_ocr/data"),
    ])

    for c in candidates:
        if not c.exists() or not c.is_dir():
            continue
        # If user pointed to root dataset folder that contains an "Images" folder, drill into it
        if (c / "Images").is_dir():
            images_subdirs = [d for d in (c / "Images").iterdir() if d.is_dir()]
            if images_subdirs:
                return c / "Images"

        subdirs = [d for d in c.iterdir() if d.is_dir()]
        if subdirs:
            # Check if subdirectories contain images
            has_images = any(
                any(f.suffix.lower() in EXTS for f in d.iterdir() if f.is_file())
                for d in subdirs[:5]
            )
            if has_images:
                return c

    raise FileNotFoundError(
        "Could not find dataset directory. Searched for 'BanglaLekha-Isolated/Images' and 'data/'.\n"
        "Please provide the folder path using --data-dir <path>."
    )


def find_label_map(requested: str | None = None) -> dict[str, str]:
    """Loads label map JSON if provided or auto-detects banglalekha_labels.json."""
    candidates: list[Path] = []
    if requested:
        candidates.extend([Path(requested), SCRIPT_DIR / requested])
    else:
        candidates.extend([
            SCRIPT_DIR / "banglalekha_labels.json",
            Path("banglalekha_labels.json"),
            Path("bangla_ocr/banglalekha_labels.json"),
        ])

    for c in candidates:
        if c.exists() and c.is_file():
            try:
                data = json.loads(c.read_text(encoding="utf-8"))
                print(f"Loaded label map from {c} ({len(data)} classes)")
                return data
            except Exception as e:
                print(f"Warning: Failed to parse label map {c}: {e}")
    return {}


def prepare_dataset(
    data_dir: str | Path | None = None,
    out: str | Path = "outputs/dataset.npz",
    img_size: int = IMG_SIZE,
    val: float = 0.15,
    test: float = 0.15,
    seed: int = 42,
    max_per_class: int = 0,
    label_map_path: str | None = None,
) -> Path:
    root = find_data_dir(str(data_dir) if data_dir else None)
    print(f"Using dataset from: {root.resolve()}")

    folders = sorted((d for d in root.iterdir() if d.is_dir()), key=_natural_key)
    if not folders:
        raise SystemExit(f"No class folders found in {root}")

    label_map = find_label_map(label_map_path)
    class_names = [label_map.get(d.name, d.name) for d in folders]

    jobs, labels = [], []
    for idx, d in enumerate(folders):
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in EXTS)
        if max_per_class:
            files = files[:max_per_class]
        jobs += [(str(f), img_size) for f in files]
        labels += [idx] * len(files)
    print(f"Found {len(jobs)} images across {len(folders)} classes. Preprocessing ...")

    # Limit workers to avoid CPU starvation / memory pressure
    max_workers = min(os.cpu_count() or 4, 8)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        results = list(tqdm(ex.map(_worker, jobs, chunksize=128), total=len(jobs)))

    keep = [i for i, r in enumerate(results) if r is not None]
    if len(keep) < len(jobs):
        print(f"Skipped {len(jobs) - len(keep)} unreadable or blank files.")
    X = np.stack([results[i] for i in keep])
    y = np.array([labels[i] for i in keep], dtype=np.int64)

    # Stratified split: every class appears in train, val and test in the same proportion.
    hold = val + test
    min_count = int(np.min(np.bincount(y))) if len(y) > 0 else 0
    can_stratify = (
        min_count >= 3
        and int(len(y) * hold) >= len(folders)
        and int(len(y) * test) >= len(folders)
        and int(len(y) * val) >= len(folders)
    )
    if not can_stratify:
        print("Note: Dataset too small for stratified splitting across all classes; using standard random split.")

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=hold, stratify=y if can_stratify else None, random_state=seed
    )
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=test / hold, stratify=y_tmp if can_stratify else None, random_state=seed
    )

    out_path = Path(out)
    if not out_path.is_absolute() and not out_path.parent.exists():
        # Check if parent relative to SCRIPT_DIR is preferred
        if (SCRIPT_DIR / out_path.parent).exists() or not Path(out_path.parent).exists():
            out_path = SCRIPT_DIR / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_path,
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_val,
        y_val=y_val,
        X_test=X_te,
        y_test=y_te,
        class_names=np.array(class_names),
        img_size=np.array(img_size),
    )
    print(f"Saved {out_path} -> train={len(y_tr)}, val={len(y_val)}, test={len(y_te)}, classes={len(class_names)}")
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="Path to dataset (default: auto-detect BanglaLekha-Isolated or data)")
    ap.add_argument("--out", default="outputs/dataset.npz")
    ap.add_argument("--img-size", type=int, default=IMG_SIZE)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-per-class", type=int, default=0, help="0 = use all (e.g. 100 or 200 for faster training)")
    ap.add_argument("--label-map", default=None, help="JSON file mapping folder names to character names")
    args = ap.parse_args()

    prepare_dataset(
        data_dir=args.data_dir,
        out=args.out,
        img_size=args.img_size,
        val=args.val,
        test=args.test,
        seed=args.seed,
        max_per_class=args.max_per_class,
        label_map_path=args.label_map,
    )


if __name__ == "__main__":
    main()
