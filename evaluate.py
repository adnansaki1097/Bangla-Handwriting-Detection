"""Evaluate a trained model on the held-out test set.

    python evaluate.py --model outputs/cnn_augmented.keras

Produces (in outputs/eval/): classification report, confusion matrix, most-confused pairs,
and a grid of misclassified examples (for the error-analysis section of your report).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

from common import setup_bangla_font

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_path(p: str | Path) -> Path:
    path = Path(p)
    if path.exists():
        return path
    if (SCRIPT_DIR / path).exists():
        return SCRIPT_DIR / path
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="outputs/dataset.npz")
    ap.add_argument("--model", default="outputs/cnn_augmented.keras")
    ap.add_argument("--out", default="outputs/eval")
    ap.add_argument("--n-errors", type=int, default=32)
    args = ap.parse_args()

    out = Path(args.out)
    if not out.is_absolute() and not out.exists():
        if (SCRIPT_DIR / out).exists() or not Path(out).parent.exists():
            out = SCRIPT_DIR / out
    out.mkdir(parents=True, exist_ok=True)

    font = setup_bangla_font()
    if font is None:
        print(
            "Note: no Bengali font found - Bangla labels in plots may show as boxes "
            "(install 'Noto Sans Bengali' or use --label-map with Latin names)."
        )

    data_path = resolve_path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Error: test dataset not found at {data_path}. Run prepare_data.py or train.py first.")

    model_path = resolve_path(args.model)
    if not model_path.exists():
        raise SystemExit(f"Error: model file not found at {model_path}. Train a model with train.py first.")

    d = np.load(data_path, allow_pickle=False)
    X, y = d["X_test"], d["y_test"]
    names = [str(c) for c in d["class_names"]]
    n = len(names)

    model = keras.models.load_model(model_path)
    probs = model.predict(X[..., None].astype("float32"), batch_size=256, verbose=0)
    pred = probs.argmax(1)

    acc = float((pred == y).mean())
    top3 = float((np.argsort(probs, 1)[:, -3:] == y[:, None]).any(1).mean())
    print(f"Test accuracy: {acc:.4f}   top-3 accuracy: {top3:.4f}   (n={len(y)})")

    # ---- per-class report ----
    report_txt = classification_report(y, pred, labels=list(range(n)), target_names=names, zero_division=0, digits=4)
    report = classification_report(
        y, pred, labels=list(range(n)), target_names=names, zero_division=0, output_dict=True
    )
    (out / "classification_report.txt").write_text(report_txt, encoding="utf-8")
    (out / "metrics.json").write_text(
        json.dumps(
            {"test_accuracy": acc, "test_top3": top3, "macro_f1": report["macro avg"]["f1-score"]},
            indent=2,
        )
    )
    per_class = sorted(((report[c]["f1-score"], c) for c in names), key=lambda t: t[0])
    print("\nWeakest classes (F1):", ", ".join(f"{c}={f:.2f}" for f, c in per_class[:8]))

    # ---- confusion matrix ----
    cm = confusion_matrix(y, pred, labels=list(range(n)))
    cm_norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    size = min(max(6, n * 0.18), 24)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set(xlabel="Predicted", ylabel="True", title="Normalised confusion matrix (test set)")
    if n <= 100:
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(names, fontsize=6 if n > 30 else 9, rotation=90)
        ax.set_yticklabels(names, fontsize=6 if n > 30 else 9)
    if n <= 15:
        for i in range(n):
            for j in range(n):
                ax.text(
                    j,
                    i,
                    cm[i, j],
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if cm_norm[i, j] > 0.5 else "black",
                )
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ---- most confused pairs ----
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(-off, axis=None), off.shape))[0][:10]
    lines = [f"{names[t]} -> {names[p]} : {off[t, p]} times" for t, p in pairs if off[t, p] > 0]
    (out / "top_confusions.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\nMost confused (true -> predicted):")
    print("\n".join("  " + s for s in lines) or "  none - no errors!")

    # ---- misclassified examples ----
    wrong = np.where(pred != y)[0]
    if len(wrong):
        pick = np.random.default_rng(0).choice(wrong, size=min(args.n_errors, len(wrong)), replace=False)
        cols = 8
        rows = int(np.ceil(len(pick) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.9))
        axes = np.atleast_1d(axes).ravel()
        for a in axes:
            a.axis("off")
        for a, i in zip(axes, pick):
            a.imshow(X[i], cmap="gray")
            a.set_title(f"T:{names[y[i]]}\nP:{names[pred[i]]}", fontsize=8, color="crimson")
        fig.suptitle("Misclassified test samples (T = true, P = predicted)")
        fig.tight_layout()
        fig.savefig(out / "misclassified.png", dpi=150)
        plt.close(fig)

    print(f"\nSaved reports and figures to {out}/")


if __name__ == "__main__":
    main()
