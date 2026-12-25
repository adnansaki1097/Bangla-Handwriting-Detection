"""Train the CNN.

    python train.py                 # CNN with augmentation
    python train.py --no-augment    # baseline without augmentation
    python train.py --compare       # trains both and reports the difference (good for your lab report)
    python train.py --max-per-class 100  # fast training on a subset for quick testing
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

from model import build_cnn

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_path(p: str | Path) -> Path:
    path = Path(p)
    if path.exists():
        return path
    if (SCRIPT_DIR / path).exists():
        return SCRIPT_DIR / path
    return path


def load_data(path: str | Path):
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Could not find dataset file at {path} or {resolved}")
    d = np.load(resolved, allow_pickle=False)
    return {k: d[k] for k in d.files}


def make_ds(X, y, batch_size, training, seed):
    ds = tf.data.Dataset.from_tensor_slices((X[..., None], y))
    if training:
        ds = ds.shuffle(min(len(X), 20000), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).map(lambda a, b: (tf.cast(a, tf.float32), b), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def plot_history(history, name, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history["loss"], label="train")
    ax[0].plot(history["val_loss"], label="val")
    ax[0].set(title=f"{name}: loss", xlabel="epoch")
    ax[1].plot(history["accuracy"], label="train")
    ax[1].plot(history["val_accuracy"], label="val")
    ax[1].set(title=f"{name}: accuracy", xlabel="epoch")
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / f"{name}_curves.png", dpi=150)
    plt.close(fig)


def run_experiment(name, augment, data, args, out):
    keras.utils.set_random_seed(args.seed)
    n_classes = len(data["class_names"])
    model = build_cnn(n_classes, int(data["img_size"]), augment=augment)

    train_ds = make_ds(data["X_train"], data["y_train"], args.batch_size, True, args.seed)
    val_ds = make_ds(data["X_val"], data["y_val"], args.batch_size, False, args.seed)
    test_ds = make_ds(data["X_test"], data["y_test"], args.batch_size, False, args.seed)

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=args.patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]
    print(f"\n=== {name} (augmentation={'ON' if augment else 'OFF'}) ===")
    t0 = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks, verbose=2)
    minutes = (time.time() - t0) / 60

    test = model.evaluate(test_ds, return_dict=True, verbose=0)
    model.save(out / f"{name}.keras")
    history = {k: [float(v) for v in vs] for k, vs in hist.history.items()}
    (out / f"{name}_history.json").write_text(json.dumps(history, indent=2))
    plot_history(history, name, out)

    return {
        "name": name,
        "augmentation": augment,
        "epochs_run": len(history["loss"]),
        "best_val_acc": round(max(history["val_accuracy"]), 4),
        "test_acc": round(float(test["accuracy"]), 4),
        "test_top3": round(float(test["top3"]), 4),
        "params": int(model.count_params()),
        "train_minutes": round(minutes, 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="outputs/dataset.npz", help="Path to processed .npz dataset")
    ap.add_argument("--out", default="outputs", help="Output directory for trained models and plots")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-per-class", type=int, default=0, help="If auto-preparing data: max images per class (0=all)")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--compare", action="store_true", help="train with AND without augmentation")
    args = ap.parse_args()

    out = Path(args.out)
    if not out.is_absolute() and not out.exists():
        if (SCRIPT_DIR / out).exists() or not Path(out).parent.exists():
            out = SCRIPT_DIR / out
    out.mkdir(parents=True, exist_ok=True)

    # Check if processed dataset exists; if not, attempt auto-preparation
    data_path = resolve_path(args.data)
    if not data_path.exists():
        print(f"Processed dataset '{args.data}' not found.")
        try:
            from prepare_data import find_data_dir, prepare_dataset
            raw_dir = find_data_dir()
            print(f"Detected raw dataset folder at '{raw_dir}'!")
            print("Auto-preparing dataset now into 'outputs/dataset.npz' ...")
            target_out = out / "dataset.npz" if args.data == "outputs/dataset.npz" else Path(args.data)
            data_path = prepare_dataset(data_dir=raw_dir, out=target_out, max_per_class=args.max_per_class)
        except Exception as e:
            raise SystemExit(
                f"\nError: Could not find or prepare dataset: {e}\n"
                f"To prepare the dataset manually, run:\n"
                f"    python prepare_data.py\n"
            )

    data = load_data(data_path)
    (out / "class_names.json").write_text(
        json.dumps([str(c) for c in data["class_names"]], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print({k: v.shape for k, v in data.items() if k.startswith("X_")}, "classes:", len(data["class_names"]))

    if args.compare:
        plan = [("cnn_no_aug", False), ("cnn_augmented", True)]
    elif args.no_augment:
        plan = [("cnn_no_aug", False)]
    else:
        plan = [("cnn_augmented", True)]

    results = [run_experiment(n, a, data, args, out) for n, a in plan]
    (out / "results.json").write_text(json.dumps(results, indent=2))

    print("\n=== SUMMARY ===")
    print(f"{'model':<16}{'aug':<6}{'epochs':<8}{'val_acc':<9}{'test_acc':<10}{'top3':<8}{'min':<6}")
    for r in results:
        print(
            f"{r['name']:<16}{str(r['augmentation']):<6}{r['epochs_run']:<8}{r['best_val_acc']:<9}"
            f"{r['test_acc']:<10}{r['test_top3']:<8}{r['train_minutes']:<6}"
        )


if __name__ == "__main__":
    main()
