"""Step 4 + 5: train the custom CNN on data/split and save model, history and plots.

Usage:  python train_model.py [--epochs 50] [--batch-size 32] [--lr 0.001]
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.data_loader import count_images, get_class_names, make_dataset


def plot_history(history: dict):
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["loss"]) + 1)
    for key, title, fname in [("accuracy", "Training vs Validation Accuracy", "training_accuracy.png"),
                              ("loss", "Training vs Validation Loss", "training_loss.png")]:
        plt.figure(figsize=(7, 4.5))
        plt.plot(epochs, history[key], marker="o", label=f"Training {key}")
        plt.plot(epochs, history[f"val_{key}"], marker="o", label=f"Validation {key}")
        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(key.capitalize())
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(config.RESULTS_DIR / fname, dpi=150)
        plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    import numpy as np
    import tensorflow as tf
    from sklearn.utils.class_weight import compute_class_weight
    from src.model import build_model, compile_model

    tf.keras.utils.set_random_seed(config.SEED)

    class_names = get_class_names()
    print("Classes:", class_names)
    train_counts = count_images("train", class_names)
    print("Training images per class:", train_counts)

    train_ds = make_dataset("train", class_names, args.batch_size, training=True)
    val_ds = make_dataset("val", class_names, args.batch_size)

    # Balance the loss when classes have different sizes.
    labels = np.concatenate([[i] * n for i, n in enumerate(train_counts.values())])
    weights = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=labels)
    class_weight = {i: float(w) for i, w in enumerate(weights)}
    print("Class weights:", class_weight)

    model = compile_model(build_model(num_classes=len(class_names)), args.lr)
    model.summary()

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(config.MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1),
    ]

    start = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                     class_weight=class_weight, callbacks=callbacks)
    minutes = (time.time() - start) / 60

    model.save(config.MODEL_PATH)       # best weights were restored by EarlyStopping
    config.CLASS_NAMES_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    config.HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_history(history)

    best = int(np.argmin(history["val_loss"]))
    summary = {"epochs_run": len(history["loss"]), "best_epoch": best + 1,
               "best_val_loss": history["val_loss"][best], "val_accuracy_at_best": history["val_accuracy"][best],
               "train_accuracy_at_best": history["accuracy"][best], "training_minutes": round(minutes, 1),
               "parameters": int(model.count_params()), "batch_size": args.batch_size,
               "learning_rate": args.lr, "seed": config.SEED}
    (config.RESULTS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nTraining summary:", json.dumps(summary, indent=2))
    print(f"Model saved to {config.MODEL_PATH}\nNext: python evaluate_model.py")


if __name__ == "__main__":
    main()
