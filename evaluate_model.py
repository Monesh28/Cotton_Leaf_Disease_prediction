"""Step 6: evaluate the trained model on the unseen test split.

Saves results/classification_report.txt, confusion_matrix.png and test_metrics.json.
Usage:  python evaluate_model.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from src import config
from src.data_loader import get_class_names, make_dataset
from src.inference import ModelNotFoundError, load_trained_model


def main():
    try:
        model = load_trained_model()
        class_names = get_class_names()
    except (ModelNotFoundError, FileNotFoundError) as exc:
        raise SystemExit(f"ERROR: {exc}")

    test_ds = make_dataset("test", class_names, training=False)    # shuffle=False -> stable order
    y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in test_ds])
    y_pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)

    acc = accuracy_score(y_true, y_pred)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    display = [config.display_name(c) for c in class_names]
    report = classification_report(y_true, y_pred, target_names=display, digits=4, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    text = (f"Test images: {len(y_true)}\nTest accuracy: {acc:.4f}\n\n"
            f"Macro avg    precision={p:.4f} recall={r:.4f} f1={f:.4f}\n"
            f"Weighted avg precision={pw:.4f} recall={rw:.4f} f1={fw:.4f}\n\n{report}\n"
            f"Confusion matrix (rows=true, columns=predicted; order: {display}):\n{cm}\n")
    (config.RESULTS_DIR / "classification_report.txt").write_text(text, encoding="utf-8")
    (config.RESULTS_DIR / "test_metrics.json").write_text(json.dumps({
        "test_images": int(len(y_true)), "accuracy": acc,
        "macro": {"precision": p, "recall": r, "f1": f},
        "weighted": {"precision": pw, "recall": rw, "f1": fw},
        "confusion_matrix": cm.tolist(), "classes": display}, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(display)), display, rotation=30, ha="right")
    ax.set_yticks(range(len(display)), display)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (test set)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(text)
    print(f"Saved to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
