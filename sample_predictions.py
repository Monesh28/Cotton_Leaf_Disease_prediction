"""Step 7 + Step 8 check: predict + Grad-CAM on one test image from every class.

Usage:  python sample_predictions.py
Saves figures to results/sample_predictions/ and prints a PASS/FAIL table.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.gradcam import generate_gradcam
from src.inference import load_artifacts, predict
from src.preprocessing import preprocess_image
from src.recommendation import get_recommendation


def main():
    model, class_names = load_artifacts()
    out_dir = config.RESULTS_DIR / "sample_predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{'true class':<18}{'predicted':<18}{'conf':>8}  gradcam  recommendation  result")
    for cls in class_names:
        files = sorted((config.SPLIT_DIR / "test" / cls).glob("*"))
        if not files:
            print(f"{cls:<18}no test image found")
            continue
        status = {"gradcam": "FAIL", "reco": "FAIL"}
        try:
            img, arr = preprocess_image(files[0])
            res = predict(model, class_names, arr)
            cam = generate_gradcam(model, arr, img, class_index=res["index"])
            status["gradcam"] = "PASS"
            status["reco"] = "PASS" if get_recommendation(res["label"])["found"] else "FAIL"
            fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
            for ax, im, t in zip(axes, [img, cam["heatmap_image"], cam["overlay_image"]],
                                 ["Original", "Grad-CAM heatmap", "Overlay"]):
                ax.imshow(im); ax.set_title(t); ax.axis("off")
            fig.suptitle(f"true={config.display_name(cls)} | predicted={res['display_name']} "
                         f"({res['confidence']*100:.2f}%)")
            fig.tight_layout()
            fig.savefig(out_dir / f"{cls}.png", dpi=130)
            plt.close(fig)
            ok = "PASS" if all(v == "PASS" for v in status.values()) else "FAIL"
            print(f"{cls:<18}{res['label']:<18}{res['confidence']*100:>7.2f}%  "
                  f"{status['gradcam']:<8} {status['reco']:<15} {ok}")
        except Exception as exc:
            print(f"{cls:<18}ERROR: {exc}")
    print(f"\nFigures saved in {out_dir}")


if __name__ == "__main__":
    main()
