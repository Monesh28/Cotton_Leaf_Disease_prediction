"""Quick health check: Python version, packages and dataset. Run: python check_environment.py"""
import importlib
import sys

from src import config

PACKAGES = ["tensorflow", "streamlit", "numpy", "pandas", "PIL", "matplotlib", "sklearn"]


def main() -> int:
    ok = True
    v = sys.version_info
    print(f"Python {v.major}.{v.minor}.{v.micro}")
    if (v.major, v.minor) < (3, 9) or (v.major, v.minor) > (3, 12):
        print("  WARNING: Python 3.10-3.12 is recommended for TensorFlow. "
              "If 'pip install' fails, install Python 3.11 and try again.")
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            print(f"  OK       {name} {getattr(mod, '__version__', '')}")
        except ImportError:
            ok = False
            print(f"  MISSING  {name}   -> run: pip install -r requirements.txt")
    classes = [c for c in config.EXPECTED_CLASSES if (config.RAW_DATASET_DIR / c).is_dir()]
    split_ready = (config.SPLIT_DIR / "train").is_dir()
    print(f"Dataset folders found in data/cotton: {len(classes)}/4"
          f" | prepared split: {'yes' if split_ready else 'no (run prepare_dataset.py)'}")
    print(f"Trained model: {'yes' if config.MODEL_PATH.exists() else 'no (run train_model.py)'}")
    print("\nEnvironment OK." if ok else "\nFix the MISSING packages above, then run again.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
