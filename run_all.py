"""One command to run everything:  python run_all.py

1. checks the environment
2. prepares the dataset split           (skipped if data/split already exists)
3. trains the CNN                       (skipped if the model already exists)
4. evaluates the model + sample predictions (skipped if results already exist)
5. starts the Streamlit web app

Options:  --retrain   train again even if a model exists
          --no-app    do everything except starting the web app
"""
import argparse
import subprocess
import sys
from pathlib import Path

from src import config


def run(cmd, what):
    print(f"\n{'=' * 70}\n{what}\n{'=' * 70}\n> {' '.join(cmd)}\n", flush=True)
    if subprocess.run(cmd).returncode != 0:
        sys.exit(f"\nSTEP FAILED: {what}\nSee the error above. Fix it and run `python run_all.py` again "
                 "(finished steps are skipped).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--no-app", action="store_true")
    args = ap.parse_args()
    py = sys.executable

    run([py, "check_environment.py"], "Step 1/5 - Checking the environment")

    if not (config.SPLIT_DIR / "train").is_dir():
        run([py, "prepare_dataset.py"], "Step 2/5 - Inspecting and splitting the dataset")
    else:
        print("\nStep 2/5 - dataset already prepared (data/split exists) - skipped")

    if args.retrain or not config.MODEL_PATH.exists():
        run([py, "train_model.py"], "Step 3/5 - Training the CNN (this can take a while)")
    else:
        print("\nStep 3/5 - trained model already exists - skipped (use --retrain to train again)")

    report = config.RESULTS_DIR / "classification_report.txt"
    if args.retrain or not report.exists():
        run([py, "evaluate_model.py"], "Step 4/5 - Evaluating on the test set")
        run([py, "sample_predictions.py"], "Step 4/5 - Sample predictions + Grad-CAM")
    else:
        print("\nStep 4/5 - evaluation results already exist - skipped")

    if args.no_app:
        return

    # Streamlit asks for an e-mail on its very first start; an empty credentials file skips that.
    cred = Path.home() / ".streamlit" / "credentials.toml"
    if not cred.exists():
        cred.parent.mkdir(parents=True, exist_ok=True)
        cred.write_text('[general]\nemail = ""\n', encoding="utf-8")

    run([py, "-m", "streamlit", "run", "app.py"], "Step 5/5 - Starting the web app (http://localhost:8501)")


if __name__ == "__main__":
    main()
