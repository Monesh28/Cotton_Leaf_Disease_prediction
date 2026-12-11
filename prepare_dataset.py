"""Step 1 + 2: inspect the dataset, then create the 70/15/15 train/val/test split.

Usage:
    python prepare_dataset.py                       # uses data/cotton
    python prepare_dataset.py --source path/to/dataset_or_unzipped_folder
    python prepare_dataset.py --zip dataset.zip     # extracts into data/cotton first
    python prepare_dataset.py --inspect-only        # report only, no split
    python prepare_dataset.py --force               # rebuild data/split
"""
import argparse
import sys
import zipfile
from pathlib import Path

from src import config
from src.dataset_utils import (DatasetError, analyse, assign_splits, format_report,
                               format_split_counts, save_report, write_split)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", default=str(config.RAW_DATASET_DIR))
    ap.add_argument("--zip", help="dataset archive to extract into data/cotton first")
    ap.add_argument("--inspect-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite an existing data/split folder")
    args = ap.parse_args()

    if args.zip:
        target = Path(args.source)
        target.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {args.zip} -> {target}")
        with zipfile.ZipFile(args.zip) as zf:
            zf.extractall(target)

    try:
        result = analyse(args.source)
    except DatasetError as exc:
        sys.exit(f"ERROR: {exc}")

    print(format_report(result["summary"]))
    if args.inspect_only:
        save_report(result["summary"], None, None)
        print(f"\nReport saved to {config.RESULTS_DIR}")
        return

    try:
        assignments = assign_splits(result["records"], result["summary"]["layout"])
        manifest, split_counts = write_split(assignments, force=args.force)
    except DatasetError as exc:
        sys.exit(f"ERROR: {exc}")

    save_report(result["summary"], split_counts, manifest)
    print("\n" + "\n".join(format_split_counts(split_counts, result["summary"]["layout"])))
    print(f"\nPrepared images written to {config.SPLIT_DIR}")
    print(f"Reports saved to {config.RESULTS_DIR} (dataset_report.txt / .json, split_manifest.csv)")


if __name__ == "__main__":
    main()
