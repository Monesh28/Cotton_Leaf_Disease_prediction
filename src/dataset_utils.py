"""Dataset inspection (Step 1) and reproducible stratified splitting (Step 2).

* Finds the class folders (also handles datasets that are already split).
* Counts files and formats, detects non-image files, unreadable/corrupted images
  and exact duplicates (SHA-256 of file bytes). Duplicates are removed so identical
  images can never land in both the training and test set.
* Splits each class separately 70/15/15 with a fixed seed (-> class balance is kept).
* Writes every kept image as a 224x224 RGB PNG using the shared preprocessing code.
"""
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from sklearn.model_selection import train_test_split

from . import config
from .preprocessing import InvalidImageError, load_pil_image, resize_image

SPLITS = ("train", "val", "test")
_SPLIT_ALIASES = {"train": "train", "training": "train",
                  "val": "val", "valid": "val", "validation": "val",
                  "test": "test", "testing": "test"}
# When duplicates span splits keep the copy in the most protected split.
_KEEP_PRIORITY = {"test": 0, "val": 1, "train": 2, "all": 0}


class DatasetError(Exception):
    """Raised when the dataset folder cannot be understood."""


# ---------------------------------------------------------------- discovery ----
def _subdirs(path: Path):
    return [p for p in sorted(path.iterdir()) if p.is_dir()]


def find_class_root(root: Path):
    """Directory whose sub-folders match the expected class names (case-insensitive)."""
    expected = set(config.EXPECTED_CLASSES)
    best, best_score = None, 0
    for cand in [root] + [p for p in root.rglob("*") if p.is_dir()]:
        score = len({p.name.lower() for p in _subdirs(cand)} & expected)
        if score > best_score:
            best, best_score = cand, score
    return best


def detect_presplit(root: Path):
    """If the dataset already has train/val/test folders, return {split: class_root}."""
    for cand in [root] + [p for p in root.rglob("*") if p.is_dir()]:
        found = {}
        for sub in _subdirs(cand):
            split = _SPLIT_ALIASES.get(sub.name.lower())
            if split and find_class_root(sub) is not None:
                found[split] = find_class_root(sub)
        if "train" in found and "test" in found:
            return found
    return None


def canonical_label(folder_name: str) -> str:
    lowered = folder_name.strip().lower()
    return lowered if lowered in config.EXPECTED_CLASSES else folder_name.strip()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_readable(path: Path):
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
        return True, ""
    except Exception as exc:
        return False, str(exc)


# ----------------------------------------------------------------- analysis ----
def analyse(source) -> dict:
    """Scan the dataset and return a full report (no files are modified)."""
    source = Path(source)
    if not source.exists():
        raise DatasetError(f"Dataset folder not found: {source}")

    presplit = detect_presplit(source)
    if presplit:
        layout, groups = "presplit", presplit
    else:
        class_root = find_class_root(source)
        if class_root is None:
            raise DatasetError(
                f"No class folders found under {source}. Expected folders named: "
                f"{', '.join(config.EXPECTED_CLASSES)}")
        layout, groups = "unsplit", {"all": class_root}

    records = []
    for split, class_root in groups.items():
        for class_dir in _subdirs(class_root):
            label = canonical_label(class_dir.name)
            for f in sorted(p for p in class_dir.rglob("*") if p.is_file()):
                rec = {"path": f, "split": split, "label": label, "ext": f.suffix.lower(),
                       "status": "ok", "detail": ""}
                if rec["ext"] not in config.IMAGE_EXTENSIONS:
                    rec["status"], rec["detail"] = "non_image", "not an image extension"
                else:
                    ok, err = _check_readable(f)
                    if not ok:
                        rec["status"], rec["detail"] = "corrupted", err
                records.append(rec)

    # exact-duplicate detection among readable images
    seen = {}
    for rec in sorted((r for r in records if r["status"] == "ok"),
                      key=lambda r: (_KEEP_PRIORITY[r["split"]], str(r["path"]))):
        digest = _sha256(rec["path"])
        rec["sha256"] = digest
        if digest in seen:
            first = seen[digest]
            rec["status"] = "duplicate"
            rec["detail"] = f"identical to {first['path'].name}" + (
                " (DIFFERENT CLASS - label conflict)" if first["label"] != rec["label"] else "")
        else:
            seen[digest] = rec

    return {"source": str(source), "layout": layout, "records": records,
            "summary": summarise(records, layout, source)}


def summarise(records, layout, source) -> dict:
    classes = sorted({r["label"] for r in records})
    per_class = {}
    for c in classes:
        recs = [r for r in records if r["label"] == c]
        per_class[c] = {
            "total_files": len(recs),
            "valid_unique": sum(r["status"] == "ok" for r in recs),
            "corrupted": sum(r["status"] == "corrupted" for r in recs),
            "duplicates": sum(r["status"] == "duplicate" for r in recs),
            "non_image": sum(r["status"] == "non_image" for r in recs),
            "formats": dict(Counter(r["ext"] or "(none)" for r in recs)),
        }
    missing = [c for c in config.EXPECTED_CLASSES if c not in classes]
    unexpected = [c for c in classes if c not in config.EXPECTED_CLASSES]
    return {
        "source": str(source), "layout": layout, "classes_found": classes,
        "expected_classes_missing": missing, "unexpected_classes": unexpected,
        "total_files": len(records),
        "total_valid_unique": sum(v["valid_unique"] for v in per_class.values()),
        "per_class": per_class,
        "problem_files": [{"file": str(r["path"]), "class": r["label"], "status": r["status"],
                           "detail": r["detail"]} for r in records if r["status"] != "ok"],
    }


# ----------------------------------------------------------------- splitting ---
def assign_splits(records, layout, seed=config.SEED, ratios=config.SPLIT_RATIOS):
    """Return list of (record, split) for every valid unique image."""
    ok = [r for r in records if r["status"] == "ok"]
    if layout == "presplit":
        return [(r, r["split"]) for r in ok]

    train_r, val_r, test_r = ratios
    by_class = defaultdict(list)
    for r in ok:
        by_class[r["label"]].append(r)

    assignments = []
    for label, recs in sorted(by_class.items()):
        recs = sorted(recs, key=lambda r: str(r["path"]))      # deterministic order
        if len(recs) < 10:
            raise DatasetError(f"Class '{label}' has only {len(recs)} valid images - too few to split.")
        # Integer sizes avoid floating-point rounding surprises (1 - 0.70 != 0.30 exactly).
        n = len(recs)
        n_train, n_val = round(n * train_r), round(n * val_r)
        n_test = n - n_train - n_val
        train, rest = train_test_split(recs, test_size=n - n_train, random_state=seed, shuffle=True)
        val, test = train_test_split(rest, test_size=n_test, random_state=seed, shuffle=True)
        assignments += [(r, "train") for r in train] + [(r, "val") for r in val] + \
                       [(r, "test") for r in test]
    return assignments


def write_split(assignments, out_dir=None, force=False):
    """Write preprocessed 224x224 RGB PNGs into out_dir/<split>/<class>/."""
    out_dir = Path(out_dir or config.SPLIT_DIR)
    if out_dir.exists():
        if not force:
            raise DatasetError(f"{out_dir} already exists. Use --force to rebuild it.")
        shutil.rmtree(out_dir)

    manifest, counts = [], defaultdict(lambda: defaultdict(int))
    for n, (rec, split) in enumerate(assignments):
        dest_dir = out_dir / split / rec["label"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        # ASCII-only names (the original name is kept in split_manifest.csv) so that
        # unusual characters in file names can never break TensorFlow on Windows.
        dest = dest_dir / f"{rec['label']}_{n:05d}_{rec['sha256'][:8]}.png"
        try:
            resize_image(load_pil_image(rec["path"])).save(dest, format="PNG")
        except InvalidImageError as exc:                   # never skip silently
            raise DatasetError(f"Could not process {rec['path']}: {exc}") from exc
        counts[split][rec["label"]] += 1
        manifest.append({"split": split, "class": rec["label"], "original": str(rec["path"]),
                         "saved_as": str(dest.relative_to(out_dir))})
    return manifest, {s: dict(c) for s, c in counts.items()}


def format_split_counts(split_counts, layout="unsplit"):
    how = ("stratified per class, seed=%d" % config.SEED if layout == "unsplit"
           else "using the dataset's existing split")
    lines = [f"SPLIT ({how})", "-" * 78]
    for s in SPLITS:
        if s in split_counts:
            lines.append(f"{s:<6}: total {sum(split_counts[s].values()):>6}  {split_counts[s]}")
    return lines


def format_report(summary, split_counts=None) -> str:
    lines = ["DATASET REPORT", "=" * 60,
             f"Source folder : {summary['source']}",
             f"Layout        : {summary['layout']}",
             f"Classes found : {', '.join(summary['classes_found'])}"]
    if summary["expected_classes_missing"]:
        lines.append(f"MISSING expected classes : {', '.join(summary['expected_classes_missing'])}")
    if summary["unexpected_classes"]:
        lines.append(f"Unexpected classes       : {', '.join(summary['unexpected_classes'])}")
    lines += [f"Total files   : {summary['total_files']}",
              f"Valid unique images : {summary['total_valid_unique']}", "",
              f"{'class':<20}{'files':>8}{'valid':>8}{'corrupt':>9}{'dupes':>7}{'non-img':>9}  formats",
              "-" * 78]
    for c, v in summary["per_class"].items():
        lines.append(f"{c:<20}{v['total_files']:>8}{v['valid_unique']:>8}{v['corrupted']:>9}"
                     f"{v['duplicates']:>7}{v['non_image']:>9}  {v['formats']}")
    if summary["problem_files"]:
        lines += ["", f"Problem files ({len(summary['problem_files'])}):"]
        lines += [f"  [{p['status']}] {p['file']} {p['detail']}" for p in summary["problem_files"][:50]]
        if len(summary["problem_files"]) > 50:
            lines.append("  ... (see dataset_report.json for the full list)")
    if split_counts:
        lines += [""] + format_split_counts(split_counts, summary["layout"])
    return "\n".join(lines)


def save_report(summary, split_counts, manifest, results_dir=None):
    results_dir = Path(results_dir or config.RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "dataset_report.txt").write_text(format_report(summary, split_counts), encoding="utf-8")
    (results_dir / "dataset_report.json").write_text(
        json.dumps({"summary": summary, "split_counts": split_counts}, indent=2), encoding="utf-8")
    if manifest:
        import csv
        with open(results_dir / "split_manifest.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(manifest[0].keys()))
            w.writeheader()
            w.writerows(manifest)
