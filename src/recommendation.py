"""Rule-based pesticide / treatment knowledge base (CSV lookup, no ML)."""
import re
from functools import lru_cache

import pandas as pd

from . import config

REQUIRED_COLUMNS = ["disease", "treatment", "pesticide_information", "precautions", "source"]

# Allows the correctly spelled name to match the dataset's "fussarium" folder name.
_ALIASES = {"fusarium_wilt": "fussarium_wilt"}

HEALTHY_MESSAGE = ("No pesticide recommendation is required because the leaf appears healthy.")

NOT_FOUND_MESSAGE = ("No verified recommendation is available for this disease in the knowledge base. "
                     "Treatment information must be verified with current agricultural guidance "
                     "and the product label.")

DISPLAY_SUMMARIES = {
    "bacterial_blight": {
        "treatment": "No cure is available after infection. Use resistant varieties, disease-free seed, crop rotation, and infected-residue management.",
        "pesticide_information": "No curative pesticide",
        "precautions": "Do not rely on sprays. Use clean seed and follow local advice for infected crop residue.",
    },
    "healthy": {
        "treatment": "No treatment is needed. Continue regular crop scouting.",
        "pesticide_information": "None",
        "precautions": "Avoid unnecessary spraying and watch for new symptoms.",
    },
    "fussarium_wilt": {
        "treatment": "Infected plants cannot be cured. Use resistant varieties, rotate non-host crops, and check for root-knot nematodes.",
        "pesticide_information": "Trichoderma viride",
        "precautions": "Biological prevention only; it does not cure infected plants. Confirm the product is approved for cotton locally and follow its label.",
    },
    "curl_virus": {
        "treatment": "Remove weeds that host whiteflies, monitor whitefly numbers, and use locally recommended resistant varieties.",
        "pesticide_information": "Azadirachtin (neem-based product; targets whiteflies, not the virus)",
        "precautions": "This cannot cure the virus. Confirm the product label allows use on cotton in your area; avoid insecticide mixtures and follow current local crop advisories.",
    },
}


class RecommendationError(Exception):
    """Raised when the knowledge base file is missing or malformed."""


def _normalize(name: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    return _ALIASES.get(key, key)


@lru_cache(maxsize=4)
def _load(csv_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(csv_path, dtype=str).fillna("")
    except FileNotFoundError as exc:
        raise RecommendationError(f"Knowledge base file not found: {csv_path}") from exc
    except Exception as exc:
        raise RecommendationError(f"Could not read the knowledge base: {exc}") from exc
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise RecommendationError(f"Knowledge base is missing columns: {missing}")
    df["_key"] = df["disease"].map(_normalize)
    return df


def get_recommendation(disease: str, csv_path=None) -> dict:
    """Look up treatment information for a predicted disease (label or display name)."""
    df = _load(str(csv_path or config.RECOMMENDATION_CSV))
    key = _normalize(disease)
    rows = df[df["_key"] == key]
    display = config.display_name(key)

    if rows.empty:
        return {"disease": display, "treatment": NOT_FOUND_MESSAGE,
                "pesticide_information": NOT_FOUND_MESSAGE, "precautions": "",
                "source": "Not available", "is_healthy": key == "healthy",
                "found": False, "disclaimer": config.DISCLAIMER}

    row = rows.iloc[0]
    is_healthy = key == "healthy"
    summary = DISPLAY_SUMMARIES.get(key, row)
    return {
        "disease": row["disease"],
        "treatment": summary["treatment"],
        "pesticide_information": summary["pesticide_information"],
        "precautions": summary["precautions"],
        "source": row["source"],
        "is_healthy": is_healthy,
        "found": True,
        "disclaimer": config.DISCLAIMER,
    }
