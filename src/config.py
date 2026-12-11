"""Central configuration: paths, constants and display names."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---- Paths -----------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATASET_DIR = DATA_DIR / "cotton"          # put the original dataset here
SPLIT_DIR = DATA_DIR / "split"                 # created by prepare_dataset.py
RECOMMENDATION_CSV = DATA_DIR / "pesticide_recommendations.csv"

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "cotton_disease_cnn.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
HISTORY_PATH = MODEL_DIR / "training_history.json"

RESULTS_DIR = PROJECT_ROOT / "results"
DB_PATH = PROJECT_ROOT / "database" / "app.db"

# ---- Image / training constants -------------------------------------------
IMG_SIZE = (224, 224)          # (height, width) fed to the CNN
IMG_CHANNELS = 3               # RGB
BATCH_SIZE = 32
SEED = 42
SPLIT_RATIOS = (0.70, 0.15, 0.15)   # train / validation / test

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}

# ---- Classes -----------------------------------------------------------------
# Folder names exactly as given in the project brief (note the "fussarium" spelling).
EXPECTED_CLASSES = ["bacterial_blight", "healthy", "fussarium_wilt", "curl_virus"]

DISPLAY_NAMES = {
    "bacterial_blight": "Bacterial Blight",
    "healthy": "Healthy",
    "fussarium_wilt": "Fusarium Wilt",
    "curl_virus": "Curl Virus",
}

# Name of the layer whose output is used by Grad-CAM: the ReLU activation that
# follows the 4th (final) convolution layer of the CNN.
GRADCAM_LAYER = "relu4"

CONFIDENCE_WARNING_THRESHOLD = 0.70

DISCLAIMER = (
    "This system is intended for academic decision-support purposes. Verify current "
    "agricultural recommendations and pesticide product labels with authorized "
    "agricultural experts before application."
)


def display_name(label: str) -> str:
    """Readable name for a class label (falls back to a title-cased label)."""
    return DISPLAY_NAMES.get(label, label.replace("_", " ").title())
