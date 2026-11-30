import os
from pathlib import Path

ROOT = Path(os.environ.get("MMR_ROOT", Path.cwd())).resolve()
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FEATURES_DIR = RESULTS_DIR / "features"
PROBES_DIR = RESULTS_DIR / "probes"

HF_DATASET = "1aurent/NCT-CRC-HE"
SOURCE_SPLIT = "NCT_CRC_HE_100K"
EXTERNAL_SPLIT = "CRC_VAL_HE_7K"

CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]

CLASS_NAMES = {
    "ADI": "adipose tissue",
    "BACK": "background",
    "DEB": "debris",
    "LYM": "lymphocytes",
    "MUC": "mucus",
    "MUS": "smooth muscle",
    "NORM": "normal colon mucosa",
    "STR": "cancer-associated stroma",
    "TUM": "colorectal adenocarcinoma epithelium",
}

SPLITS = ["train", "test", "external"]
MODELS = ["resnet50", "phikon", "plip"]


def ensure_dirs() -> None:
    for path in (DATA_DIR, RESULTS_DIR, FEATURES_DIR, PROBES_DIR):
        path.mkdir(parents=True, exist_ok=True)
