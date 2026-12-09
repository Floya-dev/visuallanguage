"""Shared paths and settings."""
import sys
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "ml" / "raw"
DATA = ROOT / "ml" / "data"
SPECS = ROOT / "ml" / "specs"
RESULTS = ROOT / "ml" / "results"
PRETRAINED = ROOT / "ml" / "pretrained"
DICTIONARY = ROOT / "assets" / "dictionary.json"

SEED = 42
SPLIT = (0.7000, 0.1500, 0.1500)           # train / val / test
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
IMG_SIZE = 224
OI_CROP_RE = re.compile(r"^(?:oi_)?[0-9a-f]{16}__\d+\.jpg$", re.IGNORECASE)
COMMONS_IMAGE_RE = re.compile(r"^commons_\d+\.jpg$", re.IGNORECASE)


def is_open_images_crop(path):
    return bool(OI_CROP_RE.fullmatch(Path(path).name))


def is_commons_image(path):
    return bool(COMMONS_IMAGE_RE.fullmatch(Path(path).name))


def is_downloaded_image(path):
    return is_open_images_crop(path) or is_commons_image(path)


# Preprocessing used by evaluate.py and the gateway for the ONNX model.
# MUST match what TAO uses in training. Verify: ONNX accuracy from evaluate.py
# should be close to the accuracy TAO reports. If it is not, change these.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def class_names():
    f = DATA / "classes.txt"
    if not f.exists():
        sys.exit("ml/data/classes.txt missing. Run split_photos.py first.")
    return [l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]