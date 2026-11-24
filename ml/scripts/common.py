"""Shared paths, settings and TAO helpers."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "ml" / "raw"
DATA = ROOT / "ml" / "data"
SPECS = ROOT / "ml" / "specs"
RESULTS = ROOT / "ml" / "results"
PRETRAINED = ROOT / "ml" / "pretrained"
DICTIONARY = ROOT / "assets" / "dictionary.json"

SEED = 42
SPLIT = (0.70, 0.15, 0.15)          # train / val / test
IMG_SIZE = 224
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

# --- TAO settings (check against your TAO version's docs) ---
TAO_TASK = "classification_tf2"      # older launchers: "classification"
BACKBONE = "efficientnet-b0"
EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 0.01

# Preprocessing for the ONNX check in evaluate.py. Must match the spec.
PREPROCESS_MODE = "torch"            # = scale to 0-1, then ImageNet mean/std
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Paths as seen INSIDE the TAO docker container
C_DATA, C_SPECS = "/workspace/data", "/workspace/specs"
C_RESULTS, C_PRETRAINED = "/workspace/results", "/workspace/pretrained"
MOUNTS = [(DATA, C_DATA), (SPECS, C_SPECS), (RESULTS, C_RESULTS), (PRETRAINED, C_PRETRAINED)]


def class_names():
    f = DATA / "classes.txt"
    if not f.exists():
        sys.exit("ml/data/classes.txt missing. Run split_photos.py first.")
    return [l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]


def to_container(path):
    """Translate a host path to the path inside the docker container."""
    p = Path(path).resolve()
    for host, cont in MOUNTS:
        try:
            rel = p.relative_to(host.resolve())
        except ValueError:
            continue
        return cont if str(rel) == "." else f"{cont}/{rel.as_posix()}"
    raise ValueError(f"{p} is not inside a mounted folder")


def find_pretrained():
    for ext in ("*.hdf5", "*.h5", "*.tlt", "*.keras"):
        found = sorted(PRETRAINED.glob(ext))
        if found:
            return found[0]
    return None


def build_spec(num_classes, epochs=EPOCHS, checkpoint=None):
    pre = find_pretrained()
    return {
        "results_dir": f"{C_RESULTS}/train",
        "dataset": {
            "train_dataset_path": f"{C_DATA}/train",
            "val_dataset_path": f"{C_DATA}/val",
            "num_classes": num_classes,
            "preprocess_mode": PREPROCESS_MODE,
            "augmentation": {
                "enable_random_crop": True,
                "enable_center_crop": True,
                "enable_color_augmentation": True,
            },
        },
        "train": {
            "checkpoint": to_container(pre) if pre else "",
            "batch_size_per_gpu": BATCH_SIZE,
            "num_epochs": epochs,
            "checkpoint_interval": 1,            # one checkpoint per epoch
            "optim_config": {"optimizer": "sgd"},
            "lr_config": {"scheduler": "cosine", "learning_rate": LEARNING_RATE,
                          "soft_start": 0.05},
            "reg_config": {"type": "L2", "scope": ["conv2d", "dense"],
                           "weight_decay": 0.00005},
        },
        "model": {
            "backbone": BACKBONE,
            "input_width": IMG_SIZE,
            "input_height": IMG_SIZE,
            "input_channels": 3,
            "input_image_depth": 8,
        },
        "evaluate": {
            "dataset_path": f"{C_DATA}/test",
            "checkpoint": to_container(checkpoint) if checkpoint else "",
            "top_k": 3,
            "batch_size": BATCH_SIZE,
            "n_workers": 4,
        },
        "export": {
            "checkpoint": to_container(checkpoint) if checkpoint else "",
            "onnx_file": f"{C_RESULTS}/model.onnx",
        },
    }


def write_spec(name, spec):
    SPECS.mkdir(parents=True, exist_ok=True)
    path = SPECS / name
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return path


def write_mounts():
    """Tell the TAO launcher which host folders to mount (~/.tao_mounts.json)."""
    for host, _ in MOUNTS:
        host.mkdir(parents=True, exist_ok=True)
    target = Path.home() / ".tao_mounts.json"
    if target.exists():
        backup = target.with_name(".tao_mounts.json.bak")
        if not backup.exists():
            shutil.copy(target, backup)
    payload = {"Mounts": [{"source": str(h.resolve()), "destination": c} for h, c in MOUNTS]}
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def run_tao(action, spec_path):
    if shutil.which("tao") is None:
        sys.exit("The 'tao' command was not found. TAO needs Linux/WSL2 + NVIDIA GPU + "
                 "Docker + 'pip install nvidia-tao' and 'docker login nvcr.io'.")
    cmd = ["tao", "model", TAO_TASK, action, "-e", to_container(spec_path)]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)