"""Builds the TAO classification_pyt training config from Python settings."""
import json
import shutil
from pathlib import Path, PurePosixPath

import yaml

from common import ROOT, SPECS

# ---- settings you may change ---------------------------------------------------
BACKBONE = "c_radio_v2_vit_large_patch16"      # C-RADIOv2-L
IN_CHANNELS = 3072                              # its feature size (TAO docs table)
WEIGHTS_FILE = "c_radio_v2_l.safetensors"       # file in ml/pretrained/
IMG_SIZE = 224
BATCH_SIZE = 16                                 # lower to 8 if the GPU runs out of memory
EPOCHS = 30
LR_FINETUNE = 1e-5                              # whole network
LR_HEAD_ONLY = 1e-3                             # when the backbone is frozen
# --------------------------------------------------------------------------------

# folders as seen INSIDE the TAO docker container
C_DATA, C_SPECS = "/workspace/data", "/workspace/specs"
C_RESULTS, C_PRETRAINED = "/workspace/results", "/workspace/pretrained"


def build_spec(num_classes, name="run1", freeze=False, epochs=EPOCHS, checkpoint=None):
    res = f"{C_RESULTS}/{name}"
    ckpt = checkpoint or f"{res}/train/model_latest.pth"
    return {
        "results_dir": res,
        "model": {
            "backbone": {
                "type": BACKBONE,
                "pretrained_backbone_path": f"{C_PRETRAINED}/{WEIGHTS_FILE}",
                "freeze_backbone": freeze,
            },
            "head": {
                "type": "TAOLinearClsHead",
                "binary": False,
                "in_channels": IN_CHANNELS,
                "topk": [1, 3],
                "loss": {"type": "CrossEntropyLoss", "label_smooth_val": 0.0},
            },
        },
        "dataset": {
            "dataset": "CLDataset",
            "root_dir": C_DATA,
            "num_classes": num_classes,
            "img_size": IMG_SIZE,
            "batch_size": BATCH_SIZE,
            "workers": 4,
            "augmentation": {
                "random_flip": {"vflip_probability": 0, "hflip_probability": 0.5, "enable": True},
                "random_rotate": {"enable": False},
                "random_color": {"brightness": 0.4, "contrast": 0.4, "saturation": 0.4, "enable": True},
                "random_erase": {"enable": True},
                "random_aug": {"enable": True},
                "with_scale_random_crop": {"enable": False},
                "with_random_crop": True,
                "with_random_blur": False,
                "mixup_cutmix": False,
            },
            "train_dataset": {"images_dir": f"{C_DATA}/train"},
            "val_dataset": {"images_dir": f"{C_DATA}/val"},
            "test_dataset": {"images_dir": f"{C_DATA}/test"},
        },
        "train": {
            "num_gpus": 1,
            "gpu_ids": [0],
            "seed": 1234,
            "num_epochs": epochs,
            "checkpoint_interval": 1,        # a checkpoint after every epoch
            "validation_interval": 1,        # validation loss and accuracy after every epoch
            "optim": {
                "monitor_name": "val_loss",
                "optim": "adamw",
                "lr": LR_HEAD_ONLY if freeze else LR_FINETUNE,
                "policy": "linear",
                "weight_decay": 0.01,
                "warmup_epochs": 2,
            },
            "tensorboard": {"enabled": True},
        },
        "evaluate": {"checkpoint": ckpt, "batch_size": BATCH_SIZE, "num_gpus": 1, "gpu_ids": [0]},
        "export": {
            "gpu_id": 0,
            "checkpoint": ckpt,
            "onnx_file": f"{res}/model.onnx",
            "input_channel": 3,
            "input_width": IMG_SIZE,
            "input_height": IMG_SIZE,
            "opset_version": 17,
            "batch_size": -1,
        },
    }


def write_spec(num_classes, name="run1", freeze=False, epochs=EPOCHS, checkpoint=None, spec_name=None):
    SPECS.mkdir(parents=True, exist_ok=True)
    path = SPECS / f"classification_pyt_{spec_name or name}.yaml"
    path.write_text(
        yaml.safe_dump(build_spec(num_classes, name, freeze, epochs, checkpoint), sort_keys=False),
        encoding="utf-8")
    return path


def mounts(root):
    """Folder mapping for the TAO launcher (~/.tao_mounts.json). root = project folder on the GPU machine."""
    base = PurePosixPath(root) if str(root).startswith("/") else Path(root)
    pairs = [(base / "ml" / "data", C_DATA), (base / "ml" / "specs", C_SPECS),
             (base / "ml" / "results", C_RESULTS), (base / "ml" / "pretrained", C_PRETRAINED)]
    return {"Mounts": [{"source": str(s), "destination": d} for s, d in pairs],
            "DockerOptions": {"shm_size": "16G"}}


def write_mounts_template(root):
    path = SPECS / "tao_mounts.json"
    path.write_text(json.dumps(mounts(root), indent=2), encoding="utf-8")
    return path


def install_mounts(root):
    target = Path.home() / ".tao_mounts.json"
    if target.exists() and not target.with_name(".tao_mounts.json.bak").exists():
        shutil.copy(target, target.with_name(".tao_mounts.json.bak"))
    target.write_text(json.dumps(mounts(root), indent=2), encoding="utf-8")
    return target


__all__ = ["build_spec", "write_spec", "write_mounts_template", "install_mounts", "ROOT"]