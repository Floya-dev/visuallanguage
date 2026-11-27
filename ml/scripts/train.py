"""Prepare (and on the GPU machine, run) TAO classification_pyt with the TAO CLI."""
import argparse
import shutil
import subprocess
import sys

import tao_config as cfg
from common import DATA, IMG_EXT, PRETRAINED, ROOT, class_names


def fail(msg):
    sys.exit(f"STOP: {msg}")


def preflight(need_weights):
    classes = class_names()
    for split in ("train", "val", "test"):
        d = DATA / split
        folders = sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []
        if folders != sorted(classes):
            fail(f"ml/data/{split} does not match classes.txt. Run split_photos.py again.")
        n = sum(1 for p in d.rglob("*") if p.suffix.lower() in IMG_EXT)
        print(f"{split}: {n} images in {len(folders)} classes")
    weights = PRETRAINED / cfg.WEIGHTS_FILE
    if not weights.exists():
        msg = f"pretrained weights not found: {weights}"
        if need_weights:
            fail(msg)
        print("NOTE:", msg, "(needed on the GPU machine)")
    return classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", nargs="?", choices=["prepare", "train", "evaluate", "export"],
                    default="prepare")
    ap.add_argument("--name", default="run1", help="name of this training run")
    ap.add_argument("--freeze", action="store_true", help="train only the classification head")
    ap.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    ap.add_argument("--root", default=str(ROOT), help="project folder ON THE GPU MACHINE")
    args = ap.parse_args()

    classes = preflight(need_weights=args.action == "train")
    spec = cfg.write_spec(len(classes), args.name, args.freeze, args.epochs)
    mounts = cfg.write_mounts_template(args.root)
    cmd = ["tao", "model", "classification_pyt", args.action if args.action != "prepare" else "train",
           "-e", f"{cfg.C_SPECS}/{spec.name}"]

    print(f"\nClasses ({len(classes)}): {', '.join(classes)}")
    print(f"Config written:  {spec}")
    print(f"Mounts template: {mounts}")
    print("Command:        ", " ".join(cmd))
    if args.action == "prepare":
        print("\nPrepared. Nothing was trained.")
        return
    if shutil.which("tao") is None:
        fail("the 'tao' command was not found on this machine")
    (ROOT / "ml" / "results").mkdir(parents=True, exist_ok=True)
    print("Mounts installed:", cfg.install_mounts(args.root))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()