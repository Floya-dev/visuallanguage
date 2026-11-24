import argparse
import datetime
import json
import subprocess
import sys

from common import (DATA, EPOCHS, PRETRAINED, RESULTS, SPECS, build_spec, class_names,
                    find_pretrained, run_tao, write_mounts, write_spec)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description="Fine-tune a classifier with NVIDIA TAO")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--dry-run", action="store_true",
                    help="only create spec + mounts, do not start training")
    args = ap.parse_args()

    if not (DATA / "train").exists():
        sys.exit("ml/data/train missing. Run split_photos.py first.")

    for d in (SPECS, RESULTS, PRETRAINED):
        d.mkdir(parents=True, exist_ok=True)

    classes = class_names()
    spec_path = write_spec("train.yaml", build_spec(len(classes), epochs=args.epochs))
    mounts_file = write_mounts()

    pretrained = find_pretrained()
    (RESULTS / "run_info.json").write_text(json.dumps({
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "classes": classes,
        "epochs": args.epochs,
        "pretrained": str(pretrained) if pretrained else None,
    }, indent=2), encoding="utf-8")

    print(f"Classes ({len(classes)}): {', '.join(classes)}")
    print(f"Spec:    {spec_path}")
    print(f"Mounts:  {mounts_file}")
    print(f"Pretrained weights: {pretrained or 'NONE found in ml/pretrained/'}")
    if pretrained is None:
        print("WARNING: no pretrained weights. Download the classification backbone from "
              "NGC (catalog.ngc.nvidia.com, search 'pretrained classification tf2', "
              "efficientnet_b0) into ml/pretrained/, otherwise accuracy will be poor.")

    if args.dry_run:
        print("Dry run finished. Nothing was trained.")
        return
    run_tao("train", spec_path)
    print(f"\nTraining finished. Checkpoints and logs: {RESULTS / 'train'}")
    print("Next: python ml/scripts/evaluate.py")


if __name__ == "__main__":
    main()