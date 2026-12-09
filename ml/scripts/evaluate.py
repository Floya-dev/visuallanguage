import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix

import tao_config as cfg
from common import DATA, IMG_EXT, IMG_SIZE, MEAN, STD, class_names
from common import RESULTS as ALL_RESULTS

NAME = "run1"
RESULTS = ALL_RESULTS / NAME          # every run has its own folder

ONNX_PATH = RESULTS / "model.onnx"


def find_checkpoint():
    files = [f for f in (RESULTS / "train").rglob("*")
             if f.suffix in {".tlt", ".hdf5", ".h5", ".keras", ".pth", ".ckpt"}]
    if not files:
        sys.exit("No checkpoint found in ml/results/train. Train first or use --checkpoint.")

    def epoch_no(f):
        nums = re.findall(r"\d+", f.stem)
        return int(nums[-1]) if nums else -1
    return sorted(files, key=epoch_no)[-1]


# ---------- ONNX evaluation (runs anywhere, CPU is enough) ----------
def load_split(split, classes):
    items = []
    for ci, c in enumerate(classes):
        for f in sorted((DATA / split / c).glob("*")):
            if f.suffix.lower() in IMG_EXT:
                items.append((f, ci))
    return items


def evaluate_onnx(onnx_file, classes):
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    nchw = len(inp.shape) == 4 and inp.shape[1] == 3
    batch = inp.shape[0] if isinstance(inp.shape[0], int) else 32
    mean, std = np.array(MEAN, np.float32), np.array(STD, np.float32)

    def prep(path):
        img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        x = (np.asarray(img, np.float32) / 255.0 - mean) / std
        return x.transpose(2, 0, 1) if nchw else x

    results, extras = {}, {}
    for split in ("val", "test"):
        items = load_split(split, classes)
        if not items:
            sys.exit(f"No images found in ml/data/{split}. Run split_photos.py first.")
        y = np.array([c for _, c in items])
        probs = []
        for i in range(0, len(items), batch):
            chunk = items[i:i + batch]
            x = np.stack([prep(p) for p, _ in chunk])
            probs.append(sess.run(None, {inp.name: x})[0])
        probs = np.concatenate(probs)
        if not np.allclose(probs.sum(1), 1.0, atol=1e-3):      # logits -> probabilities
            e = np.exp(probs - probs.max(1, keepdims=True))
            probs = e / e.sum(1, keepdims=True)

        onehot = np.eye(len(classes))[y]
        top3 = np.argsort(probs, 1)[:, -3:]
        results[split] = {
            "images": len(items),
            "loss": float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean()),
            "accuracy": float((probs.argmax(1) == y).mean()),
            "top3_accuracy": float(np.mean([y[i] in top3[i] for i in range(len(y))])),
            "mean_average_precision": float(average_precision_score(onehot, probs, average="macro")),
        }
        extras[split] = (y, probs)
    return results, extras


def plot_confusion(y, probs, classes, path):
    cm = confusion_matrix(y, probs.argmax(1), labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=90)
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ---------- per-epoch training log from TAO ----------
def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{prefix}{k}"] = float(v)
    return out


def load_history():
    rows = []
    train_dir = RESULTS / "train"
    for f in train_dir.rglob("status.json"):
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                rows.append(flatten(json.loads(line)))
            except json.JSONDecodeError:
                pass
    if not rows:
        for f in train_dir.rglob("*.csv"):
            with open(f, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    row = {}
                    for k, v in r.items():
                        try:
                            row[k] = float(v)
                        except (TypeError, ValueError):
                            pass
                    rows.append(row)
    return [r for r in rows if any(("loss" in k or "acc" in k) for k in r)]


def plot_history(rows):
    keys = sorted({k for r in rows for k in r if ("loss" in k or "acc" in k)})
    with open(RESULTS / "training_history.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["step"] + keys)
        w.writeheader()
        for i, r in enumerate(rows, 1):
            w.writerow({"step": i, **{k: r.get(k, "") for k in keys}})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, tag, title in zip(axes, ("loss", "acc"), ("Loss", "Accuracy")):
        for k in (k for k in keys if tag in k):
            pts = [(i, r[k]) for i, r in enumerate(rows, 1) if k in r]
            ax.plot(*zip(*pts), label=k)
        ax.set_title(title)
        ax.set_xlabel("epoch (log entry)")
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(RESULTS / "training_curves.png", dpi=150)
    plt.close()


def run_tao(action, spec_path):
    if shutil.which("tao") is None:
        sys.exit("The 'tao' command was not found. Use --onnx to evaluate an existing ONNX model.")
    cmd = ["tao", "model", "classification_pyt", action, "-e", f"{cfg.C_SPECS}/{spec_path.name}"]
    subprocess.run(cmd, check=True)


def main():
    global NAME, RESULTS, ONNX_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", help="TAO checkpoint (default: latest epoch)")
    ap.add_argument("--onnx", help="use an existing ONNX file, skip TAO steps")
    ap.add_argument("--skip-tao", action="store_true")
    ap.add_argument("--name", default="run1")
    args = ap.parse_args()

    NAME = args.name
    RESULTS = ALL_RESULTS / NAME
    ONNX_PATH = RESULTS / "model.onnx"
    classes = class_names()
    RESULTS.mkdir(parents=True, exist_ok=True)
    onnx_file = ONNX_PATH

    if args.onnx:
        onnx_file = args.onnx
    elif not args.skip_tao:
        ckpt = Path(args.checkpoint).resolve() if args.checkpoint else find_checkpoint().resolve()
        print("Checkpoint:", ckpt)
        try:
            relative_checkpoint = ckpt.relative_to(RESULTS.resolve())
        except ValueError:
            sys.exit(f"Checkpoint must be inside {RESULTS} so TAO can access it through the results mount.")
        container_checkpoint = PurePosixPath(cfg.C_RESULTS) / NAME / PurePosixPath(*relative_checkpoint.parts)
        spec_path = cfg.write_spec(
            len(classes), NAME, checkpoint=str(container_checkpoint), spec_name=f"{NAME}_eval")
        run_tao("evaluate", spec_path)
        run_tao("export", spec_path)

    if not Path(onnx_file).exists():
        sys.exit("No ONNX model found. Run without --skip-tao or pass --onnx file.onnx")

    results, extras = evaluate_onnx(onnx_file, classes)
    (RESULTS / "final_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for split, r in results.items():
        print(f"{split:5s} images={r['images']}  loss={r['loss']:.4f}  acc={r['accuracy']:.4f}  "
              f"top3={r['top3_accuracy']:.4f}  mAP={r['mean_average_precision']:.4f}")
    y, probs = extras["test"]
    plot_confusion(y, probs, classes, RESULTS / "confusion_matrix_test.png")

    rows = load_history()
    if rows:
        plot_history(rows)
        print(f"Per-epoch history: {len(rows)} log entries -> training_history.csv, training_curves.png")
    else:
        print("No per-epoch log found in ml/results/train. Send me the content of "
              "status.json from that folder and I will adapt the parser.")


if __name__ == "__main__":
    main()