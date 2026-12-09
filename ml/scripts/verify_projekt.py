"""Status report of the Object Teacher project. Run: python ml/scripts/verify_projekt.py"""
import json
import zipfile

import yaml

from common import DATA, DICTIONARY, IMG_EXT, RAW, ROOT

CLASSES = ["bag", "bed", "bird", "book", "cat", "chair", "cup", "dog",
           "horse", "lamp", "pants", "shirt", "shoe", "table", "tree"]


def count(d):
    return sum(1 for f in d.glob("*") if f.suffix.lower() in IMG_EXT) if d.exists() else 0


print("== 1. Raw photos (ml/raw) ==")
for c in CLASSES:
    print(f"  {c:6s} {count(RAW / c):4d}")

print("\n== 2. Split (ml/data) ==")
print(f"  {'class':6s} {'train':>5s} {'val':>5s} {'test':>5s}")
totals = {"train": 0, "val": 0, "test": 0}
for c in CLASSES:
    row = {s: count(DATA / s / c) for s in totals}
    for s in totals:
        totals[s] += row[s]
    print(f"  {c:6s} {row['train']:5d} {row['val']:5d} {row['test']:5d}")
print(f"  {'TOTAL':6s} {totals['train']:5d} {totals['val']:5d} {totals['test']:5d}")

classes_file = DATA / "classes.txt"
classes = [l.strip() for l in classes_file.read_text(encoding="utf-8").splitlines() if l.strip()] \
    if classes_file.exists() else []
print(f"\n  classes.txt: {len(classes)} classes -> {classes}")

print("\n== 3. Dictionary (check the translations yourself!) ==")
if DICTIONARY.exists():
    d = json.loads(DICTIONARY.read_text(encoding="utf-8"))
    for c in classes:
        entry = d.get(c, {})
        missing = [l for l in ("en", "cs", "es", "de", "fr") if not entry.get(l)]
        flag = f"   MISSING: {missing}" if missing else ""
        print(f"  {c:6s} cs={entry.get('cs')}  es={entry.get('es')}  de={entry.get('de')}  fr={entry.get('fr')}{flag}")
    extra = [k for k in d if k not in classes]
    if extra:
        print("  keys not in classes.txt:", extra)
else:
    print("  assets/dictionary.json NOT FOUND")

print("\n== 4. Zip ==")
z = ROOT / "ml" / "dist" / "object_teacher_dataset.zip"
if z.exists():
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
    print(f"  {z.name}: {z.stat().st_size / 1e6:.0f} MB, {len(names)} files")
    print("  contains classes.txt:", any(n.endswith("classes.txt") for n in names))
else:
    print("  ZIP NOT FOUND")

print("\n== 5. Files expected in the repo ==")
for p in ["README.md", ".gitignore", ".gitattributes", "assets/dictionary.json",
          "ml/docker/train.sh", "ml/scripts/common.py", "ml/scripts/split_photos.py",
          "ml/scripts/tao_config.py", "ml/scripts/train.py", "ml/scripts/evaluate.py",
          "ml/scripts/package_dataset.py", "ml/specs/classification_pyt_run1.yaml"]:
    print(f"  {'OK     ' if (ROOT / p).exists() else 'MISSING'} {p}")

sh = ROOT / "ml" / "docker" / "train.sh"
if sh.exists():
    print("\n  train.sh line endings:", "WRONG (CRLF)" if b"\r\n" in sh.read_bytes() else "OK (LF)")

spec = ROOT / "ml" / "specs" / "classification_pyt_run1.yaml"
if spec.exists():
    s = yaml.safe_load(spec.read_text(encoding="utf-8"))
    print(f"  spec: backbone={s['model']['backbone']['type']}, "
          f"num_classes={s['dataset']['num_classes']}, epochs={s['train']['num_epochs']}")