import zipfile

from common import DATA, ROOT

OUT = ROOT / "ml" / "dist" / "object_teacher_dataset.zip"
if not (DATA / "train").exists():
    raise SystemExit("ml/data not found. Run split_photos.py first.")
OUT.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(DATA.rglob("*")):
        if f.is_file():
            z.write(f, "data/" + f.relative_to(DATA).as_posix())
print(f"Created {OUT}  ({OUT.stat().st_size / 1e6:.0f} MB)")