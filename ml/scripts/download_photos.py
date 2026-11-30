from pathlib import Path

import sys
import fiftyone as fo
import fiftyone.zoo as foz
from PIL import Image

RAW = Path("ml/raw")
PER_CLASS = 70      # photos wanted per class
MIN_SIDE = 120      # skip objects smaller than this (pixels)

# your folder name -> Open Images label(s)
CLASSES = {
    "bag":   ["Handbag", "Backpack"],
    "bed":   ["Bed"],
    "bird":  ["Bird"],
    "book":  ["Book"],
    "cat":   ["Cat"],
    "chair": ["Chair"],
    "cup":   ["Coffee cup", "Mug"],
    "dog":   ["Dog"],
    "horse": ["Horse"],
    "lamp":  ["Lamp"],
    "pants": ["Trousers", "Jeans"],
    "shirt": ["Shirt"],
    "shoe":  ["Footwear"],
    "table": ["Table"],
    "tree":  ["Tree"],
}

# optional: python ml/scripts/download_photos.py cat dog  -> only those classes
if len(sys.argv) > 1:
    CLASSES = {k: v for k, v in CLASSES.items() if k in sys.argv[1:]}

def flag(det, name):
    """Read an Open Images yes/no attribute (e.g. IsGroupOf) in either storage style."""
    value = getattr(det, name, None)
    if value is None:
        attr = det.attributes.get(name)
        value = getattr(attr, "value", attr)
    return bool(value)


for folder, labels in CLASSES.items():
    out = RAW / folder
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {folder} ===")
    try:
        name = f"oi_{folder}"
        if fo.dataset_exists(name):
            fo.delete_dataset(name)
        ds = foz.load_zoo_dataset(
            "open-images-v7",
            split="train",
            label_types=["detections"],
            classes=labels,
            max_samples=PER_CLASS * 3,
            shuffle=True,
            seed=7,
            dataset_name=name,
        )
    except Exception as e:
        print(f"FAILED {folder}: {e}")
        continue

    # find the field that holds the boxes, whatever it is called
    det_fields = list(ds.get_field_schema(embedded_doc_type=fo.Detections).keys())
    if not det_fields:
        print(f"FAILED {folder}: no detection field. Fields are: {list(ds.get_field_schema().keys())}")
        continue
    field = det_fields[0]

    saved = 0
    for sample in ds:
        if saved >= PER_CLASS:
            break
        dets = sample[field]
        if dets is None:
            continue

        best, best_area = None, 0
        for d in dets.detections:
            if d.label not in labels:
                continue
            if flag(d, "IsGroupOf") or flag(d, "IsDepiction"):
                continue
            x, y, w, h = d.bounding_box
            if w * h > best_area:
                best, best_area = (x, y, w, h), w * h
        if best is None:
            continue

        img = Image.open(sample.filepath).convert("RGB")
        W, H = img.size
        x, y, w, h = best
        pad_x, pad_y = w * 0.1, h * 0.1
        left = max(0, int((x - pad_x) * W))
        top = max(0, int((y - pad_y) * H))
        right = min(W, int((x + w + pad_x) * W))
        bottom = min(H, int((y + h + pad_y) * H))
        if right - left < MIN_SIDE or bottom - top < MIN_SIDE:
            continue

        img.crop((left, top, right, bottom)).save(out / f"{folder}_{saved:03d}.jpg", quality=92)
        saved += 1

    print(f"{folder}: saved {saved} photos")

print("\nDONE. Check the counts above.")