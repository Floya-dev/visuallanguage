from pathlib import Path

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

    saved = 0
    for sample in ds:
        if saved >= PER_CLASS:
            break
        if sample.detections is None:
            continue

        best, best_area = None, 0
        for d in sample.detections.detections:
            if d.label not in labels:
                continue
            group = d.attributes.get("IsGroupOf")
            depiction = d.attributes.get("IsDepiction")
            if (group and group.value) or (depiction and depiction.value):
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