import hashlib
import json
import random
import shutil
import sys

from PIL import Image

from common import DATA, DICTIONARY, IMG_EXT, RAW, SEED, SPLIT

MAX_SIDE = 640
MIN_PER_CLASS = 10

# cs, es, de, fr  (used only for keys missing in assets/dictionary.json)
TRANSLATIONS = {
    "bag": ("taška", "bolso", "Tasche", "sac"),
    "bed": ("postel", "cama", "Bett", "lit"),
    "bird": ("pták", "pájaro", "Vogel", "oiseau"),
    "book": ("kniha", "libro", "Buch", "livre"),
    "cat": ("kočka", "gato", "Katze", "chat"),
    "chair": ("židle", "silla", "Stuhl", "chaise"),
    "cup": ("hrnek", "taza", "Tasse", "tasse"),
    "dog": ("pes", "perro", "Hund", "chien"),
    "horse": ("kůň", "caballo", "Pferd", "cheval"),
    "lamp": ("lampa", "lámpara", "Lampe", "lampe"),
    "pants": ("kalhoty", "pantalones", "Hose", "pantalon"),
    "shirt": ("košile", "camisa", "Hemd", "chemise"),
    "shoe": ("bota", "zapato", "Schuh", "chaussure"),
    "table": ("stůl", "mesa", "Tisch", "table"),
    "tree": ("strom", "árbol", "Baum", "arbre"),
}


def load_clean(path):
    """Open an image, convert to RGB, shrink. Returns None if the file is broken."""
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        return im
    except Exception:
        return None


def main():
    if not RAW.exists():
        sys.exit("ml/raw/ not found. Put one folder per class in it first.")
    random.seed(SEED)
    if DATA.exists():
        shutil.rmtree(DATA)

    classes, manifest, seen = [], {}, set()
    for class_dir in sorted(p for p in RAW.iterdir() if p.is_dir()):
        name = class_dir.name
        good = []
        for f in sorted(class_dir.iterdir()):
            if f.suffix.lower() not in IMG_EXT:
                continue
            digest = hashlib.md5(f.read_bytes()).hexdigest()
            if digest in seen:                      # identical file: avoid train/test leakage
                continue
            img = load_clean(f)
            if img is None:
                print(f"  broken file skipped: {f.name}")
                continue
            seen.add(digest)
            good.append(img)

        if len(good) < MIN_PER_CLASS:
            print(f"SKIPPED {name}: {len(good)} usable photos (need {MIN_PER_CLASS})")
            continue

        random.shuffle(good)
        n = len(good)
        n_test = max(1, round(n * SPLIT[2]))
        n_val = max(1, round(n * SPLIT[1]))
        parts = {
            "test": good[:n_test],
            "val": good[n_test:n_test + n_val],
            "train": good[n_test + n_val:],
        }
        for split, imgs in parts.items():
            dest = DATA / split / name
            dest.mkdir(parents=True, exist_ok=True)
            for i, img in enumerate(imgs):
                img.save(dest / f"{name}_{i:04d}.jpg", quality=92)

        manifest[name] = {k: len(v) for k, v in parts.items()}
        classes.append(name)
        print(name, manifest[name])

    if not classes:
        sys.exit("No usable classes found.")

    # class list (alphabetical = the order TAO uses) + manifest
    (DATA / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    (DATA / "labels.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
    (DATA / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # label -> language dictionary (keys must equal the class names)
    DICTIONARY.parent.mkdir(parents=True, exist_ok=True)
    dictionary = json.loads(DICTIONARY.read_text(encoding="utf-8")) if DICTIONARY.exists() else {}
    for c in classes:
        if c not in dictionary:
            tr = TRANSLATIONS.get(c, ("", "", "", ""))
            dictionary[c] = dict(zip(("en", "cs", "es", "de", "fr"), (c,) + tr))
            if c not in TRANSLATIONS:
                print(f"  NOTE: fill in translations for '{c}' in assets/dictionary.json")
    DICTIONARY.write_text(json.dumps(dictionary, ensure_ascii=False, indent=2), encoding="utf-8")

    totals = {s: sum(m[s] for m in manifest.values()) for s in ("train", "val", "test")}
    print(f"\n{len(classes)} classes | images: {totals}")


if __name__ == "__main__":
    main()