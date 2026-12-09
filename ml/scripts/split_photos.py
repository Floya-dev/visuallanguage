"""Build fixed-size train/validation/test datasets from ml/raw/<class>/.

Source photos and crops from the same source are assigned to one split only.
When there are fewer source photos than requested samples, this script creates
augmented variants and records that distinction in dataset_manifest.json.
"""
import argparse
import hashlib
import json
import random
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import TypedDict

from PIL import Image, ImageEnhance, ImageOps

from common import DATA, IMG_EXT, RAW, SEED, is_downloaded_image

OWN_SIZE = 256
SPLITS = ("train", "val", "test")
DEFAULT_COUNTS = {"train": 7000, "val": 1500, "test": 1500}


class ClassManifest(TypedDict):
    source_photos: int
    source_groups: int
    train: int
    val: int
    test: int
    source_groups_by_split: dict[str, int]
    source_images_by_split: dict[str, int]
    augmented_samples_by_split: dict[str, int]


def source_group(path: Path) -> str:
    """Keep all crops from a downloaded source image together."""
    if is_downloaded_image(path):
        return path.stem.split("__")[0]
    return path.name.lower()


def source_kind(path: Path) -> str:
    return "downloaded" if is_downloaded_image(path) else "own"


def load_sources(raw_root: Path) -> dict[str, dict[str, list[Path]]]:
    """Read valid, non-identical images and group them by original source."""
    classes = {}
    seen: set[bytes] = set()
    for class_dir in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        groups = defaultdict(list)
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in IMG_EXT:
                continue
            try:
                digest = hashlib.md5(path.read_bytes()).digest()
                with Image.open(path) as image:
                    image.verify()
            except (OSError, ValueError):
                print(f"Skipping unreadable image: {path}")
                continue
            if digest in seen:
                continue
            seen.add(digest)
            groups[source_group(path)].append(path)
        classes[class_dir.name] = groups
    return classes


def split_sources(
    groups: dict[str, list[Path]], counts: dict[str, int], rng: random.Random
) -> dict[str, list[str]]:
    """Assign whole source groups to splits in approximately requested ratios."""
    keys = list(groups)
    if len(keys) < len(SPLITS):
        raise ValueError(
            f"Need at least {len(SPLITS)} distinct source photos to create "
            f"leak-free train/validation/test splits; found {len(keys)}."
        )

    rng.shuffle(keys)
    keys.sort(key=lambda key: len(groups[key]), reverse=True)
    assigned = {split: [] for split in SPLITS}
    assigned_counts = dict.fromkeys(SPLITS, 0)
    for key in keys:
        available = [split for split in SPLITS if not assigned[split]]
        if not available:
            available = list(SPLITS)
        split = min(
            available,
            key=lambda item: assigned_counts[item] / counts[item],
        )
        assigned[split].append(key)
        assigned_counts[split] += len(groups[key])
    return assigned


def prepare_image(path: Path, square: bool) -> Image.Image:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if square:
        fitted = ImageOps.contain(image, (OWN_SIZE, OWN_SIZE), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (OWN_SIZE, OWN_SIZE), (127, 127, 127))
        canvas.paste(
            fitted,
            ((OWN_SIZE - fitted.width) // 2, (OWN_SIZE - fitted.height) // 2),
        )
        image.close()
        return canvas
    image.thumbnail((640, 640), Image.Resampling.LANCZOS)
    return image


def save_sample(
    path: Path,
    destination: Path,
    square: bool,
    rng: random.Random | None = None,
) -> None:
    image = prepare_image(path, square)
    if rng is not None:
        if rng.random() < 0.5:
            image = ImageOps.mirror(image)
        image = image.rotate(
            rng.uniform(-12, 12),
            resample=Image.Resampling.BICUBIC,
            fillcolor=(127, 127, 127),
        )
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.8, 1.2))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.8, 1.2))
        image = ImageEnhance.Color(image).enhance(rng.uniform(0.8, 1.2))
    image.save(destination, format="JPEG", quality=92)
    image.close()


def populate_split(
    groups: dict[str, list[Path]],
    keys: list[str],
    destination: Path,
    count: int,
    class_name: str,
    split: str,
    rng: random.Random,
) -> tuple[int, int]:
    sources = [
        path
        for key in keys
        for path in groups[key]
    ]
    if not sources:
        raise ValueError(f"{class_name}/{split} has no original source photos.")
    source_count = min(len(sources), count)

    for index in range(count):
        source = sources[index % len(sources)]
        target = destination / f"{class_name}_{index:05d}.jpg"
        augment = index >= len(sources)
        save_sample(
            source,
            target,
            square=source_kind(source) == "own",
            rng=rng if augment else None,
        )
    return source_count, len(keys)


def build_dataset(
    raw_root: Path, data_root: Path, counts: dict[str, int]
) -> dict[str, ClassManifest]:
    if not raw_root.exists():
        raise FileNotFoundError(f"{raw_root} not found.")
    if any(counts[split] < 1 for split in SPLITS):
        raise ValueError("Each split count must be at least one.")

    source_classes = load_sources(raw_root)
    if not source_classes:
        raise ValueError("No class folders found in the raw image directory.")

    staging = Path(tempfile.mkdtemp(prefix="data_staging_", dir=data_root.parent))
    backup = None
    manifest: dict[str, ClassManifest] = {}
    try:
        for class_name, groups in source_classes.items():
            if len(groups) < len(SPLITS):
                raise ValueError(
                    f"{class_name}: found {len(groups)} distinct source photos; "
                    f"at least {len(SPLITS)} are required to keep splits separate."
                )
            rng = random.Random(f"{SEED}-{class_name}")
            assigned = split_sources(groups, counts, rng)
            class_manifest: ClassManifest = {
                "source_photos": sum(len(paths) for paths in groups.values()),
                "source_groups": len(groups),
                "train": counts["train"],
                "val": counts["val"],
                "test": counts["test"],
                "source_groups_by_split": {},
                "source_images_by_split": {},
                "augmented_samples_by_split": {},
            }
            for split in SPLITS:
                destination = staging / split / class_name
                destination.mkdir(parents=True, exist_ok=True)
                source_count, group_count = populate_split(
                    groups, assigned[split], destination, counts[split],
                    class_name, split, rng,
                )
                class_manifest["source_groups_by_split"][split] = group_count
                class_manifest["source_images_by_split"][split] = source_count
                class_manifest["augmented_samples_by_split"][split] = (
                    counts[split] - source_count
                )
            manifest[class_name] = class_manifest
            print(
                f"{class_name:6s} "
                f"train={counts['train']} val={counts['val']} test={counts['test']} "
                f"(original images: {class_manifest['source_photos']}; "
                f"generated variants: "
                f"{sum(class_manifest['augmented_samples_by_split'].values())})"
            )

        class_names = list(manifest)
        (staging / "classes.txt").write_text(
            "\n".join(class_names) + "\n", encoding="utf-8"
        )
        (staging / "labels.json").write_text(
            json.dumps(class_names, indent=2), encoding="utf-8"
        )
        (staging / "dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        attribution = raw_root / "commons_attribution.jsonl"
        if attribution.is_file():
            shutil.copy2(attribution, staging / "commons_attribution.jsonl")

        if data_root.exists():
            backup = Path(tempfile.mkdtemp(prefix="data_backup_", dir=data_root.parent))
            backup.rmdir()
            data_root.rename(backup)
        try:
            staging.rename(data_root)
        except OSError:
            if backup is not None and backup.exists():
                backup.rename(data_root)
            raise
        if backup is not None:
            shutil.rmtree(backup)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    totals = {
        split: sum(row[split] for row in manifest.values())
        for split in SPLITS
    }
    print(f"\n{len(manifest)} classes | samples: {totals}")
    print(
        "Note: counts include augmented variants; see "
        "dataset_manifest.json for original and generated sample counts."
    )
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-count", type=int, default=DEFAULT_COUNTS["train"])
    parser.add_argument("--val-count", type=int, default=DEFAULT_COUNTS["val"])
    parser.add_argument("--test-count", type=int, default=DEFAULT_COUNTS["test"])
    args = parser.parse_args()
    counts = {
        "train": args.train_count,
        "val": args.val_count,
        "test": args.test_count,
    }
    try:
        build_dataset(RAW, DATA, counts)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
