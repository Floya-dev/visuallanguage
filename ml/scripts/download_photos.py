"""Download reusable, object-focused images from Open Images and Wikimedia Commons.

  python ml/scripts/download_photos.py --sources open-images,commons --per-class 10000 --delete-originals
  python ml/scripts/download_photos.py cat --sources commons --per-class 30

Downloaded images are counted towards --per-class; personal photos are left untouched.
Commons images are license-filtered and attributed, but still need human quality review.
"""
import argparse
import csv
import html
import json
import random
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import fiftyone as fo
import numpy as np
from PIL import Image
from fiftyone.utils.aws import download_public_s3_files

from common import RAW, is_downloaded_image, is_open_images_crop

DATASET_DIR = Path(fo.config.dataset_zoo_dir) / "open-images-v7"
CLASS_DESCRIPTIONS_URL = (
    "https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv"
)
ANNOTATION_URLS = {
    "train": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
}

# ---- quality settings (loosen them if a class ends up with too few images) ----
OUT_SIZE = 256        # saved crops are 256x256 squares
MARGIN = 1.2          # crop = object box x 1.2: object in the middle, a little context around it
MIN_SIDE = 128        # object must be at least this many pixels wide AND high in the source photo
MAX_ASPECT = 3.0      # skip extremely long or flat boxes
MAX_OTHER = 0.10      # skip if another labeled object covers more than 10% of the crop
MAX_PER_IMAGE = 2     # at most 2 crops per source photo (diversity)
DEDUP_BITS = 5        # near-duplicate = perceptual hashes differ in <= 5 of 64 bits
ALLOW_OCCLUDED = False
IMAGE_BATCH_SIZE = 200
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
COMMONS_USER_AGENT = (
    "ObjectTeacherDatasetBuilder/1.0 "
    "(https://github.com/v1v1anka/object-teacher)"
)
COMMONS_MIN_SIDE = 400
COMMONS_PAGE_SIZE = 50
COMMONS_SEARCH_TERMS = {
    "bag": ["backpack", "handbag", "suitcase"],
    "bed": ["bed"],
    "bird": ["bird", "birds", "avian"],
    "book": ["book"],
    "cat": ["cat", "cats", "feline"],
    "chair": ["chair"],
    "cup": ["cup", "mug"],
    "dog": ["dog", "dogs", "canine"],
    "horse": ["horse", "horses"],
    "lamp": ["lamp"],
    "pants": ["trousers", "trouser", "pants", "jeans"],
    "shirt": ["shirt", "shirts", "t-shirt", "tee shirt"],
    "shoe": ["shoe", "shoes", "footwear", "sneaker"],
    "table": ["table"],
    "tree": ["tree", "trees"],
}
COMMONS_ATTRIBUTION = RAW / "commons_attribution.jsonl"
# -------------------------------------------------------------------------------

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
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass
class Detection:
    label: str
    bounding_box: tuple
    attributes: dict


def ensure_source_file(path, url):
    """Download a source file atomically so partial files are never used."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size:
        return

    temporary = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(url) as response, temporary.open("wb") as target:
            shutil.copyfileobj(response, target, length=1024 * 1024)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_class_descriptions():
    path = DATASET_DIR / "train" / "metadata" / "classes.csv"
    ensure_source_file(path, CLASS_DESCRIPTIONS_URL)
    with path.open(newline="", encoding="utf-8") as source:
        return {class_id: name for class_id, name in csv.reader(source)}


def annotation_path(split):
    path = DATASET_DIR / split / "labels" / "detections.csv"
    ensure_source_file(path, ANNOTATION_URLS[split])
    return path


def collect_candidate_ids(targets, splits, class_descriptions):
    """Stream each annotation file once to find candidate images for all targets."""
    label_to_classes = defaultdict(set)
    for cls in targets:
        for label in CLASSES[cls]:
            class_ids = {
                class_id for class_id, name in class_descriptions.items()
                if name == label
            }
            if not class_ids:
                raise ValueError(f"Open Images has no class description for {label!r}")
            for class_id in class_ids:
                label_to_classes[class_id].add(cls)

    candidates = {
        split: {cls: set() for cls in targets}
        for split in splits
    }
    for split in splits:
        path = annotation_path(split)
        print(f"Scanning {split} annotations for requested classes ...")
        with path.open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                matched_classes = label_to_classes.get(row["LabelName"])
                if matched_classes:
                    image_id = row["ImageID"]
                    for cls in matched_classes:
                        candidates[split][cls].add(image_id)
    return candidates


def select_image_ids(candidate_ids, limit):
    image_ids = list(candidate_ids)
    random.SystemRandom().shuffle(image_ids)
    return image_ids[:limit]


def load_selected_annotations(path, selected_ids, class_descriptions):
    """Stream annotations again, retaining rows only for selected source images."""
    annotations = defaultdict(list)
    flag_columns = ("IsGroupOf", "IsDepiction", "IsTruncated", "IsOccluded")
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            image_id = row["ImageID"]
            if image_id not in selected_ids:
                continue
            x_min, x_max = float(row["XMin"]), float(row["XMax"])
            y_min, y_max = float(row["YMin"]), float(row["YMax"])
            attributes = {name: row.get(name, "0") == "1" for name in flag_columns}
            annotations[image_id].append(
                Detection(
                    label=class_descriptions.get(row["LabelName"], row["LabelName"]),
                    bounding_box=(x_min, y_min, x_max - x_min, y_max - y_min),
                    attributes=attributes,
                )
            )
    return annotations


def download_selected_images(image_ids, split):
    data_dir = DATASET_DIR / split / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    urls = {
        f"s3://open-images-dataset/{split}/{image_id}.jpg":
        str(data_dir / f"{image_id}.jpg")
        for image_id in image_ids
        if not (data_dir / f"{image_id}.jpg").is_file()
    }
    if urls:
        download_public_s3_files(urls, num_workers=4, overwrite=False)
    return data_dir


def flag(det, name):
    """Read an Open Images yes/no attribute (IsGroupOf, IsOccluded, ...)."""
    return bool(det.attributes.get(name, False))


def to_px(rel_box, W, H):
    x, y, w, h = rel_box
    return (x * W, y * H, (x + w) * W, (y + h) * H)


def inter_area(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0)


def square_crop(box, W, H):
    """Square around the object, object kept in the middle. None if that is impossible."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    side = min(max(bw, bh) * MARGIN, W, H)
    if side < max(bw, bh) * 1.02:                         # object does not fit with a margin
        return None
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = min(max(cx - side / 2, 0), W - side)
    top = min(max(cy - side / 2, 0), H - side)
    if abs(cx - (left + side / 2)) > 0.08 * side or abs(cy - (top + side / 2)) > 0.08 * side:
        return None                                       # object would be off-center
    return (left, top, left + side, top + side)


def dhash(img):
    g = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def is_duplicate(hashes, n, h):
    if n == 0:
        return False
    diff = (hashes[:n] ^ np.uint64(h)).view(np.uint8).reshape(-1, 8)
    return bool((POP[diff].sum(axis=1) <= DEDUP_BITS).any())


def check_box(det, box, all_boxes, W, H):
    """Returns (reason_to_skip, None) or (None, crop_box)."""
    if flag(det, "IsGroupOf") or flag(det, "IsDepiction"):
        return "group_or_drawing", None
    if flag(det, "IsTruncated") or (flag(det, "IsOccluded") and not ALLOW_OCCLUDED):
        return "occluded_or_cut_off", None
    bw, bh = box[2] - box[0], box[3] - box[1]
    if bw < MIN_SIDE or bh < MIN_SIDE:
        return "too_small", None
    if max(bw / bh, bh / bw) > MAX_ASPECT:
        return "odd_shape", None
    crop = square_crop(box, W, H)
    if crop is None:
        return "cannot_center", None
    crop_area = (crop[2] - crop[0]) * (crop[3] - crop[1])
    for other, other_box in all_boxes:
        if other is det:
            continue
        if inter_area(crop, other_box) / crop_area > MAX_OTHER:
            return "other_object_in_crop", None
    return None, crop


def count_existing(out, per_class):
    """Count downloaded images from supported sources and hash them for deduplication."""
    hashes = np.zeros(per_class + 1, dtype=np.uint64)
    saved = 0
    for f in sorted(out.iterdir()):
        if not is_downloaded_image(f):
            continue
        if saved < per_class:
            with Image.open(f) as im:
                hashes[saved] = dhash(im)
        saved += 1
    return hashes, saved


def commons_license(info):
    """Allow only public-domain or Creative Commons licenses permitting adaptations."""
    metadata = info.get("extmetadata", {})
    short_name = metadata.get("LicenseShortName", {}).get("value", "").strip()
    license_url = metadata.get("LicenseUrl", {}).get("value", "").strip()
    lower_name = short_name.lower()
    lower_url = license_url.lower()
    if "public domain" in lower_name or lower_name.startswith("pd-"):
        return short_name or "Public domain", license_url
    parsed = urllib.parse.urlparse(lower_url)
    if "cc0" in lower_name or (
        parsed.netloc == "creativecommons.org"
        and parsed.path.startswith(("/publicdomain/zero/", "/licenses/zero/"))
    ):
        return short_name or "CC0", license_url
    allowed_paths = (
        "/licenses/by/",
        "/licenses/by-sa/",
        "/licenses/zero/",
    )
    if parsed.netloc == "creativecommons.org" and parsed.path.startswith(allowed_paths):
        return short_name, license_url
    return None


def commons_search(search_term, continuation=None):
    params = {
        "action": "query",
        "list": "search",
        "srnamespace": 6,
        "srlimit": COMMONS_PAGE_SIZE,
        "srsearch": f'filetype:bitmap "{search_term}"',
        "format": "json",
    }
    if continuation:
        params["sroffset"] = continuation
    url = f"{COMMONS_API}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(
        url, headers={"User-Agent": COMMONS_USER_AGENT}
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                search_result = json.load(response)
            search_items = search_result.get("query", {}).get("search", [])
            if not search_items:
                return {"query": {"pages": []}, "continue": {}}
            page_ids = "|".join(str(item["pageid"]) for item in search_items)
            details = urllib.parse.urlencode({
                "action": "query",
                "pageids": page_ids,
                "prop": "imageinfo|categories",
                "iiprop": "url|size|extmetadata",
                "iiurlwidth": 1200,
                "cllimit": 50,
                "format": "json",
            })
            detail_request = urllib.request.Request(
                f"{COMMONS_API}?{details}",
                headers={"User-Agent": COMMONS_USER_AGENT},
            )
            with urllib.request.urlopen(detail_request, timeout=60) as response:
                detail_result = json.load(response)
            return {
                "query": detail_result.get("query", {}),
                "continue": {
                    "gsroffset": search_result.get("continue", {}).get("sroffset")
                },
            }
        except urllib.error.HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Commons search failed for {search_term!r}")


def commons_matches_class(page, cls):
    """Require the target object word in a file title or its Commons categories."""
    title = page.get("title", "").replace("_", " ")
    categories = " ".join(
        category.get("title", "").replace("_", " ")
        for category in page.get("categories", [])
    )
    haystack = f"{title} {categories}".lower()
    excluded_terms = (
        "collage", "montage", "poster", "drawing", "illustration", "diagram",
        "logo", "icon", "map", "painting", "sculpture", "statue", "multiple",
        "group", "collection", "several", "person", "people", "human", "humans",
        "man", "men", "woman", "women", "girl", "boy", "child", "children",
        "with", "and",
    )
    if any(
        re.search(rf"(?<!\w){re.escape(term)}(?!\w)", haystack)
        for term in excluded_terms
    ):
        return False
    return any(
        re.search(rf"(?<!\w){re.escape(term.lower())}(?!\w)", haystack)
        for term in COMMONS_SEARCH_TERMS[cls]
    )


def save_commons_image(page, info, cls, out):
    page_id = str(page["pageid"])
    url = info.get("thumburl") or info.get("url")
    if not url:
        return None
    width, height = int(info.get("width", 0)), int(info.get("height", 0))
    if min(width, height) < COMMONS_MIN_SIDE or max(width, height) / min(width, height) > 3:
        return None

    license_info = commons_license(info)
    if license_info is None:
        return None

    target = out / f"commons_{page_id}.jpg"
    temporary = target.with_suffix(".jpg.part")
    request = urllib.request.Request(url, headers={"User-Agent": COMMONS_USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = response.read()
        with Image.open(BytesIO(payload)) as source:
            source.verify()
        with Image.open(BytesIO(payload)) as source:
            image = source.convert("RGB")
            image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
            image.save(temporary, format="JPEG", quality=92)
            image.close()
        temporary.replace(target)
    except (OSError, ValueError, urllib.error.URLError):
        if temporary.exists():
            temporary.unlink()
        return None

    metadata = info.get("extmetadata", {})
    title = page.get("title", "")
    attribution = {
        "class": cls,
        "filename": target.name,
        "title": title,
        "commons_page": (
            "https://commons.wikimedia.org/wiki/"
            + urllib.parse.quote(title.replace(" ", "_"))
        ),
        "file_url": info.get("descriptionurl", ""),
        "artist": metadata.get("Artist", {}).get("value", ""),
        "credit": metadata.get("Credit", {}).get("value", ""),
        "license": license_info[0],
        "license_url": license_info[1],
    }
    return target, attribution


def record_commons_attribution(attribution):
    COMMONS_ATTRIBUTION.parent.mkdir(parents=True, exist_ok=True)
    with COMMONS_ATTRIBUTION.open("a", encoding="utf-8") as manifest:
        manifest.write(json.dumps(attribution, ensure_ascii=False) + "\n")


def process_commons_class(cls, per_class):
    """Supplement a class with attributed, adaptation-permitting Commons images."""
    out = RAW / cls
    out.mkdir(parents=True, exist_ok=True)
    hashes, saved = count_existing(out, per_class)
    print(f"\n=== Wikimedia Commons {cls}: have {saved}, target {per_class} ===")
    seen_page_ids = {
        path.stem.removeprefix("commons_")
        for path in out.glob("commons_*.jpg")
    }
    stats = Counter()

    for search_term in COMMONS_SEARCH_TERMS[cls]:
        continuation = None
        while saved < per_class:
            result = commons_search(search_term, continuation)
            pages = result.get("query", {}).get("pages", {})
            if isinstance(pages, dict):
                pages = pages.values()
            for page in pages:
                page_id = str(page.get("pageid", ""))
                if not page_id or page_id in seen_page_ids:
                    continue
                seen_page_ids.add(page_id)
                if not commons_matches_class(page, cls):
                    stats["class_not_confirmed_in_title_or_category"] += 1
                    continue
                image_info = page.get("imageinfo", [])
                if not image_info:
                    stats["missing_image_info"] += 1
                    continue
                info = image_info[0]
                if commons_license(info) is None:
                    stats["license_not_allowed"] += 1
                    continue
                saved_image = save_commons_image(page, info, cls, out)
                if saved_image is None:
                    stats["quality_or_download_failure"] += 1
                    continue
                path, attribution = saved_image
                with Image.open(path) as image:
                    image_hash = dhash(image)
                if is_duplicate(hashes, saved, image_hash):
                    path.unlink()
                    stats["near_duplicate"] += 1
                    continue
                record_commons_attribution(attribution)
                hashes[saved] = image_hash
                saved += 1
                if saved % 500 == 0:
                    print(f"  {cls}: {saved} saved ...")
                if saved >= per_class:
                    break

            next_offset = result.get("continue", {}).get("gsroffset")
            if not next_offset or next_offset == continuation or saved >= per_class:
                break
            continuation = next_offset
            time.sleep(0.1)

    print(f"{cls}: {saved} downloaded images. Commons filters: {dict(stats.most_common(6))}")
    return saved


def process_class(
    cls,
    per_class,
    oversample,
    delete_originals,
    splits,
    candidates,
    class_descriptions,
):
    labels = CLASSES[cls]
    out = RAW / cls
    out.mkdir(parents=True, exist_ok=True)

    hashes, saved = count_existing(out, per_class)
    print(f"\n=== {cls} ({', '.join(labels)}): have {saved}, want {per_class} ===")
    stats = Counter()

    for split in splits:
        if saved >= per_class:
            break
        needed = per_class - saved
        limit = max(needed, int(needed * oversample))
        image_ids = select_image_ids(candidates[split][cls], limit)
        if not image_ids:
            continue
        print(
            f"  {cls}/{split}: checking {len(image_ids)} candidate photos "
            f"in batches of {IMAGE_BATCH_SIZE}"
        )
        image_id_set = set(image_ids)
        path = annotation_path(split)
        annotations = load_selected_annotations(
            path, image_id_set, class_descriptions
        )
        for offset in range(0, len(image_ids), IMAGE_BATCH_SIZE):
            if saved >= per_class:
                break
            batch = image_ids[offset:offset + IMAGE_BATCH_SIZE]
            data_dir = download_selected_images(batch, split)
            try:
                for image_id in batch:
                    if saved >= per_class:
                        break
                    dets = annotations.get(image_id)
                    if not dets:
                        continue
                    filepath = data_dir / f"{image_id}.jpg"
                    try:
                        with Image.open(filepath) as source:
                            img = source.convert("RGB")
                            W, H = img.size
                    except (OSError, ValueError):
                        stats["unreadable_photo"] += 1
                        continue

                    boxes = [(d, to_px(d.bounding_box, W, H)) for d in dets]
                    taken = 0
                    for k, (det, box) in enumerate(boxes):
                        if det.label not in labels:
                            continue
                        if taken >= MAX_PER_IMAGE or saved >= per_class:
                            break
                        reason, crop = check_box(det, box, boxes, W, H)
                        if reason:
                            stats[reason] += 1
                            continue
                        target = out / f"oi_{image_id}__{k}.jpg"
                        if target.exists():
                            continue
                        tile = img.crop(tuple(int(round(v)) for v in crop)).resize(
                            (OUT_SIZE, OUT_SIZE), Image.Resampling.LANCZOS
                        )
                        h = dhash(tile)
                        if is_duplicate(hashes, saved, h):
                            stats["near_duplicate"] += 1
                            continue
                        tile.save(target, quality=90)
                        hashes[saved] = h
                        saved += 1
                        taken += 1
                        if saved % 500 == 0:
                            print(f"  {cls}: {saved} saved ...")
                    img.close()
            finally:
                if delete_originals:
                    for image_id in batch:
                        try:
                            (data_dir / f"{image_id}.jpg").unlink()
                        except FileNotFoundError:
                            pass

    print(f"{cls}: {saved} crops (wanted {per_class}).  Skipped: {dict(stats.most_common(6))}")
    if saved < per_class:
        print("  -> fewer than wanted. Try --max-other 0.25, --allow-occluded, or --min-side 96.")
    return saved


def main():
    global MIN_SIDE, MAX_OTHER, ALLOW_OCCLUDED, RAW, COMMONS_ATTRIBUTION
    ap = argparse.ArgumentParser()
    ap.add_argument("classes", nargs="*", help="class names (default: all 15)")
    ap.add_argument("--per-class", type=int, default=10000)
    ap.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW,
        help="output class folders (default: this project's ml/raw)",
    )
    ap.add_argument(
        "--sources",
        default="open-images,commons",
        help="comma-separated sources: open-images,commons (default: both)",
    )
    ap.add_argument("--oversample", type=float, default=6.0, help="source photos requested = still-needed x this")
    ap.add_argument("--splits", default="train,validation,test", help="Open Images splits to draw from")
    ap.add_argument("--min-side", type=int, default=MIN_SIDE)
    ap.add_argument("--max-other", "--max-foreign", dest="max_other", type=float, default=MAX_OTHER,
                    help="skip crops where another labeled object covers more than this fraction")
    ap.add_argument("--allow-occluded", action="store_true")
    ap.add_argument("--delete-originals", action="store_true", help="free disk space after each class")
    args = ap.parse_args()
    MIN_SIDE, MAX_OTHER, ALLOW_OCCLUDED = args.min_side, args.max_other, args.allow_occluded
    RAW = args.raw_dir.expanduser().resolve()
    COMMONS_ATTRIBUTION = RAW / "commons_attribution.jsonl"

    if args.per_class < 1:
        ap.error("--per-class must be at least 1")
    if args.oversample <= 0:
        ap.error("--oversample must be greater than 0")
    if not 0 <= args.max_other <= 1:
        ap.error("--max-other must be between 0 and 1")
    if args.min_side < 1:
        ap.error("--min-side must be at least 1")

    targets = args.classes or list(CLASSES)
    bad = [c for c in targets if c not in CLASSES]
    if bad:
        raise SystemExit(f"Unknown class(es): {bad}. Valid: {list(CLASSES)}")
    sources = [source.strip() for source in args.sources.split(",") if source.strip()]
    invalid_sources = [source for source in sources if source not in {"open-images", "commons"}]
    if not sources or invalid_sources:
        ap.error(f"unknown or empty --sources value: {invalid_sources or args.sources!r}")
    splits = args.splits.split(",")
    invalid_splits = [s for s in splits if s not in {"train", "validation", "test"}]
    if invalid_splits:
        ap.error(f"unknown split(s): {invalid_splits}")

    print(f"Settings: raw-dir={RAW}, per-class={args.per_class}, "
          f"oversample={args.oversample}, splits={splits}, "
          f"min-side={MIN_SIDE}, max-other={MAX_OTHER}, allow-occluded={ALLOW_OCCLUDED}, "
          f"sources={sources}")
    if "open-images" in sources:
        class_descriptions = load_class_descriptions()
        candidates = collect_candidate_ids(targets, splits, class_descriptions)
        for cls in targets:
            process_class(
                cls, args.per_class, args.oversample, args.delete_originals, splits,
                candidates, class_descriptions,
            )
    if "commons" in sources:
        for cls in targets:
            process_commons_class(cls, args.per_class)

    totals = {
        cls: count_existing(RAW / cls, args.per_class)[1]
        for cls in targets
    }
    print("\n=== SUMMARY ===")
    for c, n in totals.items():
        print(f"  {c:6s} {n:6d}")
    incomplete = {c: n for c, n in totals.items() if n < args.per_class}
    if incomplete:
        details = ", ".join(f"{c}: {n}/{args.per_class}" for c, n in incomplete.items())
        raise SystemExit(f"Could not meet the requested count for {len(incomplete)} class(es): {details}")


if __name__ == "__main__":
    main()