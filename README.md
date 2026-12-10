# Object Teacher

Point your phone camera at an object and instantly see and hear its name in a foreign
language. The app teaches vocabulary through visual learning, instead of only translating.

[![CodeQL](https://github.com/StudentTraineeCenter/visuallanguage/actions/workflows/github-code-scanning/codeql/badge.svg)](https://github.com/StudentTraineeCenter/visuallanguage/actions/workflows/github-code-scanning/codeql)

## How it works
1. The camera takes a photo of an object.
2. An image classifier (trained with NVIDIA TAO, served by Triton) recognizes it.
3. The app looks the label up in a JSON dictionary and speaks the word with text-to-speech.
4. Photos with their words can be saved to review later.

## Tech stack
Python · NVIDIA TAO Toolkit · TensorRT · NVIDIA Triton Inference Server · Docker ·
FastAPI · React Native · VisionCamera · Text-to-Speech

## Project structure
| Folder | Contents |
|---|---|
| `ml/scripts/` | dataset preparation, training and evaluation |
| `ml/specs/` | NVIDIA TAO training configurations |
| `ml/raw/`, `ml/data/` | downloaded source photos and generated datasets (not committed) |
| `assets/` | JSON dictionary for translating labels |

## Status
- [x] Dataset pipeline (15 classes, train/val/test split)
- [x] Training and evaluation scripts
- [ ] First trained model
- [ ] Triton deployment
- [ ] Mobile app prototype

## Data
### Build the image dataset

The downloader can collect images from Open Images and Wikimedia Commons into `ml/raw/<class>/`. Open Images photos are saved as centered object crops using their bounding-box annotations. Commons searches use class-specific terms, require the class name in the file title or categories, and accept only public-domain or Creative Commons licenses that allow adaptations (CC0, CC BY, or CC BY-SA); dimensions, obvious collages/illustrations, and near-duplicates are filtered. Commons results are still candidates, not guaranteed single-object photos, so review them before training. Commons attribution and license records are saved to `ml/raw/commons_attribution.jsonl`.

From the project root, run:

```powershell
python -m pip install fiftyone Pillow numpy
python ml\scripts\download_photos.py cat --sources commons --per-class 10
python ml\scripts\download_photos.py --sources commons --per-class 10000
python ml\scripts\download_photos.py --sources open-images --per-class 10000 --oversample 6 --delete-originals
python ml\scripts\split_photos.py --train-count 7000 --val-count 1500 --test-count 1500
python ml\scripts\package_dataset.py
python ml\scripts\verify_projekt.py
```

Run the 10-image cat command first to check internet/API access and verify that the downloaded files appear in `ml/raw/cat/`. Then run Commons and Open Images separately. Each source resumes from already saved downloaded photos, so rerunning either command continues toward the per-class target. Downloads can take a long time; the Open Images downloader streams large annotation CSVs and processes source photos in batches. `--delete-originals` removes only temporary Open Images downloads; your own files and saved crops remain. Commons has varied search coverage and neither source guarantees 10,000 suitable unique photos for every class; the downloader reports any shortfall rather than fabricating additional images.

If running this script from a different checkout, pass `--raw-dir` with the full path to that checkout's `ml/raw` folder. This selects the destination explicitly, independent of the current terminal directory.

To include your own photos, place them in the matching class folder, for example `ml/raw/cat/own_cat_01.jpg` or `ml/raw/bag/bag_000.jpg`. Common JPG, PNG, and BMP files are supported; personal files are kept in the dataset regardless of their filename. They are fitted into a square without cropping off the edges, and their source files are left untouched. For best classification quality, use clear photos where the named object is prominent and not obscured.

To produce exactly **7,000 train, 1,500 validation, and 1,500 test samples per class**, run:

```powershell
python ml\scripts\split_photos.py --train-count 7000 --val-count 1500 --test-count 1500
```

This makes the requested file counts even when `ml/raw` has fewer than 10,000 independent photos: it assigns each source photo to only one split, then creates augmented variants within that split. These variants are not new photographs. The manifest at `ml/data/dataset_manifest.json` records original source-image and augmented-sample counts for every split; validation/test metrics may be optimistic when there are few original photos. For reliable evaluation, collect many more distinct photos, especially for validation and test. Your originals in `ml/raw` are never modified. The prepared dataset ZIP is written to `ml/dist/object_teacher_dataset.zip`.

Open Images annotation data is distributed under CC BY; images retain their source licenses. Wikimedia Commons image license and attribution details are retained in the dataset package.