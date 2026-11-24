# Object Teacher

Point your phone camera at an object and instantly see and hear its name in a foreign
language. The app teaches vocabulary through visual learning, instead of only translating.

![checks](https://github.com/v1v1anka/object-teacher/actions/workflows/checks.yml/badge.svg)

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
| `server/` | Triton model repository, API gateway, docker-compose |
| `app/` | React Native mobile app |
| `assets/` | JSON dictionary for translating labels |

## Status
- [x] Dataset pipeline (15 classes, train/val/test split)
- [x] Training and evaluation scripts
- [ ] First trained model
- [ ] Triton deployment
- [ ] Mobile app prototype

## Data
Training images come from the Open Images dataset (CC BY).