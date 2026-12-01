#!/usr/bin/env bash
# Object Teacher: train the classifier with NVIDIA TAO (classification_pyt) in Docker, on GPU.
#
# One-time on the GPU machine:
#   docker login nvcr.io          (user: $oauthtoken, password: your NGC API key)
#   pip3 install pyyaml
#   weights: ml/pretrained/c_radio_v2_l.safetensors  (from huggingface.co/nvidia/C-RADIOv2-L)
#   dataset: unzip object_teacher_dataset.zip into ml/   (creates ml/data/train|val|test)
#
# Usage:
#   export TAO_TAG=<tag>                  # e.g. 6.0.0 -- see "tao info --verbose"
#   bash ml/docker/train.sh run1 --freeze # run 1: only the classification head
#   bash ml/docker/train.sh run2          # run 2: fine-tune the whole network
set -euo pipefail

NAME="${1:-run1}"
FREEZE="${2:-}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAO_TAG="${TAO_TAG:?Set TAO_TAG first, e.g. export TAO_TAG=6.0.0 (see: tao info --verbose)}"
IMAGE="nvcr.io/nvidia/tao/tao-toolkit:${TAO_TAG}-pyt"
SPEC="classification_pyt_${NAME}.yaml"

echo "== Checks =="
command -v docker >/dev/null || { echo "STOP: docker not found"; exit 1; }
nvidia-smi >/dev/null 2>&1 || { echo "STOP: no NVIDIA GPU/driver visible (nvidia-smi failed)"; exit 1; }
[ -d "$ROOT/ml/data/train" ] || { echo "STOP: ml/data/train missing - unzip the dataset into ml/"; exit 1; }
[ -f "$ROOT/ml/pretrained/c_radio_v2_l.safetensors" ] || {
  echo "STOP: ml/pretrained/c_radio_v2_l.safetensors missing (weights from nvidia/C-RADIOv2-L)"; exit 1; }
docker pull "$IMAGE" || { echo "STOP: cannot pull $IMAGE - run: docker login nvcr.io"; exit 1; }

echo "== Generating config $SPEC =="
python3 "$ROOT/ml/scripts/train.py" prepare --name "$NAME" $FREEZE
mkdir -p "$ROOT/ml/results/$NAME"

for ACTION in train evaluate export; do
  echo "== TAO classification_pyt $ACTION ($NAME) on GPU =="
  docker run --rm --gpus all --shm-size=16g \
    -v "$ROOT/ml/data:/workspace/data" \
    -v "$ROOT/ml/specs:/workspace/specs" \
    -v "$ROOT/ml/results:/workspace/results" \
    -v "$ROOT/ml/pretrained:/workspace/pretrained" \
    "$IMAGE" \
    classification_pyt "$ACTION" -e "/workspace/specs/${SPEC}" \
    2>&1 | tee -a "$ROOT/ml/results/${NAME}_${ACTION}.log"
done

echo "== Done =="
echo "Checkpoints and logs: ml/results/$NAME/"
echo "Exported model:       ml/results/$NAME/model.onnx"
echo "Next:                 python3 ml/scripts/evaluate.py --name $NAME"