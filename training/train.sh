#!/bin/sh
# Train ESP32 Clippy with esp32-ai's trainer (https://github.com/justinmclean/esp32-ai), then
# export it into firmware/model. The settings are the ones saved in the published model's
# checkpoints. Needs $ESP32AI (an esp32-ai checkout with its .venv), TinyStories prepared
# in $ESP32AI/data/tinystories/vocab-4096, and the exchanges prepared by prepare.py in
# $ESP32AI/data/clippy-ts/vocab-4096 with TinyStories' tokeniser:
#
#   $ESP32AI/.venv/bin/python training/prepare.py training/out/train.txt $ESP32AI/data/clippy-ts \
#       --tokenizer $ESP32AI/data/tinystories/vocab-4096/tokenizer.json
#   training/train.sh
set -e
: "${ESP32AI:?set ESP32AI to an esp32-ai checkout}"
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY="$ESP32AI/.venv/bin/python"
cd "$ESP32AI"
COMMON="--arm ple --vocab 4096 --d-model 128 --n-layers 6 --n-heads 4 --ple-dim 128 \
    --target-core 2500000 --seq-len 256"

# 1. English: TinyStories, 12,000 steps (about an hour on an M3 MacBook)
ESP32AI_ALIGN_EOT=0 ESP32AI_QAT_STEPS=0 PYTHONPATH=src $PY research/tinystories/train.py $COMMON \
    --batch-size 32 --steps 12000 --lr 1e-3 --warmup 200 --eval-every 1000 --tag clippy-base25

# 2. The character: the exchanges, 2,000 steps, the last 300 quantisation-aware (about 5 minutes)
ESP32AI_DATA=data/clippy-ts ESP32AI_ALIGN_EOT=0 ESP32AI_QAT_STEPS=300 \
ESP32AI_INIT=runs/ple-clippy-base25-s0.pt PYTHONPATH=src $PY research/tinystories/train.py $COMMON \
    --batch-size 16 --steps 2000 --lr 3e-4 --warmup 100 --eval-every 250 --tag clippy-ft25

# 3. Export to the device format. export.py writes artifacts/tinystories, so keep a copy of
#    whatever is there and put it back afterwards.
[ -d artifacts/tinystories ] && mv artifacts/tinystories artifacts/tinystories.keep
PYTHONPATH=src $PY -m research.tinystories.export ple-clippy-ft25-s0 \
    --tokenizer data/clippy-ts/vocab-4096/tokenizer.json
cp artifacts/tinystories/model.bin artifacts/tinystories/tokenizer.json "$HERE/firmware/model/"
rm -rf artifacts/tinystories
[ -d artifacts/tinystories.keep ] && mv artifacts/tinystories.keep artifacts/tinystories
echo "firmware/model/model.bin updated"
