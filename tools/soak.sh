#!/bin/bash
# Restart the board, send a model and run the test lines, N times; one summary line a round.
# Usage: tools/soak.sh [rounds] [model.bin] [port] [--first]   (--first: one reply a round)
cd "$(dirname "$0")/.."
N="${1:-10}"
MODEL="${2:-firmware/model/model.bin}"
PORT="${3:-$(ls /dev/cu.usbmodem* 2>/dev/null | head -1)}"
FIRST="${4:-}"
ESPTOOL="$HOME/.platformio/packages/tool-esptool/esptool"
PY="$HOME/.platformio/penv/bin/python"
mkdir -p soak
for i in $(seq 1 "$N"); do
  perl -e 'alarm 60; exec @ARGV' "$ESPTOOL" --chip esp32s3 --port "$PORT" --after hard-reset read-mac >/dev/null 2>&1
  sleep 4
  perl -e 'alarm 300; exec @ARGV' "$PY" -u tools/run_timing.py "$PORT" "$MODEL" $FIRST > "soak/round$i.txt" 2>&1
  echo "round $i: $(grep -E '^=== [0-9]|^--- |^>>> the board|^BAD|^FATAL|Guru|panic|abort' "soak/round$i.txt" | head -2 | tr '\n' ' ')"
done
