#!/usr/bin/env bash
# Pushes an exported+quantized Moonshine streaming model to the Adapt app's
# model library on a connected device/emulator, so the app picks it up
# without a rebuild. Adapt supports multiple named models (see the Models
# screen in the app); this gives a model a folder name, which the app shows
# as its display name until you rename it from within the app.
#
# Usage:
#   ./push_model.sh path/to/exported-model-dir my-model-name
#
# The source directory should contain (see ../../README.org and
# moonshine_voice.lora.export):
#   encoder.ort  adapter.ort  cross_kv.ort  decoder_kv.ort
#   streaming_config.json  tokenizer.bin
# plus the frontend graph, in either of two shapes ModelRepository.kt
# accepts: a single frontend.ort, or the frontend.model.ort +
# frontend.weights.ort pair moonshine.ai's own catalog now publishes (see
# quantize-streaming-model.sh's split-model-weights.py step in the moonshine
# repo -- this repo's own export/quantize pipeline produces the split shape
# too once quantized).
set -euo pipefail

SRC_DIR="${1:?Usage: push_model.sh <local-model-dir> <model-name>}"
NAME="${2:?Usage: push_model.sh <local-model-dir> <model-name>}"
PKG="xyz.lepisma.adapt"
DEST="/sdcard/Android/data/$PKG/files/models/$NAME"

REQUIRED_FILES=(encoder.ort adapter.ort cross_kv.ort decoder_kv.ort streaming_config.json tokenizer.bin)
for f in "${REQUIRED_FILES[@]}"; do
    if [ ! -f "$SRC_DIR/$f" ]; then
        echo "Missing $f in $SRC_DIR" >&2
        exit 1
    fi
done

if [ -f "$SRC_DIR/frontend.ort" ]; then
    : # single-file shape, present
elif [ -f "$SRC_DIR/frontend.model.ort" ] && [ -f "$SRC_DIR/frontend.weights.ort" ]; then
    : # split shape, both halves present
else
    echo "Missing frontend.ort (or frontend.model.ort + frontend.weights.ort) in $SRC_DIR" >&2
    exit 1
fi

adb shell mkdir -p "$DEST"
adb push "$SRC_DIR"/. "$DEST"/
echo "Pushed model files to $DEST"
echo "Restart the Adapt app (or open Models and back out) to pick it up."
