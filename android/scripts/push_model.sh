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
#   frontend.ort  encoder.ort  adapter.ort  cross_kv.ort  decoder_kv.ort
#   streaming_config.json  tokenizer.bin
set -euo pipefail

SRC_DIR="${1:?Usage: push_model.sh <local-model-dir> <model-name>}"
NAME="${2:?Usage: push_model.sh <local-model-dir> <model-name>}"
PKG="xyz.lepisma.adapt"
DEST="/sdcard/Android/data/$PKG/files/models/$NAME"

REQUIRED_FILES=(frontend.ort encoder.ort adapter.ort cross_kv.ort decoder_kv.ort streaming_config.json tokenizer.bin)
for f in "${REQUIRED_FILES[@]}"; do
    if [ ! -f "$SRC_DIR/$f" ]; then
        echo "Missing $f in $SRC_DIR" >&2
        exit 1
    fi
done

adb shell mkdir -p "$DEST"
adb push "$SRC_DIR"/. "$DEST"/
echo "Pushed model files to $DEST"
echo "Restart the Adapt app (or open Models and back out) to pick it up."
