#!/usr/bin/env bash
# Downloads the non-gated models into ~/models. Safe to re-run (curl -C - resumes).
set -euo pipefail
M=${MODELS_DIR:-$HOME/models}
mkdir -p "$M"/{stt/kk-turbo,stt/turbo,tts/kk,tts/ru,tts/en}
get() { # url dest
  [ -s "$2" ] && [ -z "${FORCE:-}" ] && { echo "have $2"; return; }
  curl -fL -C - --retry 5 -o "$2" "$1"
}
HF=https://huggingface.co
# Kazakh fine-tuned Whisper large-v3-turbo (CTranslate2 fp16)
for f in config.json model.bin preprocessor_config.json tokenizer.json vocabulary.json; do
  get $HF/d1nagul00/kazakh-whisper-turbo-ct2-fp16/resolve/main/$f "$M/stt/kk-turbo/$f"; done
# Stock Whisper large-v3-turbo for ru/en and language detection
for f in config.json model.bin preprocessor_config.json tokenizer.json vocabulary.json; do
  get $HF/deepdml/faster-whisper-large-v3-turbo-ct2/resolve/main/$f "$M/stt/turbo/$f"; done
# Piper voices
P=$HF/rhasspy/piper-voices/resolve/main
get $P/kk/kk_KZ/issai/high/kk_KZ-issai-high.onnx      "$M/tts/kk/kk_KZ-issai-high.onnx"
get $P/kk/kk_KZ/issai/high/kk_KZ-issai-high.onnx.json "$M/tts/kk/kk_KZ-issai-high.onnx.json"
get $P/ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx      "$M/tts/ru/ru_RU-irina-medium.onnx"
get $P/ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx.json "$M/tts/ru/ru_RU-irina-medium.onnx.json"
get $P/en/en_US/lessac/medium/en_US-lessac-medium.onnx      "$M/tts/en/en_US-lessac-medium.onnx"
get $P/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json "$M/tts/en/en_US-lessac-medium.onnx.json"
echo done
