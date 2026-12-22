#!/usr/bin/env bash
# Downloads the non-gated models into ~/models. Safe to re-run (curl -C - resumes).
set -euo pipefail
M=${MODELS_DIR:-$HOME/models}
mkdir -p "$M"/{stt/kk-turbo,stt/turbo,stt/gigaam-multilingual,tts/kk,tts/ru,tts/en}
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
# GigaAM multilingual CTC, offline int8 CPU export for sherpa-onnx
GIGA=$HF/i2z1/gigaam-multilingual-ctc-onnx-int8/resolve/main
for f in model.int8.onnx tokens.txt; do
  dest="$M/stt/gigaam-multilingual/$f"
  if [[ ! -s "$dest" || -n ${FORCE:-} ]]; then
    curl -fL -C - --retry 5 -o "$dest.part" "$GIGA/$f"
    mv "$dest.part" "$dest"
  fi
done
# Piper voices
P=$HF/rhasspy/piper-voices/resolve/main
get $P/kk/kk_KZ/issai/high/kk_KZ-issai-high.onnx      "$M/tts/kk/kk_KZ-issai-high.onnx"
get $P/kk/kk_KZ/issai/high/kk_KZ-issai-high.onnx.json "$M/tts/kk/kk_KZ-issai-high.onnx.json"
get $P/ru/ru_RU/ruslan/medium/ru_RU-ruslan-medium.onnx      "$M/tts/ru/ru_RU-ruslan-medium.onnx"
get $P/ru/ru_RU/ruslan/medium/ru_RU-ruslan-medium.onnx.json "$M/tts/ru/ru_RU-ruslan-medium.onnx.json"
get $P/en/en_US/bryce/medium/en_US-bryce-medium.onnx      "$M/tts/en/en_US-bryce-medium.onnx"
get $P/en/en_US/bryce/medium/en_US-bryce-medium.onnx.json "$M/tts/en/en_US-bryce-medium.onnx.json"
echo done
