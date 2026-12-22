#!/usr/bin/env bash
# Local GGUF on llama.cpp, fully offloaded to the Orin GPU.
export LD_LIBRARY_PATH=/usr/local/cuda-11.4/lib64:$HOME/src/llama.cpp/build/bin:$LD_LIBRARY_PATH
model="${G1_LLM_MODEL:-$HOME/models/llm/checkpoints_llama8b_031224_18900-Q4_K_M.gguf}"
if [[ -n ${G1_QWEN_GGUF:-} ]]; then
  model="$G1_QWEN_GGUF"
fi
if [[ ! -f "$model" || ! -r "$model" ]]; then
  echo "[llm] model file is missing or unreadable: $model" >&2
  exit 1
fi
exec "$HOME/src/llama.cpp/build/bin/llama-server" \
  -m "$model" \
  -ngl 99 -c 4096 -np 1 -fa on --host 127.0.0.1 --port 8080 --jinja --reasoning off "$@"
