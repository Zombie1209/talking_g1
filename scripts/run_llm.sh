#!/usr/bin/env bash
# KazLLM on llama.cpp, fully offloaded to the Orin GPU.
export LD_LIBRARY_PATH=/usr/local/cuda-11.4/lib64:$HOME/src/llama.cpp/build/bin:$LD_LIBRARY_PATH
exec "$HOME/src/llama.cpp/build/bin/llama-server" \
  -m "$HOME/models/llm/checkpoints_llama8b_031224_18900-Q4_K_M.gguf" \
  -ngl 99 -c 4096 -fa on --host 127.0.0.1 --port 8080 --jinja "$@"
