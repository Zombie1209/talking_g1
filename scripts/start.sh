#!/usr/bin/env bash
# One command to run everything: LLM server (if not already up) + voice assistant + dashboard.
cd "$(dirname "$0")/.."
if curl -s -m 2 http://127.0.0.1:8080/health | grep -q ok; then
  echo "[start] LLM server already running"
else
  echo "[start] starting LLM server (log: ~/models/llm_server.log)"
  nohup scripts/run_llm.sh > ~/models/llm_server.log 2>&1 &
  LLM_PID=$!
  trap '[ -n "$LLM_PID" ] && kill $LLM_PID 2>/dev/null' EXIT
  until curl -s -m 2 http://127.0.0.1:8080/health | grep -q ok; do
    if ! kill -0 "$LLM_PID" 2>/dev/null; then
      echo "[start] LLM server exited, see ~/models/llm_server.log" >&2
      tail -n 8 "$HOME/models/llm_server.log" >&2
      exit 1
    fi
    sleep 2
  done
fi
if active_model=$(curl -fsS -m 2 http://127.0.0.1:8080/v1/models | "$HOME/venvs/g1/bin/python" -c '
import json
import sys

try:
    model = json.load(sys.stdin)["data"][0]["id"]
except (ValueError, KeyError, IndexError, TypeError):
    sys.exit(1)
if not isinstance(model, str) or not model:
    sys.exit(1)
print(model)
' 2>/dev/null); then
  echo "[start] active LLM model: $active_model"
  requested_model=${G1_QWEN_GGUF:-${G1_LLM_MODEL:-}}
  if [[ -n "$requested_model" && "${active_model##*/}" != "${requested_model##*/}" ]]; then
    echo "[start] requested LLM model: $requested_model (server may report an alias)"
  fi
else
  echo "[start] could not identify the LLM model on port 8080"
fi
scripts/run_app.sh
