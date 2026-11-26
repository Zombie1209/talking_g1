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
    kill -0 $LLM_PID 2>/dev/null || { echo "[start] LLM server exited, see ~/models/llm_server.log"; exit 1; }
    sleep 2
  done
fi
scripts/run_app.sh
