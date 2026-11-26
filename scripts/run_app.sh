#!/usr/bin/env bash
# Voice assistant. Needs the LLM server (scripts/run_llm.sh) running first.
cd "$(dirname "$0")/.." && source scripts/env.sh
exec "$HOME/venvs/g1/bin/python" -u -m g1voice.app "$@"
