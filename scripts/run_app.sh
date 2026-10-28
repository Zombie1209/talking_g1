#!/usr/bin/env bash
# Voice assistant. Needs the LLM server (scripts/run_llm.sh) running first.
cd "$(dirname "$0")/.." && source scripts/env.sh
export G1_MIC=${G1_MIC:-Samsung}
exec "$HOME/venvs/g1/bin/python" -u -m g1voice.app "$@"
