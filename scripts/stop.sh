#!/usr/bin/env bash
# Stops the voice assistant and the LLM server.
pkill -f "python -u -m [g]1voice" && echo "assistant stopped" || echo "assistant was not running"
pkill -f "[l]lama-server" && echo "LLM server stopped" || echo "LLM server was not running"
