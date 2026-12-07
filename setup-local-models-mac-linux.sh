#!/usr/bin/env sh
set -eu
command -v ollama >/dev/null 2>&1 || { echo "Install Ollama first."; exit 1; }
ollama pull qwen3-vl:8b
ollama pull qwen3:14b
ollama pull qwen3:8b
echo "Local models are ready."
