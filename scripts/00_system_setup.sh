#!/usr/bin/env bash
# One-time system setup for the Jetson (needs sudo). Idempotent.
set -euo pipefail

sudo apt-get update
# Minimal CUDA stack for JetPack 5 (instead of the full nvidia-jetpack meta package, to save disk)
sudo apt-get install -y cuda-toolkit-11-4 libcudnn8 libcudnn8-dev
# Python 3.10 side by side with the system 3.8
sudo apt-get install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt-get update
sudo apt-get install -y python3.10 python3.10-venv python3.10-dev
# Build tools and audio libs
sudo apt-get install -y build-essential cmake git ninja-build portaudio19-dev libsndfile1 libasound2-dev pulseaudio-utils
sudo usermod -aG audio "$USER"

echo "--- verify"
/usr/local/cuda-11.4/bin/nvcc --version | tail -2
python3.10 --version
