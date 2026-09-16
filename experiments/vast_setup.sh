#!/usr/bin/env bash
# One-time environment setup for running experiments/run_sweep.py on a
# rented vast.ai GPU box. Run ON THE REMOTE instance, from the repo root,
# after code + data have been copied over (see vast_sync.sh push).
#
# Usage (on the remote):
#   cd adapt && bash experiments/vast_setup.sh
set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

# torch's triton backend JIT-compiles a small C extension the first time a
# model actually runs (not at import time), so a minimal image can pass
# `uv sync` and even `torch.cuda.is_available()` cleanly and still blow up
# hours later on the first real forward pass with "Failed to find C
# compiler". Seen on nvidia/cuda:*-runtime images, which don't ship gcc.
if ! command -v gcc >/dev/null 2>&1; then
    echo "no gcc found -- installing build-essential (needed for torch/triton's runtime JIT compile)"
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends build-essential
fi

uv sync

# uv's resolver sometimes doesn't pull in the nvidia-*-cu12 CUDA runtime
# wheels that the cu126 torch build's own metadata declares as
# dependencies (seen locally, see data/synthetic/README.md for the same
# quirk) -- so check and patch it up rather than assuming it's fine.
if ! uv run python -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    echo "torch.cuda.is_available() is False after 'uv sync' -- installing the missing nvidia-*-cu12 runtime wheels"
    uv pip install \
        nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-cupti-cu12 \
        nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 \
        nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-cusparselt-cu12 \
        nvidia-nccl-cu12 nvidia-nvtx-cu12 nvidia-nvjitlink-cu12
fi

uv run python -c "
import torch
assert torch.cuda.is_available(), 'still no CUDA after installing nvidia-*-cu12 wheels -- check the driver/image'
print('CUDA OK:', torch.cuda.get_device_name(0), '-', round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), 'GiB')
"

if [ ! -f data/synthetic/en-in/metadata.jsonl ]; then
    echo "warning: data/synthetic/en-in/metadata.jsonl not found -- did vast_sync.sh push run?" >&2
fi
if [ ! -f "data/generation/recordings/Abhinav Tushar/adapt/en-in/metadata.jsonl" ]; then
    echo "warning: eval recordings not found -- did vast_sync.sh push run?" >&2
fi

echo "setup done. Run the sweep with something like:"
echo "  uv run experiments/run_sweep.py --batch-size 32 --no-gradient-checkpointing"
