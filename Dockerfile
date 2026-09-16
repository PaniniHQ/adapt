# Pre-baked vast.ai training image for this repo.
#
# Bakes in the slow, rarely-changing part of experiments/vast_setup.sh: apt
# packages + a `uv sync`'d venv (torch, cuDNN/cuBLAS/NCCL/etc., moonshine-voice).
# Those CUDA wheels alone are ~2.5GB and have taken 15-45+ minutes to download
# fresh on a rented GPU depending on the host's real (not advertised) bandwidth
# -- see experiments/README.md's vast.ai notes. Building this once and pushing
# it to a registry turns that into a single `docker pull` on every future
# rental instead of a from-scratch download each time.
#
# Deliberately does NOT bake in this repo's own code or data -- those change
# every session and still travel via experiments/vast_sync.sh (git-tracked
# code is small; recorded audio is gitignored, personal, and must be rsynced
# regardless). Rebuild this image only when pyproject.toml/uv.lock change.
#
# Build (from repo root):
#   docker build -t adapt-train:latest .
#
# Push (after `docker login` to whichever registry -- Docker Hub, GHCR, etc.):
#   docker tag adapt-train:latest <registry>/<you>/adapt-train:latest
#   docker push <registry>/<you>/adapt-train:latest
#
# Use on vast.ai: pass --image <registry>/<you>/adapt-train:latest to
# `vastai create instance`, then skip straight to `vast_sync.sh push` +
# `uv run experiments/run_*.py` -- vast_setup.sh's apt-get/uv-sync steps
# become no-ops (fast) since everything's already present, but it's still
# safe to run (idempotent) as a sanity check.

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

# build-essential: torch's triton backend JIT-compiles a small C extension
# on first real forward pass (not at import time), and this base image has
# no compiler by default -- see experiments/vast_setup.sh's matching comment
# for the exact failure this avoids ("Failed to find C compiler").
# curl/git/ca-certificates: uv's installer and its git-based deps.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential curl git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /root/adapt

# Only what `uv sync` needs to resolve/install -- not the source tree, so
# code edits don't invalidate this (expensive) layer. README.org is listed
# as pyproject.toml's `readme` field, so uv's metadata validation wants it
# present even though nothing in it affects dependency resolution.
COPY pyproject.toml uv.lock README.org ./
RUN uv sync

CMD ["/bin/bash"]
