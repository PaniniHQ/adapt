#!/usr/bin/env python3
"""Bake a saved adapter.safetensors (LoRA or full-rank) back into a plain
save_pretrained checkpoint dir, for checkpoints trained via run_sweep.py
(which deletes the "adapted" merged export train_adapter() produces, to save
disk -- see run_sweep.py's run_one() comment) rather than train_lora_encoder.py
directly (which keeps it). moonshine_voice.lora.export needs a plain
from_pretrained-able directory, not a base model + adapter delta.

Usage:
    uv run experiments/merge_checkpoint.py \\
        --model moonshine-ai/moonshine-streaming-tiny \\
        --variant encoder_bottom_full --encoder-bottom-n 6 \\
        --adapter lora_runs/voice_bottom_full/tiny-encoder_bottom_full-all-rr0-lr2e-05-ebn6/adapter.safetensors \\
        --output-dir lora_runs/voice_bottom_full/tiny-encoder_bottom_full-all-rr0-lr2e-05-ebn6/adapted
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--encoder-bottom-n", type=int, default=2)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    if args.output_dir.exists() and (args.output_dir / "model.safetensors").exists():
        print(f"skip merge: {args.output_dir} already has model.safetensors")
        return

    import torch
    from safetensors.torch import load_file
    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

    from lora_encoder_adapter import add_lora, load_adapter_state, merge_and_restore

    model = MoonshineStreamingForConditionalGeneration.from_pretrained(args.model)
    processor = AutoProcessor.from_pretrained(args.model)
    sites = add_lora(model, rank=args.rank, variant=args.variant, encoder_bottom_n=args.encoder_bottom_n)
    state = load_file(str(args.adapter))
    load_adapter_state(sites, state, "cpu")
    merge_and_restore(model, sites)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"wrote merged checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()
