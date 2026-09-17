#!/usr/bin/env python3
"""Base (no fine-tune) tiny/medium WER on the new agent_instructions 5-min
held-out eval split (experiments/split_agent_instructions.py), as the
baseline reference for experiments/run_agent_instructions.py's results.

Usage:
    uv run experiments/eval_agent_instructions_baseline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT))

EVAL_MANIFEST = (
    REPO_ROOT
    / "data/generation/recordings/Abhinav Tushar/en-in/custom_agent_instructions/eval5min.jsonl"
)
MODELS = {
    "tiny": "moonshine-ai/moonshine-streaming-tiny",
    "medium": "moonshine-ai/moonshine-streaming-medium",
}
OUT_PATH = HERE / "results/agent_instructions_baseline.json"


def main():
    import torch
    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

    from moonshine_voice.lora.data import load_wave
    from moonshine_voice.lora.manifest import load_manifest
    from moonshine_voice.lora.train import corpus_wer, transcribe

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = load_manifest(str(EVAL_MANIFEST))
    waves = [load_wave(r.audio) for r in rows]
    refs = [r.text for r in rows]
    print(f"eval set: {len(rows)} clips from {EVAL_MANIFEST}")

    results = {}
    for name, model_id in MODELS.items():
        print(f"loading base {name} ({model_id})")
        processor = AutoProcessor.from_pretrained(model_id)
        model = MoonshineStreamingForConditionalGeneration.from_pretrained(model_id).to(device)
        hyps = transcribe(model, processor, waves, device, batch_size=16)
        wer = corpus_wer(refs, hyps)
        results[f"base-{name}"] = wer
        print(f"base-{name}: {wer:.2f}%")
        del model
        torch.cuda.empty_cache()

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
