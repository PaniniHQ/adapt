#!/usr/bin/env python3
"""WER of base medium and the medium LoRA core-grid (3 variants x 5 data
sizes, from lora_runs/sweep_real, real-audio-trained, replay_ratio=0.5
default) on a new held-out eval set: the "instruction" + "question" +
"custom_agent_instructions" recorded datasets combined, treated as a
second eval set distinct from the conversational "mixed" set the sweep
itself was tuned against.

Same inference/scoring path as eval_baseline.py (moonshine_voice.lora.train's
transcribe() + corpus_wer()).

Usage:
    uv run experiments/eval_instruction_question.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT))

BASE_MODEL = "moonshine-ai/moonshine-streaming-medium"
RECORDINGS = REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in"
EVAL_MANIFESTS = {
    "instruction": RECORDINGS / "instruction/metadata.jsonl",
    "question": RECORDINGS / "question/metadata.jsonl",
    "agent_instructions": RECORDINGS / "custom_agent_instructions/metadata.jsonl",
}
SWEEP_REAL = REPO_ROOT / "lora_runs/sweep_real"
CORE_GRID = [
    f"medium-{variant}-{minutes}min"
    for variant in ("decoder", "decoder_encoder", "encoder_bottom")
    for minutes in (2, 5, 10, 15, 20)
]
ENCODER_BOTTOM_N = 2
RANK = 8
OUT_PATH = HERE / "results/eval_instruction_question.json"


def main():
    import torch
    from safetensors.torch import load_file
    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

    from lora_encoder_adapter import add_lora, load_adapter_state
    from moonshine_voice.lora.data import load_wave
    from moonshine_voice.lora.manifest import load_manifest
    from moonshine_voice.lora.train import corpus_wer, transcribe

    device = "cuda" if torch.cuda.is_available() else "cpu"

    subsets = {}
    for name, path in EVAL_MANIFESTS.items():
        rows = load_manifest(str(path))
        subsets[name] = {"waves": [load_wave(r.audio) for r in rows], "refs": [r.text for r in rows]}
        print(f"{name}: {len(rows)} clips from {path}")

    all_waves = []
    all_refs = []
    spans = {}
    for name, subset in subsets.items():
        start = len(all_waves)
        all_waves += subset["waves"]
        all_refs += subset["refs"]
        spans[name] = (start, len(all_waves))
    print(f"combined: {len(all_waves)} clips")

    def score(hyps):
        result = {"combined": corpus_wer(all_refs, hyps)}
        for name, (start, end) in spans.items():
            result[name] = corpus_wer(all_refs[start:end], hyps[start:end])
        return result

    results = {}

    print(f"loading base {BASE_MODEL}")
    processor = AutoProcessor.from_pretrained(BASE_MODEL)
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(BASE_MODEL).to(device)
    hyps = transcribe(model, processor, all_waves, device, batch_size=16)
    results["base-medium"] = score(hyps)
    print(f"base-medium: {results['base-medium']}")
    del model
    torch.cuda.empty_cache()

    for run_id in CORE_GRID:
        run_dir = SWEEP_REAL / run_id
        adapter_path = run_dir / "adapter.safetensors"
        if not adapter_path.exists():
            print(f"skip {run_id}: no adapter.safetensors")
            continue
        _, variant, minutes_tag = run_id.split("-")
        model = MoonshineStreamingForConditionalGeneration.from_pretrained(BASE_MODEL).to(device)
        sites = add_lora(model, rank=RANK, variant=variant, encoder_bottom_n=ENCODER_BOTTOM_N)
        state = load_file(str(adapter_path))
        load_adapter_state(sites, state, device)
        hyps = transcribe(model, processor, all_waves, device, batch_size=16)
        results[run_id] = score(hyps)
        print(f"{run_id}: {results[run_id]}")
        del model, sites, state
        torch.cuda.empty_cache()

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"wrote {OUT_PATH}")

    cols = ["combined"] + list(subsets.keys())
    header = f"{'run':30s} " + " ".join(f"{c:>18s}" for c in cols)
    print(header)
    for name, r in results.items():
        print(f"{name:30s} " + " ".join(f"{r[c]:18.2f}" for c in cols))


if __name__ == "__main__":
    main()
