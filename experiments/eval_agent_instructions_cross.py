#!/usr/bin/env python3
"""Do the agent_instructions-domain-matched adapters (run_agent_instructions.py,
lora_runs/agent_instructions/) forget the speaker's other registers, or do they
generalize back to them?

Earlier runs already showed cross-domain transfer failing in one direction (adapters
trained on conversational/news audio barely help on agent_instructions).
This checks the other direction: does training narrowly on agent_instructions
data regress WER on the conversational ("mixed") set the main sweep
was tuned against, and on the instruction/question sets used there? If it does,
domain-matched training bought a narrow win, not a genuinely voice-tuned
model. If it doesn't, these adapters may already be closer to "tuned to this
speaker" than "tuned to this vocabulary."

Same inference/scoring path as every other eval script in this project
(moonshine_voice.lora.train's transcribe() + corpus_wer()).

Resumable: re-running skips any run_id already in OUT_PATH.

Usage:
    uv run experiments/eval_agent_instructions_cross.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT))

RECORDINGS = REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in"
EVAL_MANIFESTS = {
    "conversational": RECORDINGS / "mixed/metadata.jsonl",
    "instruction": RECORDINGS / "instruction/metadata.jsonl",
    "question": RECORDINGS / "question/metadata.jsonl",
}
MODELS = {
    "tiny": "moonshine-ai/moonshine-streaming-tiny",
    "medium": "moonshine-ai/moonshine-streaming-medium",
}
CHECKPOINT_ROOT = REPO_ROOT / "lora_runs/agent_instructions"
VARIANTS = ["decoder", "decoder_encoder", "encoder_bottom"]
SEEDS = [0, 1, 2]
REPLAY_SUFFIXES = ["", "-rr0.8"]  # "" = replay_ratio 0.5 (packaged default)
ENCODER_BOTTOM_N = 2
RANK = 8
OUT_PATH = HERE / "results/eval_agent_instructions_cross.json"


def run_ids():
    for model in MODELS:
        for variant in VARIANTS:
            for seed in SEEDS:
                for suffix in REPLAY_SUFFIXES:
                    yield model, variant, f"{model}-{variant}-seed{seed}{suffix}"


def read_results() -> dict:
    if OUT_PATH.exists():
        return json.loads(OUT_PATH.read_text())
    return {}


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

    all_waves, all_refs, spans = [], [], {}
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

    results = read_results()
    processors = {}

    for model_name, model_id in MODELS.items():
        base_key = f"base-{model_name}"
        if base_key in results:
            print(f"skip {base_key}: already done")
        else:
            print(f"loading base {model_id}")
            processor = AutoProcessor.from_pretrained(model_id)
            processors[model_name] = processor
            model = MoonshineStreamingForConditionalGeneration.from_pretrained(model_id).to(device)
            hyps = transcribe(model, processor, all_waves, device, batch_size=16)
            results[base_key] = score(hyps)
            print(f"{base_key}: {results[base_key]}")
            OUT_PATH.write_text(json.dumps(results, indent=2))
            del model
            torch.cuda.empty_cache()

    for model_name, variant, run_id in run_ids():
        if run_id in results:
            print(f"skip {run_id}: already done")
            continue
        adapter_path = CHECKPOINT_ROOT / run_id / "adapter.safetensors"
        if not adapter_path.exists():
            print(f"skip {run_id}: no adapter.safetensors")
            continue
        if model_name not in processors:
            processors[model_name] = AutoProcessor.from_pretrained(MODELS[model_name])
        processor = processors[model_name]

        model = MoonshineStreamingForConditionalGeneration.from_pretrained(MODELS[model_name]).to(device)
        sites = add_lora(model, rank=RANK, variant=variant, encoder_bottom_n=ENCODER_BOTTOM_N)
        state = load_file(str(adapter_path))
        load_adapter_state(sites, state, device)
        hyps = transcribe(model, processor, all_waves, device, batch_size=16)
        results[run_id] = score(hyps)
        print(f"{run_id}: {results[run_id]}")
        OUT_PATH.write_text(json.dumps(results, indent=2))
        del model, sites, state
        torch.cuda.empty_cache()

    print(f"wrote {OUT_PATH}")
    cols = ["combined"] + list(subsets.keys())
    header = f"{'run':32s} " + " ".join(f"{c:>15s}" for c in cols)
    print(header)
    for name, r in results.items():
        print(f"{name:32s} " + " ".join(f"{r[c]:15.2f}" for c in cols))


if __name__ == "__main__":
    main()
