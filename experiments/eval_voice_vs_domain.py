#!/usr/bin/env python3
"""Score the voice-vs-domain isolation experiment's checkpoints
(run_sweep.py --experiment voice_lora / voice_full / voice_bottom_full)
against two eval sets they never trained on:

- "mixed": the main sweep's own 109-clip real conversational en-in set.
- "agent_instructions_5min": experiments/split_agent_instructions.py's
  held-out 5-minute agent_instructions slice (100 clips, informal
  Linux/technical-jargon utterances aimed at a coding agent).

These checkpoints were trained on real recorded *news-register* audio (the
same "general news data" as the "real" sweep) with replay_ratio=0 and a
lower --lr than any prior run (see run_sweep.py's SWEEPS["voice_lora"/
"voice_full"] docstring comment). None of that training data overlaps with
agent_instructions in vocabulary or register. If these checkpoints still
move agent_instructions WER, that is evidence of something more
speaker-general than domain-vocabulary exposure -- if they don't, domain
match remains the dominant lever (as experiments/README.md's "voice,
not domain" section already found for the replay=0.5/0.8 checkpoints).

Same inference/scoring path as every other eval script in this project
(moonshine_voice.lora.train's transcribe() + corpus_wer()).

Resumable: re-running skips any run_id already in OUT_PATH.

Usage:
    uv run experiments/eval_voice_vs_domain.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT))

from run_sweep import run_id as sweep_run_id  # noqa: E402

RECORDINGS = REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in"
EVAL_MANIFESTS = {
    "mixed": RECORDINGS / "mixed/metadata.jsonl",
    "agent_instructions_5min": RECORDINGS / "custom_agent_instructions/eval5min.jsonl",
}
MODELS = {
    "tiny": "moonshine-ai/moonshine-streaming-tiny",
    "medium": "moonshine-ai/moonshine-streaming-medium",
}
LORA_CHECKPOINT_ROOT = REPO_ROOT / "lora_runs/voice_lora"
FULL_CHECKPOINT_ROOT = REPO_ROOT / "lora_runs/voice_full"
BOTTOM_FULL_CHECKPOINT_ROOT = REPO_ROOT / "lora_runs/voice_bottom_full"
LORA_MODELS = ["tiny", "medium"]
LORA_VARIANTS = ["decoder", "decoder_encoder", "encoder_bottom"]
LORA_LR = 5e-5
FULL_MODELS = ["tiny"]
FULL_LR = 2e-5
BOTTOM_FULL_MODELS = ["tiny"]
BOTTOM_FULL_LR = 2e-5
# full-FT has no LoRA rank-8 subspace anchoring it, so unlike the LoRA arm
# (where replay=0/low-lr matched or beat replay>0 -- experiments/README.md
# "mechanism"), replay_ratio may matter a lot more here. Tested at both 0
# (collapsed badly, see eval below) and the packaged default 0.5.
FULL_RR05_LR = 2e-5
FULL_RR05_REPLAY = 0.5
# medium's encoder_bottom_full at the default encoder_bottom_n=2 only
# reached a seed0/seed1 partial result (16.15%/15.30% mixed WER, a much
# smaller win than tiny's) before being paused: 2/14 layers is a far
# shallower fraction of medium's depth (14%) than of tiny's (2/6 = 33%),
# so a depth-matched n was tried instead -- see run_sweep.py's
# DEFAULT_ENCODER_BOTTOM_N comment. 33% of medium's 14 layers ~= 5.
MEDIUM_BOTTOM_FULL_N = 5
SEEDS = [0, 1, 2]
REPLAY_RATIO = 0.0
ENCODER_BOTTOM_N = 2
RANK = 8
OUT_PATH = HERE / "results/eval_voice_vs_domain.json"


def checkpoint_runs():
    """Yield (model, variant, run_id, checkpoint_root, encoder_bottom_n) for
    every trained checkpoint this eval covers."""
    for model in LORA_MODELS:
        for variant in LORA_VARIANTS:
            for seed in SEEDS:
                rid = sweep_run_id(model, variant, None, seed, REPLAY_RATIO, LORA_LR)
                yield model, variant, rid, LORA_CHECKPOINT_ROOT, ENCODER_BOTTOM_N
    for model in FULL_MODELS:
        for seed in SEEDS:
            rid = sweep_run_id(model, "full", None, seed, REPLAY_RATIO, FULL_LR)
            yield model, "full", rid, FULL_CHECKPOINT_ROOT, ENCODER_BOTTOM_N
        for seed in SEEDS:
            rid = sweep_run_id(model, "full", None, seed, FULL_RR05_REPLAY, FULL_RR05_LR)
            yield model, "full", rid, FULL_CHECKPOINT_ROOT, ENCODER_BOTTOM_N
    for model in BOTTOM_FULL_MODELS:
        for seed in SEEDS:
            rid = sweep_run_id(model, "encoder_bottom_full", None, seed, REPLAY_RATIO, BOTTOM_FULL_LR)
            yield model, "encoder_bottom_full", rid, BOTTOM_FULL_CHECKPOINT_ROOT, ENCODER_BOTTOM_N
    for seed in SEEDS:
        rid = sweep_run_id(
            "medium", "encoder_bottom_full", None, seed, REPLAY_RATIO, BOTTOM_FULL_LR,
            MEDIUM_BOTTOM_FULL_N,
        )
        yield "medium", "encoder_bottom_full", rid, BOTTOM_FULL_CHECKPOINT_ROOT, MEDIUM_BOTTOM_FULL_N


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
            continue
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

    for model_name, variant, run_id, checkpoint_root, encoder_bottom_n in checkpoint_runs():
        if run_id in results:
            print(f"skip {run_id}: already done")
            continue
        adapter_path = checkpoint_root / run_id / "adapter.safetensors"
        if not adapter_path.exists():
            print(f"skip {run_id}: no adapter.safetensors")
            continue
        if model_name not in processors:
            processors[model_name] = AutoProcessor.from_pretrained(MODELS[model_name])
        processor = processors[model_name]

        model = MoonshineStreamingForConditionalGeneration.from_pretrained(MODELS[model_name]).to(device)
        sites = add_lora(model, rank=RANK, variant=variant, encoder_bottom_n=encoder_bottom_n)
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
    header = f"{'run':40s} " + " ".join(f"{c:>22s}" for c in cols)
    print(header)
    for name, r in results.items():
        print(f"{name:40s} " + " ".join(f"{r[c]:22.2f}" for c in cols))


if __name__ == "__main__":
    main()
