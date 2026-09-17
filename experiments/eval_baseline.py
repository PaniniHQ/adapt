#!/usr/bin/env python3
"""WER of the unmodified pretrained models (no LoRA), using the exact same
inference/scoring path run_sweep.py's --eval uses (moonshine_voice.lora.
train's transcribe() + corpus_wer(), i.e. full-precision HF
model.generate(), not the exported/quantized ONNX runtime evaluate_asr.py
and README.org's baseline table use).

Exists because the two pipelines disagree: a LoRA run that ends up keeping
its step-0 (untrained) checkpoint -- e.g. tiny-decoder at every data size in
the real-audio sweep -- reports eval_wer well below README.org's "no
fine-tune" baseline for the same model on the same eval set (42.78% vs.
53.73% for tiny-streaming), because it's a different inference
implementation of the same architecture, not a different model. This script
measures that same-pipeline floor directly instead of inferring it from
best_step==0 runs, so sweep results have an honest baseline to compare
against.

Usage:
    uv run experiments/eval_baseline.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent

MODELS = {
    "tiny": "moonshine-ai/moonshine-streaming-tiny",
    "medium": "moonshine-ai/moonshine-streaming-medium",
}

EVAL_MANIFEST = REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in/mixed/metadata.jsonl"
OUT_PATH = HERE / "results/baseline_wer_same_pipeline.json"


def main():
    import torch
    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

    from moonshine_voice.lora.data import load_wave
    from moonshine_voice.lora.manifest import load_manifest
    from moonshine_voice.lora.train import corpus_wer, transcribe

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = load_manifest(str(EVAL_MANIFEST))
    print(f"scoring {len(rows)} clips from {EVAL_MANIFEST}")
    waves = [load_wave(r.audio) for r in rows]
    refs = [r.text for r in rows]

    results = {}
    for name, model_id in MODELS.items():
        print(f"loading {model_id}")
        model = MoonshineStreamingForConditionalGeneration.from_pretrained(model_id).to(device)
        processor = AutoProcessor.from_pretrained(model_id)
        hyps = transcribe(model, processor, waves, device, batch_size=16)
        wer = corpus_wer(refs, hyps)
        print(f"{name}-streaming: {wer:.2f}% WER (same-pipeline baseline, no fine-tune)")
        results[name] = wer
        del model, processor
        torch.cuda.empty_cache()

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
