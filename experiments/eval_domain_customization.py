#!/usr/bin/env python3
"""Score Moonshine's runtime domain-customization feature (context passage /
keyterms word list -- see
https://moonshine-voice.readthedocs.io/en/latest/models/domain-customization/)
on top of the voice-vs-domain isolation experiment's tiny checkpoints.

This is a genuinely different eval path from every other script in
experiments/: "context"/"keyterms" only exist in the compiled ONNX runtime
(moonshine_voice.transcriber.Transcriber), not the HF transformers
generate() path eval_voice_vs_domain.py etc. use. See
experiments/export_runtime_model.py and experiments/merge_checkpoint.py for
how each checkpoint gets to a Transcriber-loadable .ort directory.

Two domain-customization variants, both built from
data/generation/recordings/Abhinav Tushar/en-in/custom_agent_instructions/
train.jsonl (the agent_instructions *training* split -- eval5min.jsonl, the
held-out slice actually scored here, is never read for this):

1. "context": every train-split transcript concatenated into one passage,
   passed as the runtime's free-text `context` option. The runtime's own
   tokenizer-driven extraction (default cap 200 terms) picks the jargon out
   of it -- see CONTEXT_TEXT below.
2. "keyterms": a curated list of the technical/jargon tokens in that same
   training text (xinitrc, tauri, gradle, ollama, ...), passed as the
   runtime's `keyterms` option. Deliberately does NOT include "fdroid" --
   that word only appears in eval5min.jsonl (the held-out eval set), never
   in train.jsonl, so its presence in the eval set is a genuine
   generalization check on the *kind* of jargon this word list teaches, not
   a word the model was ever told about directly.

Rows scored (7 models/configs x 2 eval sets = 14 WER cells):
  base-tiny                              (no fine-tune, no customization)
  tiny-decoder-lora   x {none, context, keyterms}
  tiny-encoder_bottom_full x {none, context, keyterms}

Resumable: re-running skips any (model, config) already in OUT_PATH.

Usage:
    uv run experiments/eval_domain_customization.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent

RECORDINGS = REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in"
EVAL_MANIFESTS = {
    "mixed": RECORDINGS / "mixed/metadata.jsonl",
    "agent_instructions_5min": RECORDINGS / "custom_agent_instructions/eval5min.jsonl",
}
TRAIN_MANIFEST = RECORDINGS / "custom_agent_instructions/train.jsonl"

RUNTIME_MODELS_ROOT = HERE / "results/runtime_models"
MODEL_DIRS = {
    "base-tiny": RUNTIME_MODELS_ROOT / "base-tiny",
    "tiny-decoder-lora": RUNTIME_MODELS_ROOT / "tiny-decoder-lora",
    "tiny-encoder_bottom_full": RUNTIME_MODELS_ROOT / "tiny-encoder_bottom_full",
    # decoder LoRA trained ON TOP of the already voice-tuned (full-encoder)
    # checkpoint, using custom_agent_instructions/train.jsonl (domain-matched,
    # not the unrelated-register news audio the other two arms used) --
    # answers "does decoder tuning on top of the voice-tuned encoder help?"
    "tiny-decoder-on-encoder_full": RUNTIME_MODELS_ROOT / "tiny-decoder-on-encoder_full",
    # same as above but replay_ratio=0 (matching the encoder's own voice-tuning
    # recipe) instead of the packaged default 0.5 -- does the decoder LoRA
    # need a replay anchor here, given the encoder underneath it was already
    # voice-tuned with none at all?
    "tiny-decoder-on-encoder_full-rr0": RUNTIME_MODELS_ROOT / "tiny-decoder-on-encoder_full-rr0",
}
# base-tiny also gets context/keyterms: a control for the user's hypothesis
# that voice-tuning first and domain-customizing on top of it beats applying
# the same text-only customization to an untuned model.
CONFIGS_BY_MODEL = {
    "base-tiny": ["none", "context", "keyterms"],
    "tiny-decoder-lora": ["none", "context", "keyterms"],
    "tiny-encoder_bottom_full": ["none", "context", "keyterms"],
    "tiny-decoder-on-encoder_full": ["none", "context", "keyterms"],
    "tiny-decoder-on-encoder_full-rr0": ["none", "context", "keyterms"],
}

# Hand-curated from a read-through of train.jsonl's 238 clips: Linux/dev
# jargon, project/tool names, and India-specific abbreviations that a
# general-domain ASR model has never seen. Deliberately excludes "fdroid"
# (eval5min.jsonl only, see module docstring).
KEYTERMS = [
    "xinitrc", "freshrss", "chromium", "jetpack compose", "tauri", "sqlite",
    "gradle", "ollama", "cpulimit", "NER", "APK", "emacs", "helm", "rust",
    "keystore", "lockfile", "webtimeline", "JVM", "uv", "video-linux",
    "manjaro", "prime", "pgportal", "RTI", "writerdeck", "OTP",
    "android studio", "org-mode", "display hat mini", "pi zero",
]

OUT_PATH = HERE / "results/eval_domain_customization.json"


def build_context_text() -> str:
    rows = [json.loads(line) for line in TRAIN_MANIFEST.read_text().splitlines() if line.strip()]
    return " ".join(r["text"] for r in rows)


def read_results() -> dict:
    if OUT_PATH.exists():
        return json.loads(OUT_PATH.read_text())
    return {}


def main():
    from moonshine_voice import load_wav_file
    from moonshine_voice.lora.manifest import load_manifest
    from moonshine_voice.lora.train import corpus_wer
    from moonshine_voice.moonshine_api import ModelArch
    from moonshine_voice.transcriber import Transcriber

    context_text = build_context_text()
    keyterms_str = ",".join(KEYTERMS)
    print(f"context text: {len(context_text.split())} words from {TRAIN_MANIFEST}")
    print(f"keyterms ({len(KEYTERMS)}): {keyterms_str}")

    subsets = {}
    for name, path in EVAL_MANIFESTS.items():
        rows = load_manifest(str(path))
        subsets[name] = {"rows": rows, "refs": [r.text for r in rows]}
        print(f"{name}: {len(rows)} clips from {path}")

    all_refs, spans = [], {}
    for name, subset in subsets.items():
        start = len(all_refs)
        all_refs += subset["refs"]
        spans[name] = (start, len(all_refs))

    def score(hyps):
        result = {"combined": corpus_wer(all_refs, hyps)}
        for name, (start, end) in spans.items():
            result[name] = corpus_wer(all_refs[start:end], hyps[start:end])
        return result

    def transcribe_all(transcriber):
        hyps = []
        for subset in subsets.values():
            for row in subset["rows"]:
                audio, sr = load_wav_file(row.audio)
                out = transcriber.transcribe_without_streaming(audio, sr)
                hyps.append(" ".join(line.text for line in out.lines).strip())
        return hyps

    options_by_config = {
        "none": {},
        "context": {"context": context_text},
        "keyterms": {"keyterms": keyterms_str},
    }

    results = read_results()
    for model_name, model_dir in MODEL_DIRS.items():
        for config_name in CONFIGS_BY_MODEL[model_name]:
            key = f"{model_name}::{config_name}"
            if key in results:
                print(f"skip {key}: already done")
                continue
            print(f"running {key}")
            transcriber = Transcriber(
                model_path=str(model_dir),
                model_arch=ModelArch.TINY_STREAMING,
                options=options_by_config[config_name],
            )
            try:
                hyps = transcribe_all(transcriber)
            finally:
                transcriber.close()
            results[key] = score(hyps)
            print(f"{key}: {results[key]}")
            OUT_PATH.write_text(json.dumps(results, indent=2))

    print(f"wrote {OUT_PATH}")
    cols = ["combined"] + list(subsets.keys())
    header = f"{'run':45s} " + " ".join(f"{c:>22s}" for c in cols)
    print(header)
    for name, r in results.items():
        print(f"{name:45s} " + " ".join(f"{r[c]:22.2f}" for c in cols))


if __name__ == "__main__":
    main()
