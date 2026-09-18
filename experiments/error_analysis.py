#!/usr/bin/env python3
"""Break down transcription errors of a tuned checkpoint (default: the
voice-vs-domain isolation experiment's current best tiny recipe,
encoder_bottom_full at full depth, --encoder-bottom-n 6, rr0, lr2e-5)
against the no-finetune baseline, on the "mixed" and "agent_instructions_5min"
eval sets separately.

The point: with only the encoder LoRA/full-rank-adapted (never the decoder,
vocabulary, or LM head), some fraction of remaining errors on real eval
audio can't be fixed by more encoder tuning at all -- they're words the
decoder's fixed vocabulary/tokenizer can't represent well (proper nouns,
jargon, elided contractions) rather than the encoder mis-hearing the audio.
This script separates the two using a cheap heuristic: for each
substitution, compare the reference and hypothesis words' surface (character)
similarity. A near-miss ("parliament" -> "parliment") is plausibly an
acoustic/spelling-adjacent error; a substitution with low character overlap
("finance" -> "the") is more likely the decoder reaching for a wrong word
entirely -- a language-model/vocabulary failure mode encoder tuning can't
touch. Also flags reference words that are *never* recognized correctly
anywhere in the eval set (chronic misses) as the strongest vocab/tokenizer
signal: a word the model systematically cannot produce, not just an
occasional mishearing.

Not a proof (character similarity is a rough proxy, not a phonetic model),
but a useful triage: which errors are worth more acoustic tuning vs. which
are a hard floor given the untouched decoder.

Usage:
    uv run experiments/error_analysis.py
    uv run experiments/error_analysis.py --checkpoint lora_runs/voice_bottom_full/<run_id>/adapter.safetensors --variant encoder_bottom_full --encoder-bottom-n 6
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT))

RECORDINGS = REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in"
EVAL_MANIFESTS = {
    "mixed": RECORDINGS / "mixed/metadata.jsonl",
    "agent_instructions_5min": RECORDINGS / "custom_agent_instructions/eval5min.jsonl",
}

DEFAULT_MODEL = "moonshine-ai/moonshine-streaming-tiny"
DEFAULT_CHECKPOINT = REPO_ROOT / "lora_runs/voice_bottom_full/tiny-encoder_bottom_full-all-rr0-lr2e-05-ebn6/adapter.safetensors"
DEFAULT_VARIANT = "encoder_bottom_full"
DEFAULT_ENCODER_BOTTOM_N = 6
DEFAULT_RANK = 8

# below this character-similarity ratio, a substitution is counted as
# "far" (decoder/vocab-flavored) rather than "near" (acoustic-plausible).
NEAR_MISS_THRESHOLD = 0.5

OUT_PATH = HERE / "results/error_analysis.json"


def word_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def analyze(refs: list[str], hyps: list[str]) -> dict:
    import jiwer

    from moonshine_voice.lora.train import english_normalizer

    normalize = english_normalizer()
    pairs = [(normalize(r), normalize(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r.strip()]
    refs_n = [r for r, _ in pairs]
    hyps_n = [h for _, h in pairs]

    out = jiwer.process_words(refs_n, hyps_n)

    sub_pairs = Counter()  # (ref_word, hyp_word) -> count
    deletions = Counter()
    insertions = Counter()
    ref_word_total = Counter()  # every occurrence of a ref word
    ref_word_correct = Counter()  # occurrences recognized correctly

    for sent_ref, sent_hyp, alignment in zip(out.references, out.hypotheses, out.alignments):
        for chunk in alignment:
            if chunk.type == "equal":
                for w in sent_ref[chunk.ref_start_idx:chunk.ref_end_idx]:
                    ref_word_total[w] += 1
                    ref_word_correct[w] += 1
            elif chunk.type == "substitute":
                rw_list = sent_ref[chunk.ref_start_idx:chunk.ref_end_idx]
                hw_list = sent_hyp[chunk.hyp_start_idx:chunk.hyp_end_idx]
                for rw in rw_list:
                    ref_word_total[rw] += 1
                # pair up positionally where lengths match; else just count
                # each side independently (jiwer can align an n:m substitute
                # block when word counts differ within one edit region)
                for rw, hw in zip(rw_list, hw_list):
                    sub_pairs[(rw, hw)] += 1
                if len(rw_list) != len(hw_list):
                    for rw in rw_list[len(hw_list):]:
                        sub_pairs[(rw, "<n:m substitution>")] += 1
            elif chunk.type == "delete":
                for rw in sent_ref[chunk.ref_start_idx:chunk.ref_end_idx]:
                    ref_word_total[rw] += 1
                    deletions[rw] += 1
            elif chunk.type == "insert":
                for hw in sent_hyp[chunk.hyp_start_idx:chunk.hyp_end_idx]:
                    insertions[hw] += 1

    near_subs, far_subs = Counter(), Counter()
    for (rw, hw), count in sub_pairs.items():
        sim = word_similarity(rw, hw) if hw != "<n:m substitution>" else 0.0
        (near_subs if sim >= NEAR_MISS_THRESHOLD else far_subs)[(rw, hw)] += count

    chronic_misses = {
        w: total for w, total in ref_word_total.items()
        if total >= 2 and ref_word_correct[w] == 0
    }

    return {
        "n_utterances": len(refs_n),
        "wer": out.wer * 100,
        "substitutions": int(out.substitutions),
        "deletions": int(out.deletions),
        "insertions": int(out.insertions),
        "hits": int(out.hits),
        "near_substitutions": sum(near_subs.values()),
        "far_substitutions": sum(far_subs.values()),
        "top_near_substitutions": [
            {"ref": rw, "hyp": hw, "count": c} for (rw, hw), c in near_subs.most_common(15)
        ],
        "top_far_substitutions": [
            {"ref": rw, "hyp": hw, "count": c} for (rw, hw), c in far_subs.most_common(15)
        ],
        "top_deletions": [{"word": w, "count": c} for w, c in deletions.most_common(15)],
        "top_insertions": [{"word": w, "count": c} for w, c in insertions.most_common(15)],
        "chronic_misses": sorted(
            [{"word": w, "occurrences": n} for w, n in chronic_misses.items()],
            key=lambda d: -d["occurrences"],
        )[:20],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="adapter.safetensors path")
    ap.add_argument("--variant", default=DEFAULT_VARIANT)
    ap.add_argument("--encoder-bottom-n", type=int, default=DEFAULT_ENCODER_BOTTOM_N)
    ap.add_argument("--rank", type=int, default=DEFAULT_RANK)
    ap.add_argument("--label", default="tuned", help="key prefix for results (e.g. 'tuned')")
    ap.add_argument("--skip-baseline", action="store_true")
    args = ap.parse_args()

    import torch
    from safetensors.torch import load_file
    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

    from lora_encoder_adapter import add_lora, load_adapter_state
    from moonshine_voice.lora.data import load_wave
    from moonshine_voice.lora.manifest import load_manifest
    from moonshine_voice.lora.train import transcribe

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.model)

    subsets = {}
    for name, path in EVAL_MANIFESTS.items():
        rows = load_manifest(str(path))
        subsets[name] = {
            "waves": [load_wave(r.audio) for r in rows],
            "refs": [r.text for r in rows],
        }
        print(f"{name}: {len(rows)} clips from {path}")

    results = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}

    def run_and_score(label, model):
        for name, subset in subsets.items():
            key = f"{label}-{name}"
            hyps = transcribe(model, processor, subset["waves"], device, batch_size=16)
            report = analyze(subset["refs"], hyps)
            report["hyps"] = hyps
            report["refs"] = subset["refs"]
            results[key] = report
            print(f"{key}: WER {report['wer']:.2f}%  "
                  f"(sub {report['substitutions']}, del {report['deletions']}, ins {report['insertions']}, "
                  f"near/far sub {report['near_substitutions']}/{report['far_substitutions']}, "
                  f"chronic misses {len(report['chronic_misses'])})")
        OUT_PATH.write_text(json.dumps(results, indent=2))

    if not args.skip_baseline:
        print(f"loading base {args.model}")
        base_model = MoonshineStreamingForConditionalGeneration.from_pretrained(args.model).to(device)
        run_and_score("base", base_model)
        del base_model
        torch.cuda.empty_cache()

    print(f"loading {args.model} + {args.checkpoint} ({args.variant})")
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(args.model).to(device)
    sites = add_lora(model, rank=args.rank, variant=args.variant, encoder_bottom_n=args.encoder_bottom_n)
    state = load_file(str(args.checkpoint))
    load_adapter_state(sites, state, device)
    run_and_score(args.label, model)

    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
