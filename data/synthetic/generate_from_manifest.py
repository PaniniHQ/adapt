#!/usr/bin/env python3
"""Voice-clone specific target text (not the templated news/internet corpus
`generate.py` uses) -- for testing whether a small amount of real audio (a
short --reference) plus Chatterbox-cloned audio covering the *rest* of a
real manifest's own text can substitute for recording all of it.

Reuses generate.py's reference-building/resumable-JSONL machinery; the only
difference is the text to synthesize comes from --target-manifest (a
{audio, text} JSONL -- only "text" is read) instead of build_text_corpus().

Usage:
    uv run --project data/synthetic data/synthetic/generate_from_manifest.py \\
        --reference path/to/clip1.wav --reference path/to/clip2.wav \\
        --target-manifest path/to/rest.jsonl \\
        --output-dir data/synthetic/agent_instructions/en-in
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from generate import build_reference, wav_duration_seconds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", action="append", required=True)
    ap.add_argument("--target-manifest", required=True, help="{audio, text} JSONL -- only text is used")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    import torch
    import torchaudio as ta
    from chatterbox.tts import ChatterboxTTS

    out_dir = Path(args.output_dir)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = out_dir / "metadata.jsonl"

    reference_path = build_reference(args.reference, out_dir / "_reference.wav")
    print(f"reference: {reference_path} ({wav_duration_seconds(reference_path):.1f}s from {len(args.reference)} clips)")

    targets = [json.loads(line)["text"] for line in Path(args.target_manifest).read_text().splitlines() if line.strip()]
    print(f"target: {len(targets)} sentences to synthesize")

    done_texts: set[str] = set()
    next_idx = 0
    if metadata_path.exists():
        for line in metadata_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            done_texts.add(row["text"])
            idx = int(Path(row["audio"]).stem.split("_")[-1])
            next_idx = max(next_idx, idx + 1)
        print(f"resuming: {len(done_texts)} clips already done")

    remaining = [t for t in targets if t not in done_texts]
    if not remaining:
        print("nothing left to synthesize")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    model = ChatterboxTTS.from_pretrained(device=device)

    total_seconds = 0.0
    with open(metadata_path, "a") as sink:
        for text in remaining:
            wav = model.generate(text, audio_prompt_path=str(reference_path))
            clip_name = f"clips/synth_{next_idx:04d}.wav"
            ta.save(str(out_dir / clip_name), wav, model.sr)
            seconds = wav.shape[-1] / model.sr
            total_seconds += seconds
            next_idx += 1
            sink.write(json.dumps({"audio": clip_name, "text": text}) + "\n")
            sink.flush()
            print(f"[{total_seconds / 60:6.1f} min so far] {clip_name}: {text[:70]}")

    print(f"done: {total_seconds / 60:.1f} minutes across {len(remaining)} new clips in {out_dir}")


if __name__ == "__main__":
    main()
