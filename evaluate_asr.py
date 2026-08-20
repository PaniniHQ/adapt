"""Evaluate Moonshine ASR (English) against a metadata.jsonl dataset and report WER.

Usage:
    uv run evaluate_asr.py path/to/metadata.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

import jiwer
from moonshine_voice import get_model_for_language, load_wav_file
from moonshine_voice.transcriber import Transcriber


def load_metadata(metadata_path: Path) -> list[dict]:
    entries = []
    with open(metadata_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def transcribe_all(transcriber: Transcriber, metadata_path: Path, entries: list[dict]) -> list[str]:
    base_dir = metadata_path.parent
    hypotheses = []
    for entry in entries:
        audio_path = base_dir / entry["audio"]
        audio_data, sample_rate = load_wav_file(audio_path)
        transcript = transcriber.transcribe_without_streaming(audio_data, sample_rate)
        hypotheses.append(" ".join(line.text for line in transcript.lines).strip())
    return hypotheses


def main():
    parser = argparse.ArgumentParser(description="Benchmark Moonshine ASR (English) and report WER")
    parser.add_argument("metadata", type=Path, help="Path to a metadata.jsonl file with 'audio' and 'text' fields")
    args = parser.parse_args()

    metadata_path = args.metadata
    entries = load_metadata(metadata_path)
    if not entries:
        print(f"No entries found in {metadata_path}", file=sys.stderr)
        sys.exit(1)

    references = [entry["text"] for entry in entries]

    print(f"Loading English Moonshine model ({len(entries)} clips to transcribe)...", file=sys.stderr)
    model_path, model_arch = get_model_for_language(wanted_language="en")
    transcriber = Transcriber(model_path=model_path, model_arch=model_arch)
    try:
        hypotheses = transcribe_all(transcriber, metadata_path, entries)
    finally:
        transcriber.close()

    transform = jiwer.Compose(
        [
            jiwer.ToLowerCase(),
            jiwer.RemovePunctuation(),
            jiwer.RemoveMultipleSpaces(),
            jiwer.Strip(),
            jiwer.ReduceToListOfListOfWords(),
        ]
    )

    overall = jiwer.process_words(
        references,
        hypotheses,
        reference_transform=transform,
        hypothesis_transform=transform,
    )

    print()
    print("=" * 70)
    print(f"Moonshine ASR (English) WER report — {metadata_path}")
    print("=" * 70)
    print(f"Clips evaluated: {len(entries)}")
    print(f"WER:  {overall.wer:.4f}")
    print(f"MER:  {overall.mer:.4f}")
    print(f"WIL:  {overall.wil:.4f}")
    print(
        f"Substitutions: {overall.substitutions}  Deletions: {overall.deletions}  "
        f"Insertions: {overall.insertions}  Hits: {overall.hits}"
    )
    print("-" * 70)
    print("Per-clip breakdown:")
    for entry, ref, hyp in zip(entries, references, hypotheses):
        clip_result = jiwer.process_words(
            [ref],
            [hyp],
            reference_transform=transform,
            hypothesis_transform=transform,
        )
        print(f"  [{entry['audio']}] WER={clip_result.wer:.3f}")
        print(f"    ref: {ref}")
        print(f"    hyp: {hyp}")


if __name__ == "__main__":
    main()
