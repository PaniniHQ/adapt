"""Evaluate Moonshine ASR against a metadata.jsonl dataset and report WER.

Usage:
    uv run evaluate_asr.py path/to/metadata.jsonl
    uv run evaluate_asr.py path/to/metadata.jsonl --model-arch small-streaming
    uv run evaluate_asr.py path/to/metadata.jsonl --model-arch all
"""

import argparse
import json
import sys
from pathlib import Path

import jiwer
from moonshine_voice import get_model_for_language, load_wav_file
from moonshine_voice.download import find_model_info
from moonshine_voice.moonshine_api import ModelArch
from moonshine_voice.transcriber import Transcriber

MODEL_ARCH_BY_NAME = {
    "tiny": ModelArch.TINY,
    "base": ModelArch.BASE,
    "tiny-streaming": ModelArch.TINY_STREAMING,
    "base-streaming": ModelArch.BASE_STREAMING,
    "small-streaming": ModelArch.SMALL_STREAMING,
    "medium-streaming": ModelArch.MEDIUM_STREAMING,
}
MODEL_ARCH_NAMES = {v: k for k, v in MODEL_ARCH_BY_NAME.items()}

WER_TRANSFORM = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfWords(),
    ]
)


def load_metadata(metadata_path: Path) -> list[dict]:
    entries = []
    with open(metadata_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def available_model_archs(language: str) -> list[ModelArch]:
    """Model archs the moonshine catalog actually ships for this language."""
    from moonshine_voice.download import _stt_catalog

    catalog = _stt_catalog()
    if language not in catalog:
        raise ValueError(f"Language not found: {language}")
    return [ModelArch(model["model_arch"]) for model in catalog[language]["models"]]


def transcribe_all(transcriber: Transcriber, metadata_path: Path, entries: list[dict]) -> list[str]:
    base_dir = metadata_path.parent
    hypotheses = []
    for entry in entries:
        audio_path = base_dir / entry["audio"]
        audio_data, sample_rate = load_wav_file(audio_path)
        transcript = transcriber.transcribe_without_streaming(audio_data, sample_rate)
        hypotheses.append(" ".join(line.text for line in transcript.lines).strip())
    return hypotheses


def wer_stats(references: list[str], hypotheses: list[str]):
    return jiwer.process_words(
        references,
        hypotheses,
        reference_transform=WER_TRANSFORM,
        hypothesis_transform=WER_TRANSFORM,
    )


def evaluate_one_model(
    language: str, model_arch: ModelArch, metadata_path: Path, entries: list[dict], references: list[str]
) -> dict:
    model_info = find_model_info(language, model_arch)
    model_path, resolved_arch = get_model_for_language(wanted_language=language, wanted_model_arch=model_arch)
    transcriber = Transcriber(model_path=model_path, model_arch=resolved_arch)
    try:
        hypotheses = transcribe_all(transcriber, metadata_path, entries)
    finally:
        transcriber.close()

    overall = wer_stats(references, hypotheses)
    return {
        "model_arch": model_arch,
        "download_url": model_info["download_url"],
        "hypotheses": hypotheses,
        "overall": overall,
    }


def print_single_report(metadata_path: Path, entries: list[dict], references: list[str], result: dict):
    overall = result["overall"]
    print()
    print("=" * 70)
    print(f"Moonshine ASR ({MODEL_ARCH_NAMES[result['model_arch']]}) WER report — {metadata_path}")
    print("=" * 70)
    print(f"Model: {result['download_url']}")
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
    for entry, ref, hyp in zip(entries, references, result["hypotheses"]):
        clip_result = wer_stats([ref], [hyp])
        print(f"  [{entry['audio']}] WER={clip_result.wer:.3f}")
        print(f"    ref: {ref}")
        print(f"    hyp: {hyp}")


def print_comparison_report(metadata_path: Path, entries: list[dict], results: list[dict]):
    print()
    print("=" * 70)
    print(f"Moonshine ASR — all English model sizes — {metadata_path}")
    print("=" * 70)
    print(f"Clips evaluated: {len(entries)}")
    print()
    header = f"{'model':<18}{'WER':>8}{'MER':>8}{'WIL':>8}{'sub':>6}{'del':>6}{'ins':>6}{'hits':>6}"
    print(header)
    print("-" * len(header))
    for result in sorted(results, key=lambda r: r["overall"].wer):
        name = MODEL_ARCH_NAMES[result["model_arch"]]
        o = result["overall"]
        print(
            f"{name:<18}{o.wer:>8.4f}{o.mer:>8.4f}{o.wil:>8.4f}"
            f"{o.substitutions:>6}{o.deletions:>6}{o.insertions:>6}{o.hits:>6}"
        )


def main():
    parser = argparse.ArgumentParser(description="Benchmark Moonshine ASR and report WER")
    parser.add_argument("metadata", type=Path, help="Path to a metadata.jsonl file with 'audio' and 'text' fields")
    parser.add_argument("--language", default="en", help="Language code (default: en)")
    parser.add_argument(
        "--model-arch",
        default=None,
        choices=[*MODEL_ARCH_BY_NAME.keys(), "all"],
        help="Model architecture to benchmark. Omit for the catalog default, or pass 'all' "
        "to benchmark every size available for the language.",
    )
    args = parser.parse_args()

    metadata_path = args.metadata
    entries = load_metadata(metadata_path)
    if not entries:
        print(f"No entries found in {metadata_path}", file=sys.stderr)
        sys.exit(1)

    references = [entry["text"] for entry in entries]

    if args.model_arch == "all":
        archs = available_model_archs(args.language)
        results = []
        for arch in archs:
            print(
                f"Loading {MODEL_ARCH_NAMES[arch]} model ({len(entries)} clips to transcribe)...",
                file=sys.stderr,
            )
            results.append(evaluate_one_model(args.language, arch, metadata_path, entries, references))
        print_comparison_report(metadata_path, entries, results)
    else:
        model_arch = MODEL_ARCH_BY_NAME[args.model_arch] if args.model_arch else None
        print(f"Loading {args.language} Moonshine model ({len(entries)} clips to transcribe)...", file=sys.stderr)
        result = evaluate_one_model(args.language, model_arch, metadata_path, entries, references)
        print_single_report(metadata_path, entries, references, result)


if __name__ == "__main__":
    main()
