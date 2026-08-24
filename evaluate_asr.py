"""Evaluate ASR models (Moonshine or Whisper) against a metadata.jsonl dataset and report WER.

Usage:
    uv run evaluate_asr.py path/to/metadata.jsonl
    uv run evaluate_asr.py path/to/metadata.jsonl --engine moonshine --model-arch small-streaming
    uv run evaluate_asr.py path/to/metadata.jsonl --engine moonshine --model-arch all
    uv run evaluate_asr.py path/to/metadata.jsonl --engine whisper --whisper-model base.en
    uv run evaluate_asr.py path/to/metadata.jsonl --engine whisper --whisper-model all --format org

Whisper runs on CPU via faster-whisper (int8), so no CUDA setup is required.
"""

import argparse
import json
import sys
from pathlib import Path

import jiwer

_WHISPER_NORMALIZER = None


def whisper_normalizer():
    """OpenAI Whisper's English text normalizer, loaded once.

    Same normalizer (and same 'openai/whisper-tiny' normalizer.json spelling
    table) used by moonshine_voice.lora's corpus_wer() during fine-tuning, so
    WER numbers from this script and from LoRA training are comparable.
    Lowercases, strips punctuation, expands contractions/titles, and
    standardizes number formatting so WER compares words rather than
    typography.
    """
    global _WHISPER_NORMALIZER
    if _WHISPER_NORMALIZER is None:
        from huggingface_hub import hf_hub_download
        from transformers.models.whisper.english_normalizer import (
            EnglishTextNormalizer,
        )

        with open(hf_hub_download("openai/whisper-tiny", "normalizer.json")) as f:
            _WHISPER_NORMALIZER = EnglishTextNormalizer(json.load(f))
    return _WHISPER_NORMALIZER


class WhisperNormalize(jiwer.AbstractTransform):
    def process_string(self, s: str):
        return whisper_normalizer()(s)


WER_TRANSFORM = jiwer.Compose(
    [
        WhisperNormalize(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfWords(),
    ]
)

# ----------------------------------------------------------------------------
# Moonshine
# ----------------------------------------------------------------------------

MOONSHINE_ARCH_BY_NAME = None  # populated lazily, see _moonshine_archs()


def _moonshine_archs():
    global MOONSHINE_ARCH_BY_NAME
    if MOONSHINE_ARCH_BY_NAME is None:
        from moonshine_voice.moonshine_api import ModelArch

        MOONSHINE_ARCH_BY_NAME = {
            "tiny": ModelArch.TINY,
            "base": ModelArch.BASE,
            "tiny-streaming": ModelArch.TINY_STREAMING,
            "base-streaming": ModelArch.BASE_STREAMING,
            "small-streaming": ModelArch.SMALL_STREAMING,
            "medium-streaming": ModelArch.MEDIUM_STREAMING,
        }
    return MOONSHINE_ARCH_BY_NAME


def moonshine_available_archs(language: str):
    from moonshine_voice.download import _stt_catalog
    from moonshine_voice.moonshine_api import ModelArch

    catalog = _stt_catalog()
    if language not in catalog:
        raise ValueError(f"Language not found: {language}")
    return [ModelArch(model["model_arch"]) for model in catalog[language]["models"]]


def moonshine_transcribe_all(transcriber, metadata_path: Path, entries: list[dict]) -> list[str]:
    from moonshine_voice import load_wav_file

    base_dir = metadata_path.parent
    hypotheses = []
    for entry in entries:
        audio_path = base_dir / entry["audio"]
        audio_data, sample_rate = load_wav_file(audio_path)
        transcript = transcriber.transcribe_without_streaming(audio_data, sample_rate)
        hypotheses.append(" ".join(line.text for line in transcript.lines).strip())
    return hypotheses


def evaluate_one_moonshine(language: str, model_arch, metadata_path: Path, entries: list[dict], references: list[str]) -> dict:
    from moonshine_voice import get_model_for_language
    from moonshine_voice.download import find_model_info
    from moonshine_voice.transcriber import Transcriber

    archs_by_name = _moonshine_archs()
    name_by_arch = {v: k for k, v in archs_by_name.items()}

    model_info = find_model_info(language, model_arch)
    model_path, resolved_arch = get_model_for_language(wanted_language=language, wanted_model_arch=model_arch)
    transcriber = Transcriber(model_path=model_path, model_arch=resolved_arch)
    try:
        hypotheses = moonshine_transcribe_all(transcriber, metadata_path, entries)
    finally:
        transcriber.close()

    overall = wer_stats(references, hypotheses)
    return {
        "name": name_by_arch[resolved_arch],
        "detail": model_info["download_url"],
        "hypotheses": hypotheses,
        "overall": overall,
    }


# ----------------------------------------------------------------------------
# Whisper (faster-whisper, CPU)
# ----------------------------------------------------------------------------

WHISPER_MODEL_NAMES = [
    "tiny",
    "tiny.en",
    "base",
    "base.en",
    "small",
    "small.en",
    "medium",
    "medium.en",
    "large-v3",
    "turbo",
]


def whisper_transcribe_all(model, metadata_path: Path, entries: list[dict]) -> list[str]:
    base_dir = metadata_path.parent
    hypotheses = []
    for entry in entries:
        audio_path = base_dir / entry["audio"]
        segments, _info = model.transcribe(str(audio_path), language="en")
        hypotheses.append(" ".join(segment.text.strip() for segment in segments).strip())
    return hypotheses


def evaluate_one_whisper(
    model_name: str, metadata_path: Path, entries: list[dict], references: list[str], device: str, compute_type: str
) -> dict:
    from faster_whisper import WhisperModel

    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    hypotheses = whisper_transcribe_all(model, metadata_path, entries)
    overall = wer_stats(references, hypotheses)
    return {
        "name": model_name,
        "detail": f"faster-whisper, device={device}, compute_type={compute_type}",
        "hypotheses": hypotheses,
        "overall": overall,
    }


# ----------------------------------------------------------------------------
# Shared: data loading, WER, reporting
# ----------------------------------------------------------------------------


def load_metadata(metadata_path: Path) -> list[dict]:
    entries = []
    with open(metadata_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def wer_stats(references: list[str], hypotheses: list[str]):
    return jiwer.process_words(
        references,
        hypotheses,
        reference_transform=WER_TRANSFORM,
        hypothesis_transform=WER_TRANSFORM,
    )


def print_single_report(engine: str, metadata_path: Path, entries: list[dict], references: list[str], result: dict):
    overall = result["overall"]
    print()
    print("=" * 70)
    print(f"{engine} ASR ({result['name']}) WER report — {metadata_path}")
    print("=" * 70)
    print(f"Model: {result['detail']}")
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


def print_comparison_report_text(engine: str, metadata_path: Path, entries: list[dict], results: list[dict]):
    print()
    print("=" * 70)
    print(f"{engine} ASR — model comparison — {metadata_path}")
    print("=" * 70)
    print(f"Clips evaluated: {len(entries)}")
    print()
    header = f"{'model':<18}{'WER':>8}{'MER':>8}{'WIL':>8}{'sub':>6}{'del':>6}{'ins':>6}{'hits':>6}"
    print(header)
    print("-" * len(header))
    for result in sorted(results, key=lambda r: r["overall"].wer):
        o = result["overall"]
        print(
            f"{result['name']:<18}{o.wer:>8.4f}{o.mer:>8.4f}{o.wil:>8.4f}"
            f"{o.substitutions:>6}{o.deletions:>6}{o.insertions:>6}{o.hits:>6}"
        )


def print_comparison_report_org(engine: str, metadata_path: Path, entries: list[dict], results: list[dict]):
    print()
    print(f"# {engine} ASR — model comparison — {metadata_path}")
    print(f"# Clips evaluated: {len(entries)}")
    print()
    rows = sorted(results, key=lambda r: r["overall"].wer)
    print("| Model | WER | MER | WIL | Sub | Del | Ins | Hits |")
    print("|-------+-----+-----+-----+-----+-----+-----+------|")
    for result in rows:
        o = result["overall"]
        print(
            f"| {result['name']} | {o.wer:.4f} | {o.mer:.4f} | {o.wil:.4f} | "
            f"{o.substitutions} | {o.deletions} | {o.insertions} | {o.hits} |"
        )


def main():
    parser = argparse.ArgumentParser(description="Benchmark ASR models (Moonshine or Whisper) and report WER")
    parser.add_argument("metadata", type=Path, help="Path to a metadata.jsonl file with 'audio' and 'text' fields")
    parser.add_argument("--engine", default="moonshine", choices=["moonshine", "whisper"], help="ASR engine to benchmark")
    parser.add_argument("--language", default="en", help="Language code (moonshine only, default: en)")
    parser.add_argument(
        "--model-arch",
        default=None,
        help="Moonshine model architecture (tiny/base/tiny-streaming/base-streaming/small-streaming/"
        "medium-streaming), or 'all' to benchmark every size available for the language.",
    )
    parser.add_argument(
        "--whisper-model",
        default="base.en",
        help=f"Whisper model name ({', '.join(WHISPER_MODEL_NAMES)}), or 'all' to benchmark every size.",
    )
    parser.add_argument("--format", default="text", choices=["text", "org"], help="Comparison report format")
    parser.add_argument(
        "--device", default="cpu", choices=["cpu", "cuda"], help="Device for the whisper engine (default: cpu)"
    )
    parser.add_argument(
        "--compute-type",
        default="int8",
        help="faster-whisper compute type, e.g. int8, int8_float16, float16, float32 (default: int8)",
    )
    args = parser.parse_args()

    metadata_path = args.metadata
    entries = load_metadata(metadata_path)
    if not entries:
        print(f"No entries found in {metadata_path}", file=sys.stderr)
        sys.exit(1)

    references = [entry["text"] for entry in entries]
    comparison_printer = print_comparison_report_org if args.format == "org" else print_comparison_report_text

    if args.engine == "moonshine":
        if args.model_arch == "all":
            archs = moonshine_available_archs(args.language)
            results = []
            for arch in archs:
                name = {v: k for k, v in _moonshine_archs().items()}[arch]
                print(f"Loading {name} model ({len(entries)} clips to transcribe)...", file=sys.stderr)
                results.append(evaluate_one_moonshine(args.language, arch, metadata_path, entries, references))
            comparison_printer("Moonshine", metadata_path, entries, results)
        else:
            arch = _moonshine_archs()[args.model_arch] if args.model_arch else None
            print(f"Loading {args.language} Moonshine model ({len(entries)} clips to transcribe)...", file=sys.stderr)
            result = evaluate_one_moonshine(args.language, arch, metadata_path, entries, references)
            print_single_report("Moonshine", metadata_path, entries, references, result)
    else:
        if args.whisper_model == "all":
            results = []
            for name in WHISPER_MODEL_NAMES:
                print(f"Loading whisper {name} model ({len(entries)} clips to transcribe)...", file=sys.stderr)
                results.append(
                    evaluate_one_whisper(name, metadata_path, entries, references, args.device, args.compute_type)
                )
            comparison_printer("Whisper", metadata_path, entries, results)
        else:
            print(f"Loading whisper {args.whisper_model} model ({len(entries)} clips to transcribe)...", file=sys.stderr)
            result = evaluate_one_whisper(
                args.whisper_model, metadata_path, entries, references, args.device, args.compute_type
            )
            print_single_report("Whisper", metadata_path, entries, references, result)


if __name__ == "__main__":
    main()
