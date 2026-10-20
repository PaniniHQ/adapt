#!/usr/bin/env python3
"""Zero-shot WER of Cactus Compute's Whistle ASR model (16.9 MB, CPU-only,
https://huggingface.co/Cactus-Compute/whistle) on every en-in eval set,
alongside the same-path Moonshine (ONNX runtime) and faster-whisper (CPU
int8) baselines, all scored with evaluate_asr.py's Whisper normalizer.

Two steps, because Whistle's `cactus-needle` package isn't a dependency of
this repo (it pins its own huggingface-hub/numpy, and only needs to run
inference, not training):

    # 1. transcribe with Whistle in a throwaway env (language forced to en,
    #    telemetry off -- cactus-needle phones home with anonymous usage
    #    counts by default)
    NEEDLE_TELEMETRY=0 uv run --no-project --with cactus-needle \
        experiments/eval_whistle.py transcribe

    # 2. run the baselines and score everything, in this repo's env
    uv run experiments/eval_whistle.py score

Hypotheses for every model are cached under results/whistle_compare/, so
re-running `score` only transcribes what's missing.
"""

from __future__ import annotations

import json
import sys
import time
import wave
from pathlib import Path

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent
RECORDINGS = REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in"
SETS = ["mixed", "news", "question", "instruction", "custom_agent_instructions"]
CACHE = HERE / "results/whistle_compare"
OUT_PATH = HERE / "results/eval_whistle.json"

MOONSHINE_ARCHS = ["tiny-streaming", "small-streaming", "medium-streaming"]
WHISPER_MODELS = ["tiny", "base", "small"]


def load_rows(name: str) -> list[dict]:
    path = RECORDINGS / name / "metadata.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def transcribe():
    from needle.agent.whistle import Whistle

    CACHE.mkdir(parents=True, exist_ok=True)
    model = Whistle()
    for name in SETS:
        manifest = RECORDINGS / name / "metadata.jsonl"
        hyps, audio_s, wall = [], 0.0, 0.0
        for row in load_rows(name):
            path = manifest.parent / row["audio"]
            with wave.open(str(path)) as w:
                audio_s += w.getnframes() / w.getframerate()
            t = time.perf_counter()
            hyps.append(model.transcribe(str(path), language="en")["text"].strip())
            wall += time.perf_counter() - t
        (CACHE / f"whistle__{name}.json").write_text(json.dumps({"hyps": hyps, "wall": wall, "audio_s": audio_s}))
        print(f"whistle {name}: {len(hyps)} clips, RTF {wall / audio_s:.3f}")


def cached(key: str, name: str, fn) -> dict:
    path = CACHE / f"{key}__{name}.json"
    if not path.exists():
        manifest = RECORDINGS / name / "metadata.jsonl"
        t = time.perf_counter()
        hyps = fn(manifest, load_rows(name))
        path.write_text(json.dumps({"hyps": hyps, "wall": time.perf_counter() - t}))
    return json.loads(path.read_text())


def score():
    sys.path.insert(0, str(REPO_ROOT))
    import evaluate_asr as E

    CACHE.mkdir(parents=True, exist_ok=True)
    models: dict[str, dict[str, dict]] = {}

    missing = [s for s in SETS if not (CACHE / f"whistle__{s}.json").exists()]
    if missing:
        sys.exit(f"no Whistle hypotheses for {missing}; run the `transcribe` step first (see docstring)")
    models["whistle"] = {s: json.loads((CACHE / f"whistle__{s}.json").read_text()) for s in SETS}

    from moonshine_voice import get_model_for_language
    from moonshine_voice.transcriber import Transcriber

    for arch_name in MOONSHINE_ARCHS:
        arch = E._moonshine_archs()[arch_name]

        def fn(manifest, entries, arch=arch):
            model_path, resolved = get_model_for_language(wanted_language="en", wanted_model_arch=arch)
            transcriber = Transcriber(model_path=model_path, model_arch=resolved)
            try:
                return E.moonshine_transcribe_all(transcriber, manifest, entries)
            finally:
                transcriber.close()

        models[f"moonshine-{arch_name}"] = {s: cached(f"moonshine-{arch_name}", s, fn) for s in SETS}

    from faster_whisper import WhisperModel

    for whisper_name in WHISPER_MODELS:
        loaded = {}

        def fn(manifest, entries, whisper_name=whisper_name):
            if "m" not in loaded:
                loaded["m"] = WhisperModel(whisper_name, device="cpu", compute_type="int8")
            return E.whisper_transcribe_all(loaded["m"], manifest, entries)

        models[f"whisper-{whisper_name}"] = {s: cached(f"whisper-{whisper_name}", s, fn) for s in SETS}

    # custom_agent_instructions' fixed 100-clip held-out split, the
    # "agent5min" set the Voice vs. Domain report's tuned models are scored on
    eval5min = [json.loads(l)["audio"] for l in (RECORDINGS / "custom_agent_instructions/eval5min.jsonl").read_text().splitlines()]
    agent_audio = [r["audio"] for r in load_rows("custom_agent_instructions")]
    eval5min_idx = [agent_audio.index(a) for a in eval5min]

    def stats(refs, hyps):
        o = E.wer_stats(refs, hyps)
        return {"wer": o.wer, "sub": o.substitutions, "del": o.deletions, "ins": o.insertions, "hits": o.hits, "n": len(refs)}

    results = {}
    for key, per_set in models.items():
        results[key] = {}
        all_refs, all_hyps = [], []
        for name in SETS:
            refs = [r["text"] for r in load_rows(name)]
            results[key][name] = stats(refs, per_set[name]["hyps"]) | {"wall_s": per_set[name]["wall"]}
            all_refs += refs
            all_hyps += per_set[name]["hyps"]
            if name == "custom_agent_instructions":
                results[key]["agent_eval5min"] = stats(
                    [refs[i] for i in eval5min_idx], [per_set[name]["hyps"][i] for i in eval5min_idx]
                )
        results[key]["all"] = stats(all_refs, all_hyps) | {"wall_s": sum(per_set[s]["wall"] for s in SETS)}

    OUT_PATH.write_text(json.dumps(results, indent=2))
    cols = SETS + ["agent_eval5min", "all"]
    print(f"{'model':<26}" + "".join(f"{c[:14]:>16}" for c in cols))
    for key, row in sorted(results.items(), key=lambda kv: kv[1]["all"]["wer"]):
        print(f"{key:<26}" + "".join(f"{100 * row[c]['wer']:>15.2f}%" for c in cols))
    print(f"wrote {OUT_PATH}")


FINETUNE_RUNS = REPO_ROOT / "lora_runs/whistle_voice"
FINETUNE_OUT = HERE / "results/eval_whistle_finetune.json"
PRUNE_RUNS = REPO_ROOT / "lora_runs/whistle_prune"
PRUNE_OUT = HERE / "results/eval_whistle_prune.json"
SHRINK_RUNS = REPO_ROOT / "lora_runs/whistle_shrink_probe"
SHRINK_OUT = HERE / "results/eval_whistle_shrink_probe.json"
SHRINK_TRAINED_RUNS = REPO_ROOT / "lora_runs/whistle_shrink"
SHRINK_TRAINED_OUT = HERE / "results/eval_whistle_shrink.json"
VOICE2_RUNS = REPO_ROOT / "lora_runs/whistle_voice2"
VOICE2_OUT = HERE / "results/eval_whistle_voice2.json"


def score_finetune(runs_dir=FINETUNE_RUNS, out_path=FINETUNE_OUT, base_arm="base", extra_runs=()):
    """Re-score whistle/run_sweep.py's saved runtime hypotheses (lora_runs/whistle_voice/*/hyps_*.json) with
    evaluate_asr.py's normalizer, per run and as mean/sd per arm (run_id minus its -sN seed suffix).
    Each run's size/RTF/kept layers are carried over from its summary.json when recorded. extra_runs adds run
    dirs from elsewhere (e.g. round 1's unpruned base as the pruning sweep's reference)."""
    import re
    import statistics

    sys.path.insert(0, str(REPO_ROOT))
    import evaluate_asr as E

    per_run, meta = {}, {}
    for run in [*extra_runs, *sorted(p for p in runs_dir.iterdir() if p.is_dir() and any(p.glob("hyps_*.json")))]:
        per_run[run.name] = {}
        summary = run / "summary.json"
        if summary.exists():
            s = json.loads(summary.read_text())
            meta[run.name] = {k: s[k] for k in ("keep", "enc_layers", "bytes", "rtf", "spec") if k in s}
        for hyp_file in sorted(run.glob("hyps_*.json")):
            rows = json.loads(hyp_file.read_text())
            o = E.wer_stats([r["ref"] for r in rows], [r["hyp"] for r in rows])
            per_run[run.name][hyp_file.stem[5:]] = o.wer
    arms = {}
    for run_id, wers in per_run.items():
        arms.setdefault(re.sub(r"-s\d+$", "", run_id), []).append(wers)
    summary = {}
    for arm, runs in arms.items():
        summary[arm] = {"n": len(runs)}
        for eval_set in runs[0]:
            vals = [100 * r[eval_set] for r in runs]
            summary[arm][eval_set] = {"mean": statistics.mean(vals),
                                      "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0}
    out_path.write_text(json.dumps({"runs": per_run, "meta": meta, "arms": summary}, indent=2))
    sets = ["mixed", "agent_eval5min", "instruction", "question"]
    base = summary[base_arm]
    print(f"{'arm':<40}{'n':>3}" + "".join(f"{s[:14]:>22}" for s in sets))
    for arm, row in sorted(summary.items(), key=lambda kv: kv[1]["agent_eval5min"]["mean"]):
        cells = "".join(f"{row[s]['mean']:>8.2f} ±{row[s]['sd']:4.2f} ({row[s]['mean'] - base[s]['mean']:+5.2f})"
                        for s in sets)
        m = meta.get(arm, {})
        extra = f"  {m['bytes'] / 1e6:6.2f} MB  RTF {m['rtf']:.3f}" if "bytes" in m and "rtf" in m else ""
        print(f"{arm:<40}{row['n']:>3}{cells}{extra}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    {"transcribe": transcribe, "score": score, "finetune": score_finetune,
     "prune": lambda: score_finetune(PRUNE_RUNS, PRUNE_OUT, "base", [FINETUNE_RUNS / "base"]),
     "shrink": lambda: score_finetune(SHRINK_RUNS, SHRINK_OUT, "ref"),
     "shrink-trained": lambda: score_finetune(SHRINK_TRAINED_RUNS, SHRINK_TRAINED_OUT, "base",
                                              [FINETUNE_RUNS / "base"]),
     "voice2": lambda: score_finetune(VOICE2_RUNS, VOICE2_OUT, "base", [FINETUNE_RUNS / "base"])}[sys.argv[1] if len(sys.argv) > 1 else "score"]()
