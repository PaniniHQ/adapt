#!/usr/bin/env python3
"""CPU speed of Whistle .cact models through the C runtime, on the en-in eval clips.

Per model, in its own process (the runtime holds one model per process):
- encoder: wall time of Whistle.embed() (encoder only), best of --repeats per clip,
  summed and divided by audio seconds -> encoder RTF. Doesn't depend on what the
  weights decode to, so untrained pruned exports time the encoder fine.
- end to end: wall time of transcribe() once per clip -> RTF, plus the runtime's
  own ttft_ms (time to first token: mel + encoder + first decode step) and
  decode_tps. Only meaningful for models that transcribe sensibly: a broken
  model's runaway hypotheses inflate decode time.

Models are run round-robin --rounds times and each metric's median over rounds
is reported, so a background load spike hits every model alike.

    uv run --project whistle whistle/bench_speed.py full=lora_runs/whistle_voice/base/whistle.cact \
        k4=lora_runs/whistle_prune/base-k4/whistle.cact --out experiments/results/whistle_prune_speed.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
RECORDINGS = REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in"
SETS = {"mixed": RECORDINGS / "mixed/metadata.jsonl",
        "agent_eval5min": RECORDINGS / "custom_agent_instructions/eval5min.jsonl"}


def clips():
    out = []
    for manifest in SETS.values():
        for line in manifest.read_text().splitlines():
            if line.strip():
                out.append(str(manifest.parent / json.loads(line)["audio"]))
    return out


def worker(cact, repeats, end_to_end):
    os.environ["NEEDLE_TELEMETRY"] = "0"
    from needle.agent.whistle import Whistle, _read_wav

    model = Whistle(weights=cact)
    paths = clips()
    audio = [_read_wav(p) for p in paths]
    secs = 0.0
    for p in paths:
        with wave.open(p) as w:
            secs += w.getnframes() / w.getframerate()
    for a in audio[:5]:  # warm up caches / thread pool
        model.embed(a)
    enc = 0.0
    for a in audio:
        best = float("inf")
        for _ in range(repeats):
            t = time.perf_counter()
            model.embed(a)
            best = min(best, time.perf_counter() - t)
        enc += best
    result = {"audio_s": secs, "clips": len(paths), "encoder_s": enc, "encoder_rtf": enc / secs}
    if end_to_end:
        wall, ttft, tps = 0.0, [], []
        for a in audio:
            t = time.perf_counter()
            r = model.transcribe(a, language="en")
            wall += time.perf_counter() - t
            ttft.append(r.get("ttft_ms"))
            tps.append(r.get("decode_tps"))
        result |= {"e2e_s": wall, "e2e_rtf": wall / secs, "ttft_ms_median": statistics.median(ttft),
                   "decode_tps_median": statistics.median(tps)}
    print(json.dumps(result))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="*", metavar="NAME=CACT")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--repeats", type=int, default=3, help="embed() timings per clip; the fastest is kept")
    p.add_argument("--no-e2e", action="store_true", help="encoder timing only")
    p.add_argument("--out")
    p.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        return worker(args.worker[0], int(args.worker[1]), args.worker[2] == "1")
    models = dict(m.split("=", 1) for m in args.models)
    runs = {name: [] for name in models}
    for r in range(args.rounds):
        for name, cact in models.items():
            out = subprocess.run([sys.executable, __file__, "--worker", cact, str(args.repeats),
                                  "0" if args.no_e2e else "1"], capture_output=True, text=True, check=True)
            runs[name].append(json.loads(out.stdout.strip().splitlines()[-1]))
            print(f"round {r} {name}: " + "  ".join(f"{k} {v:.4g}" for k, v in runs[name][-1].items()), flush=True)
    summary = {}
    for name, rs in runs.items():
        summary[name] = {"cact_mb": Path(models[name]).stat().st_size / 1e6,
                         **{k: statistics.median(r[k] for r in rs) for k in rs[0] if k not in ("audio_s", "clips")}}
    ref = next(iter(summary.values()))
    print(f"\n{'model':<14}{'MB':>8}{'enc RTF':>10}{'enc x':>8}" + ("" if args.no_e2e else
          f"{'e2e RTF':>10}{'e2e x':>8}{'ttft ms':>9}{'tok/s':>8}"))
    for name, s in summary.items():
        line = f"{name:<14}{s['cact_mb']:>8.2f}{s['encoder_rtf']:>10.4f}{ref['encoder_rtf'] / s['encoder_rtf']:>7.2f}x"
        if not args.no_e2e:
            line += (f"{s['e2e_rtf']:>10.4f}{ref['e2e_rtf'] / s['e2e_rtf']:>7.2f}x"
                     f"{s['ttft_ms_median']:>9.1f}{s['decode_tps_median']:>8.1f}")
        print(line)
    if args.out:
        Path(args.out).write_text(json.dumps({"machine": {"cpu_count": os.cpu_count()}, "runs": runs,
                                              "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
