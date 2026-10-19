#!/usr/bin/env python3
"""Round 1 of the Whistle acoustic-adaptation experiment: the Voice vs.
Domain isolation design (§12/§13) applied to Whistle. Train on ~20 min of
the speaker's real `news` recordings, score on `mixed` and
`agent_eval5min` -- registers with no vocabulary overlap with training, so
any gain is voice/acoustic transfer, not domain vocabulary.

Resumable like experiments/run_sweep.py: one subprocess per run, appending
status rows to experiments/results/whistle_voice_log.jsonl and skipping
any run_id whose last row is "done".

    uv run --project whistle whistle/run_sweep.py           # run everything left
    uv run --project whistle whistle/run_sweep.py --status  # table of current state
    uv run --project whistle whistle/run_sweep.py --only lora_official-s0
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
RECORDINGS = REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in"
TRAIN = RECORDINGS / "news/metadata.jsonl"
EVALS = {
    "mixed": RECORDINGS / "mixed/metadata.jsonl",
    "agent_eval5min": RECORDINGS / "custom_agent_instructions/eval5min.jsonl",
    "instruction": RECORDINGS / "instruction/metadata.jsonl",
    "question": RECORDINGS / "question/metadata.jsonl",
}
OUT_ROOT = REPO_ROOT / "lora_runs/whistle_voice"
LOG = REPO_ROOT / "experiments/results/whistle_voice_log.jsonl"
SEEDS = (0, 1, 2)


def runs():
    """(run_id, train.py args or None for lora_official) -- the grid agreed for round 1."""
    # same-pipeline baseline: the untouched float checkpoint through deploy_quant's export + the same
    # runtime eval (also re-checks the export reproduces the published archive on this machine)
    grid = [("base", {"variant": "base"})]
    grid += [(f"lora_official-s{s}", {"official": True, "seed": s}) for s in SEEDS]
    # same 15 LoRA groups as lora_official, but through the published W2 deploy scheme + this repo's
    # early-stopping loop -- lora_official exports a W4 model that differs from the published one
    # (whistle/README.md), so on its own it can't say whether needle's LoRA sites help
    grid += [(f"lora_all-lr1e-4-s{s}", {"variant": "lora_all", "lr": 1e-4, "seed": s}) for s in SEEDS]
    grid += [(f"decoder_lora-lr1e-4-s{s}",{"variant": "decoder_lora", "lr": 1e-4, "seed": s}) for s in SEEDS]
    grid += [(f"encoder_lora-lr1e-4-s{s}", {"variant": "encoder_lora", "lr": 1e-4, "seed": s}) for s in SEEDS]
    grid += [(f"encoder_bottom_full-n8-lr2e-5-s{s}", {"variant": "encoder_bottom_full", "n": 8, "lr": 2e-5, "seed": s})
             for s in SEEDS]
    grid += [(f"encoder_bottom_full-n8-lr{lr}-s0", {"variant": "encoder_bottom_full", "n": 8, "lr": float(lr), "seed": 0})
             for lr in ("1e-5", "5e-5")]
    grid += [(f"encoder_bottom_full-n3-lr2e-5-s{s}", {"variant": "encoder_bottom_full", "n": 3, "lr": 2e-5, "seed": s})
             for s in SEEDS]
    grid += [("encoder_bottom_full-n8-lr2e-5-rr0.5-s0",
              {"variant": "encoder_bottom_full", "n": 8, "lr": 2e-5, "seed": 0, "replay_ratio": 0.5})]
    grid += [("full-lr2e-5-s0", {"variant": "full", "lr": 2e-5, "seed": 0})]
    return grid


def last_status():
    status = {}
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            row = json.loads(line)
            status[row["run_id"]] = row
    return status


def log(row):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps(row | {"ts": time.time()}) + "\n")


def official_cmds(spec, out_dir):
    """cactus-needle's own recipe, untouched: `needle whistle finetune` (LoRA r16/alpha32, lr 1e-4, 3 epochs,
    cosine, no early stopping, all 15 attention groups) then `needle whistle build`. It needs separate
    validation/test manifests; give it the same 3-min tail train.py holds out, so it trains on the same clips."""
    rows = [json.loads(l) for l in TRAIN.read_text().splitlines() if l.strip()]
    import wave

    held, secs = [], 0.0
    for i in range(len(rows) - 1, -1, -1):
        if secs >= 0.05 * 3600:
            break
        with wave.open(str(TRAIN.parent / rows[i]["audio"])) as w:
            secs += w.getnframes() / w.getframerate()
        held.append(i)
    cut = min(held)
    train, dev = out_dir / "official_train.jsonl", out_dir / "official_dev.jsonl"
    for path, part in ((train, rows[:cut]), (dev, rows[cut:])):
        path.write_text("\n".join(json.dumps(r | {"audio": str(TRAIN.parent / r["audio"]), "language": "en"})
                                  for r in part) + "\n")
    adapter = out_dir / "whistle_lora.safetensors"
    ckpt = HERE / "checkpoints/whistle.safetensors"
    return [
        ["needle", "whistle", "finetune", str(train), str(dev), str(dev), "--language", "en",
         "--checkpoint", str(ckpt), "--checkpoint-dir", str(out_dir), "--out", str(adapter),
         "--seed", str(spec["seed"])],
        ["needle", "whistle", "build", str(ckpt), "--lora", str(adapter), "--out", str(out_dir / "whistle.cact")],
    ]


def run_one(run_id, spec, batch_size):
    out_dir = OUT_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"NEEDLE_TELEMETRY": "0"}
    log({"run_id": run_id, **spec, "status": "running"})
    t = time.time()
    with open(out_dir / "stdout.log", "w") as out:
        if spec.get("official"):
            for cmd in official_cmds(spec, out_dir):
                code = subprocess.call(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=REPO_ROOT)
                if code:
                    break
            if not code:  # score the built .cact with the same runtime eval train.py uses
                sys.path.insert(0, str(HERE))
                import train as T
                summary = {"args": spec, "eval": T.transcribe_evals(out_dir / "whistle.cact",
                                                                    [f"{k}={v}" for k, v in EVALS.items()], out_dir)}
                (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        else:
            cmd = [sys.executable, str(HERE / "train.py"), "--train-manifest", str(TRAIN),
                   "--output-dir", str(out_dir), "--batch-size", str(batch_size),
                   *[a for k, v in EVALS.items() for a in ("--eval", f"{k}={v}")]]
            for key, value in spec.items():
                cmd += [f"--{key.replace('_', '-')}", str(value)]
            code = subprocess.call(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=REPO_ROOT)
    row = {"run_id": run_id, **spec, "elapsed_s": round(time.time() - t, 1)}
    summary_path = out_dir / "summary.json"
    if code == 0 and summary_path.exists():
        s = json.loads(summary_path.read_text())
        row |= {"status": "done", **{f"wer_quick_{k}": v["wer_quick"] for k, v in s.get("eval", {}).items()},
                **{k: s.get(k) for k in ("best_step", "steps", "baseline_dev_loss", "best_dev_loss",
                                          "trainable_parameters", "general_dev_loss_first", "general_dev_loss_best")}}
    else:
        row |= {"status": "failed", "exit_code": code}
    log(row)
    print(f"{run_id}: {row['status']} in {row['elapsed_s']:.0f}s"
          + "".join(f"  {k[10:]} {100 * v:.2f}%" for k, v in row.items() if k.startswith("wer_quick_")), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--status", action="store_true")
    p.add_argument("--only", action="append", default=[])
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    status = last_status()
    if args.status:
        for run_id, _ in runs():
            row = status.get(run_id, {})
            wers = "".join(f"  {k[10:]} {100 * v:6.2f}" for k, v in row.items() if k.startswith("wer_quick_"))
            print(f"{run_id:<42} {row.get('status', '-'):<8} best_step {row.get('best_step', '-')!s:<5}{wers}")
        return
    for run_id, spec in runs():
        if args.only and run_id not in args.only:
            continue
        if status.get(run_id, {}).get("status") == "done":
            continue
        run_one(run_id, spec, args.batch_size)


if __name__ == "__main__":
    main()
