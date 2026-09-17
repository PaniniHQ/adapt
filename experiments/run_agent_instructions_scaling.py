#!/usr/bin/env python3
"""Data-scaling sweep on the agent_instructions register: medium only,
decoder/decoder_encoder/encoder_bottom x 3 seeds x {2, 5, 10, all} minutes of
training data, replay_ratio fixed at 0.5. Always eval'd against the same
real, held-out 5-min agent_instructions split
(experiments/split_agent_instructions.py's eval5min.jsonl) -- never synthetic.

Two arms share this script via --train-manifest / --tag:
- "real": the actual recorded train.jsonl (12.1 min, 238 clips).
- "synth": 30s of that same real audio plus Chatterbox-cloned audio for the
  *rest* of the real train set's own text (data/synthetic/generate_from_manifest.py)
  -- same text distribution as "real", ~12 min total, but only 30s of it is
  actually-recorded audio. Tests whether cloned audio from a small amount of
  real speech can substitute for recording everything.

DEV_HOURS is much smaller here (0.02h = 1.2min) than the fixed 0.05h (3min)
convention used elsewhere in this project: this train pool is only ~12 min
total (vs. ~20 min for the earlier "real" sweep), and 3 min off the top would
leave too little for a fair 10-min data point.

Usage:
    uv run experiments/run_agent_instructions_scaling.py --tag real \\
        --train-manifest "data/generation/recordings/Abhinav Tushar/en-in/custom_agent_instructions/train.jsonl" \\
        --batch-size 32 --no-gradient-checkpointing

    uv run experiments/run_agent_instructions_scaling.py --tag synth \\
        --train-manifest data/synthetic/agent_instructions/train_combined.jsonl \\
        --batch-size 32 --no-gradient-checkpointing
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from run_sweep import batch_size_ladder, looks_like_oom  # noqa: E402

MODEL_ORDER = ["medium"]
VARIANTS = ["decoder", "decoder_encoder", "encoder_bottom"]
SEEDS = [0, 1, 2]
ENCODER_BOTTOM_N = 2
DEV_HOURS = 0.02  # ~1.2 min -- see module docstring for why this is smaller than usual
MAX_STEPS = 1500
REPLAY_RATIO = 0.5
SIZES = [2, 5, 10, None]  # None = "rest": no --train-hours cap, uses everything past the dev slice

MODELS = {"medium": "moonshine-ai/moonshine-streaming-medium"}

EVAL_MANIFEST = (
    REPO_ROOT
    / "data/generation/recordings/Abhinav Tushar/en-in/custom_agent_instructions/eval5min.jsonl"
)

DEFAULT_BATCH_SIZE = 8


def size_tag(minutes: int | None) -> str:
    return "rest" if minutes is None else f"{minutes}min"


def run_id(model: str, variant: str, seed: int, minutes: int | None) -> str:
    return f"{model}-{variant}-seed{seed}-{size_tag(minutes)}"


def read_log(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]


def latest_status(rows: list[dict]) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for row in rows:
        latest[row["run_id"]] = row
    return latest


def append_log(log_path: Path, row: dict) -> None:
    with open(log_path, "a") as f:
        f.write(json.dumps(row) + "\n")


def build_plan() -> list[tuple[str, str, int, int | None]]:
    return [
        (model, variant, seed, minutes)
        for minutes in SIZES
        for seed in SEEDS
        for variant in VARIANTS
        for model in MODEL_ORDER
    ]


def run_one(
    train_manifest: Path, out_root: Path, work_dir: Path,
    model: str, variant: str, seed: int, minutes: int | None,
    batch_size: int, no_checkpointing: bool, data_root: Path | None,
):
    rid = run_id(model, variant, seed, minutes)
    out_dir = out_root / rid
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "uv", "run", "train_lora_encoder.py",
        "--train-manifest", str(train_manifest),
        "--eval-manifest", str(EVAL_MANIFEST),
        "--model", MODELS[model],
        "--variant", variant,
        "--dev-hours", str(DEV_HOURS),
        "--seed", str(seed),
        "--replay-ratio", str(REPLAY_RATIO),
        "--batch-size", str(batch_size),
        "--max-steps", str(MAX_STEPS),
        "--output-dir", str(out_dir),
        "--work-dir", str(work_dir),
        "--eval",
    ]
    if data_root is not None:
        cmd += ["--data-root", str(data_root)]
    if minutes is not None:
        cmd += ["--train-hours", str(minutes / 60)]
    if variant == "encoder_bottom":
        cmd += ["--encoder-bottom-n", str(ENCODER_BOTTOM_N)]
    if no_checkpointing:
        cmd += ["--no-gradient-checkpointing"]
    log_file = out_dir / "run.log"
    started = time.time()
    with open(log_file, "w") as lf:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=lf, stderr=subprocess.STDOUT)
    elapsed = time.time() - started
    shutil.rmtree(out_dir / "adapted", ignore_errors=True)
    return proc.returncode, elapsed, out_dir / "summary.json", log_file


def print_table(rows: dict[str, dict]) -> None:
    print(f"\n{'run_id':35s} {'status':10s} {'eval_wer':>10s} {'elapsed_s':>10s}")
    for model, variant, seed, minutes in build_plan():
        rid = run_id(model, variant, seed, minutes)
        row = rows.get(rid)
        status = row["status"] if row else "pending"
        wer = f"{row['eval_wer']:.2f}" if row and row.get("eval_wer") is not None else "-"
        elapsed = f"{row['elapsed_s']:.0f}" if row and row.get("elapsed_s") is not None else "-"
        print(f"{rid:35s} {status:10s} {wer:>10s} {elapsed:>10s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="'real' or 'synth' -- selects log/output paths so the two arms can't collide")
    ap.add_argument("--train-manifest", required=True, type=Path)
    ap.add_argument(
        "--data-root", type=Path, default=None,
        help="resolve relative audio paths in --train-manifest against this dir instead "
        "of the manifest's own parent dir -- needed for train_combined.jsonl (synth arm), "
        "whose rows mix paths from two different source directories, both given relative "
        "to the repo root.",
    )
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--no-gradient-checkpointing", action="store_true")
    args = ap.parse_args()

    log_path = HERE / f"results/agent_instructions_scaling_{args.tag}_log.jsonl"
    out_root = REPO_ROOT / f"lora_runs/agent_instructions_scaling_{args.tag}"
    work_dir = REPO_ROOT / f"lora_work/agent_instructions_scaling_{args.tag}"

    if not args.train_manifest.exists() or not EVAL_MANIFEST.exists():
        raise SystemExit(f"{args.train_manifest} / {EVAL_MANIFEST} not found")

    plan = build_plan()
    if args.status:
        print_table(latest_status(read_log(log_path)))
        return
    if args.dry_run:
        for model, variant, seed, minutes in plan:
            print(" ", run_id(model, variant, seed, minutes))
        return

    batch_sizes = batch_size_ladder(args.batch_size)
    latest = latest_status(read_log(log_path))
    for model, variant, seed, minutes in plan:
        rid = run_id(model, variant, seed, minutes)
        if latest.get(rid, {}).get("status") == "done":
            print(f"skip {rid} (already done)")
            continue

        print(f"=== {rid} ===")
        for batch_size in batch_sizes:
            append_log(log_path, {
                "run_id": rid, "model": model, "variant": variant, "seed": seed,
                "train_minutes": minutes, "tag": args.tag, "status": "running",
                "batch_size": batch_size, "ts": time.time(),
            })
            code, elapsed, summary_path, log_file = run_one(
                args.train_manifest, out_root, work_dir,
                model, variant, seed, minutes, batch_size, args.no_gradient_checkpointing,
                args.data_root,
            )
            if code == 0 and summary_path.exists():
                summary = json.loads(summary_path.read_text())
                row = {
                    "run_id": rid, "model": model, "variant": variant, "seed": seed,
                    "train_minutes": minutes, "tag": args.tag, "status": "done",
                    "batch_size": batch_size, "elapsed_s": round(elapsed, 1),
                    "eval_wer": summary.get("eval_wer"),
                    "baseline_dev_loss": summary.get("baseline_dev_loss"),
                    "best_dev_loss": summary.get("best_dev_loss"),
                    "trainable_parameters": summary.get("trainable_parameters"),
                    "best_step": summary.get("best_step"),
                    "ts": time.time(),
                }
                append_log(log_path, row)
                latest[rid] = row
                print(f"  done: eval_wer={summary.get('eval_wer')}  ({elapsed:.0f}s, batch={batch_size})")
                break
            if looks_like_oom(log_file) and batch_size != batch_sizes[-1]:
                print(f"  OOM at batch-size {batch_size}, retrying smaller")
                continue
            row = {
                "run_id": rid, "model": model, "variant": variant, "seed": seed,
                "train_minutes": minutes, "tag": args.tag, "status": "failed",
                "batch_size": batch_size, "elapsed_s": round(elapsed, 1),
                "returncode": code, "log_file": str(log_file), "ts": time.time(),
            }
            append_log(log_path, row)
            latest[rid] = row
            print(f"  FAILED (code {code}), see {log_file}")
            break

        print_table(latest)

    print(f"\nagent_instructions scaling sweep ({args.tag}) complete")


if __name__ == "__main__":
    main()
