#!/usr/bin/env python3
"""LoRA-adapt on the agent_instructions register itself, not just
conversational/news audio.

experiments/eval_instruction_question.py's "Second eval set" (see
experiments/README.md) found agent_instructions WER barely moves for any of
the core-grid adapters -- but none of them had ever seen an
agent-instructions clip in training. This trains tiny/medium x
decoder/decoder_encoder/encoder_bottom x 3 seeds directly on the
custom_agent_instructions train split (experiments/split_agent_instructions.py
carved a fixed 5-min held-out eval slice from it), to check whether tuning on
this register actually helps vs. the earlier out-of-domain generalization
numbers.

Meant to run on a rented vast.ai GPU (see experiments/vast_sync.sh,
vast_setup.sh) -- pass --batch-size 32 --no-gradient-checkpointing there.
Same resumable-JSONL-log / OOM-retry pattern as run_sweep.py, but standalone
rather than added to its SWEEPS dict: there's no data-scaling axis here (one
fixed train split, not several sizes), so run_sweep's per-size line plot
doesn't fit this shape.

Usage:
    uv run experiments/split_agent_instructions.py   # once, to create the split
    uv run experiments/run_agent_instructions.py --status
    uv run experiments/run_agent_instructions.py --batch-size 32 --no-gradient-checkpointing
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

MODEL_ORDER = ["tiny", "medium"]
VARIANTS = ["decoder", "decoder_encoder", "encoder_bottom"]
SEEDS = [0, 1, 2]
ENCODER_BOTTOM_N = 2
DEV_HOURS = 0.05  # 3 min, same fixed convention as the real sweep
MAX_STEPS = 1500
DEFAULT_REPLAY_RATIO = 0.5  # moonshine_voice.lora's own packaged default

MODELS = {
    "tiny": "moonshine-ai/moonshine-streaming-tiny",
    "medium": "moonshine-ai/moonshine-streaming-medium",
}

SPLIT_DIR = REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in/custom_agent_instructions"
TRAIN_MANIFEST = SPLIT_DIR / "train.jsonl"
EVAL_MANIFEST = SPLIT_DIR / "eval5min.jsonl"

WORK_DIR = REPO_ROOT / "lora_work/agent_instructions"
OUT_ROOT = REPO_ROOT / "lora_runs/agent_instructions"
LOG_PATH = HERE / "results/agent_instructions_log.jsonl"

DEFAULT_BATCH_SIZE = 8


def run_id(model: str, variant: str, seed: int, replay_ratio: float = DEFAULT_REPLAY_RATIO) -> str:
    suffix = "" if replay_ratio == DEFAULT_REPLAY_RATIO else f"-rr{replay_ratio:g}"
    return f"{model}-{variant}-seed{seed}{suffix}"


def read_log() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    return [json.loads(line) for line in LOG_PATH.read_text().splitlines() if line.strip()]


def latest_status(rows: list[dict]) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for row in rows:
        latest[row["run_id"]] = row
    return latest


def append_log(row: dict) -> None:
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(row) + "\n")


def build_plan() -> list[tuple[str, str, int]]:
    return [
        (model, variant, seed)
        for seed in SEEDS
        for variant in VARIANTS
        for model in MODEL_ORDER
    ]


def run_one(
    model: str, variant: str, seed: int, batch_size: int, no_checkpointing: bool,
    replay_ratio: float = DEFAULT_REPLAY_RATIO,
):
    rid = run_id(model, variant, seed, replay_ratio)
    out_dir = OUT_ROOT / rid
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "uv", "run", "train_lora_encoder.py",
        "--train-manifest", str(TRAIN_MANIFEST),
        "--eval-manifest", str(EVAL_MANIFEST),
        "--model", MODELS[model],
        "--variant", variant,
        "--dev-hours", str(DEV_HOURS),
        "--seed", str(seed),
        "--replay-ratio", str(replay_ratio),
        "--batch-size", str(batch_size),
        "--max-steps", str(MAX_STEPS),
        "--output-dir", str(out_dir),
        "--work-dir", str(WORK_DIR),
        "--eval",
    ]
    if variant == "encoder_bottom":
        cmd += ["--encoder-bottom-n", str(ENCODER_BOTTOM_N)]
    if no_checkpointing:
        cmd += ["--no-gradient-checkpointing"]
    log_file = out_dir / "run.log"
    started = time.time()
    with open(log_file, "w") as lf:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=lf, stderr=subprocess.STDOUT)
    elapsed = time.time() - started
    # Same disk-saving move as run_sweep.py: the merged export isn't needed
    # for analysis, only summary.json + adapter.safetensors are.
    shutil.rmtree(out_dir / "adapted", ignore_errors=True)
    return proc.returncode, elapsed, out_dir / "summary.json", log_file


def print_table(rows: dict[str, dict], replay_ratio: float = DEFAULT_REPLAY_RATIO) -> None:
    print(f"\n{'run_id':30s} {'status':10s} {'eval_wer':>10s} {'elapsed_s':>10s}")
    for model, variant, seed in build_plan():
        rid = run_id(model, variant, seed, replay_ratio)
        row = rows.get(rid)
        status = row["status"] if row else "pending"
        wer = f"{row['eval_wer']:.2f}" if row and row.get("eval_wer") is not None else "-"
        elapsed = f"{row['elapsed_s']:.0f}" if row and row.get("elapsed_s") is not None else "-"
        print(f"{rid:30s} {status:10s} {wer:>10s} {elapsed:>10s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true", help="print progress table and exit")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--no-gradient-checkpointing", action="store_true")
    ap.add_argument(
        "--replay-ratio", type=float, default=DEFAULT_REPLAY_RATIO,
        help=f"fraction of training batches drawn from the general-domain replay "
        f"corpus (default {DEFAULT_REPLAY_RATIO}, moonshine_voice.lora's own "
        "packaged default). Non-default values get a '-rrN' run_id suffix, same "
        "convention as run_sweep.py, so they can't collide with the default pass's rows.",
    )
    args = ap.parse_args()
    replay_ratio = args.replay_ratio

    if not TRAIN_MANIFEST.exists() or not EVAL_MANIFEST.exists():
        raise SystemExit(
            f"{TRAIN_MANIFEST} / {EVAL_MANIFEST} not found -- "
            "run experiments/split_agent_instructions.py first"
        )

    plan = build_plan()
    if args.status:
        print_table(latest_status(read_log()), replay_ratio)
        return
    if args.dry_run:
        for model, variant, seed in plan:
            print(" ", run_id(model, variant, seed, replay_ratio))
        return

    batch_sizes = batch_size_ladder(args.batch_size)
    latest = latest_status(read_log())
    for model, variant, seed in plan:
        rid = run_id(model, variant, seed, replay_ratio)
        if latest.get(rid, {}).get("status") == "done":
            print(f"skip {rid} (already done)")
            continue

        print(f"=== {rid} ===")
        for batch_size in batch_sizes:
            append_log({
                "run_id": rid, "model": model, "variant": variant, "seed": seed,
                "replay_ratio": replay_ratio, "status": "running",
                "batch_size": batch_size, "ts": time.time(),
            })
            code, elapsed, summary_path, log_file = run_one(
                model, variant, seed, batch_size, args.no_gradient_checkpointing, replay_ratio
            )
            if code == 0 and summary_path.exists():
                summary = json.loads(summary_path.read_text())
                row = {
                    "run_id": rid, "model": model, "variant": variant, "seed": seed,
                    "replay_ratio": replay_ratio, "status": "done",
                    "batch_size": batch_size, "elapsed_s": round(elapsed, 1),
                    "eval_wer": summary.get("eval_wer"),
                    "baseline_dev_loss": summary.get("baseline_dev_loss"),
                    "best_dev_loss": summary.get("best_dev_loss"),
                    "trainable_parameters": summary.get("trainable_parameters"),
                    "best_step": summary.get("best_step"),
                    "ts": time.time(),
                }
                append_log(row)
                latest[rid] = row
                print(f"  done: eval_wer={summary.get('eval_wer')}  ({elapsed:.0f}s, batch={batch_size})")
                break
            if looks_like_oom(log_file) and batch_size != batch_sizes[-1]:
                print(f"  OOM at batch-size {batch_size}, retrying smaller")
                continue
            row = {
                "run_id": rid, "model": model, "variant": variant, "seed": seed,
                "replay_ratio": replay_ratio, "status": "failed",
                "batch_size": batch_size, "elapsed_s": round(elapsed, 1),
                "returncode": code, "log_file": str(log_file), "ts": time.time(),
            }
            append_log(row)
            latest[rid] = row
            print(f"  FAILED (code {code}), see {log_file}")
            break

        print_table(latest, replay_ratio)

    print("\nagent_instructions training sweep complete")


if __name__ == "__main__":
    main()
