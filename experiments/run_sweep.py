#!/usr/bin/env python3
"""Data-scaling x LoRA-variant sweep: tiny/medium x
decoder/decoder_encoder/encoder_bottom x {5,10,20,30} minutes of synthetic
training data, eval'd against the real (conversational, held-out) en-in
recordings.

Scope history: started as tiny/medium x 3 variants x 8 sizes up to 60min
(48 runs, ~1.5-2.5 days estimated) -- cut to tiny-only x
decoder/decoder_encoder x 4 sizes (8 runs, v1) to get a fast first read.
v1's result (decoder_encoder's WER got *worse* as data grew past 5min on
tiny, before recovering some at 30min) raised a real question worth
re-widening for: is that a tiny-capacity effect or a synthetic-data
effect? medium was added back in to answer that, plus encoder_bottom
(the Euphonia-style minimal-acoustic-touch arm), while keeping the 4
data-size points and --max-steps 1500 cap from v1 rather than also
re-widening back to 8 sizes up to 60min -- medium alone is expected to
cost noticeably more than tiny per run (6x the parameters), so this adds
one axis at a time rather than all of them at once. v1's 8 tiny runs are
already `done` in sweep_log.jsonl and get skipped on resume.

Runs each experiment as a subprocess of train_lora_encoder.py, so a crash or
OOM in one run can't corrupt state for the next. Progress is visible at any
time without waiting for the sweep to finish:

    uv run experiments/run_sweep.py --status     # text summary, no runs
    open experiments/plot.png                    # regenerated after each run
    tail -f experiments/sweep_log.jsonl           # raw status/results log

Resumable: re-running skips any run_id already marked "done" in
sweep_log.jsonl, so a killed/interrupted sweep just picks up where it left
off. On OOM (detected from the subprocess's own stderr), the run retries
once with half the batch size (8 -> 4 -> 2 -> 1) before being marked
"failed" -- see README.md's "OOM handling" section for why this was needed
even with gradient checkpointing on.

Ordering: train-data sizes run smallest first (intuitive read order). The
domain audio cache in --work-dir is keyed by manifest name only (not by how
many hours were requested), and a cache built for N hours satisfies any
later request for <= N hours without rebuilding -- so ordering doesn't cost
anything either way once the largest size in the plan has been cached once;
smallest-first was only ever about readability, not speed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent

MODELS = {
    "tiny": "moonshine-ai/moonshine-streaming-tiny",
    "medium": "moonshine-ai/moonshine-streaming-medium",
}
MODEL_ORDER = ["tiny", "medium"]  # tiny already done (v1); medium new -- see module docstring
VARIANTS = ["decoder", "decoder_encoder", "encoder_bottom"]
ENCODER_BOTTOM_N = 2  # Euphonia: bottom 2 of 8 encoder layers recovered ~91% of full-encoder gain
TRAIN_MINUTES = [5, 10, 20, 30]  # still capped at 30min/4 points -- see module docstring
DEV_HOURS = 0.05  # fixed 3 min for every run, so one cache build covers the whole sweep
MAX_STEPS = 1500  # half the packaged default of 3000, to bound worst-case run time

# Baseline (no fine-tune) WER on this exact eval set, from README.org's
# model-comparison table -- included as reference lines on the plot rather
# than re-measured, since evaluate_asr.py already established these on the
# same held-out en-in recordings.
BASELINE_WER = {"tiny": 53.73, "medium": 19.64}

TRAIN_MANIFEST = REPO_ROOT / "data/synthetic/en-in/metadata.jsonl"
EVAL_MANIFEST = REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in/mixed/metadata.jsonl"
WORK_DIR = REPO_ROOT / "lora_work/sweep"
OUT_ROOT = REPO_ROOT / "lora_runs/sweep"
LOG_PATH = HERE / "sweep_log.jsonl"
PLOT_PATH = HERE / "plot.png"

DEFAULT_BATCH_SIZE = 8


# Batch-size ladder, halved on OOM down to 1. The starting point (8) is
# the packaged default, sized for this project's usual 6 GiB Pascal card
# where gradient checkpointing is also on by default (see
# train_lora_encoder.py). Both are overridable on the command line --
# checkpointing trades ~20-30% more compute for lower activation memory,
# not worth paying on a GPU with real VRAM headroom (e.g. a rented 24 GiB
# Ampere+ card), so a vast.ai run would typically pass --batch-size 32
# --no-gradient-checkpointing.
def batch_size_ladder(start: int) -> list[int]:
    sizes = []
    bs = start
    while bs >= 1:
        sizes.append(bs)
        if bs == 1:
            break
        bs //= 2
    return sizes


def run_id(model_size: str, variant: str, minutes: int) -> str:
    return f"{model_size}-{variant}-{minutes}min"


def read_log() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    rows = []
    for line in LOG_PATH.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def latest_status(rows: list[dict]) -> dict[str, dict]:
    """Last-logged row per run_id (a run_id can appear multiple times:
    running -> failed -> running -> done)."""
    latest: dict[str, dict] = {}
    for row in rows:
        latest[row["run_id"]] = row
    return latest


def append_log(row: dict) -> None:
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(row) + "\n")


def run_one(
    model_size: str, variant: str, minutes: int, batch_size: int, no_checkpointing: bool
) -> tuple[int, float, Path, Path]:
    rid = run_id(model_size, variant, minutes)
    out_dir = OUT_ROOT / rid
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "uv", "run", "train_lora_encoder.py",
        "--train-manifest", str(TRAIN_MANIFEST),
        "--eval-manifest", str(EVAL_MANIFEST),
        "--model", MODELS[model_size],
        "--variant", variant,
        "--train-hours", str(minutes / 60),
        "--dev-hours", str(DEV_HOURS),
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
    return proc.returncode, elapsed, out_dir / "summary.json", log_file


def looks_like_oom(log_file: Path) -> bool:
    if not log_file.exists():
        return False
    text = log_file.read_text(errors="ignore")
    return "CUDA out of memory" in text or "OutOfMemoryError" in text


def build_plan(variants: list[str] | None = None) -> list[tuple[str, str, int]]:
    variants = variants if variants is not None else VARIANTS
    return [
        (model, variant, minutes)
        for minutes in TRAIN_MINUTES
        for variant in variants
        for model in MODEL_ORDER
    ]


def regenerate_plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    latest = latest_status(read_log())
    done = [r for r in latest.values() if r["status"] == "done"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=False)
    colors = {"decoder": "tab:blue", "decoder_encoder": "tab:orange", "encoder_bottom": "tab:green"}
    labels = {
        "decoder": "decoder-only",
        "decoder_encoder": "decoder+encoder",
        "encoder_bottom": f"encoder bottom-{ENCODER_BOTTOM_N} (Euphonia-style)",
    }

    for ax, model in zip(axes, MODEL_ORDER):
        for variant in VARIANTS:
            pts = sorted(
                (r["train_minutes"], r["eval_wer"])
                for r in done
                if r["model"] == model and r["variant"] == variant and r.get("eval_wer") is not None
            )
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, marker="o", color=colors[variant], label=labels[variant])
        if model in BASELINE_WER:
            ax.axhline(BASELINE_WER[model], color="gray", linestyle="--", linewidth=1, label="baseline (no fine-tune)")
        ax.set_title(f"{model}-streaming")
        ax.set_xlabel("train minutes (synthetic, cloned voice)")
        ax.set_ylabel("eval WER % (real conversational en-in)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=130)
    plt.close(fig)


def print_status() -> None:
    latest = latest_status(read_log())
    plan = build_plan()
    counts = {"done": 0, "running": 0, "failed": 0, "pending": 0}
    print(f"{'run_id':40s} {'status':10s} {'eval_wer':>10s} {'elapsed_s':>10s}")
    for model, variant, minutes in plan:
        rid = run_id(model, variant, minutes)
        row = latest.get(rid)
        status = row["status"] if row else "pending"
        counts[status] = counts.get(status, 0) + 1
        wer = f"{row['eval_wer']:.2f}" if row and row.get("eval_wer") is not None else "-"
        elapsed = f"{row['elapsed_s']:.0f}" if row and row.get("elapsed_s") is not None else "-"
        print(f"{rid:40s} {status:10s} {wer:>10s} {elapsed:>10s}")
    print(f"\n{counts['done']} done, {counts['running']} running, {counts['failed']} failed, "
          f"{counts.get('pending', 0)} pending, {len(plan)} total")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    ap.add_argument("--status", action="store_true", help="print current progress and exit (no runs, no plot)")
    ap.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
        help=f"starting batch size, halved on OOM down to 1 (default {DEFAULT_BATCH_SIZE}, "
        "sized for a 6 GiB Pascal card -- pass something like 32 on a rented "
        "24 GiB+ Ampere/Ada card for much faster runs)",
    )
    ap.add_argument(
        "--no-gradient-checkpointing", action="store_true",
        help="disable gradient checkpointing for every run (default: on, needed to "
        "avoid OOM on this project's usual 6 GiB card -- skip it on a GPU with "
        "real VRAM headroom to save ~20-30%% compute)",
    )
    ap.add_argument(
        "--variants", type=str, default=None,
        help=f"comma-separated subset of variants to run this invocation "
        f"(default: all of {','.join(VARIANTS)}). Doesn't touch already-'done' "
        "rows either way; just narrows what this pass attempts.",
    )
    args = ap.parse_args()
    batch_sizes = batch_size_ladder(args.batch_size)
    variants = args.variants.split(",") if args.variants else None

    if args.status:
        print_status()
        return

    if not TRAIN_MANIFEST.exists():
        raise SystemExit(
            f"{TRAIN_MANIFEST} not found -- generate it first, see data/synthetic/README.md"
        )

    plan = build_plan(variants)
    print(f"{len(plan)} experiments planned ({len(MODEL_ORDER)} models x {len(variants or VARIANTS)} variants x {len(TRAIN_MINUTES)} sizes)")

    if args.dry_run:
        for model, variant, minutes in plan:
            print(" ", run_id(model, variant, minutes))
        return

    latest = latest_status(read_log())
    for model, variant, minutes in plan:
        rid = run_id(model, variant, minutes)
        if latest.get(rid, {}).get("status") == "done":
            print(f"skip {rid} (already done)")
            continue

        print(f"=== {rid} ===")
        for batch_size in batch_sizes:
            append_log({
                "run_id": rid, "model": model, "variant": variant,
                "train_minutes": minutes, "status": "running",
                "batch_size": batch_size, "ts": time.time(),
            })
            code, elapsed, summary_path, log_file = run_one(
                model, variant, minutes, batch_size, args.no_gradient_checkpointing
            )
            if code == 0 and summary_path.exists():
                summary = json.loads(summary_path.read_text())
                append_log({
                    "run_id": rid, "model": model, "variant": variant,
                    "train_minutes": minutes, "status": "done",
                    "batch_size": batch_size, "elapsed_s": round(elapsed, 1),
                    "eval_wer": summary.get("eval_wer"),
                    "baseline_dev_loss": summary.get("baseline_dev_loss"),
                    "best_dev_loss": summary.get("best_dev_loss"),
                    "trainable_parameters": summary.get("trainable_parameters"),
                    "best_step": summary.get("best_step"),
                    "ts": time.time(),
                })
                print(f"  done: eval_wer={summary.get('eval_wer')}  ({elapsed:.0f}s, batch={batch_size})")
                break
            if looks_like_oom(log_file) and batch_size != batch_sizes[-1]:
                print(f"  OOM at batch-size {batch_size}, retrying smaller")
                continue
            append_log({
                "run_id": rid, "model": model, "variant": variant,
                "train_minutes": minutes, "status": "failed",
                "batch_size": batch_size, "elapsed_s": round(elapsed, 1),
                "returncode": code, "log_file": str(log_file), "ts": time.time(),
            })
            print(f"  FAILED (code {code}), see {log_file}")
            break

        regenerate_plot()

    regenerate_plot()
    print("sweep complete")


if __name__ == "__main__":
    main()
