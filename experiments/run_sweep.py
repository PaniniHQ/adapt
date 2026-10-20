#!/usr/bin/env python3
"""Data-scaling x LoRA-variant sweep: tiny/medium x
decoder/decoder_encoder/encoder_bottom x several minutes of training data,
eval'd against the real (conversational, held-out) en-in recordings.
Two sweep configs (--experiment) share this one script:

- "synthetic" (default): the original sweep, tiny/medium x 3 variants x
  {5,10,20,30} min of synthetic voice-cloned training data. Its results
  live in sweep_log.jsonl/plot.png and are untouched by the other config.
- "real": tiny/medium x 3 variants x {2,5,10,15,20} min of *real* recorded
  training audio (data/generation/.../en-in/news, ~20min total, read from
  news-register prompts) instead of synthetic -- same eval set (en-in
  mixed, ~5.83min, "the 5min set"), same baselines (they're measured on
  that eval set, not on the training data). Logs to sweep_log_real.jsonl
  and plot_real.png so it can't clobber the synthetic sweep's history.
  `small` was considered for this arm too (moonshine-streaming-small
  exists and has an established baseline, 30.97%) but dropped to match
  the synthetic sweep's tiny/medium scope.

Scope history (synthetic): started as tiny/medium x 3 variants x 8 sizes up
to 60min (48 runs, ~1.5-2.5 days estimated) -- cut to tiny-only x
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
already `done` in sweep_log.jsonl and get skipped on resume. The "real"
config exists to isolate whether the synthetic sweep's data-scaling
oddities (see experiments/README.md's "Findings") are an artifact of the
cloned-voice/synthetic-text data rather than a real effect.

Runs each experiment as a subprocess of train_lora_encoder.py, so a crash or
OOM in one run can't corrupt state for the next. Progress is visible at any
time without waiting for the sweep to finish:

    uv run experiments/run_sweep.py --status              # synthetic sweep
    uv run experiments/run_sweep.py --experiment real --status
    open experiments/plot.png / plot_real.png              # redrawn after each run
    tail -f experiments/sweep_log.jsonl / sweep_log_real.jsonl

Resumable: re-running skips any run_id already marked "done" in the config's
log file, so a killed/interrupted sweep just picks up where it left off. On
OOM (detected from the subprocess's own stderr), the run retries once with
half the batch size (8 -> 4 -> 2 -> 1) before being marked "failed" -- see
README.md's "OOM handling" section for why this was needed even with
gradient checkpointing on.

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
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent

VARIANTS = ["decoder", "decoder_encoder", "encoder_bottom"]
# Euphonia: bottom-2-of-8 encoder layers recovered ~91% of full-encoder gain
# -- but neither of this project's models actually has 8 encoder layers
# (tiny: 6, medium: 14 -- checked directly against the loaded models). 2 was
# used unchanged for both throughout this project's whole history, meaning
# every encoder_bottom/encoder_bottom_full result on medium touched a much
# shallower fraction of its depth (2/14 = 14%) than tiny's same n did
# (2/6 = 33%). DEFAULT_ENCODER_BOTTOM_N is the fallback; --encoder-bottom-n
# overrides it per invocation, e.g. to depth-match medium against tiny's
# fraction (33% of 14 ~= 5).
DEFAULT_ENCODER_BOTTOM_N = 2
DEV_HOURS = 0.05  # fixed 3 min for every run, so one cache build covers the whole sweep
MAX_STEPS = 1500  # half the packaged default of 3000, to bound worst-case run time

DEFAULT_BATCH_SIZE = 8
# moonshine_voice.lora's own packaged default (see __main__.py --replay-ratio)
# -- every run so far, in both experiments, used this implicitly since
# run_sweep.py never passed --replay-ratio at all. Named here so run_id()
# can special-case it for backward compatibility (no suffix) the same way
# seed 0 is special-cased.
DEFAULT_REPLAY_RATIO = 0.5
# moonshine_voice.lora's own packaged default (see __main__.py --lr).
DEFAULT_LR = 1e-3
# moonshine_voice.lora's own packaged default (see __main__.py --rank).
DEFAULT_RANK = 8

EVAL_MANIFEST = REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in/mixed/metadata.jsonl"

# Baseline (no fine-tune) WER on this exact eval set, from README.org's
# model-comparison table -- included as reference lines on the plot rather
# than re-measured, since evaluate_asr.py already established these on the
# same held-out en-in recordings. Shared across experiments: the baseline
# depends only on the (unchanged) eval set, not on what trained the adapter.
BASELINE_WER = {"tiny": 53.73, "small": 30.97, "medium": 19.64}

MODELS = {
    "tiny": "moonshine-ai/moonshine-streaming-tiny",
    "small": "moonshine-ai/moonshine-streaming-small",
    "medium": "moonshine-ai/moonshine-streaming-medium",
}


@dataclass(frozen=True)
class SweepConfig:
    model_order: list[str]
    train_minutes: list[int | None]  # None = "all data past the dev slice", see size_tag()
    train_manifest: Path
    work_dir: Path
    out_root: Path
    log_path: Path
    plot_path: Path
    train_label: str  # plot x-axis description of the training data's origin


SWEEPS = {
    "synthetic": SweepConfig(
        model_order=["tiny", "medium"],  # tiny already done (v1); medium new -- see module docstring
        train_minutes=[5, 10, 20, 30],  # still capped at 30min/4 points -- see module docstring
        train_manifest=REPO_ROOT / "data/synthetic/en-in/metadata.jsonl",
        work_dir=REPO_ROOT / "lora_work/sweep",
        out_root=REPO_ROOT / "lora_runs/sweep",
        log_path=HERE / "results/sweep_log.jsonl",
        plot_path=HERE / "results/plot.png",
        train_label="synthetic, cloned voice",
    ),
    "real": SweepConfig(
        model_order=["tiny", "medium"],  # matches the synthetic sweep's scope; small dropped
        train_minutes=[2, 5, 10, 15, 20],  # ~20min total real audio recorded -- see module docstring
        train_manifest=REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in/news/metadata.jsonl",
        work_dir=REPO_ROOT / "lora_work/sweep_real",
        out_root=REPO_ROOT / "lora_runs/sweep_real",
        log_path=HERE / "results/sweep_log_real.jsonl",
        plot_path=HERE / "results/plot_real.png",
        train_label="real recorded audio",
    ),
    # "voice_lora"/"voice_full": the voice-vs-domain isolation experiment
    # (experiments/README.md). Same news-register real audio as "real" above
    # (never agent_instructions data -- the whole point is training on a
    # register unrelated to agent_instructions and checking whether that
    # still helps agent_instructions WER, which would be evidence of
    # speaker-general "voice" transfer rather than just domain-vocab
    # exposure), but at replay_ratio=0 with a lower --lr than any previously
    # tried (--replay-ratio/--lr are passed at the CLI, not baked in here),
    # a single "all data" size instead of a data-scaling curve, and eval'd
    # afterward against both the mixed set and the agent_instructions
    # eval5min.jsonl split by experiments/eval_voice_vs_domain.py (this
    # module's own EVAL_MANIFEST/regenerate_plot only ever look at "mixed").
    # Split in two because "full" (no-LoRA finetune) is tiny-only.
    "voice_lora": SweepConfig(
        model_order=["tiny", "medium"],
        train_minutes=[None],
        train_manifest=REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in/news/metadata.jsonl",
        work_dir=REPO_ROOT / "lora_work/voice_lora",
        out_root=REPO_ROOT / "lora_runs/voice_lora",
        log_path=HERE / "results/voice_lora_log.jsonl",
        plot_path=HERE / "results/plot_voice_lora.png",
        train_label="real recorded audio, all (voice-vs-domain isolation)",
    ),
    "voice_full": SweepConfig(
        model_order=["tiny"],
        train_minutes=[None],
        train_manifest=REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in/news/metadata.jsonl",
        work_dir=REPO_ROOT / "lora_work/voice_full",
        out_root=REPO_ROOT / "lora_runs/voice_full",
        log_path=HERE / "results/voice_full_log.jsonl",
        plot_path=HERE / "results/plot_voice_full.png",
        train_label="real recorded audio, all, full finetune (voice-vs-domain isolation)",
    ),
    # variant=encoder_bottom_full: "full" (whole-model finetune) regressed
    # the conversational eval badly on tiny (~42% -> ~57% WER, diverging
    # almost immediately -- see experiments/README.md). This tests whether
    # that was "too much free capacity" rather than "the LR/replay recipe":
    # full-rank (not LoRA-restricted) finetuning of just the bottom
    # --encoder-bottom-n encoder layers, same site LoRA's encoder_bottom
    # variant touches, at the same lr/replay_ratio "full" used for a clean
    # comparison. Started tiny-only (it was the model with the LoRA-ceiling
    # problem this was meant to fix); medium added after tiny's result came
    # back as the best tiny recipe in the whole isolation experiment, to see
    # if it's a tiny-capacity-specific fix or generalizes.
    "voice_bottom_full": SweepConfig(
        model_order=["tiny", "medium"],
        train_minutes=[None],
        train_manifest=REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in/news/metadata.jsonl",
        work_dir=REPO_ROOT / "lora_work/voice_bottom_full",
        out_root=REPO_ROOT / "lora_runs/voice_bottom_full",
        log_path=HERE / "results/voice_bottom_full_log.jsonl",
        plot_path=HERE / "results/plot_voice_bottom_full.png",
        train_label="real recorded audio, all, encoder-bottom full finetune (voice-vs-domain isolation)",
    ),
    # Does the "best tiny recipe" (encoder_bottom_full, ebn6, lr2e-05, rr0 --
    # see voice_bottom_full above) still work if the ~20min of training audio
    # is Chatterbox-cloned from just a 30s real reference instead of actually
    # recorded? train_manifest here is data/synthetic/voice_clone_30s/en-in's
    # output: the same news/metadata.jsonl *text* re-synthesized in the
    # cloned voice (generate_from_manifest.py), so the only variable that
    # changes vs. voice_bottom_full's real-audio run is real-recording vs.
    # 30s-clone -- text/register held constant for a clean comparison.
    "voice_bottom_full_clone30s": SweepConfig(
        model_order=["tiny"],
        train_minutes=[None],
        train_manifest=REPO_ROOT / "data/synthetic/voice_clone_30s/en-in/metadata.jsonl",
        work_dir=REPO_ROOT / "lora_work/voice_bottom_full_clone30s",
        out_root=REPO_ROOT / "lora_runs/voice_bottom_full_clone30s",
        log_path=HERE / "results/voice_bottom_full_clone30s_log.jsonl",
        plot_path=HERE / "results/plot_voice_bottom_full_clone30s.png",
        train_label="cloned voice (30s real reference), all, encoder-bottom full finetune",
    ),
    # Round 2 of the isolation experiment, porting Whistle's round-2 voice recipe
    # (whistle/run_sweep.py voice2): the same news-only audio and best
    # encoder_bottom_full settings, plus token KD from the frozen base model
    # (--kd-weight) and/or waveform augmentation (--augment).
    "voice2": SweepConfig(
        model_order=["tiny", "medium"],
        train_minutes=[None],
        train_manifest=REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in/news/metadata.jsonl",
        work_dir=REPO_ROOT / "lora_work/voice_bottom_full",
        out_root=REPO_ROOT / "lora_runs/moonshine_voice2",
        log_path=HERE / "results/moonshine_voice2_log.jsonl",
        plot_path=HERE / "results/plot_moonshine_voice2.png",
        train_label="real recorded audio, all, encoder-bottom full finetune + KD / augmentation",
    ),
}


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


def size_tag(minutes: int | None) -> str:
    # None = no --train-hours cap, i.e. "all data past the dev slice" (see
    # run_one()) -- matches run_agent_instructions_scaling.py's convention.
    return "all" if minutes is None else f"{minutes}min"


def run_id(
    model_size: str, variant: str, minutes: int | None, seed: int = 0,
    replay_ratio: float = DEFAULT_REPLAY_RATIO, lr: float = DEFAULT_LR,
    encoder_bottom_n: int = DEFAULT_ENCODER_BOTTOM_N, rank: int = DEFAULT_RANK,
    kd_weight: float = 0.0, augment: bool = False,
) -> str:
    # seed 0 / the default replay ratio / the default lr / the default
    # encoder-bottom-n / the default rank keep the un-suffixed name already
    # used by every run logged so far, so existing "done" rows stay
    # resumable as-is.
    suffix = "" if seed == 0 else f"-seed{seed}"
    if replay_ratio != DEFAULT_REPLAY_RATIO:
        suffix += f"-rr{replay_ratio:g}"
    if lr != DEFAULT_LR:
        suffix += f"-lr{lr:g}"
    if encoder_bottom_n != DEFAULT_ENCODER_BOTTOM_N:
        suffix += f"-ebn{encoder_bottom_n}"
    if rank != DEFAULT_RANK:
        suffix += f"-rank{rank}"
    if kd_weight:
        suffix += f"-kd{kd_weight:g}"
    if augment:
        suffix += "-aug"
    return f"{model_size}-{variant}-{size_tag(minutes)}{suffix}"


def read_log(cfg: SweepConfig) -> list[dict]:
    if not cfg.log_path.exists():
        return []
    rows = []
    for line in cfg.log_path.read_text().splitlines():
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


def append_log(cfg: SweepConfig, row: dict) -> None:
    with open(cfg.log_path, "a") as f:
        f.write(json.dumps(row) + "\n")


def run_one(
    cfg: SweepConfig, model_size: str, variant: str, minutes: int, seed: int,
    replay_ratio: float, lr: float, batch_size: int, no_checkpointing: bool,
    encoder_bottom_n: int = DEFAULT_ENCODER_BOTTOM_N, rank: int = DEFAULT_RANK,
    kd_weight: float = 0.0, augment: bool = False,
) -> tuple[int, float, Path, Path]:
    rid = run_id(model_size, variant, minutes, seed, replay_ratio, lr, encoder_bottom_n, rank, kd_weight, augment)
    out_dir = cfg.out_root / rid
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "uv", "run", "train_lora_encoder.py",
        "--train-manifest", str(cfg.train_manifest),
        "--eval-manifest", str(EVAL_MANIFEST),
        "--model", MODELS[model_size],
        "--variant", variant,
        "--dev-hours", str(DEV_HOURS),
        "--seed", str(seed),
        "--replay-ratio", str(replay_ratio),
        "--lr", str(lr),
        "--rank", str(rank),
        "--batch-size", str(batch_size),
        "--max-steps", str(MAX_STEPS),
        "--output-dir", str(out_dir),
        "--work-dir", str(cfg.work_dir),
        "--eval",
    ]
    if replay_ratio == 0.0:
        # fit_adapter's own use_replay = replay_ratio > 0 and replay_index is
        # not None already makes replay_ratio=0 a no-op for training, so
        # building the replay cache at all here is pure waste -- an
        # unnecessary yodas-en-replay download/index that can fail (e.g.
        # offline/blocked-network remote hosts) for no behavioral difference.
        # --no-replay skips that cache build entirely.
        cmd += ["--no-replay"]
    if minutes is not None:
        # None = no --train-hours cap -- moonshine_voice.lora.train then uses
        # everything in the manifest past the --dev-hours holdout.
        cmd += ["--train-hours", str(minutes / 60)]
    if variant in (
        "encoder_bottom", "encoder_bottom_full", "encoder_full_decoder_lora", "encoder_full_cross_full",
    ):
        cmd += ["--encoder-bottom-n", str(encoder_bottom_n)]
    if no_checkpointing:
        cmd += ["--no-gradient-checkpointing"]
    if kd_weight:
        cmd += ["--kd-weight", str(kd_weight)]
    if augment:
        cmd += ["--augment"]
    log_file = out_dir / "run.log"
    started = time.time()
    with open(log_file, "w") as lf:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=lf, stderr=subprocess.STDOUT)
    elapsed = time.time() - started
    # The merged "adapted" export (a full model checkpoint, ~1GB for medium)
    # isn't needed for the sweep's own analysis -- only summary.json and the
    # small adapter.safetensors are -- and at seed-sweep scale (150+ runs)
    # keeping every one of them exhausts disk (this is exactly how the last
    # run of the single-seed real sweep failed: "No space left on device").
    shutil.rmtree(out_dir / "adapted", ignore_errors=True)
    return proc.returncode, elapsed, out_dir / "summary.json", log_file


def looks_like_oom(log_file: Path) -> bool:
    if not log_file.exists():
        return False
    text = log_file.read_text(errors="ignore")
    return "CUDA out of memory" in text or "OutOfMemoryError" in text


def build_plan(
    cfg: SweepConfig, variants: list[str] | None = None, seeds: list[int] | None = None,
    models: list[str] | None = None,
) -> list[tuple[str, str, int, int]]:
    variants = variants if variants is not None else VARIANTS
    seeds = seeds if seeds is not None else [0]
    models = models if models is not None else cfg.model_order
    # seed outermost: seed 0 (already-run grid, for either experiment) is
    # entirely "done" and skips instantly, then each additional seed runs
    # as a full pass -- no effect on correctness, just readable progress.
    return [
        (model, variant, minutes, seed)
        for seed in seeds
        for minutes in cfg.train_minutes
        for variant in variants
        for model in models
    ]


def regenerate_plot(cfg: SweepConfig) -> None:
    import statistics

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    latest = latest_status(read_log(cfg))
    # Only the default replay ratio and default lr: rows logged for an
    # alternate --replay-ratio or --lr pass (their run_id has a "-rrN"/"-lrN"
    # suffix, see run_id()) are a separate experiment and would silently
    # corrupt this plot's mean/stdev if mixed in -- analyzed on their own.
    done = [
        r for r in latest.values()
        if r["status"] == "done"
        and r.get("replay_ratio", DEFAULT_REPLAY_RATIO) == DEFAULT_REPLAY_RATIO
        and r.get("lr", DEFAULT_LR) == DEFAULT_LR
        # this plot is an x=train_minutes line chart; a "voice_lora"/"voice_full"
        # row (single fixed "all data" size, train_minutes=None) has no x to
        # plot and would crash matplotlib -- those experiments get their own
        # table-style report instead, see experiments/README.md.
        and r.get("train_minutes") is not None
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=False)
    colors = {"decoder": "tab:blue", "decoder_encoder": "tab:orange", "encoder_bottom": "tab:green"}
    labels = {
        "decoder": "decoder-only",
        "decoder_encoder": "decoder+encoder",
        "encoder_bottom": f"encoder bottom-{DEFAULT_ENCODER_BOTTOM_N} (Euphonia-style)",
    }

    for ax, model in zip(axes, cfg.model_order):
        for variant in VARIANTS:
            # Group by train_minutes and average across whatever seeds have
            # finished for that cell -- with multiple seeds this plots
            # mean +/- stdev instead of one noisy point per size, since a
            # single seed's WER swing is comparable in magnitude to the
            # data-scaling effect itself (see experiments/README.md).
            by_minutes: dict[int, list[float]] = {}
            for r in done:
                if (
                    r["model"] == model and r["variant"] == variant
                    and r.get("eval_wer") is not None
                ):
                    by_minutes.setdefault(r["train_minutes"], []).append(r["eval_wer"])
            if not by_minutes:
                continue
            xs = sorted(by_minutes)
            means = [statistics.fmean(by_minutes[x]) for x in xs]
            ax.plot(xs, means, marker="o", color=colors[variant], label=labels[variant])
            if max(len(by_minutes[x]) for x in xs) > 1:
                stdevs = [
                    statistics.stdev(by_minutes[x]) if len(by_minutes[x]) > 1 else 0.0
                    for x in xs
                ]
                lo = [m - s for m, s in zip(means, stdevs)]
                hi = [m + s for m, s in zip(means, stdevs)]
                ax.fill_between(xs, lo, hi, color=colors[variant], alpha=0.15)
        if model in BASELINE_WER:
            ax.axhline(BASELINE_WER[model], color="gray", linestyle="--", linewidth=1, label="baseline (no fine-tune)")
        ax.set_title(f"{model}-streaming")
        ax.set_xlabel(f"train minutes ({cfg.train_label})")
        ax.set_ylabel("eval WER % (real conversational en-in)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(cfg.plot_path, dpi=130)
    plt.close(fig)


def print_status(
    cfg: SweepConfig, seeds: list[int] | None = None,
    replay_ratio: float = DEFAULT_REPLAY_RATIO, lr: float = DEFAULT_LR,
    encoder_bottom_n: int = DEFAULT_ENCODER_BOTTOM_N, rank: int = DEFAULT_RANK,
    kd_weight: float = 0.0, augment: bool = False,
) -> None:
    latest = latest_status(read_log(cfg))
    plan = build_plan(cfg, seeds=seeds)
    counts = {"done": 0, "running": 0, "failed": 0, "pending": 0}
    print(f"{'run_id':40s} {'status':10s} {'eval_wer':>10s} {'elapsed_s':>10s}")
    for model, variant, minutes, seed in plan:
        rid = run_id(model, variant, minutes, seed, replay_ratio, lr, encoder_bottom_n, rank, kd_weight, augment)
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
    ap.add_argument(
        "--experiment", choices=sorted(SWEEPS), default="synthetic",
        help="which sweep config to run: 'synthetic' (default, original "
        "voice-cloned data) or 'real' (real recorded training audio) -- "
        "see module docstring. Each has its own log/plot/output paths.",
    )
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
    ap.add_argument(
        "--models", type=str, default=None,
        help="comma-separated subset of models to run this invocation "
        "(default: the experiment config's own model_order). Doesn't touch "
        "already-'done' rows either way; just narrows what this pass attempts "
        "-- e.g. --models medium to add a model-specific value to an "
        "experiment without re-running every other model in it.",
    )
    ap.add_argument(
        "--seeds", type=str, default="0",
        help="comma-separated seeds to run each (model, variant, size) cell "
        "at (default: just seed 0). A single seed is cheap to run but not "
        "enough to tell a real data-scaling effect from run-to-run training "
        "noise (LoRA init + batch order + a noisy early-stopping check on a "
        "tiny dev split) -- pass e.g. --seeds 0,1,2,3,4 to get a mean +/- "
        "stdev per cell instead of one noisy point. Seed 0 reuses whatever "
        "is already 'done' under the un-suffixed run_id; other seeds get "
        "their own '-seedN' run_id and output dir.",
    )
    ap.add_argument(
        "--replay-ratio", type=float, default=DEFAULT_REPLAY_RATIO,
        help=f"fraction of training batches drawn from the general-domain "
        f"replay corpus, and (when >0) also folded into the early-stopping "
        f"score as in_domain_loss + general_loss (default {DEFAULT_REPLAY_RATIO}, "
        "moonshine_voice.lora's own packaged default -- every run so far used "
        "this implicitly). 0 disables replay entirely (equivalent to "
        "--no-replay): pure in-domain personalization, no general-domain "
        "term in checkpoint selection. Worth sweeping for a single-fixed-"
        "speaker on-device use case, where unlike the package's presumed "
        "target use case, generalizing to *other* speakers doesn't matter, "
        "so replay may be actively fighting personalization rather than "
        "usefully preventing forgetting -- see experiments/README.md's "
        "checkpoint-selection critique. Non-default values get a "
        "'-rrN' run_id suffix so they can't collide with the default's rows.",
    )
    ap.add_argument(
        "--lr", type=float, default=DEFAULT_LR,
        help=f"learning rate (default {DEFAULT_LR}, moonshine_voice.lora's own "
        "packaged default). Diagnostic axis: since 'step' (driving --max-steps/"
        "--eval-every/--patience) counts replay batches together with domain "
        "batches, a higher --replay-ratio also means far fewer *domain* "
        "gradient updates happen within the same step budget (e.g. only ~20%% "
        "of steps are domain updates at replay_ratio=0.8) -- so replay's "
        "apparent benefit may just be a milder/slower effective training "
        "schedule on the tiny personalization set, not something intrinsic "
        "to replay's content. Testing --replay-ratio 0 with a lower --lr "
        "checks that directly: if a low-LR, no-replay run recovers similar "
        "results to the high-replay-ratio runs, the mechanism is training "
        "intensity, not replay content. Non-default values get a '-lrN' "
        "run_id suffix so they can't collide with the default's rows.",
    )
    ap.add_argument(
        "--encoder-bottom-n", type=int, default=DEFAULT_ENCODER_BOTTOM_N,
        help=f"number of bottom encoder layers touched by 'encoder_bottom'/"
        f"'encoder_bottom_full' (default {DEFAULT_ENCODER_BOTTOM_N}, applies "
        "to both models identically unless overridden -- see the constant's "
        "comment above: 2 is a much shallower depth-fraction of medium's 14 "
        "encoder layers than of tiny's 6, so a medium-specific value is "
        "worth trying, e.g. 5 to depth-match tiny's 2/6 ~= 33%. Non-default "
        "values get a '-ebnN' run_id suffix so they can't collide with the "
        "default's rows.",
    )
    ap.add_argument(
        "--rank", type=int, default=DEFAULT_RANK,
        help=f"LoRA rank for the 'decoder'/'decoder_encoder'/'encoder_bottom' "
        f"variants (default {DEFAULT_RANK}, moonshine_voice.lora's own "
        "packaged default). No effect on 'full'/'encoder_bottom_full' "
        "(no LoRA involved). Non-default values get a '-rankN' run_id "
        "suffix so they can't collide with the default's rows.",
    )
    ap.add_argument(
        "--kd-weight", type=float, default=0.0,
        help="token KD from the frozen base model (train_lora_encoder.py --kd-weight); "
        "non-zero values get a '-kdN' run_id suffix",
    )
    ap.add_argument(
        "--augment", action="store_true",
        help="speed/gain/noise augmentation of training clips; adds an '-aug' run_id suffix",
    )
    args = ap.parse_args()
    cfg = SWEEPS[args.experiment]
    batch_sizes = batch_size_ladder(args.batch_size)
    variants = args.variants.split(",") if args.variants else None
    models = args.models.split(",") if args.models else None
    seeds = [int(s) for s in args.seeds.split(",")]
    replay_ratio = args.replay_ratio
    lr = args.lr
    encoder_bottom_n = args.encoder_bottom_n
    rank = args.rank

    if args.status:
        print_status(cfg, seeds, replay_ratio, lr, encoder_bottom_n, rank, args.kd_weight, args.augment)
        return

    if not cfg.train_manifest.exists():
        raise SystemExit(
            f"{cfg.train_manifest} not found -- generate/record it first"
        )

    plan = build_plan(cfg, variants, seeds, models)
    print(f"{len(plan)} experiments planned ({len(models or cfg.model_order)} models x {len(variants or VARIANTS)} variants x {len(cfg.train_minutes)} sizes x {len(seeds)} seeds, replay_ratio={replay_ratio}, lr={lr}, encoder_bottom_n={encoder_bottom_n}, rank={rank})")

    if args.dry_run:
        for model, variant, minutes, seed in plan:
            print(" ", run_id(model, variant, minutes, seed, replay_ratio, lr, encoder_bottom_n, rank, args.kd_weight, args.augment))
        return

    latest = latest_status(read_log(cfg))
    for model, variant, minutes, seed in plan:
        rid = run_id(model, variant, minutes, seed, replay_ratio, lr, encoder_bottom_n, rank, args.kd_weight, args.augment)
        if latest.get(rid, {}).get("status") == "done":
            print(f"skip {rid} (already done)")
            continue

        print(f"=== {rid} ===")
        for batch_size in batch_sizes:
            append_log(cfg, {
                "run_id": rid, "model": model, "variant": variant,
                "train_minutes": minutes, "seed": seed, "replay_ratio": replay_ratio,
                "lr": lr, "encoder_bottom_n": encoder_bottom_n, "rank": rank, "status": "running",
                "batch_size": batch_size, "ts": time.time(),
            })
            code, elapsed, summary_path, log_file = run_one(
                cfg, model, variant, minutes, seed, replay_ratio, lr, batch_size,
                args.no_gradient_checkpointing, encoder_bottom_n, rank, args.kd_weight, args.augment,
            )
            if code == 0 and summary_path.exists():
                summary = json.loads(summary_path.read_text())
                append_log(cfg, {
                    "run_id": rid, "model": model, "variant": variant,
                    "train_minutes": minutes, "seed": seed, "replay_ratio": replay_ratio,
                    "lr": lr, "encoder_bottom_n": encoder_bottom_n, "rank": rank, "status": "done",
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
            append_log(cfg, {
                "run_id": rid, "model": model, "variant": variant,
                "train_minutes": minutes, "seed": seed, "replay_ratio": replay_ratio,
                "lr": lr, "encoder_bottom_n": encoder_bottom_n, "rank": rank, "status": "failed",
                "batch_size": batch_size, "elapsed_s": round(elapsed, 1),
                "returncode": code, "log_file": str(log_file), "ts": time.time(),
            })
            print(f"  FAILED (code {code}), see {log_file}")
            break

        regenerate_plot(cfg)

    regenerate_plot(cfg)
    print("sweep complete")


if __name__ == "__main__":
    main()
