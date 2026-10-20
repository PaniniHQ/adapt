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

--sweep prune runs the single-speaker encoder depth-pruning grid instead
(prune_runs(); log experiments/results/whistle_prune_log.jsonl, outputs
lora_runs/whistle_prune/). It needs lora_runs/whistle_prune_probe/
backward.json from `whistle/prune.py backward` for the kept layer sets.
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


PRUNE_OUT_ROOT = REPO_ROOT / "lora_runs/whistle_prune"
PRUNE_LOG = REPO_ROOT / "experiments/results/whistle_prune_log.jsonl"
PRUNE_BACKWARD = REPO_ROOT / "lora_runs/whistle_prune_probe/backward.json"


def prune_runs():
    """Encoder depth pruning, trained on the same news clips. Kept layers per depth are the greedy
    backward-elimination path (teacher-forced CE, no training). Every kept layer, its lane-mixing params and
    the final encoder norm train (encoder_bottom_full --n k); --kd-weight distils from the unpruned base.
    A pruned encoder starts far from a working model, so the step budget is doubled vs. round 1."""
    # best (lowest mean teacher-forced CE) subset per depth among the backward-elimination path and
    # prune.py probe's fixed subsets: the path is greedy, so it can miss e.g. keep [0, 7] at k=2
    cands = [(r["keep"], r["mean_ce"]) for r in json.loads(PRUNE_BACKWARD.read_text())["path"]]
    probe = PRUNE_BACKWARD.with_name("probe.json")
    if probe.exists():
        cands += [(r["keep"], (r["mixed_ce"] + r["agent_eval5min_ce"]) / 2)
                  for r in json.loads(probe.read_text())["runs"].values() if r.get("fix_offsets", True)]
    path = {}
    for keep, ce in sorted(cands, key=lambda c: c[1], reverse=True):
        path[len(keep)] = ",".join(map(str, keep))
    common = {"variant": "encoder_bottom_full", "max_steps": 3000}
    grid = [(f"base-k{k}", {"variant": "base", "keep_layers": path[k]}) for k in (6, 4, 2)]
    for k in (6, 4, 2):
        arm = common | {"n": k, "keep_layers": path[k], "lr": 5e-5}
        grid += [(f"ce-k{k}-lr5e-5-s0", arm | {"seed": 0})]
        grid += [(f"kd-k{k}-lr5e-5-s0", arm | {"seed": 0, "kd_weight": 0.5})]
    # added mid-sweep (and run ahead of the k4 token-KD follow-ups below) after ce/kd-k6 overfit the 17 min of
    # news by step ~300: also match the base encoder's output on every 80 ms frame (train.py --feat-kd-weight),
    # a far denser target than one distribution per output token
    for k in (6, 4, 2):
        grid += [(f"fkd-k{k}-lr5e-5-s0", common | {"n": k, "keep_layers": path[k], "lr": 5e-5, "seed": 0,
                                                   "kd_weight": 0.5, "feat_kd_weight": 1.0})]
    grid += [("fkd-k4-lr5e-5-rr0.5-s0", common | {"n": 4, "keep_layers": path[4], "lr": 5e-5, "seed": 0,
                                                  "kd_weight": 0.5, "feat_kd_weight": 1.0, "replay_ratio": 0.5})]
    # follow-ups on the frame-distilled arm, which (unlike ce/kd) kept improving to step 1500 at k6: more audio for
    # the dense target (replay), a stronger frame weight, and the decoder free to adapt too. These replaced five
    # k4 token-KD follow-ups (seeds, lr 2e-5/1e-4, replay, everything trainable) after kd-k4-s0 stayed >100% WER.
    fkd = common | {"lr": 5e-5, "seed": 0, "kd_weight": 0.5, "feat_kd_weight": 1.0}
    grid += [("fkd-k6-lr5e-5-rr0.5-s0", fkd | {"n": 6, "keep_layers": path[6], "replay_ratio": 0.5})]
    grid += [(f"fkd-k{k}-fw4-lr5e-5-s0", fkd | {"n": k, "keep_layers": path[k], "feat_kd_weight": 4.0}) for k in (6, 4)]
    grid += [("fkd-k4-full-lr2e-5-s0", fkd | {"variant": "full", "n": 4, "keep_layers": path[4], "lr": 2e-5})]
    # k4 and k2 stay >100% WER under every loss, k6 is the only depth that gets close: fill in k7 and k5 to map
    # the WER-vs-depth curve between 6 and 8
    grid += [(f"fkd-k{k}-lr5e-5-s0", fkd | {"n": k, "keep_layers": path[k]}) for k in (7, 5)]
    return grid


SHRINK_OUT_ROOT = REPO_ROOT / "lora_runs/whistle_shrink"
SHRINK_LOG = REPO_ROOT / "experiments/results/whistle_shrink_log.jsonl"
AGENT_TRAIN = RECORDINGS / "custom_agent_instructions/train.jsonl"


def news_agent_manifest():
    """news + custom_agent_instructions/train (disjoint from eval5min), shuffled with a fixed seed so train.py's
    3-min dev tail holds both. Absolute audio paths. This sweep adapts to the user's domain as well as voice,
    so agent_eval5min becomes an in-domain test; mixed / instruction / question stay fully held out."""
    import random

    rows = []
    for m in (TRAIN, AGENT_TRAIN):
        rows += [json.loads(l) | {"audio": str(m.parent / json.loads(l)["audio"])}
                 for l in m.read_text().splitlines() if l.strip()]
    random.Random(0).shuffle(rows)
    path = SHRINK_OUT_ROOT / "train_news_agent.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def shrink_runs():
    """Recover what whistle/shrink.py's zero-training size edits cost: decoder-side fine-tune (decoder_full) on
    news + agent-instruction clips, token-KD from the published model. ref-* arms train the unshrunk model the
    same way, i.e. how much of any gain is the domain data rather than the edit."""
    import shrink

    train = news_agent_manifest()
    common = {"variant": "decoder_full", "train_manifest": train, "lr": 5e-5, "max_steps": 3000, "seed": 0,
              "kd_weight": 0.5}
    edits = shrink.variants()
    # the zero-training scores of these edits are in lora_runs/whistle_shrink_probe (eval_whistle.py shrink)
    picked = {"s4608-emb2": edits["c-s4608-emb2"],                  # 12.1 MB
              "s2304-1bit-emb2": edits["c-s2304-1bit-emb2"],        # 11.2 MB
              "s2304-1bit-emb2-dd24": edits["c-s2304-1bit-emb2-dd24"],  # 10.0 MB
              "s1152-1bit-emb2-dd24": edits["c-s2304-1bit-emb2-dd24"] | {"slots": 1152}}  # ~9.8 MB
    grid = [("ref-kd", common)]
    grid += [(f"{name}-kd", common | {"shrink": json.dumps(spec)}) for name, spec in picked.items()]
    # general-English replay against overfitting the 32 min, on the 10 MB edit
    grid += [("s2304-1bit-emb2-dd24-kd-rr0.5", common | {"shrink": json.dumps(picked["s2304-1bit-emb2-dd24"]),
                                                         "replay_ratio": 0.5})]
    # added after ref-kd / s4608-emb2-kd: CE on the 29 min fits it (dev CE improves, mixed WER gets worse, even
    # unshrunk), so recover toward the published model instead -- pure distillation (kd 1.0, no CE) with general
    # replay -- and, separately, train only the parts the edit touched
    kd = common | {"kd_weight": 1.0, "replay_ratio": 0.5}
    grid += [("s2304-1bit-emb2-kd1-rr0.5", kd | {"shrink": json.dumps(picked["s2304-1bit-emb2"])})]
    grid += [("s2304-1bit-emb2-eng-kd1-rr0.5", kd | {"variant": "engram_only", "lr": 1e-4,
                                                     "shrink": json.dumps(picked["s2304-1bit-emb2"])})]
    grid += [("s2304-1bit-emb2-dd24-kd1-rr0.5", kd | {"shrink": json.dumps(picked["s2304-1bit-emb2-dd24"])})]
    # the whole model free to recover, not just the decoder side: round 1's voice gains came from the encoder
    # (encoder_bottom_full / lora_all), so the edit's cost can be paid back from anywhere. lr per round 1's recipes.
    full = common | {"variant": "full", "lr": 2e-5}
    grid += [("ref-full-kd", full)]
    grid += [(f"{name}-full-kd", full | {"shrink": json.dumps(picked[name])})
             for name in ("s2304-1bit-emb2", "s2304-1bit-emb2-dd24")]
    # after s2304-1bit-emb2-kd1-rr0.5 recovered to ~2pp of base where the kd 0.5 / no-replay arms didn't: the same
    # general replay for the whole-model recovery. CE stays at 0.5 -- it's the only voice signal (the teacher has none)
    grid += [(f"{name}-full-kd-rr0.5", full | {"shrink": json.dumps(picked[name]), "replay_ratio": 0.5})
             for name in ("s2304-1bit-emb2", "s2304-1bit-emb2-dd24")]
    grid += [("s2304-1bit-emb2-lora-eng-kd", common | {"variant": "lora_all_engram", "lr": 1e-4,
                                                       "shrink": json.dumps(picked["s2304-1bit-emb2"])})]
    # seeds 1-2 of the three arms the write-up leans on (seed 0 is the unsuffixed run above)
    best = {"ref-full-kd": full,
            "s2304-1bit-emb2-lora-eng-kd": common | {"variant": "lora_all_engram", "lr": 1e-4,
                                                     "shrink": json.dumps(picked["s2304-1bit-emb2"])},
            "s2304-1bit-emb2-dd24-full-kd": full | {"shrink": json.dumps(picked["s2304-1bit-emb2-dd24"])}}
    grid += [(f"{name}-s{s}", spec | {"seed": s}) for s in (1, 2) for name, spec in best.items()]
    return grid


VOICE2_OUT_ROOT = REPO_ROOT / "lora_runs/whistle_voice2"
VOICE2_LOG = REPO_ROOT / "experiments/results/whistle_voice2_log.jsonl"


def pseudo_label_manifest():
    """news with whisper-small's transcripts (experiments/eval_whistle.py's cached zero-shot hypotheses, 8.5% WER
    on news) in place of the real ones, dev tail included: the setting where the user's audio is never
    transcribed by hand."""
    hyps = json.loads((REPO_ROOT / "experiments/results/whistle_compare/whisper-small__news.json").read_text())["hyps"]
    rows = [json.loads(l) for l in TRAIN.read_text().splitlines() if l.strip()]
    assert len(rows) == len(hyps)
    path = VOICE2_OUT_ROOT / "train_news_whisper_small.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r | {"audio": str(TRAIN.parent / r["audio"]), "text": h}) + "\n"
                            for r, h in zip(rows, hyps) if h.strip()))
    return str(path)


def voice2_runs():
    """Round 2 of acoustic adaptation, same isolation design as round 1 (train on news only, score on registers
    with no shared vocabulary). After the shrink sweep's unshrunk whole-model + token-KD run beat every round-1
    recipe: is the published model as a teacher what makes voice training transfer? Plus waveform augmentation
    against the 30-60 epochs, whisper-small pseudo-labels in place of real transcripts, and the 11.2 MB shrink
    trained on voice alone."""
    import shrink

    kd = {"kd_weight": 0.5}
    full = {"variant": "full", "lr": 2e-5} | kd
    n3 = {"variant": "encoder_bottom_full", "n": 3, "lr": 2e-5} | kd
    lora = {"variant": "lora_all", "lr": 1e-4} | kd
    grid = []
    for s in SEEDS:
        grid += [(f"full-kd-s{s}", full | {"seed": s}), (f"n3-kd-s{s}", n3 | {"seed": s}),
                 (f"lora_all-kd-s{s}", lora | {"seed": s})]
    aug = {"augment": True, "seed": 0, "max_steps": 3000}
    grid += [("n3-aug-s0", {"variant": "encoder_bottom_full", "n": 3, "lr": 2e-5} | aug),
             ("n3-kd-aug-s0", n3 | aug), ("full-kd-aug-s0", full | aug)]
    pl = pseudo_label_manifest()
    grid += [("full-kd-pl-s0", full | {"seed": 0, "train_manifest": pl}),
             ("n3-kd-pl-s0", n3 | {"seed": 0, "train_manifest": pl})]
    small = json.dumps(shrink.variants()["c-s2304-1bit-emb2"])
    grid += [("s2304-lora-eng-kd-s0", {"variant": "lora_all_engram", "lr": 1e-4, "seed": 0, "shrink": small} | kd),
             ("s2304-full-kd-s0", full | {"seed": 0, "shrink": small})]
    # added after the first results: n3 + KD transfers to both unrelated registers, so probe around it (depth, KD
    # weight, lr), then pair it with the shrink edit -- encoder bottom for voice, engram/embedding to pay back the
    # edit -- on news alone and on news + agent instructions (the restricted-use-case setting of the shrink sweep)
    grid += [("n2-kd-s0", n3 | {"n": 2, "seed": 0}), ("n4-kd-s0", n3 | {"n": 4, "seed": 0}),
             ("n3-kd0.3-s0", n3 | {"kd_weight": 0.3, "seed": 0}), ("n3-kd0.8-s0", n3 | {"kd_weight": 0.8, "seed": 0}),
             ("n3-kd-lr5e-5-s0", n3 | {"lr": 5e-5, "seed": 0})]
    n3eng = n3 | {"variant": "encoder_bottom_engram", "shrink": small}
    na = news_agent_manifest()
    dd24 = json.dumps(shrink.variants()["c-s2304-1bit-emb2-dd24"])
    grid += [(f"s2304-n3eng-kd-s{s}", n3eng | {"seed": s}) for s in (0, 1)]
    grid += [("n3-kd-na-s0", n3 | {"seed": 0, "train_manifest": na}),
             ("s2304-n3eng-kd-na-s0", n3eng | {"seed": 0, "train_manifest": na}),
             ("s2304-dd24-n3eng-kd-na-s0", n3eng | {"seed": 0, "train_manifest": na, "shrink": dd24})]
    # n3 + KD + augmentation was the best voice arm on seed 0: seeds, and its two neighbours
    grid += [(f"n3-kd-aug-s{s}", n3 | aug | {"seed": s}) for s in (1, 2)]
    grid += [("n3-kd-lr5e-5-aug-s0", n3 | aug | {"lr": 5e-5}), ("full-kd-aug-s1", full | aug | {"seed": 1})]
    # two stages for small + voice: n3-kd-aug on news alone, then the shrink sweep's best 11.2 MB recovery recipe
    # (s2304-1bit-emb2-lora-eng-kd: news + agent instructions) starting from -- and distilling from -- the
    # stage-1 weights. A record splice of the two .cact files (lora_runs/whistle_splice) said they compose.
    for s in (0, 1):
        stage1 = f"stage1-n3-kd-aug-s{s}"
        grid += [(stage1, n3 | aug | {"seed": s, "save_float": True})]
        grid += [(f"two-stage-s2304-lora-eng-kd-s{s}", kd | {
            "variant": "lora_all_engram", "lr": 1e-4, "seed": s, "max_steps": 3000, "train_manifest": na,
            "shrink": small, "checkpoint": str(VOICE2_OUT_ROOT / stage1 / "float.safetensors")})]
    # the same second stage for the shrink sweep's whole-model arms: unshrunk (ref-full-kd) and 9.99 MB (dd24)
    stage2 = full | {"max_steps": 3000, "train_manifest": na}
    grid += [("two-stage-ref-full-kd-s0", stage2 | {
                 "seed": 0, "checkpoint": str(VOICE2_OUT_ROOT / "stage1-n3-kd-aug-s0" / "float.safetensors")}),
             ("two-stage-s2304-dd24-full-kd-s1", stage2 | {
                 "seed": 1, "shrink": dd24,
                 "checkpoint": str(VOICE2_OUT_ROOT / "stage1-n3-kd-aug-s1" / "float.safetensors")})]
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
                flag = f"--{key.replace('_', '-')}"
                cmd += [flag] if value is True else [flag, str(value)]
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
    p.add_argument("--sweep", choices=("voice", "prune", "shrink", "voice2"), default="voice")
    p.add_argument("--match", default=None, help="only run_ids matching this regex")
    args = p.parse_args()
    global LOG, OUT_ROOT
    grid = runs()
    if args.sweep == "prune":
        LOG, OUT_ROOT, grid = PRUNE_LOG, PRUNE_OUT_ROOT, prune_runs()
    elif args.sweep == "shrink":
        LOG, OUT_ROOT, grid = SHRINK_LOG, SHRINK_OUT_ROOT, shrink_runs()
    elif args.sweep == "voice2":
        LOG, OUT_ROOT, grid = VOICE2_LOG, VOICE2_OUT_ROOT, voice2_runs()
    status = last_status()
    if args.status:
        for run_id, _ in grid:
            row = status.get(run_id, {})
            wers = "".join(f"  {k[10:]} {100 * v:6.2f}" for k, v in row.items() if k.startswith("wer_quick_"))
            print(f"{run_id:<42} {row.get('status', '-'):<8} best_step {row.get('best_step', '-')!s:<5}{wers}")
        return
    for run_id, spec in grid:
        if args.only and run_id not in args.only:
            continue
        if args.match and not __import__("re").search(args.match, run_id):
            continue
        if status.get(run_id, {}).get("status") == "done":
            continue
        run_one(run_id, spec, args.batch_size)


if __name__ == "__main__":
    main()
