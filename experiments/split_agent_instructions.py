#!/usr/bin/env python3
"""One-off split of the custom_agent_instructions recordings into a fixed
5-minute held-out eval set and a training set (everything else).

Motivation: eval_instruction_question.py showed every real-data adapter
barely moving agent_instructions WER vs. base (experiments/README.md's
"Second eval set" section) -- but none of those adapters had ever seen a
single agent-instructions clip in training, only conversational/news audio.
This carves out a proper train/eval split of the agent-instructions data
itself so a LoRA can actually be tuned on this register and checked against
a held-out slice of the same register.

Split is a fixed-seed shuffle (so it's reproducible if re-run), walking the
shuffled clips into the eval set until >= 5 minutes is reached, everything
else goes to train. Output manifests are written alongside the source
metadata.jsonl (same directory) so relative "clips/NNNN.wav" audio paths in
each manifest keep resolving correctly (moonshine_voice.lora.manifest
resolves relative audio paths against the manifest's own parent dir) --
no audio files are copied or moved.

Usage:
    uv run experiments/split_agent_instructions.py
"""

from __future__ import annotations

import contextlib
import json
import random
import wave
from pathlib import Path

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent
SRC_DIR = REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in/custom_agent_instructions"
SRC_MANIFEST = SRC_DIR / "metadata.jsonl"
EVAL_OUT = SRC_DIR / "eval5min.jsonl"
TRAIN_OUT = SRC_DIR / "train.jsonl"

EVAL_SECONDS_TARGET = 5 * 60
SPLIT_SEED = 0


def clip_seconds(path: Path) -> float:
    with contextlib.closing(wave.open(str(path))) as w:
        return w.getnframes() / w.getframerate()


def main():
    rows = [json.loads(line) for line in SRC_MANIFEST.read_text().splitlines() if line.strip()]
    durations = [clip_seconds(SRC_DIR / r["audio"]) for r in rows]
    total = sum(durations)
    print(f"source: {len(rows)} clips, {total / 60:.2f} min total")

    order = list(range(len(rows)))
    random.Random(SPLIT_SEED).shuffle(order)

    eval_idx, train_idx = [], []
    eval_secs = 0.0
    for i in order:
        if eval_secs < EVAL_SECONDS_TARGET:
            eval_idx.append(i)
            eval_secs += durations[i]
        else:
            train_idx.append(i)

    train_secs = total - eval_secs
    print(f"eval:  {len(eval_idx)} clips, {eval_secs / 60:.2f} min -> {EVAL_OUT}")
    print(f"train: {len(train_idx)} clips, {train_secs / 60:.2f} min -> {TRAIN_OUT}")

    EVAL_OUT.write_text("\n".join(json.dumps(rows[i]) for i in eval_idx) + "\n")
    TRAIN_OUT.write_text("\n".join(json.dumps(rows[i]) for i in train_idx) + "\n")


if __name__ == "__main__":
    main()
