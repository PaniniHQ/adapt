#!/usr/bin/env python3
"""Encoder depth pruning for Whistle: keep a subset of the 8 encoder layers.

The idea being tested: a model that only ever hears one speaker shouldn't
need the whole speaker-general encoder, so drop encoder layers, fine-tune on
that speaker's audio (train.py --keep-layers), and check WER on their voice
holds. Only depth can be cut without touching the Cactus runtime: encoder
width, heads and conv width are tied to the decoder's / hard-coded, while
the .cact audio manifest stores enc_layers, so a shallower encoder loads in
the stock runtime as is.

Slicing layers out of the lane stack needs one correction. LaneStack ties
layer i to lane i % lanes through fixed (non-parameter) offsets added to the
mhc_b_pre / mhc_b_post logits; the runtime recomputes them from the layer's
new position. Folding old_offset - new_offset into those two biases makes
the sliced stack compute exactly what the original did with the dropped
layers skipped.

`probe` (this file's CLI) is the zero-training sensitivity pass: teacher-
forced CE / next-token accuracy on mixed and agent_eval5min for every
single-layer drop and a few keep-k subsets, written to
lora_runs/whistle_prune_probe/probe.json. (Runtime WER was tried first;
any single dropped layer sends it to ~100%, so it can't rank layers.)

    NEEDLE_TELEMETRY=0 uv run --project whistle whistle/prune.py probe
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
OUT_ROOT = REPO_ROOT / "lora_runs/whistle_prune_probe"


def _offsets(n_layers, lanes):
    lane = np.eye(lanes, dtype=np.float32)[np.arange(n_layers) % lanes]
    return 8 * lane - 4, -4 * (1 - lane)


def prune_encoder(params, cfg, keep, fix_offsets=True):
    """(params, cfg) with only encoder layers `keep` (original indices, any order-preserving subset).
    fix_offsets=False skips the lane-offset correction (only for checking the runtime needs it)."""
    keep = sorted(keep)
    if len(keep) == cfg.enc_layers:
        return params, cfg
    idx = np.asarray(keep)
    enc = dict(params["encoder"])
    take = lambda a: np.asarray(a)[idx]
    enc["layers"] = _tree_map(take, enc["layers"])
    for name in [k for k in enc if k.startswith("mhc_")]:
        enc[name] = take(enc[name])
    old_pre, old_post = _offsets(cfg.enc_layers, cfg.enc_lanes)
    new_pre, new_post = _offsets(len(keep), cfg.enc_lanes)
    if fix_offsets:
        enc["mhc_b_pre"] = enc["mhc_b_pre"] + old_pre[idx] - new_pre
        enc["mhc_b_post"] = enc["mhc_b_post"] + old_post[idx] - new_post
    return {**params, "encoder": enc}, replace(cfg, enc_layers=len(keep))


def prune_decoder(params, cfg, keep):
    """(params, cfg) with only decoder layers `keep`. Same lane-offset fold as prune_encoder. The engram
    sites (decoder layer indices) are remapped to the kept stack; a site on a dropped layer moves to the
    next kept layer (or the last one)."""
    keep = sorted(keep)
    if len(keep) == cfg.dec_layers:
        return params, cfg
    idx = np.asarray(keep)
    stack = dict(params["stack"])
    take = lambda a: np.asarray(a)[idx]
    stack["layers"] = _tree_map(take, stack["layers"])
    for name in [k for k in stack if k.startswith("mhc_")]:
        stack[name] = take(stack[name])
    old_pre, old_post = _offsets(cfg.dec_layers, cfg.lanes)
    new_pre, new_post = _offsets(len(keep), cfg.lanes)
    stack["mhc_b_pre"] = stack["mhc_b_pre"] + old_pre[idx] - new_pre
    stack["mhc_b_post"] = stack["mhc_b_post"] + old_post[idx] - new_post
    sites = tuple(min(sum(k < s for k in keep), len(keep) - 1) for s in cfg.sites)
    return {**params, "stack": stack}, replace(cfg, dec_layers=len(keep), sites=sites)


def _tree_map(fn, tree):
    return {k: _tree_map(fn, v) for k, v in tree.items()} if isinstance(tree, Mapping) else fn(tree)


def parse_keep(spec, n_layers=8):
    """'0,1,2,3' -> (0, 1, 2, 3); 'top4' -> first 4 layers kept (top ones dropped)."""
    if spec.startswith("top"):
        return tuple(range(int(spec[3:])))
    return tuple(int(x) for x in spec.split(","))


def teacher_forced(params, cfg, sets):
    """{set: (mean CE per token, next-token accuracy)} of a (pruned) float model, teacher-forced on each eval set.
    Used instead of runtime WER to rank layers: one dropped layer already pushes free-running WER to ~100%,
    where it stops discriminating, while teacher-forced CE stays graded."""
    import jax
    import jax.numpy as jnp
    import optax
    from needle.model.whistle import Whistle
    from train import collate, make_batches

    model = Whistle(cfg)

    @jax.jit
    def step(p, wav, lengths, tokens):
        logits = model.apply({"params": p}, wav, lengths, tokens[:, :-1])
        t = tokens[:, 1:]
        m = t != cfg.pad
        ce = optax.softmax_cross_entropy_with_integer_labels(logits, t)
        return (ce * m).sum(), ((logits.argmax(-1) == t) * m).sum(), m.sum()

    p = jax.device_put(params)
    out = {}
    for name, items in sets.items():
        ce = hit = n = 0.0
        for b, idx in make_batches(items, list(range(len(items))), 16, lambda i: len(items[i]["samples"])):
            c, h, k = step(p, *collate(items, b, idx, 16, cfg, lambda it: it["samples"]))
            ce, hit, n = ce + float(c), hit + float(h), n + float(k)
        out[name] = (ce / n, hit / n)
    return out


def probe():
    os.environ.setdefault("NEEDLE_TELEMETRY", "0")
    sys.path.insert(0, str(HERE))
    from needle.model.architecture import ladder_layer_indices
    from needle.model.whistle_finetune import WhistleTokenizer, load_base
    from run_sweep import EVALS
    from train import read_manifest

    params, cfg = load_base(HERE / "checkpoints/whistle.safetensors")
    params = _tree_map(lambda a: np.asarray(a, np.float32), params)
    tokenizer = WhistleTokenizer()
    sets = {k: read_manifest(EVALS[k], tokenizer, cfg)[0] for k in ("mixed", "agent_eval5min")}
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = OUT_ROOT / "probe.json"
    results = json.loads(out_path.read_text())["runs"] if out_path.exists() else {}
    L = cfg.enc_layers

    def run(name, keep, fix=True):
        if name not in results:
            p, c = prune_encoder(params, cfg, keep, fix)
            r = teacher_forced(p, c, sets)
            results[name] = {"keep": list(keep), "fix_offsets": fix,
                             **{f"{k}_ce": v[0] for k, v in r.items()}, **{f"{k}_acc": v[1] for k, v in r.items()}}
            out_path.write_text(json.dumps({"runs": results}, indent=2))
        r = results[name]
        print(f"{name:<14} keep {str(r['keep']):<26} " + "  ".join(
            f"{k} ce {r[k + '_ce']:.3f} acc {100 * r[k + '_acc']:.1f}" for k in sets), flush=True)
        return r

    run("full", tuple(range(L)))
    for i in range(L):
        run(f"drop{i}", tuple(j for j in range(L) if j != i))
    run("drop1-nofix", tuple(j for j in range(L) if j != 1), False)

    hurt = lambda r: np.mean([r[f"{k}_ce"] for k in sets])
    order = sorted(range(L), key=lambda i: hurt(results[f"drop{i}"]))
    print("least to most important:", order, flush=True)
    for k in (6, 4, 2):
        subsets = {
            "top": tuple(range(k)),                    # drop the layers nearest the decoder
            "bottom": tuple(range(L - k, L)),          # drop the layers nearest the stem
            "ladder": ladder_layer_indices(L, k),      # needle's nested bisection: both endpoints kept
            "greedy": tuple(sorted(order[L - k:])),    # keep the k individually most important
        }
        seen = set()
        for how, keep in subsets.items():
            if keep not in seen:
                seen.add(keep)
                run(f"k{k}-{how}", keep)
    out_path.write_text(json.dumps({"importance_order": order, "runs": results}, indent=2))


def backward():
    """Greedy backward elimination: from all layers, repeatedly drop the one whose removal raises mean
    teacher-forced CE (mixed, agent_eval5min) least. Gives a nested best subset per depth, which the
    single-drop ranking can't (layer importance isn't additive, e.g. keep [0, 7] beats every other pair)."""
    os.environ.setdefault("NEEDLE_TELEMETRY", "0")
    sys.path.insert(0, str(HERE))
    from needle.model.whistle_finetune import WhistleTokenizer, load_base
    from run_sweep import EVALS
    from train import read_manifest

    params, cfg = load_base(HERE / "checkpoints/whistle.safetensors")
    params = _tree_map(lambda a: np.asarray(a, np.float32), params)
    tokenizer = WhistleTokenizer()
    sets = {k: read_manifest(EVALS[k], tokenizer, cfg)[0] for k in ("mixed", "agent_eval5min")}
    out_path = OUT_ROOT / "backward.json"
    state = json.loads(out_path.read_text()) if out_path.exists() else {"evals": {}, "path": []}
    cache = state["evals"]

    def score(keep):
        key = ",".join(map(str, keep))
        if key not in cache:
            p, c = prune_encoder(params, cfg, keep)
            r = teacher_forced(p, c, sets)
            cache[key] = {"mean_ce": float(np.mean([v[0] for v in r.values()])),
                          **{f"{k}_ce": v[0] for k, v in r.items()}, **{f"{k}_acc": v[1] for k, v in r.items()}}
            out_path.write_text(json.dumps(state, indent=2))
        return cache[key]

    keep = tuple(range(cfg.enc_layers))
    state["path"] = [{"keep": list(keep), **score(keep)}]
    while len(keep) > 2:
        keep = min((tuple(j for j in keep if j != i) for i in keep), key=lambda k: score(k)["mean_ce"])
        r = score(keep)
        state["path"].append({"keep": list(keep), **r})
        out_path.write_text(json.dumps(state, indent=2))
        print(f"k{len(keep)} keep {list(keep)}  mixed ce {r['mixed_ce']:.3f} acc {100 * r['mixed_acc']:.1f}  "
              f"agent ce {r['agent_eval5min_ce']:.3f} acc {100 * r['agent_eval5min_acc']:.1f}", flush=True)


if __name__ == "__main__":
    {"probe": probe, "backward": backward}[sys.argv[1] if len(sys.argv) > 1 else "probe"]()
