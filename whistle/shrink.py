#!/usr/bin/env python3
"""Zero-training size probes for Whistle beyond the encoder (step 1 of the domain+voice shrink plan).

Each variant edits the float base checkpoint, exports it with deploy_quant's published per-tensor widths
(plus any override) and transcribes the four en-in eval sets through the stock C runtime. No training, so
this measures how much slack each part has before any fine-tune is spent on it.

- engram slot folding. A table row is picked by hash(n-gram) % slots, and the slot count rides in the .cact
  header, so for any divisor N of 18432 the N-slot model sends every n-gram to (old slot) % N: the new
  table is the old one folded, colliding rows merged. Merge weights: "mean" (plain average) or "usage"
  (weighted by how often each old row is hit on a text corpus, so rows the corpus never touches give way).
  Usage text is the user's training-side text (news + custom_agent_instructions/train + en-in prompts not
  recorded in any eval set) mixed 50/50 with general English (the yodas replay transcripts). "oracle"
  weights by the eval references themselves -- not deployable, only an upper bound on what better usage
  statistics could buy.
- dropping one engram site (each site is one table set + its projections, ~2.5 MB).
- lower bit widths for the engram tables and the token embedding (deploy_quant.BIT_OVERRIDES; 1 = binary,
  5 = ternary, as the runtime's CQ records encode them).
- decoder layer drops (prune.prune_decoder): `rank` scores every single drop by teacher-forced CE first,
  then the least important ones go through the runtime like the rest.

    NEEDLE_TELEMETRY=0 uv run --project whistle whistle/shrink.py rank   # decoder single-drop CE
    NEEDLE_TELEMETRY=0 uv run --project whistle whistle/shrink.py run    # all variants (resumable)

Writes lora_runs/whistle_shrink_probe/<variant>/{whistle.cact, hyps_*.json, summary.json};
experiments/eval_whistle.py shrink re-scores them.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
OUT_ROOT = REPO_ROOT / "lora_runs/whistle_shrink_probe"
RECORDINGS = REPO_ROOT / "data/generation/recordings/Abhinav Tushar/en-in"
PROMPTS = REPO_ROOT / "data/generation/prompts/en-in.json"
REPLAY_INDEX = REPO_ROOT / "lora_work/replay_text_index.json"
GENERAL_TEXTS = 20000

sys.path.insert(0, str(HERE))


def variants(dec_order=None):
    """name -> spec. dec_order: decoder layers least to most important (from `rank`), if available."""
    v = {"ref": {}}
    for n in (9216, 4608, 2304, 1152):
        for how in ("mean", "usage"):
            v[f"slots{n}-{how}"] = {"slots": n, "fold": how}
    for n in (4608, 2304):
        v[f"slots{n}-oracle"] = {"slots": n, "fold": "oracle"}
    v["drop-site0"] = {"drop_site": 0}
    v["drop-site1"] = {"drop_site": 1}
    v["engram-1bit"] = {"bits": {"engram_tables": 1}}
    v["engram-ternary"] = {"bits": {"engram_tables": 5}}
    v["emb-3bit"] = {"bits": {"embedding": 3}}
    v["emb-2bit"] = {"bits": {"embedding": 2}}
    v["emb-ternary"] = {"bits": {"embedding": 5}}
    if dec_order:
        for i in dec_order[:3]:
            v[f"dec-drop{i}"] = {"dec_drop": [i]}
        v[f"dec-drop{dec_order[0]}{dec_order[1]}"] = {"dec_drop": dec_order[:2]}
    # combinations of the cheapest single edits (picked after the singles above ran): usage-weighted folding,
    # 1-bit tables (ternary saves nothing, it packs into 2-bit crumbs), 2-bit embedding, and decoder layer 2/4
    small = {"fold": "usage", "bits": {"engram_tables": 1, "embedding": 2}}
    v["c-s4608-emb2"] = {"slots": 4608, "fold": "usage", "bits": {"embedding": 2}}
    v["c-s2304-1bit-emb2"] = small | {"slots": 2304}
    v["c-s2304-1bit-emb2-dd2"] = small | {"slots": 2304, "dec_drop": [2]}
    v["c-s2304-1bit-emb2-dd24"] = small | {"slots": 2304, "dec_drop": [2, 4]}
    v["c-s1152-1bit-emb2-dd2"] = small | {"slots": 1152, "dec_drop": [2]}
    return v


# ----------------------------------------------------------------------------
# engram usage
# ----------------------------------------------------------------------------


def _eval_texts():
    from run_sweep import EVALS

    return [json.loads(l)["text"].strip() for m in EVALS.values() for l in Path(m).read_text().splitlines()
            if l.strip()]


def _domain_texts():
    held = set(_eval_texts())
    texts = [json.loads(l)["text"].strip() for m in (RECORDINGS / "news/metadata.jsonl",
                                                       RECORDINGS / "custom_agent_instructions/train.jsonl")
             for l in m.read_text().splitlines() if l.strip()]
    texts += [p["text"].strip() for p in json.loads(PROMPTS.read_text())]
    return [t for t in dict.fromkeys(texts) if t not in held]


def _general_texts():
    entries = json.loads(REPLAY_INDEX.read_text())["entries"]
    return [e["text"] for e in entries if e["text"]][:GENERAL_TEXTS]


def slot_counts(texts, cfg, tokenizer):
    """(tables, slots) hit counts of the decoder's n-gram hashes over `texts`, tokenized as train.py does."""
    import jax.numpy as jnp
    from needle.model.architecture import engram_geometry, engram_indices

    orders, heads, _ = engram_geometry(cfg.needle())
    counts = np.zeros((len(orders) * heads, cfg.slots), np.int64)
    seqs = [[cfg.bos, cfg.tag("en"), *tokenizer.encode(t), cfg.eos][:cfg.max_tokens] for t in texts]
    for b in range(0, len(seqs), 256):
        batch = seqs[b:b + 256]
        T = max(map(len, batch))
        tok = np.full((len(batch), T), cfg.pad, np.int32)
        for i, s in enumerate(batch):
            tok[i, :len(s)] = s
        idx = np.asarray(engram_indices(jnp.asarray(tok), orders, heads, cfg.slots, 0))  # (B, T, tables)
        lens = np.asarray([len(s) for s in batch])
        pos = np.arange(T)
        for t, order in enumerate(o for o in orders for _ in range(heads)):
            ok = (pos[None] < lens[:, None]) & (pos[None] >= order - 1)
            np.add.at(counts[t], idx[..., t][ok], 1)
    return counts


def usage(cfg, tokenizer, kind):
    cache = OUT_ROOT / f"usage_{kind}.npy"
    if cache.exists():
        return np.load(cache)
    if kind == "oracle":
        w = slot_counts(_eval_texts(), cfg, tokenizer).astype(np.float64)
    else:
        d = slot_counts(_domain_texts(), cfg, tokenizer).astype(np.float64)
        g = slot_counts(_general_texts(), cfg, tokenizer).astype(np.float64)
        w = d / d.sum(1, keepdims=True) + g / g.sum(1, keepdims=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    np.save(cache, w)
    return w


def fold(table, n, weights=None):
    """(tables, S, d) -> (tables, n, d): new row j merges old rows i with i % n == j (n must divide S)."""
    T, S, d = table.shape
    assert S % n == 0
    w = np.full((T, S), 1e-6) if weights is None else weights + 1e-6
    t = table.reshape(T, S // n, n, d)
    w = w.reshape(T, S // n, n, 1)
    return ((t * w).sum(1) / w.sum(1)).astype(np.float32)


# ----------------------------------------------------------------------------
# variants
# ----------------------------------------------------------------------------


def build(spec, params, cfg, tokenizer):
    from dataclasses import replace

    import prune

    if "slots" in spec:
        w = None if spec["fold"] == "mean" else usage(cfg, tokenizer, "oracle" if spec["fold"] == "oracle"
                                                      else "domain_general")
        params = dict(params)
        for s in range(len(cfg.sites)):
            eg = dict(params[f"engrams_{s}"])
            eg["embedding"] = fold(np.asarray(eg["embedding"]), spec["slots"], w)
            params[f"engrams_{s}"] = eg
        cfg = replace(cfg, slots=spec["slots"])
    if "drop_site" in spec:
        keep = [s for s in range(len(cfg.sites)) if s != spec["drop_site"]]
        params = {k: v for k, v in params.items() if not k.startswith("engrams_")} | {
            f"engrams_{i}": params[f"engrams_{s}"] for i, s in enumerate(keep)}
        cfg = replace(cfg, sites=tuple(cfg.sites[s] for s in keep))
    if "dec_drop" in spec:
        params, cfg = prune.prune_decoder(params, cfg, [i for i in range(cfg.dec_layers)
                                                        if i not in spec["dec_drop"]])
    return params, cfg


def load():
    os.environ.setdefault("NEEDLE_TELEMETRY", "0")
    from needle.model.whistle_finetune import WhistleTokenizer, load_base

    import prune

    params, cfg = load_base(HERE / "checkpoints/whistle.safetensors")
    return prune._tree_map(lambda a: np.asarray(a, np.float32), params), cfg, WhistleTokenizer()


def rank():
    """Teacher-forced CE (mixed, agent_eval5min) for every single decoder-layer drop."""
    import prune
    from run_sweep import EVALS
    from train import read_manifest

    params, cfg, tokenizer = load()
    sets = {k: read_manifest(EVALS[k], tokenizer, cfg)[0] for k in ("mixed", "agent_eval5min")}
    out = OUT_ROOT / "decoder_rank.json"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text())["runs"] if out.exists() else {}
    for name, keep in [("full", range(cfg.dec_layers)),
                       *[(f"drop{i}", [j for j in range(cfg.dec_layers) if j != i]) for i in range(cfg.dec_layers)]]:
        if name not in res:
            p, c = prune.prune_decoder(params, cfg, list(keep))
            r = prune.teacher_forced(p, c, sets)
            res[name] = {"mean_ce": float(np.mean([v[0] for v in r.values()])),
                         **{f"{k}_ce": v[0] for k, v in r.items()}, **{f"{k}_acc": v[1] for k, v in r.items()}}
            out.write_text(json.dumps({"runs": res}, indent=2))
        r = res[name]
        print(f"{name:<8} mean ce {r['mean_ce']:.3f}  mixed acc {100 * r['mixed_acc']:.1f}  "
              f"agent acc {100 * r['agent_eval5min_acc']:.1f}", flush=True)
    order = sorted(range(cfg.dec_layers), key=lambda i: res[f"drop{i}"]["mean_ce"])
    out.write_text(json.dumps({"order": order, "runs": res}, indent=2))
    print("decoder layers least to most important:", order)


def run():
    import deploy_quant
    from run_sweep import EVALS

    params, cfg, tokenizer = load()
    rank_file = OUT_ROOT / "decoder_rank.json"
    order = json.loads(rank_file.read_text()).get("order") if rank_file.exists() else None
    only = set(sys.argv[2:])
    for name, spec in variants(order).items():
        if only and name not in only:
            continue
        d = OUT_ROOT / name
        if (d / "summary.json").exists() and "eval" in json.loads((d / "summary.json").read_text()):
            continue
        d.mkdir(parents=True, exist_ok=True)
        p, c = build(spec, params, cfg, tokenizer)
        deploy_quant.BIT_OVERRIDES.clear()
        deploy_quant.BIT_OVERRIDES.update(spec.get("bits", {}))
        info = deploy_quant.export(p, c, tokenizer, d / "whistle.cact")
        deploy_quant.BIT_OVERRIDES.clear()
        summary = {"spec": spec, "bytes": info["bytes"]}
        print(f"{name}: {info['bytes'] / 1e6:.2f} MB", flush=True)
        # the runtime holds one model per process
        r = subprocess.run([sys.executable, __file__, "transcribe", str(d), *[f"{k}={v}" for k, v in EVALS.items()]],
                           capture_output=True, text=True)
        if r.returncode:
            summary["error"] = r.stderr[-2000:]
            print(f"{name}: runtime failed\n{r.stderr[-800:]}", flush=True)
        else:
            summary["eval"] = json.loads(r.stdout.strip().splitlines()[-1])
            print(f"{name}: " + "  ".join(f"{k} {100 * v['wer_quick']:.1f}" for k, v in summary["eval"].items()),
                  flush=True)
        (d / "summary.json").write_text(json.dumps(summary, indent=2))


def transcribe():
    from train import transcribe_evals

    d = Path(sys.argv[2])
    res = transcribe_evals(d / "whistle.cact", sys.argv[3:], d)
    print(json.dumps(res))


if __name__ == "__main__":
    {"rank": rank, "run": run, "transcribe": transcribe}[sys.argv[1]]()
