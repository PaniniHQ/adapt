#!/usr/bin/env python3
"""Speaker/acoustic fine-tuning for Cactus Compute's Whistle ASR model, with
selectable training sites -- the Whistle counterpart of the repo root's
train_lora_encoder.py (Moonshine), carrying over what the Voice vs. Domain
sweep learned there:

- --variant picks *where* the model is allowed to change:
    decoder_lora         LoRA on decoder self-attention only (negative
                         control for acoustic transfer)
    encoder_lora         LoRA on encoder self-attention only
    lora_all             LoRA on every site cactus-needle's own fine-tuner
                         targets (encoder self-attn + decoder self- and
                         cross-attn), but trained with this script's loop
    encoder_bottom_full  full-rank fine-tuning of the bottom --n encoder
                         layers (whole layer: attention, conv module, MLPs,
                         and that layer's lane-mixing params); stem, final
                         encoder norm (unless --n covers every layer) and
                         decoder frozen. Moonshine tiny's best recipe.
    decoder_full         every decoder-side parameter (decoder stack, engram
                         tables + projections, token embedding, pe_gate);
                         stem and encoder frozen
    lora_all_engram      lora_all plus full-rank engram tables + projections
                         and token embedding (for --shrink edits)
    engram_only          only the engram tables + projections and the token
                         embedding -- the parts --shrink's folding / bit
                         edits touch; the decoder stack stays frozen
    full                 every parameter trainable
    base                 no training -- export the float base checkpoint as
                         a .cact and score it, to check this export path
                         reproduces the published whistle.cact
  (cactus-needle's own recipe, untouched, is run by run_sweep.py's
  lora_official arm via `needle whistle finetune`/`build` -- not here.)
- --shrink applies one of whistle/shrink.py's size edits (engram slot
  folding, dropping an engram site, decoder layer drops, lower bit widths
  for the engram tables / embedding) before training, so the fine-tune
  recovers what the edit cost. Trains (and QATs) at the edited widths; the
  distillation teacher stays the published model. decoder_full is the
  natural variant: the edits are all decoder-side.
- --keep-layers prunes the encoder to a subset of its layers before
  training (prune.py), and --kd-weight adds distillation from the unpruned
  base model -- the single-speaker depth-pruning experiment.
- Every variant trains a *delta* on top of frozen base weights
  (merged = base + delta, or base + scale*A@B for LoRA), so nothing ever
  decays or drifts toward zero instead of toward the pretrained model.
- Checkpoint selection is on in-domain dev loss alone. Moonshine's packaged
  loop selected on in_domain + general loss, which made a third of its runs
  discard every trained checkpoint (Voice vs. Domain §06-§08); general
  (replay) dev loss is still measured and logged here, just not used to pick.
- Same step accounting / defaults as experiments/run_sweep.py's Moonshine
  runs: 3-minute dev tail (--dev-hours 0.05), --max-steps 1500,
  --eval-every 100, --patience 4, 100-step linear warmup then constant LR,
  AdamW without weight decay; replay batches (if --replay-ratio > 0) count
  toward the step budget the same way.
- Trains through the *published* model's deploy numerics by default:
  codebook-quantized weights at 2 bits (4 for the embedding and lane-mixing
  matrices) via straight-through estimator, plus A8 activations -- exactly
  what the exported .cact runs, so what's selected on dev is what ships.
  cactus-needle's own fine-tuner trains and exports everything at 4 bits,
  which is a different and much worse model than the published one; see
  deploy_quant.py. --no-qat trains in plain float32 instead.
- Clips are length-bucketed (3 fixed shapes) instead of all being padded to
  30 s like cactus-needle's own loop -- the en-in clips are ~3-6 s.

After training it exports the best checkpoint to a .cact and transcribes
every --eval manifest with Whistle's real C runtime (the same path
experiments/eval_whistle.py's zero-shot numbers use), saving hypotheses for
scoring with evaluate_asr.py's normalizer.

Usage (from the repo root):
    uv run --project whistle whistle/train.py \\
        --train-manifest "data/generation/recordings/Abhinav Tushar/en-in/news/metadata.jsonl" \\
        --eval mixed="data/generation/recordings/Abhinav Tushar/en-in/mixed/metadata.jsonl" \\
        --variant encoder_bottom_full --n 8 --lr 2e-5 \\
        --output-dir lora_runs/whistle/encoder_bottom_full-n8
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_CHECKPOINT = HERE / "checkpoints/whistle.safetensors"
SAMPLE_RATE = 16000
VARIANTS = ("decoder_lora", "encoder_lora", "lora_all", "encoder_bottom_full", "encoder_bottom_engram",
            "decoder_full", "engram_only", "lora_all_engram", "full", "base")
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "gate_proj", "out_proj")
# (max seconds, max tokens incl. bos/tag/eos) per bucket: every batch is
# padded up to one of these three shapes, so JAX compiles each step at most
# three times.
BUCKETS = ((8, 96), (16, 192), (30, 321))


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------


def read_manifest(path, tokenizer, cfg):
    from needle.model.whistle_finetune import read_audio

    base, items, skipped = Path(path).parent, [], 0
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        samples = read_audio(str(base / row["audio"]))
        ids = [cfg.bos, cfg.tag("en"), *tokenizer.encode(row["text"].strip()), cfg.eos]
        if bucket_of(len(samples), len(ids)) is None:
            skipped += 1
            continue
        items.append({"audio": row["audio"], "text": row["text"], "samples": samples, "ids": ids})
    return items, skipped


def tail_split(items, hours):
    """Held-out tail of the manifest, training takes the rest (same as moonshine_voice.lora.train.tail_split)."""
    held, taken = [], 0.0
    for i in range(len(items) - 1, -1, -1):
        if taken >= hours * 3600:
            break
        held.append(i)
        taken += len(items[i]["samples"]) / SAMPLE_RATE
    return held, taken


class Replay:
    """moonshine_voice.lora's cached yodas-en replay audio, re-tokenized for Whistle (see prepare_replay.py)."""

    def __init__(self, work_dir, tokenizer, cfg):
        index = json.loads((Path(work_dir) / "replay_text_index.json").read_text())
        self.blob = np.memmap(Path(work_dir) / "replay.i16", dtype=np.int16, mode="r", shape=(index["samples"],))
        self.items = []
        for e in index["entries"]:
            ids = [cfg.bos, cfg.tag("en"), *tokenizer.encode(e["text"]), cfg.eos]
            if e["text"] and bucket_of(e["samples"], len(ids)) is not None:
                self.items.append({"offset": e["offset"], "n": e["samples"], "ids": ids})

    def samples(self, item):
        return np.asarray(self.blob[item["offset"]:item["offset"] + item["n"]], np.float32) / 32768.0


def bucket_of(n_samples, n_ids):
    for i, (secs, toks) in enumerate(BUCKETS):
        if n_samples <= secs * SAMPLE_RATE and n_ids <= toks:
            return i
    return None


def make_batches(items, indices, batch_size, length):
    """Group by bucket, sort by length within it, chunk -- like moonshine_voice.lora's make_batches."""
    by_bucket = {}
    for i in indices:
        by_bucket.setdefault(bucket_of(length(i), len(items[i]["ids"])), []).append(i)
    batches = []
    for b, idx in sorted(by_bucket.items()):
        idx.sort(key=length)
        batches += [(b, idx[s:s + batch_size]) for s in range(0, len(idx), batch_size)]
    return batches


def collate(items, bucket, idx, batch_size, cfg, samples_of):
    """Pad to the bucket's shape; short batches are filled with copies of their first row whose targets are
    all pad, so every step has the same batch dimension without the filler contributing to the loss."""
    secs, toks = BUCKETS[bucket]
    wav = np.zeros((batch_size, secs * SAMPLE_RATE), np.float32)
    lengths = np.zeros(batch_size, np.int32)
    tokens = np.full((batch_size, toks), cfg.pad, np.int32)
    for row in range(batch_size):
        i = idx[row] if row < len(idx) else idx[0]
        s = samples_of(items[i])
        wav[row, :len(s)], lengths[row] = s, len(s)
        if row < len(idx):
            ids = items[i]["ids"]
            tokens[row, :len(ids)] = ids
        else:
            tokens[row, 0] = cfg.bos
    return wav, lengths, tokens


def augment(wav, lengths, rng):
    """In-place waveform augmentation of a collated batch (training clips only): speed perturbation 0.9/1.0/1.1x
    by resampling (skipped where the slower clip wouldn't fit the bucket), +-6 dB gain, and on half the rows
    white noise at 15-35 dB SNR. Transcripts don't change, and the KD teacher hears the same augmented audio."""
    for row in range(wav.shape[0]):
        n = int(lengths[row])
        if n == 0:
            continue
        s = wav[row, :n].copy()
        f = rng.choice([0.9, 1.0, 1.1])
        m = int(n / f)
        if f != 1.0 and m <= wav.shape[1]:
            s = np.interp(np.arange(m) * f, np.arange(n), s).astype(np.float32)
        s = s * np.float32(10 ** (rng.uniform(-6, 6) / 20))
        if rng.random() < 0.5:
            power = float(np.mean(s ** 2)) + 1e-10
            s = s + rng.normal(0, np.sqrt(power / 10 ** (rng.uniform(15, 35) / 10)), len(s)).astype(np.float32)
        wav[row] = 0
        wav[row, :len(s)] = np.clip(s, -1, 1)
        lengths[row] = len(s)
    return wav, lengths


# ----------------------------------------------------------------------------
# Trainable sites
# ----------------------------------------------------------------------------


def site_spec(params, cfg, variant, n):
    """{path: layer_mask or None} for full-rank deltas, and [paths] for LoRA."""
    from flax.traverse_util import flatten_dict

    flat = flatten_dict(params)
    full, lora = {}, []
    if variant == "full":
        full = {p: None for p in flat}
    elif variant == "engram_only":
        full = {p: None for p in flat if p[0] in ("embedding",) or p[0].startswith("engrams_")}
    elif variant == "decoder_full":
        full = {p: None for p in flat if p[0] in ("stack", "embedding", "pe_gate") or p[0].startswith("engrams_")}
    elif variant in ("encoder_bottom_full", "encoder_bottom_engram"):
        if variant == "encoder_bottom_engram":  # + the vocabulary side a shrink edit touched
            full = {p: None for p in flat if p[0] == "embedding" or p[0].startswith("engrams_")}
        if not 1 <= n <= cfg.enc_layers:
            raise SystemExit(f"--n must be in [1, {cfg.enc_layers}]")
        layer_mask = (np.arange(cfg.enc_layers) < n).astype(np.float32)
        for p, w in flat.items():
            if p[0] != "encoder":
                continue
            if p[1] == "layers" or p[1].startswith("mhc_"):
                assert w.shape[0] == cfg.enc_layers, (p, w.shape)
                full[p] = layer_mask.reshape((-1,) + (1,) * (w.ndim - 1))
            elif n == cfg.enc_layers:  # final_norm: only when every layer is being tuned
                full[p] = None
    elif variant in ("decoder_lora", "encoder_lora", "lora_all", "lora_all_engram"):
        if variant == "lora_all_engram":
            full = {p: None for p in flat if p[0] == "embedding" or p[0].startswith("engrams_")}
            variant = "lora_all"
        roots = {"decoder_lora": ("stack",), "encoder_lora": ("encoder",), "lora_all": ("encoder", "stack")}[variant]
        attn = ("self_attn",) if variant != "lora_all" else ("self_attn", "cross_attn")
        lora = [p for p, w in flat.items()
                if p[0] in roots and p[-1] == "kernel" and "layers" in p
                and any(a in p for a in attn) and any(t in p for t in LORA_TARGETS)
                and np.max(np.abs(np.asarray(w))) > 1e-6]
    return full, lora


def count_trainable(params, full, lora, rank):
    from flax.traverse_util import flatten_dict

    flat = flatten_dict(params)
    total = 0
    for p, mask in full.items():
        size = np.size(flat[p])
        total += size if mask is None else int(size * mask.mean())
    for p in lora:
        w = flat[p]
        total += int(np.prod(w.shape[:-2])) * rank * (w.shape[-2] + w.shape[-1])
    return total


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--train-manifest", required=True)
    p.add_argument("--eval", action="append", default=[], metavar="NAME=MANIFEST",
                   help="held-out manifest to transcribe with the exported .cact after training (repeatable)")
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--n", type=int, default=8, help="encoder layers for encoder_bottom_full (Whistle has 8)")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--replay-ratio", type=float, default=0.0)
    p.add_argument("--replay-dir", default=str(REPO_ROOT / "lora_work"))
    p.add_argument("--replay-dev-hours", type=float, default=0.2)
    p.add_argument("--dev-hours", type=float, default=0.05)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-steps", type=int, default=1500)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep-layers", default=None, metavar="I,J,...",
                   help="prune the encoder to these original layer indices first (prune.py); pair with "
                        "--variant encoder_bottom_full --n <count> to train every kept layer")
    p.add_argument("--kd-weight", type=float, default=0.0,
                   help="mix in KL to the unpruned base model's teacher-forced token distribution: "
                        "loss = (1-w)*CE + w*KL (dev selection stays on CE)")
    p.add_argument("--kd-temp", type=float, default=1.0)
    p.add_argument("--feat-kd-weight", type=float, default=0.0,
                   help="add this times the per-frame MSE between the student's and the unpruned base's encoder "
                        "outputs (relative to the teacher's mean squared activation): a dense target on every "
                        "80 ms frame, where token KD only gives one per output token")
    p.add_argument("--shrink", default=None, metavar="JSON",
                   help="a whistle/shrink.py variant spec applied before training, e.g. "
                        "'{\"slots\": 2304, \"fold\": \"usage\", \"bits\": {\"engram_tables\": 1}}'")
    p.add_argument("--augment", action="store_true", help="speed / gain / noise augmentation of training clips")
    p.add_argument("--save-float", action="store_true",
                   help="also write the trained float weights as float.safetensors, usable as a later --checkpoint")
    p.add_argument("--no-qat", action="store_true", help="train in float32 instead of through the W4A8 deploy numerics")
    p.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="float Whistle base (.safetensors)")
    p.add_argument("--output-dir", required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.environ.setdefault("NEEDLE_TELEMETRY", "0")
    import jax
    import jax.numpy as jnp
    import optax
    from flax.traverse_util import flatten_dict, unflatten_dict
    from needle.model.finetune import init_lora
    from needle.model.quantize import configure_deploy
    from needle.model.whistle import Whistle
    from needle.model.whistle_finetune import WhistleTokenizer, load_base

    import deploy_quant

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    os.makedirs(Path(args.checkpoint).parent, exist_ok=True)
    params, cfg = load_base(args.checkpoint)
    params = jax.tree.map(lambda a: np.asarray(a, np.float32), params)
    teacher_params, teacher_cfg = params, cfg
    if args.keep_layers:
        import prune

        params, cfg = prune.prune_encoder(params, cfg, prune.parse_keep(args.keep_layers, cfg.enc_layers))
        print(f"encoder pruned to layers {args.keep_layers} ({cfg.enc_layers} of {teacher_cfg.enc_layers})")
    tokenizer = WhistleTokenizer()
    if args.shrink:
        import shrink

        spec = json.loads(args.shrink)
        params, cfg = shrink.build(spec, params, cfg, tokenizer)
        deploy_quant.BIT_OVERRIDES.clear()
        deploy_quant.BIT_OVERRIDES.update(spec.get("bits", {}))
        print(f"shrink {spec}: slots {cfg.slots}, sites {cfg.sites}, dec layers {cfg.dec_layers}")
    print(f"backend {jax.default_backend()}  variant {args.variant}  qat {not args.no_qat}")

    summary = {"args": vars(args), "status": "running"}
    best_step, steps, baseline_dev, best_dev, gen_first, gen_best, history = 0, 0, None, None, None, None, []
    trainable = 0
    final_params = params

    if args.variant != "base":
        items, skipped = read_manifest(args.train_manifest, tokenizer, cfg)
        dev, dev_secs = tail_split(items, args.dev_hours)
        train_idx = list(range(min(dev)))
        train_secs = sum(len(items[i]["samples"]) for i in train_idx) / SAMPLE_RATE
        print(f"data {len(train_idx)} train clips ({train_secs / 60:.1f} min), {len(dev)} dev ({dev_secs / 60:.1f} min)"
              f", {skipped} skipped")
        replay = Replay(args.replay_dir, tokenizer, cfg) if args.replay_ratio > 0 else None
        if replay:
            r_dev, r_secs = tail_split([{"samples": range(it["n"])} for it in replay.items], args.replay_dev_hours)
            r_pool = list(range(min(r_dev)))
            print(f"replay {len(r_pool)} utts pool, dev {r_secs / 3600:.2f} h, ratio {args.replay_ratio}")

        full, lora_paths = site_spec(params, cfg, args.variant, args.n)
        trainable = count_trainable(params, full, lora_paths, args.lora_rank)
        print(f"trainable {trainable:,} params ({len(full)} full-rank tensors, {len(lora_paths)} LoRA groups)")

        flat_base = flatten_dict(params)
        masks = {p: jnp.asarray(m) for p, m in full.items() if m is not None}
        scale = args.lora_alpha / args.lora_rank
        train = {
            "full": {p: jnp.zeros_like(flat_base[p]) for p in full},
            "lora": init_lora(params, lora_paths, args.lora_rank, jax.random.PRNGKey(args.seed)),
        }
        params_dev = jax.device_put(params)

        def merged(train):
            flat = dict(flatten_dict(params_dev))
            for p, d in train["full"].items():
                flat[p] = flat[p] + (d * masks[p] if p in masks else d)
            for p, ab in train["lora"].items():
                flat[p] = flat[p] + scale * jnp.matmul(ab["A"], ab["B"])
            return unflatten_dict(flat)

        if not args.no_qat:
            configure_deploy(act_bits=8, kv_bits=8)
        model = Whistle(cfg)
        distil = args.kd_weight > 0 or args.feat_kd_weight > 0
        if distil:
            # the teacher is the unpruned base run through the same deploy numerics, i.e. the shipped model
            teacher = Whistle(teacher_cfg)
            teacher_dev = jax.device_put(deploy_quant.ste_params(teacher_params, overrides={}) if not args.no_qat
                                         else teacher_params)

        def student_logits(train, wav, lengths, tokens):
            p = merged(train)
            if not args.no_qat:
                p = deploy_quant.ste_params(p)
            return model.apply({"params": p}, wav, lengths, tokens[:, :-1], quant=not args.no_qat)

        def loss_fn(train, wav, lengths, tokens):
            logits = student_logits(train, wav, lengths, tokens)
            targets = tokens[:, 1:]
            mask = targets != cfg.pad
            ce = optax.softmax_cross_entropy_with_integer_labels(logits, targets)
            return (ce * mask).sum(), mask.sum()

        def mean_loss(train, wav, lengths, tokens):
            if not distil:
                total, count = loss_fn(train, wav, lengths, tokens)
                return total / jnp.maximum(count, 1)
            q = not args.no_qat
            p = merged(train)
            if q:
                p = deploy_quant.ste_params(p)
            enc, frames = model.apply({"params": p}, wav, lengths, q, method=Whistle.encode)
            logits = model.apply({"params": p}, tokens[:, :-1], enc, frames, q, method=Whistle.logits)
            targets = tokens[:, 1:]
            mask = targets != cfg.pad
            count = jnp.maximum(mask.sum(), 1)
            ce = (optax.softmax_cross_entropy_with_integer_labels(logits, targets) * mask).sum() / count
            t_enc, _ = teacher.apply({"params": teacher_dev}, wav, lengths, q, method=Whistle.encode)
            t_enc = jax.lax.stop_gradient(t_enc)
            loss = (1 - args.kd_weight) * ce
            if args.kd_weight > 0:
                t_logits = jax.lax.stop_gradient(teacher.apply({"params": teacher_dev}, tokens[:, :-1], t_enc,
                                                               frames, q, method=Whistle.logits))
                T = args.kd_temp
                t_prob = jax.nn.softmax(t_logits / T, -1)
                kl = (t_prob * (jax.nn.log_softmax(t_logits / T, -1) - jax.nn.log_softmax(logits / T, -1))).sum(-1)
                loss = loss + args.kd_weight * (kl * mask).sum() / count * T * T
            if args.feat_kd_weight > 0:
                valid = (jnp.arange(enc.shape[1]) < frames[:, None])[..., None].astype(jnp.float32)
                # filler rows (all-pad targets) are copies of row 0; weight frames by whether the row is real
                valid = valid * (mask.sum(-1) > 0)[:, None, None]
                n = jnp.maximum(valid.sum() * enc.shape[-1], 1)
                err = ((enc.astype(jnp.float32) - t_enc.astype(jnp.float32)) ** 2 * valid).sum() / n
                scale = ((t_enc.astype(jnp.float32) ** 2) * valid).sum() / n
                loss = loss + args.feat_kd_weight * err / jnp.maximum(scale, 1e-6)
            return loss

        schedule = lambda step: args.lr * jnp.minimum(1.0, (step + 1) / max(args.warmup, 1))
        optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=0.0))
        opt_state = optimizer.init(train)

        @jax.jit
        def train_step(train, opt_state, wav, lengths, tokens):
            loss, grads = jax.value_and_grad(mean_loss)(train, wav, lengths, tokens)
            updates, opt_state = optimizer.update(grads, opt_state, train)
            return optax.apply_updates(train, updates), opt_state, loss

        eval_step = jax.jit(loss_fn)
        dom_len = lambda i: len(items[i]["samples"])
        dom_samples = lambda it: it["samples"]
        dev_batches = make_batches(items, dev, args.batch_size, dom_len)

        def dev_loss(train, its, batches, samples_of):
            total = count = 0.0
            for b, idx in batches:
                t, c = eval_step(train, *collate(its, b, idx, args.batch_size, cfg, samples_of))
                total, count = total + float(t), count + float(c)
            return total / max(count, 1)

        if replay:
            rep_len = lambda i: replay.items[i]["n"]
            rep_dev_batches = make_batches(replay.items, r_dev, args.batch_size, rep_len)
            gen_loss = lambda tr: dev_loss(tr, replay.items, rep_dev_batches, replay.samples)
        else:
            gen_loss = lambda tr: None

        rng = np.random.default_rng(args.seed)
        baseline_dev = best_dev = dev_loss(train, items, dev_batches, dom_samples)
        gen_first = gen_best = gen_loss(train)
        best_train = jax.device_get(train)
        print(f"step 0: dev {baseline_dev:.4f}" + (f"  general {gen_first:.4f}" if gen_first is not None else ""),
              flush=True)
        stale, step, done = 0, 0, False
        while not done:
            batches = [(False, b) for b in make_batches(items, train_idx, args.batch_size, dom_len)]
            if replay:
                wanted = int(len(batches) * args.replay_ratio / max(1e-6, 1 - args.replay_ratio))
                pool = list(r_pool)
                rng.shuffle(pool)
                rep = make_batches(replay.items, pool[:wanted * args.batch_size], args.batch_size, rep_len)
                batches += [(True, b) for b in rep[:wanted]]
            order = rng.permutation(len(batches))
            for k in order:
                is_replay, (b, idx) = batches[k]
                its, samples_of = (replay.items, replay.samples) if is_replay else (items, dom_samples)
                wav, lengths, tokens = collate(its, b, idx, args.batch_size, cfg, samples_of)
                if args.augment and not is_replay:
                    wav, lengths = augment(wav, lengths, rng)
                train, opt_state, loss = train_step(train, opt_state, wav, lengths, tokens)
                step += 1
                if step % args.eval_every == 0 or step == args.max_steps:
                    d, g = dev_loss(train, items, dev_batches, dom_samples), gen_loss(train)
                    mark = ""
                    if d < best_dev - 1e-5:
                        best_dev, gen_best, best_step, stale, mark = d, g, step, 0, "  *best"
                        best_train = jax.device_get(train)
                    else:
                        stale += 1
                    history.append({"step": step, "train_loss": float(loss), "dev": d, "general": g})
                    print(f"step {step}: train {float(loss):.4f}  dev {d:.4f}"
                          + (f"  general {g:.4f}" if g is not None else "") + mark, flush=True)
                    if stale >= args.patience:
                        done = True
                        break
                if step >= args.max_steps:
                    done = True
                    break
        steps = step
        print(f"best step {best_step}: dev {baseline_dev:.4f} -> {best_dev:.4f}", flush=True)
        final_params = jax.device_get(merged(jax.device_put(best_train)))

    if args.save_float:
        if args.keep_layers or args.shrink:
            raise SystemExit("--save-float only for unpruned, unshrunk runs (the saved config is the checkpoint's)")
        from needle.model.checkpoints import read_checkpoint, write_checkpoint

        write_checkpoint(out_dir / "float.safetensors",
                         {"params": jax.tree_util.tree_map(np.asarray, final_params),
                          "config": read_checkpoint(args.checkpoint)["config"]})
    cact = out_dir / "whistle.cact"
    info = deploy_quant.export(final_params, cfg, tokenizer, cact)
    print(f"exported {cact} ({info['bytes'] / 1e6:.2f} MB)", flush=True)
    if args.variant == "base" and not args.keep_layers and not args.shrink:
        from needle.agent import fetch

        same, total, same_size = deploy_quant.compare_to_published(cact, fetch.fetch_weights(fetch.WHISTLE))
        summary["export_check"] = {"identical_records": same, "records": total, "same_size": same_size}
        print(f"export check vs published whistle.cact: {same}/{total} records byte-identical, "
              f"same size {same_size}", flush=True)
    summary.update({
        "status": "trained", "trainable_parameters": trainable, "steps": steps, "best_step": best_step,
        "baseline_dev_loss": baseline_dev, "best_dev_loss": best_dev,
        "general_dev_loss_first": gen_first, "general_dev_loss_best": gen_best,
        "history": history, "train_elapsed_s": time.time() - t_start,
    })
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    summary["eval"] = transcribe_evals(cact, args.eval, out_dir)
    summary["status"] = "done"
    summary["elapsed_s"] = time.time() - t_start
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def transcribe_evals(cact, evals, out_dir):
    """Transcribe each eval manifest with the exported .cact through Whistle's C runtime. WER here uses
    whisper_normalizer's port of the Whisper English normalizer for a quick read; experiments/eval_whistle.py
    re-scores the saved hypotheses with evaluate_asr.py's normalizer for the reported numbers."""
    from needle.agent.whistle import Whistle as Runtime
    from needle.model.whistle_finetune import errors

    runtime = Runtime(weights=str(cact))
    results = {}
    for spec in evals:
        name, manifest = spec.split("=", 1)
        base = Path(manifest).parent
        rows = [json.loads(l) for l in Path(manifest).read_text().splitlines() if l.strip()]
        hyps = [runtime.transcribe(str(base / r["audio"]), language="en")["text"].strip() for r in rows]
        edits = units = 0
        for r, h in zip(rows, hyps):
            e, n = errors(r["text"], h, "en")
            edits, units = edits + e, units + n
        (out_dir / f"hyps_{name}.json").write_text(json.dumps(
            [{"audio": r["audio"], "ref": r["text"], "hyp": h} for r, h in zip(rows, hyps)], indent=1))
        results[name] = {"wer_quick": edits / max(units, 1), "clips": len(rows)}
        print(f"eval {name}: {100 * edits / max(units, 1):.2f}% WER (quick normalizer, {len(rows)} clips)", flush=True)
    return results


if __name__ == "__main__":
    main()
