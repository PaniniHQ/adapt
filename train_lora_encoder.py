#!/usr/bin/env python3
"""Train a Moonshine Streaming LoRA adapter with selectable LoRA-site
placement (--variant) and, by default, gradient checkpointing to fix the
encoder-touching variants OOMing on this machine's 6 GiB GTX 1060 (see
lora_encoder_adapter.py's docstring for the OOM root cause and README.org
for the fix write-up).

Same flags as `moonshine-voice lora` (reuses its argument parser), plus
--variant and --encoder-bottom-n. Splices lora_encoder_adapter's functions
into moonshine_voice.lora.train before calling its own train_adapter(), so
the data caching / replay mixing / eval / save logic is unchanged and only
the LoRA-site selection (and, optionally, gradient checkpointing) differs.
--export is not handled here -- run `moonshine-voice lora --export ...`
directly, it needs no changes (it already exports whatever's in the saved
model, encoder included).

Usage:
    uv run train_lora_encoder.py \\
        --train-manifest path/to/manifest.jsonl \\
        --eval-manifest path/to/eval.jsonl \\
        --variant decoder \\
        --output-dir lora_runs/lepisma-en-in-decoder-only \\
        --eval

    uv run train_lora_encoder.py \\
        --train-manifest path/to/manifest.jsonl \\
        --eval-manifest path/to/eval.jsonl \\
        --variant decoder_encoder \\
        --output-dir lora_runs/lepisma-en-in-encoder \\
        --eval

    uv run train_lora_encoder.py \\
        --train-manifest path/to/manifest.jsonl \\
        --eval-manifest path/to/eval.jsonl \\
        --variant encoder_bottom --encoder-bottom-n 2 \\
        --output-dir lora_runs/lepisma-en-in-encoder-bottom2 \\
        --eval
"""

from __future__ import annotations

import functools
import sys

import lora_encoder_adapter as ext


def main(argv=None):
    from moonshine_voice.lora.__main__ import build_parser

    parser = build_parser()
    parser.add_argument(
        "--variant",
        choices=ext.VARIANTS,
        default="decoder",
        help="which self-attention sites to LoRA-adapt: 'decoder' (shipped "
        "recipe), 'decoder_encoder' (decoder + full encoder), "
        "'encoder_bottom' (only the bottom --encoder-bottom-n encoder "
        "layers, decoder untouched -- the Euphonia-style arm), 'full' "
        "(no LoRA at all -- every model parameter trainable), "
        "'encoder_bottom_full' (full-rank, not LoRA-restricted, fine-tuning "
        "of just the bottom --encoder-bottom-n encoder layers), "
        "'encoder_full_decoder_lora' (same full-rank bottom "
        "--encoder-bottom-n encoder layers as 'encoder_bottom_full', plus a "
        "LoRA decoder self-attention adapter instead of leaving the decoder "
        "frozen), 'cross_full' (full-rank fine-tuning of decoder "
        "cross-attention only, every layer, decoder self-attention and the "
        "encoder untouched), or 'encoder_full_cross_full' "
        "('encoder_bottom_full' + 'cross_full' together -- decoder "
        "self-attention still frozen)",
    )
    parser.add_argument(
        "--encoder-bottom-n",
        type=int,
        default=2,
        help="number of bottom encoder layers to adapt when "
        "--variant=encoder_bottom (default: 2, matching Euphonia's "
        "91%%-of-the-gain result)",
    )
    parser.add_argument(
        "--kd-weight",
        type=float,
        default=0.0,
        help="mix in KL to the frozen base model's teacher-forced token "
        "distribution on training batches: loss = (1-w)*CE + w*KL. Dev "
        "selection stays on CE (default 0: off). Whistle's round-2 voice "
        "recipe used 0.5",
    )
    parser.add_argument("--kd-temp", type=float, default=1.0)
    parser.add_argument(
        "--augment",
        action="store_true",
        help="speed (0.9/1.0/1.1x) / gain (+-6 dB) / white-noise (15-35 dB "
        "SNR, half the rows) perturbation of training clips; dev and replay "
        "batches are left alone",
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="disable gradient checkpointing (on by default -- trades ~20%% "
        "more compute for much lower activation memory, needed for "
        "decoder_encoder/encoder_bottom to avoid OOM on a 6 GiB GPU)",
    )
    args = parser.parse_args(argv)

    if args.export:
        parser.error(
            "--export isn't handled by this wrapper -- run "
            "'moonshine-voice lora --export ...' directly, it needs no changes"
        )

    from moonshine_voice.lora._deps import require_lora_deps

    try:
        require_lora_deps()
    except ImportError as error:
        print(error, file=sys.stderr)
        return 1

    if args.dataset is None and args.train_manifest is None:
        parser.error("one of --dataset or --train-manifest is required")

    import torch
    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

    import moonshine_voice.lora.train as train_mod

    train_mod.add_lora = functools.partial(
        ext.add_lora, variant=args.variant, encoder_bottom_n=args.encoder_bottom_n
    )
    train_mod.adapter_state = ext.adapter_state
    train_mod.load_adapter_state = ext.load_adapter_state
    train_mod.merge_and_restore = ext.merge_and_restore
    train_mod.freeze_backbone = ext.freeze_backbone
    train_mod.adapter_parameters = ext.adapter_parameters

    tag = args.variant
    if args.variant == "encoder_bottom":
        tag += f"(n={args.encoder_bottom_n})"
    print(f"LoRA variant: {tag}")

    device = train_mod._device(args.device)
    print(f"loading {args.model} (gradient checkpointing: {not args.no_gradient_checkpointing})")
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(args.model).to(device)
    if not args.no_gradient_checkpointing:
        model.gradient_checkpointing_enable()
    processor = AutoProcessor.from_pretrained(args.model)

    if args.kd_weight > 0 or args.augment:
        teacher = None
        if args.kd_weight > 0:
            teacher = MoonshineStreamingForConditionalGeneration.from_pretrained(args.model).to(device).eval()
            teacher.requires_grad_(False)
            print(f"token KD from the frozen base model, weight {args.kd_weight:g}, temp {args.kd_temp:g}")
        if args.augment:
            print("augmenting training clips (speed / gain / noise)")
        _patch_train(train_mod, teacher, args.kd_weight, args.kd_temp, args.augment, args.seed)

    train_mod.train_adapter(args, model=model, processor=processor)
    return 0


def augment_clip(s, rng):
    """Same perturbation as whistle/train.py's augment(), on one float32 clip in [-1, 1]."""
    import numpy as np

    n = len(s)
    f = rng.choice([0.9, 1.0, 1.1])
    if f != 1.0 and n > 1:
        s = np.interp(np.arange(int(n / f)) * f, np.arange(n), s).astype(np.float32)
    s = s * np.float32(10 ** (rng.uniform(-6, 6) / 20))
    if rng.random() < 0.5:
        power = float(np.mean(s ** 2)) + 1e-10
        s = s + rng.normal(0, np.sqrt(power / 10 ** (rng.uniform(15, 35) / 10)), len(s)).astype(np.float32)
    return np.clip(s, -1, 1)


def _patch_train(train_mod, teacher, kd_weight, kd_temp, augment, seed):
    """Swap moonshine_voice.lora.train's collate/batch_loss for KD- and augmentation-aware versions.

    Training batches are told apart from dev scoring by grad mode (score_dev runs under no_grad and
    model.eval()), and domain batches from replay ones by the entries list fit_adapter was handed.
    """
    import math

    import numpy as np
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(seed + 1)
    domain = {}
    stride, pad = train_mod.FRONTEND_STRIDE, train_mod.PAD
    collate, batch_loss, fit_adapter = train_mod.collate, train_mod.batch_loss, train_mod.fit_adapter

    def fit_adapter_(model_id, processor, domain_index, *a, **kw):
        domain["entries"] = domain_index["entries"]
        return fit_adapter(model_id, processor, domain_index, *a, **kw)

    def collate_(entries, blob, indices, device):
        if not (augment and torch.is_grad_enabled() and entries is domain.get("entries")):
            return collate(entries, blob, indices, device)
        rows = [entries[i] for i in indices]
        clips = [augment_clip(np.asarray(blob[r["offset"]:r["offset"] + r["samples"]]).astype(np.float32) / 32768.0,
                              rng) for r in rows]
        width = int(math.ceil(max(len(c) for c in clips) / stride) * stride)
        src = torch.zeros(len(rows), width)
        mask = torch.zeros(len(rows), width, dtype=torch.long)
        dst = torch.zeros(len(rows), max(len(r["tokens"]) for r in rows), dtype=torch.long)
        for i, (row, clip) in enumerate(zip(rows, clips)):
            src[i, :len(clip)] = torch.from_numpy(clip)
            mask[i, :len(clip)] = 1
            dst[i, :len(row["tokens"])] = torch.tensor(row["tokens"])
        return src.to(device), mask.to(device), dst.to(device)

    def batch_loss_(model, src, mask, dst, amp_dtype):
        if teacher is None or not model.training:
            return batch_loss(model, src, mask, dst, amp_dtype)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(input_values=src, attention_mask=mask, decoder_input_ids=dst, use_cache=False)
            with torch.no_grad():
                ref = teacher(input_values=src, attention_mask=mask, decoder_input_ids=dst, use_cache=False)
        logits, target = out.logits[:, :-1].float(), dst[:, 1:]
        ce = F.cross_entropy(logits.transpose(1, 2), target, ignore_index=pad)
        keep = target != pad
        t = kd_temp
        kl = F.kl_div(F.log_softmax(logits[keep] / t, -1), F.log_softmax(ref.logits[:, :-1].float()[keep] / t, -1),
                      log_target=True, reduction="batchmean") * t * t
        return (1 - kd_weight) * ce + kd_weight * kl

    train_mod.collate, train_mod.batch_loss, train_mod.fit_adapter = collate_, batch_loss_, fit_adapter_


if __name__ == "__main__":
    raise SystemExit(main())
