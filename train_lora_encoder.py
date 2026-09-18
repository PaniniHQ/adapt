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

    train_mod.train_adapter(args, model=model, processor=processor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
