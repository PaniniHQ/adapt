#!/usr/bin/env python3
"""Train a Moonshine Streaming LoRA adapter, with an --include-encoder flag
that extends the shipped decoder-only recipe (moonshine_voice.lora) to also
adapt encoder self-attention -- the part of the model that actually
processes raw audio/accent, which the packaged recipe leaves frozen (see
lora_encoder_adapter.py for why that matters).

Same flags as `moonshine-voice lora` (reuses its argument parser), plus
--include-encoder. Splices lora_encoder_adapter's functions into
moonshine_voice.lora.train before calling its own train_adapter(), so the
data caching / replay mixing / eval / save logic is unchanged and only the
LoRA-site selection differs. --export is not handled here -- run
`moonshine-voice lora --export ...` directly, it needs no changes (it
already exports whatever's in the saved model, encoder included).

Usage:
    uv run train_lora_encoder.py \\
        --train-manifest path/to/manifest.jsonl \\
        --eval-manifest path/to/eval.jsonl \\
        --output-dir lora_runs/lepisma-en-in-decoder-only \\
        --eval

    uv run train_lora_encoder.py \\
        --train-manifest path/to/manifest.jsonl \\
        --eval-manifest path/to/eval.jsonl \\
        --include-encoder \\
        --output-dir lora_runs/lepisma-en-in-encoder \\
        --eval
"""

from __future__ import annotations

import functools
import sys


def main(argv=None):
    from moonshine_voice.lora.__main__ import build_parser

    parser = build_parser()
    parser.add_argument(
        "--include-encoder",
        action="store_true",
        help="also LoRA-adapt encoder self-attention q/k/v (the acoustic "
        "side), not just decoder self-attention. Cross-attention stays "
        "frozen either way.",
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

    import lora_encoder_adapter as ext
    import moonshine_voice.lora.train as train_mod

    train_mod.add_lora = functools.partial(ext.add_lora, include_encoder=args.include_encoder)
    train_mod.adapter_state = ext.adapter_state
    train_mod.load_adapter_state = ext.load_adapter_state
    train_mod.merge_and_restore = ext.merge_and_restore

    tag = "decoder+encoder" if args.include_encoder else "decoder-only"
    print(f"LoRA sites: {tag}")

    train_mod.train_adapter(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
