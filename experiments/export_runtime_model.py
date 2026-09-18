#!/usr/bin/env python3
"""Export a tiny checkpoint (hub id, or a LoRA/full-tune "adapted" save_pretrained
dir) to the runtime's .ort graphs, so it can be loaded by
moonshine_voice.transcriber.Transcriber with "context"/"keyterms" domain-
customization options -- the compiled-runtime-only feature this repo's other
eval scripts (all of which score through the HF transformers generate() path)
can't exercise at all.

moonshine_voice.lora.export already does the ONNX graph export. The one piece
missing in this environment is Moonshine's own quantize-streaming-model.sh
(lives in their separate GitHub repo, not installed here) that turns each
.onnx into a size-optimized, int8-quantized .ort. This substitutes plain
onnxruntime.tools.convert_onnx_models_to_ort -- same graph, no int8
quantization -- which is numerically fine for a WER comparison even though
it's not deployment-sized.

Usage (as a library, from eval_domain_customization.py):
    from export_runtime_model import export_runtime_model
    export_runtime_model("moonshine-ai/moonshine-streaming-tiny", out_dir, tokenizer_bin)
    export_runtime_model(some_adapted_dir, out_dir, tokenizer_bin)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent


def export_runtime_model(
    model_source: str | Path, output_dir: Path, tokenizer_bin: Path, quantize: bool = False,
) -> Path:
    """Produce a Transcriber-loadable directory (frontend/encoder/adapter/
    cross_kv/decoder_kv .ort + streaming_config.json + tokenizer.bin) at
    ``output_dir``. Skips work already done (resumable): if every .ort file
    plus streaming_config.json/tokenizer.bin already exist, returns immediately.

    ``quantize=True`` runs onnxruntime's own dynamic quantization
    (``quantize_dynamic``, default int8 weights) on each graph before ORT
    conversion. Confirmed (by grepping the existing ~/Desktop exports'
    .ort files for DynamicQuantizeLinear/MatMulInteger/QuantizeLinear) to be
    what Moonshine's own quantize-streaming-model.sh produces for every graph
    except the frontend, which it instead splits into a tiny scripted
    "model" graph plus a separately int8-quantized "weights" graph
    (frontend.model.ort + frontend.weights.ort) -- not reproduced here, so
    the frontend graph here stays a single unquantized frontend.ort (the app
    accepts either shape per android/README.md, just a few MB bigger).
    """
    from moonshine_voice.lora.export import export_checkpoint

    output_dir = Path(output_dir)
    graphs = ["frontend", "encoder", "adapter", "cross_kv", "decoder_kv"]
    ort_names = [f"{g}.ort" for g in graphs]
    done = (
        all((output_dir / n).exists() for n in ort_names)
        and (output_dir / "streaming_config.json").exists()
        and (output_dir / "tokenizer.bin").exists()
    )
    if done:
        print(f"skip export: {output_dir} already complete")
        return output_dir

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"exporting {model_source} -> {output_dir}")
    export_checkpoint(str(model_source), output_dir, graphs="all", tokenizer_bin=tokenizer_bin)

    if quantize:
        from onnxruntime.quantization import quantize_dynamic

        for name in graphs:
            if name == "frontend":
                continue  # see docstring -- left unquantized
            onnx_path = output_dir / f"{name}.onnx"
            print(f"quantizing {onnx_path.name}")
            quantize_dynamic(str(onnx_path), str(onnx_path))

    print(f"converting onnx -> ort in {output_dir}")
    subprocess.run(
        [
            sys.executable, "-m", "onnxruntime.tools.convert_onnx_models_to_ort",
            str(output_dir), "--output_dir", str(output_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    for name in graphs:
        onnx_path = output_dir / f"{name}.onnx"
        if onnx_path.exists():
            onnx_path.unlink()
    return output_dir


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--tokenizer-bin", required=True, type=Path)
    parser.add_argument("--quantize", action="store_true")
    args = parser.parse_args()
    export_runtime_model(args.model, args.output_dir, args.tokenizer_bin, quantize=args.quantize)
