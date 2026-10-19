# Whistle acoustic adaptation

Fine-tuning experiments for [Cactus Compute's Whistle](https://huggingface.co/Cactus-Compute/whistle)
(55M params, 16.9 MB `.cact`, CPU-only runtime), the Whistle counterpart of
the repo root's Moonshine work (`train_lora_encoder.py`,
`experiments/run_sweep.py`). It's a separate uv project because Whistle
trains in JAX (`cactus-needle[train]`), not torch.

Zero-shot Whistle vs. Moonshine/Whisper on every en-in set:
`experiments/eval_whistle.py`, results in `experiments/results/eval_whistle.json`.

## Files

- `train.py`: one training run. `--variant` selects which parameters can
  change (`decoder_lora`, `encoder_lora`, `lora_all`, `encoder_bottom_full --n N`,
  `full`, `base`). It exports the best checkpoint to `.cact` and transcribes
  each `--eval` set with Whistle's real C runtime. See the docstring for the
  recipe choices carried over from the Moonshine sweep: delta
  parametrization, selection on in-domain dev loss only, the same step
  budget/patience, and length-bucketed batches.
- `deploy_quant.py`: the published model's quantization scheme (see below).
- `run_sweep.py`: round-1 grid, resumable, logging to
  `experiments/results/whistle_voice_log.jsonl`.
- `prepare_replay.py`: re-tokenizes Moonshine's cached yodas-en replay
  corpus (`lora_work/replay.i16`) as text, so the same audio can serve as
  Whistle replay. Run once in the main env.
- `vast_setup.sh`: remote setup (`experiments/vast_sync.sh push-whistle` /
  `pull-whistle` move code and results).

## cactus-needle's own fine-tune path changes the deployed model

The published `whistle.cact` stores every codebook-quantized weight at
**2 bits**. The exceptions are the token embedding and the lane-mixing
`mhc_phi_*` matrices, which are 4-bit. cactus-needle 3.2.7 does two things
differently:
- `needle whistle finetune` trains through 4-bit fake quantization.
- `needle whistle build` exports *everything* at 4 bits; its packer rejects
  any other width.

The float `whistle.safetensors` is the latent weights of the 2-bit-trained
model, so its W4 export is a different model: 29.3 MB, and much worse on
our data even with no training at all. In other words, the shipped
fine-tuner's output is never measured against the model actually deployed.

`deploy_quant.py` restores the published scheme for both QAT and export.
Exporting the untouched float checkpoint through it reproduces the
published archive: same size, 645/681 tensor records byte-identical, and
the rest differ by 1–3 bytes from nearest-codeword ties.
`train.py --variant base` re-checks this on every machine.

## Hardware notes

- JAX (cuDNN 9) fails on this machine's GTX 1060 (Pascal) with
  `CUDNN_STATUS_EXECUTION_FAILED`, so local runs are CPU-only smoke tests.
  Real runs go on vast.ai (any Ampere+ card).

## Running

```shell
uv run whistle/prepare_replay.py                     # once, main env
VAST_HOST=... VAST_PORT=... experiments/vast_sync.sh push-whistle
# on the remote:
bash whistle/vast_setup.sh
NEEDLE_TELEMETRY=0 nohup uv run --project whistle whistle/run_sweep.py > whistle_sweep.out 2>&1 &
# locally, once done:
VAST_HOST=... VAST_PORT=... experiments/vast_sync.sh pull-whistle
```

`NEEDLE_TELEMETRY=0` disables cactus-needle's anonymous usage pings (on by
default).
