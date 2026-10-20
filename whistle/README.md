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
  `decoder_full`, `engram_only`, `lora_all_engram`, `full`, `base`). It exports the best checkpoint to `.cact` and transcribes
  each `--eval` set with Whistle's real C runtime. See the docstring for the
  recipe choices carried over from the Moonshine sweep: delta
  parametrization, selection on in-domain dev loss only, the same step
  budget/patience, and length-bucketed batches. `--keep-layers` prunes the
  encoder first; `--kd-weight` / `--feat-kd-weight` add token-level and
  encoder-output distillation from the unpruned model. `--shrink JSON`
  applies a `shrink.py` spec (engram folding, bit widths, decoder layers
  dropped) before training, and the student trains (QAT) and exports at
  those widths. `--augment` adds speed (0.9/1.0/1.1), gain (±6 dB) and
  white-noise (15-35 dB SNR, half the rows) perturbation to training clips,
  not replay. `--save-float` also writes `float.safetensors`, which a later
  run can start from (and distill from) with `--checkpoint`.
  `encoder_bottom_engram` is `encoder_bottom_full` plus the embedding and
  engram tables.
- `deploy_quant.py`: the published model's quantization scheme (see below).
- `run_sweep.py`: round-1 grid, resumable, logging to
  `experiments/results/whistle_voice_log.jsonl`. `--sweep prune` runs the
  encoder-pruning grid instead (`whistle_prune_log.jsonl`,
  `lora_runs/whistle_prune/`). `--sweep shrink` runs the vocabulary-side
  shrink grid (`whistle_shrink_log.jsonl`, `lora_runs/whistle_shrink/`).
  `--sweep voice2` runs round 2 of voice adaptation: token KD, augmentation,
  whisper-small pseudo-labels, shrink + voice, and the two-stage
  voice-then-shrink runs (`whistle_voice2_log.jsonl`,
  `lora_runs/whistle_voice2/`). `--match REGEX` picks runs by id.
- `prune.py`: encoder depth pruning. It slices kept layers out of the lane
  stack and folds the position-based lane offsets into the `mhc_b_pre` /
  `mhc_b_post` biases, so the shorter stack computes exactly the original
  with the dropped layers skipped. `probe` and `backward` rank layers and
  subsets by teacher-forced CE without training; runtime WER saturates at
  ~100% after one dropped layer, so it can't rank them. `prune_decoder` does
  the same for decoder layers and remaps the engram sites.
- `shrink.py`: zero-training size probes on the vocabulary side and decoder:
  fold the engram tables to fewer slots (usage-weighted by the user's
  domain text plus general text), lower bit widths for the engram tables
  and embedding, drop engram sites or decoder layers. `rank` ranks decoder
  layers by teacher-forced CE; `run` exports and transcribes every variant
  into `lora_runs/whistle_shrink_probe/`.
- `splice.py`: writes one `.cact`'s encoder-layer 0-2 records (the voice
  layers) into another, with no training.
- `bench_speed.py`: CPU speed of `.cact` files through the C runtime:
  encoder-only (`embed()`), end-to-end RTF, TTFT, decode tokens/s.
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

For the pruning sweep, first run `uv run --project whistle whistle/prune.py
probe` and `... prune.py backward` locally (CPU, ~1 h total), then
`run_sweep.py --sweep prune` on the remote. `push-whistle` carries the probe
results across.

`NEEDLE_TELEMETRY=0` disables cactus-needle's anonymous usage pings (on by
default).

## Encoder pruning for one speaker: negative result

Dropping encoder layers and recovering by fine-tuning on ~17 min of one
speaker doesn't hold WER on that speaker, even at one layer dropped:
- 8 layers: 38.3 mixed / 19.9 agent5min
- 7 layers: 48.1 / 30.1
- 6 layers: 52.3 / 42.8

Size and speed gains are small: 0.53 MB per layer, end-to-end CPU RTF ≤2%
faster. Encoder-output distillation (`--feat-kd-weight`) is the only loss
that doesn't overfit. Full table: `README.org` ("Whistle encoder pruning")
and §19 of the Voice vs. Domain report.

## Shrinking the vocabulary side: 11.2 MB at base WER

The engram n-gram tables (4.7 MB) and token embedding (2.1 MB) are 45% of
the archive and hold mostly vocabulary, which a single user only partly
needs. Folding the engram tables from 18432 to 2304 slots (usage-weighted
merge), storing them at 1 bit, and storing the embedding at 2 bits gives
11.19 MB (−34%). Untrained, that costs +5.9 mixed / +3.3 agent5min.
Training then recovers it on ~29 min of news + agent-instruction audio,
with token distillation from the published model:

| Run                                       |    MB | mixed | agent5min |
|-------------------------------------------|------:|------:|----------:|
| base                                      | 16.92 |  38.3 |      19.9 |
| full size, whole model + KD               | 16.92 |  34.5 |      20.1 |
| 11.19 MB, LoRA everywhere + engram/emb    | 11.19 |  38.1 |      18.7 |
| 11.19 MB, decoder, pure KD + replay       | 11.19 |  40.3 |      20.6 |
| 9.99 MB (also drop decoder 2, 4), whole   |  9.99 |  39.1 |      21.3 |

Decoder-only training can't recover these shrinks; training the whole model
(or LoRA everywhere) can. Single seed each. Full table: `README.org`
("Whistle vocabulary-side shrink") and §20 of the Voice vs. Domain report.
Probes: `uv run --project whistle whistle/shrink.py rank`, then `... run`;
training: `run_sweep.py --sweep shrink` on the remote.

## Round 2: voice that transfers, and small + voice

Trained on news audio only, scored on mixed / agent5min (no shared
vocabulary). Mean over seeds:

| Model                                          |    MB | mixed | agent5min |
|------------------------------------------------|------:|------:|----------:|
| base                                           | 16.92 |  38.3 |      19.9 |
| bottom 3 encoder layers + KD + `--augment`     | 16.92 |  34.0 |      17.0 |
| 11.19 MB, two stages (voice, then shrink)      | 11.19 |  36.8 |      17.3 |
| 16.92 MB, shrink-sweep `ref-full-kd` + splice  | 16.92 |  32.4 |      16.9 |

Two stages means the `stage1-n3-kd-aug-*` run writes `float.safetensors`
(`--save-float`), and `two-stage-s2304-lora-eng-kd-*` runs the shrink
recovery from it with `--checkpoint`. The voice model is also the KD
teacher. "Splice" overwrites a `.cact`'s encoder-layer 0-2 records with
the voice model's records (`splice.py`, record index aligned, no
training); results in `experiments/results/eval_whistle_splice.json`. whisper-small
pseudo-labels did as well as real transcripts. Details: `README.org`
("Whistle round 2") and §21 of the report.
