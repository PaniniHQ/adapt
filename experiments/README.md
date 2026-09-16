# Data-scaling x LoRA-variant sweep

Full writeup of this sweep, the training-recipe defect found partway
through, and the agent_instructions domain-match follow-up:
[The Replay Effect]().

Answers two questions at once, using the synthetic (voice-cloned) training
data from `data/synthetic/`:

1. **How much training data actually helps?** WER vs. minutes of training
   data.
2. **Which LoRA sites are worth touching?** decoder-only (shipped recipe)
   vs. decoder+encoder (full acoustic) — see README.org point 4 for what
   each means.

Eval is always the real, conversational, held-out `en-in` recordings
(`data/generation/recordings/.../en-in/metadata.jsonl`, all 109 clips) —
never the synthetic data, so the WER curve reflects generalization to real
speech, not memorization of the clone's own voice/style.

**Scope (v1, done):** tiny model only, `decoder` + `decoder_encoder`
variants, 5/10/20/30 minutes of data — 8 runs, trimmed down from an
original 48-run plan (tiny+medium x 3 variants x 8 sizes up to 60min,
estimated at 1.5-2.5 days) to fit a few hours. See "Results" below for what
it found. `medium` and the `encoder_bottom` (Euphonia-style) variant were
cut for time, not because they're less interesting — `run_sweep.py`'s
`MODEL_ORDER`/`VARIANTS`/`TRAIN_MINUTES` constants are exactly what to
widen to pick them back up.

## Reading progress without waiting for the sweep to finish

```shell
uv run experiments/run_sweep.py --status   # text table, current state of every run
open experiments/plot.png                  # redrawn after every completed run
tail -f experiments/sweep_log.jsonl        # raw JSONL: one line per status change
```

`sweep_log.jsonl` is append-only; a run_id can appear multiple times
(`running` → `failed` → `running` → `done` if it needed an OOM retry at a
smaller batch size). `--status` and `plot.png` both use only the
*last*-logged row per run_id.

## Running it

```shell
uv run experiments/run_sweep.py
```

Resumable — re-running skips any run_id already `done`. Each experiment is
a subprocess of `train_lora_encoder.py`, so one crashing can't take down
the rest.

## OOM handling

`train_lora_encoder.py` has gradient checkpointing on by default now (see
README.org point 4) precisely because `decoder_encoder`/`encoder_bottom`
used to OOM at the default batch-size 8 on this machine's 6 GiB GTX 1060.
If a run still OOMs, `run_sweep.py` retries it once at half the batch size
(8 → 4 → 2 → 1) before giving up and logging `status: "failed"` — the
sweep moves on rather than stalling on one bad combination.

**Confirmed fixed.** Measured directly (medium model, batch-size 8, 15s
clips — a realistic worst-case batch, since clips are sorted/batched by
length so a batch can end up full of the longest clips in the pool):

| Variant          | Gradient checkpointing | Result                |
|------------------|-------------------------|------------------------|
| decoder_encoder  | off                      | OOM                    |
| decoder_encoder  | on                       | OK, peak 2.18 GB       |
| encoder_bottom   | off                      | OOM                    |
| encoder_bottom   | on                       | OK, peak 2.15 GB       |

So batch-size 8 (the packaged default) no longer needs the `--batch-size 2`
workaround the earlier decoder+encoder results below required — checkpointing
alone fixed it, with over half the 6 GiB card still free. `run_sweep.py`'s
OOM-retry logic is still there as a safety net (e.g. a future run with much
longer clips, or the un-checkpointed `decoder`-only variant which doesn't
need checkpointing but also was never the one OOMing), but is not expected
to trigger given this.

## Results (v1: tiny, decoder vs. decoder_encoder, 5-30 min)

All numbers are eval WER % on the real 109-clip en-in conversational
recordings; tiny-streaming's no-fine-tune baseline on this set is 53.73%
(README.org). Single seed per cell — no repeats, so a couple points of
difference between adjacent sizes may be run-to-run noise rather than
signal (see "what this doesn't tell us" below).

| Train data | decoder | decoder_encoder |
|-----------:|--------:|-----------------:|
|       5 min |  48.54 |            **42.68** |
|      10 min |  49.29 |            45.42 |
|      20 min |  45.61 |            53.16 |
|      30 min |  47.40 |            46.84 |
|  60 min (pre-trim run) | 49.20 | — |

**Findings:**

1. **decoder_encoder's best result beats decoder-only's best result**
   (42.68% vs. 45.61%), consistent with the earlier medium-model finding
   that touching the encoder helps — but only at the *smallest* data size
   tried (5 min). This is the opposite of what you'd expect from "more
   data helps an adapter converge better."
2. **decoder_encoder is not data-scaling well on tiny**: it gets
   *worse* as data grows from 5→20 min (42.68 → 45.42 → 53.16, the last one
   actually below the no-fine-tune baseline), before partially recovering
   at 30 min (46.84). decoder-only, meanwhile, wobbles in a narrow
   45-49% band with no clear trend either way.
3. **Plausible explanation, not confirmed**: tiny is a 44M-param backbone;
   decoder_encoder trains 122,880 adapter params (2x decoder-only's
   61,440) across every decoder *and* encoder layer. More synthetic
   training data means more gradient steps before early-stopping (best_step
   ranged 200-900 across these runs), and a bigger trainable surface run
   for more steps on a small model has more room to overfit the
   synthetic-voice/text characteristics rather than generalize to the real
   eval set. This matches what the original (real-audio, non-synthetic)
   README results already found for tiny: "tiny's small capacity likely
   leaves less room for the encoder-side adapter to help." The synthetic
   sweep looks like the same effect, now visible as a function of data
   size rather than a single before/after comparison.
4. **What this doesn't tell us**: whether this is really about model
   capacity (tiny specifically) or about the synthetic data itself
   (cloned-voice artifacts compounding with more exposure) — both explain
   the pattern. Medium was cut from this pass specifically to answer
   that: if `medium`'s decoder_encoder curve *doesn't* degrade with more
   data the way tiny's did, that points to capacity as the cause. That's
   the natural next run when picking this sweep back up.
5. Single seed, single eval set (109 clips) — a 3-5pp swing between
   adjacent points (e.g. decoder-only's 45.61 at 20min vs. 47.40 at 30min)
   is within plausible noise for this eval size. The 20-min
   decoder_encoder result (53.16%, below baseline) is the one point large
   enough to trust as signal rather than noise.

## Second eval set: instruction / question / agent_instructions

The sweep above (and its `eval_wer`/`baseline_wer_same_pipeline.json`) is
scored against the 109-clip conversational "mixed" en-in recordings. To
check whether the medium core-grid adapters (3 variants x 5 real-data
sizes: 2/5/10/15/20 min, replay_ratio=0.5 default, from
`lora_runs/sweep_real/medium-{variant}-{minutes}min/`) generalize to
different registers, they were also scored against three separately
recorded en-in sets under
`data/generation/recordings/Abhinav Tushar/en-in/`:

- `instruction/` — 12 clips, imperative sentences ("turn left after...").
- `question/` — 16 clips, questions ("what time does...").
- `custom_agent_instructions/` — 92 clips, informal technical/Linux-jargon
  utterances aimed at a coding agent ("i switched from prime to
  plain video-linux in manjaro").

Scored with `experiments/eval_instruction_question.py`, same
inference/scoring path as `eval_baseline.py` and the sweep's own eval
(`moonshine_voice.lora.train`'s `transcribe()` + `corpus_wer()`, full HF
`model.generate()`, not the exported/quantized ONNX path). Synthetic-data
(`lora_runs/sweep`) models were deliberately excluded — real-data adapters
only. Raw per-run numbers: `experiments/eval_instruction_question.json`.

**instruction + question combined (28 clips)**

| Run | Combined | Instruction | Question |
|---|---:|---:|---:|
| base-medium (no fine-tune) | 3.38% | 4.80% | 2.13% |
| medium-decoder-2min | 1.88% | 3.20% | 0.71% |
| medium-decoder-5min | 3.01% | 0.00% | 5.67% |
| medium-decoder-10min | 3.76% | 3.20% | 4.26% |
| medium-decoder-15min | 3.38% | 2.40% | 4.26% |
| medium-decoder-20min | 3.01% | 2.40% | 3.55% |
| medium-decoder_encoder-2min | 3.01% | 2.40% | 3.55% |
| medium-decoder_encoder-5min | 2.63% | 2.40% | 2.84% |
| medium-decoder_encoder-10min | 1.88% | 0.80% | 2.84% |
| medium-decoder_encoder-15min | 1.88% | 0.80% | 2.84% |
| medium-decoder_encoder-20min | 1.50% | 0.80% | 2.13% |
| medium-encoder_bottom-2min | 1.50% | 0.80% | 2.13% |
| medium-encoder_bottom-5min | 3.38% | 4.80% | 2.13% |
| medium-encoder_bottom-10min | 1.50% | 0.00% | 2.84% |
| medium-encoder_bottom-15min | 1.50% | 0.00% | 2.84% |
| medium-encoder_bottom-20min | 4.51% | 4.80% | 4.26% |

**instruction + question + agent_instructions combined (120 clips)**

| Run | Combined | Instruction | Question | Agent Instructions |
|---|---:|---:|---:|---:|
| base-medium (no fine-tune) | 7.75% | 4.80% | 2.13% | 9.35% |
| medium-decoder-2min | 6.95% | 3.20% | 0.71% | 8.80% |
| medium-decoder-5min | 7.96% | 0.00% | 5.67% | 9.77% |
| medium-decoder-10min | 8.06% | 3.20% | 4.26% | 9.63% |
| medium-decoder-15min | 8.26% | 2.40% | 4.26% | 10.04% |
| medium-decoder-20min | 8.16% | 2.40% | 3.55% | 10.04% |
| medium-decoder_encoder-2min | 7.65% | 2.40% | 3.55% | 9.35% |
| medium-decoder_encoder-5min | 7.55% | 2.40% | 2.84% | 9.35% |
| medium-decoder_encoder-10min | 7.65% | 0.80% | 2.84% | 9.77% |
| medium-decoder_encoder-15min | 6.95% | 0.00% | 2.84% | 8.94% |
| medium-decoder_encoder-20min | 7.15% | 0.80% | 2.13% | 9.22% |
| medium-encoder_bottom-2min | 7.15% | 1.60% | 2.13% | 9.08% |
| medium-encoder_bottom-5min | 7.75% | 4.80% | 2.13% | 9.35% |
| medium-encoder_bottom-10min | 6.75% | 0.00% | 2.84% | 8.67% |
| medium-encoder_bottom-15min | 7.25% | 0.00% | 2.84% | 9.35% |
| medium-encoder_bottom-20min | 7.85% | 4.80% | 4.26% | 9.08% |

**Findings:**

1. **`agent_instructions` is much harder than `instruction`/`question`**
   for every model, fine-tuned or not (~9-10% vs. 0-6%), and barely moves
   with any adapter (best case 8.67% vs. base 9.35%, worst case actually
   worse than base). Likely cause: Linux/technical jargon and command-line
   vocabulary (e.g. "xinitrc", "video-linux") the base model wasn't
   trained on and that none of these adapters — all trained on
   conversational-domain audio — have any exposure to either. This set is
   the closest of the three to an out-of-domain generalization check
   rather than an in-domain held-out check.
2. **`medium-encoder_bottom-10min` is the best combined performer** on
   both tables (1.50% on the 2-set combo, 6.75% on the 3-set combo),
   consistent with earlier findings that the Euphonia-style
   bottom-2-encoder-layers adapter punches above its tiny parameter count
   (43,008 trainable params vs. 286,720 for decoder-only).
3. **Very small eval sets (12-16 clips for instruction/question)** mean
   single-clip differences swing WER several points — e.g.
   medium-decoder-5min's 0.00% instruction WER is 0/12 wrong, not
   necessarily a real effect. Treat rankings within a point or two of each
   other as noise, not signal. `agent_instructions` at 92 clips is more
   stable.
4. Gains over base-medium here are much smaller than on the sweep's own
   109-clip conversational eval set (where the best adapters roughly
   halved WER) — these three sets are each a different register the
   adapters weren't tuned for, so this is closer to measuring
   generalization/robustness than in-domain adaptation quality.

## Fixed choices, and why

- **`--dev-hours` fixed at 0.05h (3 min) for every run size.** The domain
  audio cache in `--work-dir` is keyed by manifest name, and a cache built
  for N hours satisfies any request for <= N hours without rebuilding.
  Fixing dev hours (rather than scaling it with train size) means every
  run after the first draws from one shared cache instead of each data
  size rebuilding its own.
- **Data sizes run smallest-first (5 → 30 min)** for readable progress —
  ordering doesn't affect speed either way once a cache big enough for the
  largest size in the plan exists (see above), which it already did here
  from the earlier pre-trim 60-min runs.
- **`encoder_bottom` (`--encoder-bottom-n 2`, Euphonia's own result of
  bottom-2-of-8-layers recovering ~91% of the full-encoder gain) was cut
  from this pass for time**, not evaluated here.
- **Baseline (no fine-tune) reference lines** on the plot come from
  README.org's existing model-comparison table (tiny 53.73%, medium
  19.64%) rather than being re-measured — same eval set, already
  established by `evaluate_asr.py`.
