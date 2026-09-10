# Synthetic (voice-cloned) training data

Personal-voice fine-tuning data is bottlenecked by how much a person is
willing to sit down and record. This generates a much larger training set
by cloning the recorded voice with a TTS model and synthesizing new text,
instead of asking for more recording time.

## Method

1. A handful of real clips (`--reference`, repeatable) are concatenated
   into one longer reference clip (most cloning models want more context
   than a single ~3-4s recording gives).
2. [Chatterbox](https://github.com/resemble-ai/chatterbox) (Resemble AI,
   MIT license, open weights) clones that voice and synthesizes new text.
3. The text is **news/internet register** (`NEWS_TEMPLATES` +
   `INTERNET_TEMPLATES` in `generate.py`) — deliberately different from the
   conversational register of `data/generation`'s real recordings. That's
   on purpose: the real recordings stay reserved as eval, so a WER gain
   from training on this synthetic set can't just be the model memorizing
   eval-adjacent phrasing. Templates use generic placeholders ("a leading
   smartphone maker") rather than real companies/people, since this text
   only needs to exercise vocabulary and syntax, not be factually accurate.
4. Output is a plain `{audio, text}` JSONL manifest
   (`en-in/metadata.jsonl` + `en-in/clips/*.wav`) — the same format
   `data/generation` produces, so it drops straight into
   `moonshine-voice lora --train-manifest` / `train_lora_encoder.py`.

## Why Chatterbox, not XTTS-v2

Tried both against the same reference. Chatterbox's clone was noticeably
closer to the actual voice/accent; XTTS-v2's was clearly further off. Not a
rigorous comparison (one reference, two sentences), just what decided it.
Chatterbox is also MIT-licensed; XTTS-v2's weights are CPML (non-commercial
only), which matters less for a personal project but was a tiebreaker.

**Caveat on quality**: the clone is decent but not indistinguishable from
the real voice — recognizably "could pass as me" rather than "sounds
exactly like me." Good enough to try as training data; whether it's good
enough to actually help WER (vs. introducing a systematic mismatch the
model learns and then fails to generalize from) is an open, empirical
question this data is meant to help answer, not something assumed true
going in.

## Environment

Self-contained `uv` project in this directory (own `pyproject.toml` +
`uv.lock`), deliberately **not** part of the main repo's `pyproject.toml`:
`chatterbox-tts` pins `torch==2.6.0` exactly, which would conflict with the
main project's newer `torch` pin used for LoRA training. Run everything
here with `uv run --project data/synthetic ...` from the repo root.

First-time setup also needs the CUDA runtime wheels that don't get pulled
in automatically from the `pytorch.org` index (a `uv` quirk seen on this
machine — the resolved lock is missing `nvidia-*-cu12` packages that the
downloaded `torch` wheel's own metadata declares as dependencies):

```shell
cd data/synthetic
uv pip install \
  "nvidia-cuda-nvrtc-cu12==12.6.77" "nvidia-cuda-runtime-cu12==12.6.77" \
  "nvidia-cuda-cupti-cu12==12.6.80" "nvidia-cudnn-cu12==9.5.1.17" \
  "nvidia-cublas-cu12==12.6.4.1" "nvidia-cufft-cu12==11.3.0.4" \
  "nvidia-curand-cu12==10.3.7.77" "nvidia-cusolver-cu12==11.7.1.2" \
  "nvidia-cusparse-cu12==12.5.4.2" "nvidia-cusparselt-cu12==0.6.3" \
  "nvidia-nccl-cu12==2.21.5" "nvidia-nvtx-cu12==12.6.77" \
  "nvidia-nvjitlink-cu12==12.6.85"
```

## Usage

```shell
uv run --project data/synthetic data/synthetic/generate.py \
  --reference "data/generation/recordings/Abhinav Tushar/adapt/en-in/clips/0001.wav" \
  --reference "data/generation/recordings/Abhinav Tushar/adapt/en-in/clips/0005.wav" \
  --reference "data/generation/recordings/Abhinav Tushar/adapt/en-in/clips/0006.wav" \
  --output-dir data/synthetic/en-in \
  --target-hours 1.15
```

Resumable: re-running with the same `--output-dir` skips text already
present in `metadata.jsonl` and continues topping up toward
`--target-hours`, rather than starting over. On this machine (GTX 1060,
6 GiB), generation runs at roughly realtime-to-1.3x-realtime — about an
hour of wall clock per hour of audio produced.

Output is gitignored (`en-in/`, generated audio) — same policy as
`data/generation/recordings/`: personal voice data, including its clone,
doesn't belong in the repo. Only `generate.py`, this README, and the
`pyproject.toml`/`uv.lock` for the isolated environment are tracked.

## Reusing this for something else

- **A different voice or language**: swap `--reference` to point at
  different clips. The text banks are English; for Hindi/Tamil/Hinglish
  you'd want new `NEWS_TEMPLATES`/`INTERNET_TEMPLATES` in that language
  (the existing `data/generation/prompts/generate_prompts.py` has
  hand-written Hindi/Tamil news-style sentences worth drawing on for
  vocabulary/register).
- **A different text register**: `build_text_corpus()` and the template
  lists are the only register-specific part; swap them for whatever domain
  you want the model to be good at, and the synthesis loop underneath
  (reference building, resumable generation, JSONL output) is reusable
  as-is.
- **A different TTS model**: swap the `ChatterboxTTS` import/call in
  `main()`. XTTS-v2 was tried and works (see the ablation training log for
  results) but needs its own separate environment for the same reason
  (different `torch`/`transformers` pins) — see the `/tmp` scratch setup
  from that session if reviving it, or just `uv add coqui-tts` in a fresh
  isolated project the same way this one is set up.
