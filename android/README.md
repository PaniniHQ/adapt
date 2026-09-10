# Adapt (Android)

A minimal demo app for live, on-device transcription with a fine-tuned
Moonshine streaming model — partial results as you speak, each recording kept
alongside its transcript for playback later, and support for managing
several named models and comparing them.

It's a thin Compose UI over
[`ai.moonshine:moonshine-voice`](https://github.com/moonshine-ai/moonshine)'s
Android bindings (published to Maven Central), which already ship the ONNX
Runtime-based streaming transcriber as a native library. The app itself only
does mic capture, WAV writing, model/session bookkeeping, and UI.

## Build

```shell
./gradlew assembleDebug
# or
./gradlew installDebug   # with a device/emulator connected
```

Needs Android SDK 35/36 and Gradle's own JDK to be a real JDK (not a
JRE-only install — it needs `javac`), JDK 17 or newer. Uses Gradle 9.7.1 +
AGP 9.4.0, so it runs fine under recent JDKs (including whatever JBR Android
Studio bundles); set `JAVA_HOME` explicitly if your default `java` turns out
to be JRE-only.

## Adding models

Open **Models** (the tune icon on the main screen) and tap **Add model from
folder** — pick a folder containing the exported files below, give it a
name and pick its size, and the app copies the files into its own storage.
Rename or delete a model from the same screen; switch which one is active
from the dropdown at the top of the main screen (only shown once you have
more than one).

The files an export needs are exactly what `moonshine_voice.lora.export`
produces (see `../README.org`), after quantizing the `.onnx` graphs to
`.ort` with `quantize-streaming-model.sh` from the moonshine repo:

```
encoder.ort  adapter.ort  cross_kv.ort  decoder_kv.ort
streaming_config.json  tokenizer.bin
```

plus the frontend graph, in whichever shape quantizing produced —
`quantize-streaming-model.sh`'s own weight-splitting step (see
`split-model-weights.py` in the moonshine repo) currently emits
`frontend.model.ort` + `frontend.weights.ort` rather than a single
`frontend.ort`; the app accepts either shape.

If you'd rather skip the folder picker, `adb push` works too — each
subfolder under the app's `models/` directory that has the full file set
shows up as a model, named after the folder (until renamed in-app):

```shell
./scripts/push_model.sh path/to/exported-model-dir my-model-name
```

## What it does

- **Record**: tap to start listening, see the transcript fill in live
  (including the in-progress partial line), tap again to stop. The
  transcript stays on screen after stopping (it's saved, not cleared) —
  tap the mic again to start a fresh recording. A dropdown at the top
  switches between models you've added.
- Stopping a recording saves the audio (`audio.wav`) and transcript
  (`transcript.txt`) under the app's private storage, tagged with which
  model made it.
- **Compare two models**: an opt-in switch on Record runs a second model
  live on the same mic audio, in its own labeled panel next to the main
  transcript — for judging two fine-tunes against each other on one take
  rather than two separate recordings. Off by default and disabled while
  recording: running two models sequentially on every audio chunk is
  slower and more memory-hungry than normal single-model capture, so it
  always ships with a warning and is never the default path.
- **History**: past recordings with playback and delete, each labeled with
  the model that transcribed it. Each recording also has a "try another
  model" control that re-runs its saved audio through a different model —
  in the same live/streaming mode as a real recording (chunked through
  `start()`/`addAudio()`/`stop()`, not the one-shot batch API), so you can
  judge a fine-tune against a fixed recording exactly the way it would
  sound live.
- **Models**: add (from a folder), rename, delete, and see which model is
  active, its architecture, and its on-disk size.
- **About**: a short in-app explainer for what the project is and where
  its models come from — there's otherwise nothing in the UI that says so.

Everything else — accounts, cloud sync, exporting alternate transcripts — is
intentionally left out.
