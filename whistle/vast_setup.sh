#!/usr/bin/env bash
# One-time setup for running whistle/run_sweep.py on a rented vast.ai GPU
# box. Run ON THE REMOTE, from the repo root, after `experiments/vast_sync.sh
# push-whistle`. Separate from experiments/vast_setup.sh: Whistle trains in
# JAX, not torch, and lives in its own uv project (whistle/pyproject.toml).
#
#   cd adapt && bash whistle/vast_setup.sh
set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

uv sync --project whistle --extra gpu

uv run --project whistle python -c "
import jax
devs = jax.devices()
assert devs[0].platform == 'gpu', f'JAX sees no GPU: {devs}'
print('JAX GPU OK:', devs)
"

[ -f whistle/checkpoints/whistle.safetensors ] || echo "note: float base checkpoint will download on first run"
[ -f lora_work/replay_text_index.json ] || echo "warning: lora_work/replay_text_index.json missing -- replay arm will fail (run whistle/prepare_replay.py locally, then push)" >&2

echo "setup done. Run: NEEDLE_TELEMETRY=0 nohup uv run --project whistle whistle/run_sweep.py > whistle_sweep.out 2>&1 &"
