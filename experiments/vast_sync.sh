#!/usr/bin/env bash
# rsync helper for running experiments/run_sweep.py on a rented vast.ai GPU
# box. Run LOCALLY, from the repo root.
#
# Code is tracked in git and could be git-pulled remotely, but the sweep's
# actual inputs -- synthetic training clips (data/synthetic/en-in/) and the
# real held-out eval recordings (data/generation/recordings/) -- are
# personal voice data and deliberately gitignored (see
# data/synthetic/README.md, data/generation/.gitignore), so they have to
# travel by rsync instead. Results (sweep_log.jsonl, plot.png, per-run
# summaries) are gitignored for the same "regenerable, not a repo
# artifact" reason and come back the same way.
#
# Usage:
#   VAST_HOST=1.2.3.4 VAST_PORT=41234 experiments/vast_sync.sh push
#   VAST_HOST=1.2.3.4 VAST_PORT=41234 experiments/vast_sync.sh pull
#
# VAST_HOST/VAST_PORT come from `vastai ssh-url <instance-id>`.
set -euo pipefail

: "${VAST_HOST:?set VAST_HOST -- host from 'vastai ssh-url <instance-id>'}"
: "${VAST_PORT:?set VAST_PORT -- port from 'vastai ssh-url <instance-id>'}"
REMOTE_DIR="${VAST_REMOTE_DIR:-/root/adapt}"
SSH_OPTS="-p $VAST_PORT -o StrictHostKeyChecking=accept-new"
REMOTE="root@${VAST_HOST}"

cmd="${1:-}"
case "$cmd" in
    push)
        ssh $SSH_OPTS "$REMOTE" "mkdir -p $REMOTE_DIR"
        # VAST_SKIP_SYNTHETIC=1 also drops data/synthetic/ (5.5G of cloned-voice
        # training data) -- for a push that only needs data/generation/recordings/
        # (e.g. experiments/run_agent_instructions.py), not the synthetic sweep.
        extra_excludes=(--exclude data/synthetic/.venv)
        if [ "${VAST_SKIP_SYNTHETIC:-0}" = "1" ]; then
            extra_excludes=(--exclude data/synthetic)
        fi
        rsync -az --info=progress2 -e "ssh $SSH_OPTS" \
            --exclude .venv --exclude .git --exclude lora_work --exclude lora_runs \
            --exclude __pycache__ --exclude '*.egg-info' \
            "${extra_excludes[@]}" \
            --exclude android \
            ./ "$REMOTE:$REMOTE_DIR/"
        ;;
    pull)
        mkdir -p experiments/results
        rsync -az --info=progress2 -e "ssh $SSH_OPTS" \
            "$REMOTE:$REMOTE_DIR/experiments/results/sweep_log.jsonl" experiments/results/sweep_log.jsonl || true
        rsync -az --info=progress2 -e "ssh $SSH_OPTS" \
            "$REMOTE:$REMOTE_DIR/experiments/results/plot.png" experiments/results/plot.png || true
        rsync -az --info=progress2 -e "ssh $SSH_OPTS" \
            "$REMOTE:$REMOTE_DIR/experiments/results/sweep_stdout.log" experiments/results/sweep_stdout.log || true
        mkdir -p lora_runs/sweep
        rsync -az --info=progress2 -e "ssh $SSH_OPTS" \
            "$REMOTE:$REMOTE_DIR/lora_runs/sweep/" lora_runs/sweep/ || true
        ;;
    pull-voice)
        # voice-vs-domain isolation experiment (run_sweep.py --experiment
        # voice_lora/voice_full + eval_voice_vs_domain.py). Only the small
        # logs/results/plots come back -- eval runs remote-side against the
        # checkpoints before they're ever transferred, so the (larger)
        # lora_runs/voice_lora, voice_full dirs stay on the remote box and
        # get destroyed with the instance.
        mkdir -p experiments/results
        for f in voice_lora_log.jsonl voice_full_log.jsonl voice_bottom_full_log.jsonl \
                 eval_voice_vs_domain.json \
                 plot_voice_lora.png plot_voice_full.png plot_voice_bottom_full.png; do
            rsync -az --info=progress2 -e "ssh $SSH_OPTS" \
                "$REMOTE:$REMOTE_DIR/experiments/results/$f" "experiments/results/$f" || true
        done
        ;;
    pull-agent-instructions)
        # experiments/run_agent_instructions.py's results log + tuned
        # adapters (summary.json + adapter.safetensors per run; the
        # "adapted" merged-export dir is already deleted remote-side).
        mkdir -p experiments/results
        rsync -az --info=progress2 -e "ssh $SSH_OPTS" \
            "$REMOTE:$REMOTE_DIR/experiments/results/agent_instructions_log.jsonl" \
            experiments/results/agent_instructions_log.jsonl || true
        mkdir -p lora_runs/agent_instructions
        rsync -az --info=progress2 -e "ssh $SSH_OPTS" \
            "$REMOTE:$REMOTE_DIR/lora_runs/agent_instructions/" lora_runs/agent_instructions/ || true
        ;;
    *)
        echo "usage: VAST_HOST=... VAST_PORT=... $0 {push|pull|pull-agent-instructions|pull-voice}" >&2
        exit 1
        ;;
esac
