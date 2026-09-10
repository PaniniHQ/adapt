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
        rsync -az --info=progress2 -e "ssh $SSH_OPTS" \
            --exclude .venv --exclude .git --exclude lora_work --exclude lora_runs \
            --exclude __pycache__ --exclude '*.egg-info' \
            --exclude data/synthetic/.venv \
            --exclude android \
            ./ "$REMOTE:$REMOTE_DIR/"
        ;;
    pull)
        rsync -az --info=progress2 -e "ssh $SSH_OPTS" \
            "$REMOTE:$REMOTE_DIR/experiments/sweep_log.jsonl" experiments/sweep_log.jsonl || true
        rsync -az --info=progress2 -e "ssh $SSH_OPTS" \
            "$REMOTE:$REMOTE_DIR/experiments/plot.png" experiments/plot.png || true
        rsync -az --info=progress2 -e "ssh $SSH_OPTS" \
            "$REMOTE:$REMOTE_DIR/experiments/sweep_stdout.log" experiments/sweep_stdout.log || true
        mkdir -p lora_runs/sweep
        rsync -az --info=progress2 -e "ssh $SSH_OPTS" \
            "$REMOTE:$REMOTE_DIR/lora_runs/sweep/" lora_runs/sweep/ || true
        ;;
    *)
        echo "usage: VAST_HOST=... VAST_PORT=... $0 {push|pull}" >&2
        exit 1
        ;;
esac
