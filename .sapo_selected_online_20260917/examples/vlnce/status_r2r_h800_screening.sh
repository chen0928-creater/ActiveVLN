#!/usr/bin/env bash
set -euo pipefail

LOG_ROOT="${LOG_ROOT:-/userdata/chenkq/rae_vln/logs}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/userdata/chenkq/rae_vln/outputs/activevln_recovery_runs}"
EXPERIMENT_SEED="${EXPERIMENT_SEED:-2026}"
TRAIN_STEPS="${TRAIN_STEPS:-160}"
CANDIDATE_MODE="${CANDIDATE_MODE:-v3_full}"
SERVER_SESSION="${SERVER_SESSION:-sgca_server}"
TRAIN_SESSION="${TRAIN_SESSION:-sgca_screening}"

for session in "$SERVER_SESSION" "$TRAIN_SESSION"; do
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "$session: RUNNING"
    tmux list-panes -t "$session" -F 'pane_pid=#{pane_pid} command=#{pane_current_command}'
  else
    echo "$session: NOT RUNNING"
  fi
done

for run in \
  "r2r_baseline_h800_screen_seed${EXPERIMENT_SEED}_step${TRAIN_STEPS}" \
  "r2r_${CANDIDATE_MODE}_h800_screen_seed${EXPERIMENT_SEED}_step${TRAIN_STEPS}"; do
  state="$OUTPUT_ROOT/$run/checkpoints/best_checkpoint.json"
  if [[ -f "$state" ]]; then
    echo "$run best checkpoint:"
    cat "$state"
  else
    echo "$run: no best checkpoint yet"
  fi
done

echo "Habitat server capacity:"
"${SERVER_PYTHON:-/userdata/chenkq/rae_vln/envs/activevln_server_017/bin/python}" - <<'PY' 2>/dev/null || echo "capacity unavailable"
import json
import urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open("http://127.0.0.1:5001/capacity", timeout=3) as response:
    print(json.dumps(json.load(response), indent=2, sort_keys=True))
PY

controller_log="$LOG_ROOT/${CANDIDATE_MODE}_screening_controller.log"
if [[ -f "$controller_log" ]]; then
  if tmux has-session -t "$TRAIN_SESSION" 2>/dev/null; then
    echo "Recent controller log:"
  else
    echo "Recent controller log from previous run (stale; screening is not running):"
  fi
  stat -c 'log_mtime=%y path=%n' "$controller_log" 2>/dev/null || true
  tail -n 40 "$controller_log" 2>/dev/null || true
else
  echo "No controller log yet: $controller_log"
fi
