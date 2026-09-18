#!/usr/bin/env bash
set -euo pipefail

PORT="${PORT:-8003}"
PID_FILE="${PID_FILE:-/userdata/chenkq/rae_vln/logs/vllm_eval_r2r_${PORT}.pid}"

if [[ ! -f "$PID_FILE" ]]; then
  echo "No evaluation vLLM PID file: $PID_FILE"
  exit 0
fi
PID="$(tr -d '[:space:]' < "$PID_FILE")"
if [[ ! "$PID" =~ ^[0-9]+$ ]]; then
  echo "Invalid PID file: $PID_FILE" >&2
  exit 1
fi
if ! kill -0 "$PID" 2>/dev/null; then
  echo "Evaluation vLLM process $PID is already stopped."
  rm -f "$PID_FILE"
  exit 0
fi
if ! ps -p "$PID" -o args= | grep -q 'vllm.*serve'; then
  echo "PID $PID is not a vLLM serve process; refusing to stop it." >&2
  exit 1
fi

kill -TERM "$PID"
for _ in $(seq 1 30); do
  if ! kill -0 "$PID" 2>/dev/null; then
    rm -f "$PID_FILE"
    echo "Evaluation vLLM stopped."
    exit 0
  fi
  sleep 1
done

kill -KILL "$PID"
rm -f "$PID_FILE"
echo "Evaluation vLLM required SIGKILL after 30 seconds."
