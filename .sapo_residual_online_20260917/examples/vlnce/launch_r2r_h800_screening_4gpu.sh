#!/usr/bin/env bash
set -euo pipefail

ROOT="${ACTIVEVLN_ROOT:-/userdata/chenkq/rae_vln/code/VLN/ActiveVLN}"
LOG_ROOT="${LOG_ROOT:-/userdata/chenkq/rae_vln/logs}"
SERVER_GPUS="${SERVER_GPUS:?Set SERVER_GPUS to two authorized GPU IDs, e.g. 6,7}"
TRAIN_GPUS="${TRAIN_GPUS:?Set TRAIN_GPUS to two authorized GPU IDs, e.g. 4,5}"
CANDIDATE_MODE="${CANDIDATE_MODE:-v3_full}"
SGCA_STATE_SOURCE="${SGCA_STATE_SOURCE:-oracle_label}"
SGCA_ORACLE_PROMPT_ENABLE="${SGCA_ORACLE_PROMPT_ENABLE:-0}"
SGCA_PAIR_RETENTION_ENABLE="${SGCA_PAIR_RETENTION_ENABLE:-true}"
SGCA_STATE_AUX_ENABLE="${SGCA_STATE_AUX_ENABLE:-true}"
SGCA_SUFFIX_CREDIT_ENABLE="${SGCA_SUFFIX_CREDIT_ENABLE:-true}"
RUN_BASELINE="${RUN_BASELINE:-true}"
SERVER_SESSION="${SERVER_SESSION:-sgca_server}"
TRAIN_SESSION="${TRAIN_SESSION:-sgca_screening}"
SERVER_LOG="${SERVER_LOG:-$LOG_ROOT/${CANDIDATE_MODE}_server.log}"
CONTROLLER_LOG="${CONTROLLER_LOG:-$LOG_ROOT/${CANDIDATE_MODE}_screening_controller.log}"
SERVER_GPU_PLAN="${SERVER_GPU_PLAN:-16,16}"
SERVER_RAY_CPUS="${SERVER_RAY_CPUS:-24}"

normalize_ids() {
  local raw="$1"
  local label="$2"
  local -a ids
  IFS=',' read -r -a ids <<<"$raw"
  if (( ${#ids[@]} != 2 )); then
    echo "$label must contain exactly two comma-separated GPU IDs." >&2
    exit 1
  fi
  for id in "${ids[@]}"; do
    if [[ ! "$id" =~ ^[0-9]+$ ]]; then
      echo "$label contains an invalid GPU ID: $id" >&2
      exit 1
    fi
  done
  printf '%s\n' "${ids[@]}"
}

find_raylet_for_tmp_root() {
  local tmp_root="$1"
  ps -u "$(id -un)" -o pid=,comm=,args= \
    | awk -v pattern="$tmp_root/ray/session_" \
        '$2 == "raylet" && index($0, pattern) {pid=$1} END {if (pid) print pid}'
}

verify_raylet_limits() {
  local label="$1"
  local raylet_pid="$2"
  local expected_cpus="$3"
  local expected_object_store_bytes="$4"
  local cmdline
  local nice_value

  cmdline="$(tr '\0' ' ' <"/proc/$raylet_pid/cmdline")"
  nice_value="$(ps -o ni= -p "$raylet_pid" | xargs)"
  if [[ "$cmdline" != *"CPU,$expected_cpus"* ]] \
    || [[ "$cmdline" != *"--object_store_memory=$expected_object_store_bytes"* ]] \
    || [[ "$cmdline" != *"--num_prestart_python_workers=$expected_cpus"* ]] \
    || (( nice_value < 5 )); then
    echo "$label Ray limits are unsafe; refusing to continue." >&2
    echo "raylet_pid=$raylet_pid nice=$nice_value expected_cpus=$expected_cpus" >&2
    return 1
  fi
  echo "$label Ray limits verified: CPUs=$expected_cpus, object_store=$expected_object_store_bytes, nice=$nice_value"
}

mapfile -t server_ids < <(normalize_ids "$SERVER_GPUS" SERVER_GPUS)
mapfile -t train_ids < <(normalize_ids "$TRAIN_GPUS" TRAIN_GPUS)
mapfile -t server_plan < <(normalize_ids "$SERVER_GPU_PLAN" SERVER_GPU_PLAN)
all_ids=("${server_ids[@]}" "${train_ids[@]}")
unique_count="$(printf '%s\n' "${all_ids[@]}" | sort -u | wc -l)"
if (( unique_count != 4 )); then
  echo "SERVER_GPUS and TRAIN_GPUS must be four distinct GPU IDs." >&2
  exit 1
fi

cd "$ROOT"
mkdir -p "$LOG_ROOT"

root_owned="$(find /userdata/chenkq/rae_vln -user root -print -quit)"
if [[ -n "$root_owned" ]]; then
  echo "Root-owned file detected; stop and inspect: $root_owned" >&2
  exit 1
fi

nvidia-smi
df -h /userdata
df -h /dev/shm

for id in "${all_ids[@]}"; do
  if ! nvidia-smi -i "$id" >/dev/null 2>&1; then
    echo "GPU $id does not exist." >&2
    exit 1
  fi
  pids="$(nvidia-smi -i "$id" --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')"
  if [[ -n "$pids" ]]; then
    echo "GPU $id already has compute process(es): $pids" >&2
    echo "Refusing to affect another user's workload." >&2
    exit 1
  fi
done

for session in "$SERVER_SESSION" "$TRAIN_SESSION"; do
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "tmux session already exists: $session" >&2
    exit 1
  fi
done

server_cmd="source /userdata/chenkq/scripts/proxy_on.sh; \
source /userdata/chenkq/rae_vln/rae_env.sh; \
source /home/chenkq/miniforge3/etc/profile.d/conda.sh; \
cd $ROOT; \
CUDA_VISIBLE_DEVICES=$SERVER_GPUS SERVER_GPU_PLAN=$SERVER_GPU_PLAN \
bash examples/vlnce/start_server_h800.sh 2>&1 | tee $SERVER_LOG"
tmux new-session -d -s "$SERVER_SESSION" "bash -lc '$server_cmd'"
server_pid="$(tmux list-panes -t "$SERVER_SESSION" -F '#{pane_pid}' | head -n 1)"
echo "Habitat tmux session: $SERVER_SESSION"
echo "Habitat pane PID: $server_pid"
echo "Habitat log: $SERVER_LOG"

server_ready=0
for _ in $(seq 1 300); do
  if curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:5001/health >/dev/null 2>&1; then
    server_ready=1
    break
  fi
  if ! tmux has-session -t "$SERVER_SESSION" 2>/dev/null; then
    break
  fi
  sleep 1
done
if [[ "$server_ready" != "1" ]]; then
  echo "Habitat server failed to become healthy." >&2
  tail -n 100 "$SERVER_LOG" >&2 || true
  exit 1
fi

placement_error=0
placement_ready=0
for _ in $(seq 1 120); do
  declare -A simulator_counts=()
  while read -r gpu_id pid _; do
    [[ "$gpu_id" =~ ^[0-9]+$ && "$pid" =~ ^[0-9]+$ ]] || continue
    [[ "$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' ')" == "$(id -u)" ]] || continue
    process_name="$(ps -o comm= -p "$pid" 2>/dev/null || true)"
    [[ "$process_name" == ray::Simulator* ]] || continue

    if [[ "$gpu_id" != "${server_ids[0]}" && "$gpu_id" != "${server_ids[1]}" ]]; then
      echo "Habitat Simulator PID $pid was placed on unauthorized physical GPU $gpu_id." >&2
      placement_error=1
    else
      simulator_counts["$gpu_id"]=$(( ${simulator_counts["$gpu_id"]:-0} + 1 ))
    fi
  done < <(nvidia-smi pmon -c 1 2>/dev/null | awk '$1 ~ /^[0-9]+$/ {print $1, $2, $3}')

  if (( placement_error != 0 )); then
    break
  fi
  if (( ${simulator_counts["${server_ids[0]}"]:-0} > 0 )) \
    && (( ${simulator_counts["${server_ids[1]}"]:-0} > 0 )); then
    placement_ready=1
    break
  fi
  unset simulator_counts
  sleep 1
done

if (( placement_ready == 0 )); then
  echo "No Habitat Simulator process was observed on both authorized GPUs within 120 seconds." >&2
  placement_error=1
fi
if (( placement_error != 0 )); then
  echo "Stopping the Habitat server because physical GPU placement is unsafe." >&2
  tmux kill-session -t "$SERVER_SESSION" 2>/dev/null || true
  exit 1
fi
echo "Habitat physical GPU placement verified: $SERVER_GPUS"

server_raylet_pid="$(find_raylet_for_tmp_root /userdata/chenkq/ray/s)"
if [[ ! "$server_raylet_pid" =~ ^[0-9]+$ ]] \
  || ! verify_raylet_limits Habitat "$server_raylet_pid" "$SERVER_RAY_CPUS" 34359738368; then
  tmux kill-session -t "$SERVER_SESSION" 2>/dev/null || true
  exit 1
fi

expected_slots=$(( ${server_plan[0]} + ${server_plan[1]} ))
if (( expected_slots < 32 )); then
  echo "SERVER_GPU_PLAN=$SERVER_GPU_PLAN exposes only $expected_slots simulator slots; official screening needs at least 32." >&2
  tmux kill-session -t "$SERVER_SESSION" 2>/dev/null || true
  exit 1
fi

train_cmd="source /userdata/chenkq/scripts/proxy_on.sh; \
source /userdata/chenkq/rae_vln/rae_env.sh; \
source /home/chenkq/miniforge3/etc/profile.d/conda.sh; \
cd $ROOT; \
CUDA_VISIBLE_DEVICES=$TRAIN_GPUS \
MODEL_PATH=${MODEL_PATH:-} \
ACTOR_LR=${ACTOR_LR:-} \
CANDIDATE_MODE=$CANDIDATE_MODE \
SGCA_STATE_SOURCE=$SGCA_STATE_SOURCE \
SGCA_ORACLE_PROMPT_ENABLE=$SGCA_ORACLE_PROMPT_ENABLE \
SGCA_PAIR_RETENTION_ENABLE=$SGCA_PAIR_RETENTION_ENABLE \
SGCA_STATE_AUX_ENABLE=$SGCA_STATE_AUX_ENABLE \
SGCA_SUFFIX_CREDIT_ENABLE=$SGCA_SUFFIX_CREDIT_ENABLE \
RUN_BASELINE=$RUN_BASELINE \
bash examples/vlnce/run_r2r_h800_screening_pair.sh \
2>&1 | tee $CONTROLLER_LOG"
tmux new-session -d -s "$TRAIN_SESSION" "bash -lc '$train_cmd'"
train_pid="$(tmux list-panes -t "$TRAIN_SESSION" -F '#{pane_pid}' | head -n 1)"
echo "Training tmux session: $TRAIN_SESSION"
echo "Training pane PID: $train_pid"
echo "Controller log: $CONTROLLER_LOG"
echo "Monitor: tmux attach -t $TRAIN_SESSION"

trainer_raylet_pid=""
for _ in $(seq 1 300); do
  trainer_raylet_pid="$(find_raylet_for_tmp_root /userdata/chenkq/ray/t)"
  if [[ "$trainer_raylet_pid" =~ ^[0-9]+$ ]]; then
    break
  fi
  if ! tmux has-session -t "$TRAIN_SESSION" 2>/dev/null; then
    break
  fi
  sleep 1
done
if [[ ! "$trainer_raylet_pid" =~ ^[0-9]+$ ]] \
  || ! verify_raylet_limits Trainer "$trainer_raylet_pid" 8 68719476736; then
  echo "Stopping both jobs because the trainer Ray limits were not verified." >&2
  tmux kill-session -t "$TRAIN_SESSION" 2>/dev/null || true
  tmux kill-session -t "$SERVER_SESSION" 2>/dev/null || true
  exit 1
fi
