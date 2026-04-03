#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/mnt/workspace"
WORKER_SCRIPT="$ROOT_DIR/gpu_keepalive.py"
STATE_DIR="$ROOT_DIR/log/gpu_keepalive"
PID_FILE="$STATE_DIR/gpu_keepalive.pid"
LOG_FILE="$STATE_DIR/gpu_keepalive.log"
CMD_FILE="$STATE_DIR/gpu_keepalive.cmd"

DEFAULT_ARGS=(
  --min-util 35
  --max-util 50
  --report-interval 3
)

usage() {
  cat <<'EOF'
Usage:
  gpu_keepalive_service.sh start [extra gpu_keepalive.py args...]
  gpu_keepalive_service.sh stop
  gpu_keepalive_service.sh restart [extra gpu_keepalive.py args...]
  gpu_keepalive_service.sh status
  gpu_keepalive_service.sh logs

Examples:
  /mnt/workspace/gpu_keepalive_service.sh start
  /mnt/workspace/gpu_keepalive_service.sh start --min-util 35 --max-util 50
  /mnt/workspace/gpu_keepalive_service.sh status
  /mnt/workspace/gpu_keepalive_service.sh logs
  /mnt/workspace/gpu_keepalive_service.sh stop
EOF
}

ensure_paths() {
  mkdir -p "$STATE_DIR"
  if [[ ! -f "$WORKER_SCRIPT" ]]; then
    echo "worker script not found: $WORKER_SCRIPT" >&2
    exit 1
  fi
}

read_pid() {
  if [[ -f "$PID_FILE" ]]; then
    tr -d '[:space:]' < "$PID_FILE"
  fi
}

is_running() {
  local pid="${1:-}"
  [[ -n "$pid" ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1

  local cmdline
  cmdline="$(ps -p "$pid" -o args= 2>/dev/null || true)"
  [[ "$cmdline" == *"$WORKER_SCRIPT"* ]]
}

cleanup_stale_pid() {
  local pid
  pid="$(read_pid)"
  if [[ -n "$pid" ]] && ! is_running "$pid"; then
    rm -f "$PID_FILE"
  fi
}

start_service() {
  ensure_paths
  cleanup_stale_pid

  local pid
  pid="$(read_pid)"
  if is_running "$pid"; then
    echo "gpu keepalive is already running. pid=$pid"
    echo "log: $LOG_FILE"
    return 0
  fi

  local cmd=(
    python3 -u "$WORKER_SCRIPT"
    "${DEFAULT_ARGS[@]}"
    "$@"
  )

  printf '[%s] starting: %q' "$(date '+%F %T')" "${cmd[0]}" >>"$LOG_FILE"
  local idx
  for ((idx = 1; idx < ${#cmd[@]}; idx += 1)); do
    printf ' %q' "${cmd[$idx]}" >>"$LOG_FILE"
  done
  printf '\n' >>"$LOG_FILE"

  printf '%q' "${cmd[0]}" >"$CMD_FILE"
  for ((idx = 1; idx < ${#cmd[@]}; idx += 1)); do
    printf ' %q' "${cmd[$idx]}" >>"$CMD_FILE"
  done
  printf '\n' >>"$CMD_FILE"

  setsid "${cmd[@]}" </dev/null >>"$LOG_FILE" 2>&1 &
  local new_pid=$!
  echo "$new_pid" > "$PID_FILE"
  sleep 1

  if is_running "$new_pid"; then
    echo "gpu keepalive started. pid=$new_pid"
    echo "log: $LOG_FILE"
  else
    echo "gpu keepalive failed to start. recent logs:" >&2
    tail -n 50 "$LOG_FILE" >&2 || true
    rm -f "$PID_FILE"
    rm -f "$CMD_FILE"
    exit 1
  fi
}

stop_service() {
  cleanup_stale_pid

  local pid
  pid="$(read_pid)"
  if [[ -z "$pid" ]]; then
    echo "gpu keepalive is not running."
    return 0
  fi

  echo "stopping gpu keepalive. pid=$pid"
  kill -TERM "$pid" 2>/dev/null || true

  local waited=0
  while is_running "$pid"; do
    if (( waited >= 20 )); then
      echo "process still running after 20 seconds, sending SIGKILL."
      kill -KILL "$pid" 2>/dev/null || true
      sleep 1
      break
    fi
    sleep 1
    ((waited += 1))
  done

  if is_running "$pid"; then
    echo "failed to stop gpu keepalive. pid=$pid" >&2
    exit 1
  fi

  rm -f "$PID_FILE"
  rm -f "$CMD_FILE"
  echo "gpu keepalive stopped."
}

status_service() {
  ensure_paths
  cleanup_stale_pid

  local pid
  pid="$(read_pid)"
  if is_running "$pid"; then
    echo "gpu keepalive is running. pid=$pid"
    echo "log: $LOG_FILE"
    if [[ -f "$CMD_FILE" ]]; then
      echo "cmd: $(cat "$CMD_FILE")"
    fi
    tail -n 5 "$LOG_FILE" 2>/dev/null || true
    return 0
  fi

  echo "gpu keepalive is not running."
  echo "log: $LOG_FILE"
  rm -f "$CMD_FILE"
}

logs_service() {
  ensure_paths
  touch "$LOG_FILE"
  tail -n 50 -f "$LOG_FILE"
}

restart_service() {
  stop_service || true
  start_service "$@"
}

main() {
  local action="${1:-}"
  case "$action" in
    start)
      shift
      start_service "$@"
      ;;
    stop)
      shift
      stop_service "$@"
      ;;
    restart)
      shift
      restart_service "$@"
      ;;
    status)
      shift
      status_service "$@"
      ;;
    logs)
      shift
      logs_service "$@"
      ;;
    ""|-h|--help|help)
      usage
      ;;
    *)
      echo "unknown action: $action" >&2
      usage >&2
      exit 1
      ;;
  esac
}

main "$@"
