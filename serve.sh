#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${CONFIG_FILE:-${SCRIPT_DIR}/config/serve.env}"
if [[ -f "${CONFIG_FILE}" ]]; then
    # shellcheck disable=SC1090
    source "${CONFIG_FILE}"
fi

TITANVERSE_DIR="${TITANVERSE_DIR:-${SCRIPT_DIR}}"
BIN_PATH="${BIN_PATH:-${TITANVERSE_DIR}/build/titanverse}"
LOG_FILE="${LOG_FILE:-${TITANVERSE_DIR}/server.log}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-nemochonk}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MAX_CONTEXT="${MAX_CONTEXT:-1048576}"
MTP_DEPTH="${MTP_DEPTH:-2}"
TRUNK_QUANT="${TRUNK_QUANT:-nvfp4}"
HEAD_QUANT="${HEAD_QUANT:-fp8}"
MTP_HEAD_QUANT="${MTP_HEAD_QUANT:-nvfp4}"
ENABLE_VISION="${ENABLE_VISION:-1}"

build_args() {
    ARGS=(
        serve
        --max-context "${MAX_CONTEXT}"
        --mtp "${MTP_DEPTH}"
        --trunk "${TRUNK_QUANT}"
        --head "${HEAD_QUANT}"
        --mtp-head "${MTP_HEAD_QUANT}"
        --host "${HOST}"
        --port "${PORT}"
        --model-name "${SERVED_MODEL_NAME}"
    )
    if [[ -n "${MODEL_DIR:-}" ]]; then
        ARGS+=(--model-dir "${MODEL_DIR}")
    fi
    if [[ "${ENABLE_VISION}" == "1" ]]; then
        ARGS+=(--vision)
    fi
}

cmd_stop() {
    if pgrep -x titanverse >/dev/null 2>&1; then
        pkill -x titanverse || true
        for _ in $(seq 1 15); do
            if ! pgrep -x titanverse >/dev/null 2>&1; then break; fi
            sleep 0.5
        done
        echo "[titanverse] stopped"
    else
        echo "[titanverse] not running"
    fi
}

cmd_start() {
    if [[ ! -x "${BIN_PATH}" ]]; then
        echo "[titanverse] binary not found at ${BIN_PATH}; run: $0 rebuild" >&2
        exit 1
    fi
    cmd_stop
    build_args
    echo "[titanverse] launching: ${BIN_PATH} ${ARGS[*]}"
    setsid nohup "${BIN_PATH}" "${ARGS[@]}" </dev/null > "${LOG_FILE}" 2>&1 &
    disown
    for i in $(seq 1 90); do
        if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
            echo "[titanverse] ready in ${i}s (PID $(pgrep -x titanverse | head -n1)) -> http://127.0.0.1:${PORT}/v1"
            tail -n 6 "${LOG_FILE}"
            return 0
        fi
        if ! pgrep -x titanverse >/dev/null 2>&1; then
            echo "[titanverse] process exited early; last log lines:" >&2
            tail -n 30 "${LOG_FILE}" >&2
            return 1
        fi
        sleep 1
    done
    echo "[titanverse] timed out waiting for :${PORT}" >&2
    tail -n 30 "${LOG_FILE}" >&2
    return 1
}

cmd_status() {
    if pgrep -ax titanverse; then
        curl -sf "http://127.0.0.1:${PORT}/health" && echo ""
        curl -sf "http://127.0.0.1:${PORT}/v1/models" && echo ""
        free -h
    else
        echo "[titanverse] not running"
        return 1
    fi
}

cmd_rebuild() {
    export PATH="/usr/local/cuda/bin:${PATH}"
    cmake --build "${TITANVERSE_DIR}/build" -j
    "${TITANVERSE_DIR}/build/test_kernels"
}

case "${1:-start}" in
    start|restart) cmd_start ;;
    stop)          cmd_stop ;;
    status)        cmd_status ;;
    rebuild)       cmd_rebuild ;;
    logs)          tail -n 50 -f "${LOG_FILE}" ;;
    *)
        echo "Usage: $0 {start|restart|stop|status|rebuild|logs}" >&2
        exit 2
        ;;
esac
