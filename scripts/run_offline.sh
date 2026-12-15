#!/usr/bin/env bash
set -euo pipefail

# Launch HARNESS-LM 100% air-gapped: local-api (127.0.0.1:8000) + Streamlit dashboard (127.0.0.1:8501)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

API_HOST="${HARNESS_LM_API_HOST:-127.0.0.1}"
API_PORT="${HARNESS_LM_API_PORT:-8000}"
UI_PORT="${HARNESS_LM_UI_PORT:-8501}"
TIMEOUT_SEC="${HARNESS_LM_STARTUP_TIMEOUT:-120}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
export HARNESS_LM_API_URL="http://${API_HOST}:${API_PORT}"

mkdir -p "${REPO_ROOT}/outputs"
API_LOG="${REPO_ROOT}/outputs/local_api.log"
API_PID=""

cleanup() {
  if [[ -n "${API_PID}" ]] && kill -0 "${API_PID}" 2>/dev/null; then
    echo "[HARNESS-LM] Stopping local-api (PID=${API_PID})..."
    kill "${API_PID}" 2>/dev/null || true
    wait "${API_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "[HARNESS-LM] Starting local-api at http://${API_HOST}:${API_PORT} (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1)..."
"${PYTHON_BIN}" -m harness_lm.api --host "${API_HOST}" --port "${API_PORT}" >"${API_LOG}" 2>&1 &
API_PID="$!"

HEALTH_URL="http://${API_HOST}:${API_PORT}/health"
DEADLINE=$((SECONDS + TIMEOUT_SEC))
HEALTHY=0
while (( SECONDS < DEADLINE )); do
  if ! kill -0 "${API_PID}" 2>/dev/null; then
    echo "[HARNESS-LM] local-api terminated unexpectedly. Tail of ${API_LOG}:" >&2
    tail -n 30 "${API_LOG}" >&2 || true
    exit 1
  fi
  if "${PYTHON_BIN}" -c "import urllib.request; r = urllib.request.urlopen('${HEALTH_URL}', timeout=2); exit(0 if r.status == 200 else 1)" 2>/dev/null; then
    HEALTHY=1
    break
  fi
  sleep 0.5
done

if (( HEALTHY != 1 )); then
  echo "[HARNESS-LM] Timed out waiting ${TIMEOUT_SEC}s for ${HEALTH_URL}." >&2
  exit 1
fi

echo "[HARNESS-LM] local-api is healthy (200 OK). Starting Streamlit on http://127.0.0.1:${UI_PORT}..."
exec "${PYTHON_BIN}" -m streamlit run "${REPO_ROOT}/app.py" \
  --server.address 127.0.0.1 \
  --server.port "${UI_PORT}" \
  --server.headless true \
  --browser.gatherUsageStats false
