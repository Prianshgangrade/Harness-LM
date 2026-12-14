#!/usr/bin/env bash
# Quality gate: ruff lint + format check + pytest per area, plus harness integrity checks.
#
#   bash harness/quality_gate.sh [TARGET] [--quick] [--hardware]
#
#   TARGET      all (default) | harness | <area key from harness/hooks/dispatch.py AREAS>
#   --quick     CPU-only, offline: pytest -m "not network and not model and not gpu" (used by the Stop hook)
#   (default)   pytest -m "not model and not gpu"  (may download small HF models: cross-encoder, tiny test models)
#   --hardware  everything, including `model` (Phi-2 GGUF + llama-cpp-python) and `gpu` (CUDA training) tests.
#               Run this on the GPU machine.
#
# Exit code: 0 = everything PASS/SKIP, 1 = at least one FAIL.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 2

TARGET="all"; MARKS="not model and not gpu"
for a in "$@"; do
  case "$a" in
    --quick) MARKS="not network and not model and not gpu" ;;
    --hardware) MARKS="" ;;
    -h|--help) sed -n '2,13p' "${BASH_SOURCE[0]}"; exit 0 ;;
    -*) echo "unknown option $a"; exit 2 ;;
    *) TARGET="$a" ;;
  esac
done

if   [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
elif [ -x .venv/bin/python ];         then PY=.venv/bin/python
else PY="$(command -v python || command -v python3 || echo python)"; fi

FAILS=0; SUMMARY=""
record() { SUMMARY="${SUMMARY}$(printf '%-5s %-26s %s' "$1" "$2" "${3:-}")"$'\n'; [ "$1" = "FAIL" ] && FAILS=$((FAILS + 1)); return 0; }

step() { # name cmd...
  local name="$1"; shift; local out; out="$(mktemp)"
  if "$@" >"$out" 2>&1; then record PASS "$name"; else record FAIL "$name" "(exit $?)"; tail -n 40 "$out" | sed 's/^/      /'; fi
  rm -f "$out"
}

harness_checks() {
  step "harness:check-features"   "$PY" harness/hooks/dispatch.py check-features
  step "harness:check-boundaries" "$PY" harness/hooks/dispatch.py check-boundaries
}

area_checks() { # key
  local key="$1" prefix paths
  prefix="$("$PY" harness/hooks/dispatch.py area-prefix "$key")" || { record FAIL "$key" "(unknown area)"; return; }
  paths="$("$PY" harness/hooks/dispatch.py area-paths "$key")"
  if [ -n "$paths" ]; then
    if "$PY" -m ruff --version >/dev/null 2>&1; then
      # shellcheck disable=SC2086
      step "$key:ruff-check"  "$PY" -m ruff check $paths
      # shellcheck disable=SC2086
      step "$key:ruff-format" "$PY" -m ruff format --check $paths
    else
      record SKIP "$key:ruff" "(ruff not installed in venv)"
    fi
  fi
  local marks=(); [ -n "$MARKS" ] && marks=(-m "$MARKS")
  local out; out="$(mktemp)"
  "$PY" -m pytest tests -q -k "${prefix}_" "${marks[@]}" >"$out" 2>&1; local rc=$?
  if   [ $rc -eq 0 ]; then record PASS "$key:pytest"
  elif [ $rc -eq 5 ]; then record SKIP "$key:pytest" "(no tests selected)"
  else record FAIL "$key:pytest" "(exit $rc)"; tail -n 40 "$out" | sed 's/^/      /'; fi
  rm -f "$out"
}

case "$TARGET" in
  harness) harness_checks ;;
  all)
    harness_checks
    for k in $("$PY" harness/hooks/dispatch.py area-prefix all); do area_checks "$k"; done ;;
  *) harness_checks; area_checks "$TARGET" ;;
esac

echo "---- quality gate: target=$TARGET marks=\"${MARKS:-<all>}\" ----"
printf '%s' "$SUMMARY"
[ "$FAILS" -eq 0 ] && echo "RESULT: PASS" || echo "RESULT: FAIL ($FAILS)"
[ "$FAILS" -eq 0 ]
