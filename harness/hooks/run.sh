#!/usr/bin/env sh
# Run harness/hooks/dispatch.py with the best available interpreter (used by the .claude/settings.json hooks).
# Order: project venv (Linux/macOS, then Windows layout) -> python3 -> python. A python3 that cannot run
# (e.g. the Windows Store stub) is skipped. dispatch.py itself is stdlib-only (Python 3.9+).
D="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
for P in "$D/.venv/bin/python" "$D/.venv/Scripts/python.exe"; do
  if [ -x "$P" ]; then exec "$P" "$D/harness/hooks/dispatch.py" "$@"; fi
done
for P in python3 python; do
  if command -v "$P" >/dev/null 2>&1 && "$P" -c "" >/dev/null 2>&1; then
    exec "$P" "$D/harness/hooks/dispatch.py" "$@"
  fi
done
echo "harness hook: no working Python interpreter found (create .venv or install python3)" >&2
exit 1
