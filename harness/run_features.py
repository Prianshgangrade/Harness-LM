#!/usr/bin/env python3
"""Run the `test_cmd` of every feature in harness/features.json and print a PASS/FAIL table.

    python harness/run_features.py                       # every feature except the gpu/local-model areas
    python harness/run_features.py --all                 # everything, including Phi-2 (model) and CUDA (gpu)
    python harness/run_features.py retrieval CLI-003     # selected areas and/or feature ids
    python harness/run_features.py --list                # show ids, areas and commands only

Read-only: it never edits features.json (flipping `passes` stays a deliberate, reviewed step). `python` in a
test_cmd is replaced by the interpreter running this script, so run it with the project venv's python.
Exit code: 0 if every selected feature passed, 1 otherwise. Stdlib only (Python 3.9+).
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARDWARE_AREAS = ("local-model", "gpu")


def load_features() -> list:
    return json.loads((ROOT / "harness" / "features.json").read_text(encoding="utf-8"))["features"]


def select(features: list, targets: list, include_hardware: bool) -> list:
    if targets:
        wanted = set(targets)
        return [f for f in features if f["id"] in wanted or f["area"] in wanted]
    if include_hardware:
        return list(features)
    return [f for f in features if f["area"] not in HARDWARE_AREAS]


def run_one(feature: dict, timeout: int) -> tuple:
    cmd = shlex.split(feature["test_cmd"])
    if cmd and cmd[0] in ("python", "python3"):
        cmd[0] = sys.executable
    start = time.time()
    try:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout
        )
        code, output = proc.returncode, (proc.stdout + proc.stderr).strip()
    except subprocess.TimeoutExpired:
        code, output = 124, "timed out after %ds" % timeout
    lines = output.splitlines()
    return code, time.time() - start, (lines[-1] if lines else ""), output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("targets", nargs="*", help="feature ids (e.g. RET-002) and/or area keys (e.g. retrieval)")
    parser.add_argument("--all", action="store_true", help="include the local-model (Phi-2) and gpu areas")
    parser.add_argument("--list", action="store_true", help="list the selected features without running them")
    parser.add_argument("--timeout", type=int, default=1800, help="per-feature timeout in seconds (default 1800)")
    parser.add_argument("-v", "--verbose", action="store_true", help="print the full output of failing features")
    args = parser.parse_args(argv)

    chosen = select(load_features(), args.targets, args.all)
    if not chosen:
        print("No feature matches %s." % (args.targets or "the selection"))
        return 1
    if args.list:
        for f in chosen:
            print("%-8s %-12s %s" % (f["id"], f["area"], f["test_cmd"]))
        return 0

    failed = []
    for f in chosen:
        code, secs, tail, output = run_one(f, args.timeout)
        status = "PASS" if code == 0 else "FAIL"
        print("%s  %-8s %-12s %6.1fs  %s" % (status, f["id"], f["area"], secs, tail[:110]), flush=True)
        if code != 0:
            failed.append(f["id"])
            if args.verbose:
                print("\n".join("      " + ln for ln in output.splitlines()[-40:]))
    print("\n%d/%d passed" % (len(chosen) - len(failed), len(chosen)))
    if failed:
        print("Failed: " + " ".join(failed))
        print("Re-run one with:  python harness/run_features.py -v " + failed[0])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
