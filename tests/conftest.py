"""Shared pytest configuration ensuring repo root and `offline_guard` fixture are available."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from harness.offline_guard import offline_guard  # noqa: F401
