"""Test-aid re-export of the socket guard in `harness_lm.offline` (context/02 section 3, decision D23).

    from harness.offline_guard import offline_guard_context
    with offline_guard_context():
        ...  # any non-loopback connect / DNS lookup raises OfflineViolationError

The guard catches accidental network use from Python code in tests and smoke checks; it is NOT an air gap
(that is an OS firewall or a disconnected machine).
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    import harness_lm  # noqa: F401
except ImportError:  # package not installed: use the src layout of this checkout
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness_lm.errors import OfflineViolationError
from harness_lm.offline import disable_socket_guard as disable_offline_guard
from harness_lm.offline import enable_socket_guard as enable_offline_guard
from harness_lm.offline import socket_guard as offline_guard_context
from harness_lm.offline import socket_guard_active as is_offline_guard_active

__all__ = [
    "OfflineViolationError",
    "disable_offline_guard",
    "enable_offline_guard",
    "is_offline_guard_active",
    "offline_guard_context",
]
