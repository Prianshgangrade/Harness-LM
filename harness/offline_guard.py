"""Air-gapped runtime guard and pytest/unittest helper for HARNESS-LM.

Blocks all non-localhost outbound socket connections and DNS resolution while
enforcing Hugging Face offline and telemetry-disabled environment variables.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional, Tuple


class OfflineViolationError(RuntimeError):
    """Raised immediately when code attempts an outbound non-localhost network call."""


OFFLINE_ENV_DEFAULTS: Dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
}

_ORIGINAL_CONNECT = socket.socket.connect
_ORIGINAL_CONNECT_EX = socket.socket.connect_ex
_ORIGINAL_CREATE_CONNECTION = socket.create_connection
_ORIGINAL_GETADDRINFO = socket.getaddrinfo
_GUARD_ACTIVE = False
_PREVIOUS_ENV: Dict[str, Optional[str]] = {}


def _is_loopback_host(host: Any) -> bool:
    if host is None or isinstance(host, bytes):
        if isinstance(host, bytes):
            try:
                host = host.decode("ascii", errors="ignore")
            except Exception:
                return False
        else:
            return True

    if not isinstance(host, str):
        return False

    cleaned = host.strip().lower().strip("[]")
    if cleaned in ("", "localhost", "localhost.localdomain"):
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _extract_host_port(address: Any) -> Tuple[Any, Any]:
    if isinstance(address, tuple) and len(address) >= 2:
        return address[0], address[1]
    if isinstance(address, (str, bytes)):
        # AF_UNIX filesystem/abstract socket path
        return "localhost", None
    return address, None


def _guard_address(address: Any, operation: str) -> None:
    host, port = _extract_host_port(address)
    if not _is_loopback_host(host):
        raise OfflineViolationError(
            f"Air-gapped guard blocked outbound {operation} to non-localhost target '{host}:{port}'."
        )


def _guarded_connect(self: socket.socket, address: Any) -> Any:
    if self.family in (getattr(socket, "AF_INET", 2), getattr(socket, "AF_INET6", 23)):
        _guard_address(address, "socket.connect")
    return _ORIGINAL_CONNECT(self, address)


def _guarded_connect_ex(self: socket.socket, address: Any) -> Any:
    if self.family in (getattr(socket, "AF_INET", 2), getattr(socket, "AF_INET6", 23)):
        _guard_address(address, "socket.connect_ex")
    return _ORIGINAL_CONNECT_EX(self, address)


def _guarded_create_connection(
    address: Tuple[Any, int],
    timeout: Any = socket._GLOBAL_DEFAULT_TIMEOUT,
    source_address: Any = None,
    **kwargs: Any,
) -> socket.socket:
    _guard_address(address, "socket.create_connection")
    return _ORIGINAL_CREATE_CONNECTION(address, timeout=timeout, source_address=source_address, **kwargs)


def _guarded_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
    if not _is_loopback_host(host):
        raise OfflineViolationError(
            f"Air-gapped guard blocked external DNS lookup via getaddrinfo for '{host}:{port}'."
        )
    return _ORIGINAL_GETADDRINFO(host, port, *args, **kwargs)


def enforce_offline_env() -> None:
    """Set strict Hugging Face and telemetry offline environment variables."""
    for key, value in OFFLINE_ENV_DEFAULTS.items():
        os.environ[key] = value


def enable_offline_guard() -> None:
    """Activate strict air-gapped env vars and block non-localhost network sockets."""
    global _GUARD_ACTIVE
    if _GUARD_ACTIVE:
        enforce_offline_env()
        return

    for key in OFFLINE_ENV_DEFAULTS:
        _PREVIOUS_ENV[key] = os.environ.get(key)
    enforce_offline_env()

    socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign]
    socket.create_connection = _guarded_create_connection
    socket.getaddrinfo = _guarded_getaddrinfo
    _GUARD_ACTIVE = True


def disable_offline_guard() -> None:
    """Restore original socket functions and previous environment values."""
    global _GUARD_ACTIVE
    if not _GUARD_ACTIVE:
        return

    socket.socket.connect = _ORIGINAL_CONNECT  # type: ignore[method-assign]
    socket.socket.connect_ex = _ORIGINAL_CONNECT_EX  # type: ignore[method-assign]
    socket.create_connection = _ORIGINAL_CREATE_CONNECTION
    socket.getaddrinfo = _ORIGINAL_GETADDRINFO

    for key, prev in _PREVIOUS_ENV.items():
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev
    _PREVIOUS_ENV.clear()
    _GUARD_ACTIVE = False


def is_offline_guard_active() -> bool:
    """Return True while the socket & offline env guard is active."""
    return _GUARD_ACTIVE


@contextmanager
def offline_guard_context() -> Iterator[None]:
    """Context manager guaranteeing air-gapped execution for its block."""
    already_active = _GUARD_ACTIVE
    enable_offline_guard()
    try:
        yield
    finally:
        if not already_active:
            disable_offline_guard()


try:
    import pytest  # type: ignore[import-not-found]
except ImportError:
    pytest = None


if pytest is not None:

    @pytest.fixture
    def offline_guard() -> Iterator[None]:
        """Pytest fixture enforcing air-gapped env vars and blocking outbound sockets."""
        with offline_guard_context():
            yield

else:

    def offline_guard() -> Iterator[None]:
        """Context-manager fallback when pytest is not installed."""
        return offline_guard_context()
