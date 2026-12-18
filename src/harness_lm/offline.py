"""Offline runtime policy: Hugging Face offline environment + a loopback-only socket guard (context/02 section 3).

`apply_offline_env()` is called by every runtime entry point (CLI, app, API) before any Hugging Face / heavy import;
it sets the variables of `config.OFFLINE_ENV_DEFAULTS` with `setdefault` semantics (an explicit user value wins)
unless `HARNESS_LM_ALLOW_NETWORK=1`.

The socket guard (`enable_socket_guard`, `socket_guard`) patches the Python-level socket entry points so that any
attempt to reach a non-loopback host raises `OfflineViolationError`. It is a **test aid** that catches accidental
network use from Python code; it is not a security boundary (native code, pre-bound references such as
`from socket import getaddrinfo`, or subprocesses are not covered). A real air gap is an OS firewall or a
disconnected machine (decision D23).
"""

from __future__ import annotations

import ipaddress
import logging
import os
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from harness_lm.config import OFFLINE_ENV_DEFAULTS
from harness_lm.errors import OfflineViolationError

__all__ = [
    "apply_offline_env",
    "disable_socket_guard",
    "enable_socket_guard",
    "is_loopback_host",
    "maybe_enable_socket_guard",
    "offline_env_active",
    "socket_guard",
    "socket_guard_active",
]

logger = logging.getLogger(__name__)

ALLOW_NETWORK_ENV = "HARNESS_LM_ALLOW_NETWORK"
SOCKET_GUARD_ENV = "HARNESS_LM_SOCKET_GUARD"


# ------------------------------------------------------------------------------------------------ environment
def apply_offline_env(enabled: bool | None = None) -> dict[str, str]:
    """Set the HF offline/telemetry variables with `os.environ.setdefault` semantics; idempotent.

    `enabled=None` means "unless HARNESS_LM_ALLOW_NETWORK == '1'". Returns `{name: current value}` for every name
    of `OFFLINE_ENV_DEFAULTS` that is set after the call (unset names are omitted).
    """
    if enabled is None:
        enabled = os.environ.get(ALLOW_NETWORK_ENV) != "1"
    if enabled:
        for name, value in OFFLINE_ENV_DEFAULTS.items():
            os.environ.setdefault(name, value)
    return {name: os.environ[name] for name in OFFLINE_ENV_DEFAULTS if name in os.environ}


def offline_env_active() -> bool:
    """True when Hugging Face hub and transformers are in offline mode (HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE)."""
    return os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TRANSFORMERS_OFFLINE") == "1"


# ------------------------------------------------------------------------------------------------ host checks
_LOCAL_NAMES = {"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"}


def is_loopback_host(host: Any) -> bool:
    """True for loopback targets: 127.0.0.0/8, ::1 (also IPv4-mapped), 'localhost', None/'' (local resolution)."""
    if host is None:
        return True
    if isinstance(host, (bytes, bytearray)):
        host = bytes(host).decode("ascii", errors="replace")
    if not isinstance(host, str):
        return False
    name = host.strip().lower().strip("[]").split("%", 1)[0].rstrip(".")
    if name == "" or name in _LOCAL_NAMES:
        return True
    try:
        ip = ipaddress.ip_address(name)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped.is_loopback
    return ip.is_loopback


def _af_unix() -> int | None:
    return getattr(socket, "AF_UNIX", None)


def _check_address(sock: socket.socket | None, address: Any, operation: str) -> None:
    """Raise OfflineViolationError unless `address` is a loopback (or AF_UNIX) target."""
    if sock is not None and _af_unix() is not None and sock.family == _af_unix():
        return
    if isinstance(address, (str, bytes, bytearray, os.PathLike)) and (
        sock is None or (_af_unix() is not None and sock.family == _af_unix())
    ):
        return  # AF_UNIX filesystem / abstract socket path
    if isinstance(address, tuple) and address:
        host = address[0]
        port = address[1] if len(address) > 1 else None
    else:
        host, port = address, None
    if not is_loopback_host(host):
        raise OfflineViolationError(
            f"offline policy: {operation} to non-loopback target {host!r}:{port!r} blocked by the socket guard",
            component="offline",
            details={"operation": operation, "host": str(host), "port": port},
            recoverable=False,
        )


def _check_host(host: Any, operation: str) -> None:
    if not is_loopback_host(host):
        raise OfflineViolationError(
            f"offline policy: {operation} lookup of non-loopback host {host!r} blocked by the socket guard",
            component="offline",
            details={"operation": operation, "host": str(host)},
            recoverable=False,
        )


# ------------------------------------------------------------------------------------------------ socket guard
_LOCK = threading.RLock()
_ORIGINALS: dict[str, Any] = {}  # name -> original callable while the guard is active
_INHERITED: set[str] = set()  # socket.socket methods that were inherited (not in the class __dict__) before patching
_SOCKET_METHODS = ("connect", "connect_ex", "sendto", "sendmsg")
_MODULE_FUNCS = ("create_connection", "getaddrinfo", "gethostbyname", "gethostbyname_ex")


def _make_guarded(name: str, original: Any) -> Any:
    if name in ("connect", "connect_ex"):

        def guarded_connect(self: socket.socket, address: Any, *args: Any, **kwargs: Any) -> Any:
            _check_address(self, address, f"socket.{name}")
            return original(self, address, *args, **kwargs)

        guarded = guarded_connect
    elif name == "sendto":

        def guarded_sendto(self: socket.socket, data: Any, *args: Any) -> Any:
            # sendto(data, address) | sendto(data, flags, address)
            if args:
                _check_address(self, args[-1], "socket.sendto")
            return original(self, data, *args)

        guarded = guarded_sendto
    elif name == "sendmsg":

        def guarded_sendmsg(self: socket.socket, buffers: Any, *args: Any) -> Any:
            # sendmsg(buffers[, ancdata[, flags[, address]]]); without an address the socket is already connected
            if len(args) >= 3 and args[2] is not None:
                _check_address(self, args[2], "socket.sendmsg")
            return original(self, buffers, *args)

        guarded = guarded_sendmsg
    elif name == "create_connection":

        def guarded_create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
            _check_address(None, address, "socket.create_connection")
            return original(address, *args, **kwargs)

        guarded = guarded_create_connection
    elif name == "getaddrinfo":

        def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
            _check_host(host, "socket.getaddrinfo")
            return original(host, *args, **kwargs)

        guarded = guarded_getaddrinfo
    else:  # gethostbyname / gethostbyname_ex

        def guarded_lookup(hostname: Any) -> Any:
            _check_host(hostname, f"socket.{name}")
            return original(hostname)

        guarded = guarded_lookup
    guarded.__name__ = name
    guarded.__qualname__ = f"socket_guard.{name}"
    guarded.__doc__ = getattr(original, "__doc__", None)
    guarded.__wrapped__ = original  # type: ignore[attr-defined]
    return guarded


def enable_socket_guard() -> None:
    """Patch the socket entry points of decision D23; non-loopback targets raise OfflineViolationError. Idempotent."""
    with _LOCK:
        if _ORIGINALS:
            return
        for name in _SOCKET_METHODS:
            original = getattr(socket.socket, name, None)
            if original is None:  # e.g. sendmsg is missing on Windows
                continue
            _ORIGINALS[f"socket.{name}"] = original
            if name not in vars(socket.socket):
                _INHERITED.add(name)
            setattr(socket.socket, name, _make_guarded(name, original))
        for name in _MODULE_FUNCS:
            original = getattr(socket, name)
            _ORIGINALS[name] = original
            setattr(socket, name, _make_guarded(name, original))
        logger.debug("socket guard enabled (loopback only)")


def disable_socket_guard() -> None:
    """Restore the exact original callables; idempotent."""
    with _LOCK:
        for key, original in _ORIGINALS.items():
            if key.startswith("socket."):
                method = key.split(".", 1)[1]
                if method in _INHERITED:
                    delattr(socket.socket, method)  # back to the inherited _socket.socket method
                else:
                    setattr(socket.socket, method, original)
            else:
                setattr(socket, key, original)
        if _ORIGINALS:
            logger.debug("socket guard disabled")
        _ORIGINALS.clear()
        _INHERITED.clear()


def socket_guard_active() -> bool:
    return bool(_ORIGINALS)


@contextmanager
def socket_guard() -> Iterator[None]:
    """Guard the block; nests safely (only the outermost activation disables the guard on exit)."""
    with _LOCK:
        was_active = socket_guard_active()
        enable_socket_guard()
    try:
        yield
    finally:
        if not was_active:
            disable_socket_guard()


def maybe_enable_socket_guard(config_flag: bool = False) -> bool:
    """Enable the guard iff HARNESS_LM_SOCKET_GUARD == '1' or `config_flag`; return whether it is active."""
    if os.environ.get(SOCKET_GUARD_ENV) == "1" or config_flag:
        enable_socket_guard()
    return socket_guard_active()
