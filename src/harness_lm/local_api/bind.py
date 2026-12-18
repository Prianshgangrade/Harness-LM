"""Bind-host validation and port preflight for the local API (stdlib only, context/02 section 18).

The API listens on loopback by default (decision D22): `validate_bind_host` refuses any non-loopback host unless the
caller explicitly allows it, in which case a warning is logged.
"""

from __future__ import annotations

import errno
import ipaddress
import logging
import socket

from harness_lm.errors import ConfigError

__all__ = ["is_loopback_bind_host", "port_available", "validate_bind_host"]

logger = logging.getLogger(__name__)

COMPONENT = "local_api"


def _normalize(host: str) -> str:
    host = (host or "").strip()
    if host.startswith("[") and host.endswith("]"):  # "[::1]"
        host = host[1:-1]
    return host


def is_loopback_bind_host(host: str) -> bool:
    """True for `localhost`, `127.0.0.0/8` and `::1`; False for anything else (including `0.0.0.0`, `::`, "")."""
    host = _normalize(host)
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate_bind_host(host: str, allow_non_loopback: bool = False) -> str:
    """Return the (normalised) host to bind. A non-loopback host raises `ConfigError` unless `allow_non_loopback`,
    in which case it is returned and a warning is logged."""
    normalized = _normalize(host)
    if not normalized:
        raise ConfigError("bind host must not be empty", component=COMPONENT, details={"host": host})
    if is_loopback_bind_host(normalized):
        return normalized
    if not allow_non_loopback:
        raise ConfigError(
            f"refusing to bind non-loopback host {normalized!r}; the local API listens on 127.0.0.1 by default "
            "(pass --allow-non-loopback to expose it on the network)",
            component=COMPONENT,
            details={"host": normalized},
        )
    logger.warning(
        "Binding the local API to non-loopback host %r: it is reachable from the network and has no authentication.",
        normalized,
    )
    return normalized


def port_available(host: str, port: int) -> bool:
    """True when a TCP listener could bind `(host, port)` right now (no SO_REUSEADDR, so a port in use on Windows
    or Linux reports False). Unresolvable hosts / permission errors also report False."""
    host = _normalize(host)
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)  # Windows: refuse sharing a bound port
            if exclusive is not None:
                sock.setsockopt(socket.SOL_SOCKET, exclusive, 1)
            sock.bind((host, int(port)))
    except OSError as exc:
        if exc.errno not in (errno.EADDRINUSE, errno.EACCES, getattr(errno, "WSAEADDRINUSE", None)):
            logger.debug("port preflight for %s:%s failed: %s", host, port, exc)
        return False
    return True
