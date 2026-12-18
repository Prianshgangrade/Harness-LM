"""Loopback-only local HTTP API (context/02 section 18).

This package module is stdlib-only: `import harness_lm.local_api` works without fastapi. `create_app` and `serve`
are lazy wrappers that import `harness_lm.local_api.app` (fastapi, starlette, uvicorn, anyio) when called.
"""

from __future__ import annotations

from typing import Any

from harness_lm.local_api.bind import port_available, validate_bind_host

__all__ = ["create_app", "port_available", "serve", "validate_bind_host"]


def create_app(*args: Any, **kwargs: Any) -> Any:
    """Lazy wrapper of `harness_lm.local_api.app.create_app` (needs the `api` extra)."""
    from harness_lm.local_api.app import create_app as _create_app

    return _create_app(*args, **kwargs)


def serve(*args: Any, **kwargs: Any) -> int:
    """Lazy wrapper of `harness_lm.local_api.app.serve` (needs the `api` extra)."""
    from harness_lm.local_api.app import serve as _serve

    return _serve(*args, **kwargs)
