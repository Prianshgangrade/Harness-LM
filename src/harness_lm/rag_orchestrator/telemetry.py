"""Process memory and per-orchestrator request metrics (context/02 section 17, context/04 section 11).

`memory_usage_mb()` reports the current and the peak resident set size of THIS process (MB = 10^6 bytes): the peak
is `memory_info().peak_wset` on Windows and `resource.getrusage(RUSAGE_SELF).ru_maxrss` elsewhere (KiB on Linux,
bytes on macOS). psutil is imported lazily (layer rule: L5 may use psutil, but `import harness_lm` must not need it).

`QueryMetrics` aggregates request counters and warm-query latencies for `RagOrchestrator.metrics()`; it is
thread-safe and keeps a bounded window of the most recent samples.
"""

from __future__ import annotations

import sys
import threading
from collections import deque
from typing import Any

from harness_lm.evaluation import latency_summary

__all__ = ["MAX_SAMPLES", "QueryMetrics", "memory_usage_mb"]

MAX_SAMPLES = 10_000  # most recent warm samples kept per series
_MB = 1_000_000.0


def _peak_bytes_from_rusage() -> float:
    try:
        import resource  # POSIX only
    except ImportError:  # pragma: no cover - Windows without psutil
        return 0.0
    maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return maxrss if sys.platform == "darwin" else maxrss * 1024.0  # macOS: bytes; Linux: KiB


def memory_usage_mb() -> tuple[float, float]:
    """`(current RSS, peak RSS)` of this process in MB (10^6 bytes); peak is never below current."""
    rss = 0.0
    peak = 0.0
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil is a core dependency
        psutil = None  # type: ignore[assignment]
    if psutil is not None:
        info = psutil.Process().memory_info()
        rss = float(info.rss)
        if sys.platform == "win32":
            peak = float(getattr(info, "peak_wset", 0.0) or 0.0)
    if sys.platform != "win32":
        peak = _peak_bytes_from_rusage()
    if rss <= 0.0:  # no psutil: the peak is the best available figure
        rss = peak
    peak = max(peak, rss)
    return rss / _MB, peak / _MB


class QueryMetrics:
    """Thread-safe counters + warm latency samples of one orchestrator."""

    def __init__(self, max_samples: int = MAX_SAMPLES) -> None:
        self._lock = threading.Lock()
        self.requests_total = 0
        self.queries_total = 0
        self.retrievals_total = 0
        self.abstentions_total = 0
        self.errors_total = 0
        self._warm_query_ms: deque[float] = deque(maxlen=max_samples)
        self._ttft_ms: deque[float] = deque(maxlen=max_samples)
        self._tokens_per_s: deque[float] = deque(maxlen=max_samples)
        self.cold_start_ms: dict[str, float] = {}

    def request(self, kind: str) -> None:
        """Count one incoming request; `kind` is "query" or "retrieve"."""
        with self._lock:
            self.requests_total += 1
            if kind == "query":
                self.queries_total += 1
            elif kind == "retrieve":
                self.retrievals_total += 1
            else:
                raise ValueError(f"unknown request kind {kind!r}")

    def error(self) -> None:
        with self._lock:
            self.errors_total += 1

    def query_done(
        self,
        *,
        cold: bool,
        index: str,
        total_ms: float,
        abstained: bool,
        ttft_ms: float | None,
        tokens_per_s: float | None,
    ) -> None:
        """Record a completed query. Cold queries (first on an index) go to `cold_start_ms["query:<index>"]`;
        only warm queries enter the latency summaries; abstained queries have no TTFT / tokens per second."""
        with self._lock:
            if abstained:
                self.abstentions_total += 1
            if cold:
                self.cold_start_ms.setdefault(f"query:{index}", float(total_ms))
                return
            self._warm_query_ms.append(float(total_ms))
            if not abstained and ttft_ms is not None:
                self._ttft_ms.append(float(ttft_ms))
            if not abstained and tokens_per_s is not None and tokens_per_s > 0.0:
                self._tokens_per_s.append(float(tokens_per_s))

    def snapshot(self) -> dict[str, Any]:
        """Counters and `evaluation.latency_summary` of the warm samples (MetricsResponse fields)."""
        with self._lock:
            return {
                "requests_total": self.requests_total,
                "queries_total": self.queries_total,
                "retrievals_total": self.retrievals_total,
                "abstentions_total": self.abstentions_total,
                "errors_total": self.errors_total,
                "warm_query_ms": latency_summary(list(self._warm_query_ms)),
                "ttft_ms": latency_summary(list(self._ttft_ms)),
                "tokens_per_s": latency_summary(list(self._tokens_per_s)),
                "cold_start_ms": dict(self.cold_start_ms),
            }
