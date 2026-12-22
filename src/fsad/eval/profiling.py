"""Latency and peak-memory measurement.

Covers the two system metrics in ``docs/research_plan.md`` §3.1: latency in
milliseconds per image (batch size 1, after warm-up, median of 100 runs) and
peak GPU memory via ``torch.cuda.max_memory_allocated``.

Everything here runs on a CPU-only machine. ``torch`` is imported lazily and
every CUDA call sits behind an availability check, so the project's CPU smoke
test exercises these paths without a GPU; GPU-only quantities come back as
``None`` rather than zero, so a missing measurement cannot be mistaken for a
measurement of zero.
"""

from __future__ import annotations

import statistics
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterator

__all__ = [
    "LatencyStats",
    "MemoryStats",
    "cuda_is_available",
    "measure_latency",
    "track_peak_memory",
    "profile_callable",
]


def _torch() -> Any | None:
    """Return the ``torch`` module, or ``None`` if it is not installed."""
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a declared dependency
        return None
    return torch


def cuda_is_available() -> bool:
    """True when torch is installed and reports a usable CUDA device."""
    torch = _torch()
    return bool(torch is not None and torch.cuda.is_available())


def _resolve_device(device: Any | None) -> tuple[bool, Any | None]:
    """Decide whether to use the CUDA code paths, and on which device.

    Returns ``(use_cuda, device)``. Passing an explicit CUDA device when no CUDA
    is available is an error rather than a silent downgrade: a run that was meant
    to be measured on a GPU should fail loudly instead of reporting CPU timings
    under a GPU label.
    """
    torch = _torch()
    if device is None:
        return cuda_is_available(), None
    if torch is None:
        raise RuntimeError(f"device={device!r} was requested but torch is not installed")
    dev = torch.device(device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"device={device!r} was requested but CUDA is not available; "
                "measurements would silently describe the CPU instead"
            )
        return True, dev
    return False, dev


@dataclass(frozen=True)
class LatencyStats:
    """Timing summary, all durations in milliseconds."""

    median_ms: float
    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    p95_ms: float
    repeats: int
    warmup: int
    synchronized: bool
    """Whether ``torch.cuda.synchronize()` bracketed each timed call."""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MemoryStats:
    """Peak memory summary. GPU fields are ``None`` on a CPU-only machine."""

    peak_gpu_bytes: int | None
    peak_gpu_reserved_bytes: int | None
    device: str | None

    @property
    def peak_gpu_mib(self) -> float | None:
        if self.peak_gpu_bytes is None:
            return None
        return self.peak_gpu_bytes / (1024 * 1024)

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["peak_gpu_mib"] = self.peak_gpu_mib
        return out


def measure_latency(
    fn: Callable[[], Any],
    *,
    warmup: int = 10,
    repeats: int = 100,
    device: Any | None = None,
) -> LatencyStats:
    """Time ``fn`` repeatedly and summarise the per-call duration.

    Args:
        fn: Zero-argument callable to time. Bind arguments with
            ``functools.partial`` or a lambda. Its return value is discarded.
        warmup: Calls made and **discarded** before timing starts. These absorb
            lazy CUDA context creation, cuDNN algorithm selection, memory-pool
            growth and any first-call import cost, which would otherwise land
            entirely in the first timed sample.
        repeats: Timed calls. The default of 100 matches the research plan.
        device: Optional device. ``None`` auto-detects CUDA. Naming a CUDA
            device when none is available raises rather than silently timing the
            CPU.

    Returns:
        A :class:`LatencyStats`. Prefer ``median_ms``: a timing distribution on a
        shared machine is right-skewed by scheduling noise, so the median is the
        more stable summary and is the figure the research plan reports.

    On CUDA, ``torch.cuda.synchronize()`` is called before starting the clock and
    again before stopping it. Without that second call the measurement would
    record only the time to *enqueue* the work, because CUDA kernels launch
    asynchronously — a classic way to report a GPU as far faster than it is.
    """
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    use_cuda, dev = _resolve_device(device)
    torch = _torch() if use_cuda else None

    def sync() -> None:
        if use_cuda and torch is not None:
            torch.cuda.synchronize(dev)

    for _ in range(warmup):
        fn()
    sync()

    samples: list[float] = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        fn()
        sync()
        samples.append((time.perf_counter() - start) * 1000.0)

    ordered = sorted(samples)
    # Nearest-rank p95, which needs no interpolation and is exact for n >= 20.
    p95_index = min(len(ordered) - 1, max(0, int(round(0.95 * len(ordered))) - 1))
    return LatencyStats(
        median_ms=statistics.median(samples),
        mean_ms=statistics.fmean(samples),
        std_ms=statistics.stdev(samples) if len(samples) > 1 else 0.0,
        min_ms=ordered[0],
        max_ms=ordered[-1],
        p95_ms=ordered[p95_index],
        repeats=repeats,
        warmup=warmup,
        synchronized=use_cuda,
    )


@contextmanager
def track_peak_memory(device: Any | None = None) -> Iterator[list[MemoryStats]]:
    """Context manager recording peak GPU memory over the enclosed block.

    Yields a single-element list which is populated on exit::

        with track_peak_memory() as peak:
            model(batch)
        print(peak[0].peak_gpu_mib)

    The list exists because a context manager cannot hand back a value that is
    only known once the block has finished. On a CPU-only machine the fields are
    ``None``, not ``0``.

    ``torch.cuda.reset_peak_memory_stats`` is called on entry, so the figure
    describes this block alone rather than the high-water mark of the whole
    process. That also means nesting these blocks is not meaningful: an inner
    block resets the counter the outer one relies on.
    """
    use_cuda, dev = _resolve_device(device)
    torch = _torch() if use_cuda else None
    out: list[MemoryStats] = []

    if use_cuda and torch is not None:
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    try:
        yield out
    finally:
        if use_cuda and torch is not None:
            torch.cuda.synchronize(dev)
            name = str(dev) if dev is not None else f"cuda:{torch.cuda.current_device()}"
            out.append(
                MemoryStats(
                    peak_gpu_bytes=int(torch.cuda.max_memory_allocated(dev)),
                    peak_gpu_reserved_bytes=int(torch.cuda.max_memory_reserved(dev)),
                    device=name,
                )
            )
        else:
            out.append(
                MemoryStats(
                    peak_gpu_bytes=None, peak_gpu_reserved_bytes=None, device=None
                )
            )


@dataclass(frozen=True)
class ProfileResult:
    """Latency and peak memory for one callable."""

    latency: LatencyStats
    memory: MemoryStats
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "latency": self.latency.as_dict(),
            "memory": self.memory.as_dict(),
            **self.extra,
        }


def profile_callable(
    fn: Callable[[], Any],
    *,
    warmup: int = 10,
    repeats: int = 100,
    device: Any | None = None,
) -> ProfileResult:
    """Measure latency and peak GPU memory for ``fn`` in one call.

    Peak memory is recorded over the timed runs only; the warm-up runs happen
    inside :func:`measure_latency`, after the counter is reset, so the figure
    includes the memory any lazy allocation claimed. That is deliberate — it is
    the high-water mark a real run would hit.
    """
    with track_peak_memory(device) as peak:
        latency = measure_latency(fn, warmup=warmup, repeats=repeats, device=device)
    return ProfileResult(latency=latency, memory=peak[0])
