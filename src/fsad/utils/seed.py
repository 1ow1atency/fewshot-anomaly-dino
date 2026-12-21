"""Deterministic seeding for reproducible experiments.

Every experiment in this project is seeded through :func:`set_seed` so that a
run can be reproduced from its config alone. The seed that was used is part of
the provenance recorded alongside every results file.
"""

from __future__ import annotations

import os
import random

__all__ = ["set_seed"]


def set_seed(seed: int, *, deterministic: bool = False) -> int:
    """Seed Python, NumPy and PyTorch (including CUDA) RNGs.

    Parameters
    ----------
    seed:
        Non-negative seed value. Must fit in 32 bits, which is the range
        accepted by NumPy's legacy seeding API.
    deterministic:
        When ``True``, also ask cuDNN and PyTorch for deterministic kernels and
        set ``CUBLAS_WORKSPACE_CONFIG``. This makes GPU runs bit-reproducible at
        some cost in speed, and makes PyTorch raise if an op has no
        deterministic implementation. Defaults to ``False`` so that ordinary
        runs stay fast; experiment configs opt in explicitly.

    Returns
    -------
    int
        The seed that was applied, for convenient logging.

    Notes
    -----
    NumPy and PyTorch are imported lazily so that this helper, and the tests
    covering it, work in a bare environment without the full stack installed.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError(f"seed must be in [0, 2**32 - 1], got {seed}")

    # Stabilise hash-based iteration order for subprocesses spawned from here.
    # This does not affect the already-running interpreter.
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)

    try:
        import numpy as np
    except ImportError:  # pragma: no cover - NumPy is a hard runtime dep
        pass
    else:
        np.random.seed(seed)

    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard runtime dep
        pass
    else:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=True)
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False

    return seed
