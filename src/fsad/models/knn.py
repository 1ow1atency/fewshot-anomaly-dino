"""Exact k-nearest-neighbour search in PyTorch (ADR-001).

ADR-001 replaced faiss with a PyTorch search and set three obligations, each met
here:

1. **Exact.** Every query is compared against every memory-bank vector. There is
   no index, no quantisation, no approximation.
2. **Chunked.** Queries *and* the memory bank are processed in blocks, so peak
   memory is ``query_chunk x bank_chunk`` distances regardless of how large
   either side is, on CPU and GPU alike.
3. **Tested against** ``sklearn.neighbors.NearestNeighbors`` (``tests/test_knn.py``).

Precision and ties
------------------
Selection is two-stage:

1. **Candidates**, in ``compute_dtype`` (float32 by default, for T4
   throughput), by the dot-product expansion ``|q|^2 + |b|^2 - 2 q.b`` that faiss
   and scikit-learn also use. Each query keeps its ``k + refine`` best
   candidates, merged across bank chunks.
2. **Exact ranking**, in float64. Each candidate's distance is recomputed
   directly from the vectors as ``sum((q - b)^2)``. Candidates are ordered by
   that distance, with **exact ties broken towards the lower memory-bank
   index**. The first ``k`` are returned.

Stage 2 is what makes ties deterministic. Float32 matrix products can give two
identical bank rows slightly different results depending on where they fall in
the block, so "first minimum" in stage 1 alone is not a reliable tie-break; this
was observed in development, not assumed. The returned neighbours equal a
float64 brute-force search with lowest-index tie-breaking unless more than
``refine`` other bank vectors lie within float32 rounding (relative ~1e-6) of
the k-th distance. Even then, only the identity of a near-tied neighbour can
differ, not its distance beyond that rounding, and the detector uses only
distances. ``compute_dtype=torch.float64`` tightens stage 1 too.

scikit-learn guarantees no order among tied neighbours (it returned ``[5, 10,
0]`` for three copies of one vector when probed), so the tests compare tied
results by distance and by the set of tied indices.
"""

from __future__ import annotations

from typing import Literal

import torch

__all__ = ["METRICS", "knn_search"]

Metric = Literal["euclidean", "sqeuclidean", "cosine"]
METRICS: tuple[str, ...] = ("euclidean", "sqeuclidean", "cosine")


def _normalise(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(x, p=2.0, dim=1)


def _block_sqdist(q: torch.Tensor, b: torch.Tensor, b_sq: torch.Tensor) -> torch.Tensor:
    """Squared Euclidean distances by the dot-product expansion, clamped at 0."""
    q_sq = (q * q).sum(dim=1, keepdim=True)
    d = q_sq + b_sq.unsqueeze(0) - 2.0 * (q @ b.T)
    return d.clamp_min_(0.0)


def knn_search(
    queries: torch.Tensor,
    bank: torch.Tensor,
    k: int = 1,
    *,
    metric: Metric,
    query_chunk: int = 2048,
    bank_chunk: int = 16384,
    compute_dtype: torch.dtype = torch.float32,
    refine: int = 8,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact k nearest neighbours of each query in ``bank``.

    Args:
        queries: ``(Q, D)``.
        bank: ``(M, D)`` memory bank.
        k: Neighbours per query, ``1 <= k <= M``.
        metric: ``"euclidean"``, ``"sqeuclidean"`` or ``"cosine"``
            (``1 - cosine similarity``, as scikit-learn defines it).
        query_chunk, bank_chunk: Block sizes; peak memory for the distance block
            is ``query_chunk * bank_chunk`` elements of ``compute_dtype``.
        compute_dtype: Dtype for candidate selection (stage 1). Ranking and the
            returned distances are float64 regardless (see module docstring).
        refine: Extra candidates per query carried into the exact float64
            ranking, as a margin against float32 rounding in stage 1.
        device: Where to compute. Defaults to the device of ``queries``.

    Returns:
        ``(distances, indices)``: ``(Q, k)`` float64 and ``(Q, k)`` int64, sorted
        by increasing distance, ties broken towards the lower bank index. Both
        are on ``device``.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    if queries.ndim != 2 or bank.ndim != 2:
        raise ValueError("queries and bank must be 2-D (n, dim)")
    if queries.shape[1] != bank.shape[1]:
        raise ValueError(f"dimension mismatch: queries {queries.shape[1]}, bank {bank.shape[1]}")
    n_bank = bank.shape[0]
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= n_bank:
        raise ValueError(f"k must be an int in [1, {n_bank}], got {k!r}")
    if isinstance(refine, bool) or not isinstance(refine, int) or refine < 0:
        raise ValueError(f"refine must be a non-negative int, got {refine!r}")
    if query_chunk < 1 or bank_chunk < 1:
        raise ValueError("chunk sizes must be positive")
    if compute_dtype not in (torch.float32, torch.float64):
        raise ValueError(f"compute_dtype must be float32 or float64, got {compute_dtype}")
    if not (torch.isfinite(queries).all() and torch.isfinite(bank).all()):
        raise ValueError("queries and bank must be finite")

    dev = torch.device(device) if device is not None else queries.device
    n_q = queries.shape[0]
    out_d = torch.empty((n_q, k), dtype=torch.float64, device=dev)
    out_i = torch.empty((n_q, k), dtype=torch.int64, device=dev)
    if n_q == 0:
        return out_d, out_i

    bank_c = bank.to(dev, compute_dtype)
    if metric == "cosine":
        bank_c = _normalise(bank_c)
    bank_sq = (bank_c * bank_c).sum(dim=1)

    n_cand = min(n_bank, k + refine)
    q64_all = queries.to(dev, torch.float64)
    b64 = bank.to(dev, torch.float64)
    if metric == "cosine":
        q64_all, b64 = _normalise(q64_all), _normalise(b64)

    for q0 in range(0, n_q, query_chunk):
        q = queries[q0:q0 + query_chunk].to(dev, compute_dtype)
        if metric == "cosine":
            q = _normalise(q)

        # Stage 1: candidate selection, chunked over the bank.
        cand_d: torch.Tensor | None = None
        cand_i: torch.Tensor | None = None
        for b0 in range(0, n_bank, bank_chunk):
            b = bank_c[b0:b0 + bank_chunk]
            d = _block_sqdist(q, b, bank_sq[b0:b0 + bank_chunk])
            c = min(n_cand, b.shape[0])
            vals, idx = torch.topk(d, c, dim=1, largest=False, sorted=False)
            idx = idx + b0
            if cand_d is None:
                cand_d, cand_i = vals, idx
            else:
                cat_d = torch.cat([cand_d, vals], dim=1)
                cat_i = torch.cat([cand_i, idx], dim=1)
                keep = torch.topk(cat_d, min(n_cand, cat_d.shape[1]), dim=1,
                                  largest=False, sorted=False).indices
                cand_d = torch.gather(cat_d, 1, keep)
                cand_i = torch.gather(cat_i, 1, keep)
        assert cand_i is not None

        # Stage 2: exact float64 distances, ordered by (distance, bank index).
        qi = q64_all[q0:q0 + query_chunk]
        sq = ((qi.unsqueeze(1) - b64[cand_i]) ** 2).sum(dim=2)     # (q, n_cand)
        by_index = torch.sort(cand_i, dim=1).indices
        sq = torch.gather(sq, 1, by_index)
        cand_i = torch.gather(cand_i, 1, by_index)
        order = torch.sort(sq, dim=1, stable=True).indices[:, :k]
        sq = torch.gather(sq, 1, order)
        rows = slice(q0, q0 + qi.shape[0])
        out_i[rows] = torch.gather(cand_i, 1, order)
        if metric == "euclidean":
            out_d[rows] = sq.sqrt()
        elif metric == "sqeuclidean":
            out_d[rows] = sq
        else:  # cosine distance: 1 - cos = |q^ - b^|^2 / 2 for unit vectors
            out_d[rows] = sq / 2.0

    return out_d, out_i
