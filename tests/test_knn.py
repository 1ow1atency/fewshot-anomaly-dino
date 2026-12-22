"""Exact kNN search against scikit-learn's brute-force NearestNeighbors (ADR-001).

What "identical" means here, stated rather than papered over (ADR-001 asks for
this):

- **Indices: exact equality** on continuous random data, where ties have
  probability zero.
- **Distances: compared in float64.** Inputs are float32. scikit-learn receives
  the same values cast to float64; our returned distances are float64,
  recomputed from the selected pairs. Both then evaluate the same real numbers,
  so they agree to float64 rounding. The tolerance is ``DIST_RTOL = 1e-10``
  relative (plus ``DIST_ATOL = 1e-12``), many orders tighter than the ~1.5e-6
  that ADR-001 measured for a float32-vs-float32 comparison.
- **Ties:** scikit-learn makes no guarantee about the order of tied neighbours
  (probed: three copies of one vector came back as ``[5, 10, 0]``). Ours breaks
  them towards the lowest bank index. Tied results are compared by distance,
  and by the *set* of tied indices.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.neighbors import NearestNeighbors

from fsad.models.knn import METRICS, knn_search

# scikit-learn's float64 reference matmul emits spurious "divide by zero /
# overflow in matmul" RuntimeWarnings on macOS's Accelerate BLAS. Its values still
# agree with ours to DIST_RTOL, so they are not corrupted; the filter is scoped to
# that one module.
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning:sklearn.utils.extmath")

DIST_RTOL = 1e-10
DIST_ATOL = 1e-12


def _data(n_q, n_bank, dim, seed):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((n_q, dim)).astype(np.float32)
    b = rng.standard_normal((n_bank, dim)).astype(np.float32)
    return q, b


def _sklearn(q, b, k, metric):
    nn = NearestNeighbors(n_neighbors=k, algorithm="brute", metric=metric).fit(b.astype(np.float64))
    return nn.kneighbors(q.astype(np.float64))


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("k", [1, 3, 7])
@pytest.mark.parametrize(("n_q", "n_bank", "dim", "seed"), [(500, 1200, 64, 0), (257, 3000, 384, 1)])
def test_matches_sklearn(metric, k, n_q, n_bank, dim, seed):
    q, b = _data(n_q, n_bank, dim, seed)
    d_ref, i_ref = _sklearn(q, b, k, metric)
    d, i = knn_search(torch.from_numpy(q), torch.from_numpy(b), k, metric=metric,
                      query_chunk=100, bank_chunk=700)
    np.testing.assert_array_equal(i.numpy(), i_ref)
    np.testing.assert_allclose(d.numpy(), d_ref, rtol=DIST_RTOL, atol=DIST_ATOL)
    assert d.dtype == torch.float64 and i.dtype == torch.int64


@pytest.mark.parametrize("metric", METRICS)
def test_chunking_does_not_change_results(metric):
    q, b = _data(300, 2000, 32, 2)
    qt, bt = torch.from_numpy(q), torch.from_numpy(b)
    ref_d, ref_i = knn_search(qt, bt, 5, metric=metric, query_chunk=10_000, bank_chunk=10_000)
    for qc, bc in [(1, 2000), (7, 13), (300, 1), (64, 333)]:
        d, i = knn_search(qt, bt, 5, metric=metric, query_chunk=qc, bank_chunk=bc)
        assert torch.equal(i, ref_i), (qc, bc)
        assert torch.equal(d, ref_d), (qc, bc)


@pytest.mark.parametrize("metric", METRICS)
def test_float64_selection_agrees(metric):
    q, b = _data(200, 900, 48, 3)
    d32, i32 = knn_search(torch.from_numpy(q), torch.from_numpy(b), 4, metric=metric)
    d64, i64 = knn_search(torch.from_numpy(q), torch.from_numpy(b), 4, metric=metric,
                          compute_dtype=torch.float64)
    assert torch.equal(i32, i64) and torch.equal(d32, d64)


@pytest.mark.parametrize("metric", METRICS)
def test_exact_duplicates_resolve_to_lowest_index(metric):
    rng = np.random.default_rng(4)
    base = rng.standard_normal((6, 16)).astype(np.float32)
    bank = np.concatenate([base, base, base])      # vector j sits at j, j+6, j+12
    d, i = knn_search(torch.from_numpy(base), torch.from_numpy(bank), 3, metric=metric, bank_chunk=5)
    expected = np.stack([np.arange(6), np.arange(6) + 6, np.arange(6) + 12], axis=1)
    np.testing.assert_array_equal(i.numpy(), expected)
    np.testing.assert_allclose(d.numpy(), 0.0, atol=1e-12)

    d_ref, i_ref = _sklearn(base, bank, 3, metric)
    np.testing.assert_allclose(d.numpy(), d_ref, atol=1e-12)
    assert [set(r) for r in i.numpy()] == [set(r) for r in i_ref]   # same tied set, any order


def test_equidistant_distinct_vectors_resolve_to_lowest_index():
    bank = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [2.0, 0.0]])
    d, i = knn_search(torch.zeros(1, 2), bank, 4, metric="euclidean")
    assert i.tolist() == [[0, 1, 2, 3]]
    assert d.tolist() == [[1.0, 1.0, 1.0, 1.0]]
    d1, i1 = knn_search(torch.zeros(1, 2), bank.flip(0), 1, metric="euclidean")
    assert i1.tolist() == [[1]]     # flipped bank: the first unit vector is now at index 1


def test_tie_beyond_k_is_cut_at_lowest_indices():
    bank = torch.ones(10, 3)
    _, i = knn_search(torch.ones(2, 3), bank, 3, metric="sqeuclidean", bank_chunk=4)
    assert i.tolist() == [[0, 1, 2], [0, 1, 2]]


def test_cosine_is_one_minus_cosine_similarity():
    q = torch.tensor([[1.0, 0.0]])
    bank = torch.tensor([[0.0, 3.0], [-2.0, 0.0], [5.0, 5.0]])
    d, i = knn_search(q, bank, 3, metric="cosine")
    assert i.tolist() == [[2, 0, 1]]
    np.testing.assert_allclose(d.numpy(), [[1 - 2 ** -0.5, 1.0, 2.0]], atol=1e-12)


def test_k_equal_to_bank_size_and_empty_queries():
    q, b = _data(5, 9, 4, 5)
    d, i = knn_search(torch.from_numpy(q), torch.from_numpy(b), 9, metric="euclidean")
    assert sorted(i[0].tolist()) == list(range(9))
    d0, i0 = knn_search(torch.zeros(0, 4), torch.from_numpy(b), 2, metric="euclidean")
    assert d0.shape == (0, 2) and i0.shape == (0, 2)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"k": 0}, "k must be"),
        ({"k": 10}, "k must be"),
        ({"k": True}, "k must be"),
        ({"metric": "manhattan"}, "metric"),
        ({"query_chunk": 0}, "chunk"),
        ({"refine": -1}, "refine"),
        ({"compute_dtype": torch.float16}, "compute_dtype"),
    ],
)
def test_invalid_arguments(kwargs, match):
    q, b = _data(3, 9, 4, 6)
    args = {"k": 1, "metric": "euclidean", **kwargs}
    with pytest.raises(ValueError, match=match):
        knn_search(torch.from_numpy(q), torch.from_numpy(b), **args)


def test_non_finite_and_shape_errors():
    b = torch.zeros(4, 3)
    with pytest.raises(ValueError, match="finite"):
        knn_search(torch.tensor([[float("nan"), 0.0, 0.0]]), b, metric="euclidean")
    with pytest.raises(ValueError, match="dimension"):
        knn_search(torch.zeros(1, 2), b, metric="euclidean")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device available")
@pytest.mark.parametrize("metric", METRICS)
def test_gpu_matches_cpu(metric):
    q, b = _data(400, 3000, 128, 7)
    d_cpu, i_cpu = knn_search(torch.from_numpy(q), torch.from_numpy(b), 3, metric=metric)
    d_gpu, i_gpu = knn_search(torch.from_numpy(q).cuda(), torch.from_numpy(b).cuda(), 3, metric=metric)
    assert torch.equal(i_gpu.cpu(), i_cpu)
    np.testing.assert_allclose(d_gpu.cpu().numpy(), d_cpu.numpy(), rtol=DIST_RTOL, atol=DIST_ATOL)
