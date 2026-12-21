# Decision log

Short records of choices that shaped the project, kept so the report and any
reviewer can see *why* something is the way it is. Newest first.

Each entry states the decision, what forced it, and what it commits us to.

---

## 2026-12-21 — Nearest-neighbour search in PyTorch, not faiss

**Decision.** `faiss-cpu` is removed from `requirements.txt` and from the local
`.venv`. Nearest-neighbour search over the few-shot memory bank will be
implemented directly in PyTorch.

**Why.** On macOS, calling faiss search after `import torch` aborts the
interpreter:

```
OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.
```

`torch`, `faiss-cpu` and `scikit-learn` each ship their own `libomp.dylib`, and
the faiss search path initialises a second copy. It reproduced on 15/15 runs,
and bisecting in a throwaway virtualenv showed it was present from the first
install, on both the current and the previous pinned versions — so no version
pin introduced it. The documented escape hatch, `KMP_DUPLICATE_LIB_OK=TRUE`, is
described by its own maintainers as unsafe and unsupported and as liable to
"silently produce incorrect results"; that is not acceptable for anything
feeding a reported number (rule 1 in [CLAUDE.md](../CLAUDE.md)).

Two things made removal the cheap option rather than a sacrifice:

- faiss is **not** preinstalled in the Kaggle image (measured, see
  [constraints-kaggle.txt](../constraints-kaggle.txt)), so it was a dependency
  we were adding to every notebook run, not one we were getting for free.
- A few-shot memory bank is small by construction. Exact search in PyTorch is
  expected to be fast enough, runs on the same device as the features with no
  host round-trip, and removes a native dependency from the install.

**What this commits us to.** When the search is written, it must:

1. be **exact** — no approximate or quantised index;
2. process queries **and** the memory bank in **chunks**, so peak memory is
   bounded rather than scaling with the product of the two sizes, on both GPU
   and CPU;
3. be **tested against `sklearn.neighbors.NearestNeighbors`** for identical
   results (distances and indices), not merely similar ones.

On point 3, a measured caveat found while validating this decision: a
`torch.cdist` + `torch.topk` search already reproduces
`NearestNeighbors(algorithm="brute")` **indices exactly** on random data, but
the **distances** agree only to ~1.5e-6, because the two compute the metric
differently in float32. "Identical" therefore has to mean exact index equality
plus distances within a float32 tolerance, or the comparison has to be done in
float64. The test should say which it is rather than paper over it.

Also verified while making this change: `torch` and `scikit-learn` coexist in
one process in both import orders, 15/15 runs, despite also shipping a
`libomp.dylib` each. Only faiss triggered the clash, so the comparison test is
safe to write.

If a future dataset makes exact search genuinely too slow, that is a new
decision to record here, with the measurement that forced it — not a quiet
swap back to an approximate index.
