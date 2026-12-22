"""Dataset readers, preprocessing, and few-shot support-set sampling.

- :mod:`~fsad.data.samples` -- the :class:`Sample` record and data errors;
  dataset roots come from the ``DATA_ROOT`` environment variable, with no
  fallback.
- :mod:`~fsad.data.mvtec`, :mod:`~fsad.data.visa` -- readers that list samples
  without decoding images. The VisA reader refuses any split file that puts an
  anomalous image into ``train``.
- :mod:`~fsad.data.preprocess` -- RGB loading (grayscale replicated to three
  channels), config-driven resize and normalisation, and the map back to native
  resolution (ADR-010).
- :mod:`~fsad.data.splits` -- the pre-registered MVTec DEV / HELD-OUT split.
- :mod:`~fsad.data.sampling` -- seeded support sampling from ``train/good``
  only, writing a manifest per draw (ADR-011).
- :mod:`~fsad.data.integrity` -- checks a dataset copy against the counts in
  ``docs/datasets.md``.

No dataset file is ever committed to this repository.
"""
