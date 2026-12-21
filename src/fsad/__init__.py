"""fsad: Few-shot industrial anomaly detection with DINOv2 features.

Subpackages
-----------
data      Dataset readers and few-shot support-set sampling.
features  Frozen backbone feature extraction and feature-map handling.
models    Anomaly scorers fitted on support features (memory bank, density, ...).
eval      Metrics, thresholding, and result serialisation.
utils     Seeding, config loading, logging, and run provenance.
"""

__version__ = "0.1.0"
