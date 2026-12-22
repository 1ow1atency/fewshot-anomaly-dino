"""Frozen backbones that turn an image batch into a grid of patch features.

Every extractor maps ``(B, 3, H, W)`` normalised images to ``(B, h, w, D)``
float32 features, in raster order over the patch grid.

DINOv2 (ViT-S/14, ViT-B/14)
    Loaded through the official ``torch.hub`` entry point, **pinned to commit**
    :data:`DINOV2_HUB_COMMIT` of facebookresearch/dinov2 so the model code cannot
    change underneath a run. AnomalyDINO loads the same entry point unpinned
    (``src/backbones.py:100`` at commit ``dd35b0f``). Features are the **last
    block's patch tokens after the final LayerNorm**, class token excluded:
    ``get_intermediate_layers(x)[0]``, exactly AnomalyDINO's default
    (``backbones.py:128``; ``norm=True`` is the default in
    ``dinov2/models/vision_transformer.py:301-321`` at the pinned commit).
    Inputs must be multiples of 14 on each side, which
    :mod:`fsad.data.preprocess` guarantees.

WideResNet-50-2
    torchvision ``wide_resnet50_2`` with ``IMAGENET1K_V1`` weights. This is what
    PatchCore's ``models.wide_resnet50_2(pretrained=True)`` resolves to
    (``patchcore/backbones.py:24``; torchvision's ``handle_legacy_interface``
    maps ``pretrained=True`` to V1). V2 is a different, retrained model. The
    network is run up to ``layer3`` and stopped, as PatchCore's forward hook does
    (``patchcore/common.py:259-268``). The two layer outputs then go through
    :func:`fsad.features.patchcore.patchcore_aggregate`.

Weights are downloaded at run time into the torch hub cache (never into the
repository) and verified against the SHA-256 recorded in :data:`WEIGHTS`, which
was measured from the official downloads.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from fsad.features.patchcore import patchcore_aggregate
from fsad.utils.provenance import sha256_file

__all__ = [
    "BACKBONES",
    "DINOV2_FEATURE_DIMS",
    "DINOV2_HUB_COMMIT",
    "DINOV2_HUB_REPO",
    "WEIGHTS",
    "DINOv2Extractor",
    "FeatureExtractor",
    "WeightsError",
    "WeightsInfo",
    "WideResNetExtractor",
    "expected_feature_dim",
    "expected_patch_stride",
    "load_extractor",
]

DINOV2_HUB_REPO = "facebookresearch/dinov2"
#: HEAD of facebookresearch/dinov2 on 2026-12-22 (commit dated 2026-06-03).
DINOV2_HUB_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"


class WeightsError(RuntimeError):
    """Downloaded weights do not match the recorded checksum."""


@dataclass(frozen=True)
class WeightsInfo:
    file: str
    sha256: str
    size_bytes: int
    url: str
    licence: str


#: Measured 2026-12-22 from the official downloads. Licences: docs/decisions.md ADR-013.
WEIGHTS: dict[str, WeightsInfo] = {
    "dinov2_vits14": WeightsInfo(
        file="dinov2_vits14_pretrain.pth",
        sha256="b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
        size_bytes=88_283_115,
        url="https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
        licence="Apache-2.0",
    ),
    "dinov2_vitb14": WeightsInfo(
        file="dinov2_vitb14_pretrain.pth",
        sha256="0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
        size_bytes=346_378_731,
        url="https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
        licence="Apache-2.0",
    ),
    "wide_resnet50_2": WeightsInfo(
        file="wide_resnet50_2-95faca4d.pth",
        sha256="95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8",
        size_bytes=138_223_492,
        url="https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth",
        licence="torchvision: BSD-3-Clause code; weights trained on ImageNet-1k, see ADR-013",
    ),
}

BACKBONES: tuple[str, ...] = tuple(WEIGHTS)

#: Patch-token width of each DINOv2 model (``embed_dim``): 384 for ViT-S/14 and
#: 768 for ViT-B/14 (DINOv2 hub ``vision_transformer.py``, ``vit_small`` and
#: ``vit_base``). Used to size feature caches without loading a model; a loaded
#: pretrained model is checked against it.
DINOV2_FEATURE_DIMS: dict[str, int] = {"dinov2_vits14": 384, "dinov2_vitb14": 768}


def expected_feature_dim(name: str, options: Mapping[str, Any] | None = None) -> int:
    """The feature width a backbone will produce, without loading it."""
    if name in DINOV2_FEATURE_DIMS:
        return DINOV2_FEATURE_DIMS[name]
    if name == "wide_resnet50_2":
        return int((options or {})["target_embed_dimension"])
    raise ValueError(f"unknown backbone {name!r}")


def _wrn_stride(layers: Sequence[str]) -> int:
    """Grid stride of the first extracted WideResNet layer (layer2: 8)."""
    return 2 ** (_WRN_LAYERS.index(layers[0]) + 2)


def expected_patch_stride(name: str, options: Mapping[str, Any] | None = None) -> int:
    """Input pixels per feature-grid cell, without loading the backbone: the
    ViT patch size for DINOv2 (14), the first layer's stride for WideResNet.
    This can be smaller than the preprocessing ``patch_multiple``."""
    if name in DINOV2_FEATURE_DIMS:
        return 14
    if name == "wide_resnet50_2":
        return _wrn_stride(list((options or {})["layers"]))
    raise ValueError(f"unknown backbone {name!r}")

_WRN_LAYERS = ("layer1", "layer2", "layer3", "layer4")


def _verify_weights(name: str) -> str:
    info = WEIGHTS[name]
    path = Path(torch.hub.get_dir()) / "checkpoints" / info.file
    if not path.is_file():
        raise WeightsError(f"expected downloaded weights at {path}")
    digest = sha256_file(path)
    if digest != info.sha256:
        raise WeightsError(
            f"{path} has SHA-256 {digest}, not the recorded {info.sha256}. The "
            "weights differ from the ones this project measured; delete the file "
            "to re-download, and do not report results from it."
        )
    return digest


class FeatureExtractor(torch.nn.Module):
    """Base class. ``forward`` returns ``(B, h, w, D)`` float32."""

    name: str
    patch_multiple: int
    """Input sides must be a multiple of this."""
    feature_dim: int
    supports_masking: bool
    weights_sha256: str | None
    """``None`` when built without pretrained weights (tests only)."""

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "patch_multiple": self.patch_multiple,
            "feature_dim": self.feature_dim,
            "weights_sha256": self.weights_sha256,
        }

    def _check_input(self, x: torch.Tensor) -> None:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"expected (B, 3, H, W), got {tuple(x.shape)}")
        if x.shape[2] % self.patch_multiple or x.shape[3] % self.patch_multiple:
            raise ValueError(
                f"{self.name} needs input sides divisible by {self.patch_multiple}, "
                f"got {tuple(x.shape[2:])}"
            )


class DINOv2Extractor(FeatureExtractor):
    supports_masking = True

    def __init__(self, name: str, model: torch.nn.Module, weights_sha256: str | None) -> None:
        super().__init__()
        self.name = name
        self.model = model.eval()
        self.patch_multiple = int(model.patch_size)
        self.feature_dim = int(model.embed_dim)
        self.weights_sha256 = weights_sha256

    @classmethod
    def from_hub(cls, name: str, *, pretrained: bool) -> "DINOv2Extractor":
        if name not in ("dinov2_vits14", "dinov2_vitb14"):
            raise ValueError(f"unsupported DINOv2 model {name!r}")
        # skip_validation: torch.hub's fork check only accepts branch and tag
        # names; a pinned commit SHA has to bypass it. It checks nothing else.
        model = torch.hub.load(
            f"{DINOV2_HUB_REPO}:{DINOV2_HUB_COMMIT}", name,
            pretrained=pretrained, trust_repo=True, skip_validation=True,
        )
        extractor = cls(name, model, _verify_weights(name) if pretrained else None)
        if pretrained and extractor.feature_dim != DINOV2_FEATURE_DIMS[name]:
            raise WeightsError(
                f"{name} produced {extractor.feature_dim}-d tokens, expected "
                f"{DINOV2_FEATURE_DIMS[name]} (DINOV2_FEATURE_DIMS)"
            )
        return extractor

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._check_input(x)
        tokens = self.model.get_intermediate_layers(x)[0]       # (B, N, D), normed last block
        b, _, h, w = x.shape
        return tokens.float().reshape(b, h // self.patch_multiple, w // self.patch_multiple, -1)


class WideResNetExtractor(FeatureExtractor):
    supports_masking = False

    def __init__(
        self,
        model: torch.nn.Module,
        weights_sha256: str | None,
        *,
        layers: tuple[str, ...],
        patchsize: int,
        pretrain_embed_dimension: int,
        target_embed_dimension: int,
    ) -> None:
        super().__init__()
        if not layers or any(l not in _WRN_LAYERS for l in layers) or list(layers) != sorted(layers):
            raise ValueError(f"layers must be an ordered subset of {_WRN_LAYERS}, got {layers}")
        self.name = "wide_resnet50_2"
        self.model = model.eval()
        self.layers = tuple(layers)
        self.patchsize = patchsize
        self.pretrain_embed_dimension = pretrain_embed_dimension
        self.target_embed_dimension = target_embed_dimension
        # Grid stride is that of the first extracted layer (layer2: 8).
        self.patch_multiple = _wrn_stride(layers)
        self.feature_dim = target_embed_dimension
        self.weights_sha256 = weights_sha256

    @classmethod
    def from_torchvision(cls, *, pretrained: bool, **options: Any) -> "WideResNetExtractor":
        from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

        weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        model = wide_resnet50_2(weights=weights)
        return cls(model, _verify_weights("wide_resnet50_2") if pretrained else None, **options)

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "layers": list(self.layers), "patchsize": self.patchsize,
                "pretrain_embed_dimension": self.pretrain_embed_dimension,
                "target_embed_dimension": self.target_embed_dimension}

    def layer_outputs(self, x: torch.Tensor) -> list[torch.Tensor]:
        """The requested layer outputs; stops after the last one is computed."""
        m = self.model
        h = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        outs: list[torch.Tensor] = []
        for name in _WRN_LAYERS:
            h = getattr(m, name)(h)
            if name in self.layers:
                outs.append(h)
            if name == self.layers[-1]:
                break
        return outs

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._check_input(x)
        feats, (h, w) = patchcore_aggregate(
            self.layer_outputs(x),
            patchsize=self.patchsize,
            pretrain_embed_dimension=self.pretrain_embed_dimension,
            target_embed_dimension=self.target_embed_dimension,
        )
        return feats.float().reshape(x.shape[0], h, w, -1)


def load_extractor(
    name: str, *, pretrained: bool, options: Mapping[str, Any] | None = None
) -> FeatureExtractor:
    """Build the named backbone. ``options`` carries backbone-specific settings
    from the config (for WideResNet: layers, patchsize and the two embedding
    dimensions); DINOv2 takes none."""
    options = dict(options or {})
    if name.startswith("dinov2_"):
        if options:
            raise ValueError(f"{name} takes no backbone options, got {sorted(options)}")
        return DINOv2Extractor.from_hub(name, pretrained=pretrained)
    if name == "wide_resnet50_2":
        return WideResNetExtractor.from_torchvision(
            pretrained=pretrained,
            layers=tuple(options["layers"]),
            patchsize=int(options["patchsize"]),
            pretrain_embed_dimension=int(options["pretrain_embed_dimension"]),
            target_embed_dimension=int(options["target_embed_dimension"]),
        )
    raise ValueError(f"unknown backbone {name!r}; expected one of {BACKBONES}")
