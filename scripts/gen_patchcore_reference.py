#!/usr/bin/env python3
"""Regenerate the PatchCore aggregation reference fixture from the official code.

Runs amazon-science/patchcore-inspection's own ``PatchCore._embed``, unmodified,
on fixed layer outputs, and writes the inputs and outputs to
``tests/fixtures/patchcore_reference.npz`` (+ ``.json``). Downloads nothing:
point it at a clone.

    git clone https://github.com/amazon-science/patchcore-inspection /path/to/pc
    python scripts/gen_patchcore_reference.py --official-dir /path/to/pc

How the official code is run. Only the part after the backbone is exercised:
patchify, layer alignment, MeanMapper and Aggregator. A stand-in backbone whose
``layer2``/``layer3`` return fixed tensors replaces WideResNet-50, so no weights
are needed and the fixture tests the aggregation alone. Our layer extraction is
tested separately against torchvision directly. ``patchcore.common`` and
``patchcore.backbones`` import ``faiss`` and ``timm`` at module level. Neither is
installed here (faiss is excluded by ADR-001), and neither is called on this
path, so empty stand-in modules are registered for the import only.

Licence: Apache-2.0. The code is not vendored; only generated numbers are
committed, with the source commit recorded.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "patchcore_reference"

# name -> (batch, (C2, H2, W2), (C3, H3, W3), pretrain_dim, target_dim)
CASES = {
    # Real WideResNet-50 channel counts and the published 1024/1024 setting.
    "wrn50_dims": (1, (512, 4, 4), (1024, 2, 2), 1024, 1024),
    # Non-square, non-integer layer ratio, and dimensions that do not divide.
    "odd_shapes": (2, (16, 7, 5), (24, 4, 3), 20, 12),
}


def _stub_modules() -> None:
    faiss = types.ModuleType("faiss")
    faiss.omp_set_num_threads = lambda n: None  # FaissNN.__init__, common.py:22
    sys.modules["faiss"] = faiss
    sys.modules["timm"] = types.ModuleType("timm")


class _Const(torch.nn.Module):
    def __init__(self, value: torch.Tensor) -> None:
        super().__init__()
        self.value = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.value


class _FixedBackbone(torch.nn.Module):
    def __init__(self, l2: torch.Tensor, l3: torch.Tensor) -> None:
        super().__init__()
        self.layer2 = torch.nn.Sequential(_Const(l2))
        self.layer3 = torch.nn.Sequential(_Const(l3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.layer2(x)
        return self.layer3(x)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--official-dir", type=Path, required=True)
    args = parser.parse_args()

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=args.official_dir,
                            capture_output=True, text=True, check=True).stdout.strip()
    _stub_modules()
    sys.path.insert(0, str(args.official_dir / "src"))
    import patchcore.patchcore as pc  # noqa: E402

    arrays: dict[str, np.ndarray] = {}
    meta_cases = {}
    rng = np.random.default_rng(20261222)
    for name, (batch, s2, s3, pre, tgt) in CASES.items():
        l2 = torch.from_numpy(rng.standard_normal((batch, *s2)).astype(np.float32))
        l3 = torch.from_numpy(rng.standard_normal((batch, *s3)).astype(np.float32))
        model = pc.PatchCore(torch.device("cpu"))
        model.load(
            backbone=_FixedBackbone(l2, l3),
            layers_to_extract_from=["layer2", "layer3"],
            device=torch.device("cpu"),
            input_shape=(3, 8, 8),
            pretrain_embed_dimension=pre,
            target_embed_dimension=tgt,
            patchsize=3,
            nn_method=None,
        )
        feats, shapes = model._embed(torch.zeros(batch, 3, 8, 8), provide_patch_shapes=True)
        out = np.asarray(feats, dtype=np.float32)
        arrays[f"{name}__layer2"] = l2.numpy()
        arrays[f"{name}__layer3"] = l3.numpy()
        arrays[f"{name}__output"] = out
        meta_cases[name] = {"pretrain_embed_dimension": pre, "target_embed_dimension": tgt,
                            "patchsize": 3, "patch_shapes": shapes, "output_shape": list(out.shape)}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT.with_suffix(".npz"), **arrays)
    OUT.with_suffix(".json").write_text(json.dumps({
        "source": "https://github.com/amazon-science/patchcore-inspection",
        "source_commit": commit,
        "licence": "Apache-2.0",
        "function": "patchcore.patchcore.PatchCore._embed (unmodified)",
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "seed": 20261222,
        "cases": meta_cases,
    }, indent=2) + "\n")
    print(f"wrote {OUT.with_suffix('.npz')} at source commit {commit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
