"""Explicit factories for the 13 primary calibration implementations."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

FACTORIES = {
    "resnet1d": ("models.adapters.resnet1d", "build_resnet1d"),
    "vit1d": ("models.adapters.vit1d", "build_vit1d"),
    "mamba2": ("models.mamba2_adapter", "build_mamba2"),
    **{("tsl_" + name): ("models.adapters.tsl_adapter", "build_tsl_" + name) for name in
       ["autoformer", "dlinear", "fedformer", "film", "frets", "informer", "itransformer", "patchtst", "timemixer", "timesnet"]},
}


def build_model(repo, model_config):
    name = model_config["name"]
    if name not in FACTORIES:
        raise ValueError("No registered revision calibration implementation: " + name)
    repo = Path(repo)
    # Both directories define models; adapters in src must win this import.
    for path in [repo / "Time-Series-Library", repo / "src"]:
        while str(path) in sys.path:
            sys.path.remove(str(path))
        sys.path.insert(0, str(path))
    module, factory = FACTORIES[name]
    return getattr(importlib.import_module(module), factory)(model_config.get("params", {}))
