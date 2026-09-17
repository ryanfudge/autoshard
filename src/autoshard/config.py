from __future__ import annotations

import json
from pathlib import Path

from .presets import MODELS
from .spec import ModelSpec, ParallelConfig


def load_model(arg: str, latent: str | None = None) -> ModelSpec:
    if arg in MODELS:
        model = MODELS[arg]
    else:
        values = json.loads(Path(arg).read_text())
        if not isinstance(values, dict):
            raise ValueError("model specification must be a JSON object")
        for name in ("latent", "patch"):
            if name in values:
                values[name] = tuple(values[name])
        model = ModelSpec(**values)
    if latent:
        model = model.with_latent(tuple(int(size) for size in latent.split(",")))
    return model


def parse_config(value: str) -> ParallelConfig:
    aliases = {"mb": "micro_batch", "axis": "cp_axis"}
    values = {}
    for item in value.split(","):
        name, separator, raw = item.partition("=")
        name = aliases.get(name.strip(), name.strip())
        raw = raw.strip()
        if not separator or not name or not raw:
            raise ValueError(f"expected key=value, got {item!r}")
        if name in values:
            raise ValueError(f"duplicate config field: {name}")
        values[name] = raw if name in ("remat", "cp_axis") else int(raw)
    try:
        return ParallelConfig(**values)
    except TypeError as error:
        raise ValueError(str(error)) from error
