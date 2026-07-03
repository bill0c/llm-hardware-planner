"""Load model and GPU catalogs from the data/ JSON files (path-relative, portable)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from .specs import ModelSpec, GPUSpec

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def load_models(path: Path | str | None = None) -> Dict[str, ModelSpec]:
    p = Path(path) if path else DATA_DIR / "models.json"
    raw = json.loads(p.read_text())
    out = {}
    for m in raw["models"]:
        m = _clean(m)
        m.pop("kv_override_note", None) if False else None  # keep note; ModelSpec accepts it
        spec = ModelSpec(**m)
        out[spec.id] = spec
    return out


def load_gpus(path: Path | str | None = None) -> Dict[str, GPUSpec]:
    p = Path(path) if path else DATA_DIR / "gpus.json"
    raw = json.loads(p.read_text())
    out = {}
    for g in raw["gpus"]:
        g = _clean(g)
        spec = GPUSpec(**g)
        out[spec.id] = spec
    return out


def get_model(model_id: str, path: Path | str | None = None) -> ModelSpec:
    models = load_models(path)
    if model_id not in models:
        raise KeyError(f"unknown model '{model_id}'. available: {', '.join(models)}")
    return models[model_id]


def get_gpu(gpu_id: str, path: Path | str | None = None) -> GPUSpec:
    gpus = load_gpus(path)
    if gpu_id not in gpus:
        raise KeyError(f"unknown gpu '{gpu_id}'. available: {', '.join(gpus)}")
    return gpus[gpu_id]
