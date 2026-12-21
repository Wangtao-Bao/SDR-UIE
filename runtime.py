from __future__ import annotations

import json
import random
from pathlib import Path
import numpy as np
import torch
import yaml


def select_torch_device(torch_module, requested: str):
    if requested == "auto":
        if torch_module.cuda.is_available():
            requested = "cuda"
        elif getattr(torch_module.backends, "mps", None) is not None and (
            torch_module.backends.mps.is_available()
        ):
            requested = "mps"
        else:
            requested = "cpu"
    if requested == "cuda" and not torch_module.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if requested == "mps" and not torch_module.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    return torch_module.device(requested)


def load_config(path, overrides=()):
    path = Path(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = config.pop("extends", None)
    if parent:
        base = load_config(path.parent / parent)
        config = merge(base, config)
    for item in overrides:
        key, value = item.split("=", 1)
        cursor = config
        fields = key.split(".")
        for field in fields[:-1]:
            cursor = cursor.setdefault(field, {})
        cursor[fields[-1]] = yaml.safe_load(value)
    return config


def merge(base, patch):
    result = dict(base)
    for k, v in patch.items():
        result[k] = merge(result.get(k, {}), v) if isinstance(v, dict) else v
    return result


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def json_write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"] is not None:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])
