from __future__ import annotations

import json
import random
from importlib.metadata import version
from pathlib import Path
from typing import Any


def load_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def environment_report(device) -> dict[str, Any]:
    import torch

    report = {
        "device": str(device),
        "versions": {
            name: version(name)
            for name in ("torch", "numpy", "scipy", "scikit-learn", "pandas")
        },
    }
    if device.type == "cuda":
        report["cuda_device_name"] = torch.cuda.get_device_name(device)
        report["torch_cuda"] = torch.version.cuda
    return report
