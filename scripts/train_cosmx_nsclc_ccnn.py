#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for thread_var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(thread_var, "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from cosmx_nsclc_ccnn.data import load_cosmx_manifest  # noqa: E402
from cosmx_nsclc_ccnn.training import train_from_config  # noqa: E402
from cosmx_nsclc_ccnn.utils import environment_report, load_yaml  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a CosMx interface-topology model."
    )
    parser.add_argument("--config", required=True, type=Path)

    parser.add_argument("--rotation", type=int, help="Override the spatial-block rotation")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda[:index]")
    parser.add_argument("--output-dir", type=Path, help="Override the configured output directory")
    parser.add_argument("--torch-threads", type=int, default=8)
    return parser.parse_args()


def _resolve_config_path(value: str | Path, config_path: Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = config_path.parent / path
    return path


def _load_gene_names(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [str(item) for item in payload]
    if isinstance(payload, dict) and isinstance(payload.get("gene_names"), list):
        return [str(item) for item in payload["gene_names"]]
    raise ValueError(f"Gene-name file {path} must be a JSON list or object with gene_names list.")


def _cover_config(raw: dict, paths: dict, manifest_path: Path, config_path: Path) -> dict:
    cover = dict(raw.get("cover", {}))
    gene_names_path = cover.pop("gene_names_path", None) or paths.get("gene_names_path")
    needs_gene_names = bool(cover.get("include_signature_covers")) or bool(
        cover.get("include_rna_interface_covers")
    )
    if needs_gene_names and not cover.get("signature_gene_names"):
        candidates = []
        if gene_names_path:
            candidates.append(_resolve_config_path(gene_names_path, config_path))
        candidates.append(manifest_path.with_suffix(".gene_names.json"))
        for candidate in candidates:
            if candidate.exists():
                cover["signature_gene_names"] = _load_gene_names(candidate)
                cover["resolved_gene_names_path"] = str(candidate)
                break
        if not cover.get("signature_gene_names"):
            searched = [str(candidate) for candidate in candidates]
            raise FileNotFoundError(
                "RNA signature/interface covers require gene names. Set cover.gene_names_path or rerun "
                f"preparation to create {manifest_path.with_suffix('.gene_names.json')}. "
                f"Searched: {searched}"
            )
    return cover


def build_training_config(raw: dict, config_path: Path, runtime: dict) -> dict:
    paths = raw.get("paths", {})
    manifest = paths.get("manifest")
    if not manifest:
        raise ValueError("Config must set paths.manifest to a no-leakage CSV manifest.")
    manifest_path = _resolve_config_path(manifest, config_path)
    split = raw.get("split", {})
    output = str(paths.get("output_dir", "outputs/cosmx_nsclc_ccnn"))
    output = output.replace("{rotation}", str(split.get("rotation", 0)))
    output_dir = _resolve_config_path(output, config_path)
    rows = load_cosmx_manifest(manifest_path)
    experiment = raw.get("experiment", {})
    training = raw.get("training", {})
    logging_cfg = raw.get("logging", {})
    performance = raw.get("performance", {})
    evaluation = raw.get("evaluation", {})
    return {
        "rows": rows,
        "seed": int(experiment.get("seed", 41)),
        "runtime": runtime,
        "output_dir": str(output_dir),
        "split": split,
        "cover": _cover_config(raw, paths, manifest_path, config_path),
        "model": raw.get("model", {}),
        "learning_rate": training.get("learning_rate", 1e-3),
        "weight_decay": training.get("weight_decay", 1e-4),
        "epochs": training.get("epochs", 100),
        "patience": training.get("patience", 15),
        "label_smoothing": training.get("label_smoothing", 0.05),
        "classification_loss_weight": training.get("classification_loss_weight", 1.0),
        "target_value_loss_weight": training.get("target_value_loss_weight", 0.0),
        "target_value_loss": training.get("target_value_loss", "huber"),
        "target_vector": raw.get("target_vector", {}),
        "target_vector_columns": (raw.get("target_vector", {}) or {}).get("columns", []),
        "target_vector_loss_weight": training.get("target_vector_loss_weight", 0.0),
        "target_vector_loss": training.get("target_vector_loss", "huber"),
        "shuffle_training": training.get("shuffle_training", True),
        "shuffle_seed": training.get("shuffle_seed", experiment.get("seed", 0)),
        "gradient_accumulation_steps": training.get("gradient_accumulation_steps", 1),
        "selection_metric": training.get("selection_metric", "macro_f1"),
        "selection_direction": training.get("selection_direction", "auto"),
        "complex_cache_workers": performance.get(
            "complex_cache_workers",
            training.get("complex_cache_workers", 8),
        ),
        "cache_mode": performance.get("cache_mode") or training.get("cache_mode"),
        "evaluate_test": evaluation.get("evaluate_test", True),
        "log_every_patches": logging_cfg.get(
            "log_every_patches",
            training.get("log_every_patches", 500),
        ),
    }


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(f"Choose cpu or cuda, got {requested!r}.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation. Use --device cpu.")
    return device


def main() -> None:
    args = parse_args()
    torch.set_num_threads(max(1, args.torch_threads))
    torch.set_num_interop_threads(1)
    device = select_device(args.device)
    config_path = args.config.resolve()
    raw = load_yaml(config_path)
    if args.rotation is not None:
        raw.setdefault("split", {})["rotation"] = args.rotation
    config = build_training_config(raw, config_path, environment_report(device))
    if args.output_dir is not None:
        config["output_dir"] = str(args.output_dir.resolve())
    result = train_from_config(config, device=device)
    concise = {key: value for key, value in result.items() if not key.endswith("_history")}
    print(json.dumps(concise, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
