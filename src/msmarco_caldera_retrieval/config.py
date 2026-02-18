from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "project": {
        "name": "msmarco-caldera-retrieval",
        "seed": 1337,
        "deterministic": True,
        "artifacts_dir": "artifacts",
    },
    "dataset": {
        "mode": "msmarco",
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
        "cache_dir": None,
        "limits": {
            "train_triples": 50000,
            "dev_queries": 5000,
        },
    },
    "model": {
        "encoder": {
            "type": "transformer",
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "max_length": 64,
            "embedding_dim": 128,
            "dropout": 0.1,
            "freeze_backbone": False,
        },
        "training": {
            "device": "auto",
            "batch_size": 32,
            "num_workers": 0,
            "lr": 2e-5,
            "weight_decay": 1e-4,
            "dual_epochs": 2,
            "reranker_epochs": 2,
            "candidate_k": 50,
            "rerank_k": 20,
        },
        "curriculum": {
            "stages": [
                {"name": "easy", "epochs": 1, "hard_negative_fraction": 0.0},
                {"name": "medium", "epochs": 1, "hard_negative_fraction": 0.5},
                {"name": "hard", "epochs": 1, "hard_negative_fraction": 0.9},
            ]
        },
        "calibration": {
            "enabled": True,
            "weight": 0.25,
        },
    },
    "evaluation": {
        "top_k": 10,
        "recall_k": 100,
        "ece_bins": 10,
        "bootstrap_samples": 500,
    },
    "experiments": {
        "run": [
            "bm25",
            "dual_encoder_baseline",
            "caldera_full",
            "ablation_no_curriculum",
            "ablation_cls_dot",
            "ablation_no_calibration",
        ]
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}
    cfg = _deep_merge(DEFAULT_CONFIG, user_cfg)
    cfg["_meta"] = {
        "config_path": str(path),
    }
    return cfg


def ensure_runtime_dirs(cfg: Dict[str, Any]) -> None:
    Path(cfg["project"]["artifacts_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["dataset"]["raw_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["dataset"]["processed_dir"]).mkdir(parents=True, exist_ok=True)


def snapshot_config(cfg: Dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
