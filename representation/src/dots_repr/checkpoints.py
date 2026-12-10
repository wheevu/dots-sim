"""Deterministic, safe checkpointing for representation models.

Checkpoint payloads are built only from ``weights_only``-compatible primitives
(tensors, dicts, lists, str/int/float/bool). Saved models are reconstructed via
the encoder registry and loaded with ``strict=True`` so architecture drift fails
loudly instead of silently.
"""

from __future__ import annotations

import torch
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

from .models import MODEL_REGISTRY, SelfSupervisedModel
from .schema import SCHEMA_VERSION

CHECKPOINT_VERSION = 2


def _stable_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _sanitize(obj: Any) -> Any:
    """Convert numpy arrays / tensors into weights_only-safe primitives."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if hasattr(obj, "detach"):  # torch.Tensor
        return obj.detach().cpu()
    if hasattr(obj, "tolist"):  # numpy array
        import numpy as np

        if isinstance(obj, np.ndarray):
            return torch.as_tensor(obj)
    if isinstance(obj, (dict, list)):
        return obj
    return str(obj)


def save_checkpoint(
    path: Any,
    *,
    model: torch.nn.Module,
    objective_config: Optional[Any] = None,
    training_config: Optional[Any] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    metrics: Optional[Dict[str, Any]] = None,
    split_manifest: Optional[Any] = None,
    normalizer: Optional[Any] = None,
    dataset_manifest: Optional[Any] = None,
    dataset_hash: Optional[str] = None,
    git_commit: Optional[str] = None,
) -> Path:
    """Write a full checkpoint to ``path``.

    The payload includes the model class/config, objective/training configs,
    state_dict, optional optimizer state, epoch/metrics, the exact split
    manifest, normalizer, and dataset/git provenance.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    model_config = getattr(model, "config_dict", None)
    model_config = model_config() if callable(model_config) else None

    payload: Dict[str, Any] = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "model_class": model.__class__.__name__,
        "model_config": _sanitize(model_config),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state_dict": (
            _sanitize(optimizer.state_dict()) if optimizer is not None else None
        ),
        "epoch": epoch,
        "metrics": _sanitize(metrics),
        "objective_config": (
            _sanitize(asdict(objective_config))
            if objective_config is not None
            else None
        ),
        "training_config": (
            _sanitize(asdict(training_config))
            if training_config is not None
            else None
        ),
        "split_manifest": _sanitize(split_manifest),
        "normalizer": _sanitize(normalizer),
        "dataset_manifest": _sanitize(dataset_manifest),
        "dataset_hash": dataset_hash,
        "git_commit": git_commit,
    }
    normalizer_payload = payload["normalizer"]
    feature_columns = (
        normalizer_payload.get("feature_columns", [])
        if isinstance(normalizer_payload, dict)
        else []
    )
    payload["feature_schema_hash"] = _stable_hash(
        {"schema_version": SCHEMA_VERSION, "feature_columns": feature_columns}
    )
    payload["normalization_hash"] = _stable_hash(normalizer_payload)
    torch.save(payload, path)
    return path


def load_checkpoint(path: Any, map_location: str = "cpu") -> Dict[str, Any]:
    """Load a checkpoint dict using weights_only-compatible safe primitives."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    if checkpoint.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError(
            f"checkpoint version must be {CHECKPOINT_VERSION}, "
            f"got {checkpoint.get('checkpoint_version')!r}"
        )
    if checkpoint.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"checkpoint schema must be {SCHEMA_VERSION!r}, "
            f"got {checkpoint.get('schema_version')!r}"
        )
    if checkpoint.get("normalization_hash") != _stable_hash(checkpoint.get("normalizer")):
        raise ValueError("checkpoint normalization metadata hash mismatch")
    return checkpoint


def validate_checkpoint_dataset(checkpoint: Dict[str, Any], dataset_bundle: Any) -> None:
    manifest = getattr(dataset_bundle, "manifest", None)
    if manifest is not None and manifest.get("schema_version") != checkpoint["schema_version"]:
        raise ValueError("checkpoint and dataset schema versions are incompatible")
    normalizer = checkpoint.get("normalizer")
    feature_columns = normalizer.get("feature_columns", []) if isinstance(normalizer, dict) else []
    expected = _stable_hash(
        {"schema_version": checkpoint["schema_version"], "feature_columns": feature_columns}
    )
    if checkpoint.get("feature_schema_hash") != expected:
        raise ValueError("checkpoint feature schema hash mismatch")


def reconstruct_model(checkpoint: Dict[str, Any]) -> torch.nn.Module:
    """Rebuild a model from a loaded checkpoint and load its state strictly."""
    model_class = checkpoint.get("model_class")
    if model_class is None:
        raise KeyError("checkpoint missing 'model_class'")
    if model_class not in MODEL_REGISTRY and model_class != "SelfSupervisedModel":
        raise KeyError(f"Unknown model class {model_class!r} not in registry")
    model_config = checkpoint["model_config"]
    if model_config is None:
        raise KeyError("checkpoint missing 'model_config'")
    if model_class == "SelfSupervisedModel":
        model = SelfSupervisedModel.from_config_dict(model_config)
    else:
        cls = MODEL_REGISTRY[model_class]
        model = cls.from_config_dict(model_config)
    state_dict = checkpoint.get("state_dict")
    if state_dict is None:
        raise KeyError("checkpoint missing 'state_dict'")
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Strict load mismatch: missing={missing} unexpected={unexpected}"
        )
    return model
