"""Immutable, deterministic run directories for representation training.

Run identity is derived from a content/code hash plus an explicit optional
monotonic suffix supplied by the caller. Timestamps are never used as identity.
Run directories are refused if they already exist (safest), so callers must
create a fresh directory per run.

Structure created for every run:

    <run_dir>/
        config/
        training_curves/
        final_metrics/
        embeddings/
        checkpoints/
        probes/
        plots/
        retrieval/
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional


RUN_SUBDIRS = (
    "config",
    "training_curves",
    "final_metrics",
    "embeddings",
    "checkpoints",
    "probes",
    "plots",
    "retrieval",
)


def _sanitize(obj: Any) -> Any:
    """Recursively convert objects into JSON/atomic-friendly primitives."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if hasattr(obj, "detach"):  # torch.Tensor
        return obj.detach().cpu().tolist()
    if hasattr(obj, "tolist"):  # numpy arrays
        try:
            return obj.tolist()
        except Exception:
            pass
    return str(obj)


def _atomic_write(path: Path, data: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write ``payload`` as JSON to ``path`` atomically."""
    _atomic_write(Path(path), json.dumps(_sanitize(payload), indent=2, sort_keys=True))


def create_immutable_run(
    root: Any,
    config_payload: Dict[str, Any],
    source_hash: str,
    git_commit: Optional[str] = None,
    suffix: Optional[str] = None,
    descriptive_tag: str = "repr",
) -> Path:
    """Create a fresh, immutable run directory.

    The run id is ``<descriptive_tag>-<source_hash>`` with an optional explicit
    ``suffix`` (e.g. a monotonic counter) appended only when the caller provides
    one. The safest behavior is to refuse if the target already exists.

    Returns the created run directory path.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    if not source_hash:
        raise ValueError("source_hash must be a non-empty string")
    run_id = f"{descriptive_tag}-{source_hash}"
    if suffix is not None and str(suffix).strip():
        run_id = f"{run_id}-{suffix}"

    run_dir = root / run_id
    if run_dir.exists():
        raise FileExistsError(
            f"Refusing to create run: {run_dir} already exists. "
            "Run directories are immutable; choose a new hash or suffix."
        )

    run_dir.mkdir(parents=True, exist_ok=False)
    for sub in RUN_SUBDIRS:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    meta = {
        "run_id": run_id,
        "source_hash": source_hash,
        "git_commit": git_commit,
        "descriptive_tag": descriptive_tag,
    }
    atomic_write_json(run_dir / "config" / "run_meta.json", meta)
    atomic_write_json(run_dir / "config" / "config_payload.json", config_payload)
    return run_dir


def write_run_config(run_dir: Any, config: Dict[str, Any]) -> Path:
    run_dir = Path(run_dir)
    path = run_dir / "config" / "training_config.json"
    atomic_write_json(path, config)
    return path


def write_training_curves(run_dir: Any, curves: Dict[str, Any]) -> Path:
    run_dir = Path(run_dir)
    path = run_dir / "training_curves" / "curves.json"
    atomic_write_json(path, curves)
    _write_curves_csv(run_dir / "training_curves" / "curves.csv", curves)
    return path


def _write_curves_csv(path: Path, curves: Dict[str, Any]) -> None:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not curves:
        return
    rows: Dict[int, Dict[str, Any]] = {}
    for key, series in curves.items():
        if isinstance(series, (list, tuple)):
            for i, v in enumerate(series):
                rows.setdefault(i, {})[key] = v
    if not rows:
        return
    fieldnames = sorted({k for r in rows.values() for k in r.keys()})
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for i in sorted(rows):
                writer.writerow(rows[i])
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def write_final_metrics(run_dir: Any, metrics: Dict[str, Any]) -> Path:
    run_dir = Path(run_dir)
    path = run_dir / "final_metrics" / "final_metrics.json"
    atomic_write_json(path, metrics)
    return path
