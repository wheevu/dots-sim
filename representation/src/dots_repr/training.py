"""Deterministic training, checkpointing orchestration, and embedding export.

Targets commodity / T4-class GPUs with compact defaults. CPU is fully supported.
Everything that touches randomness is seeded via :func:`seed_everything` and the
training loop draws mask/order augmentations from an explicit ``torch.Generator``
so runs are reproducible. See https://docs.pytorch.org/docs/stable/notes/randomness.html.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from . import objectives as obj
from .checkpoints import save_checkpoint
from .models import EncoderConfig, SelfSupervisedModel
from . import runs


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python/NumPy/PyTorch (and CUDA) and force deterministic algorithms."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@dataclass
class TrainingConfig:
    seed: int
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float = 0.0
    device: str = "auto"
    num_workers: int = 0
    grad_clip: Optional[float] = 1.0
    eval_every: int = 1


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _as_batch(batch, device: str):
    features = batch["features"]
    valid_mask = batch["valid_mask"]
    if not torch.is_tensor(features):
        features = torch.as_tensor(features, dtype=torch.float32)
    if not torch.is_tensor(valid_mask):
        valid_mask = torch.as_tensor(valid_mask, dtype=torch.bool)
    features = features.to(device)
    valid_mask = valid_mask.to(device)
    while features.dim() > 3 and features.shape[1] == 1:
        features = features.squeeze(1)
    while valid_mask.dim() > 2 and valid_mask.shape[1] == 1:
        valid_mask = valid_mask.squeeze(1)
    return features, valid_mask


def _run_epoch(
    model: SelfSupervisedModel,
    loader: Iterable[Dict[str, Any]],
    objective_config: obj.ObjectiveConfig,
    sensor_indices: Sequence[int],
    action_indices: Sequence[int],
    generator: torch.Generator,
    device: str,
    *,
    train: bool,
    optimizer: Optional[torch.optim.Optimizer],
    grad_clip: Optional[float],
) -> Dict[str, float]:
    """Run one epoch; returns aggregate loss components and throughput counts."""
    model.train(train)
    comp_sums: Dict[str, float] = {}
    comp_counts: Dict[str, int] = {}
    examples = 0
    valid_tokens = 0

    def _accum(name: str, value: torch.Tensor):
        v = float(value.detach().item())
        comp_sums[name] = comp_sums.get(name, 0.0) + v
        comp_counts[name] = comp_sums.get(name, 0)  # placeholder, recomputed below

    need_masked = (
        objective_config.masked_sensor_weight > 0
        or objective_config.masked_action_weight > 0
    )
    need_next = (
        objective_config.next_sensor_weight > 0
        or objective_config.next_action_weight > 0
    )
    need_order = objective_config.temporal_order_weight > 0

    with torch.set_grad_enabled(train):
        for batch in loader:
            features, valid_mask = _as_batch(batch, device)
            b, length, _ = features.shape
            examples += b
            valid_tokens += int(valid_mask.sum().item())

            parts: Dict[str, torch.Tensor] = {}
            total = torch.zeros((), device=device)

            if need_masked:
                corrupted, s_mask, a_mask = obj.apply_masking(
                    features,
                    valid_mask,
                    sensor_indices,
                    action_indices,
                    objective_config,
                    generator,
                )
                pred_c = model(corrupted, valid_mask)
                ml, mtotal = obj.compute_masked_reconstruction_losses(
                    pred_c,
                    features,
                    valid_mask,
                    s_mask,
                    a_mask,
                    objective_config,
                    sensor_indices,
                    action_indices,
                )
                parts.update(ml)
                total = total + mtotal

            if need_next:
                pred_n = model(features, valid_mask)
                nl, ntotal = obj.compute_next_step_losses(
                    pred_n,
                    features,
                    valid_mask,
                    objective_config,
                    sensor_indices,
                    action_indices,
                )
                parts.update(nl)
                total = total + ntotal

            if need_order:
                aug_f, aug_v, labels = obj.make_temporal_order_batch(
                    features, valid_mask, generator
                )
                pred_o = model(aug_f, aug_v)
                ol, ototal = obj.compute_temporal_order_loss(
                    pred_o, labels, objective_config
                )
                parts.update(ol)
                total = total + ototal

            if train:
                if not torch.isfinite(total):
                    raise RuntimeError(
                        f"Non-finite training loss detected: {float(total.item())}. "
                        "Aborting training."
                    )
                if float(total.item()) < 0.0:
                    raise RuntimeError(
                        f"Negative training loss detected: {float(total.item())}. "
                        "Aborting training."
                    )
                optimizer.zero_grad()
                total.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), grad_clip
                    )
                optimizer.step()

            # Accumulate components.
            for k, v in parts.items():
                fv = float(v.detach().item())
                comp_sums[k] = comp_sums.get(k, 0.0) + fv
                comp_counts[k] = comp_counts.get(k, 0) + 1
            comp_sums["_total"] = comp_sums.get("_total", 0.0) + float(
                total.detach().item()
            )
            comp_counts["_total"] = comp_counts.get("_total", 0) + 1

    out = {
        "examples": float(examples),
        "valid_tokens": float(valid_tokens),
    }
    for k in list(comp_sums.keys()):
        if k == "_total":
            out["total"] = comp_sums[k] / max(1, comp_counts[k])
        else:
            out[k] = comp_sums[k] / max(1, comp_counts[k])
    return out


def train_model(
    model: SelfSupervisedModel,
    train_loader: Iterable[Dict[str, Any]],
    val_loader: Iterable[Dict[str, Any]],
    objective_config: obj.ObjectiveConfig,
    training_config: TrainingConfig,
    run_dir: Any,
    model_config: Any,
    split_manifest: Any,
    normalizer: Any,
    dataset_manifest_or_hash: Any,
) -> Dict[str, Any]:
    """Train a self-supervised model and write all run artifacts.

    ``run_dir`` must already be a freshly created (immutable) directory, e.g. via
    :func:`runs.create_immutable_run`. Writes: training config, training curves
    (JSON + CSV), final metrics (JSON), and best/final checkpoints.
    """
    obj.validate_objective_config(objective_config)
    seed_everything(training_config.seed, deterministic=True)
    device = _resolve_device(training_config.device)
    run_dir = Path(run_dir)

    model = model.to(device)
    sensor_indices = list(model.sensor_indices)
    action_indices = list(model.action_indices)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.lr,
        weight_decay=training_config.weight_decay,
    )

    train_gen = torch.Generator().manual_seed(training_config.seed)
    eval_gen = torch.Generator().manual_seed(training_config.seed + 1)

    param_count = model.parameter_count()
    start_time = time.time()

    curves: Dict[str, List[Any]] = {"epoch": []}
    best_val_total = float("inf")
    best_epoch = -1
    last_val_total = float("nan")
    last_train_total = float("nan")

    for epoch in range(1, training_config.epochs + 1):
        train_stats = _run_epoch(
            model,
            train_loader,
            objective_config,
            sensor_indices,
            action_indices,
            train_gen,
            device,
            train=True,
            optimizer=optimizer,
            grad_clip=training_config.grad_clip,
        )
        last_train_total = train_stats.get("total", float("nan"))

        do_eval = val_loader is not None and (
            epoch % max(1, training_config.eval_every) == 0
        )
        if do_eval:
            val_stats = _run_epoch(
                model,
                val_loader,
                objective_config,
                sensor_indices,
                action_indices,
                eval_gen,
                device,
                train=False,
                optimizer=None,
                grad_clip=None,
            )
            last_val_total = val_stats.get("total", float("nan"))
        else:
            val_stats = None

        curves["epoch"].append(epoch)
        curves.setdefault("train_total", []).append(last_train_total)
        if val_stats is not None:
            curves.setdefault("val_total", []).append(last_val_total)
        for k, v in train_stats.items():
            if k in ("examples", "valid_tokens", "total"):
                continue
            curves.setdefault(f"train_{k}", []).append(v)
        if val_stats is not None:
            for k, v in val_stats.items():
                if k in ("examples", "valid_tokens", "total"):
                    continue
                curves.setdefault(f"val_{k}", []).append(v)

        # Best checkpoint tracking (lower val total is better).
        if val_stats is not None and last_val_total < best_val_total:
            best_val_total = last_val_total
            best_epoch = epoch
            save_checkpoint(
                run_dir / "checkpoints" / "best.ckpt",
                model=model,
                objective_config=objective_config,
                training_config=training_config,
                optimizer=optimizer,
                epoch=epoch,
                metrics={"val_total": last_val_total, "train_total": last_train_total},
                split_manifest=split_manifest,
                normalizer=normalizer,
                dataset_manifest=(
                    dataset_manifest_or_hash
                    if not isinstance(dataset_manifest_or_hash, str)
                    else None
                ),
                dataset_hash=(
                    dataset_manifest_or_hash
                    if isinstance(dataset_manifest_or_hash, str)
                    else None
                ),
                git_commit=None,
            )

    wall_clock = time.time() - start_time
    peak_mem = (
        torch.cuda.max_memory_allocated() / (1024 * 1024)
        if device == "cuda" and torch.cuda.is_available()
        else 0.0
    )

    # Final checkpoint always written.
    save_checkpoint(
        run_dir / "checkpoints" / "final.ckpt",
        model=model,
        objective_config=objective_config,
        training_config=training_config,
        optimizer=optimizer,
        epoch=training_config.epochs,
        metrics={"val_total": last_val_total, "train_total": last_train_total},
        split_manifest=split_manifest,
        normalizer=normalizer,
        dataset_manifest=(
            dataset_manifest_or_hash
            if not isinstance(dataset_manifest_or_hash, str)
            else None
        ),
        dataset_hash=(
            dataset_manifest_or_hash
            if isinstance(dataset_manifest_or_hash, str)
            else None
        ),
        git_commit=None,
    )

    # Artifacts.
    runs.write_run_config(run_dir, _config_to_serializable(training_config, model_config))
    runs.write_training_curves(run_dir, curves)

    final_metrics = {
        "device": device,
        "epochs": training_config.epochs,
        "batch_size": training_config.batch_size,
        "param_count": param_count,
        "wall_clock_seconds": wall_clock,
        "peak_gpu_memory_mb": peak_mem,
        "best_epoch": best_epoch,
        "best_val_loss": (None if best_epoch < 0 else best_val_total),
        "final_val_loss": (None if val_loader is None else last_val_total),
        "final_train_loss": last_train_total,
        "examples_per_sec": (
            (train_stats["examples"] / wall_clock) if wall_clock > 0 else 0.0
        ),
        "valid_tokens_per_sec": (
            (train_stats["valid_tokens"] / wall_clock) if wall_clock > 0 else 0.0
        ),
        "contrastive_status": obj.contrastive_status(),
    }
    runs.write_final_metrics(run_dir, final_metrics)

    result = dict(final_metrics)
    result["run_dir"] = str(run_dir)
    result["curves"] = curves
    return result


def _config_to_serializable(training_config: TrainingConfig, model_config: Any):
    out = {"training": asdict(training_config), "model": None}
    if isinstance(model_config, dict):
        out["model"] = model_config
    elif hasattr(model_config, "config_dict"):
        out["model"] = model_config.config_dict()
    elif hasattr(model_config, "asdict"):
        out["model"] = asdict(model_config)
    return out


def extract_embeddings(
    model: torch.nn.Module,
    loader: Iterable[Dict[str, Any]],
    device: str = "cpu",
) -> "tuple[np.ndarray, List[Dict[str, Any]]]":
    """Extract deterministic embeddings and per-sample metadata records.

    Runs in ``eval()`` with ``no_grad()``. The forward pass uses clean features
    (no masking), so repeated calls in eval mode yield identical embeddings for
    the same ordered loader.
    """
    model = model.to(device)
    model.eval()
    all_emb: List[np.ndarray] = []
    records: List[Dict[str, Any]] = []

    with torch.no_grad():
        for batch in loader:
            features, valid_mask = _as_batch(batch, device)
            out = model(features, valid_mask)
            emb = (out.embedding if hasattr(out, "embedding") else model.encoder(features, valid_mask).embedding).detach().cpu().numpy()
            all_emb.append(emb)
            b = features.shape[0]
            meta = batch.get("metadata", None)
            for i in range(b):
                rec: Dict[str, Any] = {"index": len(records)}
                if meta is not None:
                    try:
                        rec["metadata"] = meta[i]
                    except Exception:
                        rec["metadata"] = meta
                for key in ("trajectory_id", "seed", "generation", "lineage", "dot_id", "window_start", "observed_fraction"):
                    if key in batch:
                        value = batch[key]
                        rec[key] = value[i] if isinstance(value, (list, tuple)) else value[i].item() if torch.is_tensor(value) else value
                records.append(rec)

    if all_emb:
        embeddings = np.concatenate(all_emb, axis=0)
    else:
        embeddings = np.zeros((0, 0), dtype=np.float32)
    return embeddings, records
