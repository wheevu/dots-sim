import os
import sys
import tempfile

import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dots_repr import (
    EncoderConfig,
    TemporalTransformerEncoder,
    SelfSupervisedModel,
    ObjectiveConfig,
    TrainingConfig,
    train_model,
    extract_embeddings,
    seed_everything,
    contrastive_status,
)
from dots_repr import runs as runslib
from _fixtures import SENSOR_INDICES, ACTION_INDICES, INPUT_DIM, make_loader, make_tensor_batch


def _tiny_model():
    cfg = EncoderConfig(
        input_dim=INPUT_DIM,
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        embedding_dim=16,
        max_length=16,
    )
    enc = TemporalTransformerEncoder(cfg)
    return SelfSupervisedModel(enc, SENSOR_INDICES, ACTION_INDICES)


def _tiny_objective():
    return ObjectiveConfig(
        masked_sensor_weight=1.0,
        masked_action_weight=1.0,
        temporal_order_weight=1.0,
        next_sensor_weight=0.0,
        next_action_weight=0.0,
        sensor_mask_prob=0.2,
        action_mask_prob=0.2,
    )


def _fresh_run_dir():
    root = tempfile.mkdtemp(prefix="dotstest_")
    rd = runslib.create_immutable_run(
        root,
        config_payload={"tag": "test"},
        source_hash="testhash",
        git_commit="abc123",
    )
    return rd


def test_all_zero_weights_rejected():
    obj = ObjectiveConfig(
        masked_sensor_weight=0.0,
        masked_action_weight=0.0,
        temporal_order_weight=0.0,
    )
    raised = False
    try:
        obj.validate()
    except ValueError:
        raised = True
    assert raised


def test_cpu_tiny_training_writes_artifacts():
    seed_everything(0)
    model = _tiny_model()
    train_loader = make_loader(n=8, length=10, batch_size=4, seed=1)
    val_loader = make_loader(n=8, length=10, batch_size=4, seed=2)
    obj_cfg = _tiny_objective()
    train_cfg = TrainingConfig(
        seed=0,
        epochs=2,
        batch_size=4,
        lr=1e-2,
        weight_decay=0.0,
        device="cpu",
        num_workers=0,
        grad_clip=1.0,
        eval_every=1,
    )
    rd = _fresh_run_dir()
    result = train_model(
        model,
        train_loader,
        val_loader,
        obj_cfg,
        train_cfg,
        rd,
        model_config=model.config_dict(),
        split_manifest={"train": "a", "val": "b"},
        normalizer={"mean": 0.0},
        dataset_manifest_or_hash="datahash",
    )

    assert result["device"] == "cpu"
    assert result["param_count"] > 0
    assert result["peak_gpu_memory_mb"] == 0.0
    assert result["wall_clock_seconds"] >= 0.0
    assert np.isfinite(result["final_train_loss"])
    assert np.isfinite(result["final_val_loss"])

    # Required artifacts exist.
    for p in [
        rd / "checkpoints" / "best.ckpt",
        rd / "checkpoints" / "final.ckpt",
        rd / "training_curves" / "curves.json",
        rd / "training_curves" / "curves.csv",
        rd / "final_metrics" / "final_metrics.json",
        rd / "config" / "training_config.json",
    ]:
        assert p.exists(), f"missing artifact: {p}"
    # All subdirectories present.
    for sub in runslib.RUN_SUBDIRS:
        assert (rd / sub).is_dir(), f"missing subdir {sub}"

    # Curves recorded per epoch.
    curves = result["curves"]
    assert curves["epoch"] == [1, 2]
    assert len(curves["train_total"]) == 2
    assert "contrastive_status" in result


def test_training_deterministic():
    def run_once():
        seed_everything(0)
        model = _tiny_model()
        train_loader = make_loader(n=8, length=10, batch_size=4, seed=1)
        val_loader = make_loader(n=8, length=10, batch_size=4, seed=2)
        train_cfg = TrainingConfig(
            seed=0,
            epochs=2,
            batch_size=4,
            lr=1e-2,
            device="cpu",
            eval_every=1,
        )
        rd = _fresh_run_dir()
        res = train_model(
            model,
            train_loader,
            val_loader,
            _tiny_objective(),
            train_cfg,
            rd,
            model_config=model.config_dict(),
            split_manifest=None,
            normalizer=None,
            dataset_manifest_or_hash="h",
        )
        return res["final_train_loss"], res["final_val_loss"]

    a, b = run_once()
    c, d = run_once()
    assert np.allclose(a, c, atol=1e-6), f"{a} vs {c}"
    assert np.allclose(b, d, atol=1e-6), f"{b} vs {d}"


def test_nonfinite_loss_fails():
    seed_everything(0)
    model = _tiny_model()
    # A loader whose first batch contains NaN features.
    good = make_tensor_batch(4, 8, seed=1)
    bad = make_tensor_batch(4, 8, seed=2)
    bad["features"] = torch.full_like(bad["features"], float("nan"))
    loader = [bad, good]
    val_loader = [good]
    train_cfg = TrainingConfig(
        seed=0, epochs=1, batch_size=4, lr=1e-2, device="cpu"
    )
    rd = _fresh_run_dir()
    failed = False
    try:
        train_model(
            model,
            loader,
            val_loader,
            _tiny_objective(),
            train_cfg,
            rd,
            model_config=model.config_dict(),
            split_manifest=None,
            normalizer=None,
            dataset_manifest_or_hash="h",
        )
    except RuntimeError as e:
        failed = True
        assert "finite" in str(e).lower() or "non-finite" in str(e).lower()
    assert failed, "expected non-finite loss to raise RuntimeError"


def test_extract_embeddings_after_training():
    seed_everything(0)
    model = _tiny_model()
    val_loader = make_loader(n=12, length=9, batch_size=3, seed=5)
    emb, records = extract_embeddings(model, val_loader, device="cpu")
    assert emb.shape == (12, 16)
    assert len(records) == 12
    assert "metadata" in records[0]


def test_runs_refuses_existing():
    root = tempfile.mkdtemp(prefix="dotstest_refuse_")
    rd1 = runslib.create_immutable_run(
        root, {"x": 1}, source_hash="same", git_commit=None
    )
    assert rd1.exists()
    refused = False
    try:
        runslib.create_immutable_run(
            root, {"x": 1}, source_hash="same", git_commit=None
        )
    except FileExistsError:
        refused = True
    assert refused
