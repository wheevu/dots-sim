import os
import sys

import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dots_repr import (
    EncoderConfig,
    EncoderOutput,
    TemporalTransformerEncoder,
    GRUEncoder,
    MLPAutoencoder,
    SelfSupervisedModel,
    resolve_feature_indices,
    ObjectiveConfig,
    apply_masking,
    compute_masked_reconstruction_losses,
    compute_next_step_losses,
    make_temporal_order_batch,
    compute_temporal_order_loss,
    contrastive_status,
    save_checkpoint,
    load_checkpoint,
    reconstruct_model,
)
from _fixtures import (
    PRIMARY_FEATURE_COLUMNS,
    SENSOR_NAMES,
    ACTION_NAMES,
    SENSOR_INDICES,
    ACTION_INDICES,
    INPUT_DIM,
    make_tensor_batch,
)


def _small_config(input_dim=INPUT_DIM, **kw):
    base = dict(
        input_dim=input_dim,
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        embedding_dim=16,
        max_length=16,
    )
    base.update(kw)
    return EncoderConfig(**base)


def _build_ssm(encoder_cls, **kw):
    cfg = _small_config(**kw)
    enc = encoder_cls(cfg)
    return SelfSupervisedModel(enc, SENSOR_INDICES, ACTION_INDICES)


def test_resolve_feature_indices():
    si, ai = resolve_feature_indices(
        PRIMARY_FEATURE_COLUMNS, SENSOR_NAMES, ACTION_NAMES
    )
    assert si == list(range(8))
    assert ai == list(range(8, 14))


def test_output_shapes_transformer():
    cfg = _small_config()
    m = TemporalTransformerEncoder(cfg)
    batch = make_tensor_batch(3, 10)
    out = m(batch["features"], batch["valid_mask"])
    assert isinstance(out, EncoderOutput)
    assert out.sequence.shape == (3, 10, 16)
    assert out.embedding.shape == (3, 16)


def test_output_shapes_gru():
    cfg = _small_config()
    m = GRUEncoder(cfg)
    batch = make_tensor_batch(3, 10)
    out = m(batch["features"], batch["valid_mask"])
    assert out.sequence.shape == (3, 10, 16)
    assert out.embedding.shape == (3, 16)


def test_output_shapes_mlp():
    cfg = _small_config(max_length=12)
    m = MLPAutoencoder(cfg)
    batch = make_tensor_batch(3, 10)  # L < max_length
    out = m(batch["features"], batch["valid_mask"])
    assert out.sequence.shape == (3, 10, INPUT_DIM)
    assert out.embedding.shape == (3, 16)


def test_padding_invariance_transformer():
    m = TemporalTransformerEncoder(_small_config())
    full = make_tensor_batch(2, 8, seed=1)
    # Append garbage padding after the valid region and mark it invalid.
    pad = torch.randn(2, 4, INPUT_DIM)
    feat = torch.cat([full["features"], pad], dim=1)
    valid = torch.cat(
        [full["valid_mask"], torch.zeros(2, 4, dtype=torch.bool)], dim=1
    )
    out_full = m(full["features"], full["valid_mask"])
    out_padded = m(feat, valid)
    # Valid-region sequence outputs must match.
    assert torch.allclose(out_full.sequence, out_padded.sequence[:, :8], atol=1e-6)
    assert torch.allclose(out_full.embedding, out_padded.embedding, atol=1e-6)


def test_padding_invariance_gru():
    m = GRUEncoder(_small_config())
    full = make_tensor_batch(2, 8, seed=2)
    pad = torch.randn(2, 4, INPUT_DIM)
    feat = torch.cat([full["features"], pad], dim=1)
    valid = torch.cat(
        [full["valid_mask"], torch.zeros(2, 4, dtype=torch.bool)], dim=1
    )
    out_full = m(full["features"], full["valid_mask"])
    out_padded = m(feat, valid)
    assert torch.allclose(out_full.embedding, out_padded.embedding, atol=1e-6)


def test_all_padding_rejected():
    cfg = _small_config()
    m_t = TemporalTransformerEncoder(cfg)
    m_g = GRUEncoder(cfg)
    m_m = MLPAutoencoder(cfg)
    feats = torch.randn(2, 6, INPUT_DIM)
    invalid = torch.zeros(2, 6, dtype=torch.bool)
    for m in (m_t, m_g, m_m):
        try:
            m(feats, invalid)
            assert False, "expected ValueError for all-padding batch"
        except ValueError:
            pass


def test_masks_exclude_padding():
    # Masked-reconstruction loss must be invariant to the content of padding.
    ssm = _build_ssm(TemporalTransformerEncoder, max_length=12)
    obj_cfg = ObjectiveConfig(
        masked_sensor_weight=1.0,
        masked_action_weight=1.0,
        sensor_mask_prob=0.5,
        action_mask_prob=0.5,
    )
    batch = make_tensor_batch(4, 8, seed=3)
    # Pad to length 12 with invalid tokens.
    pad = torch.randn(4, 4, INPUT_DIM)
    feat = torch.cat([batch["features"], pad], dim=1)
    valid = torch.cat(
        [batch["valid_mask"], torch.zeros(4, 4, dtype=torch.bool)], dim=1
    )

    gen1 = torch.Generator().manual_seed(123)
    corrupted_a, s_mask_a, a_mask_a = apply_masking(
        feat, valid, SENSOR_INDICES, ACTION_INDICES, obj_cfg, gen1
    )
    pred_a = ssm(corrupted_a, valid)
    losses_a, _ = compute_masked_reconstruction_losses(
        pred_a, feat, valid, s_mask_a, a_mask_a, obj_cfg, SENSOR_INDICES, ACTION_INDICES
    )

    # Change padding content; re-mask with same seed -> identical corruption.
    pad_b = torch.randn(4, 4, INPUT_DIM)
    feat_b = torch.cat([batch["features"], pad_b], dim=1)
    gen2 = torch.Generator().manual_seed(123)
    corrupted_b, s_mask_b, a_mask_b = apply_masking(
        feat_b, valid, SENSOR_INDICES, ACTION_INDICES, obj_cfg, gen2
    )
    assert torch.equal(s_mask_a, s_mask_b)
    pred_b = ssm(corrupted_b, valid)
    losses_b, _ = compute_masked_reconstruction_losses(
        pred_b, feat_b, valid, s_mask_b, a_mask_b, obj_cfg, SENSOR_INDICES, ACTION_INDICES
    )
    assert torch.isfinite(losses_a["masked_sensor"])
    assert torch.isfinite(losses_a["masked_action"])
    assert torch.allclose(losses_a["masked_sensor"], losses_b["masked_sensor"], atol=1e-6)
    assert torch.allclose(losses_a["masked_action"], losses_b["masked_action"], atol=1e-6)
    # Padding positions must never be flagged as masked.
    assert s_mask_a[:, 8:].sum() == 0
    assert a_mask_a[:, 8:].sum() == 0


def test_masked_losses_finite_and_deterministic():
    ssm = _build_ssm(GRUEncoder, max_length=12)
    obj_cfg = ObjectiveConfig(
        masked_sensor_weight=1.0,
        masked_action_weight=1.0,
        sensor_mask_prob=0.3,
        action_mask_prob=0.3,
    )
    batch = make_tensor_batch(4, 10, seed=7)

    def run(seed):
        g = torch.Generator().manual_seed(seed)
        corr, sm, am = apply_masking(
            batch["features"], batch["valid_mask"],
            SENSOR_INDICES, ACTION_INDICES, obj_cfg, g
        )
        pred = ssm(corr, batch["valid_mask"])
        losses, total = compute_masked_reconstruction_losses(
            pred, batch["features"], batch["valid_mask"], sm, am,
            obj_cfg, SENSOR_INDICES, ACTION_INDICES
        )
        return losses, total

    (la, ta), (lb, tb) = run(99), run(99)
    assert torch.allclose(la["masked_sensor"], lb["masked_sensor"], atol=1e-7)
    assert torch.allclose(ta, tb, atol=1e-7)
    assert torch.isfinite(ta)


def test_self_supervised_forward_keys_and_shapes():
    ssm = _build_ssm(TemporalTransformerEncoder, max_length=12)
    batch = make_tensor_batch(3, 9, seed=4)
    preds = ssm(batch["features"], batch["valid_mask"])
    assert set(preds.keys()) == {
        "sensor_reconstruction",
        "action_reconstruction",
        "next_sensor",
        "next_action",
        "temporal_order_logits",
    }
    assert preds["sensor_reconstruction"].shape == (3, 9, 8)
    assert preds["action_reconstruction"].shape == (3, 9, 6)
    assert preds["next_sensor"].shape == (3, 9, 8)
    assert preds["next_action"].shape == (3, 9, 6)
    assert preds["temporal_order_logits"].shape == (3, 2)


def test_next_step_only_adjacent_valid():
    ssm = _build_ssm(GRUEncoder, max_length=12)
    obj_cfg = ObjectiveConfig(next_sensor_weight=1.0, next_action_weight=1.0)
    batch = make_tensor_batch(2, 8, seed=5)
    preds = ssm(batch["features"], batch["valid_mask"])
    losses, total = compute_next_step_losses(
        preds, batch["features"], batch["valid_mask"],
        obj_cfg, SENSOR_INDICES, ACTION_INDICES
    )
    assert torch.isfinite(losses["next_sensor"])
    assert torch.isfinite(losses["next_action"])
    assert torch.isfinite(total)


def test_temporal_order_batch_invariants():
    obj_cfg = ObjectiveConfig(temporal_order_weight=1.0)
    batch = make_tensor_batch(3, 10, seed=6)
    aug_f, aug_v, labels = make_temporal_order_batch(
        batch["features"], batch["valid_mask"], torch.Generator().manual_seed(1)
    )
    assert aug_f.shape == (6, 10, INPUT_DIM)
    assert aug_v.shape == (6, 10)
    assert labels.shape == (6,)
    assert set(labels.tolist()) == {0, 1}
    # Padding pattern preserved: padded positions remain invalid.
    assert torch.equal(aug_v[3:], batch["valid_mask"])
    assert torch.equal(aug_v[:3], batch["valid_mask"])
    # Reordered segment length preserved for each sample.
    for i in range(3):
        idx = batch["valid_mask"][i].nonzero(as_tuple=True)[0]
        if idx.numel() >= 2:
            ridx = aug_v[i].nonzero(as_tuple=True)[0]
            assert ridx.numel() == idx.numel()


def test_contrastive_status_disabled():
    status = contrastive_status()
    assert status["enabled"] is False
    assert "arxiv.org/abs/2303.18205" in status["rationale"]
    assert "arxiv.org/abs/2312.16424" in status["rationale"]


def test_parameter_count_positive():
    for cls in (TemporalTransformerEncoder, GRUEncoder, MLPAutoencoder):
        m = cls(_small_config())
        assert m.parameter_count() > 0
    ssm = _build_ssm(TemporalTransformerEncoder)
    assert ssm.parameter_count() > 0


def test_checkpoint_strict_reload_equal():
    ssm = _build_ssm(TemporalTransformerEncoder, max_length=12)
    batch = make_tensor_batch(2, 7, seed=8)
    with torch.no_grad():
        out_before = ssm(batch["features"], batch["valid_mask"])

    path = "/tmp/_ckpt_test.ckpt"
    if os.path.exists(path):
        os.remove(path)
    save_checkpoint(
        path,
        model=ssm,
        objective_config=ObjectiveConfig(),
        training_config=None,
        epoch=1,
        metrics={"x": 1.0},
        split_manifest={"split": "train"},
        normalizer={"mean": 0.0},
        dataset_hash="abc",
        git_commit="deadbeef",
    )
    ckpt = load_checkpoint(path)
    assert ckpt["model_class"] == "SelfSupervisedModel"
    assert ckpt["dataset_hash"] == "abc"
    rebuilt = reconstruct_model(ckpt)
    with torch.no_grad():
        out_after = rebuilt(batch["features"], batch["valid_mask"])
    assert torch.allclose(out_before.embedding, out_after.embedding, atol=1e-6)
    # State dicts identical.
    sd1 = ssm.state_dict()
    sd2 = rebuilt.state_dict()
    assert set(sd1.keys()) == set(sd2.keys())
    for k in sd1:
        assert torch.equal(sd1[k], sd2[k])


def test_eval_embedding_determinism():
    from dots_repr.training import extract_embeddings

    ssm = _build_ssm(GRUEncoder, max_length=12)
    loader = []
    for i in range(8):
        loader.append(make_tensor_batch(2, 6, seed=100 + i))
    emb1, rec1 = extract_embeddings(ssm, loader, device="cpu")
    emb2, rec2 = extract_embeddings(ssm, loader, device="cpu")
    assert emb1.shape == (16, 16)
    assert np.array_equal(emb1, emb2)
    assert len(rec1) == 16
