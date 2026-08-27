import os

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
import torch

import dots_repr as d
from dots_repr import TrajectoryWindowDataset, collate_windows, Normalizer, movement_deltas

DELTA_X = d.PRIMARY_FEATURE_COLUMNS.index("movement_delta_x")
DELTA_Y = d.PRIMARY_FEATURE_COLUMNS.index("movement_delta_y")


@pytest.fixture(scope="module")
def bundle():
    path = os.path.join(os.path.dirname(__file__), "fixtures", "tiny.arrow")
    return d.load_dataset(path)


@pytest.fixture(scope="module")
def split(bundle):
    tids = sorted(set(bundle.table.column("trajectory_id").to_pylist()))
    cut = max(1, len(tids) // 2)
    return {"splits": {"train": {"trajectory_ids": tids[:cut]}, "val": {"trajectory_ids": tids[cut:]}, "test": {"trajectory_ids": tids[cut:]}}}


def _short_tid(table):
    tids = table.column("trajectory_id").to_numpy()
    uniq, counts = np.unique(tids, return_counts=True)
    return int(uniq[int(np.argmin(counts))])


def _max_len_tid(table):
    tids = table.column("trajectory_id").to_numpy()
    uniq, counts = np.unique(tids, return_counts=True)
    return int(uniq[int(np.argmax(counts))])


# --------------------------------------------------------------------------- #
def test_fixture_loads(bundle):
    assert bundle.table.num_rows == 146
    assert len(bundle.fingerprint) == 32
    # deterministic fingerprint
    b2 = d.load_dataset(
        os.path.join(os.path.dirname(__file__), "fixtures", "tiny.arrow")
    )
    assert b2.fingerprint == bundle.fingerprint


def test_window_shapes_and_types(bundle, split):
    train_ids = split["splits"]["train"]["trajectory_ids"]
    norm = Normalizer().fit(bundle.table, train_ids)
    ds = TrajectoryWindowDataset(
        bundle.table, train_ids, window_length=8, stride=1, normalizer=norm
    )
    assert len(ds) > 0
    sample = ds[0]
    assert sample["features"].shape == (8, len(d.PRIMARY_FEATURE_COLUMNS))
    assert sample["features"].dtype == torch.float32
    assert sample["valid_mask"].shape == (8,)
    assert sample["valid_mask"].dtype == torch.bool
    assert sample["trajectory_step"].shape == (8,)
    assert sample["trajectory_step"].dtype == torch.int64
    assert "trajectory_id" in sample and "observed_fraction" in sample


def test_no_nan_inf(bundle, split):
    train_ids = split["splits"]["train"]["trajectory_ids"]
    norm = Normalizer().fit(bundle.table, train_ids)
    ds = TrajectoryWindowDataset(
        bundle.table, train_ids, window_length=8, stride=2, normalizer=norm
    )
    for s in ds:
        assert torch.isfinite(s["features"]).all()


def test_masking_padding(bundle):
    short = _short_tid(bundle.table)
    ds = TrajectoryWindowDataset(
        bundle.table, [short], window_length=8, one_window_per_trajectory=True
    )
    assert len(ds) == 1
    s = ds[0]
    real = int(s["valid_mask"].sum())
    # one-step trajectory -> exactly one real token
    assert real == 1
    # padding tokens are exactly zero
    assert s["features"][~s["valid_mask"]].abs().sum() == 0


def test_no_cross_boundary(bundle, split):
    train_ids = split["splits"]["train"]["trajectory_ids"]
    norm = Normalizer().fit(bundle.table, train_ids)
    ds = TrajectoryWindowDataset(
        bundle.table, train_ids, window_length=8, stride=1, normalizer=norm
    )
    for s in ds:
        real = int(s["valid_mask"].sum())
        assert real <= 8
        # padding is zero
        assert s["features"][~s["valid_mask"]].abs().sum() == 0
        # window does not exceed its trajectory length
        L = real / s["observed_fraction"] if s["observed_fraction"] > 0 else real
        assert s["window_start"] + real <= L + 1e-6
        # real tokens carry a positive (>=1) step
        steps = s["trajectory_step"][s["valid_mask"]]
        assert int(steps.min()) >= 1


def test_delta_reset(bundle):
    # raw movement delta must be 0 at every trajectory start
    table = bundle.table
    tids = table.column("trajectory_id").to_numpy()
    uniq = np.unique(tids)
    for tid in uniq:
        mask = pc.is_in(table.column("trajectory_id"), pa.array([int(tid)]))
        sub = table.filter(mask)
        deltas = movement_deltas(sub)
        assert deltas["movement_delta_x"][0] == 0.0
        assert deltas["movement_delta_y"][0] == 0.0


def test_train_only_normalization(bundle, split):
    table = bundle.table
    train_ids = split["splits"]["train"]["trajectory_ids"]
    test_ids = (
        split["splits"]["val"]["trajectory_ids"]
        + split["splits"]["test"]["trajectory_ids"]
    )
    norm = Normalizer().fit(table, train_ids)
    params_a = norm.to_dict()["params"]

    # Inject extreme values into TEST-only rows.
    col = table.column("sensor_food_sin").to_numpy(zero_copy_only=False).copy()
    mask = pc.is_in(table.column("trajectory_id"), pa.array(test_ids)).to_numpy()
    col[mask] = 1e9
    modified = table.set_column(
        table.schema.get_field_index("sensor_food_sin"), "sensor_food_sin", pa.array(col)
    )

    norm2 = Normalizer().fit(modified, train_ids)
    params_b = norm2.to_dict()["params"]
    # Train-only stats are identical despite extreme test values.
    assert params_a == params_b


def test_prefix_uniform_subsample(bundle):
    tid = _max_len_tid(bundle.table)
    L = int(
        np.count_nonzero(
            bundle.table.column("trajectory_id").to_numpy() == tid
        )
    )
    assert L > 3
    ds = TrajectoryWindowDataset(
        bundle.table, [tid], window_length=3, prefix_fraction=1.0
    )
    s = ds[0]
    real = int(s["valid_mask"].sum())
    assert real == 3  # no padding in subsample mode
    assert s["valid_mask"].all()
    rows = s["trajectory_step"].tolist()
    # uniform coverage: starts at step 1 and reaches the last step
    assert rows[0] == 1
    assert rows[-1] == L
    assert rows == sorted(rows)


def test_prefix_padding(bundle):
    short = _short_tid(bundle.table)
    ds = TrajectoryWindowDataset(
        bundle.table, [short], window_length=8, prefix_fraction=0.5
    )
    s = ds[0]
    real = int(s["valid_mask"].sum())
    assert real >= 1
    assert s["features"][~s["valid_mask"]].abs().sum() == 0


def test_collate(bundle, split):
    train_ids = split["splits"]["train"]["trajectory_ids"]
    norm = Normalizer().fit(bundle.table, train_ids)
    ds = TrajectoryWindowDataset(
        bundle.table, train_ids, window_length=8, stride=4, normalizer=norm
    )
    batch = [ds[i] for i in range(min(4, len(ds)))]
    collated = collate_windows(batch)
    assert collated["features"].shape == (len(batch), 8, len(d.PRIMARY_FEATURE_COLUMNS))
    assert collated["valid_mask"].shape == (len(batch), 8)
    assert len(collated["trajectory_id"]) == len(batch)
    assert len(collated["observed_fraction"]) == len(batch)
