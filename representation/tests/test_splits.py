import json

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

import dots_repr as d
from dots_repr import (
    build_split_manifest,
    build_generation_holdout_manifest,
    save_split_manifest,
    load_split_manifest,
)


@pytest.fixture(scope="module")
def bundle():
    import os

    path = os.path.join(os.path.dirname(__file__), "fixtures", "tiny.arrow")
    return d.load_dataset(path)


def _all_traj_ids(table):
    return sorted(int(x) for x in set(table.column("trajectory_id").to_numpy().tolist()))


# --------------------------------------------------------------------------- #
def test_seed_strategy_and_no_overlap(bundle):
    manifest = build_split_manifest(bundle.table)
    assert manifest["strategy"] == "seed"
    splits = manifest["splits"]
    tr = set(splits["train"]["trajectory_ids"])
    va = set(splits["val"]["trajectory_ids"])
    te = set(splits["test"]["trajectory_ids"])
    # no trajectory overlap
    assert not (tr & va)
    assert not (tr & te)
    assert not (va & te)
    # union recovers everything
    assert tr | va | te == set(_all_traj_ids(bundle.table))
    # each split non-empty
    assert tr and va and te
    # leakage audit is clean
    assert manifest["leakage_audit"]["all_zero"] is True
    assert manifest["leakage_audit"]["overlapping_trajectories"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }


def test_deterministic(bundle):
    m1 = build_split_manifest(bundle.table)
    m2 = build_split_manifest(bundle.table)
    assert json.dumps(m1, sort_keys=True) == json.dumps(m2, sort_keys=True)


def test_no_seed_lineage_group_overlap(bundle):
    manifest = build_split_manifest(bundle.table)
    # groups are whole seeds here; no (seed, lineage) leaks either
    go = manifest["leakage_audit"]["overlapping_seed_lineage_groups"]
    assert go == {"train_val": 0, "train_test": 0, "val_test": 0}


def test_lineage_fallback_strategy(bundle):
    manifest = build_split_manifest(bundle.table, strategy="lineage_fallback")
    assert manifest["strategy"] == "lineage_fallback"
    splits = manifest["splits"]
    tr = set(splits["train"]["trajectory_ids"])
    va = set(splits["val"]["trajectory_ids"])
    te = set(splits["test"]["trajectory_ids"])
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert tr | va | te == set(_all_traj_ids(bundle.table))
    assert manifest["leakage_audit"]["all_zero"] is True


def test_auto_fallback_with_few_seeds(bundle):
    table = bundle.table
    mask = pc.is_in(table.column("seed"), pa.array([0, 1]))
    sub = table.filter(mask)
    manifest = build_split_manifest(sub)
    assert manifest["strategy"] == "lineage_fallback"
    assert manifest["leakage_audit"]["all_zero"] is True


def test_save_load_roundtrip(bundle, tmp_path):
    manifest = build_split_manifest(bundle.table)
    p = tmp_path / "split.json"
    save_split_manifest(manifest, str(p))
    loaded = load_split_manifest(str(p))
    assert json.dumps(manifest, sort_keys=True) == json.dumps(loaded, sort_keys=True)


def test_generation_holdout(bundle):
    table = bundle.table
    manifest = build_generation_holdout_manifest(table, holdout_generations=1)
    assert manifest["strategy"] == "generation_holdout"
    train = set(manifest["train_trajectory_ids"])
    test = set(manifest["test_trajectory_ids"])
    assert not (train & test)
    assert train | test == set(_all_traj_ids(table))
    assert manifest["test_generations"] == [2]
    # lineages intentionally overlap (non-IID)
    assert manifest["overlapping_lineages"]
    assert "non-IID" in manifest["note"]
