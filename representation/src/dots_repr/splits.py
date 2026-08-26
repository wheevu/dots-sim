"""Leakage-safe dataset splitting.

Two strategies, both of which NEVER split a trajectory or a (seed, lineage)
group:

  * ``seed``        -- allocate whole *seeds* to splits (used when the dataset
                       has >= 3 distinct seeds). Each (seed, lineage) stays
                       together by construction.
  * ``lineage_fallback`` -- when there are fewer than 3 seeds, allocate whole
                       *(seed, lineage)* groups to splits.

A generation-holdout helper is also provided: early/middle generations train,
later generations test, with overlapping lineages reported explicitly as
*intentional generation-transfer analysis*, never as IID.
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa

from . import io as _io


# --------------------------------------------------------------------------- #
# Grouping helpers
# --------------------------------------------------------------------------- #
def _group_by_seed(table: pa.Table) -> List[dict]:
    tid = table.column("trajectory_id").to_numpy()
    seed = table.column("seed").to_numpy()
    uniq, inv = np.unique(tid, return_inverse=True)
    out: Dict[int, List[int]] = {}
    for idx, t in enumerate(uniq):
        m = inv == idx
        s = int(seed[m][0])
        out.setdefault(s, []).append(int(t))
    groups = [
        {"seed": s, "lineage": None, "trajectory_ids": sorted(ids), "n": len(ids)}
        for s, ids in sorted(out.items())
    ]
    return groups


def _group_by_seed_lineage(table: pa.Table) -> List[dict]:
    tid = table.column("trajectory_id").to_numpy()
    seed = table.column("seed").to_numpy()
    lin = table.column("lineage").to_numpy()
    uniq, inv = np.unique(tid, return_inverse=True)
    t_seed, t_lin = {}, {}
    for idx, t in enumerate(uniq):
        m = inv == idx
        t_seed[t] = int(seed[m][0])
        t_lin[t] = int(lin[m][0])
    out: Dict[Tuple[int, int], List[int]] = {}
    for t in uniq:
        key = (t_seed[t], t_lin[t])
        out.setdefault(key, []).append(int(t))
    groups = [
        {"seed": s, "lineage": l, "trajectory_ids": sorted(ids), "n": len(ids)}
        for (s, l), ids in sorted(out.items())
    ]
    return groups


def _allocate(groups: List[dict], fractions: Tuple[float, float, float]) -> Dict[str, List[dict]]:
    """Deterministically assign whole groups to splits.

    Sorts groups by (size desc, seed asc, lineage asc) for stability, then
    fills train until the cumulative trajectory count reaches the train
    boundary, then val, leaving the rest for test. Always leaves at least one
    group for val and one for test when enough groups exist.
    """
    gs = sorted(groups, key=lambda g: (-g["n"], g["seed"], _lin_key(g)))
    total = sum(g["n"] for g in gs)
    b1 = fractions[0] * total
    b2 = (fractions[0] + fractions[1]) * total
    splits = {"train": [], "val": [], "test": []}
    cum = 0
    for i, g in enumerate(gs):
        remaining = len(gs) - i - 1
        if cum < b1 and remaining >= 2:
            splits["train"].append(g)
            cum += g["n"]
            continue
        if cum < b2 and remaining >= 1:
            splits["val"].append(g)
            cum += g["n"]
            continue
        splits["test"].append(g)
        cum += g["n"]
    return splits


def _lin_key(g: dict):
    return -1 if g.get("lineage") is None else g["lineage"]


# --------------------------------------------------------------------------- #
# Manifest construction
# --------------------------------------------------------------------------- #
def build_split_manifest(
    table_or_source,
    *,
    random_seed: int = 0,
    fractions: Sequence[float] = (0.7, 0.15, 0.15),
    strategy: str = "seed_lineage",
) -> dict:
    """Build a leakage-safe split manifest for ``table_or_source``."""
    if isinstance(table_or_source, pa.Table):
        table = table_or_source
        fingerprint = _io._table_fingerprint(table)
    else:
        bundle = _io.load_dataset(table_or_source)
        table = bundle.table
        fingerprint = bundle.fingerprint

    fractions = tuple(float(f) for f in fractions)
    if len(fractions) != 3:
        raise ValueError("fractions must have exactly three entries")
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1.0, got {sum(fractions)}")

    seeds = sorted(set(int(x) for x in table.column("seed").to_numpy().tolist()))

    if strategy == "seed_lineage":
        if len(seeds) >= 3:
            groups = _group_by_seed(table)
            strat = "seed"
        else:
            groups = _group_by_seed_lineage(table)
            strat = "lineage_fallback"
    elif strategy == "seed":
        groups = _group_by_seed(table)
        strat = "seed"
    elif strategy == "lineage_fallback":
        groups = _group_by_seed_lineage(table)
        strat = "lineage_fallback"
    else:
        raise ValueError(f"unknown strategy {strategy!r}")

    splits = _allocate(groups, fractions)

    # Exact trajectory id lists per split (sorted).
    split_ids = {
        k: sorted(t for g in v for t in g["trajectory_ids"]) for k, v in splits.items()
    }
    seed_lineage_groups = [
        {
            "seed": g["seed"],
            "lineage": g["lineage"],
            "trajectory_ids": g["trajectory_ids"],
            "n_trajectories": g["n"],
        }
        for g in (
            _group_by_seed_lineage(table)
            if strat == "lineage_fallback"
            else _group_by_seed(table)
        )
    ]

    audit = _leakage_audit(splits, split_ids)

    manifest = {
        "source": "dots-repr-split-manifest",
        "version": 1,
        "strategy": strat,
        "requested_strategy": strategy,
        "random_seed": int(random_seed),
        "fractions": list(fractions),
        "table_fingerprint": fingerprint,
        "seed_lineage_groups": seed_lineage_groups,
        "splits": {
            k: {
                "trajectory_ids": split_ids[k],
                "n_trajectories": len(split_ids[k]),
                "seed_lineage_groups": [
                    {"seed": g["seed"], "lineage": g["lineage"]} for g in v
                ],
            }
            for k, v in splits.items()
        },
        "leakage_audit": audit,
    }
    return manifest


def _leakage_audit(splits: Dict[str, List[dict]], split_ids: Dict[str, List[int]]) -> dict:
    sets = {k: set(v) for k, v in split_ids.items()}
    group_keys = {
        k: set((g["seed"], g["lineage"]) for g in v) for k, v in splits.items()
    }
    overlap = {
        "train_val": len(sets["train"] & sets["val"]),
        "train_test": len(sets["train"] & sets["test"]),
        "val_test": len(sets["val"] & sets["test"]),
    }
    group_overlap = {
        "train_val": len(group_keys["train"] & group_keys["val"]),
        "train_test": len(group_keys["train"] & group_keys["test"]),
        "val_test": len(group_keys["val"] & group_keys["test"]),
    }
    note = (
        "No trajectory and no (seed, lineage) group appears in more than one split. "
        "Splits are grouped, not IID."
    )
    return {
        "overlapping_trajectories": overlap,
        "overlapping_seed_lineage_groups": group_overlap,
        "all_zero": all(v == 0 for v in overlap.values())
        and all(v == 0 for v in group_overlap.values()),
        "note": note,
    }


# --------------------------------------------------------------------------- #
# Atomic save / load
# --------------------------------------------------------------------------- #
def save_split_manifest(manifest: dict, path: str) -> None:
    path = str(path)
    data = json.dumps(manifest, indent=2, sort_keys=False)
    directory = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def load_split_manifest(path: str) -> dict:
    with open(str(path)) as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# Generation holdout (deliberate, non-IID)
# --------------------------------------------------------------------------- #
def build_generation_holdout_manifest(
    table_or_source,
    *,
    holdout_generations: int = 1,
    random_seed: int = 0,
    table_fingerprint: Optional[str] = None,
) -> dict:
    """Train on early/middle generations, test on the last ``holdout_generations``.

    Lineages are intentionally allowed to overlap between train and test; this is
    reported as generation-transfer analysis, NEVER as an IID split.
    """
    if isinstance(table_or_source, pa.Table):
        table = table_or_source
        fp = table_fingerprint or _io._table_fingerprint(table)
    else:
        bundle = _io.load_dataset(table_or_source)
        table = bundle.table
        fp = table_fingerprint or bundle.fingerprint

    gens = sorted(set(int(x) for x in table.column("generation").to_numpy().tolist()))
    if holdout_generations < 1 or holdout_generations >= len(gens):
        raise ValueError(
            f"holdout_generations must be in [1, {len(gens) - 1}] for "
            f"{len(gens)} generations"
        )
    test_gens = set(gens[-holdout_generations:])

    tid = table.column("trajectory_id").to_numpy()
    gen = table.column("generation").to_numpy()
    lin = table.column("lineage").to_numpy()
    uniq, inv = np.unique(tid, return_inverse=True)

    train_ids: List[int] = []
    test_ids: List[int] = []
    train_lins = set()
    test_lins = set()
    for idx, t in enumerate(uniq):
        m = inv == idx
        g = int(gen[m][0])
        l = int(lin[m][0])
        if g in test_gens:
            test_ids.append(int(t))
            test_lins.add(l)
        else:
            train_ids.append(int(t))
            train_lins.add(l)

    overlap = sorted(train_lins & test_lins)

    return {
        "source": "dots-repr-generation-holdout",
        "version": 1,
        "strategy": "generation_holdout",
        "random_seed": int(random_seed),
        "table_fingerprint": fp,
        "holdout_generations": int(holdout_generations),
        "test_generations": sorted(test_gens),
        "train_generation_count": len(gens) - holdout_generations,
        "test_generation_count": holdout_generations,
        "train_trajectory_ids": sorted(train_ids),
        "test_trajectory_ids": sorted(test_ids),
        "overlapping_lineages": overlap,
        "note": (
            "Generation holdout is non-IID by design: later generations are the "
            "evolutionary descendants of earlier ones, so lineages intentionally "
            "overlap. Use it for generation-transfer analysis, not for estimating "
            "IID generalisation."
        ),
    }
