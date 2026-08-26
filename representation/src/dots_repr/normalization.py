"""Feature normalisation, fitted on TRAIN trajectories only.

:class:`Normalizer` fits mean/std per feature column using float64
accumulation, with a std floor and constant-feature handling. It is fitted
exclusively on ``trajectory_ids`` passed in (the train split), so no test
information can leak into the statistics.

Movement deltas are derived per trajectory (first step delta = 0) and treated
as ordinary feature columns during fitting/transform. Padding stays exactly
zero after transform because the dataset pads in normalised space and the
normalizer never produces NaN/inf.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Sequence, Union

import numpy as np
import pyarrow as pa

from .schema import DELTA_COLUMNS, PRIMARY_FEATURE_COLUMNS


def movement_deltas(table: pa.Table) -> Dict[str, np.ndarray]:
    """Compute per-trajectory movement deltas from position columns.

    Returns ``{'movement_delta_x': ..., 'movement_delta_y': ...}`` aligned to the
    table row order. The first step of every trajectory has delta 0; subsequent
    steps are ``pos[t] - pos[t-1]``. Sorted table order (seed,gen,dot,timestep)
    makes within-trajectory rows contiguous and correctly ordered.
    """
    tid = table.column("trajectory_id").to_numpy()
    x = table.column("position_x").to_numpy(zero_copy_only=False).astype(np.float64)
    y = table.column("position_y").to_numpy(zero_copy_only=False).astype(np.float64)

    order = np.argsort(tid, kind="stable")
    stid = tid[order]
    sx = x[order]
    sy = y[order]

    dx = np.zeros(len(stid), dtype=np.float64)
    dy = np.zeros(len(stid), dtype=np.float64)
    change = np.empty(len(stid), dtype=bool)
    change[0] = True
    change[1:] = stid[1:] != stid[:-1]
    starts = np.flatnonzero(change)
    for i in range(len(starts)):
        s = starts[i]
        e = starts[i + 1] if i + 1 < len(starts) else len(stid)
        dx[s + 1 : e] = sx[s + 1 : e] - sx[s : e - 1]
        dy[s + 1 : e] = sy[s + 1 : e] - sy[s : e - 1]

    out_dx = np.empty(len(stid), dtype=np.float64)
    out_dy = np.empty(len(stid), dtype=np.float64)
    out_dx[order] = dx
    out_dy[order] = dy
    return {"movement_delta_x": out_dx, "movement_delta_y": out_dy}


class Normalizer:
    """Per-column (mean, std) normaliser fitted on train trajectories only."""

    def __init__(
        self,
        feature_columns: Sequence[str] = PRIMARY_FEATURE_COLUMNS,
        std_floor: float = 1e-8,
    ) -> None:
        self.feature_columns = list(feature_columns)
        self.std_floor = float(std_floor)
        self.params: Dict[str, List[float]] = {}

    # -- fitting ----------------------------------------------------------- #
    def fit(
        self,
        table: pa.Table,
        trajectory_ids: Sequence[Union[int, np.integer]],
        feature_columns: Sequence[str] = None,
    ) -> "Normalizer":
        if feature_columns is not None:
            self.feature_columns = list(feature_columns)

        allowed = set(int(x) for x in trajectory_ids)
        tids = table.column("trajectory_id").to_numpy()
        mask = np.isin(tids, np.array(sorted(allowed), dtype=tids.dtype))
        sub = table.filter(pa.array(mask))

        arrays: Dict[str, np.ndarray] = {}
        for name in self.feature_columns:
            if name in DELTA_COLUMNS:
                if "movement_delta_x" not in arrays:
                    d = movement_deltas(sub)
                    arrays["movement_delta_x"] = d["movement_delta_x"]
                    arrays["movement_delta_y"] = d["movement_delta_y"]
                continue
            arrays[name] = sub.column(name).to_numpy(zero_copy_only=False).astype(np.float64)

        for name in self.feature_columns:
            v = arrays[name]
            mean = float(np.mean(v))
            std = float(np.std(v))
            if not np.isfinite(std) or std < self.std_floor:
                # constant feature: map everything to 0
                self.params[name] = [mean, 1.0]
            else:
                self.params[name] = [mean, std]
        return self

    # -- transform --------------------------------------------------------- #
    def normalize(self, values, name: str) -> np.ndarray:
        if name not in self.params:
            raise KeyError(f"column {name!r} was not fitted")
        mean, std = self.params[name]
        out = (np.asarray(values, dtype=np.float64) - mean) / std
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def __call__(self, values, name: str) -> np.ndarray:
        return self.normalize(values, name)

    # -- (de)serialisation ------------------------------------------------- #
    def to_dict(self) -> dict:
        return {
            "feature_columns": list(self.feature_columns),
            "std_floor": self.std_floor,
            "params": {k: [m, s] for k, (m, s) in self.params.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Normalizer":
        n = cls(feature_columns=d["feature_columns"], std_floor=d.get("std_floor", 1e-8))
        n.params = {k: [float(m), float(s)] for k, (m, s) in d["params"].items()}
        return n

    def to_json(self, path: str) -> None:
        with open(str(path), "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "Normalizer":
        with open(str(path)) as f:
            return cls.from_dict(json.load(f))
