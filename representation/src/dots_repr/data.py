"""Trajectory windowing for sequence modelling.

:class:`TrajectoryWindowDataset` turns a transitions table (restricted to a set
of allowed trajectory ids) into fixed-length windows. It never crosses a
trajectory boundary, supports variable-length lives with right padding, derives
movement deltas that reset at each trajectory start, and returns a dict of
tensors per window.

Padding is performed in normalised space, so padded tokens are exactly 0 and
``valid_mask`` marks real tokens. No NaN/inf can reach the model.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pyarrow as pa
import torch

from .normalization import Normalizer, movement_deltas
from .schema import DELTA_COLUMNS, PRIMARY_FEATURE_COLUMNS


class TrajectoryWindowDataset:
    def __init__(
        self,
        table: pa.Table,
        allowed_trajectory_ids: Sequence[Union[int, np.integer]],
        window_length: int,
        stride: int = 1,
        normalizer: Optional[Normalizer] = None,
        prefix_fraction: Optional[float] = None,
        one_window_per_trajectory: bool = False,
    ) -> None:
        if window_length < 1:
            raise ValueError("window_length must be >= 1")
        if stride < 1:
            raise ValueError("stride must be >= 1")
        if prefix_fraction is not None:
            if prefix_fraction not in (0.1, 0.25, 0.5, 1.0):
                raise ValueError(
                    "prefix_fraction must be one of {0.1, 0.25, 0.5, 1.0}"
                )

        self.window_length = int(window_length)
        self.stride = int(stride)
        self.normalizer = normalizer
        self.prefix_fraction = prefix_fraction
        self.one_window_per_trajectory = bool(one_window_per_trajectory)
        self.feature_columns = (
            list(normalizer.feature_columns) if normalizer is not None
            else list(PRIMARY_FEATURE_COLUMNS)
        )

        allowed = set(str(x) for x in allowed_trajectory_ids)
        tids = table.column("trajectory_id").to_numpy()
        mask = np.isin(tids.astype(str), np.array(sorted(allowed), dtype=str))
        self.table = table.filter(pa.array(mask))

        self._trajectories: List[dict] = []
        self.windows: List[Dict] = []
        self._build()

    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        table = self.table
        F = len(self.feature_columns)
        N = table.num_rows
        col_pos = {name: j for j, name in enumerate(self.feature_columns)}

        X = np.zeros((N, F), dtype=np.float64)
        for name in self.feature_columns:
            if name in DELTA_COLUMNS:
                continue
            X[:, col_pos[name]] = table.column(name).to_numpy(
                zero_copy_only=False
            ).astype(np.float64)
        if any(c in DELTA_COLUMNS for c in self.feature_columns):
            d = movement_deltas(table)
            if "movement_delta_x" in col_pos:
                X[:, col_pos["movement_delta_x"]] = d["movement_delta_x"]
            if "movement_delta_y" in col_pos:
                X[:, col_pos["movement_delta_y"]] = d["movement_delta_y"]

        if self.normalizer is not None:
            for name in self.feature_columns:
                j = col_pos[name]
                X[:, j] = self.normalizer.normalize(X[:, j], name)

        # Group by trajectory (table already sorted; within-traj rows contiguous
        # in original order).
        tids = table.column("trajectory_id").to_numpy()
        order = np.argsort(tids, kind="stable")
        stid = tids[order]
        change = np.empty(N, dtype=bool)
        change[0] = True
        change[1:] = stid[1:] != stid[:-1]
        starts = np.flatnonzero(change)

        seeds = table.column("seed").to_numpy()
        gens = table.column("generation").to_numpy()
        lins = table.column("lineage").to_numpy()
        dots = table.column("dot_id").to_numpy()
        steps_all = table.column("trajectory_step").to_numpy()

        for i in range(len(starts)):
            s = int(starts[i])
            e = int(starts[i + 1]) if i + 1 < len(starts) else N
            seg_order = order[s:e]
            L = e - s
            self._trajectories.append(
                {
                    "trajectory_id": str(stid[s]),
                    "seed": int(seeds[seg_order][0]),
                    "generation": int(gens[seg_order][0]),
                    "lineage": int(lins[seg_order][0]),
                    "dot_id": int(dots[seg_order][0]),
                    "X": X[seg_order].astype(np.float32),
                    "steps": steps_all[seg_order].astype(np.int64),
                    "length": L,
                }
            )

        self._build_windows()

    # ------------------------------------------------------------------ #
    def _prefix_indices(self, L: int):
        frac = self.prefix_fraction
        prefix_len = int(math.ceil(frac * L))
        prefix_len = max(1, min(prefix_len, L))
        if prefix_len <= self.window_length:
            return list(range(prefix_len)), prefix_len
        # Uniform subsample so all of the prefix contributes.
        idx = np.linspace(0, prefix_len - 1, self.window_length)
        rows = [int(round(v)) for v in idx]
        rows = [min(max(r, 0), prefix_len - 1) for r in rows]
        return rows, self.window_length

    def _build_windows(self) -> None:
        windows: List[Dict] = []
        WL = self.window_length
        for ti, t in enumerate(self._trajectories):
            L = t["length"]
            if self.one_window_per_trajectory:
                if self.prefix_fraction is not None:
                    rows, real = self._prefix_indices(L)
                else:
                    start = max(0, L - WL)
                    rows = list(range(start, L))
                    real = L - start
                windows.append({"ti": ti, "rows": rows, "real": real})
            elif self.prefix_fraction is not None:
                rows, real = self._prefix_indices(L)
                windows.append({"ti": ti, "rows": rows, "real": real})
            else:
                for st in range(0, L, self.stride):
                    end = st + WL
                    if end <= L:
                        rows = list(range(st, end))
                        real = WL
                    else:
                        rows = list(range(st, L))
                        real = L - st
                    windows.append({"ti": ti, "rows": rows, "real": real})
        self.windows = windows

    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict:
        w = self.windows[idx]
        t = self._trajectories[w["ti"]]
        L = t["length"]
        WL = self.window_length
        F = t["X"].shape[1]
        real = w["real"]
        rows = w["rows"]

        feat = np.zeros((WL, F), dtype=np.float32)
        mask = np.zeros(WL, dtype=bool)
        steps = np.zeros(WL, dtype=np.int64)

        feat[:real] = t["X"][rows]
        mask[:real] = True
        steps[:real] = t["steps"][rows]

        rows_arr = np.asarray(rows, dtype=np.int64)
        observed_fraction = real / L if L > 0 else 0.0

        return {
            "features": torch.from_numpy(feat),
            "valid_mask": torch.from_numpy(mask),
            "trajectory_step": torch.from_numpy(steps),
            "trajectory_id": t["trajectory_id"],
            "seed": t["seed"],
            "generation": t["generation"],
            "lineage": t["lineage"],
            "dot_id": t["dot_id"],
            "window_start": int(rows_arr[0]) if real > 0 else 0,
            "observed_fraction": observed_fraction,
        }


def collate_windows(batch: List[Dict]) -> Dict:
    """Collate a list of window dicts into batched tensors + metadata."""
    features = torch.stack([b["features"] for b in batch], 0)  # [B, L, F]
    valid_mask = torch.stack([b["valid_mask"] for b in batch], 0)  # [B, L]
    traj_step = torch.stack([b["trajectory_step"] for b in batch], 0)  # [B, L]

    meta_keys = [
        "trajectory_id",
        "seed",
        "generation",
        "lineage",
        "dot_id",
        "window_start",
        "observed_fraction",
    ]
    meta = {k: [b[k] for b in batch] for k in meta_keys}
    return {
        "features": features,
        "valid_mask": valid_mask,
        "trajectory_step": traj_step,
        **meta,
    }
