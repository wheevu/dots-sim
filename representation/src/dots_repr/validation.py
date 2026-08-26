"""Dataset validation.

:func:`validate_dataset` produces a :class:`ValidationReport` covering:

  * required columns present with compatible types,
  * finite continuous inputs,
  * unique ``(trajectory_id, trajectory_step)``,
  * contiguous steps starting at 1,
  * exactly one start/end flag per trajectory, at the endpoints,
  * no rows after the end flag,
  * constant ``seed/generation/lineage/dot_id/experiment`` within a trajectory,
  * horizon/death end semantics,
  * empty data is an explicit error.

Deterministic and side-effect free.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pyarrow as pa

from .schema import (
    COLUMN_CATEGORY,
    FLOAT_COLUMNS,
    PRIMARY_FEATURE_COLUMNS,
    REQUIRED_COLUMNS,
    TRAJECTORY_CONST_COLUMNS,
    category_ok,
)
from . import io as _io


class DatasetValidationError(ValueError):
    """Raised by :func:`validate_dataset` when ``raise_on_error=True``."""


@dataclass
class ValidationReport:
    ok: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    row_count: int = 0
    trajectory_count: int = 0
    feature_columns: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "row_count": self.row_count,
            "trajectory_count": self.trajectory_count,
            "feature_columns": list(self.feature_columns),
        }


def _segments(tid_sorted: np.ndarray):
    """Yield (start, end) index pairs for contiguous trajectory_id runs."""
    change = np.empty(len(tid_sorted), dtype=bool)
    change[0] = True
    change[1:] = tid_sorted[1:] != tid_sorted[:-1]
    starts = np.flatnonzero(change)
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(tid_sorted)
        yield int(tid_sorted[s]), int(s), int(e)


def validate_dataset(source, *, raise_on_error: bool = False) -> ValidationReport:
    bundle = _io.load_dataset(source)
    table = bundle.table
    report = ValidationReport(feature_columns=list(PRIMARY_FEATURE_COLUMNS))
    errors = report.errors
    warnings = report.warnings

    n = table.num_rows
    report.row_count = n
    if n == 0:
        errors.append("dataset is empty (zero rows)")
        report.ok = False
        if raise_on_error:
            raise DatasetValidationError("; ".join(errors))
        return report

    schema = table.schema
    present = set(schema.names)

    # 1. Required columns present.
    for col in REQUIRED_COLUMNS:
        if col not in present:
            errors.append(f"missing required column: {col}")
    if errors:
        report.ok = False
        if raise_on_error:
            raise DatasetValidationError("; ".join(errors))
        return report

    # 2. Required column types compatible.
    for col in REQUIRED_COLUMNS:
        ft = schema.field(col).type
        cat = COLUMN_CATEGORY[col]
        if not category_ok(ft, cat):
            errors.append(
                f"column {col!r} has type {ft} incompatible with required {cat}"
            )

    # 3. Finite continuous inputs.
    for col in FLOAT_COLUMNS:
        if col not in present:
            continue
        arr = table.column(col).to_numpy(zero_copy_only=False)
        if not np.all(np.isfinite(arr)):
            bad = int(np.count_nonzero(~np.isfinite(arr)))
            errors.append(f"column {col!r} has {bad} non-finite value(s)")

    if errors:
        report.ok = False
        if raise_on_error:
            raise DatasetValidationError("; ".join(errors))
        return report

    # Group into trajectories (table is sorted by seed,gen,dot,timestep; within a
    # trajectory rows are in timestep order == trajectory_step order).
    tid = table.column("trajectory_id").to_numpy()
    order = np.argsort(tid, kind="stable")
    stid = tid[order]

    step = table.column("trajectory_step").to_numpy()[order]
    start_flag = table.column("is_trajectory_start").to_numpy(zero_copy_only=False)[order]
    end_flag = table.column("is_trajectory_end").to_numpy(zero_copy_only=False)[order]
    alive = table.column("alive").to_numpy(zero_copy_only=False)[order]
    censored = table.column("censored").to_numpy(zero_copy_only=False)[order]
    cause = table.column("cause_of_death").to_numpy()[order]

    const_cols = {}
    for c in TRAJECTORY_CONST_COLUMNS:
        const_cols[c] = table.column(c).to_numpy()[order]

    traj_count = 0
    for t_id, s, e in _segments(stid):
        traj_count += 1
        seg_steps = step[s:e]
        L = e - s
        expected = np.arange(1, L + 1)
        if not np.array_equal(seg_steps, expected):
            errors.append(
                f"trajectory {t_id}: steps must be contiguous starting at 1; "
                f"got start={int(seg_steps[0]) if L else 'NA'} len={L}"
            )
            continue

        # constant attributes within trajectory
        for c in TRAJECTORY_CONST_COLUMNS:
            seg = const_cols[c][s:e]
            if not np.all(seg == seg[0]):
                errors.append(
                    f"trajectory {t_id}: column {c!r} is not constant within trajectory"
                )

        # start/end flags: exactly one each, at the endpoints
        n_start = int(np.count_nonzero(start_flag[s:e]))
        n_end = int(np.count_nonzero(end_flag[s:e]))
        if n_start != 1 or not bool(start_flag[s]):
            errors.append(
                f"trajectory {t_id}: expected exactly one is_trajectory_start at step 1 "
                f"(found {n_start})"
            )
        if n_end != 1 or not bool(end_flag[e - 1]):
            errors.append(
                f"trajectory {t_id}: expected exactly one is_trajectory_end at last step "
                f"(found {n_end})"
            )

        # no rows after end -> end is last step (guaranteed by step contiguity)
        # horizon / death semantics on the end row
        end_alive = bool(alive[e - 1])
        end_censored = bool(censored[e - 1])
        end_cause = int(cause[e - 1])
        if end_alive:
            # horizon end: dot still alive => censored must be true
            if not end_censored:
                errors.append(
                    f"trajectory {t_id}: end row alive=True must have censored=True (horizon)"
                )
        else:
            # death end: must carry a real cause (1..3), and not be censored
            if end_cause not in (1, 2, 3):
                errors.append(
                    f"trajectory {t_id}: end row alive=False requires cause_of_death in "
                    f"1..3, got {end_cause}"
                )
            if end_censored:
                errors.append(
                    f"trajectory {t_id}: end row alive=False must have censored=False"
                )

    report.trajectory_count = traj_count

    # Duplicate (trajectory_id, trajectory_step) across the whole table.
    # (Per-trajectory contiguity already implies uniqueness, but verify globally.)
    dup = _check_duplicate_keys(tid, step)
    if dup:
        errors.append(f"found {dup} duplicate (trajectory_id, trajectory_step) pair(s)")

    if errors:
        report.ok = False
    else:
        report.ok = True

    if raise_on_error and errors:
        raise DatasetValidationError("; ".join(errors))
    return report


def _check_duplicate_keys(tid: np.ndarray, step: np.ndarray) -> int:
    if tid.shape[0] == 0:
        return 0
    order = np.lexsort((step, tid))
    sk = np.stack([tid, step], axis=1)[order]
    dup_mask = (sk[1:, 0] == sk[:-1, 0]) & (sk[1:, 1] == sk[:-1, 1])
    return int(np.count_nonzero(dup_mask))
