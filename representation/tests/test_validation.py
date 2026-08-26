import math

import numpy as np
import pyarrow as pa
import pytest

import dots_repr as d
from dots_repr import validate_dataset, ValidationReport, DatasetValidationError
from dots_repr.schema import FROZEN_SCHEMA

FIXTURE = None


def fixture_path():
    import os

    return os.path.join(os.path.dirname(__file__), "fixtures", "tiny.arrow")


# --------------------------------------------------------------------------- #
# Small-table builder for negative tests
# --------------------------------------------------------------------------- #
def _default_row(tid, seed, gen, lin, dot, step, L, **kw):
    row = {
        "schema_version": d.SCHEMA_VERSION,
        "trajectory_id": tid,
        "experiment": "x",
        "environment_id": "e",
        "seed": seed,
        "generation": gen,
        "lineage": lin,
        "dot_id": dot,
        "timestep": step,
        "trajectory_step": step,
        "is_trajectory_start": step == 1,
        "is_trajectory_end": step == L,
        "censored": False,
        "alive": step != L,
        "cause_of_death": 1 if step == L else 0,
    }
    for c in d.SENSOR_COLUMNS:
        row[c] = 0.0
    for c in d.ACTION_COLUMNS:
        row[c] = 0.0
    for c in ["position_x", "position_y", "velocity_x", "velocity_y", "heading", "energy"]:
        row[c] = 1.0 if c == "energy" else 0.0
    row["age"] = step - 1
    for c in d.GENOME_COLUMNS:
        row[c] = 1.0
    row["signal_emitted"] = 0.0
    for c in d.EVENT_COLUMNS:
        row[c] = 0
    for c in ["nearby_count", "nearby_social_count"]:
        row[c] = 0
    for c in ["nearby_mean_distance", "nearby_min_distance", "nearby_mean_energy", "nearby_mean_signal"]:
        row[c] = 0.0
    row.update(kw)
    return row


def _table(rows):
    cols = {k: [r[k] for r in rows] for k in rows[0]}
    return pa.table(cols).cast(FROZEN_SCHEMA)


def _valid_two_traj():
    rows = []
    for step in range(1, 4):  # traj 1, L=3
        rows.append(_default_row(1, 0, 0, 0, 1, step, 3))
    for step in range(1, 3):  # traj 2, L=2
        rows.append(_default_row(2, 1, 0, 1, 2, step, 2))
    return _table(rows)


# --------------------------------------------------------------------------- #
# Positive
# --------------------------------------------------------------------------- #
def test_fixture_loads_and_validates():
    bundle = d.load_dataset(fixture_path())
    assert bundle.table.num_rows > 0
    report = validate_dataset(bundle)
    assert isinstance(report, ValidationReport)
    assert report.ok, report.errors
    assert report.row_count == bundle.table.num_rows
    assert report.trajectory_count == 30
    assert report.feature_columns == list(d.PRIMARY_FEATURE_COLUMNS)


def test_valid_small_table_passes():
    report = validate_dataset(_valid_two_traj())
    assert report.ok, report.errors


def test_report_to_dict_roundtrip():
    report = validate_dataset(_valid_two_traj())
    dd = report.to_dict()
    assert dd["ok"] is True
    assert dd["row_count"] == 5
    assert "feature_columns" in dd


# --------------------------------------------------------------------------- #
# Negative
# --------------------------------------------------------------------------- #
def test_empty_dataset_is_error():
    empty = pa.table(
        {name: pa.array([], type=FROZEN_SCHEMA.field(name).type) for name in FROZEN_SCHEMA.names},
        schema=FROZEN_SCHEMA,
    )
    report = validate_dataset(empty)
    assert not report.ok
    assert any("empty" in e.lower() for e in report.errors)


def test_missing_column_is_error():
    t = _valid_two_traj()
    t2 = t.drop_columns(["energy"])
    report = validate_dataset(t2)
    assert not report.ok
    assert any("energy" in e for e in report.errors)


def test_noncontiguous_steps_is_error():
    rows = []
    for step in [1, 3]:  # gap: missing step 2
        rows.append(_default_row(1, 0, 0, 0, 1, step, 3 if step == 3 else 2))
    # fix end flag to last present step
    rows[-1]["is_trajectory_end"] = True
    rows[-1]["alive"] = False
    rows[-1]["cause_of_death"] = 1
    report = validate_dataset(_table(rows))
    assert not report.ok
    assert any("contiguous" in e for e in report.errors)


def test_duplicate_keys_is_error():
    rows = [_default_row(1, 0, 0, 0, 1, 1, 2), _default_row(1, 0, 0, 0, 1, 1, 2)]
    report = validate_dataset(_table(rows))
    assert not report.ok
    assert any("duplicate" in e.lower() for e in report.errors)


def test_bad_end_semantics_is_error():
    # end row alive=True but censored=False (not a valid horizon end)
    rows = [
        _default_row(1, 0, 0, 0, 1, 1, 2),
        _default_row(1, 0, 0, 0, 1, 2, 2, alive=True, censored=False, cause_of_death=0),
    ]
    report = validate_dataset(_table(rows))
    assert not report.ok
    assert any("horizon" in e or "censored" in e for e in report.errors)


def test_nonfinite_input_is_error():
    rows = []
    for step in range(1, 3):
        kw = {"sensor_food_sin": math.inf} if step == 1 else {}
        rows.append(_default_row(1, 0, 0, 0, 1, step, 2, **kw))
    report = validate_dataset(_table(rows))
    assert not report.ok
    assert any("non-finite" in e for e in report.errors)


def test_constant_attr_violation_is_error():
    rows = [
        _default_row(1, 0, 0, 0, 1, 1, 2),
        _default_row(1, 999, 0, 0, 1, 2, 2),  # seed changed mid-trajectory
    ]
    report = validate_dataset(_table(rows))
    assert not report.ok
    assert any("not constant" in e for e in report.errors)


def test_raise_on_error():
    with pytest.raises(DatasetValidationError):
        validate_dataset(_table([_default_row(1, 999, 0, 0, 1, 1, 2)]), raise_on_error=True)
