"""Frozen column schema and feature allowlist for dots-sim trajectories.

This module is the single source of truth for:
  * the required Arrow columns and their expected types,
  * the primary model feature allowlist (fixed order),
  * the explicit exclusions of metadata / genome / state columns from inputs,
  * a frozen ``pyarrow.Schema`` used by the fixture exporter.

No other module invents column names. Import from here.
"""

from __future__ import annotations

import pyarrow as pa

SCHEMA_VERSION = "dots-repr-2"

# --------------------------------------------------------------------------- #
# Required columns, grouped. Order here is the canonical column order.
# --------------------------------------------------------------------------- #

# Identity / metadata (never model inputs).
METADATA_COLUMNS = [
    "schema_version",
    "dataset_protocol_version",
    "protocol_id",
    "experiment_spec_hash",
    "trajectory_id",
    "experiment",
    "scenario_family",
    "environment_id",
    "seed",
    "generation",
    "lineage",
    "dot_id",
    "birth_id",
    "genome_id",
    "parent_a_id",
    "parent_b_id",
    "birth_generation",
    "timestep",
    "trajectory_step",
]

# Boundary / lifecycle flags (never model inputs).
FLAG_COLUMNS = [
    "is_trajectory_start",
    "is_trajectory_end",
    "censored",
    "alive",
    "cause_of_death",
]

PRIVATE_COLUMNS = ["private_state", "signal_source_birth_id"]

# Sensors (model inputs).
SENSOR_COLUMNS = [
    "sensor_food_sin",
    "sensor_food_cos",
    "sensor_food_dist",
    "sensor_enemy_sin",
    "sensor_enemy_cos",
    "sensor_wall_dist",
    "sensor_energy",
    "sensor_signal",
]

# Actions (model inputs).
ACTION_COLUMNS = [
    "action_turn_left",
    "action_turn_right",
    "action_accel",
    "action_eat",
    "action_attack",
    "action_signal",
]

INTENT_COLUMNS = ["intent_eat", "intent_attack", "intent_signal"]

# Continuous body state (never model inputs: absolute position, velocity, heading, age).
# NOTE: ``energy`` is intentionally omitted here because it IS a model input.
STATE_COLUMNS = [
    "position_x",
    "position_y",
    "velocity_x",
    "velocity_y",
    "heading",
]

# Evolutionary genome traits (never model inputs).
GENOME_COLUMNS = [
    "genome_speed",
    "genome_vision",
    "genome_metabolism",
    "genome_aggression",
    "genome_longevity",
]

# Energy is both a stored state column and a model input.
ENERGY_COLUMN = "energy"

# Broadcast signal (model input).
SIGNAL_COLUMN = "signal_emitted"

# Event / interaction deltas (model inputs).
EVENT_COLUMNS = [
    "attacks_attempted",
    "attacks_received",
    "food_eaten",
    "corpse_consumption",
    "cooperation_interactions",
    "defection_interactions",
    "deception_interactions",
    "punishment_interactions",
    "deception_attempts",
    "successful_robberies",
    "social_opportunities",
    "kills",
]

# Neighbourhood aggregates (never model inputs).
NEARBY_COLUMNS = [
    "nearby_count",
    "nearby_social_count",
    "nearby_mean_distance",
    "nearby_min_distance",
    "nearby_mean_energy",
    "nearby_mean_signal",
]

# --------------------------------------------------------------------------- #
# Derived columns (computed, not stored).
# --------------------------------------------------------------------------- #
DERIVED_COLUMNS = ["movement_delta_x", "movement_delta_y"]
DELTA_COLUMNS = set(DERIVED_COLUMNS)

# --------------------------------------------------------------------------- #
# Primary model feature allowlist (fixed order).
# --------------------------------------------------------------------------- #
PRIMARY_FEATURE_COLUMNS = (
    SENSOR_COLUMNS
    + ACTION_COLUMNS
    + ["energy"]
    + DERIVED_COLUMNS
    + EVENT_COLUMNS
    + [SIGNAL_COLUMN]
)

# --------------------------------------------------------------------------- #
# Explicit exclusions from model inputs.
# --------------------------------------------------------------------------- #
METADATA_EXCLUSIONS = [
    "dataset_protocol_version",
    "protocol_id",
    "experiment_spec_hash",
    "experiment",
    "scenario_family",
    "environment_id",
    "seed",
    "generation",
    "lineage",
    "dot_id",
    "trajectory_id",
    "birth_id",
    "genome_id",
    "parent_a_id",
    "parent_b_id",
    "birth_generation",
    "private_state",
    "signal_source_birth_id",
]
STATE_EXCLUSIONS = list(STATE_COLUMNS)
GENOME_EXCLUSIONS = list(GENOME_COLUMNS)
NEARBY_EXCLUSIONS = list(NEARBY_COLUMNS)
DEATH_EXCLUSIONS = ["alive", "cause_of_death", "censored"]

# Every column that must NOT appear in model inputs.
EXCLUDED_FROM_INPUTS = (
    METADATA_EXCLUSIONS
    + STATE_EXCLUSIONS
    + GENOME_EXCLUSIONS
    + NEARBY_EXCLUSIONS
    + DEATH_EXCLUSIONS
)

# Columns that must stay constant within a single trajectory.
TRAJECTORY_CONST_COLUMNS = [
    "seed",
    "generation",
    "lineage",
    "dot_id",
    "experiment",
]

# Full required column list, canonical order.
REQUIRED_COLUMNS = (
    METADATA_COLUMNS
    + FLAG_COLUMNS
    + PRIVATE_COLUMNS
    + SENSOR_COLUMNS
    + ACTION_COLUMNS
    + INTENT_COLUMNS
    + STATE_COLUMNS
    + [ENERGY_COLUMN, "age"]
    + GENOME_COLUMNS
    + [SIGNAL_COLUMN]
    + EVENT_COLUMNS
    + NEARBY_COLUMNS
)

# Sort keys used whenever a table is canonicalised.
SORT_KEYS = ("seed", "generation", "dot_id", "timestep")

# cause_of_death codes: 0 alive, 1 starved, 2 killed, 3 old age.
CAUSE_OF_DEATH_CODES = {0: "alive", 1: "starved", 2: "killed", 3: "old_age"}

# Float columns that must be finite for safe conversion.
FLOAT_COLUMNS = (
    SENSOR_COLUMNS
    + ACTION_COLUMNS
    + ["position_x", "position_y", "velocity_x", "velocity_y", "heading", "energy"]
    + GENOME_COLUMNS
    + [SIGNAL_COLUMN]
    + ["nearby_mean_distance", "nearby_min_distance", "nearby_mean_energy", "nearby_mean_signal"]
)

# Integer columns.
INT_COLUMNS = [
    "trajectory_id",
    "seed",
    "generation",
    "lineage",
    "dot_id",
    "birth_id",
    "genome_id",
    "parent_a_id",
    "parent_b_id",
    "birth_generation",
    "private_state",
    "signal_source_birth_id",
    "timestep",
    "trajectory_step",
    "cause_of_death",
    "age",
] + EVENT_COLUMNS + ["nearby_count", "nearby_social_count"]

STRING_COLUMNS = [
    "schema_version", "dataset_protocol_version", "protocol_id",
    "experiment_spec_hash", "experiment", "scenario_family", "environment_id",
]
BOOL_COLUMNS = [
    "is_trajectory_start", "is_trajectory_end", "censored", "alive",
] + INTENT_COLUMNS

# Category per required column (used for type compatibility checks).
COLUMN_CATEGORY = {}
for _c in STRING_COLUMNS:
    COLUMN_CATEGORY[_c] = "string"
for _c in INT_COLUMNS:
    COLUMN_CATEGORY[_c] = "int"
for _c in BOOL_COLUMNS:
    COLUMN_CATEGORY[_c] = "bool"
for _c in FLOAT_COLUMNS:
    COLUMN_CATEGORY[_c] = "float"


def _frozen_field_type(name: str) -> pa.DataType:
    cat = COLUMN_CATEGORY[name]
    if cat == "string":
        return pa.string()
    if cat == "int":
        return pa.int64()
    if cat == "bool":
        return pa.bool_()
    return pa.float64()


def frozen_schema() -> pa.Schema:
    """Return the canonical Arrow schema for a dots-sim transitions table."""
    fields = [
        pa.field(name, _frozen_field_type(name), nullable=False)
        for name in REQUIRED_COLUMNS
    ]
    return pa.schema(fields, metadata={b"dots_schema_version": SCHEMA_VERSION.encode()})


FROZEN_SCHEMA = frozen_schema()


def category_ok(field_type: pa.DataType, category: str) -> bool:
    """True if ``field_type`` is compatible with the expected ``category``."""
    if category == "int":
        return pa.types.is_integer(field_type)
    if category == "float":
        return pa.types.is_floating(field_type)
    if category == "string":
        return pa.types.is_string(field_type) or pa.types.is_large_string(field_type)
    if category == "bool":
        return pa.types.is_boolean(field_type)
    return False
