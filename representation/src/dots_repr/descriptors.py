"""Behavioral descriptors for dots-sim trajectories.

Operates on pyarrow.Table or dict-of-numpy-array columns matching the frozen
dots-sim data-layer schema. All descriptors are computed per whole trajectory
from actual lifetime rows. Continuous descriptors are primary; categorical
buckets are frozen, posthoc, and never tuned from embeddings.

Schema columns (frozen):
  trajectory_id; seed, generation, lineage
  position_x, position_y, velocity_x, velocity_y, energy, age
  action/sensor/signal columns (we use `signal` for entropy)
  per-tick event deltas:
    attacks_attempted, attacks_received, food_eaten, corpse_consumption,
    cooperation_interactions, defection_interactions, deception_interactions, kills
  genome_speed, genome_vision, genome_metabolism, genome_aggression, genome_longevity
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Schema constants (frozen; do not rename without bumping schema_version)
# ---------------------------------------------------------------------------
SCHEMA_VERSION = 1

COL_TRAJECTORY_ID = "trajectory_id"
COL_SEED = "seed"
COL_GENERATION = "generation"
COL_LINEAGE = "lineage"
COL_POS_X = "position_x"
COL_POS_Y = "position_y"
COL_VEL_X = "velocity_x"
COL_VEL_Y = "velocity_y"
COL_ENERGY = "energy"
COL_AGE = "age"
COL_SIGNAL = "signal_emitted"

EVENT_COLS = {
    "attacks_attempted": "attacks_attempted",
    "attacks_received": "attacks_received",
    "food_eaten": "food_eaten",
    "corpse_consumption": "corpse_consumption",
    "cooperation_interactions": "cooperation_interactions",
    "defection_interactions": "defection_interactions",
    "deception_interactions": "deception_interactions",
    "kills": "kills",
}

GENOME_COLS = [
    "genome_speed",
    "genome_vision",
    "genome_metabolism",
    "genome_aggression",
    "genome_longevity",
]

SIGNAL_N_BINS = 16
SIGNAL_RANGE = (-1.0, 1.0)


# ---------------------------------------------------------------------------
# Input normalisation
# ---------------------------------------------------------------------------
def _as_array_dict(table: Any) -> Dict[str, np.ndarray]:
    """Accept a pyarrow.Table or a Mapping of array-like and return dict[str, ndarray]."""
    if hasattr(table, "column_names") and hasattr(table, "column"):  # pyarrow.Table
        out: Dict[str, np.ndarray] = {}
        for name in table.column_names:
            col = table.column(name)
            # to_numpy(zero_copy_only=False) handles strings/objects too
            out[name] = np.asarray(col.to_numpy(zero_copy_only=False))
        return out
    if isinstance(table, Mapping):
        return {k: np.asarray(v) for k, v in table.items()}
    raise TypeError(
        "table must be a pyarrow.Table or a Mapping of array-likes, got "
        f"{type(table)!r}"
    )


def _group_indices(ids: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
    """Return (groups_of_indices, group_ids) sorted stably by id for determinism."""
    ids = np.asarray(ids)
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    if sorted_ids.size == 0:
        return [], sorted_ids
    boundaries = np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1
    boundaries = np.concatenate(([0], boundaries, [sorted_ids.size]))
    groups: List[np.ndarray] = []
    for i in range(len(boundaries) - 1):
        groups.append(order[boundaries[i] : boundaries[i + 1]])
    return groups, sorted_ids[boundaries[:-1]]


def _ordered_rows(arr: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    """Sort a trajectory's rows by `age` (tick order) for deterministic geometry."""
    age = np.asarray(arr[COL_AGE])[idx]
    sub = idx[np.argsort(age, kind="stable")]
    return {k: np.asarray(v)[sub] for k, v in arr.items()}


# ---------------------------------------------------------------------------
# Primitive descriptor helpers (operate on a single trajectory's sorted rows)
# ---------------------------------------------------------------------------
def _signal_entropy(signal: np.ndarray) -> float:
    vals = np.asarray(signal, dtype=float)
    if vals.size == 0:
        return float("nan")
    clipped = np.clip(vals, SIGNAL_RANGE[0], SIGNAL_RANGE[1])
    counts, _ = np.histogram(clipped, bins=SIGNAL_N_BINS, range=SIGNAL_RANGE)
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    H = -float(np.sum(p * np.log(p)))
    return H / math.log(SIGNAL_N_BINS)


def _movement_efficiency(px: np.ndarray, py: np.ndarray) -> float:
    px = np.asarray(px, dtype=float)
    py = np.asarray(py, dtype=float)
    n = px.size
    if n < 2:
        return 0.0
    straight = float(np.hypot(px[-1] - px[0], py[-1] - py[0]))
    dx = np.diff(px)
    dy = np.diff(py)
    path = float(np.sum(np.hypot(dx, dy)))
    if path <= 0.0:
        return 0.0
    return straight / path


def _energy_efficiency(
    init_energy: float,
    final_energy: float,
    gains_total: Optional[float],
    survival_steps: int,
) -> float:
    """Observable efficiency: survival steps per unit *estimated* depletion.

    depletion = gains_total - net_energy_change, where net_energy_change is the
    observed final - initial. This does NOT invent hidden calorie flows; it only
    uses config-known intake equivalents when `gains_total` is supplied. If the
    required config constants are absent (gains_total is None) we return NaN
    rather than guess.
    """
    if gains_total is None:
        return float("nan")
    if survival_steps <= 0:
        return float("nan")
    depletion = gains_total - (final_energy - init_energy)
    if depletion <= 0.0:
        return float("nan")
    return float(survival_steps) / depletion


def _predator_fraction_proxy(
    sum_food: float,
    sum_corpse: float,
    sum_kills: float,
    energy_constants: Optional[Mapping[str, float]],
) -> Tuple[float, str, List[str]]:
    """Predator fraction of calories. Honestly a PROXY, never exact calories.

    Two honest methods:
      - "config_energy_equivalent": uses food_energy/kill_energy/corpse_body
        equivalents from the manifest when supplied.
      - "event_share": falls back to the share of predatory *events*
        (kills + corpse_consumption) over all intake events. Clearly less exact.
    """
    limitations: List[str] = []
    if energy_constants is not None and all(
        k in energy_constants
        for k in ("food_energy", "kill_energy", "corpse_body")
    ):
        fe = float(energy_constants["food_energy"])
        ke = float(energy_constants["kill_energy"])
        ce = float(energy_constants["corpse_body"])
        pred_cal = sum_kills * ke + sum_corpse * ce
        food_cal = sum_food * fe
        total = pred_cal + food_cal
        if total <= 0.0:
            return float("nan"), "config_energy_equivalent", limitations
        return pred_cal / total, "config_energy_equivalent", limitations
    # event-share fallback
    total = sum_food + sum_corpse + sum_kills
    if total <= 0.0:
        return float("nan"), "event_share", limitations
    limitations.append(
        "no config energy constants supplied; predator fraction is an "
        "event-count share proxy, NOT exact calories"
    )
    return (sum_kills + sum_corpse) / total, "event_share", limitations


# ---------------------------------------------------------------------------
# Single-trajectory descriptor
# ---------------------------------------------------------------------------
def describe_trajectory(
    rows: Mapping[str, np.ndarray],
    energy_constants: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """Compute all continuous descriptors for one trajectory.

    `rows` must be a mapping of column -> 1D array for a single trajectory,
    ideally already ordered by tick (we re-order by age internally anyway).
    """
    # Only convert the numeric columns descriptors actually consume; leave
    # non-numeric identity columns (trajectory_id, etc.) untouched.
    _numeric_cols = [
        COL_AGE, COL_POS_X, COL_POS_Y, COL_ENERGY, COL_SIGNAL,
        *EVENT_COLS.values(),
    ]
    arr = {k: (np.asarray(v, dtype=float) if k in _numeric_cols else np.asarray(v))
           for k, v in rows.items()}
    n = arr[COL_AGE].size
    if n == 0:
        raise ValueError("trajectory has zero rows")

    sums = {name: float(np.sum(arr[c])) for name, c in EVENT_COLS.items()}
    observed_steps = int(n)

    attack_rate = sums["attacks_attempted"] / observed_steps
    corpse_consumption_rate = sums["corpse_consumption"] / observed_steps
    cooperation_rate = sums["cooperation_interactions"] / observed_steps
    defection_rate = sums["defection_interactions"] / observed_steps
    deception_rate = sums["deception_interactions"] / observed_steps

    intake_total = sums["food_eaten"] + sums["corpse_consumption"] + sums["kills"]
    food_dependence = (
        sums["food_eaten"] / intake_total if intake_total > 0 else 0.0
    )

    signal = arr[COL_SIGNAL] if COL_SIGNAL in arr else arr.get("signal", np.zeros(n))
    signal_entropy = _signal_entropy(signal)

    movement_efficiency = _movement_efficiency(arr[COL_POS_X], arr[COL_POS_Y])

    survival_time = observed_steps

    # energy efficiency (observable, no invented flows)
    init_energy = float(arr[COL_ENERGY][0])
    final_energy = float(arr[COL_ENERGY][-1])
    gains_total = None
    if energy_constants is not None and all(
        k in energy_constants
        for k in ("food_energy", "kill_energy", "corpse_body")
    ):
        gains_total = (
            sums["food_eaten"] * float(energy_constants["food_energy"])
            + sums["kills"] * float(energy_constants["kill_energy"])
            + sums["corpse_consumption"] * float(energy_constants["corpse_body"])
        )
    energy_eff = _energy_efficiency(init_energy, final_energy, gains_total, survival_time)

    predator_frac, predator_method, predator_limit = _predator_fraction_proxy(
        sums["food_eaten"],
        sums["corpse_consumption"],
        sums["kills"],
        energy_constants,
    )

    # shares used by categories
    coop_def_dec = (
        sums["cooperation_interactions"]
        + sums["defection_interactions"]
        + sums["deception_interactions"]
    )
    cooperation_share = sums["cooperation_interactions"] / coop_def_dec if coop_def_dec > 0 else 0.0
    deception_defection_total = (
        sums["deception_interactions"] + sums["defection_interactions"]
    )
    deception_share_of_defection = (
        sums["deception_interactions"] / deception_defection_total
        if deception_defection_total > 0
        else 0.0
    )

    limitations: Dict[str, Any] = {"predator_fraction_proxy": predator_limit}
    if gains_total is None:
        limitations["energy_efficiency"] = (
            "config energy constants (food_energy/kill_energy/corpse_body) "
            "absent; energy_efficiency returned NaN rather than guessed"
        )

    descriptor: Dict[str, Any] = {
        COL_TRAJECTORY_ID: None,  # filled by caller
        COL_SEED: None,
        COL_GENERATION: None,
        COL_LINEAGE: None,
        "observed_steps": observed_steps,
        "survival_time": survival_time,
        "attack_rate": attack_rate,
        "food_dependence": food_dependence,
        "corpse_consumption_rate": corpse_consumption_rate,
        "cooperation_rate": cooperation_rate,
        "defection_rate": defection_rate,
        "deception_rate": deception_rate,
        "signal_entropy": signal_entropy,
        "movement_efficiency": movement_efficiency,
        "energy_efficiency": energy_eff,
        "predator_fraction_of_calories_proxy": predator_frac,
        "predator_fraction_method": predator_method,
        "cooperation_share": cooperation_share,
        "deception_share_of_defection": deception_share_of_defection,
        "lineage_reproductive_success_count": None,
        "lineage_reproductive_success_share": None,
        "descriptor_limitations": limitations,
    }
    # supporting totals
    for name, total in sums.items():
        descriptor[f"sum_{name}"] = total
    return descriptor


# ---------------------------------------------------------------------------
# Whole-table descriptor computation
# ---------------------------------------------------------------------------
def compute_descriptors(
    table: Any,
    energy_constants: Optional[Mapping[str, float]] = None,
    thresholds: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute per-trajectory descriptors for every trajectory in `table`.

    Returns (descriptors, global_limitations). Descriptors are sorted by
    trajectory_id for deterministic ordering. If `thresholds` is provided,
    `category` and `posthoc_label` are attached via the frozen rules.
    """
    arr = _as_array_dict(table)
    ids = np.asarray(arr[COL_TRAJECTORY_ID])
    groups, _ = _group_indices(ids)

    descriptors: List[Dict[str, Any]] = []
    meta = []  # (seed, lineage, generation)
    for g in groups:
        rows = _ordered_rows(arr, g)
        d = describe_trajectory(rows, energy_constants=energy_constants)
        d[COL_TRAJECTORY_ID] = _scalar(arr[COL_TRAJECTORY_ID][g[0]])
        d[COL_SEED] = _scalar(arr[COL_SEED][g[0]])
        d[COL_GENERATION] = _scalar(arr[COL_GENERATION][g[0]])
        d[COL_LINEAGE] = _scalar(arr[COL_LINEAGE][g[0]])
        descriptors.append(d)
        meta.append((d[COL_SEED], d[COL_LINEAGE], d[COL_GENERATION]))

    # lineage reproductive success: same (seed, lineage) in later generations
    for i, d in enumerate(descriptors):
        s, lin, gen = meta[i]
        same_idx = [
            j
            for j, (s2, lin2, g2) in enumerate(meta)
            if s2 == s and lin2 == lin
        ]
        total_same = len(same_idx)
        count_later = sum(1 for j in same_idx if meta[j][2] > gen)
        d["lineage_reproductive_success_count"] = count_later
        d["lineage_reproductive_success_share"] = (
            count_later / total_same if total_same > 0 else 0.0
        )

    # deterministic ordering by trajectory id
    descriptors.sort(key=lambda d: _sort_key(d[COL_TRAJECTORY_ID]))

    if thresholds is not None:
        for d in descriptors:
            d["category"] = assign_behavior_category(d, thresholds)
            d["posthoc_label"] = assign_posthoc_label(d, thresholds)

    global_limitations: Dict[str, Any] = {}
    if energy_constants is None or not all(
        k in (energy_constants or {})
        for k in ("food_energy", "kill_energy", "corpse_body")
    ):
        global_limitations["energy_efficiency"] = (
            "energy_constants not fully supplied; energy_efficiency is NaN"
        )
    return descriptors, global_limitations


def _scalar(v: Any) -> Any:
    try:
        return v.item() if hasattr(v, "item") else v
    except Exception:
        return v


def _sort_key(v: Any) -> Tuple:
    # robust lexicographic sort: strings vs numbers
    if isinstance(v, (int, float, np.integer, np.floating)):
        return (0, float(v))
    return (1, str(v))


# ---------------------------------------------------------------------------
# Category + posthoc label assignment (frozen thresholds)
# ---------------------------------------------------------------------------
def _thr(thresholds: Mapping[str, Any]) -> Dict[str, float]:
    t = thresholds.get("thresholds", thresholds)
    return t


def assign_behavior_category(
    descriptor: Mapping[str, float], thresholds: Mapping[str, Any]
) -> str:
    """Assign one of the 6 frozen categories by explicit precedence.

    Precedence (first match wins):
      predominantly_deceptive -> predominantly_aggressive ->
      predominantly_scavenging -> predominantly_grazing ->
      predominantly_cooperative -> mixed_strategy
    """
    t = _thr(thresholds)
    deception_share = descriptor.get("deception_share_of_defection", 0.0)

    cond_deceptive = (
        descriptor["deception_rate"] >= t["deception_rate_high"]
        and deception_share >= t["deception_share_of_defection"]
    )
    cond_aggressive = descriptor["attack_rate"] >= t["attack_rate_high"]
    cond_scavenging = (
        descriptor["corpse_consumption_rate"] >= t["corpse_consumption_rate_high"]
        and descriptor["food_dependence"] < t["food_dependence_mid"]
    )
    cond_grazing = (
        descriptor["food_dependence"] >= t["food_dependence_high"]
        and descriptor["corpse_consumption_rate"] < t["corpse_consumption_rate_low"]
        and descriptor["attack_rate"] < t["attack_rate_low"]
    )
    cond_cooperative = (
        descriptor["cooperation_rate"] >= t["cooperation_rate_high"]
        and descriptor["deception_rate"] < t["deception_rate_low"]
    )

    if cond_deceptive:
        return "predominantly_deceptive"
    if cond_aggressive:
        return "predominantly_aggressive"
    if cond_scavenging:
        return "predominantly_scavenging"
    if cond_grazing:
        return "predominantly_grazing"
    if cond_cooperative:
        return "predominantly_cooperative"
    return "mixed_strategy"


def assign_posthoc_label(
    descriptor: Mapping[str, float], thresholds: Mapping[str, Any]
) -> str:
    """Posthoc M1 labels: honest_cooperator / liar / aggressor / other.

    Precedence: liar first, then honest_cooperator, then aggressor, else other.
    """
    t = _thr(thresholds)
    deception_share = descriptor.get("deception_share_of_defection", 0.0)

    is_liar = (
        descriptor["deception_rate"] >= t.get("deception_rate_nontrivial", t["deception_rate_low"])
        and deception_share >= t["deception_share_of_defection"]
    )
    is_honest_coop = (
        descriptor["cooperation_rate"] >= t["cooperation_rate_high"]
        and descriptor["deception_rate"] < t["deception_rate_low"]
    )
    is_aggressor = (
        descriptor["attack_rate"] >= t["attack_rate_high"]
        or descriptor["defection_rate"] >= t.get("defection_rate_high", t["deception_rate_high"] * 1.5)
    ) and not is_liar

    if is_liar:
        return "liar"
    if is_honest_coop:
        return "honest_cooperator"
    if is_aggressor:
        return "aggressor"
    return "other"
