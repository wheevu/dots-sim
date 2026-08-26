import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pyarrow as pa

from dots_repr import descriptors


# ---------------------------------------------------------------------------
# Table construction helpers
# ---------------------------------------------------------------------------
COLUMNS = [
    "trajectory_id", "seed", "generation", "lineage",
    "position_x", "position_y", "velocity_x", "velocity_y",
    "energy", "age", "signal",
    "attacks_attempted", "attacks_received", "food_eaten",
    "corpse_consumption", "cooperation_interactions",
    "defection_interactions", "deception_interactions", "kills",
    "genome_speed", "genome_vision", "genome_metabolism",
    "genome_aggression", "genome_longevity",
]


def traj_dict(tid, seed, gen, lin, n, **over):
    d = {
        "trajectory_id": [tid] * n,
        "seed": [seed] * n,
        "generation": [gen] * n,
        "lineage": [lin] * n,
        "position_x": [float(i) for i in range(n)],
        "position_y": [0.0] * n,
        "velocity_x": [0.0] * n,
        "velocity_y": [0.0] * n,
        "energy": [10.0] * n,
        "age": [float(i) for i in range(n)],
        "signal": [0.0] * n,
        "attacks_attempted": [0.0] * n,
        "attacks_received": [0.0] * n,
        "food_eaten": [0.0] * n,
        "corpse_consumption": [0.0] * n,
        "cooperation_interactions": [0.0] * n,
        "defection_interactions": [0.0] * n,
        "deception_interactions": [0.0] * n,
        "kills": [0.0] * n,
        "genome_speed": [1.0] * n,
        "genome_vision": [1.0] * n,
        "genome_metabolism": [1.0] * n,
        "genome_aggression": [1.0] * n,
        "genome_longevity": [1.0] * n,
    }
    d.update(over)
    return d


def to_table(traj_dicts):
    # merge per-column lists across trajectories
    merged = {c: [] for c in COLUMNS}
    for td in traj_dicts:
        for c in COLUMNS:
            merged[c].extend(td[c])
    arrays = [pa.array(merged[c]) for c in COLUMNS]
    return pa.table(arrays, names=COLUMNS)


EC = {"food_energy": 5.0, "kill_energy": 10.0, "corpse_body": 8.0}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_signal_entropy_constant_is_zero():
    rows = traj_dict("a", 0, 1, 0, 4, signal=[0.0, 0.0, 0.0, 0.0])
    d = descriptors.describe_trajectory(rows, energy_constants=EC)
    assert d["signal_entropy"] == 0.0


def test_signal_entropy_two_bins_normalized():
    # half -1, half 1 => two bins each 0.5 => H=log2, normalized = 0.25
    sig = [-1.0, -1.0, 1.0, 1.0]
    rows = traj_dict("a", 0, 1, 0, 4, signal=sig)
    d = descriptors.describe_trajectory(rows, energy_constants=EC)
    expected = (np.log(2) / np.log(16))
    assert abs(d["signal_entropy"] - expected) < 1e-9


def test_movement_efficiency_hand_calc():
    # straight = sqrt(5), path = 3
    rows = traj_dict(
        "a", 0, 1, 0, 4,
        position_x=[0.0, 1.0, 1.0, 2.0],
        position_y=[0.0, 0.0, 1.0, 1.0],
    )
    d = descriptors.describe_trajectory(rows, energy_constants=EC)
    assert abs(d["movement_efficiency"] - np.sqrt(5) / 3.0) < 1e-9


def test_movement_efficiency_no_path_is_zero():
    rows = traj_dict("a", 0, 1, 0, 3, position_x=[5.0, 5.0, 5.0], position_y=[5.0, 5.0, 5.0])
    d = descriptors.describe_trajectory(rows, energy_constants=EC)
    assert d["movement_efficiency"] == 0.0


def test_attack_rate_and_food_dependence():
    rows = traj_dict(
        "a", 0, 1, 0, 4,
        attacks_attempted=[1.0, 1.0, 0.0, 0.0],
        food_eaten=[1.0, 1.0, 0.0, 0.0],
    )
    d = descriptors.describe_trajectory(rows, energy_constants=EC)
    assert abs(d["attack_rate"] - 0.5) < 1e-9
    assert abs(d["food_dependence"] - 1.0) < 1e-9


def test_energy_efficiency_with_constants():
    # gains = food(2)*5 =10; depletion = 10 - (10-10) =10; survival 4 => 0.4
    rows = traj_dict(
        "a", 0, 1, 0, 4,
        food_eaten=[1.0, 1.0, 0.0, 0.0],
        energy=[10.0, 10.0, 10.0, 10.0],
    )
    d = descriptors.describe_trajectory(rows, energy_constants=EC)
    assert abs(d["energy_efficiency"] - 0.4) < 1e-9


def test_energy_efficiency_nan_without_constants():
    rows = traj_dict("a", 0, 1, 0, 4, food_eaten=[1.0, 1.0, 0.0, 0.0])
    d = descriptors.describe_trajectory(rows, energy_constants=None)
    assert np.isnan(d["energy_efficiency"])
    assert "energy_efficiency" in d["descriptor_limitations"]


def test_predator_proxy_config_vs_event():
    # config: kills=0, corpse=0, food=2 -> pred_frac = 0/(0+10) = 0, method config
    rows = traj_dict("a", 0, 1, 0, 4, food_eaten=[1.0, 1.0, 0.0, 0.0])
    d = descriptors.describe_trajectory(rows, energy_constants=EC)
    assert d["predator_fraction_method"] == "config_energy_equivalent"
    assert d["predator_fraction_of_calories_proxy"] == 0.0

    # no constants -> event_share = (0+0)/2 = 0
    d2 = descriptors.describe_trajectory(rows, energy_constants=None)
    assert d2["predator_fraction_method"] == "event_share"
    assert "proxy" in d2["descriptor_limitations"]["predator_fraction_proxy"][0].lower()


def test_lineage_reproductive_success():
    t = to_table([
        traj_dict("g1", 0, 1, 7, 3),
        traj_dict("g2", 0, 2, 7, 3),
        traj_dict("g3", 0, 3, 7, 3),
    ])
    descs, _ = descriptors.compute_descriptors(t, energy_constants=EC)
    by_id = {d["trajectory_id"]: d for d in descs}
    assert by_id["g1"]["lineage_reproductive_success_count"] == 2
    assert abs(by_id["g1"]["lineage_reproductive_success_share"] - 2 / 3) < 1e-9
    assert by_id["g3"]["lineage_reproductive_success_count"] == 0
    assert by_id["g3"]["lineage_reproductive_success_share"] == 0.0


def test_category_grazing_boundary():
    # food_dependence=1.0, no attacks, no corpse -> grazing
    rows = traj_dict("a", 0, 1, 0, 4, food_eaten=[1.0, 1.0, 0.0, 0.0])
    d = descriptors.describe_trajectory(rows, energy_constants=EC)
    thr = {
        "thresholds": {
            "cooperation_rate_high": 0.05,
            "deception_rate_high": 0.02,
            "deception_rate_low": 0.005,
            "attack_rate_high": 0.05,
            "attack_rate_low": 0.01,
            "corpse_consumption_rate_high": 0.02,
            "corpse_consumption_rate_low": 0.005,
            "defection_rate_high": 0.03,
            "food_dependence_high": 0.80,
            "food_dependence_mid": 0.50,
            "deception_share_of_defection": 0.50,
            "deception_rate_nontrivial": 0.005,
        }
    }
    assert descriptors.assign_behavior_category(d, thr) == "predominantly_grazing"


def test_category_deceptive_boundary_exact():
    # deception_rate exactly at high (0.02) and share exactly 0.5 => deceptive
    n = 100
    dec = [1.0] * 2 + [0.0] * 98  # sum=2 -> rate 0.02
    defe = [1.0] * 2 + [0.0] * 98  # sum=2 -> share 0.5
    rows = traj_dict("a", 0, 1, 0, n, deception_interactions=dec, defection_interactions=defe)
    d = descriptors.describe_trajectory(rows, energy_constants=EC)
    thr = {
        "thresholds": {
            "cooperation_rate_high": 0.05,
            "deception_rate_high": 0.02,
            "deception_rate_low": 0.005,
            "attack_rate_high": 0.05,
            "attack_rate_low": 0.01,
            "corpse_consumption_rate_high": 0.02,
            "corpse_consumption_rate_low": 0.005,
            "defection_rate_high": 0.03,
            "food_dependence_high": 0.80,
            "food_dependence_mid": 0.50,
            "deception_share_of_defection": 0.50,
            "deception_rate_nontrivial": 0.005,
        }
    }
    assert abs(d["deception_rate"] - 0.02) < 1e-9
    assert abs(d["deception_share_of_defection"] - 0.5) < 1e-9
    assert descriptors.assign_behavior_category(d, thr) == "predominantly_deceptive"


def test_category_deceptive_below_share_is_not_deceptive():
    # deception rate high but share below 0.5 (mostly defection, little deception)
    n = 100
    dec = [1.0] * 2 + [0.0] * 98  # rate 0.02
    defe = [1.0] * 98 + [0.0] * 2  # sum 98 -> share 2/100 = 0.02 < 0.5
    rows = traj_dict("a", 0, 1, 0, n, deception_interactions=dec, defection_interactions=defe)
    d = descriptors.describe_trajectory(rows, energy_constants=EC)
    thr = {
        "thresholds": {
            "cooperation_rate_high": 0.05,
            "deception_rate_high": 0.02,
            "deception_rate_low": 0.005,
            "attack_rate_high": 0.05,
            "attack_rate_low": 0.01,
            "corpse_consumption_rate_high": 0.02,
            "corpse_consumption_rate_low": 0.005,
            "defection_rate_high": 0.03,
            "food_dependence_high": 0.80,
            "food_dependence_mid": 0.50,
            "deception_share_of_defection": 0.50,
            "deception_rate_nontrivial": 0.005,
        }
    }
    # not deceptive (share low); not aggressive (attack rate 0) -> mixed
    assert descriptors.assign_behavior_category(d, thr) == "mixed_strategy"


def test_posthoc_label_liar_vs_honest_cooperator():
    thr = {
        "thresholds": {
            "cooperation_rate_high": 0.05,
            "deception_rate_high": 0.02,
            "deception_rate_low": 0.005,
            "attack_rate_high": 0.05,
            "attack_rate_low": 0.01,
            "corpse_consumption_rate_high": 0.02,
            "corpse_consumption_rate_low": 0.005,
            "defection_rate_high": 0.03,
            "food_dependence_high": 0.80,
            "food_dependence_mid": 0.50,
            "deception_share_of_defection": 0.50,
            "deception_rate_nontrivial": 0.005,
        }
    }
    n = 100
    # liar: deception rate >= nontriv (0.005) and share >= 0.5
    liar_rows = traj_dict(
        "a", 0, 1, 0, n,
        deception_interactions=[1.0] * 1 + [0.0] * 99,  # rate 0.01 >= 0.005
        defection_interactions=[0.0] * 100,  # share = 1/(1+0)=1 >=0.5
    )
    dl = descriptors.describe_trajectory(liar_rows, energy_constants=EC)
    assert descriptors.assign_posthoc_label(dl, thr) == "liar"

    # honest cooperator: high cooperation, low deception
    coop_rows = traj_dict(
        "b", 0, 1, 0, n,
        cooperation_interactions=[1.0] * 10 + [0.0] * 90,  # rate 0.10
        deception_interactions=[0.0] * 100,
    )
    dc = descriptors.describe_trajectory(coop_rows, energy_constants=EC)
    assert descriptors.assign_posthoc_label(dc, thr) == "honest_cooperator"


def test_dict_input_accepted():
    rows = {"age": np.array([0.0, 1.0]), "position_x": np.array([0.0, 1.0]),
            "position_y": np.array([0.0, 0.0]), "energy": np.array([5.0, 5.0]),
            "signal": np.array([0.0, 0.0]),
            "attacks_attempted": np.array([0.0, 0.0]),
            "attacks_received": np.array([0.0, 0.0]),
            "food_eaten": np.array([0.0, 0.0]),
            "corpse_consumption": np.array([0.0, 0.0]),
            "cooperation_interactions": np.array([0.0, 0.0]),
            "defection_interactions": np.array([0.0, 0.0]),
            "deception_interactions": np.array([0.0, 0.0]),
            "kills": np.array([0.0, 0.0])}
    d = descriptors.describe_trajectory(rows, energy_constants=EC)
    assert d["observed_steps"] == 2
