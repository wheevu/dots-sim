"""Deterministic generator for the tiny committed fixture ``tiny.arrow``.

Run with:  python representation/tests/fixtures/generate_fixture.py

Produces a fully-schema-compliant transitions table with:
  * 10 seeds, 3 generations, 2 trajectories each (60 trajectories),
  * variable lengths including a one-step trajectory,
  * at least one aggressor, one cooperator, and one liar evidence pattern,
  * exact, reproducible contents (no RNG).

The result is written to ``tiny.arrow`` next to this script.
"""

from __future__ import annotations

import math
import os
import sys

# Allow running standalone (before the package is installed).
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", "src"))

import pyarrow as pa  # noqa: E402

from dots_repr.schema import FROZEN_SCHEMA, SCHEMA_VERSION  # noqa: E402


def build_rows():
    cols = {name: [] for name in FROZEN_SCHEMA.names}
    n_cols = cols.keys()

    seeds = range(10)
    gens = range(3)
    dots = range(1)
    traj_counter = 0

    for seed in seeds:
        for gen in gens:
            for d in dots:
                traj_counter += 1
                tid = traj_counter
                lineage = seed % 3
                dot_id = seed * 100 + gen * 10 + d
                is_onestep = seed == 1 and gen == 0 and d == 0
                L = 1 if is_onestep else 3 + ((seed * 7 + gen * 3 + d * 5) % 5)

                # Evidence patterns.
                role = None
                if seed == 0 and gen == 0 and d == 0:
                    role = "aggressor"
                elif seed == 0 and gen == 1 and d == 0:
                    role = "cooperator"
                elif seed == 0 and gen == 2 and d == 0:
                    role = "liar"

                g_speed = 1.0 + (seed % 3) * 0.1
                g_vision = 1.0 + (gen % 3) * 0.15
                g_metab = 1.0 + (seed % 2) * 0.05
                g_aggro = 0.5 + (lineage % 3) * 0.2
                g_long = 1.0 + (gen % 2) * 0.25

                for step in range(1, L + 1):
                    is_start = step == 1
                    is_end = step == L
                    alive = not is_end  # all trajectories end by death
                    cause = 1 if is_end else 0  # 1 = starved
                    censored = False

                    cols["schema_version"].append(SCHEMA_VERSION)
                    cols["dataset_protocol_version"].append("2")
                    cols["protocol_id"].append("fixture-v2")
                    cols["experiment_spec_hash"].append("fixture-spec-hash")
                    cols["trajectory_id"].append(tid)
                    cols["experiment"].append("fixture")
                    cols["scenario_family"].append("fixture")
                    cols["environment_id"].append("env-0")
                    cols["seed"].append(seed)
                    cols["generation"].append(gen)
                    cols["lineage"].append(lineage)
                    cols["dot_id"].append(dot_id)
                    cols["birth_id"].append(tid)
                    cols["genome_id"].append(tid)
                    cols["parent_a_id"].append(0)
                    cols["parent_b_id"].append(0)
                    cols["birth_generation"].append(gen)
                    cols["timestep"].append(gen * 1000 + step)
                    cols["trajectory_step"].append(step)
                    cols["is_trajectory_start"].append(is_start)
                    cols["is_trajectory_end"].append(is_end)
                    cols["censored"].append(censored)
                    cols["alive"].append(alive)
                    cols["cause_of_death"].append(cause)
                    cols["private_state"].append(0)
                    cols["signal_source_birth_id"].append(0)

                    # sensors (plausible, bounded, finite)
                    cols["sensor_food_sin"].append(math.sin(step / 3.0))
                    cols["sensor_food_cos"].append(math.cos(step / 3.0))
                    cols["sensor_food_dist"].append((step % 5) / 5.0)
                    cols["sensor_enemy_sin"].append(math.sin(step / 2.5))
                    cols["sensor_enemy_cos"].append(math.cos(step / 2.5))
                    cols["sensor_wall_dist"].append(0.5 + 0.1 * math.sin(step))
                    cols["sensor_energy"].append(max(0.1, 1.0 - 0.05 * step))
                    cols["sensor_signal"].append(math.sin(step / 1.7))

                    # actions in [-1, 1]
                    cols["action_turn_left"].append(0.5 * math.sin(step / 2.0))
                    cols["action_turn_right"].append(0.5 * math.cos(step / 2.0))
                    cols["action_accel"].append(0.3 * math.sin(step / 1.3))
                    cols["action_eat"].append(0.4 if step % 2 == 0 else -0.4)
                    cols["action_attack"].append(0.2 * math.sin(step / 1.1))
                    cols["action_signal"].append(0.6 * math.sin(step / 1.9))
                    cols["intent_eat"].append(step % 2 == 0)
                    cols["intent_attack"].append(role in ("aggressor", "liar"))
                    cols["intent_signal"].append(role in ("cooperator", "liar"))

                    # state
                    cols["position_x"].append(10.0 * math.sin(step / 4.0) + seed)
                    cols["position_y"].append(10.0 * math.cos(step / 4.0) + gen)
                    cols["velocity_x"].append(math.cos(step / 4.0))
                    cols["velocity_y"].append(-math.sin(step / 4.0))
                    cols["heading"].append((step / (L + 1)) * 2 * math.pi)
                    cols["energy"].append(max(0.1, 1.0 - 0.05 * step))
                    cols["age"].append(step - 1)

                    # genome (constant within trajectory)
                    cols["genome_speed"].append(g_speed)
                    cols["genome_vision"].append(g_vision)
                    cols["genome_metabolism"].append(g_metab)
                    cols["genome_aggression"].append(g_aggro)
                    cols["genome_longevity"].append(g_long)

                    # signal emitted (friendly broadcast for the liar)
                    if role == "liar":
                        cols["signal_emitted"].append(0.9)
                    else:
                        cols["signal_emitted"].append(0.2 * math.sin(step / 2.0))

                    # events / interactions
                    if role == "aggressor":
                        cols["attacks_attempted"].append(2)
                        cols["attacks_received"].append(1)
                        cols["food_eaten"].append(1)
                        cols["corpse_consumption"].append(0)
                        cols["cooperation_interactions"].append(0)
                        cols["defection_interactions"].append(0)
                        cols["deception_interactions"].append(0)
                        cols["kills"].append(1 if step == L else 0)
                    elif role == "cooperator":
                        cols["attacks_attempted"].append(0)
                        cols["attacks_received"].append(0)
                        cols["food_eaten"].append(1)
                        cols["corpse_consumption"].append(0)
                        cols["cooperation_interactions"].append(1)
                        cols["defection_interactions"].append(0)
                        cols["deception_interactions"].append(0)
                        cols["kills"].append(0)

                    elif role == "liar":
                        cols["attacks_attempted"].append(0)
                        cols["attacks_received"].append(0)
                        cols["food_eaten"].append(0)
                        cols["corpse_consumption"].append(0)
                        cols["cooperation_interactions"].append(0)
                        cols["defection_interactions"].append(1)
                        cols["deception_interactions"].append(1)
                        cols["kills"].append(0)
                    else:
                        cols["attacks_attempted"].append(0)
                        cols["attacks_received"].append(0)
                        cols["food_eaten"].append(0)
                        cols["corpse_consumption"].append(0)
                        cols["cooperation_interactions"].append(0)
                        cols["defection_interactions"].append(0)
                        cols["deception_interactions"].append(0)
                        cols["kills"].append(0)

                    cols["punishment_interactions"].append(0)
                    cols["deception_attempts"].append(1 if role == "liar" else 0)
                    cols["successful_robberies"].append(1 if role == "liar" else 0)
                    cols["social_opportunities"].append(
                        1 if role in ("cooperator", "liar") else 0
                    )

                    # nearby aggregates
                    cols["nearby_count"].append(2)
                    cols["nearby_social_count"].append(1)
                    cols["nearby_mean_distance"].append(5.0)
                    cols["nearby_min_distance"].append(2.0)
                    cols["nearby_mean_energy"].append(0.6)
                    cols["nearby_mean_signal"].append(0.1)

    table = pa.table(cols).cast(FROZEN_SCHEMA)
    return table


def main():
    table = build_rows()
    out_path = os.path.join(_HERE, "tiny.arrow")
    with pa.OSFile(out_path, "wb") as f:
        with pa.ipc.new_file(f, table.schema) as writer:
            writer.write_table(table)
    size_kb = os.path.getsize(out_path) / 1024.0
    n_traj = len(set(table.column("trajectory_id").to_numpy().tolist()))
    print(
        f"wrote {out_path}: {table.num_rows} rows, "
        f"{n_traj} trajectories, {size_kb:.1f} KB"
    )


if __name__ == "__main__":
    main()
