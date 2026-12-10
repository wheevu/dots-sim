module Contracts

export SCHEMA_VERSION, REQUIRED_COLUMNS, PRIMARY_FEATURE_COLUMNS, DESCRIPTOR_COLUMNS

const SCHEMA_VERSION = "dots-repr-2"
const REQUIRED_COLUMNS = Symbol[
    :schema_version, :dataset_protocol_version, :protocol_id,
    :experiment_spec_hash, :trajectory_id, :experiment, :scenario_family,
    :environment_id, :seed, :generation, :lineage, :dot_id, :birth_id,
    :genome_id, :parent_a_id, :parent_b_id, :birth_generation, :timestep,
    :trajectory_step,
    :is_trajectory_start, :is_trajectory_end, :censored, :alive, :cause_of_death,
    :private_state, :signal_source_birth_id,
    :sensor_food_sin, :sensor_food_cos, :sensor_food_dist, :sensor_enemy_sin,
    :sensor_enemy_cos, :sensor_wall_dist, :sensor_energy, :sensor_signal,
    :action_turn_left, :action_turn_right, :action_accel, :action_eat,
    :action_attack, :action_signal, :intent_eat, :intent_attack, :intent_signal,
    :position_x, :position_y, :velocity_x,
    :velocity_y, :heading, :energy, :age, :genome_speed, :genome_vision,
    :genome_metabolism, :genome_aggression, :genome_longevity, :signal_emitted,
    :attacks_attempted, :attacks_received, :food_eaten, :corpse_consumption,
    :cooperation_interactions, :defection_interactions, :deception_interactions,
    :punishment_interactions, :deception_attempts, :successful_robberies,
    :social_opportunities, :kills, :nearby_count, :nearby_social_count, :nearby_mean_distance,
    :nearby_min_distance, :nearby_mean_energy, :nearby_mean_signal,
]
const PRIMARY_FEATURE_COLUMNS = vcat(
    Symbol[:sensor_food_sin,:sensor_food_cos,:sensor_food_dist,:sensor_enemy_sin,
           :sensor_enemy_cos,:sensor_wall_dist,:sensor_energy,:sensor_signal],
    Symbol[:action_turn_left,:action_turn_right,:action_accel,:action_eat,
           :action_attack,:action_signal,:energy,:movement_delta_x,:movement_delta_y],
    Symbol[:attacks_attempted,:attacks_received,:food_eaten,:corpse_consumption,
           :cooperation_interactions,:defection_interactions,:deception_interactions,
           :punishment_interactions,:deception_attempts,:successful_robberies,
           :social_opportunities,:kills,:signal_emitted])
const DESCRIPTOR_COLUMNS = Symbol[
    :cooperation_rate,:defection_rate,:deception_rate,:attack_rate,:signal_rate,
    :survival_duration,:energy_efficiency,:interaction_frequency,
    :movement_efficiency,
]

end
