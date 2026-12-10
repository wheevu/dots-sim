# Simulation and evolution configuration.

struct EvoParams{T<:AbstractFloat}
    weight_rate::T
    weight_scale::T
    trait_rate::T
    trait_scale::T
    trait_min::T
    trait_max::T
    elite_fraction::T
    tournament_size::Int
    survival_reward::T
end

function EvoParams{T}(;
    weight_rate=T(0.1),
    weight_scale=T(0.05),
    trait_rate=T(0.2),
    trait_scale=T(0.05),
    trait_min=T(0.2),
    trait_max=T(3.0),
    elite_fraction=T(0.1),
    tournament_size::Int=3,
    survival_reward=T(0.01),
) where {T<:AbstractFloat}
    all(isfinite, (weight_rate, weight_scale, trait_rate, trait_scale, trait_min,
                   trait_max, elite_fraction, survival_reward)) ||
        throw(ArgumentError("evolution parameters must be finite"))
    zero(T) <= weight_rate <= one(T) || throw(ArgumentError("weight_rate must be in [0, 1]"))
    zero(T) <= trait_rate <= one(T) || throw(ArgumentError("trait_rate must be in [0, 1]"))
    weight_scale >= zero(T) || throw(ArgumentError("weight_scale must be nonnegative"))
    trait_scale >= zero(T) || throw(ArgumentError("trait_scale must be nonnegative"))
    trait_min >= zero(T) || throw(ArgumentError("trait_min must be nonnegative"))
    trait_max >= trait_min || throw(ArgumentError("trait_max must be at least trait_min"))
    zero(T) < elite_fraction <= one(T) || throw(ArgumentError("elite_fraction must be in (0, 1]"))
    tournament_size > 0 || throw(ArgumentError("tournament_size must be positive"))
    survival_reward >= zero(T) || throw(ArgumentError("survival_reward must be nonnegative"))
    EvoParams{T}(
        T(weight_rate), T(weight_scale), T(trait_rate), T(trait_scale),
        T(trait_min), T(trait_max), T(elite_fraction), tournament_size,
        T(survival_reward),
    )
end

EvoParams(; kwargs...) = EvoParams{T_DEFAULT}(; kwargs...)
EvoParams(::Type{T}) where {T<:AbstractFloat} = EvoParams{T}()

struct SimConfig{T<:AbstractFloat}
    n_dots::Int
    n_food::Int
    moving_food::Bool
    lava::Bool
    predation::Bool
    sexual::Bool
    signals::Bool
    society::Bool
    death::Bool
    language::Bool
    signal_radius::T
    comm_bonus::T
    max_ticks::Int
    dt::T
    width::T
    height::T
    food_energy::T
    start_energy::T
    vision_base::T
    metabolism_base::T
    vision_cost::T
    aggression_base::T
    turn_rate::T
    accel::T
    max_speed::T
    eat_radius::T
    attack_radius::T
    lava_damage::T
    wall_penalty::T
    move_food_speed::T
    attack_cost::T
    kill_reward::T
    kill_energy::T
    social_radius::T
    social_bonus::T
    social_bonus_fit::T
    social_steal::T
    social_reward::T
    social_max_partners::Int
    lifespan_base::T
    corpse_decay::T
    corpse_body::T
    eat_threshold::T
    attack_threshold::T
    signal_threshold::T
    evo::EvoParams{T}
end

function validate_config(cfg::SimConfig{T}) where {T}
    all(isfinite, (cfg.dt, cfg.width, cfg.height)) ||
        throw(ArgumentError("dt and arena dimensions must be finite"))
    cfg.n_dots >= 0 || throw(ArgumentError("n_dots must be nonnegative"))
    cfg.n_food >= 0 || throw(ArgumentError("n_food must be nonnegative"))
    cfg.max_ticks >= 0 || throw(ArgumentError("max_ticks must be nonnegative"))
    cfg.dt > zero(T) || throw(ArgumentError("dt must be positive"))
    cfg.width > zero(T) || throw(ArgumentError("width must be positive"))
    cfg.height > zero(T) || throw(ArgumentError("height must be positive"))
    for name in (
        :signal_radius, :comm_bonus, :food_energy, :start_energy, :vision_base,
        :metabolism_base, :vision_cost, :aggression_base, :turn_rate, :accel,
        :max_speed, :eat_radius, :attack_radius, :lava_damage, :wall_penalty,
        :move_food_speed, :attack_cost, :kill_reward, :kill_energy,
        :social_radius, :social_bonus, :social_bonus_fit, :social_steal,
        :social_reward, :lifespan_base, :corpse_decay, :corpse_body,
    )
        isfinite(getfield(cfg, name)) || throw(ArgumentError("$name must be finite"))
        getfield(cfg, name) >= zero(T) || throw(ArgumentError("$name must be nonnegative"))
    end
    cfg.social_max_partners > 0 || throw(ArgumentError("social_max_partners must be positive"))
    for name in (:eat_threshold, :attack_threshold, :signal_threshold)
        zero(T) <= getfield(cfg, name) <= one(T) ||
            throw(ArgumentError("$name must be in [0, 1]"))
    end
    cfg.language && cfg.n_food != 0 &&
        throw(ArgumentError("language protocol requires n_food=0"))
    cfg.language && cfg.predation &&
        throw(ArgumentError("language + predation is unsupported"))
    cfg.language && cfg.society &&
        throw(ArgumentError("language + society is unsupported"))
    cfg.language && cfg.death &&
        throw(ArgumentError("language + death is unsupported"))
    cfg.society && cfg.predation &&
        throw(ArgumentError("society + predation is unsupported because one attack intent would have two reward meanings"))
    return cfg
end

function default_config(;
    T::Type{<:AbstractFloat}=Float32,
    n_dots::Int=200,
    n_food::Int=60,
    moving_food::Bool=false,
    lava::Bool=false,
    predation::Bool=false,
    sexual::Bool=false,
    signals::Bool=false,
    society::Bool=false,
    death::Bool=false,
    language::Bool=false,
    signal_radius::Real=T(4),
    comm_bonus::Real=T(0.15),
    max_ticks::Int=300,
    dt::Real=T(0.05),
    width::Real=T(20),
    height::Real=T(20),
    food_energy::Real=T(1),
    start_energy::Real=T(8),
    vision_base::Real=T(8),
    metabolism_base::Real=T(0.5),
    vision_cost::Real=T(0.1),
    aggression_base::Real=T(0),
    turn_rate::Real=T(3),
    accel::Real=T(0.5),
    max_speed::Real=T(2.5),
    eat_radius::Real=T(0.8),
    attack_radius::Real=T(0.8),
    lava_damage::Real=T(5),
    wall_penalty::Real=T(0.5),
    move_food_speed::Real=T(0.3),
    attack_cost::Real=T(0),
    kill_reward::Real=T(2),
    kill_energy::Real=T(1),
    social_radius::Real=T(1.5),
    social_bonus::Real=T(0.06),
    social_bonus_fit::Real=T(0.3),
    social_steal::Real=T(0.8),
    social_reward::Real=T(1.0),
    social_max_partners::Int=1,
    lifespan_base::Real=T(300),
    corpse_decay::Real=T(0.02),
    corpse_body::Real=T(1),
    eat_threshold::Real=T(0.1),
    attack_threshold::Real=T(0.1),
    signal_threshold::Real=T(0.1),
    evo::EvoParams=EvoParams{T}(),
)
    signals = signals || society || language
    evo_t = evo isa EvoParams{T} ? evo : EvoParams{T}(;
        weight_rate=evo.weight_rate,
        weight_scale=evo.weight_scale,
        trait_rate=evo.trait_rate,
        trait_scale=evo.trait_scale,
        trait_min=evo.trait_min,
        trait_max=evo.trait_max,
        elite_fraction=evo.elite_fraction,
        tournament_size=evo.tournament_size,
        survival_reward=evo.survival_reward,
    )
    cfg = SimConfig{T}(
        n_dots, n_food, moving_food, lava, predation, sexual, signals, society,
        death, language, T(signal_radius), T(comm_bonus), max_ticks, T(dt),
        T(width), T(height), T(food_energy), T(start_energy), T(vision_base),
        T(metabolism_base), T(vision_cost), T(aggression_base), T(turn_rate),
        T(accel), T(max_speed), T(eat_radius), T(attack_radius), T(lava_damage),
        T(wall_penalty), T(move_food_speed), T(attack_cost), T(kill_reward),
        T(kill_energy), T(social_radius), T(social_bonus), T(social_bonus_fit),
        T(social_steal), T(social_reward), social_max_partners, T(lifespan_base),
        T(corpse_decay), T(corpse_body), T(eat_threshold), T(attack_threshold),
        T(signal_threshold), evo_t,
    )
    return validate_config(cfg)
end
