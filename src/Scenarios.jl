# Canonical, versioned experiment scenarios shared by scripts and exporters.

struct ExperimentSpec{T<:AbstractFloat}
    id::String
    family::String
    protocol_version::String
    hidden_states::Int
    config::SimConfig{T}
end

const SCENARIO_DEFAULTS = Dict{String,NamedTuple}(
    "food-only" => (family="food", protocol="food-v1", hidden_states=0,
                    config=(n_dots=200, n_food=60, max_ticks=300)),
    "moving-food" => (family="food", protocol="moving-food-v1", hidden_states=0,
                      config=(n_dots=200, n_food=60, moving_food=true, max_ticks=300)),
    "lava" => (family="hazards", protocol="lava-v1", hidden_states=0,
               config=(n_dots=200, n_food=60, lava=true, max_ticks=300)),
    "ecology" => (family="ecology", protocol="ecology-v1", hidden_states=0,
                  config=(n_dots=200, n_food=120, predation=true,
                          aggression_base=0.0, kill_reward=1.8, kill_energy=1.0,
                          attack_cost=0.01, max_ticks=300)),
    "sexual" => (family="food", protocol="sexual-v1", hidden_states=0,
                 config=(n_dots=200, n_food=60, sexual=true, max_ticks=300)),
    "signals" => (family="signals", protocol="signals-v1", hidden_states=0,
                  config=(n_dots=200, n_food=60, signals=true, max_ticks=300)),
    "society" => (family="society", protocol="society-v2", hidden_states=0,
                  config=(n_dots=200, n_food=120, society=true,
                          social_max_partners=1, max_ticks=300)),
    "death" => (family="mortality", protocol="death-v2", hidden_states=0,
                config=(n_dots=150, n_food=45, death=true, lifespan_base=200,
                        max_ticks=300)),
    "cannibalism" => (family="ecology", protocol="cannibalism-v2", hidden_states=0,
                      config=(n_dots=200, n_food=120, death=true, predation=true,
                              aggression_base=0.0, lifespan_base=300,
                              kill_reward=1.8, kill_energy=1.5,
                              attack_cost=0.001, max_ticks=300)),
    "language" => (family="language", protocol="m4-two-state-v2", hidden_states=2,
                   config=(n_dots=300, n_food=0, language=true, max_ticks=200,
                           signal_radius=5.0, comm_bonus=2.0, start_energy=10.0,
                           food_energy=0.0, metabolism_base=0.0, vision_cost=0.0,
                           wall_penalty=0.0)),
)

function experiment_spec(id::AbstractString; T::Type{<:AbstractFloat}=Float32, kwargs...)
    key = String(id)
    haskey(SCENARIO_DEFAULTS, key) ||
        throw(ArgumentError("unknown experiment spec '$key'"))
    base = SCENARIO_DEFAULTS[key]
    values = Dict{Symbol,Any}(pairs(base.config))
    for (name, value) in kwargs
        values[name] = value
    end
    config = default_config(; T, values...)
    return ExperimentSpec{T}(
        key, base.family, base.protocol, base.hidden_states, config,
    )
end

function canonical_config(config::SimConfig)
    parts = String[]
    for name in sort!(collect(fieldnames(typeof(config))); by=string)
        name == :evo && continue
        push!(parts, "$(name)=$(repr(getfield(config, name)))")
    end
    for name in sort!(collect(fieldnames(typeof(config.evo))); by=string)
        push!(parts, "evo.$(name)=$(repr(getfield(config.evo, name)))")
    end
    return join(parts, ";")
end

function spec_hash(spec::ExperimentSpec)
    source = join(
        (spec.id, spec.family, spec.protocol_version, string(spec.hidden_states),
         canonical_config(spec.config)), "|",
    )
    return bytes2hex(sha256(source))
end

"""Stable machine-readable representation used by evidence manifests."""
function spec_dictionary(spec::ExperimentSpec)
    Dict(
        "id" => spec.id,
        "family" => spec.family,
        "protocol_version" => spec.protocol_version,
        "hidden_states" => spec.hidden_states,
        "config" => canonical_config(spec.config),
        "hash" => spec_hash(spec),
    )
end

environment_id(spec::ExperimentSpec) =
    "$(spec.family)-$(spec.protocol_version)-$(first(spec_hash(spec), 12))"

function prepare_generation!(world::World, spec::ExperimentSpec)
    spec.hidden_states == 2 && assign_language_states!(world)
    return world
end
