# Generation orchestration. A run returns its final evaluated generation.

struct RunResult{W,T}
    world::W
    seed::UInt64
    rng_type::String
    generations::Vector{GenerationResult{T}}
    experiment_spec_hash::Union{Nothing,String}
end

const CHECKPOINT_VERSION = 1

"""Write a crash-safe checkpoint containing the complete world and RNG state."""
function save_checkpoint(path::AbstractString, world::World)
    parent = dirname(abspath(path))
    isdir(parent) || mkpath(parent)
    tmp = joinpath(parent, "." * basename(path) * ".building")
    open(tmp, "w") do io
        serialize(io, Dict(
            :version => CHECKPOINT_VERSION,
            :seed => world.seed,
            :generation => world.generation,
            :tick => world.tick,
            :world => world,
        ))
        flush(io)
        try
            Base.Filesystem.fsync(io)
        catch
        end
    end
    mv(tmp, path; force=true)
    return path
end

"""Load and validate a checkpoint produced by `save_checkpoint`."""
function load_checkpoint(path::AbstractString)
    isfile(path) || throw(ArgumentError("checkpoint does not exist: $path"))
    payload = open(deserialize, path)
    payload isa Dict || throw(ArgumentError("invalid checkpoint payload"))
    get(payload, :version, 0) == CHECKPOINT_VERSION ||
        throw(ArgumentError("unsupported checkpoint version"))
    world = get(payload, :world, nothing)
    world isa World || throw(ArgumentError("checkpoint does not contain a World"))
    world.seed == get(payload, :seed, world.seed) || throw(ArgumentError("checkpoint seed mismatch"))
    world.generation == get(payload, :generation, world.generation) ||
        throw(ArgumentError("checkpoint generation mismatch"))
    world.tick == get(payload, :tick, world.tick) || throw(ArgumentError("checkpoint tick mismatch"))
    return world
end

"""Resume evolution from a checkpoint for `generations` additional generations."""
function resume_simulation(path::AbstractString; generations::Int=1, progress_callback=nothing)
    generations >= 0 || throw(ArgumentError("generations must be nonnegative"))
    world = load_checkpoint(path)
    T = typeof(world.config.width)
    results = GenerationResult{T}[]
    if world.evaluation_finalized && generations > 0
        next_generation!(world)
    end
    for offset in 1:generations
        for _ in 1:world.config.max_ticks
            step_world!(world)
            any(dot -> dot.alive, world.dots) || break
        end
        metrics = generation_metrics!(world)
        push!(results, GenerationResult(metrics))
        progress_callback !== nothing && progress_callback(metrics)
        offset < generations && next_generation!(world)
    end
    return RunResult{typeof(world),T}(
        world, world.seed, string(nameof(typeof(world.rng))), results, nothing,
    )
end

"""Run independent seeds with stable result ordering and optional across-seed threading."""
function run_seed_batch(config::SimConfig, seeds::AbstractVector{<:Integer};
                        generations::Int=200, rng_type::Type{<:AbstractRNG}=Xoshiro,
                        threaded::Bool=false)
    all(s -> s >= 0, seeds) || throw(ArgumentError("seeds must be nonnegative"))
    generations >= 0 || throw(ArgumentError("generations must be nonnegative"))
    results = Vector{Any}(undef, length(seeds))
    runner = function (k)
        results[k] = run_simulation(config; seed=seeds[k], generations, rng_type)
    end
    if threaded && length(seeds) > 1
        Threads.@threads for k in eachindex(seeds)
            runner(k)
        end
    else
        for k in eachindex(seeds)
            runner(k)
        end
    end
    return results
end

function run_simulation(
    config::SimConfig{T}; seed::Integer, generations::Int=200,
    rng_type::Type{<:AbstractRNG}=Xoshiro, tick_callback=nothing,
    progress_callback=nothing, experiment_spec_hash::Union{Nothing,String}=nothing,
) where {T}
    seed >= 0 || throw(ArgumentError("seed must be nonnegative"))
    generations >= 0 || throw(ArgumentError("generations must be nonnegative"))
    world = create_world(rng_type(seed), config; seed)
    results = GenerationResult{T}[]
    for generation in 1:generations
        for tick in 1:config.max_ticks
            step_world!(world)
            tick_callback !== nothing && tick_callback(world, generation, tick)
            any(dot -> dot.alive, world.dots) || break
        end
        metrics = generation_metrics!(world)
        push!(results, GenerationResult{T}(metrics))
        progress_callback !== nothing && progress_callback(metrics)
        generation < generations && next_generation!(world)
    end
    return RunResult{typeof(world),T}(
        world, UInt64(seed), string(nameof(typeof(world.rng))), results,
        experiment_spec_hash,
    )
end

function run_simulation(spec::ExperimentSpec; seed::Integer, kwargs...)
    return run_simulation(
        spec.config; seed, experiment_spec_hash=spec_hash(spec), kwargs...,
    )
end

run_headless(config::SimConfig; seed::Integer, kwargs...) =
    run_simulation(config; seed, kwargs...)

run_headless(spec::ExperimentSpec; seed::Integer, kwargs...) =
    run_simulation(spec; seed, kwargs...)

function run_tracked(
    config::SimConfig{T}; seed::Integer, generations::Int=200,
    rng_type::Type{<:AbstractRNG}=Xoshiro, record_ticks::Bool=false,
    tick_gens=(1, generations), tick_every::Int=2,
    experiment_spec_hash::Union{Nothing,String}=nothing,
) where {T}
    seed >= 0 || throw(ArgumentError("seed must be nonnegative"))
    generations >= 0 || throw(ArgumentError("generations must be nonnegative"))
    tick_every > 0 || throw(ArgumentError("tick_every must be positive"))
    world = create_world(rng_type(seed), config; seed)
    results = GenerationResult{T}[]
    best = T[]
    average = T[]
    alive = Int[]
    traits = NamedTuple[]
    positions = Vector{SVector{2,T}}[]
    energies = Vector{T}[]
    food_positions = Vector{SVector{2,T}}[]
    tick_positions = Dict{Int,Vector{Vector{SVector{2,T}}}}()
    tick_energies = Dict{Int,Vector{Vector{T}}}()
    tick_food = Dict{Int,Vector{Vector{SVector{2,T}}}}()
    if record_ticks
        for generation in tick_gens
            tick_positions[generation] = Vector{Vector{SVector{2,T}}}()
            tick_energies[generation] = Vector{Vector{T}}()
            tick_food[generation] = Vector{Vector{SVector{2,T}}}()
        end
    end

    for generation in 1:generations
        for tick in 1:config.max_ticks
            step_world!(world)
            ended = !any(dot -> dot.alive, world.dots)
            if record_ticks && generation in tick_gens &&
               (tick % tick_every == 0 || tick == config.max_ticks || ended)
                push!(tick_positions[generation], [dot.pos for dot in world.dots])
                push!(tick_energies[generation], [dot.energy for dot in world.dots])
                push!(tick_food[generation], [food.pos for food in world.food if food.active])
            end
            ended && break
        end
        metrics = generation_metrics!(world)
        push!(results, GenerationResult{T}(metrics))
        push!(best, metrics.best_fitness)
        push!(average, metrics.avg_fitness)
        push!(alive, metrics.alive)
        push!(traits, (
            speed=[dot.genome.speed for dot in world.dots],
            vision=[dot.genome.vision for dot in world.dots],
            metabolism=[dot.genome.metabolism for dot in world.dots],
            aggression=[dot.genome.aggression for dot in world.dots],
        ))
        push!(positions, [dot.pos for dot in world.dots])
        push!(energies, [dot.energy for dot in world.dots])
        push!(food_positions, [food.pos for food in world.food if food.active])
        generation < generations && next_generation!(world)
    end

    history = (
        best=best, avg=average, alive=alive, traits=traits, pos=positions,
        eners=energies, food=food_positions,
        tick=(gens=tick_gens, every=tick_every, pos=tick_positions,
              eners=tick_energies, food=tick_food),
    )
    result = RunResult{typeof(world),T}(
        world, UInt64(seed), string(nameof(typeof(world.rng))), results,
        experiment_spec_hash,
    )
    return result, history
end

function run_tracked(spec::ExperimentSpec; seed::Integer, kwargs...)
    return run_tracked(
        spec.config; seed, experiment_spec_hash=spec_hash(spec), kwargs...,
    )
end
