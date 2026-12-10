# World state and explicit tick orchestration.

mutable struct World{T<:AbstractFloat,IN,HID,OUT,R<:AbstractRNG}
    width::T
    height::T
    dots::Vector{Dot{T,IN,HID,OUT}}
    food::Vector{Food{T}}
    lava::Vector{LavaPatch{T}}
    corpses::Vector{Corpse{T}}
    rng::R
    seed::UInt64
    config::SimConfig{T}
    generation::Int
    tick::Int
    best_fitness::T
    avg_fitness::T
    evaluation_finalized::Bool
    next_birth_id::Int64
    next_genome_id::Int64
    last_ledger::TickLedger{T}
end

function create_world(rng::R, config::SimConfig{T}; seed::Integer) where {R<:AbstractRNG,T}
    seed >= 0 || throw(ArgumentError("seed must be nonnegative"))
    validate_config(config)
    IN, HID, OUT = IN_SENSORS, HID_DEFAULT, OUT_ACTIONS
    genomes = [
        random_genome(rng, T; aggression=config.aggression_base, lineage=i)
        for i in 1:config.n_dots
    ]
    dots = [
        make_dot(
            rng, i, genomes[i], config.width, config.height, config.start_energy;
            birth_id=i, genome_id=i, birth_generation=1,
        )
        for i in 1:config.n_dots
    ]
    food = [
        begin
            p = SVector{2,T}(rand(rng, T) * config.width, rand(rng, T) * config.height)
            v = config.moving_food ? SVector{2,T}(randn(rng, T), randn(rng, T)) : SVector{2,T}(0, 0)
            Food{T}(p, v, true)
        end
        for _ in 1:config.n_food
    ]
    lava = LavaPatch{T}[]
    if config.lava
        for _ in 1:max(1, div(config.n_food, 4))
            center = SVector{2,T}(rand(rng, T) * config.width, rand(rng, T) * config.height)
            push!(lava, LavaPatch{T}(center, T(2)))
        end
    end
    world = World{T,IN,HID,OUT,R}(
        config.width, config.height, dots, food, lava, Corpse{T}[], rng,
        UInt64(seed), config, 1, 0, zero(T), zero(T), false,
        Int64(config.n_dots + 1), Int64(config.n_dots + 1), TickLedger{T}(0),
    )
    config.language && assign_language_states!(world)
    return world
end

function create_world(seed::Integer, config::SimConfig; rng_type::Type{<:AbstractRNG}=Xoshiro)
    return create_world(rng_type(seed), config; seed=seed)
end

function step_world!(world::World{T,IN,HID,OUT}; observer=nothing) where {T,IN,HID,OUT}
    world.evaluation_finalized &&
        throw(ArgumentError("cannot step a generation after its fitness was finalized"))
    n = length(world.dots)
    ledger = TickLedger{T}(world.tick + 1)
    world.last_ledger = ledger

    for d in world.dots
        d.attacks_attempted = 0
        d.attacks_received = 0
    end
    snapshot = TickSnapshot{T}(
        [d.pos for d in world.dots],
        [d.signal for d in world.dots],
        [d.energy for d in world.dots],
        [d.alive for d in world.dots],
    )
    pre = observer === nothing ? nothing : trace_counter_snapshot(world)
    intents = build_intents(world, snapshot)

    apply_movement!(world, intents)
    move_environment!(world)
    resolve_feeding!(world, intents, ledger)
    world.config.predation && resolve_attacks!(world, intents, snapshot, ledger)
    world.config.society && resolve_social!(world, intents, ledger)
    world.config.language && resolve_language!(world, intents, ledger)
    resolve_hazards!(world)
    resolve_mortality!(world, snapshot.alive, ledger)

    world.tick += 1
    if observer !== nothing
        observer(world, make_trace_frame(world, snapshot, intents, pre))
    end
    return world
end
