# src/Dot.jl
# A dot: a tiny agent. The struct lives here; world-dependent behavior is
# split across the sensing, movement, feeding, combat, social, and mortality modules.

mutable struct Dot{T<:AbstractFloat, IN, HID, OUT}
    id::Int                 # generation-local slot id
    birth_id::Int64         # persistent identity across this agent's life
    genome_id::Int64        # identity of this birth's inherited genome
    parent_a_id::Int64
    parent_b_id::Int64
    birth_generation::Int
    pos::SVector{2, T}
    vel::SVector{2, T}
    heading::T            # facing angle, radians
    energy::T
    age::Int
    alive::Bool
    genome::Genome{T, IN, HID, OUT}
    fitness::T
    food_eaten::Int
    kills::Int
    wall_hits::Int
    scavenged::Int       # corpses eaten (death experiment)
    cause::Int           # 0 alive, 1 starved, 2 killed, 3 old age
    corpse_spawned::Bool # guards double-spawning a corpse
    coop_count::Int      # times this dot mutually cooperated (society)
    defect_count::Int    # times this dot defected on a cooperator (society)
    lie_count::Int       # times it signalled friendly but defected (society)
    punishment_count::Int
    deception_attempt_count::Int
    robbery_count::Int
    social_opportunities::Int
    trust::Dict{Int, T}  # lineage id -> running opinion (-2 bad .. +2 good)
    signal::T             # most recent broadcast (society experiment)
    private_state::UInt8   # M4 hidden state: 0 none, 1 safe, 2 needs help
    comm_send::Int        # times this dot's broadcast was understood (language)
    comm_recv::Int        # times this dot reacted to a broadcast (language)
    attacks_attempted::Int   # raw A_ATTACK > 0 emitted this tick (bookkeeping only)
    attacks_received::Int    # actual positive-damage hits taken this tick (bookkeeping only)
    last_actions::SVector{OUT, T}  # stored each tick for serial eat/attack resolution
end

function make_dot(rng::AbstractRNG, id::Int, genome::Genome{T, IN, HID, OUT},
                  width::T, height::T, start_energy::T;
                  birth_id::Integer=id, genome_id::Integer=birth_id,
                  parent_a_id::Integer=0, parent_b_id::Integer=0,
                  birth_generation::Int=1) where {T, IN, HID, OUT}
    pos = SVector{2, T}(rand(rng, T) * width, rand(rng, T) * height)
    heading = rand(rng, T) * T(2π)
    Dot{T, IN, HID, OUT}(
        id, Int64(birth_id), Int64(genome_id), Int64(parent_a_id),
        Int64(parent_b_id), birth_generation,
        pos, SVector{2, T}(0, 0), heading,
        start_energy, 0, true, genome,
        zero(T), 0, 0, 0, 0, 0, false, 0, 0, 0,
        0, 0, 0, 0, Dict{Int, T}(), zero(T),
        UInt8(0), 0, 0, 0, 0,
        SVector{OUT, T}(zeros(T, OUT)),
    )
end

# Reset a dot for the next generation while keeping its genome.
function reset_dot!(d::Dot{T, IN, HID, OUT}, rng::AbstractRNG,
                    width::T, height::T, start_energy::T) where {T, IN, HID, OUT}
    d.pos     = SVector{2, T}(rand(rng, T) * width, rand(rng, T) * height)
    d.vel     = SVector{2, T}(0, 0)
    d.heading = rand(rng, T) * T(2π)
    d.energy  = start_energy
    d.age     = 0
    d.alive   = true
    d.fitness = zero(T)
    d.food_eaten = 0
    d.kills       = 0
    d.wall_hits   = 0
    d.scavenged    = 0
    d.cause        = 0
    d.corpse_spawned = false
    d.coop_count    = 0
    d.defect_count  = 0
    d.lie_count     = 0
    d.punishment_count = 0
    d.deception_attempt_count = 0
    d.robbery_count = 0
    d.social_opportunities = 0
    empty!(d.trust)
    d.signal      = zero(T)
    d.private_state = UInt8(0)
    d.comm_send   = 0
    d.comm_recv   = 0
    d.attacks_attempted = 0
    d.attacks_received  = 0
    d.last_actions = SVector{OUT, T}(zeros(T, OUT))
    return d
end
