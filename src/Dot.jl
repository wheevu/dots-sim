# src/Dot.jl
# A dot: a tiny agent. The struct lives here; the sensing and acting
# logic lives in World.jl because it must read the whole world at once.

mutable struct Dot{T<:AbstractFloat, IN, HID, OUT}
    id::Int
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
    trust::Dict{Int, Float64}  # lineage id -> running opinion (-2 bad .. +2 good)
    signal::T             # most recent broadcast (society experiment)
    attacked_this_tick::Bool   # set in the predation step; drives the language game
    comm_send::Int        # times this dot's broadcast was understood (language)
    comm_recv::Int        # times this dot reacted to a broadcast (language)
    attacks_attempted::Int   # raw A_ATTACK > 0 emitted this tick (bookkeeping only)
    attacks_received::Int    # actual positive-damage hits taken this tick (bookkeeping only)
    last_actions::SVector{OUT, T}  # stored each tick for serial eat/attack resolution
end

function make_dot(rng::AbstractRNG, id::Int, genome::Genome{T, IN, HID, OUT},
                  width::T, height::T, start_energy::T) where {T, IN, HID, OUT}
    pos = SVector{2, T}(rand(rng, T) * width, rand(rng, T) * height)
    heading = rand(rng, T) * T(2π)
    Dot{T, IN, HID, OUT}(
        id, pos, SVector{2, T}(0, 0), heading,
        start_energy, 0, true, genome,
        zero(T), 0, 0, 0, 0, 0, false, 0, 0, 0,
        Dict{Int, Float64}(), zero(T),
        false, 0, 0, 0, 0,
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
    empty!(d.trust)
    d.signal      = zero(T)
    d.attacked_this_tick = false
    d.comm_send   = 0
    d.comm_recv   = 0
    d.attacks_attempted = 0
    d.attacks_received  = 0
    d.last_actions = SVector{OUT, T}(zeros(T, OUT))
    return d
end
