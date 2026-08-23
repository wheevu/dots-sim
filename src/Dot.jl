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
    signal::T             # most recent broadcast (society experiment)
    last_actions::SVector{OUT, T}  # stored each tick for serial eat/attack resolution
end

function make_dot(rng::AbstractRNG, id::Int, genome::Genome{T, IN, HID, OUT},
                  width::T, height::T, start_energy::T) where {T, IN, HID, OUT}
    pos = SVector{2, T}(rand(rng, T) * width, rand(rng, T) * height)
    heading = rand(rng, T) * T(2π)
    Dot{T, IN, HID, OUT}(
        id, pos, SVector{2, T}(0, 0), heading,
        start_energy, 0, true, genome,
        zero(T), 0, 0, 0, zero(T), SVector{OUT, T}(zeros(T, OUT)),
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
    d.signal      = zero(T)
    d.last_actions = SVector{OUT, T}(zeros(T, OUT))
    return d
end
