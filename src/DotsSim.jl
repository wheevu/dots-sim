module DotsSim

using StaticArrays
using Random
using LinearAlgebra

# =====================================================================
# Fixed brain geometry.
# Every dot, in every experiment, has exactly this brain shape.
# Traits (speed/vision/metabolism/aggression) change what the sensors
# mean and how strong the outputs are, but the network itself never
# resizes. That is the "fixed-size neural brain" promise.
# =====================================================================
const T_DEFAULT    = Float32
const IN_SENSORS   = 8
const OUT_ACTIONS  = 6
const HID_DEFAULT  = 8

# Sensor vector layout (length IN_SENSORS = 8)
const S_FOOD_SIN   = 1   # sin(relative angle to nearest food)  [-1, 1]
const S_FOOD_COS   = 2   # cos(relative angle to nearest food)  [-1, 1]
const S_FOOD_DIST  = 3   # distance to nearest food, normalized  [0, 1]
const S_ENEMY_SIN  = 4   # sin(relative angle to nearest other dot) [-1, 1]
const S_ENEMY_COS  = 5   # cos(relative angle to nearest other dot) [-1, 1]
const S_WALL_DIST  = 6   # distance to nearest wall, normalized  [0, 1]
const S_ENERGY     = 7   # current energy, normalized            [0, 1]
const S_SIGNAL     = 8   # broadcast signal of nearest other dot [-1, 1]

# Action vector layout (length OUT_ACTIONS = 6)
const A_TURN_LEFT  = 1
const A_TURN_RIGHT = 2
const A_ACCEL      = 3
const A_EAT        = 4
const A_ATTACK     = 5
const A_SIGNAL     = 6

# =====================================================================
# Evolutionary hyperparameters shared by Brain.mutate and Genome.mutate.
# Defined here (not in Genome.jl) so both layers can see it without
# forward-reference problems.
# =====================================================================
struct EvoParams{T<:AbstractFloat}
    weight_rate::T
    weight_scale::T
    trait_rate::T
    trait_scale::T
end
function EvoParams{T}(; weight_rate=T(0.1), weight_scale=T(0.05),
                        trait_rate=T(0.2), trait_scale=T(0.05)) where T
    EvoParams{T}(weight_rate, weight_scale, trait_rate, trait_scale)
end
EvoParams(; kwargs...) = EvoParams{T_DEFAULT}(; kwargs...)
EvoParams(::Type{T}) where {T} = EvoParams{T}()

include("Brain.jl")
include("Genome.jl")
include("Dot.jl")
include("World.jl")
include("Evolution.jl")
include("Simulation.jl")

export Brain, Genome, Dot, World, Food, LavaPatch, Corpse, SimConfig, EvoParams,
       think, mutate, crossover, random_brain, random_genome,
       make_dot, reset_dot!, TraceFrame,
        create_world, step_world!, resolve_social!, resolve_language!, sense, act!, nearest_food,
        drop_corpse!, lifespan_of, lang_context,
        next_generation!, default_config, run_simulation, run_headless, run_tracked,
       IN_SENSORS, OUT_ACTIONS, HID_DEFAULT,
       S_FOOD_SIN, S_FOOD_COS, S_FOOD_DIST, S_ENEMY_SIN, S_ENEMY_COS,
       S_WALL_DIST, S_ENERGY, S_SIGNAL,
       A_TURN_LEFT, A_TURN_RIGHT, A_ACCEL, A_EAT, A_ATTACK, A_SIGNAL

end # module DotsSim
