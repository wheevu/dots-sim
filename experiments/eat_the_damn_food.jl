# eat_the_damn_food.jl
# Milestone 0. Dots that are born stupid must learn to eat the damn food
# without smashing their faces into the wall. No training. No backprop.
# Just survive, reproduce, mutate, repeat.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
include("../src/DotsSim.jl")
using .DotsSim
include("../viz/visualize.jl")

cfg = default_config(;
    n_dots = 200,
    n_food = 60,
    moving_food = false,
    lava = false,
    predation = false,
    sexual = false,
    signals = false,
    max_ticks = 300,
)

println("dots-sim // eat_the_damn_food")
println("200 idiots. One task: eat the food. Let's see what survives.")
live_view(cfg; generations = 200)
