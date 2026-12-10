# eat_the_damn_food.jl
# Milestone 0. Dots that are born stupid must learn to eat the damn food
# without smashing their faces into the wall. No training. No backprop.
# Just survive, reproduce, mutate, repeat.

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "viz"))
using DotsSim
include("../viz/visualize.jl")

cfg = experiment_spec("food-only").config
SEED = isempty(ARGS) ? 12345 : parse(Int, first(ARGS))

println("dots-sim // eat_the_damn_food")
println("200 idiots. One task: eat the food. Let's see what survives.")
live_view(cfg; seed=SEED, generations=200)
