# other_dots_are_food.jl
# Give them an attack output. Herbivores and predators can emerge WITHOUT
# us defining either. That is the entire point.

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "viz"))
using DotsSim
include("../viz/visualize.jl")

cfg = experiment_spec("ecology"; n_food=40, aggression_base=0.5).config
SEED = isempty(ARGS) ? 12345 : parse(Int, first(ARGS))

println("dots-sim // other_dots_are_food")
println("Oh no. Other dots are food now. Ecology, but accidental.")
live_view(cfg; seed=SEED, generations=200)
