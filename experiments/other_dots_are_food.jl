# other_dots_are_food.jl
# Give them an attack output. Herbivores and predators can emerge WITHOUT
# us defining either. That is the entire point.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
include("../src/DotsSim.jl")
using .DotsSim
include("../viz/visualize.jl")

cfg = default_config(;
    n_dots = 200,
    n_food = 40,
    predation = true,
    aggression_base = 0.5,
    max_ticks = 300,
)

println("dots-sim // other_dots_are_food")
println("Oh no. Other dots are food now. Ecology, but accidental.")
live_view(cfg; generations = 200)
