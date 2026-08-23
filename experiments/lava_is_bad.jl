# lava_is_bad.jl
# Add red patches that kill. Now food near lava is valuable, so some
# bloodlines become cautious cowards and others evolve "FUCK IT WE BALL".

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
include("../src/DotsSim.jl")
using .DotsSim
include("../viz/visualize.jl")

cfg = default_config(;
    n_dots = 200,
    n_food = 60,
    lava = true,
    max_ticks = 300,
)

println("dots-sim // lava_is_bad")
println("Lava appeared. Plotting evolved risk tolerance in 3... 2... 1...")
live_view(cfg; generations = 200)
