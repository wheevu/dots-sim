# lava_is_bad.jl
# Add red patches that kill. Now food near lava is valuable, so some
# bloodlines become cautious cowards and others evolve "FUCK IT WE BALL".

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "viz"))
using DotsSim
include("../viz/visualize.jl")

cfg = experiment_spec("lava").config
SEED = isempty(ARGS) ? 12345 : parse(Int, first(ARGS))

println("dots-sim // lava_is_bad")
println("Lava appeared. Plotting evolved risk tolerance in 3... 2... 1...")
live_view(cfg; seed=SEED, generations=200)
