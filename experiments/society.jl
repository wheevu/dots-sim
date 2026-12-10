# society.jl
# One extra sensor (other_dot_signal) and one extra output (broadcast_signal).
# We do NOT define what signals mean. Evolution may invent communication,
# cooperation, deception, and parasitism entirely on its own.

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "viz"))
using DotsSim
include("../viz/visualize.jl")

cfg = experiment_spec("signals").config
SEED = isempty(ARGS) ? 12345 : parse(Int, first(ARGS))

println("dots-sim // society")
println("Signals exist. We defined nothing about their meaning. Let's watch.")
live_view(cfg; seed=SEED, generations=200)
