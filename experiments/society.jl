# society.jl
# One extra sensor (other_dot_signal) and one extra output (broadcast_signal).
# We do NOT define what signals mean. Evolution may invent communication,
# cooperation, deception, and parasitism entirely on its own.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
include("../src/DotsSim.jl")
using .DotsSim
include("../viz/visualize.jl")

cfg = default_config(;
    n_dots = 200,
    n_food = 60,
    signals = true,
    max_ticks = 300,
)

println("dots-sim // society")
println("Signals exist. We defined nothing about their meaning. Let's watch.")
live_view(cfg; generations = 200)
