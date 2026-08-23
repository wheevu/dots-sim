# food_runs_away.jl
# Food moves now. Simple attraction no longer works; dots need prediction
# and interception trajectories.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
include("../src/DotsSim.jl")
using .DotsSim
include("../viz/visualize.jl")

cfg = default_config(;
    n_dots = 200,
    n_food = 60,
    moving_food = true,
    max_ticks = 300,
)

println("dots-sim // food_runs_away")
println("The food learned to run. Now the dots need to intercept.")
live_view(cfg; generations = 200)
