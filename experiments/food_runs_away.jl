# food_runs_away.jl
# Food moves now. Simple attraction no longer works; dots need prediction
# and interception trajectories.

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "viz"))
using DotsSim
include("../viz/visualize.jl")

cfg = experiment_spec("moving-food").config
SEED = isempty(ARGS) ? 12345 : parse(Int, first(ARGS))

println("dots-sim // food_runs_away")
println("The food learned to run. Now the dots need to intercept.")
live_view(cfg; seed=SEED, generations=200)
