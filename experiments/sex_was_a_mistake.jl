# sex_was_a_mistake.jl
# Two genomes can now combine. Congratulations: we invented dating, and
# with it crossover over both brain and morphology.

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "viz"))
using DotsSim
include("../viz/visualize.jl")

cfg = experiment_spec("sexual").config
SEED = isempty(ARGS) ? 12345 : parse(Int, first(ARGS))

println("dots-sim // sex_was_a_mistake")
println("Genomes can now combine. Evolutionary pressure over body AND behavior.")
live_view(cfg; seed=SEED, generations=200)
