# sex_was_a_mistake.jl
# Two genomes can now combine. Congratulations: we invented dating, and
# with it crossover over both brain and morphology.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
include("../src/DotsSim.jl")
using .DotsSim
include("../viz/visualize.jl")

cfg = default_config(;
    n_dots = 200,
    n_food = 60,
    sexual = true,
    max_ticks = 300,
)

println("dots-sim // sex_was_a_mistake")
println("Genomes can now combine. Evolutionary pressure over body AND behavior.")
live_view(cfg; generations = 200)
