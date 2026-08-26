using Test
using Arrow
using TOML
include(joinpath(@__DIR__, "..", "..", "src", "DotsSim.jl"))
using .DotsSim
include(joinpath(@__DIR__, "..", "src", "TrajectoryCore.jl"))

@testset "trajectory export helpers" begin
    cfg = build_config("society"; n_dots=2, n_food=1, max_ticks=1)
    @test length(config_hash(cfg)) == 64
    @test dataset_id("society", 1, 1, cfg, "commit") != dataset_id("society", 2, 1, cfg, "commit")
end
