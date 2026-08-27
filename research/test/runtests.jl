using Test
include(joinpath(@__DIR__, "..", "src", "Research.jl"))
using .Research

@testset "Julia research layer" begin
    data = Dict{Symbol,Vector}(
        :trajectory_id => [1, 1, 2], :seed => [1,1,1], :generation => [1,1,1], :lineage => [1,1,2],
        :position_x => [0.,1.,0.], :position_y => [0.,0.,0.], :signal_emitted => [0.,.5,0.],
        :cooperation_interactions => [1,0,0], :defection_interactions => [0,1,0], :deception_interactions => [0,1,0],
        :attacks_attempted => [0,1,0], :attacks_received => [0,0,0], :food_eaten => [1,0,1],
        :corpse_consumption => [0,0,0], :kills => [0,0,0])
    ds = Research.descriptors(data)
    @test length(ds) == 2
    @test ds[1].cooperation_rate == 0.5
    @test Research.dataset_report isa Function
end
