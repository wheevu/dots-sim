using Test
include(joinpath(@__DIR__, "..", "src", "Research.jl"))
using .Research
using .Research.Scientific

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

@testset "Julia scientific primitives" begin
    x=[1.0 2 3; 2 3 4; 3 4 5; 4 5 6]
    s=fit_standardizer(x); @test maximum(abs.(transform(s,x))) < 2
    p=fit_pca(x; components=2); @test size(transform(p,x)) == (4,2)
    @test isapprox(r2([1,2,3],[1,2,3]),1.0)
    @test isapprox(spearman([1,2,3],[1,2,3]),1.0)
    d=embedding_diagnostics(x); @test d.n == 4; @test d.dimensions == 3
    @test length(retrieve(x,[1,2,3,4],[1,2,2,3],[1,1,2,3],1; k=2,cross_seed=true)) == 2
end
