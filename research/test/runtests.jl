using Test
include(joinpath(@__DIR__, "..", "src", "Research.jl"))
using .Research
using .Research.Scientific
using .Research.Evaluation
using .Research.Contracts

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

@testset "Julia aligned evaluation" begin
    rows=[(trajectory_id=i,seed=i <= 2 ? 1 : 2,generation=1,lineage=i,cooperation_rate=Float64(i),defection_rate=0.0,deception_rate=0.0,attack_rate=0.0,signal_rate=0.0,survival_duration=1.0,energy_efficiency=NaN,interaction_frequency=0.0,movement_efficiency=0.0) for i in 1:4]
    x=[1.0 0; 0 1; 1 1; 2 1]
    r=descriptor_probes((embeddings=x[1:2,:],descriptors=rows[1:2]),(embeddings=x[3:4,:],descriptors=rows[3:4]))
    @test haskey(r,"cooperation_rate")
    @test retrieval_report(x,rows;k=1,cross_seed=false).queries == 4
end

@testset "frozen research contract" begin
    @test SCHEMA_VERSION == "dots-repr-1"
    @test :lineage in REQUIRED_COLUMNS
    @test :genome_speed ∉ PRIMARY_FEATURE_COLUMNS
    @test :movement_delta_x in PRIMARY_FEATURE_COLUMNS
    @test :cooperation_rate in DESCRIPTOR_COLUMNS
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
