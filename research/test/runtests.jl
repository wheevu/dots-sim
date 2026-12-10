using Test
include(joinpath(@__DIR__, "..", "src", "Research.jl"))
using .Research
using .Research.Scientific
using .Research.Evaluation
using .Research.Contracts
using .Research.Dataset
using .Research.Baselines
using .Research.Analysis

@testset "Julia research layer" begin
    data = Dict{Symbol,Vector}(
        :trajectory_id => [1, 1, 2], :seed => [1,1,1], :generation => [1,1,1], :lineage => [1,1,2],
        :scenario_family => ["society","society","society"], :energy => [2.,1.,3.],
        :position_x => [0.,1.,0.], :position_y => [0.,0.,0.], :signal_emitted => [0.,.5,0.],
        :cooperation_interactions => [1,0,0], :defection_interactions => [0,1,0], :deception_interactions => [0,1,0],
        :punishment_interactions => [0,0,0], :deception_attempts => [0,1,0],
        :successful_robberies => [0,1,0], :social_opportunities => [1,1,0],
        :attacks_attempted => [0,1,0], :attacks_received => [0,0,0], :food_eaten => [1,0,1],
        :corpse_consumption => [0,0,0], :kills => [0,0,0])
    ds = Research.descriptors(data)
    @test length(ds) == 2
    @test ds[1].cooperation_rate == 0.5
    @test isfinite(ds[1].energy_efficiency)
    @test Research.dataset_report isa Function
end

@testset "Julia aligned evaluation" begin
    rows=[(trajectory_id=i,seed=i <= 2 ? 1 : 2,generation=1,lineage=i,
      cooperation_rate=Float64(i),defection_rate=0.0,deception_rate=0.0,
      attack_rate=0.0,signal_rate=0.0,survival_duration=1.0,
      energy_efficiency=NaN,interaction_frequency=0.0,movement_efficiency=0.0) for i in 1:6]
    x=[1.0 0; 0 1; 1 1; 2 1; 3 1; 4 1]
    r=descriptor_probes((embeddings=x[1:2,:],descriptors=rows[1:2]),(embeddings=x[3:4,:],descriptors=rows[3:4]))
    @test haskey(r,"cooperation_rate")
    @test hasproperty(r["cooperation_rate"].ridge,:rmse)
    protocol=descriptor_probe_protocol(
        (embeddings=x[1:2,:],descriptors=rows[1:2]),
        (embeddings=x[3:4,:],descriptors=rows[3:4]),
        (embeddings=x[5:6,:],descriptors=rows[5:6]); lambdas=(0.0,1.0),
    )
    @test protocol["cooperation_rate"].selected_lambda in (0.0,1.0)
    @test retrieval_report(x,rows;k=1,cross_seed=false).queries == 6
end

@testset "frozen research contract" begin
    @test SCHEMA_VERSION == "dots-repr-2"
    @test :lineage in REQUIRED_COLUMNS
    @test :genome_speed ∉ PRIMARY_FEATURE_COLUMNS
    @test :movement_delta_x in PRIMARY_FEATURE_COLUMNS
    @test :cooperation_rate in DESCRIPTOR_COLUMNS
end

@testset "dataset split contract" begin
    d=Dict(:trajectory_id=>[1,1,2,2],:seed=>[1,1,2,2],:generation=>[1,1,1,1],:lineage=>[1,1,2,2],
      :trajectory_step=>[1,2,1,2],:is_trajectory_start=>[true,false,true,false],:is_trajectory_end=>[false,true,false,true])
    for c in REQUIRED_COLUMNS
        haskey(d,c) || (d[c]=c in (:schema_version,:dataset_protocol_version,
                                   :protocol_id,:experiment_spec_hash,:experiment,
                                   :scenario_family,:environment_id) ?
            ["x","x","x","x"] :
            c in (:is_trajectory_start,:is_trajectory_end,:censored,:alive,
                  :intent_eat,:intent_attack,:intent_signal) ?
            [true,false,true,false] : zeros(4))
    end
    @test leakage_audit(Dict("train"=>[1],"test"=>[2])).ok
end

@testset "baseline math" begin
    x=[1.0 2; 2 4; 3 6; 4 8]
    b=Baselines.pca_baseline(x;components=1)
    @test size(b.matrix)==(4,1)
end

@testset "analysis diagnostics" begin
    @test category((deception_rate=.03,attack_rate=0.0,cooperation_rate=0.0)) == :deceptive
    x=[1.0 0; 1.1 0; 4 4; 4.1 4]
    @test shortcut_score(x,[1,1,2,2]).accuracy > .9
    l=lineage_distances(x,[1,1,2,2],[1,1,2,3]); @test l.within_count == 1
    rows=[(seed=i <= 2 ? 1 : 2,value=Float64(i)) for i in 1:4]
    interval=seed_bootstrap(rows,r->sum(getfield.(r,:value))/length(r);iterations=20)
    @test interval.seeds == 2
end

@testset "Julia scientific primitives" begin
    x=[1.0 2 3; 2 3 4; 3 4 5; 4 5 6]
    s=fit_standardizer(x); @test maximum(abs.(transform(s,x))) < 2
    p=fit_pca(x; components=2); @test size(transform(p,x)) == (4,2)
    @test isapprox(r2([1,2,3],[1,2,3]),1.0)
    @test isapprox(rmse([1,2,3],[1,2,3]),0.0)
    @test isapprox(spearman([1,2,3],[1,2,3]),1.0)
    d=embedding_diagnostics(x); @test d.n == 4; @test d.dimensions == 3
    @test length(retrieve(x,[1,2,3,4],[1,2,2,3],[1,1,2,3],1; k=2,cross_seed=true)) == 2
end
