using Test
using Arrow
using DotsSim
using TOML
using Tables

include(joinpath(@__DIR__, "..", "src", "TrajectoryCore.jl"))

@testset "trajectory export" begin
    spec = build_spec("society"; n_dots=2, n_food=1, max_ticks=2)
    source = (commit="commit", dirty=false, dirty_hash="")
    @test length(config_hash(spec.config)) == 64
    @test dataset_id(spec, 1, 1, source) != dataset_id(spec, 2, 1, source)
    @test environment_id(spec) != spec.id

    mktempdir() do directory
        output = joinpath(directory, "dataset")
        run_export(
            experiment="society", seed=7, generations=2, output=output,
            n_dots=4, n_food=2, max_ticks=3,
        )
        verified = verify_dataset(output)
        @test verified.files == 2
        @test verified.rows > 0
        @test isfile(joinpath(output, "genealogy.arrow"))
        manifest = TOML.parsefile(joinpath(output, "manifest.toml"))
        @test manifest["rng_type"] == "Xoshiro"
        @test manifest["seed"] == 7
        @test manifest["source_dirty"]
        @test manifest["source_dirty_hash"] != ""
        @test manifest["config"]["n_dots"] == 4
        @test manifest["experiment_spec_hash"] == spec_hash(
            build_spec("society"; n_dots=4, n_food=2, max_ticks=3),
        )
        @test manifest["genealogy"]["rows"] >= 4
        table = Arrow.Table(joinpath(output, "transitions", "generation_1.arrow"))
        names = Set(Symbol.(Tables.columnnames(table)))
        @test Set((
            :birth_id, :genome_id, :parent_a_id, :parent_b_id,
            :punishment_interactions, :deception_attempts, :successful_robberies,
            :social_opportunities, :experiment_spec_hash, :protocol_id,
        )) <= names
        @test all(table.trajectory_id .== first(table.trajectory_id)) == false

        open(joinpath(output, "transitions", "generation_1.arrow"), "a") do io
            write(io, UInt8(0))
        end
        @test_throws ErrorException verify_dataset(output)
    end
end
