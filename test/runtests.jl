using Test
include("../src/DotsSim.jl")
using .DotsSim
using Random, StaticArrays, LinearAlgebra

@testset "dots-sim core" begin
    @testset "brain shape + think" begin
        rng = Xoshiro(1)
        b = random_brain(rng, Float32)
        s = SVector{IN_SENSORS, Float32}(randn(Float32, IN_SENSORS))
        a = think(b, s)
        @test length(a) == OUT_ACTIONS
        @test all(-1.0001f0 .<= a .<= 1.0001f0)
    end

    @testset "mutation changes params" begin
        rng = Xoshiro(2)
        b = random_brain(rng, Float32)
        b2 = mutate(rng, b)
        @test b.w1 !== b2.w1
    end

    @testset "genome crossover + mutate" begin
        rng = Xoshiro(3)
        g1 = random_genome(rng, Float32)
        g2 = random_genome(rng, Float32)
        c = crossover(rng, g1, g2)
        @test c isa Genome
        m = mutate(rng, g1)
        @test m isa Genome
    end

    @testset "headless run is finite and progresses" begin
        cfg = default_config(; n_dots=60, n_food=60, max_ticks=120)
        world = run_headless(cfg; generations=25)
        @test world.generation == 26
        @test isfinite(world.best_fitness)
        @test isfinite(world.avg_fitness)
        @test sum(d.food_eaten for d in world.dots) >= 0
    end

    @testset "predation config runs" begin
        cfg = default_config(; n_dots=40, n_food=40, predation=true,
                             aggression_base=0.5, max_ticks=80)
        world = run_headless(cfg; generations=10)
        @test world.generation == 11
    end

    @testset "signals config runs" begin
        cfg = default_config(; n_dots=40, n_food=40, signals=true, max_ticks=80)
        world = run_headless(cfg; generations=10)
        @test world.generation == 11
    end

    @testset "sexual config runs" begin
        cfg = default_config(; n_dots=40, n_food=40, sexual=true, max_ticks=80)
        world = run_headless(cfg; generations=10)
        @test world.generation == 11
    end
end
