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

    @testset "senescence kills on schedule" begin
        cfg = default_config(; n_dots=40, n_food=40, death=true,
                             lifespan_base=50, max_ticks=80)
        rng = Xoshiro(21)
        world = create_world(rng, cfg)
        for t in 1:cfg.max_ticks
            step_world!(world)
        end
        aged = count(d -> !d.alive && d.cause == 3, world.dots)
        starved = count(d -> !d.alive && d.cause == 1, world.dots)
        @test aged > 0                       # bodies gave out on schedule
        @test all(d -> d.corpse_spawned == (!d.alive && d.cause != 0), world.dots)
        @test length(world.corpses) == aged + starved   # every body remains
    end

    @testset "corpses carry body mass, not the victim's bank balance" begin
        cfg = default_config(; death=true, corpse_body=2.0f0)
        w = create_world(Xoshiro(33), cfg)
        w.dots[1].energy = -3.0f0        # starved to death
        drop_corpse!(w, w.dots[1])
        @test w.corpses[1].energy ≈ 2.0f0   # body mass independent of life energy
    end

    # Deterministic society mechanics: place two dots, dictate their
    # actions, resolve one social step, check the ledger.
    function social_pair(rng; lineage_a=1, lineage_b=2)
        cfg = default_config(; n_dots=2, n_food=0, society=true)
        w = create_world(rng, cfg)
        ga = random_genome(rng, Float32; lineage=lineage_a)
        gb = random_genome(rng, Float32; lineage=lineage_b)
        w.dots[1] = make_dot(rng, 1, ga, cfg.width, cfg.height, cfg.start_energy)
        w.dots[2] = make_dot(rng, 2, gb, cfg.width, cfg.height, cfg.start_energy)
        for d in w.dots
            d.pos = SVector{2, Float32}(cfg.width / 2, cfg.height / 2)
            d.energy = Float32(5)
        end
        return w
    end
    intent(signal, attack) = begin
        a = MVector{OUT_ACTIONS, Float32}(zeros(Float32, OUT_ACTIONS))
        a[A_SIGNAL] = signal
        a[A_ATTACK] = attack
        SVector(a)
    end

    @testset "society: mutual cooperation pays both" begin
        w = social_pair(Xoshiro(11))
        w.dots[1].last_actions = intent(0.5f0, 0.0f0)
        w.dots[2].last_actions = intent(0.5f0, 0.0f0)
        e1, e2 = w.dots[1].energy, w.dots[2].energy
        resolve_social!(w)
        @test w.dots[1].energy ≈ e1 + w.config.social_bonus
        @test w.dots[2].energy ≈ e2 + w.config.social_bonus
        @test w.dots[1].coop_count == 1 && w.dots[2].coop_count == 1
        @test get(w.dots[1].trust, 2, 0.0) > 0
    end

    @testset "society: liar robs cooperator and gets remembered" begin
        w = social_pair(Xoshiro(12))
        w.dots[1].last_actions = intent(0.5f0, 0.5f0)  # friendly + attack: a lie
        w.dots[2].last_actions = intent(0.5f0, 0.0f0)  # honest cooperator
        e1, e2 = w.dots[1].energy, w.dots[2].energy
        resolve_social!(w)
        @test w.dots[1].defect_count == 1
        @test w.dots[1].lie_count == 1
        @test w.dots[1].energy > e1          # robber profits
        @test w.dots[2].energy < e2          # victim bleeds
        @test get(w.dots[2].trust, 1, 0.0) <= -0.5   # grudge recorded
        @test w.dots[2].coop_count == 0
    end

    @testset "society: burned cooperator punishes the same lineage" begin
        w = social_pair(Xoshiro(13))
        w.dots[2].trust[1] = -1.0            # dot 2 was cheated by lineage 1 before
        w.dots[1].last_actions = intent(0.5f0, 0.0f0)  # (naive?) cooperator
        w.dots[2].last_actions = intent(0.5f0, 0.0f0)  # wants to cooperate...
        e1 = w.dots[1].energy
        resolve_social!(w)
        @test w.dots[2].defect_count == 1    # ...but the grudge turns it defector
        @test w.dots[2].coop_count == 0
        @test w.dots[1].energy < e1          # punishment lands
        @test get(w.dots[1].trust, 2, 0.0) <= -0.5   # punished dot holds a grudge too
        @test get(w.dots[2].trust, 1, 0.0) >= 0.0    # robber's opinion of victim rose
    end

    # Deterministic language mechanics: two dots, a hidden state, a broadcast,
    # a reaction. resolve_language! is the whole game in one step.
    @testset "language implies signals" begin
        @test default_config(; language=true).signals == true
    end

    @testset "language: a correctly-read broadcast pays both" begin
        cfg = default_config(; n_dots=8, n_food=0, language=true,
                             signal_radius=4.0f0, comm_bonus=0.15f0)
        w = create_world(Xoshiro(77), cfg)
        for d in w.dots
            d.pos = SVector{2,Float32}(10, 10)
            d.energy = Float32(5)          # mid -> neutral by default
        end
        # speaker (3) is safe and vocalizes +0.9; listener (4) reacts by
        # accelerating hard (the correct reaction for SAFE).
        w.dots[3].pos = SVector{2,Float32}(1, 1); w.dots[3].energy = Float32(10)
        w.dots[3].signal = 0.9f0
        w.dots[4].pos = SVector{2,Float32}(2, 1)
        a = MVector{OUT_ACTIONS,Float32}(zeros(Float32, OUT_ACTIONS)); a[A_ACCEL] = 1.0f0
        w.dots[4].last_actions = SVector(a)
        resolve_language!(w)
        @test w.dots[3].comm_send == 1
        @test w.dots[4].comm_recv == 1
        @test w.dots[3].fitness ≈ cfg.comm_bonus
        @test w.dots[4].fitness ≈ cfg.comm_bonus
    end

    @testset "language: a wrong reaction earns nothing" begin
        cfg = default_config(; n_dots=8, n_food=0, language=true,
                             signal_radius=4.0f0, comm_bonus=0.15f0)
        w = create_world(Xoshiro(78), cfg)
        for d in w.dots
            d.pos = SVector{2,Float32}(10, 10)
            d.energy = Float32(5)
        end
        w.dots[3].pos = SVector{2,Float32}(1, 1); w.dots[3].energy = Float32(10)
        w.dots[3].signal = 0.9f0
        w.dots[4].pos = SVector{2,Float32}(2, 1)
        a = MVector{OUT_ACTIONS,Float32}(zeros(Float32, OUT_ACTIONS)); a[A_ACCEL] = 0.0f0
        w.dots[4].last_actions = SVector(a)   # safe speaker wants activity; listener idle -> wrong
        resolve_language!(w)
        @test w.dots[3].comm_send == 0
        @test w.dots[4].comm_recv == 0
        @test w.dots[3].fitness == 0
        @test w.dots[4].fitness == 0
    end

    @testset "language config runs" begin
        cfg = default_config(; n_dots=40, n_food=40, language=true,
                             predation=true, max_ticks=60)
        world = run_headless(cfg; generations=10)
        @test world.generation == 11
    end
end
