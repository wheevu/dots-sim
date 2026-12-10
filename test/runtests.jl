using Test
using DotsSim
using Aqua
using Random
using StaticArrays

Aqua.test_all(DotsSim; ambiguities=false, persistent_tasks=false)

function constant_brain(::Type{T}=Float32; actions=Dict{Int,T}()) where {T}
    output_bias = zeros(T, OUT_ACTIONS)
    for (index, value) in actions
        output_bias[index] = value
    end
    return Brain{T,IN_SENSORS,HID_DEFAULT,OUT_ACTIONS}(
        zeros(T, HID_DEFAULT, IN_SENSORS), zeros(T, HID_DEFAULT),
        zeros(T, OUT_ACTIONS, HID_DEFAULT), output_bias,
    )
end

function install_brain!(dot, brain; aggression=dot.genome.aggression)
    genome = dot.genome
    dot.genome = Genome(
        brain, genome.speed, genome.vision, genome.metabolism, Float32(aggression),
        genome.longevity, genome.lineage,
    )
    return dot
end

function place!(dot, x, y)
    dot.pos = SVector{2,Float32}(x, y)
    dot.heading = 0.0f0
    return dot
end

@testset "dots-sim core" begin
    @testset "brain and mutation contracts" begin
        rng = Xoshiro(1)
        brain = random_brain(rng, Float32)
        sensors = SVector{IN_SENSORS,Float32}(randn(Float32, IN_SENSORS))
        actions = think(brain, sensors)
        @test length(actions) == OUT_ACTIONS
        @test all(-1.0001f0 .<= actions .<= 1.0001f0)
        @test mutate(rng, brain).w1 !== brain.w1
        @test crossover(rng, random_genome(rng), random_genome(rng)) isa Genome
    end

    @testset "configuration rejects invalid values and mechanic collisions" begin
        @test default_config(dt=0.1).dt == 0.1f0
        for kwargs in (
            (; dt=0), (; width=0), (; height=-1), (; n_dots=-1), (; n_food=-1),
            (; eat_radius=-1), (; attack_threshold=1.1), (; social_max_partners=0),
            (; width=Inf), (; social_bonus=Inf),
        )
            @test_throws ArgumentError default_config(; kwargs...)
        end
        @test_throws ArgumentError EvoParams(weight_rate=-0.1)
        @test_throws ArgumentError EvoParams(trait_rate=1.1)
        @test_throws ArgumentError EvoParams(trait_min=2, trait_max=1)
        @test_throws ArgumentError EvoParams(weight_scale=Inf)
        @test_throws ArgumentError run_headless(default_config(n_dots=1); seed=-1, generations=1)
        @test_throws ArgumentError default_config(n_food=0, language=true, predation=true)
        @test_throws ArgumentError default_config(n_food=0, language=true, society=true)
        @test_throws ArgumentError default_config(n_food=0, language=true, death=true)
        @test_throws ArgumentError default_config(society=true, predation=true)
        @test default_config(death=true, predation=true) isa SimConfig
        @test default_config(death=true, society=true) isa SimConfig
    end

    @testset "run result is seeded and returns evaluated generation N" begin
        cfg = default_config(n_dots=12, n_food=8, max_ticks=8)
        first_run = run_headless(cfg; seed=123, generations=3)
        replay = run_headless(cfg; seed=123, generations=3)
        @test first_run.seed == 123
        @test first_run.rng_type == "Xoshiro"
        @test run_headless(cfg; seed=123, generations=0, rng_type=MersenneTwister).rng_type == "MersenneTwister"
        @test first_run.world.generation == 3
        @test first_run.world.evaluation_finalized
        @test length(first_run.generations) == 3
        @test first_run.world.best_fitness == first_run.generations[end].metrics.best_fitness
        @test first_run.world.avg_fitness == first_run.generations[end].metrics.avg_fitness
        @test [dot.fitness for dot in first_run.world.dots] ==
              [dot.fitness for dot in replay.world.dots]
        @test [dot.pos for dot in first_run.world.dots] ==
              [dot.pos for dot in replay.world.dots]
    end

    @testset "crash-safe checkpoint round trip" begin
        cfg = default_config(n_dots=4, n_food=2, max_ticks=3)
        world = create_world(77, cfg)
        step_world!(world)
        path = joinpath(mktempdir(), "world.chk")
        @test save_checkpoint(path, world) == path
        restored = load_checkpoint(path)
        @test restored.seed == world.seed
        @test restored.generation == world.generation
        @test restored.tick == world.tick
        @test restored.dots[1].pos == world.dots[1].pos
        @test_throws ArgumentError load_checkpoint(path * ".missing")
        resumed = resume_simulation(path; generations=1)
        @test resumed.world.generation == 1
        @test length(resumed.generations) == 1
    end

    @testset "seed batches are independent and ordered" begin
        cfg = default_config(n_dots=4, n_food=2, max_ticks=2)
        serial = run_seed_batch(cfg, [3, 9, 12]; generations=1)
        threaded = run_seed_batch(cfg, [3, 9, 12]; generations=1, threaded=true)
        @test [r.seed for r in serial] == UInt64[3, 9, 12]
        @test [r.seed for r in threaded] == UInt64[3, 9, 12]
        @test [r.world.dots[1].pos for r in serial] == [r.world.dots[1].pos for r in threaded]
        @test_throws ArgumentError run_seed_batch(cfg, [-1]; generations=1)
    end

    @testset "reported fitness is exactly selection fitness" begin
        evo = EvoParams{Float32}(
            weight_rate=0, trait_rate=0, elite_fraction=0.5,
            tournament_size=1, survival_reward=0.25,
        )
        cfg = default_config(n_dots=2, n_food=0, max_ticks=0, evo=evo)
        world = create_world(7, cfg)
        world.dots[1].fitness = 3.0f0
        world.dots[1].age = 4
        world.dots[1].alive = true
        world.dots[2].fitness = 1.0f0
        world.dots[2].age = 4
        world.dots[2].alive = false
        selected_genome = world.dots[1].genome
        metrics = generation_metrics!(world)
        @test [dot.fitness for dot in world.dots] == [4.0f0, 1.0f0]
        @test metrics.best_fitness == 4.0f0
        @test metrics.avg_fitness == 2.5f0
        next_generation!(world)
        @test world.dots[1].genome == selected_genome
        @test world.best_fitness == metrics.best_fitness
        @test world.avg_fitness == metrics.avg_fitness
    end

    @testset "generation stops when every dot dies" begin
        cfg = default_config(
            n_dots=4, n_food=0, max_ticks=100, start_energy=0,
            metabolism_base=0, vision_cost=0, wall_penalty=0,
        )
        result = run_headless(cfg; seed=9, generations=1)
        @test result.generations[1].metrics.ticks == 1
        @test result.generations[1].metrics.alive == 0
    end

    @testset "fatal tick age and lifespan boundary are exact" begin
        cfg = default_config(
            n_dots=1, n_food=0, death=true, lifespan_base=1, max_ticks=3,
            metabolism_base=0, vision_cost=0, wall_penalty=0,
        )
        world = create_world(10, cfg)
        world.dots[1].genome = Genome(
            world.dots[1].genome.brain, 1.0f0, 1.0f0, 1.0f0, 0.0f0, 1.0f0, 1,
        )
        step_world!(world)
        @test !world.dots[1].alive
        @test world.dots[1].cause == 3
        @test world.dots[1].age == 1
        step_world!(world)
        @test world.dots[1].age == 1
    end

    @testset "corpse energy is body mass for every victim balance" begin
        for balance in (-3.0f0, 0.0f0, 5.0f0)
            cfg = default_config(n_dots=1, n_food=0, death=true, corpse_body=2)
            world = create_world(11, cfg)
            world.dots[1].energy = balance
            drop_corpse!(world, world.dots[1])
            @test only(world.corpses).energy == 2.0f0
        end
    end

    @testset "one eat intent consumes exactly one nearest target" begin
        cfg = default_config(
            n_dots=1, n_food=1, death=true, max_ticks=1, eat_radius=2,
            metabolism_base=0, vision_cost=0, wall_penalty=0, corpse_decay=0,
        )
        world = create_world(12, cfg)
        install_brain!(world.dots[1], constant_brain(actions=Dict(A_EAT => 10.0f0)))
        place!(world.dots[1], 5, 5)
        world.food[1].pos = SVector{2,Float32}(5.5, 5)
        push!(world.corpses, Corpse{Float32}(SVector{2,Float32}(5.25, 5), 2, true, 999))
        step_world!(world)
        @test world.dots[1].food_eaten == 0
        @test world.dots[1].scavenged == 1
        @test length(world.last_ledger.eats) == 1
        @test only(world.last_ledger.eats).target_kind == :corpse
    end

    @testset "contested food has no low-slot winner" begin
        winners = Int64[]
        for seed in 1:30
            cfg = default_config(
                n_dots=2, n_food=1, max_ticks=1, eat_radius=1,
                metabolism_base=0, vision_cost=0, wall_penalty=0,
            )
            world = create_world(seed, cfg)
            brain = constant_brain(actions=Dict(A_EAT => 10.0f0))
            for dot in world.dots
                install_brain!(dot, brain)
                place!(dot, 5, 5)
            end
            world.food[1].pos = SVector{2,Float32}(5, 5)
            step_world!(world)
            push!(winners, only(world.last_ledger.eats).eater_birth_id)
        end
        @test Set(winners) == Set(Int64[1, 2])
    end

    @testset "contested corpse has no low-slot winner" begin
        winners = Int64[]
        for seed in 31:60
            cfg = default_config(
                n_dots=2, n_food=0, death=true, max_ticks=1, eat_radius=1,
                metabolism_base=0, vision_cost=0, wall_penalty=0, corpse_decay=0,
            )
            world = create_world(seed, cfg)
            brain = constant_brain(actions=Dict(A_EAT => 10.0f0))
            for dot in world.dots
                install_brain!(dot, brain)
                place!(dot, 5, 5)
            end
            push!(world.corpses, Corpse{Float32}(SVector{2,Float32}(5, 5), 2, true, 999))
            step_world!(world)
            push!(winners, only(world.last_ledger.eats).eater_birth_id)
        end
        @test Set(winners) == Set(Int64[1, 2])
    end

    @testset "action dead zones reject tiny accidental outputs" begin
        cfg = default_config(
            n_dots=2, n_food=1, predation=true, max_ticks=1,
            aggression_base=2, metabolism_base=0, vision_cost=0,
        )
        world = create_world(13, cfg)
        tiny = constant_brain(actions=Dict(A_EAT => 0.000001f0, A_ATTACK => 0.000001f0))
        for dot in world.dots
            install_brain!(dot, tiny; aggression=2)
            place!(dot, 5, 5)
        end
        world.food[1].pos = SVector{2,Float32}(5, 5)
        step_world!(world)
        @test isempty(world.last_ledger.eats)
        @test isempty(world.last_ledger.attacks)
        @test all(dot.attacks_attempted == 0 for dot in world.dots)
    end

    @testset "mutual attacks land simultaneously" begin
        cfg = default_config(
            n_dots=2, n_food=0, predation=true, max_ticks=1, start_energy=1,
            food_energy=1, aggression_base=1, attack_radius=2,
            metabolism_base=0, vision_cost=0, wall_penalty=0,
        )
        world = create_world(14, cfg)
        brain = constant_brain(actions=Dict(A_ATTACK => 10.0f0))
        for dot in world.dots
            install_brain!(dot, brain; aggression=1)
            place!(dot, 5, 5)
        end
        step_world!(world)
        @test all(!dot.alive && dot.cause == 2 for dot in world.dots)
        @test all(dot.kills == 1 for dot in world.dots)
        @test length(world.last_ledger.attacks) == 2
        @test length(world.last_ledger.kills) == 2
        @test all(dot.age == 1 for dot in world.dots)
    end

    @testset "three simultaneous attackers produce one kill credit" begin
        cfg = default_config(
            n_dots=4, n_food=0, predation=true, max_ticks=1, start_energy=2,
            food_energy=1, aggression_base=1, attack_radius=1,
            metabolism_base=0, vision_cost=0, wall_penalty=0,
        )
        world = create_world(15, cfg)
        attack = constant_brain(actions=Dict(A_ATTACK => 10.0f0))
        inert = constant_brain()
        points = ((4.4f0, 5.0f0), (5.6f0, 5.0f0), (5.0f0, 4.4f0), (5.0f0, 5.0f0))
        for i in 1:3
            install_brain!(world.dots[i], attack; aggression=1)
            place!(world.dots[i], points[i]...)
        end
        install_brain!(world.dots[4], inert; aggression=0)
        place!(world.dots[4], points[4]...)
        step_world!(world)
        @test !world.dots[4].alive
        @test world.dots[4].attacks_received == 3
        @test sum(dot.kills for dot in world.dots) == 1
        @test length(world.last_ledger.kills) == 1
    end

    @testset "predation tie credit has no low-slot winner" begin
        winners = Int64[]
        for seed in 61:90
            cfg = default_config(
                n_dots=4, n_food=0, predation=true, max_ticks=1, start_energy=2,
                aggression_base=1, attack_radius=1, metabolism_base=0,
                vision_cost=0, wall_penalty=0,
            )
            world = create_world(seed, cfg)
            attack = constant_brain(actions=Dict(A_ATTACK => 10.0f0))
            inert = constant_brain()
            points = ((4.4f0, 5.0f0), (5.6f0, 5.0f0), (5.0f0, 4.4f0), (5.0f0, 5.0f0))
            for i in 1:3
                install_brain!(world.dots[i], attack; aggression=1)
                place!(world.dots[i], points[i]...)
            end
            install_brain!(world.dots[4], inert; aggression=0)
            place!(world.dots[4], points[4]...)
            step_world!(world)
            push!(winners, only(world.last_ledger.kills).killer_birth_id)
        end
        @test length(unique(winners)) > 1
    end

    @testset "social punishment is not reported as defection" begin
        cfg = default_config(
            n_dots=2, n_food=0, society=true, social_radius=2,
            metabolism_base=0, vision_cost=0,
        )
        world = create_world(16, cfg)
        cooperative = constant_brain(actions=Dict(A_SIGNAL => 10.0f0))
        for dot in world.dots
            install_brain!(dot, cooperative)
            place!(dot, 5, 5)
        end
        world.dots[1].trust[world.dots[2].genome.lineage] = -1.0f0
        for dot in world.dots
            dot.last_actions = SVector{OUT_ACTIONS,Float32}(
                [tanh(cooperative.b2[i]) for i in 1:OUT_ACTIONS],
            )
            dot.signal = dot.last_actions[A_SIGNAL]
        end
        resolve_social!(world)
        @test world.dots[1].punishment_count == 1
        @test world.dots[1].defect_count == 0
        @test any(event.kind == :punishment for event in world.last_ledger.social)
    end

    @testset "social robbery conserves transferred energy" begin
        cfg = default_config(
            n_dots=2, n_food=0, society=true, social_radius=2,
            metabolism_base=0, vision_cost=0, wall_penalty=0,
        )
        world = create_world(160, cfg)
        liar = constant_brain(actions=Dict(A_SIGNAL => 10.0f0, A_ATTACK => 10.0f0))
        cooperator = constant_brain(actions=Dict(A_SIGNAL => 10.0f0))
        install_brain!(world.dots[1], liar)
        install_brain!(world.dots[2], cooperator)
        place!(world.dots[1], 5, 5)
        place!(world.dots[2], 5, 5)
        before = sum(dot.energy for dot in world.dots)
        step_world!(world)
        @test sum(dot.energy for dot in world.dots) == before
        @test sum(dot.robbery_count for dot in world.dots) == 1
        @test sum(dot.deception_attempt_count for dot in world.dots) == 1
        @test only(world.last_ledger.social).kind == :deception
    end

    @testset "M4 uses one two-state speaker pairing everywhere" begin
        cfg = default_config(
            n_dots=2, n_food=0, language=true, signal_radius=5, vision_base=0.1,
            metabolism_base=0, vision_cost=0, wall_penalty=0,
        )
        world = create_world(17, cfg)
        place!(world.dots[1], 1, 1)
        place!(world.dots[2], 3, 1)
        world.dots[1].private_state = UInt8(1)
        world.dots[1].signal = 0.9f0
        world.dots[2].signal = 0.0f0
        listener = constant_brain(actions=Dict(A_ACCEL => 10.0f0))
        install_brain!(world.dots[2], listener)
        snapshot = DotsSim.TickSnapshot{Float32}(
            [dot.pos for dot in world.dots], [dot.signal for dot in world.dots],
            [dot.energy for dot in world.dots], [dot.alive for dot in world.dots],
        )
        sensors = sense(world, world.dots[2], snapshot)
        @test signal_source(world, 2, snapshot) == 1
        @test sensors[S_SIGNAL] == 0.9f0
        @test sensors[S_ENEMY_COS] < 0
        frames = TraceFrame[]
        step_world!(world; observer=(_, frame) -> push!(frames, frame))
        @test only(frames).signal_source_birth_id[2] == world.dots[1].birth_id
        event = only(filter(e -> e.listener_birth_id == world.dots[2].birth_id,
                            world.last_ledger.communications))
        @test event.speaker_birth_id == world.dots[1].birth_id
        @test event.hidden_state in UInt8[1, 2]
    end

    @testset "trace observation is passive" begin
        cfg = default_config(n_dots=12, n_food=8, death=true, max_ticks=10)
        plain = create_world(18, cfg)
        traced = create_world(18, cfg)
        for _ in 1:cfg.max_ticks
            step_world!(plain)
            step_world!(traced; observer=(_, _) -> nothing)
        end
        state(world) = [
            (dot.pos, dot.energy, dot.age, dot.alive, dot.fitness) for dot in world.dots
        ]
        @test state(plain) == state(traced)
    end

    @testset "canonical experiment specs carry stable identity" begin
        spec = experiment_spec("language"; n_dots=20, max_ticks=5)
        @test spec.hidden_states == 2
        @test spec.config.n_food == 0
        @test length(spec_hash(spec)) == 64
        @test spec_dictionary(spec)["hash"] == spec_hash(spec)
        @test occursin(first(spec_hash(spec), 12), environment_id(spec))
        result = run_headless(spec; seed=19, generations=1)
        @test result.experiment_spec_hash == spec_hash(spec)
    end


    @testset "supported mechanic combinations preserve core invariants" begin
        configs = (
            default_config(n_dots=12, n_food=5, death=true, predation=true, max_ticks=8),
            default_config(n_dots=12, n_food=5, death=true, society=true, max_ticks=8),
            default_config(n_dots=12, n_food=5, moving_food=true, lava=true, max_ticks=8),
        )
        for (offset, cfg) in enumerate(configs)
            result = run_headless(cfg; seed=200 + offset, generations=2)
            for dot in result.world.dots
                @test all(isfinite, dot.pos)
                @test zero(cfg.width) <= dot.pos[1] <= cfg.width
                @test zero(cfg.height) <= dot.pos[2] <= cfg.height
                @test isfinite(dot.energy)
                @test isfinite(dot.fitness)
                @test all(isfinite, dot.genome.brain.w1)
                @test all(isfinite, dot.genome.brain.b1)
                @test all(isfinite, dot.genome.brain.w2)
                @test all(isfinite, dot.genome.brain.b2)
                @test cfg.evo.trait_min <= dot.genome.speed <= cfg.evo.trait_max
                @test cfg.evo.trait_min <= dot.genome.vision <= cfg.evo.trait_max
                @test cfg.evo.trait_min <= dot.genome.metabolism <= cfg.evo.trait_max
                @test cfg.evo.trait_min <= dot.genome.longevity <= cfg.evo.trait_max
            end
            @test length(unique(corpse.source_birth_id for corpse in result.world.corpses)) ==
                  length(result.world.corpses)
        end
    end

    @testset "sexual births retain both persistent parents" begin
        cfg = default_config(n_dots=8, n_food=0, sexual=true, max_ticks=0)
        world = create_world(300, cfg)
        founder_ids = Set(dot.birth_id for dot in world.dots)
        generation_metrics!(world)
        next_generation!(world)
        @test length(unique(dot.birth_id for dot in world.dots)) == length(world.dots)
        @test all(dot.parent_a_id in founder_ids for dot in world.dots)
        @test all(dot.parent_b_id == 0 || dot.parent_b_id in founder_ids for dot in world.dots)
        @test any(dot.parent_b_id in founder_ids for dot in world.dots)
        @test all(dot.birth_generation == 2 for dot in world.dots)
    end
end
