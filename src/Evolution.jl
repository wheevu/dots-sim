# Selection, finalized generation metrics, reproduction, and genealogy.

struct GenerationMetrics{T}
    generation::Int
    ticks::Int
    population::Int
    alive::Int
    best_fitness::T
    avg_fitness::T
end

struct GenerationResult{T}
    metrics::GenerationMetrics{T}
end

function generation_metrics!(world::World{T}) where {T}
    if !world.evaluation_finalized
        reward = world.config.evo.survival_reward
        if reward > zero(T)
            for dot in world.dots
                dot.alive && (dot.fitness += reward * dot.age)
            end
        end
        world.evaluation_finalized = true
    end
    population = length(world.dots)
    if population == 0
        world.best_fitness = zero(T)
        world.avg_fitness = zero(T)
    else
        world.best_fitness = maximum(dot.fitness for dot in world.dots)
        world.avg_fitness = sum(dot.fitness for dot in world.dots) / population
    end
    return GenerationMetrics{T}(
        world.generation, world.tick, population, count(dot -> dot.alive, world.dots),
        world.best_fitness, world.avg_fitness,
    )
end

function tournament_select(
    candidates::Vector{Dot{T,IN,HID,OUT}}, rng::AbstractRNG; k::Int,
) where {T,IN,HID,OUT}
    isempty(candidates) && throw(ArgumentError("cannot select from an empty population"))
    best = candidates[rand(rng, eachindex(candidates))]
    for _ in 2:k
        candidate = candidates[rand(rng, eachindex(candidates))]
        candidate.fitness > best.fitness && (best = candidate)
    end
    return best
end

function next_generation!(world::World{T,IN,HID,OUT}) where {T,IN,HID,OUT}
    generation_metrics!(world)
    n = length(world.dots)
    if n == 0
        world.generation += 1
        world.tick = 0
        world.evaluation_finalized = false
        return world
    end
    shuffled = world.dots[randperm(world.rng, n)]
    sorted = sort(shuffled, by=dot -> dot.fitness, rev=true)
    elite_count = clamp(round(Int, world.config.evo.elite_fraction * n), 1, n)
    children = Tuple{Genome{T,IN,HID,OUT},Int64,Int64}[]
    sizehint!(children, n)
    for elite in sorted[1:elite_count]
        push!(children, (elite.genome, elite.birth_id, Int64(0)))
    end
    while length(children) < n
        parent_a = tournament_select(
            sorted, world.rng; k=world.config.evo.tournament_size,
        )
        if world.config.sexual
            parent_b = tournament_select(
                sorted, world.rng; k=world.config.evo.tournament_size,
            )
            genome = mutate(
                world.rng, crossover(world.rng, parent_a.genome, parent_b.genome);
                evo=world.config.evo,
            )
            push!(children, (genome, parent_a.birth_id, parent_b.birth_id))
        else
            genome = mutate(world.rng, parent_a.genome; evo=world.config.evo)
            push!(children, (genome, parent_a.birth_id, Int64(0)))
        end
    end

    next_generation = world.generation + 1
    new_dots = Vector{Dot{T,IN,HID,OUT}}(undef, n)
    for i in 1:n
        genome, parent_a_id, parent_b_id = children[i]
        birth_id = world.next_birth_id
        genome_id = world.next_genome_id
        world.next_birth_id += 1
        world.next_genome_id += 1
        new_dots[i] = make_dot(
            world.rng, i, genome, world.config.width, world.config.height,
            world.config.start_energy; birth_id, genome_id, parent_a_id,
            parent_b_id, birth_generation=next_generation,
        )
    end
    world.dots = new_dots
    world.generation = next_generation
    world.tick = 0
    world.evaluation_finalized = false
    empty!(world.corpses)
    world.config.language && assign_language_states!(world)
    return world
end
