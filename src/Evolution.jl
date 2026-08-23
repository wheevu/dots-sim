# src/Evolution.jl
# Selection, reproduction, mutation, crossover. The only optimizer.

function tournament_select(sorted::Vector{Dot{T,IN,HID,OUT}}, rng::AbstractRNG;
                           k::Int=3) where {T,IN,HID,OUT}
    n = length(sorted)
    best = sorted[rand(rng, 1:n)]
    for _ in 2:k
        c = sorted[rand(rng, 1:n)]
        if c.fitness > best.fitness
            best = c
        end
    end
    return best
end

function next_generation!(world::World{T,IN,HID,OUT}) where {T,IN,HID,OUT}
    cfg = world.config
    dots = world.dots
    for d in dots
        if d.alive
            d.fitness += T(0.01) * d.age   # small reward for surviving the generation
        end
    end
    sorted = sort(dots, by = d -> d.fitness, rev = true)
    n = length(dots)
    elite_n = max(1, round(Int, 0.1 * n))

    new_genomes = Genome{T,IN,HID,OUT}[]
    sizehint!(new_genomes, n)
    for e in sorted[1:elite_n]
        push!(new_genomes, e.genome)
    end
    while length(new_genomes) < n
        p1 = tournament_select(sorted, world.rng)
        child = if cfg.sexual
            p2 = tournament_select(sorted, world.rng)
            mutate(world.rng, crossover(world.rng, p1.genome, p2.genome); evo=cfg.evo)
        else
            mutate(world.rng, p1.genome; evo=cfg.evo)
        end
        push!(new_genomes, child)
    end

    new_dots = Vector{Dot{T,IN,HID,OUT}}(undef, n)
    for i in 1:n
        g = new_genomes[i]
        new_dots[i] = make_dot(world.rng, i, g, cfg.width, cfg.height, cfg.start_energy)
    end
    world.dots = new_dots
    world.generation += 1
    world.tick = 0
    world.best_fitness = sorted[1].fitness
    world.avg_fitness = sum(d.fitness for d in dots) / n
    return world
end
