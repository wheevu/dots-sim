# Start-of-tick sensing and immutable intent construction.

@inline sqdist(a, b) = sum(abs2, a - b)

function nearest_food(world::World{T}, pos::SVector{2,T}, vision::T) where {T}
    best = nothing
    best_d2 = typemax(T)
    radius2 = vision * vision
    for food in world.food
        food.active || continue
        d2 = sqdist(food.pos, pos)
        if d2 < best_d2 && d2 <= radius2
            best = food
            best_d2 = d2
        end
    end
    return best, best === nothing ? typemax(T) : sqrt(best_d2)
end

function signal_source(
    world::World{T}, listener::Int, snapshot::TickSnapshot{T};
    radius::T=world.config.signal_radius,
) where {T}
    best = 0
    best_d2 = typemax(T)
    radius2 = radius * radius
    for i in eachindex(world.dots)
        (i == listener || !snapshot.alive[i]) && continue
        d2 = sqdist(snapshot.pos[i], snapshot.pos[listener])
        if d2 <= radius2 &&
           (d2 < best_d2 || (d2 == best_d2 && (best == 0 || world.dots[i].birth_id < world.dots[best].birth_id)))
            best = i
            best_d2 = d2
        end
    end
    return best
end

function nearest_agent(
    world::World{T}, actor::Int, snapshot::TickSnapshot{T}, radius::T,
    priority_rank::AbstractVector{Int},
) where {T}
    best = 0
    best_d2 = typemax(T)
    radius2 = radius * radius
    for i in eachindex(world.dots)
        (i == actor || !snapshot.alive[i]) && continue
        d2 = sqdist(snapshot.pos[i], snapshot.pos[actor])
        if d2 <= radius2 &&
           (d2 < best_d2 || (d2 == best_d2 && (best == 0 || priority_rank[i] < priority_rank[best])))
            best = i
            best_d2 = d2
        end
    end
    return best
end

function sense(
    world::World{T,IN,HID,OUT}, dot::Dot{T,IN,HID,OUT}, snapshot::TickSnapshot{T},
) where {T,IN,HID,OUT}
    cfg = world.config
    vision = dot.genome.vision * cfg.vision_base
    sensors = MVector{IN,T}(zeros(T, IN))
    food, food_distance = nearest_food(world, dot.pos, vision)
    if food !== nothing
        relative = food.pos - dot.pos
        angle = atan(relative[2], relative[1]) - dot.heading
        sensors[S_FOOD_SIN] = sin(angle)
        sensors[S_FOOD_COS] = cos(angle)
        sensors[S_FOOD_DIST] = vision > zero(T) ? clamp(food_distance / vision, zero(T), one(T)) : zero(T)
    else
        sensors[S_FOOD_DIST] = one(T)
    end

    dot_index = dot.id
    other_index = 0
    other_d2 = typemax(T)
    if cfg.language
        other_index = signal_source(world, dot_index, snapshot)
        other_index != 0 && (other_d2 = sqdist(snapshot.pos[other_index], dot.pos))
    else
        vision2 = vision * vision
        for j in eachindex(world.dots)
            (j == dot_index || !snapshot.alive[j]) && continue
            d2 = sqdist(snapshot.pos[j], dot.pos)
            if d2 < other_d2 && d2 <= vision2
                other_index = j
                other_d2 = d2
            end
        end
    end

    corpse_index = 0
    corpse_d2 = typemax(T)
    if cfg.death && !cfg.language
        vision2 = vision * vision
        for (i, corpse) in enumerate(world.corpses)
            corpse.active || continue
            d2 = sqdist(corpse.pos, dot.pos)
            if d2 < corpse_d2 && d2 <= vision2
                corpse_index = i
                corpse_d2 = d2
            end
        end
    end

    if corpse_index != 0 && corpse_d2 < other_d2
        relative = world.corpses[corpse_index].pos - dot.pos
        angle = atan(relative[2], relative[1]) - dot.heading
        sensors[S_ENEMY_SIN] = sin(angle)
        sensors[S_ENEMY_COS] = cos(angle)
        sensors[S_SIGNAL] = -one(T)
    elseif other_index != 0
        relative = snapshot.pos[other_index] - dot.pos
        angle = atan(relative[2], relative[1]) - dot.heading
        sensors[S_ENEMY_SIN] = sin(angle)
        sensors[S_ENEMY_COS] = cos(angle)
        raw_signal = cfg.signals ? snapshot.signal[other_index] : zero(T)
        sensors[S_SIGNAL] = abs(raw_signal) >= cfg.signal_threshold ? raw_signal : zero(T)
    end

    wall_distance = min(dot.pos[1], cfg.width - dot.pos[1], dot.pos[2], cfg.height - dot.pos[2])
    sensors[S_WALL_DIST] = clamp(
        wall_distance / (T(0.5) * min(cfg.width, cfg.height)), zero(T), one(T),
    )
    sensors[S_ENERGY] = cfg.start_energy > zero(T) ?
        clamp(dot.energy / cfg.start_energy, zero(T), one(T)) : zero(T)
    return SVector{IN,T}(sensors)
end

function sense(
    world::World{T,IN,HID,OUT}, dot::Dot{T,IN,HID,OUT},
    pos_snapshot::Vector{SVector{2,T}}, signal_snapshot::Vector{T},
) where {T,IN,HID,OUT}
    snapshot = TickSnapshot{T}(
        pos_snapshot, signal_snapshot, [d.energy for d in world.dots], [d.alive for d in world.dots],
    )
    return sense(world, dot, snapshot)
end

function choose_eat_target(world::World{T}, i::Int, snapshot::TickSnapshot{T}) where {T}
    position = snapshot.pos[i]
    radius2 = world.config.eat_radius^2
    food_index = 0
    food_d2 = typemax(T)
    for (j, food) in enumerate(world.food)
        food.active || continue
        d2 = sqdist(position, food.pos)
        if d2 < food_d2 && d2 <= radius2
            food_index = j
            food_d2 = d2
        end
    end
    corpse_index = 0
    corpse_d2 = typemax(T)
    if world.config.death
        for (j, corpse) in enumerate(world.corpses)
            corpse.active || continue
            d2 = sqdist(position, corpse.pos)
            if d2 < corpse_d2 && d2 <= radius2
                corpse_index = j
                corpse_d2 = d2
            end
        end
    end
    if food_index != 0 && food_d2 <= corpse_d2
        return UInt8(1), food_index
    elseif corpse_index != 0
        return UInt8(2), corpse_index
    end
    return UInt8(0), 0
end

function build_intents(
    world::World{T,IN,HID,OUT}, snapshot::TickSnapshot{T},
) where {T,IN,HID,OUT}
    n = length(world.dots)
    sensors_matrix = zeros(T, n, IN)
    actions_matrix = zeros(T, n, OUT)
    Threads.@threads for i in 1:n
        snapshot.alive[i] || continue
        sensors = sense(world, world.dots[i], snapshot)
        actions = think(world.dots[i].genome.brain, sensors)
        @inbounds for k in 1:IN
            sensors_matrix[i, k] = sensors[k]
        end
        @inbounds for k in 1:OUT
            actions_matrix[i, k] = actions[k]
        end
    end

    eat_kind = zeros(UInt8, n)
    eat_target = zeros(Int, n)
    attack_target = zeros(Int, n)
    sources = zeros(Int, n)
    order = randperm(world.rng, n)
    rank = zeros(Int, n)
    for (r, i) in enumerate(order)
        rank[i] = r
    end
    for i in 1:n
        snapshot.alive[i] || continue
        if actions_matrix[i, A_EAT] >= world.config.eat_threshold
            eat_kind[i], eat_target[i] = choose_eat_target(world, i, snapshot)
        end
        if world.config.predation && actions_matrix[i, A_ATTACK] >= world.config.attack_threshold
            attack_target[i] = nearest_agent(world, i, snapshot, world.config.attack_radius, rank)
        end
        world.config.language && (sources[i] = signal_source(world, i, snapshot))
    end
    return TickIntents{T}(
        sensors_matrix, actions_matrix, eat_kind, eat_target, attack_target, sources,
    )
end
