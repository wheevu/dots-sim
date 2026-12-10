# Passive, immutable trace frames built after each completed tick.

struct TraceFrame{T}
    timestep::Int
    generation::Int
    n::Int
    alive_start::Vector{Bool}
    sensors::Matrix{T}
    actions::Matrix{T}
    pos::Matrix{T}
    vel::Matrix{T}
    heading::Vector{T}
    energy::Vector{T}
    age::Vector{Int}
    alive_after::Vector{Bool}
    cause::Vector{Int}
    signal::Vector{T}
    birth_id::Vector{Int64}
    genome_id::Vector{Int64}
    parent_a_id::Vector{Int64}
    parent_b_id::Vector{Int64}
    birth_generation::Vector{Int}
    private_state::Vector{UInt8}
    signal_source_birth_id::Vector{Int64}
    attacks_attempted::Vector{Int}
    attacks_received::Vector{Int}
    food_eaten::Vector{Int}
    corpse_consumption::Vector{Int}
    cooperation_interactions::Vector{Int}
    defection_interactions::Vector{Int}
    deception_interactions::Vector{Int}
    punishment_interactions::Vector{Int}
    deception_attempts::Vector{Int}
    successful_robberies::Vector{Int}
    social_opportunities::Vector{Int}
    kills::Vector{Int}
    nearby_count::Vector{Int}
    nearby_social_count::Vector{Int}
    nearby_mean_distance::Vector{T}
    nearby_min_distance::Vector{T}
    nearby_mean_energy::Vector{T}
    nearby_mean_signal::Vector{T}
end

function trace_counter_snapshot(world::World)
    return (
        food=[dot.food_eaten for dot in world.dots],
        kills=[dot.kills for dot in world.dots],
        scavenged=[dot.scavenged for dot in world.dots],
        cooperation=[dot.coop_count for dot in world.dots],
        defection=[dot.defect_count for dot in world.dots],
        deception=[dot.lie_count for dot in world.dots],
        punishment=[dot.punishment_count for dot in world.dots],
        deception_attempts=[dot.deception_attempt_count for dot in world.dots],
        robberies=[dot.robbery_count for dot in world.dots],
        opportunities=[dot.social_opportunities for dot in world.dots],
    )
end

function neighbour_statistics(world::World{T}, snapshot::TickSnapshot{T}) where {T}
    n = length(world.dots)
    count_near = zeros(Int, n)
    count_social = zeros(Int, n)
    mean_distance = zeros(T, n)
    min_distance = zeros(T, n)
    mean_energy = zeros(T, n)
    mean_signal = zeros(T, n)
    for i in 1:n
        snapshot.alive[i] || continue
        vision = world.dots[i].genome.vision * world.config.vision_base
        vision2 = vision^2
        social2 = world.config.social_radius^2
        total_distance = zero(T)
        minimum_distance = typemax(T)
        total_energy = zero(T)
        total_signal = zero(T)
        for j in 1:n
            (j == i || !snapshot.alive[j]) && continue
            distance2 = sqdist(snapshot.pos[j], snapshot.pos[i])
            distance2 <= social2 && (count_social[i] += 1)
            distance2 <= vision2 || continue
            distance = sqrt(distance2)
            count_near[i] += 1
            total_distance += distance
            minimum_distance = min(minimum_distance, distance)
            total_energy += snapshot.energy[j]
            total_signal += snapshot.signal[j]
        end
        if count_near[i] > 0
            mean_distance[i] = total_distance / count_near[i]
            min_distance[i] = minimum_distance
            mean_energy[i] = total_energy / count_near[i]
            mean_signal[i] = total_signal / count_near[i]
        end
    end
    return (
        count_near, count_social, mean_distance, min_distance, mean_energy, mean_signal,
    )
end

function make_trace_frame(
    world::World{T,IN,HID,OUT}, snapshot::TickSnapshot{T}, intents::TickIntents{T}, pre,
) where {T,IN,HID,OUT}
    n = length(world.dots)
    position = Matrix{T}(undef, n, 2)
    velocity = Matrix{T}(undef, n, 2)
    heading = Vector{T}(undef, n)
    energy = Vector{T}(undef, n)
    age = Vector{Int}(undef, n)
    alive = Vector{Bool}(undef, n)
    cause = Vector{Int}(undef, n)
    signal = Vector{T}(undef, n)
    for i in 1:n
        dot = world.dots[i]
        position[i, 1] = dot.pos[1]
        position[i, 2] = dot.pos[2]
        velocity[i, 1] = dot.vel[1]
        velocity[i, 2] = dot.vel[2]
        heading[i] = dot.heading
        energy[i] = dot.energy
        age[i] = dot.age
        alive[i] = dot.alive
        cause[i] = dot.cause
        signal[i] = dot.signal
    end
    sources = Int64[
        intents.signal_source[i] == 0 ? 0 : world.dots[intents.signal_source[i]].birth_id
        for i in 1:n
    ]
    nearby = neighbour_statistics(world, snapshot)
    delta(field::Symbol, current) = [
        current(world.dots[i]) - getfield(pre, field)[i] for i in 1:n
    ]
    return TraceFrame{T}(
        world.tick, world.generation, n, copy(snapshot.alive), copy(intents.sensors),
        copy(intents.actions), position, velocity, heading, energy, age, alive, cause,
        signal, [dot.birth_id for dot in world.dots], [dot.genome_id for dot in world.dots],
        [dot.parent_a_id for dot in world.dots], [dot.parent_b_id for dot in world.dots],
        [dot.birth_generation for dot in world.dots], [dot.private_state for dot in world.dots],
        sources, [dot.attacks_attempted for dot in world.dots],
        [dot.attacks_received for dot in world.dots],
        delta(:food, dot -> dot.food_eaten), delta(:scavenged, dot -> dot.scavenged),
        delta(:cooperation, dot -> dot.coop_count), delta(:defection, dot -> dot.defect_count),
        delta(:deception, dot -> dot.lie_count),
        delta(:punishment, dot -> dot.punishment_count),
        delta(:deception_attempts, dot -> dot.deception_attempt_count),
        delta(:robberies, dot -> dot.robbery_count),
        delta(:opportunities, dot -> dot.social_opportunities),
        delta(:kills, dot -> dot.kills), nearby...,
    )
end
