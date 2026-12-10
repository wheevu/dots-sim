# One-target eating intents and unbiased contested-resource arbitration.

function resolve_feeding!(
    world::World{T}, intents::TickIntents{T}, ledger::TickLedger{T},
) where {T}
    consumed_food = falses(length(world.food))
    consumed_corpses = falses(length(world.corpses))
    order = randperm(world.rng, length(world.dots))
    for i in order
        dot = world.dots[i]
        dot.alive || continue
        kind = intents.eat_kind[i]
        target = intents.eat_target[i]
        efficiency = T(0.5) + T(0.5) * dot.genome.metabolism
        if kind == UInt8(1) && target != 0 && world.food[target].active && !consumed_food[target]
            consumed_food[target] = true
            gained = world.config.food_energy * efficiency
            dot.energy += gained
            dot.fitness += world.config.food_energy
            dot.food_eaten += 1
            push!(ledger.eats, EatEvent{T}(dot.birth_id, :food, Int64(target), gained))
        elseif kind == UInt8(2) && target != 0 &&
               world.corpses[target].active && !consumed_corpses[target]
            corpse = world.corpses[target]
            consumed_corpses[target] = true
            corpse.active = false
            gained = corpse.energy * efficiency
            dot.energy += gained
            dot.fitness += world.config.food_energy
            dot.scavenged += 1
            push!(
                ledger.eats,
                EatEvent{T}(dot.birth_id, :corpse, corpse.source_birth_id, gained),
            )
        end
    end

    for i in eachindex(world.food)
        consumed_food[i] || continue
        world.food[i].pos = SVector{2,T}(
            rand(world.rng, T) * world.config.width,
            rand(world.rng, T) * world.config.height,
        )
        world.food[i].active = true
    end

    if world.config.death
        for corpse in world.corpses
            corpse.active || continue
            corpse.energy -= world.config.corpse_decay
            corpse.energy <= zero(T) && (corpse.active = false)
        end
        filter!(corpse -> corpse.active, world.corpses)
    end
    return world
end
