# Snapshot attack intents and simultaneous combat resolution.

function resolve_attacks!(
    world::World{T}, intents::TickIntents{T}, snapshot::TickSnapshot{T},
    ledger::TickLedger{T},
) where {T}
    n = length(world.dots)
    incoming = [Tuple{Int,T,T}[] for _ in 1:n] # attacker, magnitude, damage
    for i in 1:n
        snapshot.alive[i] || continue
        magnitude = intents.actions[i, A_ATTACK]
        magnitude >= world.config.attack_threshold || continue
        attacker = world.dots[i]
        attacker.energy -= world.config.attack_cost
        victim_index = intents.attack_target[i]
        victim_index == 0 && continue
        damage = world.config.food_energy * attacker.genome.aggression
        damage > zero(T) || continue
        push!(incoming[victim_index], (i, magnitude, damage))
        push!(
            ledger.attacks,
            AttackEvent{T}(
                attacker.birth_id, world.dots[victim_index].birth_id, magnitude, damage,
            ),
        )
        attacker.fitness += T(0.5) * attacker.genome.aggression
    end

    combat_energy = [dot.energy for dot in world.dots]
    credits = Tuple{Int,Int,T}[]
    for victim_index in 1:n
        hits = incoming[victim_index]
        isempty(hits) && continue
        victim = world.dots[victim_index]
        snapshot.alive[victim_index] || continue
        total_damage = sum(hit[3] for hit in hits)
        before = combat_energy[victim_index]
        victim.energy = before - total_damage
        victim.attacks_received += length(hits)
        if before > zero(T) && victim.energy <= zero(T)
            victim.alive = false
            victim.cause = 2
            max_damage = maximum(hit[3] for hit in hits)
            candidates = [hit[1] for hit in hits if hit[3] == max_damage]
            killer_index = rand(world.rng, candidates)
            push!(credits, (killer_index, victim_index, total_damage))
            push!(
                ledger.kills,
                KillEvent{T}(
                    world.dots[killer_index].birth_id, victim.birth_id, total_damage,
                ),
            )
        end
    end
    for (killer_index, _, _) in credits
        killer = world.dots[killer_index]
        killer.kills += 1
        killer.energy += world.config.kill_energy
        killer.fitness += world.config.kill_reward
    end
    return world
end
