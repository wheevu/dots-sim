# Age, death causes, and corpse creation.

lifespan_of(cfg::SimConfig{T}, dot::Dot{T}) where {T} =
    cfg.lifespan_base * dot.genome.longevity

function drop_corpse!(world::World{T}, dot::Dot{T}) where {T}
    world.config.death || return world
    dot.corpse_spawned && return world
    dot.corpse_spawned = true
    push!(
        world.corpses,
        Corpse{T}(dot.pos, world.config.corpse_body, true, dot.birth_id),
    )
    return world
end

function resolve_mortality!(
    world::World{T}, alive_start::Vector{Bool}, ledger::TickLedger{T},
) where {T}
    cfg = world.config
    for i in eachindex(world.dots)
        alive_start[i] || continue
        dot = world.dots[i]
        dot.age += 1
        if dot.alive
            if cfg.death && dot.age >= lifespan_of(cfg, dot)
                dot.alive = false
                dot.cause = 3
            elseif dot.energy <= zero(T)
                dot.alive = false
                dot.cause = 1
            end
        end
        if !dot.alive
            drop_corpse!(world, dot)
            push!(
                ledger.deaths,
                DeathEvent{T}(dot.birth_id, UInt8(dot.cause), dot.age, dot.energy),
            )
        end
    end
    return world
end
