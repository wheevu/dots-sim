# Movement, upkeep, moving resources, and environmental hazards.

function act!(
    world::World{T,IN,HID,OUT}, dot::Dot{T,IN,HID,OUT}, actions::SVector{OUT,T},
) where {T,IN,HID,OUT}
    cfg = world.config
    dot.last_actions = actions
    dot.attacks_attempted = actions[A_ATTACK] >= cfg.attack_threshold ? 1 : 0
    dot.heading += (actions[A_TURN_RIGHT] - actions[A_TURN_LEFT]) * cfg.turn_rate * cfg.dt
    metabolism = dot.genome.metabolism
    acceleration = clamp(actions[A_ACCEL], zero(T), one(T))
    agility = T(0.7) + T(0.3) * (metabolism / T(3))
    speed = acceleration * dot.genome.speed * cfg.max_speed * agility
    direction = SVector{2,T}(cos(dot.heading), sin(dot.heading))
    new_position = dot.pos + direction * speed * cfg.dt
    hit_wall = false
    if new_position[1] < zero(T)
        new_position = SVector{2,T}(zero(T), new_position[2])
        dot.heading = T(pi) - dot.heading
        hit_wall = true
    elseif new_position[1] > cfg.width
        new_position = SVector{2,T}(cfg.width, new_position[2])
        dot.heading = T(pi) - dot.heading
        hit_wall = true
    end
    if new_position[2] < zero(T)
        new_position = SVector{2,T}(new_position[1], zero(T))
        dot.heading = -dot.heading
        hit_wall = true
    elseif new_position[2] > cfg.height
        new_position = SVector{2,T}(new_position[1], cfg.height)
        dot.heading = -dot.heading
        hit_wall = true
    end
    dot.pos = new_position
    dot.vel = direction * speed
    if hit_wall
        dot.wall_hits += 1
        dot.energy -= cfg.wall_penalty
        dot.fitness -= cfg.wall_penalty
    end
    upkeep = cfg.death ? T(0.5) + T(0.5) * dot.genome.longevity : one(T)
    dot.energy -= (
        cfg.metabolism_base * metabolism + cfg.vision_cost * dot.genome.vision +
        T(0.02) * acceleration
    ) * cfg.dt * upkeep
    if cfg.signals
        raw_signal = actions[A_SIGNAL]
        dot.signal = abs(raw_signal) >= cfg.signal_threshold ? raw_signal : zero(T)
    end
    return dot
end

function apply_movement!(world::World{T,IN,HID,OUT}, intents::TickIntents{T}) where {T,IN,HID,OUT}
    for i in eachindex(world.dots)
        world.dots[i].alive || continue
        actions = SVector{OUT,T}(view(intents.actions, i, :))
        act!(world, world.dots[i], actions)
    end
    return world
end

function move_environment!(world::World{T}) where {T}
    cfg = world.config
    cfg.moving_food || return world
    for food in world.food
        food.active || continue
        position = food.pos + food.vel * cfg.move_food_speed * cfg.dt
        if position[1] < zero(T) || position[1] > cfg.width
            food.vel = SVector{2,T}(-food.vel[1], food.vel[2])
            position = food.pos + food.vel * cfg.move_food_speed * cfg.dt
        end
        if position[2] < zero(T) || position[2] > cfg.height
            food.vel = SVector{2,T}(food.vel[1], -food.vel[2])
            position = food.pos + food.vel * cfg.move_food_speed * cfg.dt
        end
        food.pos = SVector{2,T}(
            clamp(position[1], zero(T), cfg.width),
            clamp(position[2], zero(T), cfg.height),
        )
    end
    return world
end

function resolve_hazards!(world::World{T}) where {T}
    cfg = world.config
    cfg.lava || return world
    for dot in world.dots
        dot.alive || continue
        for patch in world.lava
            if sqdist(dot.pos, patch.center) <= patch.radius^2
                dot.energy -= cfg.lava_damage * cfg.dt
                break
            end
        end
    end
    return world
end
