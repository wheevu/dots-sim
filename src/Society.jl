# Social matching, trust, cooperation, robbery, deception, and punishment.

@inline function trust_value(dot::Dot{T}, lineage::Int) where {T}
    return get(dot.trust, lineage, zero(T))
end

@inline function bump_trust!(dot::Dot{T}, lineage::Int, delta::T) where {T}
    dot.trust[lineage] = clamp(trust_value(dot, lineage) + delta, T(-2), T(2))
end

function social_pairs(world::World{T}) where {T}
    candidates = Tuple{T,Float64,Int,Int}[]
    radius2 = world.config.social_radius^2
    for i in eachindex(world.dots)
        world.dots[i].alive || continue
        for j in (i + 1):length(world.dots)
            world.dots[j].alive || continue
            distance2 = sqdist(world.dots[i].pos, world.dots[j].pos)
            distance2 <= radius2 || continue
            push!(candidates, (distance2, rand(world.rng), i, j))
        end
    end
    sort!(candidates, by=x -> (x[1], x[2]))
    counts = zeros(Int, length(world.dots))
    pairs = Tuple{Int,Int}[]
    for (_, _, i, j) in candidates
        counts[i] < world.config.social_max_partners || continue
        counts[j] < world.config.social_max_partners || continue
        push!(pairs, (i, j))
        counts[i] += 1
        counts[j] += 1
    end
    return pairs
end

function push_social_event!(
    ledger::TickLedger{T}, kind::Symbol, actor::Dot{T}, partner::Dot{T},
    actor_before::T, partner_before::T,
) where {T}
    push!(
        ledger.social,
        SocialEvent{T}(
            kind, actor.birth_id, partner.birth_id, actor.genome.lineage,
            partner.genome.lineage, actor.signal, partner.signal,
            actor_before, trust_value(actor, partner.genome.lineage),
            partner_before, trust_value(partner, actor.genome.lineage),
        ),
    )
end

function resolve_social_pair!(
    world::World{T}, i::Int, j::Int, intents::TickIntents{T}, ledger::TickLedger{T},
) where {T}
    cfg = world.config
    left = world.dots[i]
    right = world.dots[j]
    left.social_opportunities += 1
    right.social_opportunities += 1
    left_lineage = left.genome.lineage
    right_lineage = right.genome.lineage
    left_trust = trust_value(left, right_lineage)
    right_trust = trust_value(right, left_lineage)

    left_signal = intents.actions[i, A_SIGNAL] >= cfg.signal_threshold
    right_signal = intents.actions[j, A_SIGNAL] >= cfg.signal_threshold
    left_attack = intents.actions[i, A_ATTACK] >= cfg.attack_threshold
    right_attack = intents.actions[j, A_ATTACK] >= cfg.attack_threshold
    left_brain_coop = left_signal && !left_attack
    right_brain_coop = right_signal && !right_attack
    left_lie = left_signal && left_attack
    right_lie = right_signal && right_attack
    left_lie && (left.deception_attempt_count += 1)
    right_lie && (right.deception_attempt_count += 1)

    left_punish = left_brain_coop && left_trust <= T(-0.5)
    right_punish = right_brain_coop && right_trust <= T(-0.5)
    left_coop = left_brain_coop && !left_punish
    right_coop = right_brain_coop && !right_punish

    if left_coop && right_coop
        left.energy += cfg.social_bonus
        right.energy += cfg.social_bonus
        left.fitness += cfg.social_bonus_fit
        right.fitness += cfg.social_bonus_fit
        left.coop_count += 1
        right.coop_count += 1
        bump_trust!(left, right_lineage, one(T))
        bump_trust!(right, left_lineage, one(T))
        push_social_event!(ledger, :cooperation, left, right, left_trust, right_trust)
        push_social_event!(ledger, :cooperation, right, left, right_trust, left_trust)
    elseif (left_attack || left_punish) && right_coop
        kind = left_punish ? :punishment : (left_lie ? :deception : :defection)
        left.energy += cfg.social_steal
        right.energy -= cfg.social_steal
        left.fitness += left_punish ? zero(T) : cfg.social_reward
        if left_punish
            left.punishment_count += 1
        else
            left.defect_count += 1
            left.robbery_count += 1
            left_lie && (left.lie_count += 1)
        end
        bump_trust!(right, left_lineage, -one(T))
        bump_trust!(left, right_lineage, one(T))
        push_social_event!(ledger, kind, left, right, left_trust, right_trust)
    elseif left_coop && (right_attack || right_punish)
        kind = right_punish ? :punishment : (right_lie ? :deception : :defection)
        right.energy += cfg.social_steal
        left.energy -= cfg.social_steal
        right.fitness += right_punish ? zero(T) : cfg.social_reward
        if right_punish
            right.punishment_count += 1
        else
            right.defect_count += 1
            right.robbery_count += 1
            right_lie && (right.lie_count += 1)
        end
        bump_trust!(left, right_lineage, -one(T))
        bump_trust!(right, left_lineage, one(T))
        push_social_event!(ledger, kind, right, left, right_trust, left_trust)
    else
        left_punish && (left.punishment_count += 1)
        right_punish && (right.punishment_count += 1)
        left_punish && push_social_event!(ledger, :punishment_attempt, left, right, left_trust, right_trust)
        right_punish && push_social_event!(ledger, :punishment_attempt, right, left, right_trust, left_trust)
    end
    return world
end

function resolve_social!(
    world::World{T}, intents::TickIntents{T}, ledger::TickLedger{T},
) where {T}
    for (i, j) in social_pairs(world)
        resolve_social_pair!(world, i, j, intents, ledger)
    end
    return world
end

function resolve_social!(world::World{T,IN,HID,OUT}) where {T,IN,HID,OUT}
    n = length(world.dots)
    actions = zeros(T, n, OUT)
    for i in 1:n
        actions[i, :] .= world.dots[i].last_actions
    end
    intents = TickIntents{T}(
        zeros(T, n, IN), actions, zeros(UInt8, n), zeros(Int, n),
        zeros(Int, n), zeros(Int, n),
    )
    ledger = TickLedger{T}(world.tick)
    world.last_ledger = ledger
    return resolve_social!(world, intents, ledger)
end
