# src/World.jl
# The arena and the per-tick physics. One fixed-size brain per dot;
# features (moving food, lava, predation, signals) are toggles on the
# SimConfig, not changes to the network shape.

mutable struct Food{T}
    pos::SVector{2, T}
    vel::SVector{2, T}
    active::Bool
end

mutable struct LavaPatch{T}
    center::SVector{2, T}
    radius::T
end

mutable struct Corpse{T}
    pos::SVector{2, T}
    energy::T
    active::Bool
end

struct SimConfig{T<:AbstractFloat}
    n_dots::Int
    n_food::Int
    moving_food::Bool
    lava::Bool
    predation::Bool
    sexual::Bool
    signals::Bool
    society::Bool
    death::Bool
    language::Bool       # broadcast channel becomes a learned vocabulary
    signal_radius::T     # how far a vocalization carries (language exp.)
    comm_bonus::T        # fitness to both speaker and listener on a hit
    max_ticks::Int
    dt::T
    width::T
    height::T
    food_energy::T
    start_energy::T
    vision_base::T
    metabolism_base::T
    vision_cost::T
    aggression_base::T
    turn_rate::T
    accel::T
    max_speed::T
    eat_radius::T
    attack_radius::T
    lava_damage::T
    wall_penalty::T
    move_food_speed::T
    attack_cost::T
    kill_reward::T
    kill_energy::T
    social_radius::T
    social_bonus::T       # energy per tick when two dots mutually cooperate
    social_bonus_fit::T   # fitness per tick for mutual cooperation
    social_steal::T       # energy a defector takes from a cooperator it robs
    social_reward::T      # fitness a defector gains from a successful robbery
    lifespan_base::T      # ticks a dot with longevity=1.0 can live (death exp.)
    corpse_decay::T       # energy a corpse bleeds per tick (death exp.)
    corpse_body::T       # body mass a fresh carcass carries (death exp.)
    evo::EvoParams{T}
end

function default_config(;
    T::Type=Float32,
    n_dots::Int=200,
    n_food::Int=60,
    moving_food::Bool=false,
    lava::Bool=false,
    predation::Bool=false,
    sexual::Bool=false,
    signals::Bool=false,
    society::Bool=false,
    death::Bool=false,
    language::Bool=false,
    signal_radius::Real=T(4),
    comm_bonus::Real=T(0.15),
    max_ticks::Int=300,
    width::Real=T(20),
    height::Real=T(20),
    food_energy::Real=T(1),
    start_energy::Real=T(8),
    vision_base::Real=T(8),
    metabolism_base::Real=T(0.5),
    vision_cost::Real=T(0.1),
    aggression_base::Real=T(0),
    turn_rate::Real=T(3),
    accel::Real=T(0.5),
    max_speed::Real=T(2.5),
    eat_radius::Real=T(0.8),
    attack_radius::Real=T(0.8),
    lava_damage::Real=T(5),
    wall_penalty::Real=T(0.5),
    move_food_speed::Real=T(0.3),
    attack_cost::Real=T(0),
    kill_reward::Real=T(2),
    kill_energy::Real=T(1),
    social_radius::Real=T(1.5),
    social_bonus::Real=T(0.06),
    social_bonus_fit::Real=T(0.3),
    social_steal::Real=T(0.8),
    social_reward::Real=T(1.0),
    lifespan_base::Real=T(300),
    corpse_decay::Real=T(0.02),
    corpse_body::Real=T(1),
    evo::EvoParams=EvoParams{T}(),
)
    # Society implies signalling: dots must be able to broadcast and read
    # each other's signal for cooperation and deception to mean anything.
    # Language is built on the same channel, so it implies it too.
    signals = signals || society || language
    SimConfig{T}(
        n_dots, n_food, moving_food, lava, predation, sexual, signals, society,
        death, language, T(signal_radius), T(comm_bonus),
        max_ticks, T(0.05), T(width), T(height),
        T(food_energy), T(start_energy), T(vision_base),
        T(metabolism_base), T(vision_cost), T(aggression_base),
        T(turn_rate), T(accel), T(max_speed), T(eat_radius), T(attack_radius),
        T(lava_damage), T(wall_penalty), T(move_food_speed),
        T(attack_cost), T(kill_reward), T(kill_energy),
        T(social_radius), T(social_bonus), T(social_bonus_fit),
        T(social_steal), T(social_reward),
        T(lifespan_base), T(corpse_decay), T(corpse_body), evo,
    )
end

mutable struct World{T<:AbstractFloat, IN, HID, OUT}
    width::T
    height::T
    dots::Vector{Dot{T, IN, HID, OUT}}
    food::Vector{Food{T}}
    lava::Vector{LavaPatch{T}}
    corpses::Vector{Corpse{T}}
    rng::AbstractRNG
    config::SimConfig{T}
    generation::Int
    tick::Int
    best_fitness::T
    avg_fitness::T
end

function create_world(rng::AbstractRNG, config::SimConfig{T}) where {T}
    IN, HID, OUT = IN_SENSORS, HID_DEFAULT, OUT_ACTIONS
    # Genome traits are multipliers around 1.0 (speed/vision/metabolism).
    # The physical baselines live in the SimConfig, so a newborn dot starts
    # "average" and evolution perturbs the multipliers. Aggression is seeded
    # per-experiment because it is only meaningful under predation.
    genomes = [random_genome(rng, T; aggression=config.aggression_base, lineage=i)
               for i in 1:config.n_dots]
    dots = [make_dot(rng, i, genomes[i], config.width, config.height, config.start_energy)
            for i in 1:config.n_dots]
    food = [begin
        p = SVector{2,T}(rand(rng,T)*config.width, rand(rng,T)*config.height)
        v = config.moving_food ? SVector{2,T}(randn(rng,T), randn(rng,T)) : SVector{2,T}(0, 0)
        Food{T}(p, v, true)
    end for _ in 1:config.n_food]
    lava = LavaPatch{T}[]
    if config.lava
        n = max(1, div(config.n_food, 4))
        for _ in 1:n
            c = SVector{2,T}(rand(rng,T)*config.width, rand(rng,T)*config.height)
            push!(lava, LavaPatch{T}(c, T(2.0)))
        end
    end
    World{T, IN, HID, OUT}(config.width, config.height, dots, food, lava, Corpse{T}[],
                           rng, config, 1, 0, zero(T), zero(T))
end

# Effective lifespan in ticks. Longevity is a real tradeoff: a long-lived
# body pays more upkeep every tick it is alive (see act!).
lifespan_of(cfg::SimConfig{T}, d::Dot{T}) where {T} =
    cfg.lifespan_base * d.genome.longevity

# A dead dot leaves its body behind, holding whatever energy it had left.
function drop_corpse!(world::World{T}, d::Dot{T}) where {T}
    world.config.death || return
    d.corpse_spawned && return
    d.corpse_spawned = true
    # A carcass is worth eating whatever the victim's bank balance was: it
    # carries its body mass on top of any leftover energy. This is what lets
    # a predator's kill become its own next meal (cannibalism / farming).
    push!(world.corpses, Corpse{T}(d.pos, max(d.energy, zero(T)) + world.config.corpse_body, true))
    return
end

function nearest_food(world::World{T}, pos::SVector{2,T}, vision::T) where {T}
    best = nothing
    best_d = typemax(T)
    for f in world.food
        f.active || continue
        d = norm(f.pos - pos)
        if d < best_d && d <= vision
            best_d = d
            best = f
        end
    end
    return best, best_d
end

function sense(world::World{T,IN,HID,OUT}, dot::Dot{T,IN,HID,OUT},
               pos_snap::Vector{SVector{2,T}}, sig_snap::Vector{T}) where {T,IN,HID,OUT}
    cfg = world.config
    vision = dot.genome.vision * cfg.vision_base
    s = MVector{IN, T}(undef)
    f, fd = nearest_food(world, dot.pos, vision)
    if f !== nothing
        rel = f.pos - dot.pos
        ang = atan(rel[2], rel[1]) - dot.heading
        s[S_FOOD_SIN]  = sin(ang)
        s[S_FOOD_COS]  = cos(ang)
        s[S_FOOD_DIST] = clamp(fd / vision, T(0), T(1))
    else
        s[S_FOOD_SIN] = zero(T); s[S_FOOD_COS] = zero(T); s[S_FOOD_DIST] = one(T)
    end
    enemy_idx = 0; ed = typemax(T)
    for j in eachindex(world.dots)
        j == dot.id && continue
        o = world.dots[j]
        o.alive || continue
        d = norm(pos_snap[j] - dot.pos)
        if d < ed && d <= vision
            ed = d; enemy_idx = j
        end
    end
    # Corpses occupy the same "nearest other thing" slot as living dots.
    # A corpse broadcasts S_SIGNAL = -1, the universal smell of death, so
    # evolution can eventually tell "alive idiot" from "free lunch".
    corpse_idx = 0; cd = typemax(T)
    if cfg.death
        for (k, c) in enumerate(world.corpses)
            c.active || continue
            dd = norm(c.pos - dot.pos)
            if dd < cd && dd <= vision
                cd = dd; corpse_idx = k
            end
        end
    end
    if corpse_idx != 0 && cd < ed
        rel = world.corpses[corpse_idx].pos - dot.pos
        ang = atan(rel[2], rel[1]) - dot.heading
        s[S_ENEMY_SIN] = sin(ang)
        s[S_ENEMY_COS] = cos(ang)
        s[S_SIGNAL]    = -one(T)
    elseif enemy_idx != 0
        rel = pos_snap[enemy_idx] - dot.pos
        ang = atan(rel[2], rel[1]) - dot.heading
        s[S_ENEMY_SIN]  = sin(ang)
        s[S_ENEMY_COS]  = cos(ang)
        s[S_SIGNAL]     = cfg.signals ? sig_snap[enemy_idx] : zero(T)
    else
        s[S_ENEMY_SIN] = zero(T); s[S_ENEMY_COS] = zero(T); s[S_SIGNAL] = zero(T)
    end
    # Language mode: the broadcast travels further than sight. The listener
    # perceives the signal of its NEAREST neighbour (the same dot it gets a
    # bearing to via S_ENEMY), if that neighbour is actually vocalizing. This
    # keeps perception and the scoring game consistent: the dot you can see is
    # the dot you are talking to.
    if cfg.language
        bs = 0; bsd = typemax(T)
        for j in eachindex(world.dots)
            j == dot.id && continue
            o = world.dots[j]; o.alive || continue
            dd = norm(pos_snap[j] - dot.pos)
            if dd < bsd && dd <= cfg.signal_radius
                bsd = dd; bs = j
            end
        end
        s[S_SIGNAL] = (bs == 0 || abs(sig_snap[bs]) < T(0.05)) ? zero(T) : sig_snap[bs]
    end
    mw = min(dot.pos[1], cfg.width - dot.pos[1], dot.pos[2], cfg.height - dot.pos[2])
    s[S_WALL_DIST] = clamp(mw / (T(0.5) * min(cfg.width, cfg.height)), T(0), T(1))
    s[S_ENERGY] = clamp(dot.energy / cfg.start_energy, T(0), T(1))
    return SVector{IN, T}(s)
end

function act!(world::World{T,IN,HID,OUT}, dot::Dot{T,IN,HID,OUT},
              actions::SVector{OUT,T}) where {T,IN,HID,OUT}
    cfg = world.config
    dot.last_actions = actions
    turn = (actions[A_TURN_RIGHT] - actions[A_TURN_LEFT]) * cfg.turn_rate * cfg.dt
    dot.heading += turn
    m = dot.genome.metabolism
    accel_in = clamp(actions[A_ACCEL], T(0), T(1))
    # Metabolism tradeoff: a higher metabolism makes a dot more agile
    # (snappier acceleration, higher top speed) but it pays more idle burn
    # below. Evolution now has a real axis instead of a floor at 0.2.
    agility = T(0.7) + T(0.3) * (m / T(3.0))   # ~0.77 at m=1, 1.0 at m=3
    speed = accel_in * dot.genome.speed * cfg.max_speed * agility
    dir = SVector{2,T}(cos(dot.heading), sin(dot.heading))
    newpos = dot.pos + dir * speed * cfg.dt
    hit = false
    if newpos[1] < 0
        newpos = SVector{2,T}(0, newpos[2]); dot.heading = T(π) - dot.heading; hit = true
    elseif newpos[1] > cfg.width
        newpos = SVector{2,T}(cfg.width, newpos[2]); dot.heading = T(π) - dot.heading; hit = true
    end
    if newpos[2] < 0
        newpos = SVector{2,T}(newpos[1], 0); dot.heading = -dot.heading; hit = true
    elseif newpos[2] > cfg.height
        newpos = SVector{2,T}(newpos[1], cfg.height); dot.heading = -dot.heading; hit = true
    end
    dot.pos = newpos
    dot.vel = dir * speed
    if hit
        dot.wall_hits += 1
        dot.energy -= cfg.wall_penalty
        dot.fitness -= cfg.wall_penalty
    end
    # idle energy burn: scales with metabolism AND with vision (sensors cost
    # energy), so big-eyed dots pay a premium for seeing further. In death
    # mode, longevity has steep upkeep: a body built to last costs much more
    # to run every tick. That is the tradeoff evolution bargains with.
    upkeep = cfg.death ? (T(0.5) + T(0.5) * dot.genome.longevity) : one(T)
    dot.energy -= (cfg.metabolism_base * m + cfg.vision_cost * dot.genome.vision
                   + T(0.02) * accel_in) * cfg.dt * upkeep
    if cfg.signals
        dot.signal = actions[A_SIGNAL]
    end
end

# Social resolution. A dot "cooperates" when it broadcasts a friendly
# signal (A_SIGNAL > 0) and does not attack; it "defects" when it attacks
# (A_ATTACK > 0); a friendly signal paired with an attack is a lie. Two
# cooperators near each other split a synergy bonus; a defector robs a
# cooperator it is near, gaining energy and fitness.
#
# Reciprocity: a dot remembers the lineage of every partner it has met this
# life (individual memory about bloodlines, not an inherited grudge). If a
# dot wants to cooperate but knows the partner's lineage has cheated it
# before, it punishes instead (attacks). This is what lets cooperation
# bootstrap at all: without memory, a lone cooperator is always robbed and
# dies, so defection wins from generation one. Kept as its own function so
# the mechanism is deterministically testable.
function resolve_social!(world::World{T,IN,HID,OUT}) where {T,IN,HID,OUT}
    cfg = world.config
    n = length(world.dots)
    bump!(d::Dot, lin::Int, delta::Float64) =
        d.trust[lin] = clamp(get(d.trust, lin, 0.0) + delta, -2.0, 2.0)
    for i in 1:n
        di = world.dots[i]; di.alive || continue
        ai = di.last_actions
        lin_i = di.genome.lineage
        brain_coop_i = ai[A_SIGNAL] > 0 && ai[A_ATTACK] <= 0
        brain_def_i  = ai[A_ATTACK] > 0
        brain_lie_i  = ai[A_SIGNAL] > 0 && ai[A_ATTACK] > 0
        for j in (i+1):n
            dj = world.dots[j]; dj.alive || continue
            norm(dj.pos - di.pos) > cfg.social_radius && continue
            aj = dj.last_actions
            lin_j = dj.genome.lineage
            brain_coop_j = aj[A_SIGNAL] > 0 && aj[A_ATTACK] <= 0
            brain_def_j  = aj[A_ATTACK] > 0
            brain_lie_j  = aj[A_SIGNAL] > 0 && aj[A_ATTACK] > 0
            # Memory can override a cooperative intent into punishment.
            coop_i = brain_coop_i && get(di.trust, lin_j, 0.0) > -0.5
            coop_j = brain_coop_j && get(dj.trust, lin_i, 0.0) > -0.5
            defect_i = brain_def_i || (brain_coop_i && get(di.trust, lin_j, 0.0) <= -0.5)
            defect_j = brain_def_j || (brain_coop_j && get(dj.trust, lin_i, 0.0) <= -0.5)
            if coop_i && coop_j
                di.energy += cfg.social_bonus
                dj.energy += cfg.social_bonus
                di.fitness += cfg.social_bonus_fit
                dj.fitness += cfg.social_bonus_fit
                di.coop_count += 1
                dj.coop_count += 1
                bump!(di, lin_j, 1.0); bump!(dj, lin_i, 1.0)
            elseif defect_i && coop_j
                di.energy += cfg.social_steal
                dj.energy -= cfg.social_steal * T(0.6)
                di.fitness += cfg.social_reward
                di.defect_count += 1
                brain_lie_i && (di.lie_count += 1)
                bump!(dj, lin_i, -1.0); bump!(di, lin_j, 1.0)
            elseif coop_i && defect_j
                dj.energy += cfg.social_steal
                di.energy -= cfg.social_steal * T(0.6)
                dj.fitness += cfg.social_reward
                dj.defect_count += 1
                brain_lie_j && (dj.lie_count += 1)
                bump!(di, lin_j, -1.0); bump!(dj, lin_i, 1.0)
            end
        end
    end
    return world
end

# M4: the dots discover language. A Lewis signaling game played over the
# single broadcast channel. Each dot privately knows its own situation
# (thriving / struggling / under attack) but its neighbours cannot see that
# - they only receive its broadcast signal. If a listener reacts in the way
# that fits the speaker's hidden situation, BOTH earn a small bonus. Under
# that pressure a shared, arbitrary code crystallizes: the population agrees
# on which signal value means which state, and which reaction to make. That
# agreement - not any single dot's reflex - is the language. Kept as its own
# function so the mechanism is deterministically testable.
#
# The listener is paired with its NEAREST neighbour, because that is the only
# dot whose bearing it can perceive (S_ENEMY). So the listener knows where
# the speaker is, but not the speaker's hidden state - only the broadcast can
# reveal that. Decoding the signal is therefore load-bearing: there is no
# cheaper cue. The desired reaction is spatial and relative to the speaker,
# so it cannot be faked by the listener's own private needs.
#
# Private situation of a dot, readable only by the simulation (never by the
# dot's own brain). 0 = neutral (no game), 1 = safe/thriving, 2 = weak/struggling.
function lang_context(d::Dot{T}, cfg::SimConfig{T}) where {T}
    e = d.energy
    if e > T(0.55) * cfg.start_energy
        return 1
    elseif e < T(0.4) * cfg.start_energy
        return 2
    else
        return 0
    end
end

function resolve_language!(world::World{T,IN,HID,OUT}) where {T,IN,HID,OUT}
    cfg = world.config
    n = length(world.dots)
    for j in 1:n
        dj = world.dots[j]; dj.alive || continue
        # Nearest other alive dot within signal_radius: the one the listener
        # can perceive (S_ENEMY gives its bearing, S_SIGNAL its broadcast).
        bi = 0; bd = typemax(T)
        for i in 1:n
            i == j && continue
            o = world.dots[i]; o.alive || continue
            dd = norm(o.pos - dj.pos)
            if dd < bd && dd <= cfg.signal_radius
                bd = dd; bi = i
            end
        end
        bi == 0 && continue
        speaker = world.dots[bi]
        abs(speaker.signal) < T(0.05) && continue   # silent neighbour: nothing to decode
        ctx = lang_context(speaker, cfg)
        ctx == 0 && continue            # neutral speaker: no communication game
        # Listener's reaction is how hard it is accelerating (its broadcast
        # behaviour). The desired reaction per context:
        #   SAFE(1) -> be active   (high acceleration)
        #   WEAK(2) -> be cautious (low acceleration)
        # With exogenous, independent sender states this is not confounded by
        # the listener's own situation, so decoding the signal is the only way
        # to react correctly. The match is smooth, so even a partial correct
        # reaction pays and the pressure actually selects for the code.
        accel = clamp(dj.last_actions[A_ACCEL], T(0), T(1))
        if ctx == 1
            match = clamp((accel - T(0.5)) / T(0.5), T(0), T(1))
        else
            match = clamp((T(0.5) - accel) / T(0.5), T(0), T(1))
        end
        match <= T(0) && continue
        gain = cfg.comm_bonus * match
        speaker.fitness += gain
        dj.fitness      += gain
        speaker.comm_send += 1
        dj.comm_recv    += 1
    end
    return world
end

function step_world!(world::World{T,IN,HID,OUT}) where {T,IN,HID,OUT}
    cfg = world.config
    n = length(world.dots)
    for d in world.dots
        d.attacked_this_tick = false
    end
    pos_snap = [d.pos for d in world.dots]
    sig_snap = [d.signal for d in world.dots]

    Threads.@threads for i in 1:n
        d = world.dots[i]
        d.alive || continue
        sensors = sense(world, d, pos_snap, sig_snap)
        actions = think(d.genome.brain, sensors)
        act!(world, d, actions)
    end

    if cfg.moving_food
        for f in world.food
            f.active || continue
            np = f.pos + f.vel * cfg.move_food_speed * cfg.dt
            if np[1] < 0 || np[1] > cfg.width
                f.vel = SVector{2,T}(-f.vel[1], f.vel[2]); np = f.pos + f.vel * cfg.move_food_speed * cfg.dt
            end
            if np[2] < 0 || np[2] > cfg.height
                f.vel = SVector{2,T}(f.vel[1], -f.vel[2]); np = f.pos + f.vel * cfg.move_food_speed * cfg.dt
            end
            f.pos = np
        end
    end

    eaten = falses(length(world.food))
    for i in 1:n
        d = world.dots[i]
        d.alive || continue
        d.last_actions[A_EAT] <= 0 && continue
        bi = 0; bd = typemax(T)
        for (k, f) in enumerate(world.food)
            (f.active && !eaten[k]) || continue
            dd = norm(f.pos - d.pos)
            if dd < bd && dd <= cfg.eat_radius
                bd = dd; bi = k
            end
        end
        if bi != 0
            eaten[bi] = true
            d.food_eaten += 1
            # Higher metabolism converts food to energy more efficiently
            # (the upside that balances the higher idle burn above).
            eff = T(0.5) + T(0.5) * d.genome.metabolism   # 0.6 at m=1, 2.0 at m=3
            d.energy += cfg.food_energy * eff
            d.fitness += cfg.food_energy
        end
    end
    for k in eachindex(world.food)
        if eaten[k]
            world.food[k].pos = SVector{2,T}(rand(world.rng,T)*cfg.width, rand(world.rng,T)*cfg.height)
            world.food[k].active = true
        end
    end

    # Scavenging: A_EAT near a corpse consumes the body instead. The dead
    # are just food that does not run.
    if cfg.death
        for d in world.dots
            (d.alive && d.last_actions[A_EAT] > 0) || continue
            bi = 0; bd = typemax(T)
            for (k, c) in enumerate(world.corpses)
                c.active || continue
                dd = norm(c.pos - d.pos)
                if dd < bd && dd <= cfg.eat_radius
                    bd = dd; bi = k
                end
            end
            if bi != 0
                c = world.corpses[bi]
                c.active = false
                eff = T(0.5) + T(0.5) * d.genome.metabolism
                d.energy += c.energy * eff
                d.fitness += cfg.food_energy
                d.scavenged += 1
            end
        end
        # and the dead rot: every tick a corpse bleeds energy until it is dust
        for c in world.corpses
            c.active || continue
            c.energy -= cfg.corpse_decay
            c.energy <= 0 && (c.active = false)
        end
        # keep the array bounded to bodies still worth sniffing
        filter!(c -> c.active, world.corpses)
    end

    if cfg.predation
        for i in 1:n
            d = world.dots[i]
            d.alive || continue
            d.last_actions[A_ATTACK] <= 0 && continue
            # Attacking is not free: a dot that commits to fighting pays an
            # energy cost every tick it attacks. This is what makes a
            # non-aggressive grazer a viable alternative to a carnivore.
            d.energy -= cfg.attack_cost
            bj = 0; bd = typemax(T)
            for j in 1:n
                j == i && continue
                o = world.dots[j]; o.alive || continue
                dd = norm(o.pos - d.pos)
                if dd < bd && dd <= cfg.attack_radius
                    bd = dd; bj = j
                end
            end
            if bj != 0
                victim = world.dots[bj]
                dmg = cfg.food_energy * d.genome.aggression
                # Only an aggressive attack deals damage, and a kill is only
                # credited when THIS hit is what pushes a living victim under.
                # (A starved victim dying on its own is not the attacker's kill.)
                if dmg > 0
                    before = victim.energy
                    victim.energy -= dmg
                    victim.attacked_this_tick = true
                    d.fitness += T(0.5) * d.genome.aggression
                    if before > 0 && victim.energy <= 0 && victim.alive
                        victim.alive = false
                        victim.cause = 2
                        drop_corpse!(world, victim)
                        d.kills += 1
                        d.energy += cfg.kill_energy
                        d.fitness += cfg.kill_reward
                    end
                end
            end
        end
    end

    cfg.society && resolve_social!(world)
    cfg.language && resolve_language!(world)

    if cfg.lava
        for d in world.dots
            d.alive || continue
            for lp in world.lava
                if norm(d.pos - lp.center) <= lp.radius
                    d.energy -= cfg.lava_damage * cfg.dt
                    break
                end
            end
        end
    end

    for d in world.dots
        d.age += 1
        d.alive || continue
        if cfg.death && d.age > lifespan_of(cfg, d)
            d.alive = false
            d.cause = 3                       # old age: the body gave out
            drop_corpse!(world, d)
        elseif d.energy <= 0
            d.alive = false
            d.cause = 1                       # starved: the world gave out
            drop_corpse!(world, d)
        end
    end

    world.tick += 1
    return world
end
