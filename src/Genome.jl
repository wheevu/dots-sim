# src/Genome.jl
# A genome = a brain + a handful of morphological traits.
# Traits are the evolutionary "body"; the brain is the "behavior".
# Together they are what selection actually ranks.

struct Genome{T<:AbstractFloat, IN, HID, OUT}
    brain::Brain{T, IN, HID, OUT}
    speed::T        # max-movement multiplier    (more = catch food, burns energy)
    vision::T       # sensor-range multiplier    (more = better decisions, costs energy)
    metabolism::T   # baseline energy burn       (more = dies faster)
    aggression::T   # attack strength            (more = wins fights, dies stupid)
    longevity::T    # lifespan multiplier        (more = lives longer, costs upkeep)
    lineage::Int    # bloodline id, unique per initial dot, inherited by children
end

function random_genome(rng::AbstractRNG, ::Type{T}=T_DEFAULT;
                       speed=T(1), vision=T(1), metabolism=T(1), aggression=T(0),
                       longevity=T(1), lineage::Int=0) where T
    Genome{T, IN_SENSORS, HID_DEFAULT, OUT_ACTIONS}(
        random_brain(rng, T),
        T(speed), T(vision), T(metabolism), T(aggression), T(longevity), lineage,
    )
end

# Mutate the brain and jitter the traits (clamped to sane ranges).
function mutate(rng::AbstractRNG, g::Genome{T, IN, HID, OUT};
                evo::EvoParams{T}=EvoParams(T)) where {T, IN, HID, OUT}
    jitter(x) = if rand(rng) < evo.trait_rate
        clamp(x + randn(rng, T) * evo.trait_scale, evo.trait_min, evo.trait_max)
    else
        x
    end
    Genome{T, IN, HID, OUT}(
        mutate(rng, g.brain; evo=evo),
        jitter(g.speed),
        jitter(g.vision),
        jitter(g.metabolism),
        clamp(jitter(g.aggression), zero(T), evo.trait_max),
        clamp(jitter(g.longevity), evo.trait_min, evo.trait_max),
        g.lineage,
    )
end

# Sexual reproduction: per-weight coin-flip between parents, traits blended.
function crossover(rng::AbstractRNG, a::Genome{T, IN, HID, OUT},
                   b::Genome{T, IN, HID, OUT}) where {T, IN, HID, OUT}
    pick(x, y) = rand(rng) < 0.5 ? x : y
    w1 = SMatrix{HID, IN, T}([pick(a.brain.w1[i], b.brain.w1[i]) for i in 1:length(a.brain.w1)])
    w2 = SMatrix{OUT, HID, T}([pick(a.brain.w2[i], b.brain.w2[i]) for i in 1:length(a.brain.w2)])
    b1 = SVector{HID, T}([pick(a.brain.b1[i], b.brain.b1[i]) for i in 1:length(a.brain.b1)])
    b2 = SVector{OUT, T}([pick(a.brain.b2[i], b.brain.b2[i]) for i in 1:length(a.brain.b2)])
    brain = Brain{T, IN, HID, OUT}(w1, b1, w2, b2)
    Genome{T, IN, HID, OUT}(
        brain,
        (a.speed + b.speed) / T(2),
        (a.vision + b.vision) / T(2),
        (a.metabolism + b.metabolism) / T(2),
        (a.aggression + b.aggression) / T(2),
        (a.longevity + b.longevity) / T(2),
        a.lineage,
    )
end
