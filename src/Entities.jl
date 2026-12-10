# Environment entities, immutable tick inputs, and the event ledger.

mutable struct Food{T}
    pos::SVector{2,T}
    vel::SVector{2,T}
    active::Bool
end

mutable struct LavaPatch{T}
    center::SVector{2,T}
    radius::T
end

mutable struct Corpse{T}
    pos::SVector{2,T}
    energy::T
    active::Bool
    source_birth_id::Int64
end

struct TickSnapshot{T}
    pos::Vector{SVector{2,T}}
    signal::Vector{T}
    energy::Vector{T}
    alive::Vector{Bool}
end

struct TickIntents{T}
    sensors::Matrix{T}
    actions::Matrix{T}
    eat_kind::Vector{UInt8}       # 0 none, 1 food, 2 corpse
    eat_target::Vector{Int}
    attack_target::Vector{Int}
    signal_source::Vector{Int}
end

struct EatEvent{T}
    eater_birth_id::Int64
    target_kind::Symbol
    target_id::Int64
    energy_gained::T
end

struct AttackEvent{T}
    attacker_birth_id::Int64
    victim_birth_id::Int64
    magnitude::T
    damage::T
end

struct KillEvent{T}
    killer_birth_id::Int64
    victim_birth_id::Int64
    total_damage::T
end

struct SocialEvent{T}
    kind::Symbol
    actor_birth_id::Int64
    partner_birth_id::Int64
    actor_lineage::Int
    partner_lineage::Int
    actor_signal::T
    partner_signal::T
    actor_trust_before::T
    actor_trust_after::T
    partner_trust_before::T
    partner_trust_after::T
end

struct CommunicationEvent{T}
    speaker_birth_id::Int64
    listener_birth_id::Int64
    hidden_state::UInt8
    signal::T
    reaction::T
    reward::T
end

struct DeathEvent{T}
    birth_id::Int64
    cause::UInt8
    age::Int
    energy::T
end

mutable struct TickLedger{T}
    tick::Int
    eats::Vector{EatEvent{T}}
    attacks::Vector{AttackEvent{T}}
    kills::Vector{KillEvent{T}}
    social::Vector{SocialEvent{T}}
    communications::Vector{CommunicationEvent{T}}
    deaths::Vector{DeathEvent{T}}
end

TickLedger{T}(tick::Int) where {T} = TickLedger{T}(
    tick, EatEvent{T}[], AttackEvent{T}[], KillEvent{T}[], SocialEvent{T}[],
    CommunicationEvent{T}[], DeathEvent{T}[],
)

const TICK_PHASES = (
    :snapshot,
    :intent,
    :movement,
    :environment,
    :resources,
    :combat,
    :social,
    :communication,
    :hazards,
    :mortality,
    :trace,
)
