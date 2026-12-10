# Canonical two-state M4 Lewis signaling game.

lang_context(dot::Dot, ::SimConfig) = Int(dot.private_state)

function assign_language_states!(world::World{T}) where {T}
    alive = findall(dot -> dot.alive, world.dots)
    shuffle!(world.rng, alive)
    split = cld(length(alive), 2)
    for (rank, i) in enumerate(alive)
        dot = world.dots[i]
        if rank <= split
            dot.private_state = UInt8(1)
            dot.energy = T(0.85) * world.config.start_energy
        else
            dot.private_state = UInt8(2)
            dot.energy = T(0.15) * world.config.start_energy
        end
    end
    return world
end

function resolve_language!(
    world::World{T}, intents::TickIntents{T}, ledger::TickLedger{T},
) where {T}
    cfg = world.config
    for listener_index in eachindex(world.dots)
        listener = world.dots[listener_index]
        listener.alive || continue
        speaker_index = intents.signal_source[listener_index]
        speaker_index == 0 && continue
        speaker = world.dots[speaker_index]
        speaker.alive || continue
        observed_signal = intents.sensors[listener_index, S_SIGNAL]
        abs(observed_signal) >= cfg.signal_threshold || continue
        context = lang_context(speaker, cfg)
        context in (1, 2) || continue
        reaction = clamp(intents.actions[listener_index, A_ACCEL], zero(T), one(T))
        match = context == 1 ?
            clamp((reaction - T(0.5)) / T(0.5), zero(T), one(T)) :
            clamp((T(0.5) - reaction) / T(0.5), zero(T), one(T))
        match > zero(T) || continue
        reward = cfg.comm_bonus * match
        speaker.fitness += reward
        listener.fitness += reward
        speaker.comm_send += 1
        listener.comm_recv += 1
        push!(
            ledger.communications,
            CommunicationEvent{T}(
                speaker.birth_id, listener.birth_id, UInt8(context), observed_signal,
                reaction, reward,
            ),
        )
    end
    return world
end

function resolve_language!(world::World{T,IN,HID,OUT}) where {T,IN,HID,OUT}
    n = length(world.dots)
    snapshot = TickSnapshot{T}(
        [dot.pos for dot in world.dots], [dot.signal for dot in world.dots],
        [dot.energy for dot in world.dots], [dot.alive for dot in world.dots],
    )
    actions = zeros(T, n, OUT)
    sensors = zeros(T, n, IN)
    sources = zeros(Int, n)
    for i in 1:n
        actions[i, :] .= world.dots[i].last_actions
        sources[i] = signal_source(world, i, snapshot)
        if sources[i] != 0
            signal = snapshot.signal[sources[i]]
            sensors[i, S_SIGNAL] = abs(signal) >= world.config.signal_threshold ? signal : zero(T)
        end
    end
    intents = TickIntents{T}(
        sensors, actions, zeros(UInt8, n), zeros(Int, n), zeros(Int, n), sources,
    )
    ledger = TickLedger{T}(world.tick)
    world.last_ledger = ledger
    return resolve_language!(world, intents, ledger)
end
