# src/Simulation.jl
# Drive generations. No training loop, no loss function. Just step, select, repeat.

function run_simulation(config::SimConfig{T}; generations::Int=200,
                        headless::Bool=false, cb=nothing) where {T}
    rng = Xoshiro(12345)
    world = create_world(rng, config)
    for gen in 1:generations
        for t in 1:config.max_ticks
            step_world!(world)
            cb !== nothing && cb(world, gen, t)
        end
        fit  = [d.fitness for d in world.dots]
        best = maximum(fit)
        avg  = sum(fit) / length(fit)
        alive = count(d -> d.alive, world.dots)
        println("gen $(lpad(gen,4))  best=$(rpad(string(round(best, digits=2)),7))  " *
                "avg=$(rpad(string(round(avg, digits=2)),7))  alive=$alive")
        next_generation!(world)
    end
    return world
end

run_headless(config::SimConfig; generations::Int=200) =
    run_simulation(config; generations, headless=true)

# Run generations while recording evidence of evolution: per-generation
# fitness, the trait distribution of the whole population, and a snapshot
# of every dot's position/energy and every food's position. Returns the
# final world plus a NamedTuple of histories. No plotting here (kept
# Makie-free so headless analysis stays cheap).
function run_tracked(config::SimConfig{T}; generations::Int=200,
                      record_ticks::Bool=false, tick_gens=(1, generations),
                      tick_every::Int=2) where {T}
    rng = Xoshiro(12345)
    world = create_world(rng, config)

    best  = T[]
    avg   = T[]
    alive = Int[]
    traits = NamedTuple[]   # one (speed,vision,metabolism,aggression) per gen
    pos   = Vector{SVector{2,T}}[]   # dot positions per gen
    en    = T[]                        # (flattened) dot energies per gen -> store as Vector{T}[]
    eners = Vector{T}[]
    food  = Vector{SVector{2,T}}[]    # active food positions per gen

    tick_pos   = Dict{Int, Vector{Vector{SVector{2,T}}}}()
    tick_eners = Dict{Int, Vector{Vector{T}}}()
    tick_food  = Dict{Int, Vector{Vector{SVector{2,T}}}}()
    if record_ticks
        for g in tick_gens
            tick_pos[g]   = Vector{Vector{SVector{2,T}}}()
            tick_eners[g] = Vector{Vector{T}}()
            tick_food[g]  = Vector{Vector{SVector{2,T}}}()
        end
    end

    for gen in 1:generations
        for t in 1:config.max_ticks
            step_world!(world)
            if record_ticks && gen in tick_gens && (t % tick_every == 0 || t == config.max_ticks)
                push!(tick_pos[gen],   [d.pos for d in world.dots])
                push!(tick_eners[gen], [d.energy for d in world.dots])
                push!(tick_food[gen],  [f.pos for f in world.food if f.active])
            end
        end
        fit = [d.fitness for d in world.dots]
        push!(best,  maximum(fit))
        push!(avg,   sum(fit) / length(fit))
        push!(alive, count(d -> d.alive, world.dots))

        push!(traits, (
            speed       = [d.genome.speed       for d in world.dots],
            vision      = [d.genome.vision      for d in world.dots],
            metabolism  = [d.genome.metabolism  for d in world.dots],
            aggression  = [d.genome.aggression  for d in world.dots],
        ))
        push!(pos,   [d.pos for d in world.dots])
        push!(eners, [d.energy for d in world.dots])
        push!(food,  [f.pos for f in world.food if f.active])

        next_generation!(world)
    end

    history = (best=best, avg=avg, alive=alive, traits=traits,
               pos=pos, eners=eners, food=food,
               tick=(gens=tick_gens, every=tick_every, pos=tick_pos,
                     eners=tick_eners, food=tick_food))
    return world, history
end
