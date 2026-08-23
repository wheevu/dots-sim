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
