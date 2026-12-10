# viz/visualize.jl
# Live Makie visualization. Kept out of the core module so headless runs
# and tests never pay the cost of loading a plotting backend.

using Makie
using GLMakie
using Random
include("theme.jl")

function live_view(config::SimConfig; seed::Integer, generations::Int=150, fps::Int=30)
    GLMakie.activate!()
    world = create_world(seed, config)
    generation_results = GenerationResult{typeof(config.width)}[]

    fig = Figure(size=(760, 760); backgroundcolor=DOTS_BG)
    ax = Axis(fig[1, 1]; aspect=DataAspect(), backgroundcolor=DOTS_AX_BG,
              titlesize=18, titlefont=:bold, titlecolor=DOTS_INK)
    ax.xgridvisible = false; ax.ygridvisible = false
    ax.bottomspinevisible = false; ax.leftspinevisible = false
    ax.rightspinevisible = false; ax.topspinevisible = false
    ax.xticklabelsvisible = false; ax.yticklabelsvisible = false
    ax.xticksvisible = false; ax.yticksvisible = false
    limits!(ax, 0, config.width, 0, config.height)

    dot_pos   = Observable(Point2f[])
    dot_color = Observable(Makie.RGBf[])
    food_pos  = Observable(Point2f[])
    lava_pos  = Observable(Point2f[])

    scatter!(ax, food_pos; color=DOTS_FOOD, markersize=11, marker=:circle, strokecolor=:white, strokewidth=1.5)
    if config.lava
        scatter!(ax, lava_pos; color=DOTS_LAVA_GLOW, markersize=52, marker=:circle, transparency=0.35)
        scatter!(ax, lava_pos; color=DOTS_LAVA_CORE, markersize=30, marker=:circle)
    end
    scatter!(ax, dot_pos; color=dot_color, markersize=10, marker=:circle, strokecolor=:white, strokewidth=1.5)

    display(fig)

    for gen in 1:generations
        for t in 1:config.max_ticks
            step_world!(world)
            alive = [d for d in world.dots if d.alive]
            dot_pos[]   = [Point2f(d.pos[1], d.pos[2]) for d in alive]
            dot_color[] = [dots_energy_color(d.energy, config.start_energy) for d in alive]
            food_pos[]  = [Point2f(f.pos[1], f.pos[2]) for f in world.food if f.active]
            if config.lava
                lava_pos[] = [Point2f(l.center[1], l.center[2]) for l in world.lava]
            end
            ax.title = "dot-sim · gen $gen · tick $t · best=$(round(world.best_fitness, digits=2)) · alive=$(count(d -> d.alive, world.dots))"
            yield()
            sleep(1 / fps)
            any(d -> d.alive, world.dots) || break
        end
        metrics = generation_metrics!(world)
        push!(generation_results, GenerationResult(metrics))
        gen < generations && next_generation!(world)
    end
    return RunResult(world, UInt64(seed), string(nameof(typeof(world.rng))),
                     generation_results, nothing)
end
