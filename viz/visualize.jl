# viz/visualize.jl
# Live Makie visualization. Kept out of the core module so headless runs
# and tests never pay the cost of loading a plotting backend.

using Makie
using GLMakie
using Random

function live_view(config::SimConfig; generations::Int=150, fps::Int=30)
    GLMakie.activate!()
    rng = Xoshiro(42)
    world = create_world(rng, config)

    fig = Figure(size=(720, 720))
    ax = Axis(fig[1, 1]; title="dots-sim - generation 1",
              xlabel="x", ylabel="y", aspect=DataAspect())
    limits!(ax, 0, config.width, 0, config.height)

    dot_pos   = Observable(Point2f[])
    dot_color = Observable(Makie.RGBf[])
    food_pos  = Observable(Point2f[])
    lava_pos  = Observable(Point2f[])

    scatter!(ax, food_pos; color=:green, markersize=12)
    if config.lava
        scatter!(ax, lava_pos; color=:red, markersize=40, marker=:circle)
    end
    scatter!(ax, dot_pos; color=dot_color, markersize=9, marker=:circle)

    display(fig)

    for gen in 1:generations
        for t in 1:config.max_ticks
            step_world!(world)
            alive = [d for d in world.dots if d.alive]
            dot_pos[]   = [Point2f(d.pos[1], d.pos[2]) for d in alive]
            dot_color[] = [Makie.RGBf(clamp(1 - d.energy / config.start_energy, 0, 1),
                                      clamp(d.energy / config.start_energy, 0, 1), 0.25)
                           for d in alive]
            food_pos[]  = [Point2f(f.pos[1], f.pos[2]) for f in world.food if f.active]
            if config.lava
                lava_pos[] = [Point2f(l.center[1], l.center[2]) for l in world.lava]
            end
            ax.title = "dots-sim - gen $gen  tick $t  best=$(round(world.best_fitness, digits=2))"
            yield()
            sleep(1 / fps)
        end
        next_generation!(world)
    end
    return world
end
