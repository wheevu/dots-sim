# the_bastards_evolved.jl
# Evidence of evolution: fitness curves, trait distributions, and a GIF of
# generation 1 idiots versus generation N idiots. Run it, then go point at
# the graphs when someone says "it's just a random walk."
#
#   julia --project=. experiments/the_bastards_evolved.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
include("../src/DotsSim.jl")
using .DotsSim
using Makie, GLMakie, Statistics

# --- knobs -------------------------------------------------------------
N_DOTS   = 150
N_FOOD   = 60
N_GENS   = 200
OUT_DIR  = joinpath(@__DIR__, "evidence")
# ---------------------------------------------------------------------

mkpath(OUT_DIR)
cfg = default_config(; n_dots=N_DOTS, n_food=N_FOOD, max_ticks=300)

println("running $N_GENS generations of tracked evolution...")
world, h = run_tracked(cfg; generations=N_GENS)
println("done. final best fitness = $(round(h.best[end], digits=2)), ",
        "final avg = $(round(h.avg[end], digits=2))")

G = length(h.best)

# 1) FITNESS CURVE ------------------------------------------------------
begin
    fig = Figure(size=(720, 420))
    ax  = Axis(fig[1, 1]; xlabel="generation", ylabel="fitness",
               title="dots-sim: fitness over generations")
    lines!(ax, 1:G, h.best; label="best", linewidth=2, color=:tomato)
    lines!(ax, 1:G, h.avg;  label="average", linewidth=2, color=:steelblue)
    axislegend(ax)
    save(joinpath(OUT_DIR, "fitness.png"), fig)
    println("  wrote evidence/fitness.png")
end

# 2) TRAIT DISTRIBUTIONS (final generation) -----------------------------
begin
    t = h.traits[end]
    fig = Figure(size=(820, 620))
    axs = [Axis(fig[i, j]; title=tname, xlabel="trait value")
           for (i, j, tname) in [(1,1,"speed"), (1,2,"vision"),
                                  (2,1,"metabolism"), (2,2,"aggression")]]
    hist!(axs[1], t.speed;      bins=20, color=:tomato)
    hist!(axs[2], t.vision;     bins=20, color=:green)
    hist!(axs[3], t.metabolism; bins=20, color=:orange)
    hist!(axs[4], t.aggression; bins=20, color=:purple)
    save(joinpath(OUT_DIR, "traits.png"), fig)
    println("  wrote evidence/traits.png")
end

# 3) THE GIF: generation 1 idiots vs generation N idiots ----------------
begin
    fig = Figure(size=(720, 720))
    ax  = Axis(fig[1, 1]; title="generation 1",
               xlabel="x", ylabel="y", aspect=DataAspect())
    limits!(ax, 0, cfg.width, 0, cfg.height)

    dot_pos   = Observable(Point2f[])
    dot_color = Observable(Makie.RGBf[])
    food_pos  = Observable(Point2f[])
    scatter!(ax, food_pos; color=:green, markersize=10)
    scatter!(ax, dot_pos; color=dot_color, markersize=7, marker=:circle)

    function frame!(i)
        p  = h.pos[i]
        e  = h.eners[i]
        f  = h.food[i]
        dot_pos[]   = [Point2f(d[1], d[2]) for d in p]
        dot_color[] = [Makie.RGBf(clamp(1 - en/cfg.start_energy, 0, 1),
                                  clamp(en/cfg.start_energy, 0, 1), 0.25) for en in e]
        food_pos[]  = [Point2f(q[1], q[2]) for q in f]
        ax.title = "generation $i / $G   best=$(round(h.best[i], digits=1))"
        yield()
    end

    record(fig, joinpath(OUT_DIR, "evolution.gif"), 1:G) do i
        frame!(i)
    end
    println("  wrote evidence/evolution.gif")

    # stills for quick sharing
    frame!(1);   save(joinpath(OUT_DIR, "generation_1.png"), fig)
    frame!(G);   save(joinpath(OUT_DIR, "generation_$(G).png"), fig)
    println("  wrote evidence/generation_1.png and evidence/generation_$(G).png")
end

println("All evidence in $(OUT_DIR)")
