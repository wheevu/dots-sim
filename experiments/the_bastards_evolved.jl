# the_bastards_evolved.jl
# Evidence of evolution: fitness curves, trait distributions, and a GIF of
# generation 1 idiots versus generation N idiots. Run it, then go point at
# the graphs when someone says "it's just a random walk."
#
#   julia --project=. experiments/the_bastards_evolved.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "viz"))
using DotsSim
using Makie, GLMakie, Statistics
include("../viz/theme.jl")

# --- knobs -------------------------------------------------------------
N_DOTS   = 150
N_FOOD   = 60
N_GENS   = 200
OUT_DIR  = joinpath(@__DIR__, "evidence")
SEED     = isempty(ARGS) ? 12345 : parse(Int, first(ARGS))
# ---------------------------------------------------------------------

mkpath(OUT_DIR)
spec = experiment_spec("food-only"; n_dots=N_DOTS, n_food=N_FOOD)
cfg = spec.config

println("running $N_GENS generations of tracked evolution...")
result, h = run_tracked(spec; seed=SEED, generations=N_GENS, record_ticks=true,
                        tick_gens=(1, N_GENS), tick_every=2)
world = result.world
println("done. final best fitness = $(round(h.best[end], digits=2)), ",
        "final avg = $(round(h.avg[end], digits=2))")

G = length(h.best)

# 1) FITNESS CURVE ------------------------------------------------------
begin
    fig = Figure(size=(720, 440); backgroundcolor=DOTS_BG)
    ax  = Axis(fig[1, 1]; xlabel="generation", ylabel="fitness",
               title="dots-sim: fitness over generations",
               backgroundcolor=DOTS_AX_BG, titlecolor=DOTS_INK,
               xgridcolor=RGBf(0.90,0.88,0.85), ygridcolor=RGBf(0.90,0.88,0.85))
    lines!(ax, 1:G, h.avg;  label="average", linewidth=2, color=DOTS_TRAIT.vision)
    lines!(ax, 1:G, h.best; label="best", linewidth=2.5, color=DOTS_TRAIT.speed)
    axislegend(ax; framevisible=false)
    save(joinpath(OUT_DIR, "fitness.png"), fig)
    println("  wrote evidence/fitness.png")
end

# 2) TRAIT DISTRIBUTIONS (gen 1 vs gen N overlay) ----------------------
begin
    t1 = h.traits[1]
    tN = h.traits[end]
    fig = Figure(size=(820, 620); backgroundcolor=DOTS_BG)
    syms = (:speed, :vision, :metabolism, :aggression)
    layout = [(1,1),(1,2),(2,1),(2,2)]
    axs = Axis[]
    for (k, sym) in enumerate(syms)
        (i, j) = layout[k]
        sub = sym == :aggression ? "← neutral drift" : "← selected"
        push!(axs, Axis(fig[i, j];
                        title=String(sym), subtitle=sub, xlabel="trait value",
                        backgroundcolor=DOTS_AX_BG, titlecolor=DOTS_INK,
                        subtitlecolor=DOTS_INK, subtitlesize=12,
                        xgridcolor=RGBf(0.90,0.88,0.85),
                        ygridcolor=RGBf(0.90,0.88,0.85)))
        hist!(axs[k], getfield(t1, sym); bins=18, color=DOTS_TRAIT[sym],
              alpha=0.35, label="gen 1")
        hist!(axs[k], getfield(tN, sym); bins=18, color=DOTS_TRAIT[sym],
              alpha=0.90, label="gen $G")
    end
    axislegend(axs[1]; framevisible=false)
    save(joinpath(OUT_DIR, "traits.png"), fig)
    println("  wrote evidence/traits.png")
end

# 3) THE GIF: generation 1 idiots then generation N idiots --------------
begin
    g1  = isempty(h.tick.pos[1])      ? [h.pos[1]] : h.tick.pos[1]
    gN  = isempty(h.tick.pos[N_GENS]) ? [h.pos[end]] : h.tick.pos[N_GENS]
    g1e = isempty(h.tick.eners[1])      ? [h.eners[1]] : h.tick.eners[1]
    gNe = isempty(h.tick.eners[N_GENS]) ? [h.eners[end]] : h.tick.eners[N_GENS]
    g1f = isempty(h.tick.food[1])      ? [h.food[1]] : h.tick.food[1]
    gNf = isempty(h.tick.food[N_GENS]) ? [h.food[end]] : h.tick.food[N_GENS]

    frames_pos   = vcat(g1, gN)
    frames_en    = vcat(g1e, gNe)   # gen-1 energies + gen-N energies
    frames_food  = vcat(g1f, gNf)
    n1 = length(g1)

    fig = Figure(size=(720, 720); backgroundcolor=DOTS_BG)
    ax  = Axis(fig[1, 1]; aspect=DataAspect(),
               backgroundcolor=DOTS_AX_BG, titlecolor=DOTS_INK,
               spinewidth=0, xticksvisible=false, yticksvisible=false,
               xgridvisible=false, ygridvisible=false,
               xlabel="", ylabel="", xticklabelsvisible=false,
               yticklabelsvisible=false)
    limits!(ax, 0, cfg.width, 0, cfg.height)

    dot_pos   = Observable(Point2f[])
    dot_color = Observable(Makie.RGBf[])
    food_pos  = Observable(Point2f[])
    scatter!(ax, food_pos; color=DOTS_FOOD, markersize=11, marker=:circle,
             strokecolor=:white, strokewidth=1.5)
    scatter!(ax, dot_pos; color=dot_color, markersize=10, marker=:circle,
             strokecolor=:white, strokewidth=1.5)

    function frame!(i)
        if i <= n1
            lp = g1[i];  le = g1e[i];  lf = g1f[i]
            title = "generation 1 · tick $i"
        else
            j = i - n1
            lp = gN[j];  le = gNe[j];  lf = gNf[j]
            title = "generation $G · tick $j"
        end
        dot_pos[]   = [Point2f(d[1], d[2]) for d in lp]
        dot_color[] = [dots_energy_color(en, cfg.start_energy) for en in le]
        food_pos[]  = [Point2f(q[1], q[2]) for q in lf]
        ax.title = title
        yield()
    end

    record(fig, joinpath(OUT_DIR, "evolution.gif"), 1:length(frames_pos);
           framerate=12) do i
        frame!(i)
    end
    println("  wrote evidence/evolution.gif")

    # stills for quick sharing
    frame!(n1);                          save(joinpath(OUT_DIR, "generation_1.png"), fig)
    frame!(length(frames_pos));          save(joinpath(OUT_DIR, "generation_$(G).png"), fig)
    println("  wrote evidence/generation_1.png and evidence/generation_$(G).png")
end

println("All evidence in $(OUT_DIR)")
