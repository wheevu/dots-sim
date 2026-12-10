# the_liars_wont_die.jl
# M2.1: is the lying equilibrium actually stable, or a one-run fluke?
# Take an equilibrated society and perturb it from both directions:
#
#   utopia   -> rebuild the population from pure cooperators, inject 10% liars.
#               Do the liars regrow, or die out?
#   dystopia -> rebuild from defectors/liars, inject 10% cooperators.
#               Does cooperation survive, or go extinct?
#
# Three seeds each. If the mixed ecology returns from both directions,
# deceit (and cooperation) are genuinely load-bearing parts of the
# equilibrium rather than an accident of one run.
#
#   julia --project=. experiments/the_liars_wont_die.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "viz"))
using DotsSim
using Makie, GLMakie, Statistics, Random
include("../viz/theme.jl")

N_SEEDS    = 3
EQUIL_GENS = 400
PERTURB    = 0.10          # injected minority fraction
POST_GENS  = 250
OUT_DIR    = joinpath(@__DIR__, "evidence")

mkpath(OUT_DIR)
cfg = experiment_spec("society").config

function step_gen!(w)
    for t in 1:w.config.max_ticks
        step_world!(w)
    end
end

mixfractions(w) = begin
    n = 0; c = 0; l = 0; d = 0
    for dot in w.dots
        dot.alive || continue
        n += 1
        c += dot.coop_count > 0
        d += dot.defect_count > 0
        l += dot.lie_count > 0
    end
    n = max(1, n)
    (fcoop=c / n, fdef=d / n, flie=l / n)
end

function equilibrate(seed)
    w = create_world(seed, cfg)
    hist_flie = Float32[]
    for g in 1:EQUIL_GENS
        step_gen!(w)
        push!(hist_flie, mixfractions(w).flie)
        generation_metrics!(w)
        g < EQUIL_GENS && next_generation!(w)
    end
    return w
end

# By equilibrium almost every dot has committed at least one of each act,
# so binary filters come up empty. Rank by behaviour share instead and use
# the extremes as templates.
events(d)    = max(1, d.coop_count + d.defect_count)
coopshare(d) = d.coop_count / events(d)
darkshare(d) = d.defect_count / events(d)
topfrac(v, f) = v[1:max(1, round(Int, f * length(v)))]

# Build a fresh population: (1 - p) clones of `majority`, p clones of
# `minority`, all slightly mutated so the gene pool is not frozen.
function repopulate!(w, rng, majority, minority, p::Float64)
    isempty(majority) && error("no majority templates")
    templates = isempty(minority) ? nothing : minority
    dots = Vector{eltype(w.dots)}(undef, length(w.dots))
    for i in eachindex(dots)
        src = if templates !== nothing && rand(rng) < p
            templates[rand(rng, eachindex(templates))]
        else
            majority[rand(rng, eachindex(majority))]
        end
        g = mutate(rng, src.genome; evo=w.config.evo)
        birth_id = w.next_birth_id
        genome_id = w.next_genome_id
        w.next_birth_id += 1
        w.next_genome_id += 1
        dots[i] = make_dot(
            rng, i, g, w.config.width, w.config.height, w.config.start_energy;
            birth_id, genome_id, parent_a_id=src.birth_id,
            birth_generation=w.generation,
        )
    end
    w.dots = dots
    w.tick = 0
    w.evaluation_finalized = false
    return w
end

function invasion(seed, kind::Symbol)
    rng = Xoshiro(1000 + seed)
    eq = equilibrate(seed)
    alive = [d for d in eq.dots if d.alive]
    bycoop = sort(alive; by=coopshare, rev=true)
    bydark = sort(alive; by=darkshare, rev=true)
    if kind === :utopia
        # majority: the most cooperative 60%; minority: the biggest liars 15%
        repopulate!(eq, rng, topfrac(bycoop, 0.60), topfrac(bydark, 0.15), PERTURB)
    else
        repopulate!(eq, rng, topfrac(bydark, 0.60), topfrac(bycoop, 0.15), PERTURB)
    end
    fcoop = Float32[]; flie = Float32[]; fdef = Float32[]
    for g in 1:POST_GENS
        step_gen!(eq)
        m = mixfractions(eq)
        push!(fcoop, m.fcoop); push!(flie, m.flie); push!(fdef, m.fdef)
        generation_metrics!(eq)
        g < POST_GENS && next_generation!(eq)
    end
    return (fcoop=fcoop, flie=flie, fdef=fdef)
end

println("equilibrating $N_SEEDS seeds to gen $EQUIL_GENS, then perturbing both ways...")
uto = [invasion(s, :utopia)   for s in 1:N_SEEDS]
dys = [invasion(s, :dystopia) for s in 1:N_SEEDS]

meanv(xs, k)    = [mean(x[k][i] for x in xs) for i in 1:POST_GENS]
minv(xs, k)     = [minimum(x[k][i] for x in xs) for i in 1:POST_GENS]
maxv(xs, k)     = [maximum(x[k][i] for x in xs) for i in 1:POST_GENS]
genaxis = 1:POST_GENS

set_theme!(; backgroundcolor=DOTS_BG,
           Axis=(; backgroundcolor=DOTS_AX_BG, xgridcolor=DOTS_BG, ygridcolor=DOTS_BG,
                  spinecolor=DOTS_INK, xtickcolor=DOTS_INK, ytickcolor=DOTS_INK,
                  xlabelcolor=DOTS_INK, ylabelcolor=DOTS_INK, titlecolor=DOTS_INK),
           textcolor=DOTS_INK)

fig = Figure(; size=(1150, 480), figure_padding=18)

ax1 = Axis(fig[1, 1]; title="utopia + 10% liars: do the liars regrow?",
           xlabel="generations after injection", ylabel="fraction of alive dots")
band!(ax1, genaxis, minv(uto, :flie), maxv(uto, :flie);
      color=(DOTS_LAVA_CORE, 0.18))
lines!(ax1, genaxis, meanv(uto, :flie); color=DOTS_LAVA_CORE, linewidth=2.5, label="liars")
lines!(ax1, genaxis, meanv(uto, :fcoop); color=DOTS_FOOD, linewidth=2.5, label="cooperators")
hlines!(ax1, [PERTURB]; color=DOTS_INK, linestyle=:dash, linewidth=1)
text!(ax1, POST_GENS * 0.55, PERTURB + 0.05; text="injected 10%", color=DOTS_INK, fontsize=11)
axislegend(ax1; position=:rt)

ax2 = Axis(fig[1, 2]; title="dystopia + 10% cooperators: does cooperation survive?",
           xlabel="generations after injection", ylabel="fraction of alive dots")
band!(ax2, genaxis, minv(dys, :fcoop), maxv(dys, :fcoop);
      color=(DOTS_FOOD, 0.18))
lines!(ax2, genaxis, meanv(dys, :fcoop); color=DOTS_FOOD, linewidth=2.5, label="cooperators")
lines!(ax2, genaxis, meanv(dys, :flie); color=DOTS_LAVA_CORE, linewidth=2.5, label="liars")
hlines!(ax2, [PERTURB]; color=DOTS_INK, linestyle=:dash, linewidth=1)
text!(ax2, POST_GENS * 0.55, PERTURB + 0.05; text="injected 10%", color=DOTS_INK, fontsize=11)
axislegend(ax2; position=:rt)

lie_end = mean(meanv(uto, :flie)[end-20:end])
coop_end = mean(meanv(dys, :fcoop)[end-20:end])
Label(fig[2, :];
      text="liars regrow in utopia to $(round(Int, lie_end*100))%  |  " *
           "cooperation survives dystopia at $(round(Int, coop_end*100))%",
      color=DOTS_INK, fontsize=12, padding=(0, 0, 6, 0))

save(joinpath(OUT_DIR, "liars_wont_die.png"), fig)
println("  wrote evidence/liars_wont_die.png")
