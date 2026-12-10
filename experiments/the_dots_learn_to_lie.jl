# the_dots_learn_to_lie.jl
# M2: the dots discover society. Turn signalling on and a food world gets
# weird. A dot "cooperates" by broadcasting a friendly signal and not
# attacking; it "defects" by attacking; a friendly signal paired with an
# attack is a lie. Mutual cooperation pays a synergy bonus. A defector near
# a cooperator robs it. Watch cooperation rise, then watch deceit become
# the stable strategy.
#
#   julia --project=. experiments/the_dots_learn_to_lie.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "viz"))
using DotsSim
using Makie, GLMakie, Statistics, Random
include("../viz/theme.jl")

# --- knobs -------------------------------------------------------------
N_DOTS  = 200
N_FOOD  = 120
N_GENS  = 600
OUT_DIR = joinpath(@__DIR__, "evidence")
SEED = isempty(ARGS) ? 20240823 : parse(Int, first(ARGS))
# -----------------------------------------------------------------------

mkpath(OUT_DIR)
cfg = experiment_spec("society"; n_dots=N_DOTS, n_food=N_FOOD).config

println("running $N_GENS generations of society...")

# Behaviour mix over the WHOLE generation, from the accumulated event
# counters, reported as shares of all resolved social events. A dot can
# cooperate with one neighbour and rob another in the same generation,
# so raw "did it ever" fractions saturate at 1.0; shares stay honest.
# lie events are a subset of defect events, so honest robbery is
# defect minus lie.
function behaviour_mix(world)
    n = 0; E = 0; C = 0; DF = 0; L = 0
    sig = Float32[]; atk = Float32[]; cat = String[]
    for d in world.dots
        d.alive || continue
        n += 1
        E += d.coop_count + d.defect_count
        C += d.coop_count
        L += d.lie_count
        DF += d.defect_count - d.lie_count
        a = d.last_actions
        s, at = a[A_SIGNAL], a[A_ATTACK]
        islie = s > 0 && at > 0
        push!(sig, s); push!(atk, at)
        push!(cat, islie ? "liar" : at > 0 ? "defector" :
                   s > 0 ? "cooperator" : "neutral")
    end
    E = max(1, E)
    return (n=n, fcoop=C/E, fdef=DF/E, flie=L/E, sig=sig, atk=atk, cat=cat)
end

# Per-lineage strategy mix at the end of the final generation, from event
# counters (which dots actually cooperated / lied during that generation).
function lineage_mix(world)
    agg = Dict{Int, NamedTuple{(:n, :coop, :def, :lie), Tuple{Int,Int,Int,Int}}}()
    for d in world.dots
        d.alive || continue
        rec = get(agg, d.genome.lineage, (n=0, coop=0, def=0, lie=0))
        agg[d.genome.lineage] = (n=rec.n + 1,
                                 coop=rec.coop + (d.coop_count > 0 ? 1 : 0),
                                 def =rec.def  + (d.defect_count > 0 ? 1 : 0),
                                 lie =rec.lie  + (d.lie_count > 0 ? 1 : 0))
    end
    return agg
end

function run_m2(cfg, N_GENS; seed=SEED)
    world = create_world(seed, cfg; rng_type=Random.MersenneTwister)
    gens = Int[]; fcoop = Float32[]; fdef = Float32[]; flie = Float32[]
    bfit = Float32[]; afit = Float32[]
    first_lie_gen = 0
    final = nothing
    lin = nothing
    for g in 1:N_GENS
        for t in 1:cfg.max_ticks
            step_world!(world)
        end
        metrics = generation_metrics!(world)
        m = behaviour_mix(world)
        push!(gens, g)
        push!(fcoop, m.fcoop); push!(fdef, m.fdef); push!(flie, m.flie)
        push!(bfit, metrics.best_fitness); push!(afit, metrics.avg_fitness)
        if first_lie_gen == 0 && m.flie > m.fcoop
            first_lie_gen = g
        end
        # Capture the final snapshots BEFORE reproduction, otherwise the
        # "final generation" panels would sample newborns with zero actions.
        if g == N_GENS
            final = m
            lin = lineage_mix(world)
        end
        if g % 50 == 0
            println("gen $g  coop=$(round(m.fcoop, digits=2))  " *
                    "defect=$(round(m.fdef, digits=2))  lie=$(round(m.flie, digits=2))  " *
                    "best=$(round(world.best_fitness, digits=1))")
        end
        g < N_GENS && next_generation!(world)
    end
    return (gens=gens, fcoop=fcoop, fdef=fdef, flie=flie,
            bfit=bfit, afit=afit, first_lie_gen=first_lie_gen,
            final=final, lin=lin)
end

res = run_m2(cfg, N_GENS)
gens = res.gens; fcoop = res.fcoop; fdef = res.fdef; flie = res.flie
bfit = res.bfit; afit = res.afit; first_lie_gen = res.first_lie_gen
final = res.final; lin = res.lin

# --- figure ------------------------------------------------------------
set_theme!(; backgroundcolor=DOTS_BG,
           Axis=(; backgroundcolor=DOTS_AX_BG, xgridcolor=DOTS_BG, ygridcolor=DOTS_BG,
                  spinecolor=DOTS_INK, xtickcolor=DOTS_INK, ytickcolor=DOTS_INK,
                  xlabelcolor=DOTS_INK, ylabelcolor=DOTS_INK, titlecolor=DOTS_INK),
           textcolor=DOTS_INK)

fig = Figure(; size=(1100, 820), figure_padding=18)
ax1 = Axis(fig[1, 1]; title="behaviour mix over generations",
           xlabel="generation", ylabel="fraction of alive dots")
lines!(ax1, gens, fcoop; label="cooperators", color=DOTS_FOOD, linewidth=2.5)
lines!(ax1, gens, fdef;  label="defectors",  color=DOTS_TRAIT.aggression, linewidth=2.5)
lines!(ax1, gens, flie;  label="liars (friendly signal + attack)",
       color=DOTS_LAVA_CORE, linewidth=2.5)
if first_lie_gen > 0
    vlines!(ax1, first_lie_gen; color=DOTS_INK, linestyle=:dash, linewidth=1.5)
    text!(ax1, first_lie_gen + 8, 0.92; text="deceit overtakes cooperation",
          color=DOTS_INK, fontsize=11)
end
axislegend(ax1; position=:lt)

ax2 = Axis(fig[1, 2]; title="selection still works",
           xlabel="generation", ylabel="fitness")
lines!(ax2, gens, bfit; color=DOTS_TRAIT.speed, linewidth=2.5, label="best")
lines!(ax2, gens, afit; color=DOTS_INK, linewidth=1.5, label="avg")
axislegend(ax2; position=:rt)

# final snapshot: signal vs attack for every alive dot
ax3 = Axis(fig[2, 1]; title="final tick of generation $N_GENS: signal vs attack",
           xlabel="A_SIGNAL (friendly broadcast)", ylabel="A_ATTACK (defect)")
colmap = Dict("cooperator"=>DOTS_FOOD, "defector"=>DOTS_TRAIT.aggression,
              "liar"=>DOTS_LAVA_CORE, "neutral"=>DOTS_INK)
for c in ["neutral", "cooperator", "defector", "liar"]
    idx = findall(==(c), final.cat)
    isempty(idx) && continue
    scatter!(ax3, final.sig[idx], final.atk[idx];
             color=colmap[c], markersize=5, label=c, marker=:circle)
end
axislegend(ax3; position=:rb)

# lineage strategies: cooperation share vs lie share per bloodline
ax4 = Axis(fig[2, 2]; title="bloodlines at the end",
           xlabel="cooperation share", ylabel="lie share")
for (lin_id, r) in lin
    e = max(1, r.coop + r.def)
    x = r.coop / e
    y = r.lie  / e
    col = y > 0.5 ? DOTS_LAVA_CORE : (x > 0.5 ? DOTS_FOOD : DOTS_INK)
    scatter!(ax4, [x], [y]; color=col, markersize=6 + 4*sqrt(r.n),
             strokecolor=DOTS_BG, strokewidth=0.5)
end

label = first_lie_gen > 0 ? "deceit overtook cooperation at generation $first_lie_gen" :
                            "cooperation held (no sustained deceit)"
Label(fig[3, :]; text=label, color=DOTS_INK, fontsize=12, padding=(0, 0, 6, 0))

save(joinpath(OUT_DIR, "society.png"), fig)
println("  wrote evidence/society.png")
