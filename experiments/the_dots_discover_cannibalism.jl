# the_dots_discover_cannibalism.jl
# M3.5: predation + death turned on at once. When a killer's victim dies it
# leaves a corpse that carries body mass, and eating near a corpse is
# scavenging. So a predator that lands a kill can eat its own kill: it has
# learned to farm its food supply. This is cannibalism, and it is now a
# renewable resource.
#
#   julia --project=. experiments/the_dots_discover_cannibalism.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
include("../src/DotsSim.jl")
using .DotsSim
using Makie, GLMakie, Statistics, Random
include("../viz/theme.jl")

# --- knobs -------------------------------------------------------------
N_DOTS  = 200
N_FOOD  = 120
N_GENS  = 600
OUT_DIR = joinpath(@__DIR__, "evidence")
# -----------------------------------------------------------------------

mkpath(OUT_DIR)
cfg = default_config(; n_dots=N_DOTS, n_food=N_FOOD,
                     death=true, predation=true,
                     aggression_base=0.0, lifespan_base=300, max_ticks=300,
                     kill_reward=1.8, kill_energy=1.5, attack_cost=0.001)

println("running $N_GENS generations of cannibalism...")

function run_m35(cfg, N_GENS)
    world = create_world(Random.MersenneTwister(70707), cfg)
    gens = Int[]
    kills = Int[]; corpses_eaten = Int[]
    agg_mean = Float32[]; agg_best = Float32[]
    meat_energy = Float32[]; plant_energy = Float32[]
    final_agi = Float32[]; final_carn = Float32[]   # carn = scavenged / (scavenged+food)
    first_farm_gen = 0
    for g in 1:N_GENS
        for t in 1:cfg.max_ticks
            step_world!(world)
        end
        k = 0; ce = 0; me = 0f0; pe = 0f0
        for d in world.dots
            d.alive || continue
            k += d.kills
            ce += d.scavenged
            me += d.scavenged * cfg.corpse_body
            pe += d.food_eaten * cfg.food_energy
        end
        push!(gens, g); push!(kills, k); push!(corpses_eaten, ce)
        push!(meat_energy, me); push!(plant_energy, pe)
        agi = [d.genome.aggression for d in world.dots if d.alive]
        push!(agg_mean, isempty(agi) ? Float32(0) : mean(agi))
        push!(agg_best, isempty(agi) ? Float32(0) : maximum(agi))
        if first_farm_gen == 0 && ce > 0.05 * length(world.dots)
            first_farm_gen = g
        end
        if g == N_GENS
            for d in world.dots
                d.alive || continue
                push!(final_agi, d.genome.aggression)
                tot = d.scavenged + d.food_eaten
                push!(final_carn, tot == 0 ? 0f0 : d.scavenged / tot)
            end
        end
        if g % 50 == 0
            println("gen $g  kills=$k  corpses eaten=$ce  " *
                    "aggression=$(round(mean(agi), digits=2))  " *
                    "meat share=$(round(100*me/max(1,me+pe), digits=0))%")
        end
        next_generation!(world)
    end
    return (gens=gens, kills=kills, corpses_eaten=corpses_eaten,
            agg_mean=agg_mean, agg_best=agg_best,
            meat_energy=meat_energy, plant_energy=plant_energy,
            final_agi=final_agi, final_carn=final_carn,
            first_farm_gen=first_farm_gen)
end

res = run_m35(cfg, N_GENS)
gens = res.gens
meat_share = [m / max(1, m + p) for (m, p) in zip(res.meat_energy, res.plant_energy)]

set_theme!(; backgroundcolor=DOTS_BG,
           Axis=(; backgroundcolor=DOTS_AX_BG, xgridcolor=DOTS_BG, ygridcolor=DOTS_BG,
                  spinecolor=DOTS_INK, xtickcolor=DOTS_INK, ytickcolor=DOTS_INK,
                  xlabelcolor=DOTS_INK, ylabelcolor=DOTS_INK, titlecolor=DOTS_INK),
           textcolor=DOTS_INK)

fig = Figure(; size=(1100, 820), figure_padding=18)

ax1 = Axis(fig[1, 1]; title="the kill-feed-eat loop",
           xlabel="generation", ylabel="per generation")
lines!(ax1, gens, res.kills; color=DOTS_TRAIT.aggression, linewidth=2.5, label="kills")
lines!(ax1, gens, res.corpses_eaten; color=DOTS_FOOD, linewidth=2.5, label="corpses eaten")
axislegend(ax1; position=:rt)

ax2 = Axis(fig[1, 2]; title="evolved aggression (the predator gene)",
           xlabel="generation", ylabel="mean / best aggression")
lines!(ax2, gens, res.agg_best; color=DOTS_TRAIT.vision, linewidth=1.5, label="best")
lines!(ax2, gens, res.agg_mean; color=DOTS_TRAIT.aggression, linewidth=2.5, label="mean")
axislegend(ax2; position=:rt)

ax3 = Axis(fig[2, 1]; title="who eats meat vs who eats plants",
           xlabel="aggression trait", ylabel="share of meals from corpses")
scatter!(ax3, res.final_agi, res.final_carn;
         color=DOTS_LAVA_CORE, markersize=6, strokecolor=DOTS_BG, strokewidth=0.5)
ylims!(ax3, 0, 1)

ax4 = Axis(fig[2, 2]; title="how much of the ecology runs on cannibalism",
           xlabel="generation", ylabel="meat share of all energy eaten (%)")
lines!(ax4, gens, 100 .* meat_share; color=DOTS_TRAIT.aggression, linewidth=2.5)
if res.first_farm_gen > 0
    vlines!(ax4, res.first_farm_gen; color=DOTS_INK, linestyle=:dash, linewidth=1.5)
    text!(ax4, res.first_farm_gen + 10, 90; text="they started farming",
          color=DOTS_INK, fontsize=11)
end

share_end = mean(meat_share[max(1, end - 49):end]) * 100
Label(fig[3, :];
      text=res.first_farm_gen > 0 ?
          "first farm near generation $(res.first_farm_gen); " *
          "by the end $(round(Int, share_end))% of all energy came from corpses" :
          "kills happened but the dead were left to rot",
      color=DOTS_INK, fontsize=12, padding=(0, 0, 6, 0))

save(joinpath(OUT_DIR, "cannibalism.png"), fig)
println("  wrote evidence/cannibalism.png")
