# the_dots_discover_death.jl
# M3: they age, they die, their bodies remain. Then somebody realizes the
# bodies are food. Longevity is evolvable and has upkeep: a body built to
# last costs more to run every tick. Corpses hold leftover energy and rot.
# A_EAT near a corpse is scavenging. No new brain outputs; a corpse just
# broadcasts S_SIGNAL = -1, the universal smell of death.
#
#   julia --project=. experiments/the_dots_discover_death.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "viz"))
using DotsSim
using Makie, GLMakie, Statistics, Random
include("../viz/theme.jl")

# --- knobs -------------------------------------------------------------
N_DOTS  = 150
N_FOOD  = 45          # scarce enough that leftovers matter
N_GENS  = 600
OUT_DIR = joinpath(@__DIR__, "evidence")
SEED = isempty(ARGS) ? 31337 : parse(Int, first(ARGS))
# -----------------------------------------------------------------------

mkpath(OUT_DIR)
cfg = experiment_spec("death"; n_dots=N_DOTS, n_food=N_FOOD).config

println("running $N_GENS generations of mortality...")

function run_m3(cfg, N_GENS; seed=SEED)
    world = create_world(seed, cfg; rng_type=Random.MersenneTwister)
    gens = Int[]
    d_starve = Int[]; d_age = Int[]; d_violence = Int[]
    long_mean = Float32[]; long_best = Float32[]
    scavenge_events = Int[]; meals_total = Int[]
    final_ages = Float32[]; final_longevity = Float32[]
    first_feast_gen = 0
    for g in 1:N_GENS
        for t in 1:cfg.max_ticks
            step_world!(world)
        end
        # tally BEFORE reproduction: dead dots are still lying around
        s = a = v = 0
        scav = 0; meals = 0
        for d in world.dots
            d.alive || (d.cause == 1 ? (s += 1) : d.cause == 3 ? (a += 1) : (v += 1))
            scav += d.scavenged
            meals += d.food_eaten + d.scavenged
        end
        push!(gens, g); push!(d_starve, s); push!(d_age, a); push!(d_violence, v)
        push!(scavenge_events, scav); push!(meals_total, meals)
        lv = [d.genome.longevity for d in world.dots if d.alive]
        push!(long_mean, isempty(lv) ? Float32(0) : mean(lv))
        push!(long_best, isempty(lv) ? Float32(0) : maximum(lv))
        if first_feast_gen == 0 && scav > 0.05 * length(world.dots)
            first_feast_gen = g
        end
        if g == N_GENS
            append!(final_ages, Float32[d.age for d in world.dots if d.alive])
            append!(final_longevity, lv)
        end
        if g % 50 == 0
            println("gen $g  deaths starve/age=$s/$a  corpses eaten=$scav  " *
                    "longevity=$(round(mean(lv), digits=2))")
        end
        generation_metrics!(world)
        g < N_GENS && next_generation!(world)
    end
    return (gens=gens, d_starve=d_starve, d_age=d_age, d_violence=d_violence,
            long_mean=long_mean, long_best=long_best,
            scavenge_events=scavenge_events, meals_total=meals_total,
            final_ages=final_ages, final_longevity=final_longevity,
            first_feast_gen=first_feast_gen)
end

res = run_m3(cfg, N_GENS)
gens = res.gens
scav_share = [s / max(1, m) for (s, m) in zip(res.scavenge_events, res.meals_total)]

set_theme!(; backgroundcolor=DOTS_BG,
           Axis=(; backgroundcolor=DOTS_AX_BG, xgridcolor=DOTS_BG, ygridcolor=DOTS_BG,
                  spinecolor=DOTS_INK, xtickcolor=DOTS_INK, ytickcolor=DOTS_INK,
                  xlabelcolor=DOTS_INK, ylabelcolor=DOTS_INK, titlecolor=DOTS_INK),
           textcolor=DOTS_INK)

fig = Figure(; size=(1100, 820), figure_padding=18)

ax1 = Axis(fig[1, 1]; title="how the dots die",
           xlabel="generation", ylabel="deaths per generation")
lines!(ax1, gens, res.d_starve; color=DOTS_TRAIT.metabolism, linewidth=2.5, label="starvation")
lines!(ax1, gens, res.d_age; color=DOTS_INK, linewidth=2.5, label="old age")
lines!(ax1, gens, res.d_violence; color=DOTS_TRAIT.aggression, linewidth=2.5, label="violence")
axislegend(ax1; position=:rt)

ax2 = Axis(fig[1, 2]; title="evolved lifespan (the longevity gene)",
           xlabel="generation", ylabel="mean / best longevity trait")
lines!(ax2, gens, res.long_best; color=DOTS_TRAIT.vision, linewidth=1.5, label="best")
lines!(ax2, gens, res.long_mean; color=DOTS_TRAIT.speed, linewidth=2.5, label="mean")
hlines!(ax2, [1.0]; color=DOTS_INK, linestyle=:dash, linewidth=1)
text!(ax2, gens[end] * 0.6, 1.03; text="starting body", color=DOTS_INK, fontsize=11)
axislegend(ax2; position=:rt)

ax3 = Axis(fig[2, 1]; title="eating the dead",
           xlabel="generation", ylabel="corpses eaten per generation")
lines!(ax3, gens, res.scavenge_events; color=DOTS_FOOD, linewidth=2.5)
if res.first_feast_gen > 0
    vlines!(ax3, res.first_feast_gen; color=DOTS_INK, linestyle=:dash, linewidth=1.5)
    text!(ax3, res.first_feast_gen + 10, maximum(res.scavenge_events) * 0.9;
          text="somebody tried corpse", color=DOTS_INK, fontsize=11)
end

ax4 = Axis(fig[2, 2]; title="final generation: age distribution",
           xlabel="age at snapshot (ticks)", ylabel="dots")
hist!(ax4, res.final_ages; bins=30, color=(DOTS_TRAIT.vision, 0.7))
vlines!(ax4, [cfg.lifespan_base * mean(res.final_longevity)];
        color=DOTS_TRAIT.speed, linewidth=2, linestyle=:dash)

share_end = mean(scav_share[max(1, end - 49):end]) * 100
Label(fig[3, :];
      text=res.first_feast_gen > 0 ?
          "first feast on the dead near generation $(res.first_feast_gen); " *
          "scavenging ended as $(round(Int, share_end))% of all meals" :
          "the dead were left to rot (no scavenging niche emerged)",
      color=DOTS_INK, fontsize=12, padding=(0, 0, 6, 0))

save(joinpath(OUT_DIR, "death.png"), fig)
println("  wrote evidence/death.png")
