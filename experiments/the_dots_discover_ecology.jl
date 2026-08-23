# the_dots_discover_ecology.jl
# M1: run predation long enough to see strategy divergence. Track kills,
# food eaten, survival, predator fraction, and per-lineage diet. The goal is
# a real split: some bloodlines graze (cowards), some eat other dots
# (bastards), and both persist.
#
#   julia --project=. experiments/the_dots_discover_ecology.jl

using Pkg; Pkg.activate(joinpath(@__DIR__, ".."))
include("../src/DotsSim.jl"); using .DotsSim
using Random
using Makie, GLMakie, Statistics
include("../viz/theme.jl")

N_DOTS   = 200
N_FOOD   = 120
N_GENS   = 600
OUT_DIR  = joinpath(@__DIR__, "evidence")
mkpath(OUT_DIR)

# aggression starts at 0: nobody is born a killer, so carnivores must evolve.
# kill_reward is tuned below the graze reward (food gives +1 fitness) so that
# pure grazing is the safe dominant strategy, while a minority of lineages can
# still specialize as carnivores: they get energy from meat and persist as a
# riskier niche instead of everyone killing everyone (a deathmatch).
cfg = default_config(; n_dots=N_DOTS, n_food=N_FOOD, predation=true,
                     aggression_base=0.0, kill_reward=1.8, kill_energy=1.0,
                     attack_cost=0.01,
                     max_ticks=300)

rng = Xoshiro(12345)
world = create_world(rng, cfg)

kills_v   = Int[]
food_v    = Int[]
alive_v   = Int[]
pred_v    = Int[]          # alive dots that killed >=1 this generation

# per-lineage CUMULATIVE diet, indexed by generation, so a bloodline's trend
# shows past first-generation noise.
lin_kills = Dict{Int, Int}()
lin_food  = Dict{Int, Int}()
lin_meat  = Dict{Int, Vector{Float64}}()

for gen in 1:N_GENS
    for t in 1:cfg.max_ticks
        step_world!(world)
    end
    dots = world.dots
    push!(kills_v, sum(d.kills for d in dots))
    push!(food_v,  sum(d.food_eaten for d in dots))
    push!(alive_v, count(d -> d.alive, dots))
    push!(pred_v,  count(d -> d.alive && d.kills > 0, dots))

    for d in dots
        lid = d.genome.lineage
        lin_kills[lid] = get(lin_kills, lid, 0) + d.kills
        lin_food[lid]  = get(lin_food,  lid, 0) + d.food_eaten
    end
    for lid in keys(lin_kills)
        if !haskey(lin_meat, lid)
            lin_meat[lid] = zeros(Float64, N_GENS)   # indexed by generation
        end
        k = lin_kills[lid]; f = get(lin_food, lid, 0)
        lin_meat[lid][gen] = (k + f) == 0 ? 0.0 : k / (k + f)
    end
    next_generation!(world)
    if gen % 100 == 0
        println("gen $gen  kills=$(kills_v[end])  alive=$(alive_v[end])  predators=$(pred_v[end])")
    end
end

# ecology summary: did any bloodline go carnivorous, and how far?
diverge_gen, diverge_lin, diverge_txt, final_meat = let
    peak, peak_gen, peak_lin = 0.0, 0, 0
    first_gen, first_lin = 0, 0
    ended = false; ended_lin = 0
    finals = Float64[]
    for (lid, v) in lin_meat
        push!(finals, v[end])
        for g in 1:length(v)
            if v[g] > peak
                peak = v[g]; peak_gen = g; peak_lin = lid
            end
            if first_gen == 0 && v[g] > 0.5
                first_gen = g; first_lin = lid
            end
        end
        k = lin_kills[lid]; f = get(lin_food, lid, 0)
        if (k + f >= 20) && v[end] > 0.5
            ended = true; ended_lin = lid
        end
    end
    txt = if ended
        "bloodline $ended_lin stayed mostly carnivorous (peak meat $(round(peak, digits=2)))"
    elseif first_gen != 0
        "no bloodline stayed carnivorous, but bloodline $first_lin hit meat $(round(peak, digits=2)) at gen $peak_gen"
    else
        "no lineage became mostly carnivorous (peak meat fraction $(round(peak, digits=2)))"
    end
    first_gen, first_lin, txt, finals
end
println(diverge_txt)

# ---- figure ----
G = N_GENS
top = sort(collect(keys(lin_kills)), by=l -> -lin_kills[l])[1:min(12, length(lin_kills))]
fig = Figure(size=(1100, 820); backgroundcolor=DOTS_BG)
ax1 = Axis(fig[1,1]; title="kills & survivors per generation",
           backgroundcolor=DOTS_AX_BG, titlecolor=DOTS_INK,
           xgridcolor=RGBf(0.90,0.88,0.85), ygridcolor=RGBf(0.90,0.88,0.85))
lines!(ax1, 1:G, kills_v; label="kills", color=DOTS_TRAIT.aggression, linewidth=2)
lines!(ax1, 1:G, alive_v; label="alive", color=DOTS_TRAIT.vision, linewidth=2)
axislegend(ax1; framevisible=false)

ax2 = Axis(fig[1,2]; title="predator fraction (alive killers / alive)",
           backgroundcolor=DOTS_AX_BG, titlecolor=DOTS_INK,
           xgridcolor=RGBf(0.90,0.88,0.85), ygridcolor=RGBf(0.90,0.88,0.85))
pred_frac = [alive_v[i] > 0 ? pred_v[i]/alive_v[i] : 0.0 for i in 1:G]
lines!(ax2, 1:G, pred_frac; color=DOTS_TRAIT.speed, linewidth=2)

ax3 = Axis(fig[2,1]; title="cumulative meat fraction by lineage",
           backgroundcolor=DOTS_AX_BG, titlecolor=DOTS_INK,
           xgridcolor=RGBf(0.90,0.88,0.85), ygridcolor=RGBf(0.90,0.88,0.85))
for lid in top
    v = lin_meat[lid]
    lines!(ax3, 1:length(v), v; linewidth=1.5, color=DOTS_TRAIT.vision, alpha=0.8)
end
if diverge_gen != 0
    vlines!(ax3, diverge_gen; color=DOTS_TRAIT.aggression, linewidth=2,
            linestyle=:dash)
end

ax4 = Axis(fig[2,2]; title="final-generation diet (0=grazer, 1=carnivore)",
           backgroundcolor=DOTS_AX_BG, titlecolor=DOTS_INK,
           xgridcolor=RGBf(0.90,0.88,0.85), ygridcolor=RGBf(0.90,0.88,0.85))
hist!(ax4, final_meat; bins=20, color=DOTS_TRAIT.aggression)

Label(fig[3,1:2], "M1 ecology — " * diverge_txt; tellwidth=false,
       color=DOTS_INK, fontsize=14, halign=:left)

save(joinpath(OUT_DIR, "ecology.png"), fig)
println("  wrote evidence/ecology.png")
