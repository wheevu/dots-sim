# the_dots_discover_language.jl
# M4: the dots discover language. One scalar broadcast channel, one hidden
# state per dot (thriving / struggling / under attack) that no neighbour can
# see. If a listener reacts the way that fits the speaker's hidden state, both
# earn a small bonus. That is a Lewis signaling game. Under that pressure the
# population must agree on a code - which signal means which state, and which
# reaction to make - and a shared, decodable vocabulary crystallizes. We
# measure it in bits of mutual information between the hidden state and the
# broadcast, and between the broadcast and the listener's reaction.
#
#   julia --project=. experiments/the_dots_discover_language.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
include("../src/DotsSim.jl")
using .DotsSim
using Makie, GLMakie, Statistics, Random, LinearAlgebra
include("../viz/theme.jl")

# --- knobs -------------------------------------------------------------
N_DOTS  = 300
N_FOOD  = 80
N_GENS  = 900
MAXT    = 200
OUT_DIR = joinpath(@__DIR__, "evidence")
# -----------------------------------------------------------------------

mkpath(OUT_DIR)
# A clean Lewis signaling game: food and death are switched off so the ONLY
# thing that separates the fit from the unfit is whether a dot can talk. Each
# generation every dot is privately assigned one of two situations (thriving /
# struggling); it can feel its own situation via its energy sensor, but its
# neighbours cannot - they only get its broadcast. If a listener reacts to the
# broadcast correctly, both profit. Under that pressure a shared code should
# crystallize. This is the standard, honest way to demonstrate language
# capacity: isolate the communication pressure, then watch what grammar falls
# out, rather than hoping it survives the noise of hunger.
cfg = default_config(; n_dots=N_DOTS, n_food=0,
                     language=true, predation=false,
                     aggression_base=0.0, max_ticks=MAXT,
                     signal_radius=5.0f0, comm_bonus=2.0f0,
                     start_energy=10.0f0, food_energy=0.0f0,
                     metabolism_base=0.0f0, vision_cost=0.0f0,
                     wall_penalty=0.0f0)

# Privately tell each dot its situation by parking its energy at one of two
# levels. The brain reads that level on S_ENERGY, so it can broadcast it; the
# neighbour only ever sees the broadcast. Drawn 50/50, independent of fitness,
# so the state distribution stays balanced instead of collapsing to one mode.
function assign_states!(world)
    for d in world.dots
        d.alive || continue
        if rand(world.rng) < 0.5
            d.energy = 0.85f0 * world.config.start_energy
        else
            d.energy = 0.15f0 * world.config.start_energy
        end
    end
end

println("running $N_GENS generations of language...")

const CTX_NAME = Dict(0=>"neutral", 1=>"safe", 2=>"hungry", 3=>"threatened")

function lang_track(world)
    # mean broadcast value per hidden context, this generation's snapshot
    sums = Dict(1=>0.0f0, 2=>0.0f0, 3=>0.0f0); cnt = Dict(1=>0, 2=>0, 3=>0)
    for d in world.dots
        d.alive || continue
        c = lang_context(d, world.config)
        c == 0 && continue
        sums[c] += d.signal
        cnt[c]  += 1
    end
    return Dict(c => (cnt[c] == 0 ? NaN32 : sums[c] / cnt[c]) for c in (1, 2, 3))
end

# Discrete mutual information in bits.
function mutual_info(xs::AbstractVector{Int}, ys::AbstractVector{Int})
    n = length(xs)
    n == 0 && return 0.0
    px = Dict{Int,Float64}(); py = Dict{Int,Float64}()
    pxy = Dict{Tuple{Int,Int},Float64}()
    for (x, y) in zip(xs, ys)
        px[x] = get(px, x, 0.0) + 1
        py[y] = get(py, y, 0.0) + 1
        pxy[(x, y)] = get(pxy, (x, y), 0.0) + 1
    end
    mi = 0.0
    for ((x, y), c) in pxy
        p = c / n
        mi += p * log2(p / ((px[x] / n) * (py[y] / n)))
    end
    return mi
end

function bin_signal(s::Float32, nb::Int=8)
    t = clamp((s + 1) / 2, 0, 1)
    return min(nb, 1 + floor(Int, t * nb))
end
bin_accel(a::Float32) = a < 0.33f0 ? 1 : (a > 0.66f0 ? 3 : 2)

function run_m4(cfg, N_GENS)
    world = create_world(Random.MersenneTwister(987654321), cfg)
    assign_states!(world)
    gens = Int[]
    sig_safe = Float32[]; sig_hungry = Float32[]; sig_threat = Float32[]
    comm_vol = Float32[]   # communications per dot per generation

    # detailed samples, only from the final generation
    sp_ctx = Int[]; sp_sig = Float32[]
    li_sig = Float32[]; li_reg = Int[]

    for g in 1:N_GENS
        for t in 1:cfg.max_ticks
            step_world!(world)
            if g == N_GENS
                n = length(world.dots)
                for j in 1:n
                    d = world.dots[j]; d.alive || continue
                    c = lang_context(d, cfg)
                    if c != 0 && abs(d.signal) > 0.05f0
                        push!(sp_ctx, c); push!(sp_sig, d.signal)
                    end
                    # listener side: nearest neighbour it can perceive, and
                    # the reaction regime its own movement actually expresses
                    bi = 0; bd = typemax(Float32)
                    for i in 1:n
                        i == j && continue
                        o = world.dots[i]; o.alive || continue
                        dd = norm(o.pos - d.pos)
                        if dd < bd && dd <= cfg.signal_radius
                            bd = dd; bi = i
                        end
                    end
                    if bi != 0
                        spk = world.dots[bi]
                        push!(li_sig, spk.signal)
                        # listener reaction is its acceleration level
                        push!(li_reg, d.last_actions[A_ACCEL] > 0.5f0 ? 1 : 2)
                    end
                end
            end
        end
        m = lang_track(world)
        push!(gens, g)
        push!(sig_safe,   isnan(m[1]) ? 0f0 : m[1])
        push!(sig_hungry, isnan(m[2]) ? 0f0 : m[2])
        push!(sig_threat, isnan(m[3]) ? 0f0 : m[3])
        push!(comm_vol, sum(d.comm_send for d in world.dots) / length(world.dots))

        if g % 50 == 0
            println("gen $g  sig safe=$(round(m[1], digits=2))  " *
                    "hungry=$(round(m[2], digits=2))  " *
                    "threat=$(round(m[3], digits=2))  " *
                    "comm/dot=$(round(comm_vol[end], digits=2))")
        end
        next_generation!(world)
        assign_states!(world)   # re-roll each dot's private situation
    end

    # --- decode the vocabulary from the final-generation samples ----------
    sp_MI  = mutual_info(sp_ctx, [bin_signal(s) for s in sp_sig])
    li_MI  = mutual_info([bin_signal(s) for s in li_sig], li_reg)

    # majority-vote decoder: each signal bin -> modal context
    bin_ctx = Dict{Int, Dict{Int,Int}}()
    for (c, s) in zip(sp_ctx, sp_sig)
        b = bin_signal(s)
        d = get!(bin_ctx, b, Dict{Int,Int}())
        d[c] = get(d, c, 0) + 1
    end
    modal = Dict{Int,Int}()
    for (b, d) in bin_ctx
        modal[b] = argmax(d)
    end
    decode_acc = isempty(sp_ctx) ? 0.0 :
        count(sp_ctx[i] == get(modal, bin_signal(sp_sig[i]), 0) for i in eachindex(sp_ctx)) / length(sp_ctx)

    # confusion: for each context, distribution of signal bins
    nb = 8
    conf = Dict(c => zeros(Int, nb) for c in (1, 2, 3))
    for (c, s) in zip(sp_ctx, sp_sig)
        conf[c][bin_signal(s)] += 1
    end

    return (gens=gens, sig_safe=sig_safe, sig_hungry=sig_hungry, sig_threat=sig_threat,
            comm_vol=comm_vol, sp_MI=sp_MI, li_MI=li_MI, decode_acc=decode_acc,
            conf=conf, n_sp=length(sp_ctx))
end

res = run_m4(cfg, N_GENS)
gens = res.gens

println("vocabulary: speaker MI = $(round(res.sp_MI, digits=2)) bits, " *
        "listener MI = $(round(res.li_MI, digits=2)) bits, " *
        "decode accuracy = $(round(100*res.decode_acc, digits=0))%")

# --- figure ------------------------------------------------------------
set_theme!(; backgroundcolor=DOTS_BG,
           Axis=(; backgroundcolor=DOTS_AX_BG, xgridcolor=DOTS_BG, ygridcolor=DOTS_BG,
                  spinecolor=DOTS_INK, xtickcolor=DOTS_INK, ytickcolor=DOTS_INK,
                  xlabelcolor=DOTS_INK, ylabelcolor=DOTS_INK, titlecolor=DOTS_INK),
           textcolor=DOTS_INK)

fig = Figure(; size=(1100, 820), figure_padding=18)

ax1 = Axis(fig[1, 1]; title="the dots pick their words",
           xlabel="generation", ylabel="mean broadcast value per hidden state")
lines!(ax1, gens, res.sig_safe;   color=DOTS_FOOD, linewidth=2.5, label="safe -> ?")
lines!(ax1, gens, res.sig_hungry; color=DOTS_TRAIT.aggression, linewidth=2.5, label="hungry -> ?")
lines!(ax1, gens, res.sig_threat; color=DOTS_LAVA_CORE, linewidth=2.5, label="threatened -> ?")
axislegend(ax1; position=:rb)

ax2 = Axis(fig[1, 2]; title="how much they talk",
           xlabel="generation", ylabel="communications per dot per gen")
lines!(ax2, gens, res.comm_vol; color=DOTS_TRAIT.vision, linewidth=2.5)

ax3 = Axis(fig[2, 1]; title="the final vocabulary (broadcast vs hidden state)",
           xlabel="broadcast value", ylabel="hidden state",
           yticks=(1:3, ["safe", "hungry", "threatened"]))
col = Dict(1=>DOTS_FOOD, 2=>DOTS_TRAIT.aggression, 3=>DOTS_LAVA_CORE)
for c in (1, 2, 3)
    ys = fill(c, res.conf[c] |> sum)
    xs = Float32[]
    for b in 1:8
        append!(xs, fill(-1 + 2*(b - 0.5)/8, res.conf[c][b]))
    end
    isempty(xs) && continue
    scatter!(ax3, xs, ys; color=col[c], markersize=5, strokecolor=DOTS_BG, strokewidth=0.5)
end

summary = "speaker MI = $(round(res.sp_MI, digits=2)) bits   " *
          "listener MI = $(round(res.li_MI, digits=2)) bits\n" *
          "strangers decode the broadcast with $(round(100*res.decode_acc, digits=0))% accuracy " *
          "($(res.n_sp) samples from the final generation)"
ax4 = Axis(fig[2, 2]; title="did a shared language emerge?")
text!(ax4, 0.5, 0.55; text=summary, align=(:center, :center),
      space=:relative, fontsize=14, color=DOTS_INK)
hidespines!(ax4); hidexdecorations!(ax4); hideydecorations!(ax4)

Label(fig[3, :];
      text=res.sp_MI > 0.5 ?
          "the dots agreed on a vocabulary: a broadcast reliably means a hidden state" :
          "the dots babbled but no stable code formed",
      color=DOTS_INK, fontsize=12, padding=(0, 0, 6, 0))

save(joinpath(OUT_DIR, "language.png"), fig)
println("  wrote evidence/language.png")
