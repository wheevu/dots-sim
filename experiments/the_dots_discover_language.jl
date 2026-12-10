# M4: a two-state Lewis signaling game with seed-level evidence.
#
# Each speaker privately observes SAFE or NEEDS_HELP through its own energy
# sensor. A listener receives that speaker's scalar broadcast and bearing.
# Both earn fitness only when the listener's reaction matches the hidden state.
# The final decoder trains on separate evolutionary seeds and tests once on a
# held-out seed. Per-tick rows are not treated as independent samples.

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "viz"))
using DotsSim
using Makie, GLMakie, Statistics, Random, TOML
include("../viz/theme.jl")

const N_DOTS = 300
const N_GENS = 900
const SEEDS = [987654321, 987654322, 987654323]
const OUT_DIR = joinpath(@__DIR__, "evidence")
mkpath(OUT_DIR)

const SPEC = experiment_spec("language"; n_dots=N_DOTS)
const CFG = SPEC.config
const STATE_NAMES = Dict(1 => "safe", 2 => "needs help")

function bootstrap_ci(values; iterations=2_000, seed=445)
    isempty(values) && return (lower=NaN, upper=NaN)
    rng = Xoshiro(seed)
    estimates = Float64[]
    for _ in 1:iterations
        push!(estimates, mean(values[rand(rng, eachindex(values), length(values))]))
    end
    sort!(estimates)
    return (lower=estimates[max(1, ceil(Int, 0.025 * iterations))],
            upper=estimates[min(iterations, ceil(Int, 0.975 * iterations))])
end

function mutual_information(states, bins; n_states=2, n_bins=8)
    isempty(states) && return 0.0
    joint = zeros(Float64, n_states, n_bins)
    for (state, bin) in zip(states, bins)
        joint[state, bin] += 1
    end
    joint ./= sum(joint)
    rows = sum(joint; dims=2)
    columns = sum(joint; dims=1)
    value = 0.0
    for state in 1:n_states, bin in 1:n_bins
        p = joint[state, bin]
        p > 0 && (value += p * log2(p / (rows[state] * columns[bin])))
    end
    return value
end

signal_bin(value, count) = clamp(floor(Int, (clamp(value, -1, 1) + 1) * count / 2) + 1, 1, count)

function fit_threshold(signals, states)
    safe = signals[states .== 1]
    help = signals[states .== 2]
    threshold = (mean(safe) + mean(help)) / 2
    safe_high = mean(safe) >= mean(help)
    return (threshold=threshold, safe_high=safe_high)
end

function decode(model, signal)
    high = signal >= model.threshold
    return high == model.safe_high ? 1 : 2
end

accuracy(model, signals, states) =
    mean(decode(model, signal) == state for (signal, state) in zip(signals, states))

function roc_auc(signals, states)
    positives = signals[states .== 1]
    negatives = signals[states .== 2]
    (isempty(positives) || isempty(negatives)) && return NaN
    wins = sum(p > n ? 1.0 : p == n ? 0.5 : 0.0 for p in positives for n in negatives)
    raw = wins / (length(positives) * length(negatives))
    return max(raw, 1 - raw) # polarity-equivalent codes count as the same code
end

function standardized_effect(signals, states)
    left = signals[states .== 1]
    right = signals[states .== 2]
    pooled = sqrt((var(left) + var(right)) / 2)
    return pooled == 0 ? 0.0 : abs(mean(left) - mean(right)) / pooled
end

function run_seed(seed)
    world = create_world(seed, CFG)
    safe_mean = Float32[]
    help_mean = Float32[]
    communication = Float32[]
    for generation in 1:N_GENS
        for _ in 1:CFG.max_ticks
            step_world!(world)
        end
        by_state = Dict(state => Float32[] for state in 1:2)
        for dot in world.dots
            dot.alive || continue
            push!(by_state[lang_context(dot, CFG)], dot.signal)
        end
        push!(safe_mean, isempty(by_state[1]) ? 0 : mean(by_state[1]))
        push!(help_mean, isempty(by_state[2]) ? 0 : mean(by_state[2]))
        push!(communication, sum(dot.comm_send for dot in world.dots) / length(world.dots))
        generation_metrics!(world)
        generation < N_GENS && next_generation!(world)
    end
    states = Int[]
    signals = Float32[]
    birth_ids = Int64[]
    for dot in world.dots
        dot.alive || continue
        state = lang_context(dot, CFG)
        state in (1, 2) || continue
        push!(states, state)
        push!(signals, dot.signal)
        push!(birth_ids, dot.birth_id)
    end
    return (; seed, safe_mean, help_mean, communication, states, signals, birth_ids)
end

println("running M4 protocol $(SPEC.protocol_version) across $(length(SEEDS)) seeds")
runs = [run_seed(seed) for seed in SEEDS]
train_signals = vcat((run.signals for run in runs[1:end-1])...)
train_states = vcat((run.states for run in runs[1:end-1])...)
test_signals = runs[end].signals
test_states = runs[end].states
model = fit_threshold(train_signals, train_states)
held_out_accuracy = accuracy(model, test_signals, test_states)
chance_accuracy = max(count(==(1), test_states), count(==(2), test_states)) / length(test_states)

seed_accuracy = Float64[]
for run in runs
    order = sortperm(run.birth_ids)
    split = max(2, floor(Int, 0.7 * length(order)))
    train = order[1:split]
    test = order[(split + 1):end]
    push!(seed_accuracy, accuracy(fit_threshold(run.signals[train], run.states[train]),
                                  run.signals[test], run.states[test]))
end

mi_by_bins = Dict(count => Float64[] for count in (4, 8, 16))
for run in runs, count in keys(mi_by_bins)
    push!(mi_by_bins[count], mutual_information(
        run.states, [signal_bin(signal, count) for signal in run.signals]; n_bins=count,
    ))
end

permutation_rng = Xoshiro(444)
permutation_null = Float64[]
for _ in 1:200
    labels = shuffle(permutation_rng, copy(test_states))
    push!(permutation_null, mutual_information(
        labels, [signal_bin(signal, 8) for signal in test_signals],
    ))
end
held_out_mi = mutual_information(
    test_states, [signal_bin(signal, 8) for signal in test_signals],
)
auc = roc_auc(test_signals, test_states)
effect = standardized_effect(test_signals, test_states)

println("held-out seed $(SEEDS[end]): accuracy=$(round(held_out_accuracy, digits=3)), " *
        "chance=$(round(chance_accuracy, digits=3)), MI=$(round(held_out_mi, digits=3)) bits")
println("label-permutation MI null: mean=$(round(mean(permutation_null), digits=3)), " *
        "95%=$(round(quantile(permutation_null, 0.95), digits=3))")
println("polarity-equivalent ROC-AUC=$(round(auc, digits=3)), effect size=$(round(effect, digits=3))")

generations = 1:N_GENS
safe_matrix = reduce(hcat, [run.safe_mean for run in runs])
help_matrix = reduce(hcat, [run.help_mean for run in runs])
communication_matrix = reduce(hcat, [run.communication for run in runs])

set_theme!(; backgroundcolor=DOTS_BG,
           Axis=(; backgroundcolor=DOTS_AX_BG, xgridcolor=DOTS_BG, ygridcolor=DOTS_BG,
                  spinecolor=DOTS_INK, xtickcolor=DOTS_INK, ytickcolor=DOTS_INK,
                  xlabelcolor=DOTS_INK, ylabelcolor=DOTS_INK, titlecolor=DOTS_INK),
           textcolor=DOTS_INK)
fig = Figure(; size=(1100, 820), figure_padding=18)

ax1 = Axis(fig[1, 1]; title="two-state broadcasts across seeds",
           xlabel="generation", ylabel="mean broadcast")
band!(ax1, generations, vec(minimum(safe_matrix; dims=2)), vec(maximum(safe_matrix; dims=2));
      color=(DOTS_FOOD, 0.15))
band!(ax1, generations, vec(minimum(help_matrix; dims=2)), vec(maximum(help_matrix; dims=2));
      color=(DOTS_TRAIT.aggression, 0.15))
lines!(ax1, generations, vec(mean(safe_matrix; dims=2)); color=DOTS_FOOD,
       linewidth=2.5, label="safe")
lines!(ax1, generations, vec(mean(help_matrix; dims=2)); color=DOTS_TRAIT.aggression,
       linewidth=2.5, label="needs help")
axislegend(ax1; position=:rb)

ax2 = Axis(fig[1, 2]; title="communication reward volume",
           xlabel="generation", ylabel="communications per dot")
for column in eachcol(communication_matrix)
    lines!(ax2, generations, column; color=(DOTS_TRAIT.vision, 0.25), linewidth=1)
end
lines!(ax2, generations, vec(mean(communication_matrix; dims=2));
       color=DOTS_TRAIT.vision, linewidth=2.5)

ax3 = Axis(fig[2, 1]; title="held-out seed vocabulary",
           xlabel="broadcast", ylabel="hidden state",
           yticks=(1:2, [STATE_NAMES[1], STATE_NAMES[2]]))
for state in 1:2
    values = test_signals[test_states .== state]
    scatter!(ax3, values, fill(state, length(values));
             color=state == 1 ? DOTS_FOOD : DOTS_TRAIT.aggression,
             markersize=6, strokewidth=0)
end
vlines!(ax3, [model.threshold]; color=DOTS_INK, linestyle=:dash)

ax4 = Axis(fig[2, 2]; title="decoder and information checks",
           xlabel="metric", ylabel="value", xticks=(1:5, ["accuracy", "chance", "AUC", "MI", "null MI"]))
barplot!(ax4, 1:5, [held_out_accuracy, chance_accuracy, auc, held_out_mi,
                     quantile(permutation_null, 0.95)];
         color=[DOTS_FOOD, DOTS_INK, DOTS_TRAIT.vision, DOTS_TRAIT.speed, DOTS_LAVA_CORE])

successes = count(>(chance_accuracy), seed_accuracy)
accuracy_ci = bootstrap_ci(seed_accuracy)
mi_ci = Dict(string(count) => bootstrap_ci(values) for (count, values) in mi_by_bins)
summary = Dict(
    "protocol_id" => SPEC.protocol_version,
    "experiment_spec_hash" => spec_hash(SPEC),
    "rng_type" => "Xoshiro",
    "seeds" => SEEDS,
    "held_out_seed" => SEEDS[end],
    "held_out_accuracy" => held_out_accuracy,
    "chance_accuracy" => chance_accuracy,
    "seed_accuracy" => seed_accuracy,
    "seed_accuracy_ci95" => Dict("lower" => accuracy_ci.lower, "upper" => accuracy_ci.upper),
    "mutual_information_bits" => Dict(string(k) => v for (k, v) in mi_by_bins),
    "mutual_information_ci95" => Dict(
        k => Dict("lower" => v.lower, "upper" => v.upper) for (k, v) in mi_ci
    ),
    "held_out_mutual_information_bits" => held_out_mi,
    "permutation_null_mean_bits" => mean(permutation_null),
    "permutation_null_95th_bits" => quantile(permutation_null, 0.95),
    "polarity_equivalent_roc_auc" => auc,
    "standardized_effect" => effect,
)
open(joinpath(OUT_DIR, "language_summary.toml"), "w") do io
    TOML.print(io, summary)
end
Label(fig[3, :];
      text="held-out seed accuracy $(round(100 * held_out_accuracy, digits=1))% " *
           "against $(round(100 * chance_accuracy, digits=1))% chance; " *
           "$successes/$(length(SEEDS)) within-seed held-out decoders beat chance; " *
           "seed bootstrap 95% CI $(round(accuracy_ci.lower, digits=3))-$(round(accuracy_ci.upper, digits=3))",
      color=DOTS_INK, fontsize=12, padding=(0, 0, 6, 0))

save(joinpath(OUT_DIR, "language.png"), fig)
println("wrote evidence/language.png with spec $(spec_hash(SPEC))")
