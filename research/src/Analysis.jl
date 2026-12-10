module Analysis

using Statistics
using LinearAlgebra
using Random
using ..Scientific
using ..Evaluation

export category, shortcut_score, shortcut_report, seed_bootstrap,
       lineage_distances, distance_report, aggregate

"""Frozen, secondary post-hoc bucket assignment. Continuous descriptors remain primary."""
function category(d; cooperation=.05, deception=.02, attack=.05)
    hasproperty(d, :ambiguous) && d.ambiguous && return :ambiguous
    d.deception_rate >= deception && return :deceptive
    d.attack_rate >= attack && return :aggressive
    d.cooperation_rate >= cooperation && return :cooperative
    :mixed
end

"""Nearest-centroid shortcut score for seed, generation, or lineage labels."""
function shortcut_score(x::AbstractMatrix, labels)
    y=collect(labels); classes=unique(y); length(classes)<2 && return (accuracy=NaN,classes=length(classes),status=:undefined)
    # Leave-one-out centroid classification avoids reporting training memorization.
    correct=0
    for i in axes(x,1)
        available=[j for j in axes(x,1) if j!=i]; centers=Dict{eltype(classes),Vector{Float64}}()
        for c in classes
            members=[j for j in available if y[j]==c]
            !isempty(members) && (centers[c]=vec(mean(x[members,:],dims=1)))
        end
        best=first(keys(centers)); best_distance=norm(x[i,:]-centers[best])
        for c in keys(centers)
            distance=norm(x[i,:]-centers[c]); distance < best_distance && (best=c; best_distance=distance)
        end
        correct += best==y[i]
    end
    (accuracy=correct/length(y),classes=length(classes),status=:ok)
end

"""Probe the nuisance variables that commonly make trajectory embeddings look useful."""
function shortcut_report(x::AbstractMatrix, rows)
    (
        seed=shortcut_score(x,getfield.(rows,:seed)),
        scenario_family=shortcut_score(x,getfield.(rows,:scenario_family)),
        generation=shortcut_score(x,getfield.(rows,:generation)),
        lineage=shortcut_score(x,[(r.seed,r.lineage) for r in rows]),
        trajectory_length=shortcut_score(x,round.(Int,getfield.(rows,:observed_steps))),
        mean_energy=shortcut_score(x,round.(Int,10 .* getfield.(rows,:mean_energy))),
        interaction_count=shortcut_score(x,round.(Int,getfield.(rows,:interaction_opportunities))),
        position_x=shortcut_score(x,round.(Int,getfield.(rows,:mean_position_x))),
        position_y=shortcut_score(x,round.(Int,getfield.(rows,:mean_position_y))),
    )
end

"""Percentile interval from a hierarchical bootstrap whose resampling unit is seed."""
function seed_bootstrap(rows, statistic; iterations=1000, seed=0, alpha=.05)
    iterations > 0 || error("iterations must be positive")
    groups=Dict{Any,Vector{Any}}()
    for row in rows
        push!(get!(groups,getproperty(row,:seed),Any[]),row)
    end
    keys_sorted=sort(collect(keys(groups))); isempty(keys_sorted) && error("cannot bootstrap no seeds")
    rng=MersenneTwister(seed); values=Float64[]
    for _ in 1:iterations
        sampled=reduce(vcat,(groups[rand(rng,keys_sorted)] for _ in eachindex(keys_sorted)))
        push!(values,Float64(statistic(sampled)))
    end
    sort!(values)
    lower=values[clamp(ceil(Int,(alpha/2)*iterations),1,iterations)]
    upper=values[clamp(ceil(Int,(1-alpha/2)*iterations),1,iterations)]
    (estimate=Float64(statistic(rows)),lower=lower,upper=upper,
     seeds=length(keys_sorted),iterations=iterations,alpha=alpha)
end

function lineage_distances(x, seeds, lineages)
    within=Float64[]; between=Float64[]
    for i in axes(x,1), j in i+1:size(x,1)
        d=norm(x[i,:]-x[j,:]); seeds[i]==seeds[j] && lineages[i]==lineages[j] ? push!(within,d) : push!(between,d)
    end
    (within_mean=isempty(within) ? NaN : mean(within), between_mean=isempty(between) ? NaN : mean(between), within_count=length(within), between_count=length(between))
end

function distance_report(embedding, behavior, baseline)
    b=behavioral_distance(behavior)
    (embedding_spearman=spearman(pairwise_distances(embedding),b),
     baseline_spearman=spearman(pairwise_distances(baseline),b),
     behavioral_pairs=length(b))
end

"""Stable aggregation schema for Julia-produced analysis reports."""
function aggregate(; dataset, probes=Dict(), retrieval=Dict(), diagnostics=Dict(), shortcuts=Dict(), notes=String[])
    (schema="dots-sim-julia-analysis-1", dataset=dataset, probes=probes,
     retrieval=retrieval, embedding_diagnostics=diagnostics, shortcuts=shortcuts,
     notes=notes)
end

end
