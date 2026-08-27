module Analysis

using Statistics
using LinearAlgebra
using ..Scientific
using ..Evaluation

export category, shortcut_score, lineage_distances, distance_report, aggregate

"""Frozen, secondary post-hoc bucket assignment. Continuous descriptors remain primary."""
function category(d; cooperation=.05, deception=.02, attack=.05)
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
