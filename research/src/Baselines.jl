module Baselines

using Statistics
using ..Research
using ..Scientific
using ..Dataset

export raw_baseline, handcrafted_baseline, pca_baseline, baseline_report

"""Train-only raw baseline: standardize transition features, then mean-pool per trajectory."""
function raw_baseline(source::AbstractString)
    f=feature_matrix(source); ids=f.ids; groups=Research._groups(Dict(:trajectory_id=>ids)); rows=sort(collect(values(groups)),by=first)
    X=[vec(mean(f.matrix[ix,:],dims=1)) for ix in rows]
    (ids=[ids[ix[1]] for ix in rows],matrix=reduce(vcat,X),columns=f.columns)
end

"""Handcrafted baseline from lifetime descriptors, intentionally difficult rather than decorative."""
function handcrafted_baseline(source::AbstractString)
    d=Research.descriptors(Research.read_transitions(source)); X=hcat([Float64[getfield(x,c) for x in d] for c in DESCRIPTOR_COLUMNS]...)
    (ids=getfield.(d,:trajectory_id),matrix=X,columns=DESCRIPTOR_COLUMNS)
end

function pca_baseline(x::AbstractMatrix; components=min(size(x)...))
    s=fit_standardizer(x); p=fit_pca(transform(s,x);components=components); (matrix=transform(p,transform(s,x)),standardizer=s,pca=p)
end

function baseline_report(source::AbstractString)
    raw=raw_baseline(source); hand=handcrafted_baseline(source); pca=pca_baseline(raw.matrix;components=min(16,size(raw.matrix)...))
    (n_trajectories=size(raw.matrix,1),raw_dimensions=size(raw.matrix,2),handcrafted_dimensions=size(hand.matrix,2),pca_dimensions=size(pca.matrix,2),handcrafted_columns=hand.columns)
end

end
