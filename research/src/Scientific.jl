module Scientific

export Standardizer, PCAResult, fit_standardizer, transform, fit_pca,
       r2, mae, spearman, linear_regression, embedding_diagnostics,
       pairwise_distances, behavioral_distance, retrieve, representation_report

using LinearAlgebra
using Statistics
using Arrow

const DESCRIPTOR_COLUMNS = [
    :cooperation_rate, :defection_rate, :deception_rate, :attack_rate,
    :signal_rate, :survival_duration, :energy_efficiency,
    :interaction_frequency, :movement_efficiency,
]

struct Standardizer
    mean::Vector{Float64}
    scale::Vector{Float64}
end

function fit_standardizer(x::AbstractMatrix)
    μ = vec(mean(Float64.(x), dims=1))
    σ = vec(std(Float64.(x), dims=1; corrected=false))
    σ[σ .< eps(Float64)] .= 1.0
    Standardizer(μ, σ)
end

transform(s::Standardizer, x::AbstractMatrix) = (Float64.(x) .- s.mean') ./ s.scale'

struct PCAResult
    components::Matrix{Float64}
    mean::Vector{Float64}
    singular_values::Vector{Float64}
end

"""Fit PCA with SVD. The caller must fit it on training rows only."""
function fit_pca(x::AbstractMatrix; components::Int=min(size(x)...))
    μ=vec(mean(Float64.(x),dims=1)); centered=Float64.(x).-μ'
    f=svd(centered; full=false); k=min(components,length(f.S))
    PCAResult(f.Vt[1:k,:],μ,f.S[1:k])
end

transform(p::PCAResult,x::AbstractMatrix)= (Float64.(x).-p.mean')*p.components'

function r2(y, pred)
    yy=Float64.(y); pp=Float64.(pred); length(yy)==length(pp) || error("r2 length mismatch")
    den=sum((yy.-mean(yy)).^2); den==0 && return NaN
    1-sum((yy.-pp).^2)/den
end
mae(y,pred)=mean(abs.(Float64.(y).-Float64.(pred)))

function _ranks(x)
    o=sortperm(x); r=zeros(Float64,length(x)); r[o]=1:length(x); r
end
function spearman(x,y)
    length(x)==length(y) || error("spearman length mismatch")
    length(x)<2 && return NaN
    cor(_ranks(Float64.(x)),_ranks(Float64.(y)))
end

"""Ordinary or ridge least-squares regression; no labels enter feature fitting."""
function linear_regression(x,y; λ=0.0)
    xx=Float64.(x); yy=Float64.(y); A=λ==0 ? xx : xx' * xx + λ*I(size(xx,2));
    λ==0 ? xx\yy : A\(xx' * yy)
end

function embedding_diagnostics(x::AbstractMatrix; duplicate_threshold=1e-6)
    xx=Float64.(x); n,d=size(xx); norms=sqrt.(sum(xx.^2,dims=2));
    variance=vec(var(xx,dims=1; corrected=false));
    singular=svd(xx.-mean(xx,dims=1); full=false).S
    p=singular.^2; q=sum(p)>0 ? p/sum(p) : zeros(length(p)); effective_rank=sum(p)>0 ? exp(-sum(q.*log.(max.(q,eps())))) : 0.0
    cosine=Float64[]; near=0
    for i in 1:n, j in i+1:n
        a=norms[i]*norms[j]; dist=a==0 ? 1.0 : 1-dot(xx[i,:],xx[j,:])/a
        push!(cosine,dist); near += dist < duplicate_threshold
    end
    (n=n, dimensions=d, variance=variance, effective_rank=effective_rank,
     mean_pairwise_cosine_distance=isempty(cosine) ? NaN : mean(cosine),
     near_duplicate_rate=isempty(cosine) ? 0.0 : near/length(cosine),
     norm_mean=mean(norms), norm_std=std(norms;corrected=false), norm_min=minimum(norms), norm_max=maximum(norms))
end

function pairwise_distances(x)
    xx=Float64.(x); n=size(xx,1); out=Float64[]
    for i in 1:n, j in i+1:n; push!(out,norm(xx[i,:]-xx[j,:])); end
    out
end

function behavioral_distance(x)
    z=fit_standardizer(x); pairwise_distances(transform(z,x))
end

"""Strict nearest-neighbor retrieval. Same trajectory and forbidden groups are excluded."""
function retrieve(x::AbstractMatrix, ids, seeds, lineages, q::Int; k=5, cross_seed=false, cross_lineage=false)
    n=size(x,1); q in 1:n || error("query index outside embedding table"); candidates=Int[]
    for j in 1:n
        j==q && continue
        cross_seed && seeds[j]==seeds[q] && continue
        cross_lineage && seeds[j]==seeds[q] && lineages[j]==lineages[q] && continue
        ids[j]==ids[q] && continue
        push!(candidates,j)
    end
    order=sort(candidates,by=j->norm(x[j,:]-x[q,:]))[1:min(k,length(candidates))]
    [(rank=i,index=j,trajectory_id=ids[j],seed=seeds[j],lineage=lineages[j],distance=norm(x[j,:]-x[q,:])) for (i,j) in enumerate(order)]
end

"""Compare two aligned representations against aligned behavioral descriptors."""
function representation_report(embedding, baseline, behavior)
    ed=pairwise_distances(embedding); bd=behavioral_distance(behavior)
    bdist=pairwise_distances(baseline)
    (embedding_spearman=spearman(ed,bd), baseline_spearman=spearman(bdist,bd),
     embedding_diagnostics=embedding_diagnostics(embedding), baseline_diagnostics=embedding_diagnostics(baseline))
end

end
