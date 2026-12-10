module Evaluation

export read_embeddings, align_embeddings, descriptor_probes,
       descriptor_probe_protocol, retrieval_report, TARGETS

using Arrow
using Statistics
using LinearAlgebra
using ..Research
using ..Scientific

const TARGETS = [:cooperation_rate, :defection_rate, :deception_rate,
                 :attack_rate, :signal_rate, :survival_duration,
                 :energy_efficiency, :interaction_frequency]

function _columns(table)
    Dict(Symbol(n)=>collect(getproperty(table,n)) for n in propertynames(table))
end

"""Load an embedding Arrow table and require one row per trajectory."""
function read_embeddings(path::AbstractString)
    t=Arrow.Table(path); d=_columns(t)
    haskey(d,:trajectory_id) || error("embedding table needs trajectory_id")
    haskey(d,:embedding) || error("embedding table needs an embedding column")
    ids=d[:trajectory_id]; length(unique(ids))==length(ids) || error("embedding IDs are not unique")
    matrix=reduce(vcat,[reshape(Float64.(x),1,:) for x in d[:embedding]])
    (data=d, ids=ids, matrix=matrix)
end

"""Join one embedding row to exactly one computed lifetime descriptor."""
function align_embeddings(embedding_path::AbstractString, transition_path::AbstractString)
    e=read_embeddings(embedding_path); ds=Research.descriptors(Research.read_transitions(transition_path)); by=Dict(d.trajectory_id=>d for d in ds)
    missing_ids=[id for id in e.ids if !haskey(by,id)]
    isempty(missing_ids) || error("embedding/descriptor alignment missing $(length(missing_ids)) trajectory IDs")
    rows=[by[id] for id in e.ids]
    (embeddings=e.matrix, descriptors=rows, metadata=e.data)
end

function _target_matrix(rows, target)
    vals=Float64[getproperty(d,target) for d in rows]
    keep=findall(isfinite,vals); vals[keep],keep
end

"""Held-out linear and ridge descriptor probes over already aligned rows."""
function descriptor_probes(train, test; ridge=1.0)
    reports=Dict{String,Any}()
    for target in TARGETS
        yt,kt=_target_matrix(train.descriptors,target); yv,kv=_target_matrix(test.descriptors,target)
        (isempty(kt) || isempty(kv)) && continue
        xt=train.embeddings[kt,:]; xv=test.embeddings[kv,:]
        # Fit intercept explicitly. Test rows never participate in fitting.
        A=hcat(ones(size(xt,1)),xt); B=hcat(ones(size(xv,1)),xv)
        β=linear_regression(A,yt); γ=linear_regression(A,yt;λ=ridge)
        p= B*β; q=B*γ
        reports[string(target)]=(n_train=length(yt),n_test=length(yv),
            linear=(r2=r2(yv,p),mae=mae(yv,p),rmse=rmse(yv,p),spearman=spearman(yv,p)),
            ridge=(r2=r2(yv,q),mae=mae(yv,q),rmse=rmse(yv,q),spearman=spearman(yv,q)))
    end
    reports
end

"""Tune ridge strength on validation rows, then touch test targets once."""
function descriptor_probe_protocol(train, validation, test; lambdas=(0.0, 0.01, 0.1, 1.0, 10.0))
    reports=Dict{String,Any}()
    for target in TARGETS
        ytrain,ktrain=_target_matrix(train.descriptors,target)
        yval,kval=_target_matrix(validation.descriptors,target)
        ytest,ktest=_target_matrix(test.descriptors,target)
        (isempty(ktrain) || isempty(kval) || isempty(ktest)) && continue
        xtrain=train.embeddings[ktrain,:]; xval=validation.embeddings[kval,:]
        xtest=test.embeddings[ktest,:]
        A=hcat(ones(size(xtrain,1)),xtrain)
        B=hcat(ones(size(xval,1)),xval)
        C=hcat(ones(size(xtest,1)),xtest)
        candidates=NamedTuple[]
        for lambda in lambdas
            beta=linear_regression(A,ytrain;λ=lambda)
            prediction=B*beta
            push!(candidates,(lambda=Float64(lambda),rmse=rmse(yval,prediction)))
        end
        selected=candidates[argmin(getfield.(candidates,:rmse))]
        beta=linear_regression(A,ytrain;λ=selected.lambda)
        prediction=C*beta
        reports[string(target)]=(
            n_train=length(ytrain),n_validation=length(yval),n_test=length(ytest),
            selected_lambda=selected.lambda,validation=candidates,
            test=(r2=r2(ytest,prediction),mae=mae(ytest,prediction),
                  rmse=rmse(ytest,prediction),spearman=spearman(ytest,prediction)),
        )
    end
    reports
end

"""Strict cross-seed retrieval report using continuous descriptor distance."""
function retrieval_report(embeddings, rows; k=5, cross_seed=true, cross_lineage=false)
    ids=getfield.(rows,:trajectory_id); seeds=getfield.(rows,:seed); lineages=getfield.(rows,:lineage)
    behavior=hcat(Float64.(getfield.(rows,:cooperation_rate)), Float64.(getfield.(rows,:defection_rate)), Float64.(getfield.(rows,:deception_rate)), Float64.(getfield.(rows,:attack_rate)))
    behavior=transform(fit_standardizer(behavior),behavior); recalls=Float64[]; retrieved_dist=Float64[]
    for q in axes(embeddings,1)
        nn=retrieve(embeddings,ids,seeds,lineages,q;k=k,cross_seed=cross_seed,cross_lineage=cross_lineage)
        isempty(nn) && continue
        qd=behavior[q,:]; push!(retrieved_dist,mean(norm(behavior[n.index,:]-qd) for n in nn))
        qcat=(getfield(rows[q],:cooperation_rate)>0.05 ? :cooperative : getfield(rows[q],:deception_rate)>0.02 ? :deceptive : :other)
        push!(recalls,mean(((getfield(rows[n.index],:cooperation_rate)>0.05 ? :cooperative : getfield(rows[n.index],:deception_rate)>0.02 ? :deceptive : :other)==qcat) for n in nn))
    end
    (queries=length(recalls), recall_at_k=isempty(recalls) ? NaN : mean(recalls), mean_behavioral_distance=isempty(retrieved_dist) ? NaN : mean(retrieved_dist))
end

end
