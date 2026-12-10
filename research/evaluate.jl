#!/usr/bin/env julia
using Pkg
Pkg.activate(@__DIR__)
include(joinpath(@__DIR__, "src", "Research.jl"))
using .Research
using .Research.Evaluation
using .Research.Analysis
using TOML

function take(args, flag)
    i=findfirst(==(flag),args); i===nothing && error("missing $flag")
    i==length(args) && error("missing value for $flag"); args[i+1]
end
function plain(x)
    x isa NamedTuple && return Dict(string(k)=>plain(v) for (k,v) in pairs(x))
    x isa AbstractDict && return Dict(string(k)=>plain(v) for (k,v) in x)
    x isa AbstractArray && return [plain(v) for v in x]
    x isa AbstractFloat && isnan(x) && return "undefined"
    x
end
try
    embedding=take(ARGS,"--embeddings"); dataset=take(ARGS,"--dataset"); output=take(ARGS,"--output")
    aligned=align_embeddings(embedding,dataset)
    rows=aligned.descriptors; seeds=getfield.(rows,:seed); unique_seeds=sort(unique(seeds))
    length(unique_seeds)>=3 || error("evaluation requires independent train, validation, and test seeds")
    test_seed=last(unique_seeds); validation_seed=unique_seeds[end-1]
    train_seed=unique_seeds[1:end-2]
    train=findall(in(train_seed),seeds)
    validation=findall(==(validation_seed),seeds)
    test=findall(==(test_seed),seeds)
    result=(schema="dots-sim-julia-evaluation-2", embedding_rows=length(rows),
        train_seeds=train_seed,validation_seed=validation_seed,test_seed=test_seed,
        probes=descriptor_probe_protocol(
            (embeddings=aligned.embeddings[train,:],descriptors=rows[train]),
            (embeddings=aligned.embeddings[validation,:],descriptors=rows[validation]),
            (embeddings=aligned.embeddings[test,:],descriptors=rows[test])),
        retrieval=retrieval_report(aligned.embeddings[test,:],rows[test];cross_seed=false),
        shortcuts=shortcut_report(aligned.embeddings,rows))
    open(output,"w") do io; TOML.print(io,plain(result)); end
    println(output)
catch e
    println(stderr,"Julia evaluation failed: ",sprint(showerror,e)); exit(1)
end
