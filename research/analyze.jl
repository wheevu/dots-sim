#!/usr/bin/env julia
using Pkg
Pkg.activate(@__DIR__)
include(joinpath(@__DIR__, "src", "Research.jl"))
using .Research
using TOML

function usage()
    println("Usage: julia --project=research research/analyze.jl report --dataset PATH --output FILE")
    println("       julia --project=research research/analyze.jl descriptors --dataset PATH --output FILE")
    println("       julia --project=research research/analyze.jl audit --dataset PATH --splits FILE --output FILE")
    println("       julia --project=research research/analyze.jl validate --dataset PATH --output FILE")
    println("       julia --project=research research/analyze.jl split --dataset PATH --output FILE")
    println("       Julia also owns PCA, regression, retrieval, and embedding diagnostics in research/src/Scientific.jl")
end
function arg(args, flag)
    i=findfirst(==(flag),args); i === nothing && error("missing $flag")
    i == length(args) && error("missing value for $flag"); args[i+1]
end
length(ARGS) < 1 && (usage(); exit(1))
try
    cmd=ARGS[1]; dataset=arg(ARGS,"--dataset"); output=arg(ARGS,"--output")
    result = cmd == "report" ? Research.dataset_report(dataset) :
             cmd == "descriptors" ? (descriptors=Research.descriptors(Research.read_transitions(dataset)),) :
             cmd == "validate" ? Research.Dataset.validate(dataset) :
             cmd == "split" ? Research.Dataset.split_by_seed(dataset) :
             cmd == "audit" ? Research.leakage_audit(dataset,arg(ARGS,"--splits")) : error("unknown command $cmd")
    open(output,"w") do io; TOML.print(io, Dict(string(k)=>v for (k,v) in pairs(result) if k != :descriptors)); end
    println(output)
catch e
    println(stderr, "research analysis failed: ", sprint(showerror,e)); exit(1)
end
