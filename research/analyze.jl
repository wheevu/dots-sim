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
    println("       julia --project=research research/analyze.jl split --dataset PATH --output FILE --seed N")
    println("       Julia also owns PCA, regression, retrieval, and embedding diagnostics in research/src/Scientific.jl")
end
function arg(args, flag)
    i=findfirst(==(flag),args); i === nothing && error("missing $flag")
    i == length(args) && error("missing value for $flag"); args[i+1]
end
function optional_arg(args, flag, default)
    i=findfirst(==(flag),args)
    i === nothing && return default
    i == length(args) && error("missing value for $flag")
    args[i+1]
end
function plain(x)
    x isa NamedTuple && return Dict(string(k)=>plain(v) for (k,v) in pairs(x))
    x isa AbstractDict && return Dict(string(k)=>plain(v) for (k,v) in x)
    x isa AbstractArray && return [plain(v) for v in x]
    x isa AbstractFloat && isnan(x) && return "undefined"
    x
end
length(ARGS) < 1 && (usage(); exit(1))
try
    cmd=ARGS[1]; dataset=arg(ARGS,"--dataset"); output=arg(ARGS,"--output")
    result = cmd == "report" ? Research.dataset_report(dataset) :
             cmd == "descriptors" ? (descriptors=Research.descriptors(Research.read_transitions(dataset)),) :
             cmd == "validate" ? Research.Dataset.validate(dataset) :
             cmd == "split" ? Research.Dataset.split_by_seed(
                 dataset; seed=parse(Int,optional_arg(ARGS,"--seed","0")),
                 train_fraction=parse(Float64,optional_arg(ARGS,"--train-fraction","0.7")),
                 validation_fraction=parse(Float64,optional_arg(ARGS,"--val-fraction","0.15")),
             ) :
             cmd == "audit" ? Research.leakage_audit(dataset,arg(ARGS,"--splits")) : error("unknown command $cmd")
    open(output,"w") do io; TOML.print(io, plain(Dict(string(k)=>v for (k,v) in pairs(result) if k != :descriptors))); end
    println(output)
catch e
    println(stderr, "research analysis failed: ", sprint(showerror,e)); exit(1)
end
