#!/usr/bin/env julia
using Pkg
Pkg.activate(@__DIR__)
include(joinpath(@__DIR__, "..", "src", "DotsSim.jl"))
using .DotsSim
include(joinpath(@__DIR__, "src", "TrajectoryCore.jl"))

function usage()
    println("Usage: julia --project=trajectory trajectory/export_trajectories.jl --experiment society --seed 1 --generations 2 --output out [--n-dots N --n-food N --max-ticks N]")
end

function parse_args(args)
    isempty(args) && (usage(); error("missing arguments"))
    vals = Dict{String,Any}()
    i = 1
    known = Set(["--experiment", "--seed", "--generations", "--output", "--n-dots", "--n-food", "--max-ticks", "--social-radius", "--social-bonus", "--social-steal", "--social-reward", "--comm-bonus"])
    while i <= length(args)
        a = args[i]
        a == "--help" && (usage(); exit(0))
        startswith(a, "--") && a in known || error("unknown flag: $a")
        i == length(args) && error("missing value for $a")
        v = args[i + 1]
        startswith(v, "--") && error("missing value for $a")
        vals[a[3:end]] = a in ("--experiment", "--output") ? v : (a in ("--social-radius", "--social-bonus", "--social-steal", "--social-reward", "--comm-bonus") ? parse(Float64, v) : parse(Int, v))
        i += 2
    end
    for k in ("experiment", "seed", "generations", "output")
        haskey(vals, k) || error("missing required --$k")
    end
    vals
end

try
    a = parse_args(ARGS)
    out = run_export(; experiment=a["experiment"], seed=a["seed"],
        generations=a["generations"], output=a["output"],
        n_dots=get(a, "n-dots", nothing), n_food=get(a, "n-food", nothing),
        max_ticks=get(a, "max-ticks", nothing),
        social_radius=get(a, "social-radius", nothing), social_bonus=get(a, "social-bonus", nothing),
        social_steal=get(a, "social-steal", nothing), social_reward=get(a, "social-reward", nothing),
        comm_bonus=get(a, "comm-bonus", nothing))
    println(out)
catch e
    println(stderr, "export failed: ", sprint(showerror, e))
    exit(1)
end
