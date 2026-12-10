#!/usr/bin/env julia

using Pkg
Pkg.activate(@__DIR__)
using DotsSim
include(joinpath(@__DIR__, "src", "TrajectoryCore.jl"))

function usage(io=stdout)
    println(io, """
Usage:
  julia --project=trajectory trajectory/export_trajectories.jl export --experiment <id> --seed <n> --generations <n> --output <dir> [options]
  julia --project=trajectory trajectory/export_trajectories.jl verify --dataset <dir>

Options:
  --strict                 Refuse unknown commits and dirty source trees.
  --resume                 Resume an existing <output>.building export.
  --n-dots <n>             Override the canonical scenario population.
  --n-food <n>             Override the canonical scenario food count.
  --max-ticks <n>          Override ticks per generation.
  --scenario-family <id>   Record a matrix condition as its own family.
  --protocol-id <id>       Version the matrix condition protocol.

Example:
  julia --project=trajectory trajectory/export_trajectories.jl export --experiment society --seed 1 --generations 2 --output <dir> --strict
""")
end

function parse_flags(args, value_flags, boolean_flags)
    values = Dict{String,Any}()
    index = 1
    while index <= length(args)
        flag = args[index]
        flag == "--help" && (usage(); exit(0))
        if flag in boolean_flags
            values[flag[3:end]] = true
            index += 1
            continue
        end
        flag in value_flags || error("unknown flag: $flag")
        index == length(args) && error("missing value for $flag")
        value = args[index + 1]
        startswith(value, "--") && error("missing value for $flag")
        values[flag[3:end]] = value
        index += 2
    end
    return values
end

function export_command(args)
    value_flags = Set([
        "--experiment", "--seed", "--generations", "--output", "--n-dots",
        "--n-food", "--max-ticks", "--social-radius", "--social-bonus",
        "--social-steal", "--social-reward", "--comm-bonus",
        "--scenario-family", "--protocol-id",
    ])
    values = parse_flags(args, value_flags, Set(["--strict", "--resume"]))
    for required in ("experiment", "seed", "generations", "output")
        haskey(values, required) || error("missing required --$required")
    end
    integer(name) = haskey(values, name) ? parse(Int, values[name]) : nothing
    number(name) = haskey(values, name) ? parse(Float64, values[name]) : nothing
    return run_export(
        experiment=values["experiment"], seed=parse(Int, values["seed"]),
        generations=parse(Int, values["generations"]), output=values["output"],
        strict=get(values, "strict", false), resume=get(values, "resume", false),
        n_dots=integer("n-dots"), n_food=integer("n-food"),
        max_ticks=integer("max-ticks"), social_radius=number("social-radius"),
        social_bonus=number("social-bonus"), social_steal=number("social-steal"),
        social_reward=number("social-reward"), comm_bonus=number("comm-bonus"),
        scenario_family=get(values,"scenario-family",nothing),
        protocol_id=get(values,"protocol-id",nothing),
    )
end

function verify_command(args)
    values = parse_flags(args, Set(["--dataset"]), Set{String}())
    haskey(values, "dataset") || error("missing required --dataset")
    result = verify_dataset(values["dataset"])
    println("dataset_id=$(result.dataset_id) files=$(result.files) rows=$(result.rows)")
end

try
    isempty(ARGS) && (usage(stderr); error("missing command"))
    command = first(ARGS)
    if command == "export"
        println(export_command(ARGS[2:end]))
    elseif command == "verify"
        verify_command(ARGS[2:end])
    elseif startswith(command, "--")
        println(export_command(ARGS)) # compatibility with the original CLI
    else
        error("unknown command: $command")
    end
catch error_value
    println(stderr, "trajectory command failed: ", sprint(showerror, error_value))
    exit(1)
end
