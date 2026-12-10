#!/usr/bin/env julia

using Pkg
Pkg.activate(@__DIR__; io=devnull)
using BenchmarkTools
using DotsSim
using TOML

sizes = isempty(ARGS) ? [200, 1_000, 10_000] : parse.(Int, ARGS)
results = Dict{String,Any}()
for n in sizes
    n > 0 || error("population sizes must be positive")
    cfg = default_config(
        n_dots=n, n_food=0, max_ticks=1, metabolism_base=0,
        vision_cost=0, wall_penalty=0,
    )
    world = create_world(20260830 + n, cfg)
    trial = @benchmark step_world!($world) samples=5 evals=1 seconds=30
    minimum_ns = minimum(trial.times)
    results[string(n)] = Dict(
        "minimum_ns" => minimum_ns,
        "ticks_per_second" => 1e9 / minimum_ns,
        "allocations" => minimum(trial.allocs),
        "bytes" => minimum(trial.memory),
    )
end
report = Dict(
    "julia_version" => string(VERSION),
    "os" => string(Sys.KERNEL),
    "architecture" => string(Sys.ARCH),
    "threads" => Threads.nthreads(),
    "sizes" => results,
)
if isempty(ARGS)
    TOML.print(stdout, report)
    println()
else
    TOML.print(stdout, report)
    println()
end
