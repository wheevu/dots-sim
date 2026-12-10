#!/usr/bin/env julia
# Julia owns Study 2 orchestration. This driver deliberately refuses to reuse a
# directory, so frozen evidence cannot be overwritten accidentally.
using TOML
matrix_path = get(ARGS, 1, joinpath(@__DIR__, "..", "representation", "configs", "study2_matrix.toml"))
output = get(ARGS, 2, "study/society-study2")
ispath(output) && error("refusing to overwrite frozen Study 2 output: $output")
matrix = TOML.parsefile(matrix_path)
mkpath(output)
repo=normpath(joinpath(@__DIR__, "..")); runs=Any[]
for (si, scenario) in enumerate(matrix["scenario"])
    for j in 0:(matrix["seeds_per_family"]-1)
        seed=6000+(si-1)*100+j; dataset=joinpath(output,"$(scenario["name"])-seed-$(seed)")
        cmd=["julia","--project=$(joinpath(repo,"trajectory"))",joinpath(repo,"trajectory","export_trajectories.jl"),"export","--experiment","society","--scenario-family",scenario["name"],"--protocol-id","study2-v$(matrix["version"])-$(scenario["name"])","--seed",string(seed),"--generations",string(matrix["generations"]),"--output",dataset,"--n-dots",string(matrix["n_dots"]),"--n-food",string(matrix["n_food"]),"--max-ticks",string(matrix["max_ticks"])]
        for (key,flag) in (("social_radius","--social-radius"),("social_bonus","--social-bonus"),("social_steal","--social-steal"),("social_reward","--social-reward"),("comm_bonus","--comm-bonus"))
            push!(cmd,flag); push!(cmd,string(scenario[key]))
        end
        run(Cmd(cmd)); push!(runs,Dict("scenario"=>scenario["name"],"seed"=>seed,"dataset"=>dataset))
    end
end
manifest = Dict("protocol"=>matrix, "status"=>"generated", "owner"=>"julia", "python_role"=>"pytorch_backend", "runs"=>runs)
open(joinpath(output, "orchestration.toml"), "w") do io
    TOML.print(io, manifest)
end
println("Study 2 orchestration manifest written to ", joinpath(output, "orchestration.toml"))
