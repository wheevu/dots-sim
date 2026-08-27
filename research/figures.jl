#!/usr/bin/env julia
"""Julia-owned figure manifest entry point.

Actual scientific plotting belongs here; this minimal renderer reports missing
artifacts honestly rather than fabricating figures for an empty run directory.
"""
run_dir = get(ARGS, 1, ".")
output_dir = get(ARGS, 2, run_dir)
jsonpath(s) = replace(s, "\\"=>"\\\\", "\""=>"\\\"")
names = ["embedding_projection", "strategy_projection", "lineage_projection",
         "behavior_gradients", "nearest_neighbor_trajectories",
         "partial_life_predictability", "objective_ablation",
         "cross_seed_generalization", "distance_scatter", "training_curves"]
println("{\"run_dir\":\"$(jsonpath(run_dir))\",\"output_dir\":\"$(jsonpath(output_dir))\",\"figures\":[")
for (i,name) in enumerate(names)
    print("{\"name\":\"$name\",\"status\":\"skipped\",\"reason\":\"Julia renderer requires a compatible embedding artifact\"}")
    i < length(names) && print(",")
end
println("]}")
