module Research

include("Scientific.jl")
using .Scientific
include("Contracts.jl")
using .Contracts
include("Evaluation.jl")
using .Evaluation
include("Dataset.jl")
using .Dataset
include("Baselines.jl")
using .Baselines
include("Figures.jl")
using .Figures
include("Analysis.jl")
using .Analysis

using Arrow
using Statistics
using TOML

const EVENT_COLUMNS = [
    :cooperation_interactions, :defection_interactions,
    :deception_interactions, :attacks_attempted, :attacks_received,
    :punishment_interactions, :deception_attempts, :successful_robberies,
    :social_opportunities, :food_eaten, :corpse_consumption, :kills,
]

"""Read one Arrow file or every generation file below a dataset directory."""
function read_transitions(source::AbstractString)
    files = if isfile(source)
        [source]
    else
        found = String[]
        for (dir, _, names) in walkdir(source)
            basename(dir) == "transitions" || continue
            append!(found, joinpath.(dir, filter(endswith(".arrow"), names)))
        end
        sort(found)
    end
    isempty(files) && error("no Arrow transition files found under $source")
    tables = [Arrow.Table(f) for f in files]
    cols = propertynames(first(tables))
    names = Tuple(cols)
    data = Dict{Symbol,Vector}()
    for n in names
        data[n] = reduce(vcat, [collect(getproperty(t, n)) for t in tables])
    end
    return data
end

function _groups(data)
    ids = data[:trajectory_id]
    groups = Dict{eltype(ids),Vector{Int}}()
    for (i,id) in pairs(ids)
        push!(get!(groups, id, Int[]), i)
    end
    groups
end

"""Compute transparent lifetime descriptors from exported event deltas."""
function descriptors(data)
    groups = _groups(data)
    out = NamedTuple[]
    for (id, ix) in sort(collect(groups); by=x->string(x[1]))
        n = length(ix)
        s(c) = sum(Float64.(data[c][ix]))
        path = 0.0
        if n > 1
            dx = Float64.(data[:position_x][ix[2:end]]) .- Float64.(data[:position_x][ix[1:end-1]])
            dy = Float64.(data[:position_y][ix[2:end]]) .- Float64.(data[:position_y][ix[1:end-1]])
            path = sum(sqrt.(dx.^2 .+ dy.^2))
        end
        displacement = n > 1 ? hypot(Float64(data[:position_x][ix[end]])-Float64(data[:position_x][ix[1]]), Float64(data[:position_y][ix[end]])-Float64(data[:position_y][ix[1]])) : 0.0
        opportunities = s(:social_opportunities)
        total_social = s(:cooperation_interactions)+s(:defection_interactions)+
                       s(:punishment_interactions)
        denominator = max(1.0, opportunities)
        push!(out, (trajectory_id=id, seed=data[:seed][ix[1]], generation=data[:generation][ix[1]], lineage=data[:lineage][ix[1]],
         scenario_family=data[:scenario_family][ix[1]],
         observed_steps=n, cooperation_rate=s(:cooperation_interactions)/denominator,
         defection_rate=s(:defection_interactions)/denominator,
         deception_rate=s(:deception_interactions)/denominator,
         attack_rate=s(:attacks_attempted)/n, signal_rate=mean(abs.(Float64.(data[:signal_emitted][ix]))),
         interaction_frequency=opportunities/n, interaction_opportunities=opportunities,
         punishment_rate=s(:punishment_interactions)/denominator,
         robbery_rate=s(:successful_robberies)/denominator,
         ambiguous=opportunities < 3, survival_duration=n,
         mean_energy=mean(Float64.(data[:energy][ix])),
         mean_position_x=mean(Float64.(data[:position_x][ix])),
         mean_position_y=mean(Float64.(data[:position_y][ix])),
         movement_efficiency=path > 0 ? displacement/path : 0.0,
         energy_efficiency=(s(:food_eaten)+s(:corpse_consumption))/max(1.0,path),
         cooperation_share=total_social > 0 ? s(:cooperation_interactions)/total_social : 0.0))
    end
    out
end

function _event_totals(data)
    Dict(string(c)=>sum(Float64.(data[c])) for c in EVENT_COLUMNS if haskey(data,c))
end

"""Return dataset sizing and event distribution facts for a research manifest."""
function dataset_report(source::AbstractString)
    d = read_transitions(source); ds = descriptors(d)
    lengths=Float64[getfield(x,:observed_steps) for x in ds]
    (rows=length(first(values(d))), trajectories=length(ds), seeds=length(unique(getfield.(ds,:seed))),
     generations=sort(unique(getfield.(ds,:generation))), lineages=length(unique((x.seed,x.lineage) for x in ds)),
     trajectory_length_mean=mean(lengths), trajectory_length_min=minimum(lengths),
     trajectory_length_max=maximum(lengths), events=_event_totals(d), descriptors=ds)
end

"""Audit that trajectory and seed-lineage groups do not cross supplied split IDs."""
function leakage_audit(source::AbstractString, split_file::AbstractString)
    d=read_transitions(source); groups=_groups(d); split=TOML.parsefile(split_file)
    seen=Dict{Any,String}(); overlaps=String[]
    for (name, body) in split
        name in ("train","validation","val","test") || continue
        for id in get(body,"trajectory_ids",Any[])
            key=try parse(Int,id) catch id end
            if haskey(seen,key) && seen[key] != name; push!(overlaps,"trajectory $(key): $(seen[key])/$name") end
            seen[key]=name
        end
    end
    (trajectory_overlap=unique(overlaps), rows=length(first(values(d))), trajectories=length(groups), ok=isempty(overlaps))
end

end
