module Dataset

using Random
using ..Research
using ..Contracts

export validate, split_by_seed, leakage_audit, feature_matrix

function validate(source::AbstractString)
    d=Research.read_transitions(source); missing=setdiff(REQUIRED_COLUMNS,collect(keys(d)))
    isempty(missing) || error("dataset missing required columns: $(join(string.(missing), ", "))")
    n=length(d[:trajectory_id]); n>0 || error("dataset is empty")
    ids=d[:trajectory_id]; groups=Dict{Any,Vector{Int}}()
    for (i,id) in pairs(ids); push!(get!(groups,id,Int[]),i); end
    errors=String[]
    for (id,ix) in groups
        steps=Int.(d[:trajectory_step][ix]); sort!(steps)
        steps==collect(1:length(ix)) || push!(errors,"trajectory $(id) has non-contiguous steps")
        count(d[:is_trajectory_start][ix])==1 || push!(errors,"trajectory $(id) has invalid start boundary")
        count(d[:is_trajectory_end][ix])==1 || push!(errors,"trajectory $(id) has invalid end boundary")
        any(!isfinite(Float64(x)) for c in PRIMARY_FEATURE_COLUMNS if haskey(d,c) for x in d[c][ix]) && push!(errors,"trajectory $(id) has non-finite primary feature")
    end
    (ok=isempty(errors), errors=errors, rows=n, trajectories=length(groups))
end

"""Create deterministic whole-seed splits. Split before any windowing."""
function split_by_seed(source::AbstractString; seed=0, train_fraction=.7, validation_fraction=.15)
    d=Research.read_transitions(source); seeds=sort(unique(d[:seed])); rng=MersenneTwister(seed); shuffled=shuffle(rng,seeds); n=length(seeds)
    n >= 3 || error("whole-seed train/validation/test splitting requires at least three seeds")
    nt=max(1,round(Int,n*train_fraction)); nv=max(1,round(Int,n*validation_fraction)); nt+nv<n || (nv=max(1,n-nt-1))
    groups=Dict{String,Vector{Any}}("train"=>shuffled[1:nt],"validation"=>shuffled[nt+1:nt+nv],"test"=>shuffled[nt+nv+1:end])
    ids=Dict{String,Vector{Any}}()
    for (name,ss) in groups; ids[name]=unique(d[:trajectory_id][findall(in(ss),d[:seed])]); end
    split_rows=Dict(k=>Dict("trajectory_ids"=>v,"seeds"=>groups[k]) for (k,v) in ids)
    (strategy="seed", random_seed=seed, seeds=groups, trajectory_ids=ids, splits=split_rows,
     leakage=leakage_audit(groups))
end

function leakage_audit(groups)
    names=collect(keys(groups)); overlaps=Dict{String,Int}()
    for i in 1:length(names), j in i+1:length(names)
        overlaps["$(names[i])_$(names[j])"]=length(intersect(groups[names[i]],groups[names[j]]))
    end
    (overlaps=overlaps, ok=all(==(0),values(overlaps)))
end

"""Build a raw normalized feature matrix from one row per transition."""
function feature_matrix(source::AbstractString)
    d=Research.read_transitions(source); n=length(d[:trajectory_id]); cols=Symbol[]; values=Vector{Vector{Float64}}()
    for c in REQUIRED_COLUMNS
        c in (:trajectory_id,:seed,:generation,:lineage,:dot_id,:birth_id,:genome_id,
              :parent_a_id,:parent_b_id,:birth_generation,:timestep,:trajectory_step,
              :is_trajectory_start,:is_trajectory_end,:censored,:alive,
              :cause_of_death,:private_state,:signal_source_birth_id,
              :schema_version,:dataset_protocol_version,:protocol_id,
              :experiment_spec_hash,:experiment,:scenario_family,:environment_id,
              :intent_eat,:intent_attack,:intent_signal) && continue
        c in (:genome_speed,:genome_vision,:genome_metabolism,:genome_aggression,:genome_longevity,:position_x,:position_y,:heading,:age) && continue
        push!(cols,c); push!(values,Float64.(d[c]))
    end
    # Movement deltas are computed independently within each trajectory.
    dx=zeros(n); dy=zeros(n)
    for ix in values(Research._groups(d))
        for k in 2:length(ix); dx[ix[k]]=Float64(d[:position_x][ix[k]])-Float64(d[:position_x][ix[k-1]]); dy[ix[k]]=Float64(d[:position_y][ix[k]])-Float64(d[:position_y][ix[k-1]]); end
    end
    push!(cols,:movement_delta_x); push!(values,dx); push!(cols,:movement_delta_y); push!(values,dy)
    X=hcat(values...); (matrix=X,columns=cols,ids=d[:trajectory_id])
end

end
