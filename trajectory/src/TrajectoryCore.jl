# Versioned Arrow export and verification for dots-sim trajectories.

using Arrow
using DotsSim
using Random
using SHA
using TOML
using Tables

const SCHEMA_VERSION = "dots-repr-2"
const DATASET_PROTOCOL_VERSION = "2"

build_spec(experiment; kwargs...) = experiment_spec(experiment; kwargs...)
build_config(experiment; kwargs...) = build_spec(experiment; kwargs...).config
config_hash(config::SimConfig) = bytes2hex(sha256(canonical_config(config)))
sha256_file(path) = bytes2hex(sha256(read(path)))
table_rows(table) = isempty(propertynames(table)) ? 0 : length(getproperty(table, first(propertynames(table))))

function source_info()
    repository = dirname(dirname(@__DIR__))
    try
        commit = readchomp(`git -C $repository rev-parse HEAD`)
        status = readchomp(`git -C $repository status --porcelain`)
        dirty = !isempty(strip(status))
        material = IOBuffer()
        write(material, status)
        dirty && write(material, read(`git -C $repository diff --binary HEAD`))
        for line in split(status, '\n')
            startswith(line, "?? ") || continue
            relative = line[4:end]
            path = joinpath(repository, relative)
            if isfile(path)
                write(material, relative)
                write(material, read(path))
            elseif isdir(path)
                for (dir, _, names) in walkdir(path)
                    for name in sort(names)
                        file = joinpath(dir, name)
                        isfile(file) || continue
                        relfile = relpath(file, repository)
                        write(material, relfile)
                        write(material, read(file))
                    end
                end
            end
        end
        dirty_hash = dirty ? bytes2hex(sha256(take!(material))) : ""
        return (; commit, dirty, dirty_hash)
    catch
        return (commit="unknown", dirty=true, dirty_hash="unknown")
    end
end

source_identity(source) = source.dirty ?
    "$(source.commit)+dirty.$(source.dirty_hash)" : source.commit

function dataset_id(spec, seed, generations, source)
    material = join((
        SCHEMA_VERSION, DATASET_PROTOCOL_VERSION, spec_hash(spec),
        source_identity(source), string(seed), string(generations),
    ), "|")
    return "dots-sim-" * bytes2hex(sha256(material))
end

function trajectory_id(spec, seed, generation, birth_id)
    material = "$(spec_hash(spec))|$seed|$generation|$birth_id"
    value = parse(UInt128, bytes2hex(sha256(material))[1:30], base=16)
    return Int64(mod(value, UInt128(typemax(Int64))))
end

function make_row(
    world, frame::TraceFrame, index::Int, step::Int, is_start::Bool, is_end::Bool,
    censored::Bool, cause::Int, spec::ExperimentSpec, seed::Int,
    generation::Int, trajectory::Int64, environment::String, hash::String,
)
    dot = world.dots[index]
    genome = dot.genome
    return (
        schema_version=SCHEMA_VERSION,
        dataset_protocol_version=DATASET_PROTOCOL_VERSION,
        protocol_id=spec.protocol_version,
        experiment_spec_hash=hash,
        trajectory_id=trajectory,
        experiment=spec.id,
        scenario_family=spec.family,
        environment_id=environment,
        seed=seed,
        generation=generation,
        lineage=genome.lineage,
        dot_id=index,
        birth_id=frame.birth_id[index],
        genome_id=frame.genome_id[index],
        parent_a_id=frame.parent_a_id[index],
        parent_b_id=frame.parent_b_id[index],
        birth_generation=frame.birth_generation[index],
        timestep=frame.timestep,
        trajectory_step=step,
        is_trajectory_start=is_start,
        is_trajectory_end=is_end,
        censored=censored,
        alive=frame.alive_after[index],
        cause_of_death=UInt8(cause),
        private_state=frame.private_state[index],
        signal_source_birth_id=frame.signal_source_birth_id[index],
        sensor_food_sin=frame.sensors[index, S_FOOD_SIN],
        sensor_food_cos=frame.sensors[index, S_FOOD_COS],
        sensor_food_dist=frame.sensors[index, S_FOOD_DIST],
        sensor_enemy_sin=frame.sensors[index, S_ENEMY_SIN],
        sensor_enemy_cos=frame.sensors[index, S_ENEMY_COS],
        sensor_wall_dist=frame.sensors[index, S_WALL_DIST],
        sensor_energy=frame.sensors[index, S_ENERGY],
        sensor_signal=frame.sensors[index, S_SIGNAL],
        action_turn_left=frame.actions[index, A_TURN_LEFT],
        action_turn_right=frame.actions[index, A_TURN_RIGHT],
        action_accel=frame.actions[index, A_ACCEL],
        action_eat=frame.actions[index, A_EAT],
        action_attack=frame.actions[index, A_ATTACK],
        action_signal=frame.actions[index, A_SIGNAL],
        intent_eat=frame.actions[index, A_EAT] >= world.config.eat_threshold,
        intent_attack=frame.actions[index, A_ATTACK] >= world.config.attack_threshold,
        intent_signal=abs(frame.actions[index, A_SIGNAL]) >= world.config.signal_threshold,
        position_x=frame.pos[index, 1],
        position_y=frame.pos[index, 2],
        velocity_x=frame.vel[index, 1],
        velocity_y=frame.vel[index, 2],
        heading=frame.heading[index],
        energy=frame.energy[index],
        age=frame.age[index],
        genome_speed=genome.speed,
        genome_vision=genome.vision,
        genome_metabolism=genome.metabolism,
        genome_aggression=genome.aggression,
        genome_longevity=genome.longevity,
        signal_emitted=frame.signal[index],
        attacks_attempted=frame.attacks_attempted[index],
        attacks_received=frame.attacks_received[index],
        food_eaten=frame.food_eaten[index],
        corpse_consumption=frame.corpse_consumption[index],
        cooperation_interactions=frame.cooperation_interactions[index],
        defection_interactions=frame.defection_interactions[index],
        deception_interactions=frame.deception_interactions[index],
        punishment_interactions=frame.punishment_interactions[index],
        deception_attempts=frame.deception_attempts[index],
        successful_robberies=frame.successful_robberies[index],
        social_opportunities=frame.social_opportunities[index],
        kills=frame.kills[index],
        nearby_count=frame.nearby_count[index],
        nearby_social_count=frame.nearby_social_count[index],
        nearby_mean_distance=frame.nearby_mean_distance[index],
        nearby_min_distance=frame.nearby_min_distance[index],
        nearby_mean_energy=frame.nearby_mean_energy[index],
        nearby_mean_signal=frame.nearby_mean_signal[index],
    )
end

function build_generation_rows(world, frames, spec, seed, generation)
    rows = NamedTuple[]
    environment = environment_id(spec)
    hash = spec_hash(spec)
    for index in eachindex(world.dots)
        life = findall(frame -> frame.alive_start[index], frames)
        isempty(life) && continue
        trajectory = trajectory_id(spec, seed, generation, world.dots[index].birth_id)
        for (step, frame_index) in enumerate(life)
            frame = frames[frame_index]
            is_end = step == length(life)
            died = is_end && !frame.alive_after[index]
            censored = is_end && !died
            cause = died ? frame.cause[index] : 0
            push!(rows, make_row(
                world, frame, index, step, step == 1, is_end, censored, cause,
                spec, seed, generation, trajectory, environment, hash,
            ))
        end
    end
    return rows
end

schema_fingerprint(row) = bytes2hex(sha256(join(
    ("$(name)::$(typeof(getfield(row, name)))" for name in fieldnames(typeof(row))), "|",
)))

function write_generation_arrow(path, rows)
    isempty(rows) && throw(ArgumentError("generation produced no trajectory rows"))
    names = fieldnames(typeof(rows[1]))
    all(fieldnames(typeof(row)) == names for row in rows) ||
        error("generation rows do not share one schema")
    columns = NamedTuple{names}(Tuple(getproperty.(rows, name) for name in names))
    Arrow.write(path, columns)
    return path
end

function write_genealogy(path, transition_files)
    seen = Dict{Int64,NamedTuple}()
    for file in transition_files
        table = Arrow.Table(file)
        for row in Tables.namedtupleiterator(table)
            seen[row.birth_id] = (
                birth_id=row.birth_id, genome_id=row.genome_id,
                parent_a_id=row.parent_a_id, parent_b_id=row.parent_b_id,
                birth_generation=row.birth_generation, seed=row.seed,
                lineage=row.lineage,
            )
        end
    end
    rows = collect(values(seen))
    sort!(rows, by=row -> row.birth_id)
    isempty(rows) && throw(ArgumentError("cannot write an empty genealogy"))
    columns = NamedTuple{fieldnames(typeof(rows[1]))}(
        Tuple(getproperty.(rows, name) for name in fieldnames(typeof(rows[1])))
    )
    Arrow.write(path, columns)
    return (path=path, rows=length(rows), bytes=filesize(path), sha256=sha256_file(path))
end

toml_value(value::AbstractFloat) = Float64(value)
toml_value(value::Integer) = Int(value)
toml_value(value::Bool) = value
toml_value(value) = string(value)

function config_dictionary(config)
    values = Dict{String,Any}()
    for name in fieldnames(typeof(config))
        name == :evo && continue
        values[string(name)] = toml_value(getfield(config, name))
    end
    for name in fieldnames(typeof(config.evo))
        values["evo.$name"] = toml_value(getfield(config.evo, name))
    end
    return values
end

function write_manifest(
    path, spec, seed, generations, source, files, row_count, trajectory_count,
    fingerprint, genealogy,
)
    root = dirname(dirname(@__DIR__))
    manifest_path = joinpath(root, "Manifest.toml")
    manifest = Dict{String,Any}(
        "schema_version" => SCHEMA_VERSION,
        "dataset_protocol_version" => DATASET_PROTOCOL_VERSION,
        "schema_fingerprint" => fingerprint,
        "dataset_id" => dataset_id(spec, seed, generations, source),
        "experiment" => spec.id,
        "scenario_family" => spec.family,
        "protocol_id" => spec.protocol_version,
        "experiment_spec_hash" => spec_hash(spec),
        "environment_id" => environment_id(spec),
        "seed" => seed,
        "rng_type" => "Xoshiro",
        "generation_start" => 1,
        "generation_end" => generations,
        "config_hash" => config_hash(spec.config),
        "config" => config_dictionary(spec.config),
        "experiment_spec" => spec_dictionary(spec),
        "julia_version" => string(VERSION),
        "julia_threads" => Threads.nthreads(),
        "os" => string(Sys.KERNEL),
        "architecture" => string(Sys.ARCH),
        "package_manifest_hash" => isfile(manifest_path) ? sha256_file(manifest_path) : "unknown",
        "tick_phases" => collect(String.(DotsSim.TICK_PHASES)),
        "row_count" => row_count,
        "trajectory_count" => trajectory_count,
        "source_commit" => source.commit,
        "source_dirty" => source.dirty,
        "source_dirty_hash" => source.dirty_hash,
        "files" => [Dict(
            "path" => file.path, "rows" => file.rows, "bytes" => file.bytes,
            "sha256" => file.sha256,
        ) for file in files],
        "genealogy" => Dict(
            "path" => "genealogy.arrow", "rows" => genealogy.rows,
            "bytes" => genealogy.bytes, "sha256" => genealogy.sha256,
        ),
    )
    open(path, "w") do io
        TOML.print(io, manifest)
    end
    return path
end

function verify_dataset(path::AbstractString)
    manifest_path = joinpath(path, "manifest.toml")
    isfile(manifest_path) || error("missing manifest: $manifest_path")
    manifest = TOML.parsefile(manifest_path)
    for key in (
        "schema_version", "schema_fingerprint", "dataset_id", "files", "row_count",
        "experiment_spec_hash", "rng_type", "seed",
    )
        haskey(manifest, key) || error("manifest missing key: $key")
    end
    manifest["schema_version"] == SCHEMA_VERSION || error("unsupported schema version")
    total_rows = 0
    for record in manifest["files"]
        file = joinpath(path, record["path"])
        isfile(file) || error("missing dataset file: $(record["path"])")
        sha256_file(file) == record["sha256"] || error("checksum mismatch: $(record["path"])")
        table = Arrow.Table(file)
        rows = table_rows(table)
        rows == record["rows"] || error("row-count mismatch: $(record["path"])")
        total_rows += rows
        if rows > 0
            first_row = first(Tables.namedtupleiterator(table))
            schema_fingerprint(first_row) == manifest["schema_fingerprint"] ||
                error("schema fingerprint mismatch: $(record["path"])")
        end
    end
    total_rows == manifest["row_count"] || error("manifest total row count mismatch")
    if haskey(manifest, "genealogy")
        record = manifest["genealogy"]
        file = joinpath(path, record["path"])
        isfile(file) || error("missing genealogy file")
        sha256_file(file) == record["sha256"] || error("genealogy checksum mismatch")
        table = Arrow.Table(file)
        rows = table_rows(table)
        rows == record["rows"] || error("genealogy row-count mismatch")
        Set(Symbol.(propertynames(table))) == Set((
            :birth_id, :genome_id, :parent_a_id, :parent_b_id,
            :birth_generation, :seed, :lineage,
        )) || error("genealogy schema mismatch")
        length(unique(table.birth_id)) == rows || error("genealogy birth IDs are not unique")
    end
    return (dataset_id=manifest["dataset_id"], files=length(manifest["files"]), rows=total_rows)
end

function run_export(;
    experiment, seed::Int, generations::Int, output::String, strict::Bool=false,
    resume::Bool=false, n_dots=nothing, n_food=nothing, max_ticks=nothing,
    social_radius=nothing, social_bonus=nothing, social_steal=nothing,
    social_reward=nothing, comm_bonus=nothing, scenario_family=nothing,
    protocol_id=nothing,
)
    generations > 0 || throw(ArgumentError("generations must be positive"))
    overrides = Dict{Symbol,Any}()
    for (name, value) in (
        :n_dots => n_dots, :n_food => n_food, :max_ticks => max_ticks,
        :social_radius => social_radius, :social_bonus => social_bonus,
        :social_steal => social_steal, :social_reward => social_reward,
        :comm_bonus => comm_bonus,
    )
        value === nothing || (overrides[name] = value)
    end
    base_spec = build_spec(experiment; overrides...)
    spec = ExperimentSpec{typeof(base_spec.config.width)}(
        base_spec.id,
        scenario_family === nothing ? base_spec.family : String(scenario_family),
        protocol_id === nothing ? base_spec.protocol_version : String(protocol_id),
        base_spec.hidden_states,
        base_spec.config,
    )
    source = source_info()
    strict && source.commit == "unknown" && error("strict export requires a source commit")
    strict && source.dirty && error("strict export refuses a dirty source tree")
    ispath(output) && error("refusing to overwrite existing output path: $output")
    building = output * ".building"
    if ispath(building) && !resume
        error("partial export exists at $building; pass resume=true or remove it")
    end
    mkpath(joinpath(building, "transitions"))
    world = create_world(seed, spec.config)
    files = NamedTuple[]
    total_rows = 0
    trajectory_count = 0
    fingerprint = ""
    for generation in 1:generations
        frames = TraceFrame[]
        for _ in 1:spec.config.max_ticks
            step_world!(world; observer=(_, frame) -> push!(frames, frame))
            any(dot -> dot.alive, world.dots) || break
        end
        path = joinpath(building, "transitions", "generation_$generation.arrow")
        if !isfile(path)
            rows = build_generation_rows(world, frames, spec, seed, generation)
            sort!(rows, by=row -> (row.timestep, row.dot_id))
            write_generation_arrow(path, rows)
        end
        table = Arrow.Table(path)
        rows = table_rows(table)
        first_row = first(Tables.namedtupleiterator(table))
        file_fingerprint = schema_fingerprint(first_row)
        isempty(fingerprint) ? (fingerprint = file_fingerprint) :
            fingerprint == file_fingerprint || error("generation schema drift")
        total_rows += rows
        trajectory_count += length(unique(table.trajectory_id))
        relative = "transitions/generation_$generation.arrow"
        push!(files, (path=relative, rows=rows, bytes=filesize(path), sha256=sha256_file(path)))
        generation_metrics!(world)
        generation < generations && next_generation!(world)
    end
    genealogy = write_genealogy(
        joinpath(building, "genealogy.arrow"),
        [joinpath(building, file.path) for file in files],
    )
    write_manifest(
        joinpath(building, "manifest.toml"), spec, seed, generations, source,
        files, total_rows, trajectory_count, fingerprint, genealogy,
    )
    verify_dataset(building)
    mv(building, output; force=false)
    return output
end
