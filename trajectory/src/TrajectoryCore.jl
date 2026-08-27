# trajectory/src/TrajectoryCore.jl
# Arrow trajectory export for dots-sim.
#
# Loaded together with ../src/DotsSim.jl (included directly, NOT as a
# package dependency) so this environment never pulls in DotsSim's Makie /
# GLMakie / DataFrames deps. Arrow lives only here.
#
# The contract with the simulation:
#   * we never call step_world! with anything but a passive observer
#   * the observer only receives a frozen TraceFrame snapshot
#   * create_world -> ticks -> write generation BEFORE next_generation! ->
#     next_generation!   (so frames always describe the generation that
#     produced them, and dot genomes are read before they are replaced)

using Arrow
using Random
using SHA
using TOML

const SCHEMA_VERSION = "dots-repr-1"

# Canonical experiment profiles. "society" matches M2
# (the_dots_learn_to_lie.jl): n_dots=200, n_food=120, society=true,
# predation=false, max_ticks=300. Other profiles mirror the named
# experiments so a profile id is a reproducible environment.
const PROFILES = Dict{String, NamedTuple}(
    "food-only" => (n_dots=60, n_food=60, max_ticks=300),
    "ecology"   => (n_dots=200, n_food=120, predation=true, aggression_base=0.0,
                    kill_reward=1.8, kill_energy=1.0, attack_cost=0.01, max_ticks=300),
    "society"   => (n_dots=200, n_food=120, society=true, predation=false, max_ticks=300),
    "death"     => (n_dots=150, n_food=45, death=true, lifespan_base=200, max_ticks=300),
    "cannibalism" => (n_dots=200, n_food=120, death=true, predation=true,
                      aggression_base=0.0, lifespan_base=300, kill_reward=1.8,
                      kill_energy=1.5, attack_cost=0.001, max_ticks=300),
    "language"  => (n_dots=300, n_food=0, language=true, predation=false,
                    aggression_base=0.0, max_ticks=200),
)

# --- determinism helpers -------------------------------------------------

function build_config(experiment; n_dots=nothing, n_food=nothing, max_ticks=nothing, social_radius=nothing, social_bonus=nothing, social_steal=nothing, social_reward=nothing, comm_bonus=nothing)
    haskey(PROFILES, experiment) ||
        error("unknown experiment/profile: $experiment " *
              "(known: $(sort(collect(keys(PROFILES)))))")
    base = PROFILES[experiment]
    kw = Dict{Symbol, Any}()
    for (k, v) in pairs(base); kw[k] = v; end
    n_dots   !== nothing && (kw[:n_dots]   = n_dots)
    n_food   !== nothing && (kw[:n_food]   = n_food)
    max_ticks !== nothing && (kw[:max_ticks] = max_ticks)
    social_radius !== nothing && (kw[:social_radius] = social_radius)
    social_bonus !== nothing && (kw[:social_bonus] = social_bonus)
    social_steal !== nothing && (kw[:social_steal] = social_steal)
    social_reward !== nothing && (kw[:social_reward] = social_reward)
    comm_bonus !== nothing && (kw[:comm_bonus] = comm_bonus)
    return default_config(; kw...)
end

function canonical_config_string(cfg::SimConfig)
    parts = String[]
    for nm in sort(collect(fieldnames(typeof(cfg))))
        nm == :evo && continue
        push!(parts, "$(nm)=$(getfield(cfg, nm))")
    end
    for en in fieldnames(EvoParams)
        push!(parts, "evo.$(en)=$(getfield(cfg.evo, en))")
    end
    return join(parts, ";")
end

config_hash(cfg::SimConfig) = bytes2hex(SHA.sha256(canonical_config_string(cfg)))

function source_info()
    repo = dirname(dirname(@__DIR__))   # .../trajectory/src -> .../dots-sim
    commit = "unknown"; dirty = false
    try
        commit = readchomp(`git -C $(repo) rev-parse HEAD`)
        dirty = !isempty(strip(readchomp(`git -C $(repo) status --porcelain`)))
    catch
        commit = "unknown"; dirty = false
    end
    return (commit=commit, dirty=dirty)
end

function dataset_id(experiment, seed, generations, cfg, commit)
    s = join([SCHEMA_VERSION, config_hash(cfg), commit,
              string(seed), string(generations), experiment], "|")
    return "dots-sim-" * bytes2hex(SHA.sha256(s))
end

sha256_file(p) = bytes2hex(SHA.sha256(read(p)))

# --- row construction ----------------------------------------------------

cause_name(c::Int) = c

# Exactly 56 columns, in the required stable order.
function make_row(world, f::TraceFrame, i::Int, step::Int,
                  is_start::Bool, is_end::Bool, censored::Bool, cause_str::Int,
                  timestep::Int, experiment::String, seed::Int,
                  generation::Int, environment_id::String)
    d = world.dots[i]
    g = d.genome
    return (
        schema_version = SCHEMA_VERSION,
        trajectory_id = Int64(mod(parse(UInt128, bytes2hex(SHA.sha256("$(seed)|$(generation)|$(i)|$(experiment)|$(canonical_config_string(world.config))"))[1:30], base=16), UInt128(typemax(Int64)))),
        experiment = experiment,
        environment_id = environment_id,
        seed = seed,
        generation = generation,
        lineage = g.lineage,
        dot_id = i,
        timestep = timestep,
        trajectory_step = step,
        is_trajectory_start = is_start,
        is_trajectory_end = is_end,
        censored = censored,
        alive = f.alive_after[i],
        cause_of_death = cause_str,
        sensor_food_sin = f.sensors[i, S_FOOD_SIN],
        sensor_food_cos = f.sensors[i, S_FOOD_COS],
        sensor_food_dist = f.sensors[i, S_FOOD_DIST],
        sensor_enemy_sin = f.sensors[i, S_ENEMY_SIN],
        sensor_enemy_cos = f.sensors[i, S_ENEMY_COS],
        sensor_wall_dist = f.sensors[i, S_WALL_DIST],
        sensor_energy = f.sensors[i, S_ENERGY],
        sensor_signal = f.sensors[i, S_SIGNAL],
        action_turn_left = f.actions[i, A_TURN_LEFT],
        action_turn_right = f.actions[i, A_TURN_RIGHT],
        action_accel = f.actions[i, A_ACCEL],
        action_eat = f.actions[i, A_EAT],
        action_attack = f.actions[i, A_ATTACK],
        action_signal = f.actions[i, A_SIGNAL],
        position_x = f.pos[i, 1],
        position_y = f.pos[i, 2],
        velocity_x = f.vel[i, 1],
        velocity_y = f.vel[i, 2],
        heading = f.heading[i],
        energy = f.energy[i],
        age = f.age[i],
        genome_speed = g.speed,
        genome_vision = g.vision,
        genome_metabolism = g.metabolism,
        genome_aggression = g.aggression,
        genome_longevity = g.longevity,
        signal_emitted = f.signal[i],
        attacks_attempted = f.attacks_attempted[i],
        attacks_received = f.attacks_received[i],
        food_eaten = f.food_eaten[i],
        corpse_consumption = f.corpse_consumption[i],
        cooperation_interactions = f.cooperation_interactions[i],
        defection_interactions = f.defection_interactions[i],
        deception_interactions = f.deception_interactions[i],
        kills = f.kills[i],
        nearby_count = f.nearby_count[i],
        nearby_social_count = f.nearby_social_count[i],
        nearby_mean_distance = f.nearby_mean_distance[i],
        nearby_min_distance = f.nearby_min_distance[i],
        nearby_mean_energy = f.nearby_mean_energy[i],
        nearby_mean_signal = f.nearby_mean_signal[i],
    )
end

function build_generation_rows(world, frames::Vector{<:TraceFrame},
                               experiment, seed, generation, environment_id)
    n = world.config.n_dots
    max_t = world.config.max_ticks
    rows = NamedTuple[]
    for i in 1:n
        life = Int[]
        for (ti, f) in enumerate(frames)
            f.alive_start[i] && push!(life, ti)
        end
        isempty(life) && continue
        last_ti = life[end]
        for (s, ti) in enumerate(life)
            f = frames[ti]
            is_start = (s == 1)
            is_end   = (s == length(life))
            if is_end
                if !f.alive_after[i]
                    censored  = false
                    cause_str = cause_name(f.cause[i])
                elseif last_ti < max_t
                    censored  = false
                    cause_str = cause_name(f.cause[i])
                else
                    censored  = true
                    cause_str = 0
                end
            else
                censored  = false
                cause_str = 0
            end
            push!(rows, make_row(world, f, i, s, is_start, is_end, censored,
                                 cause_str, f.timestep, experiment, seed,
                                 generation, environment_id))
        end
    end
    return rows
end

function write_generation_arrow(path, rows)
    isempty(rows) && error("generation produced no trajectory rows")
    names = fieldnames(typeof(rows[1]))
    cols = NamedTuple{names}(Tuple([getproperty.(rows, nm) for nm in names]))
    Arrow.write(path, cols)
    return path
end

# --- manifest ------------------------------------------------------------

function write_manifest(manifest_path, experiment, seed, generations, cfg,
                        file_records, total_rows, traj_count)
    src = source_info()
    cfgdict = Dict{String, Any}()
    for nm in fieldnames(typeof(cfg))
        nm == :evo && continue
        cfgdict[string(nm)] = string(getfield(cfg, nm))
    end
    for en in fieldnames(EvoParams)
        cfgdict["evo." * string(en)] = string(getfield(cfg.evo, en))
    end
    manifest = Dict{String, Any}(
        "schema_version" => SCHEMA_VERSION,
        "dataset_id" => dataset_id(experiment, seed, generations, cfg, src.commit),
        "experiment" => experiment,
        "environment_id" => experiment,
        "seed" => seed,
        "generation_start" => 1,
        "generation_end" => generations,
        "config_hash" => config_hash(cfg),
        "config" => cfgdict,
        "rng_type" => "MersenneTwister",
        "julia_version" => string(VERSION),
        "julia_threads" => Threads.nthreads(),
        "phase_definitions" => ["sense/think/act (parallel, Threads.@threads)",
                                 "moving_food", "eat", "scavenge (death)",
                                 "predation", "social (society)", "language",
                                 "lava", "age/death", "tick_increment"],
        "nearby_statistics" =>
            "start-of-tick among other alive agents; nearby_count within " *
            "effective_vision = genome.vision * vision_base; nearby_social_count " *
            "within social_radius; distances/means over effective-vision " *
            "neighbours; means are 0.0 when there is no neighbour; " *
            "nearby_min_distance is 0.0 when there is no neighbour",
        "row_count" => total_rows,
        "trajectory_count" => traj_count,
        "source_commit" => src.commit,
        "source_dirty" => src.dirty,
        "files" => [Dict("path" => fr.path, "rows" => fr.rows,
                         "bytes" => fr.bytes, "sha256" => fr.sha256)
                    for fr in file_records],
    )
    open(manifest_path, "w") do io
        TOML.print(io, manifest)
    end
    return manifest_path
end

# --- top-level driver ----------------------------------------------------

function run_export(; experiment, seed::Int, generations::Int, output::String,
                    n_dots=nothing, n_food=nothing, max_ticks=nothing,
                    social_radius=nothing, social_bonus=nothing, social_steal=nothing,
                    social_reward=nothing, comm_bonus=nothing)
    cfg = build_config(experiment; n_dots=n_dots, n_food=n_food, max_ticks=max_ticks,
        social_radius=social_radius, social_bonus=social_bonus, social_steal=social_steal,
        social_reward=social_reward, comm_bonus=comm_bonus)
    rng = MersenneTwister(seed)
    world = create_world(rng, cfg)

    ispath(output) && error("refusing to overwrite existing output path: $output")
    tmp = output * ".building-" * randstring(6)
    mkpath(tmp)
    total_rows = 0
    traj_count = 0
    file_records = NamedTuple[]
    try
        for g in 1:generations
            frames = TraceFrame[]
            obs = (w, f) -> push!(frames, f)
            for t in 1:cfg.max_ticks
                step_world!(world; observer=obs)
            end
            rows = build_generation_rows(world, frames, experiment, seed, g, experiment)
            sort!(rows, by = r -> (r.timestep, r.dot_id))
            mkpath(joinpath(tmp, "transitions"))
            gen_path = joinpath(tmp, "transitions", "generation_$(g).arrow")
            write_generation_arrow(gen_path, rows)
            total_rows += length(rows)
            traj_count += length(Set(r.trajectory_id for r in rows))
            push!(file_records,
                   (path = "transitions/generation_$(g).arrow",
                   rows = length(rows),
                   bytes = filesize(gen_path),
                   sha256 = sha256_file(gen_path)))
            next_generation!(world)
        end
        manifest_path = joinpath(tmp, "manifest.toml")
        write_manifest(manifest_path, experiment, seed, generations, cfg,
                       file_records, total_rows, traj_count)
        mv(tmp, output; force=false)
    catch e
        isdir(tmp) && rm(tmp; recursive=true)
        rethrow(e)
    end
    return output
end
