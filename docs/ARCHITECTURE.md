# Architecture

## Scope

DotsSim is a Julia package for deterministic, generation-based neuroevolution experiments.
The core package owns configuration, agents, tick semantics, evolution, canonical scenarios, and run results.
Rendering, Arrow export, scientific analysis, and PyTorch training live in separate environments.

## Package boundary

| Area | Owner | Main files |
| --- | --- | --- |
| configuration and validation | core Julia package | `src/Config.jl` |
| world state and tick orchestration | core Julia package | `src/World.jl` |
| sensing and immutable intents | core Julia package | `src/Sensing.jl` |
| movement and upkeep | core Julia package | `src/Movement.jl` |
| resource contests | core Julia package | `src/Feeding.jl` |
| simultaneous combat | core Julia package | `src/Predation.jl` |
| Society matching and trust | core Julia package | `src/Society.jl` |
| M4 communication | core Julia package | `src/Language.jl` |
| death and corpses | core Julia package | `src/Mortality.jl` |
| trace frames and counters | core Julia package | `src/Tracing.jl` |
| selection and generation metrics | core Julia package | `src/Evolution.jl` |
| canonical protocols | core Julia package | `src/Scenarios.jl` |
| run orchestration and results | core Julia package | `src/Simulation.jl` |
| visualization | Julia visualization environment | `viz/` |
| Arrow export and provenance | Julia trajectory environment | `trajectory/` |
| descriptors and scientific metrics | Julia research environment | `research/` |
| tensors, encoders, and checkpoints | Python package | `representation/` |

The root project intentionally excludes Makie, Arrow, DataFrames, and PyTorch.

## Tick contract

`TICK_PHASES` is the machine-readable phase order:

1. snapshot
2. intent
3. movement
4. environment
5. resources
6. combat
7. social
8. communication
9. hazards
10. mortality
11. trace

`step_world!` creates a `TickSnapshot` containing positions, signals, energy, and alive state before any dot acts.
`build_intents` computes every sensor vector and action vector from that snapshot.
Later phases mutate the world, but they do not recompute intent after another dot has already acted.

Resource and combat phases use seeded random priorities when outcomes would otherwise depend on dot slot order.
An eat intent has one selected target and cannot consume both food and a corpse.
Combat accumulates damage from all start-alive attackers before applying deaths and kill rewards.

The tick writes typed events to `TickLedger`.
Current event types are `EatEvent`, `AttackEvent`, `KillEvent`, `SocialEvent`, `CommunicationEvent`, and `DeathEvent`.
Some lifetime counters remain on `Dot` for efficient generation summaries, so the ledger is not yet the sole bookkeeping source.

## Generation and fitness contract

`generation_metrics!` finalizes one generation.
It applies survival reward once, then calculates the same fitness values used by `next_generation!`.
After finalization, `step_world!` rejects further ticks until reproduction opens a new generation.

`run_simulation(config; seed, generations=N)` returns a `RunResult` whose world is evaluated generation N.
It does not create generation N+1 after the final metric.
Each `GenerationResult` contains generation number, elapsed ticks, population, alive count, best fitness, and average fitness.
If all dots die, the generation stops before `max_ticks`.

## Identity and heredity

`Dot.id` is a generation-local slot.
`birth_id` and `genome_id` are monotonically increasing within a run.
Every birth records `parent_a_id`, `parent_b_id`, and `birth_generation`.
Sexual offspring therefore retain both parents, while elite clones use parent A and a zero parent B.

`Genome.lineage` currently means founder clan identity.
It is used by Society trust and is not a complete ancestry representation.
The parent graph supports later genealogy analysis, but ancestry proportions and most-recent-common-ancestor metrics are not yet implemented.

## Scenario identity

`ExperimentSpec` contains an ID, scenario family, protocol version, hidden-state count, and validated `SimConfig`.
`spec_hash` hashes those values and the full evolutionary configuration.
Experiment scripts and trajectory export call `experiment_spec`, which prevents separately copied profiles from drifting.

M4 protocol `m4-two-state-v2` has two private states.
`signal_source` is shared by sensing, reward resolution, trace frames, and analysis-facing telemetry.
Language with death, Society, or predation is rejected because those combinations currently have conflicting target semantics.

## Determinism

The seed is required by run APIs and stored with the RNG type in `RunResult` and exported manifests.
World-level work is deterministic because random draws and mutating resolution remain serial.
CI replays the same scenario with one and four Julia threads and compares final-state SHA-256 digests.
Research batches should parallelize independent seeds rather than introduce nested parallelism inside a world.

Checkpoints serialize the complete typed `World`, including concrete RNG state, to a temporary file and atomically rename it into place.
`load_checkpoint` validates version, seed, generation, and tick metadata before returning the world.
`resume_simulation` continues from that exact state, while `run_seed_batch` provides stable-order independent seed execution with optional across-seed threading.

## Verification

`test/runtests.jl` covers final-generation fitness, age boundaries, corpse energy, single-target eating, contest arbitration, simultaneous attacks, social telemetry, M4 speaker consistency, trace passivity, feature combinations, numerical invariants, and persistent parent identity.
`test/replay_digest.jl` provides the cross-thread replay oracle.
The trajectory and research environments have independent test suites.
The representation suite validates Python model and checkpoint behavior, and CI exports a real Julia dataset before loading it through the Python tensor boundary.

## Known costs

Nearest-neighbor, social-radius, attack-radius, and trace-neighbor queries still scan the population.
Tick snapshots allocate position, signal, energy, and alive buffers.
Tracing avoids its counter snapshots when no observer is installed, but a spatial index and reusable buffers remain the next performance boundary.
The engine intentionally prefers explicit phase semantics over premature parallel mutation.
