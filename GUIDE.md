# dots-sim

![Julia](https://img.shields.io/badge/Julia-1.10%2B-9558B2?logo=julia&logoColor=white)
![Tests](https://github.com/wheevu/dots-sim/actions/workflows/ci.yml/badge.svg)
![status](https://img.shields.io/badge/status-M4%20language%20(nascent)-2ea44f)

Tiny neural networks evolve inside increasingly questionable environments.

The dots have eight sensors, six actions, a fixed 8-node hidden layer, energy, mutable traits, and no backprop.
Selection is the optimizer.
Julia owns simulation, experiment semantics, trajectory export, and scientific analysis.
Python is restricted to PyTorch models, training, and checkpoints.

## Quickstart

Install Julia 1.10 or newer, then run the headless package tests:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

Run one of the visual experiments through the separate visualization environment:

```bash
julia --project=viz experiments/eat_the_damn_food.jl
```

Or use the package directly with an explicit seed:

```julia
using DotsSim

spec = experiment_spec("ecology"; n_dots=100, max_ticks=100)
result = run_headless(spec; seed=42, generations=20)
@show result.seed result.rng_type result.generations[end].metrics
```

## What the dots can ruin

| Milestone | Mechanic | Canonical protocol |
| --- | --- | --- |
| M0 | food, moving food, lava, sexual reproduction | `food-v1`, `moving-food-v1`, `lava-v1`, `sexual-v1` |
| M1 | plant food plus predation | `ecology-v1` |
| M2 | cooperation, robbery, deception, punishment, lineage trust | `society-v2` |
| M3 | aging, death, and body-mass corpses | `death-v2` |
| M3.5 | predation plus corpses | `cannibalism-v2` |
| M4 | two hidden states and continuous broadcasts | `m4-two-state-v2` |

Every canonical scenario is an `ExperimentSpec` in `src/Scenarios.jl`.
Experiment scripts and trajectory export consume those same specs, so a profile cannot quietly drift between a plot and a dataset.
Each spec has a stable SHA-256 hash that is included in evidence metadata.

## The brain

```text
sensors -> W1 -> tanh -> W2 -> tanh -> actions
```

Sensors describe food, another relevant dot, a wall, energy, and a broadcast signal.
Actions turn, accelerate, eat, attack, and broadcast.
Small accidental action values are ignored through configurable dead zones.

Genome traits multiply physical baselines from `SimConfig`:

```text
effective speed  = config.max_speed * genome.speed
effective vision = config.vision_base * genome.vision
idle burn        = config.metabolism_base * genome.metabolism
                 + config.vision_cost * genome.vision
```

## Correctness contracts

- A run requires an explicit seed and returns the seed, RNG type, evaluated generation metrics, and optional experiment-spec hash.
- `generations=N` returns evaluated generation N, never an unevaluated newborn generation N+1.
- Survival reward is applied once before both reporting and selection.
- Every tick snapshots sensing inputs and action intents before resolving effects.
- A single eat intent targets exactly one food item or corpse.
- Contested resources and equal combat credit use seeded randomized arbitration instead of slot order.
- Simultaneous attacks land from every attacker alive at the start of the tick, including mutual kills.
- A corpse contains configured body mass, independent of the victim's final energy balance.
- Age increments on a fatal tick and stops after death; lifespan death occurs at `age >= lifespan`.
- Society uses bounded partner matching by default and records opportunities separately from outcomes.
- M4 has exactly two hidden states, and sensing, rewards, traces, and analysis use the same speaker selection function.

Unsupported mechanic combinations fail during configuration instead of acquiring accidental double meanings.
The current exclusions are language with predation, Society, or death, plus Society with predation.

## Evidence

The repository keeps historical demo figures in `experiments/evidence/`.
They are useful visual checks, but old figures retain the semantics of the commit that generated them.
Current evidence should record the seed set, source state, generation count, protocol ID, and spec hash.

The language experiment now evaluates three evolutionary seeds, held-out-seed decoding, chance and label-permutation nulls, polarity-equivalent ROC-AUC, effect size, and mutual information at 4, 8, and 16 bins.
It samples one final observation per agent so per-tick autocorrelation is not treated as independent evidence.
The old single-run language figure is not evidence for the revised `m4-two-state-v2` protocol until regenerated.

Study 2 remains a pilot rather than a confirmatory result.
Its frozen matrix and existing negative findings are preserved, while fresh confirmatory data must wait for a separate Study 3 protocol freeze.

## Trajectory and representation pipeline

Export and verify an immutable Arrow dataset:

```bash
julia --project=trajectory trajectory/export_trajectories.jl export \
  --experiment society --seed 41 --generations 2 --output data/society-41
julia --project=trajectory trajectory/export_trajectories.jl verify \
  --dataset data/society-41
```

Strict mode refuses an unknown commit or dirty source tree.
Normal mode includes the dirty diff hash in dataset identity, so different source states cannot share an ID.
Schema v2 records persistent births and genomes, both parents, protocol and spec hashes, intent thresholds, social opportunities and outcomes, signal-source identity, runtime metadata, schema fingerprint, and file checksums.

Python consumes the Arrow contract without owning simulation semantics:

```bash
python3 -m pip install -e './representation[test]'
python3 -m pytest representation/tests
```

## Development

One command instantiates all four environments:

```bash
make setup
```

One command runs root, trajectory, research, and representation tests:

```bash
make test
```

`make verify` also checks the diff and compiles the Python sources.
CI covers Julia 1.10, 1.11, and 1.12 with one and four threads, compares deterministic replay hashes, tests every environment, and runs a real Julia-to-Python Arrow fixture.

The root environment contains only `StaticArrays` plus Julia standard libraries.
Makie and GLMakie live in `viz/`, Arrow lives in `trajectory/` and `research/`, and PyTorch lives in `representation/`.

## Repository map

```text
src/             Julia simulation package and canonical experiment specs
experiments/     milestone scripts and generated evidence
viz/             Makie environment and rendering
trajectory/      Arrow schema v2 exporter, verifier, and tests
research/        Julia descriptors, probes, retrieval, reports, and tests
representation/  narrow PyTorch training and checkpoint boundary
benchmarks/      BenchmarkTools harness for representative tick workloads
docs/            architecture, protocol, and representation-study notes
test/            core regression and replay tests
```

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) explains tick phases, module boundaries, identity, fitness, and reproducibility.
- [`docs/trajectory-schema.md`](docs/trajectory-schema.md) documents dataset identity, schema v2 semantics, and verification.
- [`docs/representation-learning.md`](docs/representation-learning.md) defines the Julia and Python boundary.
- [`docs/BEHAVIOR_REPRESENTATION_STUDY2.md`](docs/BEHAVIOR_REPRESENTATION_STUDY2.md) records the bounded Study 2 pilot and its remaining limits.

## Limits

Neighbor search is still quadratic, so independent seeds are the preferred unit of parallelism and large populations need a spatial index before serious scaling work.
Society trust is lineage-indexed perfect memory, not individual recognition or culture.
M4 signaling is genetically evolved coordination with no within-lifetime language learning.
The project does not claim stable ecological or social equilibria without explicit perturbation protocols and multi-seed evidence.

## License

MIT.
See [`LICENSE`](LICENSE).
