# dots-sim

![Julia](https://img.shields.io/badge/Julia-1.10%2B-9558B2?logo=julia&logoColor=white)
[![Tests](https://github.com/wheevu/dots-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/wheevu/dots-sim/actions/workflows/ci.yml)

Tiny neural networks evolve inside increasingly questionable environments.

I made stupid dots evolve brains.
Then I gave them increasingly stupid problems and watched natural selection commit crimes.

<p align="center">
  <img src="experiments/evidence/evolution.gif" width="72%" alt="Generation one and generation 200 dots moving through the same food world">
</p>

## The bastards actually evolved

Every dot gets eight sensors, six actions, a fixed hidden layer, energy, mutable traits, and no backprop.
They are born stupid.
The only optimizer is survive, reproduce, mutate, repeat.

| Measured result | Observation |
| --- | --- |
| Food world | Fitness climbs and speed, vision, and metabolism move under selection |
| Death | Mean longevity rises from 1.0 toward roughly 1.7 |
| Cannibalism | Aggression saturates near 3.0 and corpses eaten tracks kills nearly one for one |
| Language | Stranger decode accuracy reaches about 66% against a 50% coin flip, with roughly 0.08 bits of mutual information |

The measured rows above are historical demo artifacts.
The revised two-state, held-out-seed protocol is implemented but its figures must be regenerated before those numbers are treated as current evidence.

<table>
  <tr>
    <td><img src="experiments/evidence/fitness.png" alt="Best and average fitness over generations"></td>
    <td><img src="experiments/evidence/traits.png" alt="Trait distributions at generation one and generation 200"></td>
  </tr>
  <tr>
    <td><img src="experiments/evidence/generation_1.png" alt="Dots at generation one"></td>
    <td><img src="experiments/evidence/generation_200.png" alt="Dots at generation 200"></td>
  </tr>
</table>

Nothing cheated.
No gradients, no supervisor, just a floor of food, a death sentence for standing still, and a mutation operator with commitment issues.

## Then we escalate the stupidity

<table>
  <tr>
    <td><img src="experiments/evidence/ecology.png" alt="Kills, predator share, and lineage diet across the ecology experiment"></td>
    <td><img src="experiments/evidence/society.png" alt="Cooperation, defection, and deception across the society experiment"></td>
  </tr>
  <tr>
    <td><img src="experiments/evidence/death.png" alt="Death causes, longevity, corpse economy, and age distribution"></td>
    <td><img src="experiments/evidence/cannibalism.png" alt="Kills, corpses eaten, aggression, and meat share"></td>
  </tr>
</table>

Predation produces a permanent war instead of the neat herbivore-versus-carnivore split I expected.
Cooperation survives because dots remember cheating bloodlines, and the liars keep coming back anyway.
Evolution does not abolish death.
It rations it.

## Baseline tick cost

The one-thread `step_world!` baseline is 4,284 ticks/s at 200 dots, 562 ticks/s at 1,000 dots, and 9.08 ticks/s at 10,000 dots on an Apple M1 with Julia 1.12.6.
The timed operation excludes world construction and uses no food or tracing.
See [`docs/benchmarks.md`](docs/benchmarks.md) for the harness and caveats.

The language experiment is the honest disappointment.
The dots develop a detectable shared signal, but the code stays fragile because speakers will not differentiate until listeners decode, and listeners will not decode until speakers differentiate.
They invented the beginning of a language, which is still more than I expected from an 8 by 8 by 6 brain.

![Mutual information and stranger decode accuracy in the language experiment](experiments/evidence/language.png)

## The boring stuff

Julia owns simulation and experiment semantics.
Python owns the narrow representation-learning backend.
Seeds, protocol IDs, hashes, replay digests, and recorded evidence keep the experiments inspectable.

[Run the experiments and read the correctness contracts](GUIDE.md).

- [Representation learning](docs/representation-learning.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Trajectory schema](docs/trajectory-schema.md)
- [Benchmarks](docs/benchmarks.md)
