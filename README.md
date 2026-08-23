# dots-sim

![Julia](https://img.shields.io/badge/Julia-1.10%2B-9558B2?logo=julia&logoColor=white)
![Tests](https://github.com/wheevu/dots-sim/actions/workflows/ci.yml/badge.svg)
![status](https://img.shields.io/badge/status-M0%20complete-2ea44f)

*Tiny neural networks evolve inside increasingly questionable environments.*

I made stupid dots evolve brains. Then I gave them increasingly stupid problems.

The dots are tiny agents with eyes/sensors, a microscopic neural network, movement controls, energy, genes, and the ability to reproduce badly. Each generation, the survivors pass mutated brains to their children. Then we watch natural selection commit crimes.

## The brain (the serious part)

A dot brain is matrix multiplication. No training. No backprop. They are born stupid.

```
x -> W1 -> tanh -> W2 -> tanh -> actions
```

The entire brain:

```julia
function think(brain, sensors)
    hidden  = tanh.(brain.w1 * sensors  .+ brain.b1)
    actions = tanh.(brain.w2 * hidden   .+ brain.b2)
    return actions
end
```

Every dot, in every experiment, has the same fixed-size brain. Traits (speed, vision, metabolism, aggression) change what the sensors mean and how hard the outputs push, but the network never resizes.

Sensors (8): nearest-food angle (sin/cos), nearest-food distance, nearest-other-dot angle (sin/cos), distance to nearest wall, energy, and the broadcast signal of the nearest neighbor.

Actions (6): turn left, turn right, accelerate, eat, attack, broadcast signal.

The only optimizer is:

```
survive
reproduce
mutate
repeat
```

## The trait model

Genome traits are **multipliers around 1.0** (speed, vision, metabolism). The `SimConfig` holds the **physical baselines** (arena scale, idle burn rate, sensing radius). A newborn dot starts "average" and evolution perturbs the multipliers:

```
effective_speed = config.max_speed    * genome.speed
effective_vision = config.vision_base  * genome.vision   # limited radius (default 8)
idle_burn       = config.metabolism_base * genome.metabolism
                 + config.vision_cost    * genome.vision
```

Aggression is the exception: it is seeded per experiment (it is only meaningful once dots can attack), not as a neutral 1.0.

Metabolism is a genuine tradeoff, not a floor:

- **High metabolism**: converts food to energy more efficiently and moves more agilely.
- **Low metabolism**: burns almost nothing while idle.
- The optimum depends on how often a dot actually eats, so evolution gets a real axis to play with instead of "shrink to 0.2 forever."

## Then we escalate the stupidity

| Experiment | What breaks | File |
| --- | --- | --- |
| `eat_the_damn_food` | Learn to eat without face-planting a wall | `experiments/eat_the_damn_food.jl` |
| `lava_is_bad` | Red patches that kill; risk tolerance evolves | `experiments/lava_is_bad.jl` |
| `food_runs_away` | Food moves; dots must intercept, not chase | `experiments/food_runs_away.jl` |
| `other_dots_are_food` | Attack output; herbivores and predators emerge | `experiments/other_dots_are_food.jl` |
| `sex_was_a_mistake` | Genomes combine; crossover over body and brain | `experiments/sex_was_a_mistake.jl` |
| `society` | Signals exist; cooperation, deception, parasitism | `experiments/society.jl` |

Run any of them:

```bash
julia --project=. experiments/eat_the_damn_food.jl
```

## The sneaky serious part

Underneath the comedy this is real material: genetic algorithms, neuroevolution, mutation operators, crossover, selection pressure, population genetics, evolutionary stable strategies, emergent behavior, agent-based simulation, ecosystem dynamics, parallel simulation, and statistical analysis.

You can track best fitness over generations, population diversity, species clusters, genetic distance, average lifespan, predator/herbivore ratio, lineage survival, and brain complexity. Somewhere around generation 14,000, the dots may learn to lie.

## Milestone 0 status

The engine is implemented and tested headlessly (12-check suite, fitness demonstrably climbs across generations). All six experiments run, and the live Makie view is smoke-tested across the base, lava, signal, and predation branches.

Next, stop touching infrastructure and start making the little bastards produce **evidence of evolution**: fitness curves, trait distributions, and one glorious GIF showing generation-1 idiots versus generation-200 idiots.

## Structure

```
dots-sim/
├── src/
│   ├── Brain.jl        # the microscopic neural network
│   ├── Genome.jl       # brain + morphology (speed/vision/metabolism/aggression)
│   ├── Dot.jl          # the agent
│   ├── World.jl        # arena, sensing, physics, experiment toggles
│   ├── Evolution.jl    # selection, mutation, crossover
│   ├── Simulation.jl   # drive generations
│   └── DotsSim.jl      # module glue
├── experiments/        # one file per stupid problem (filenames stay stupid)
├── viz/
│   └── visualize.jl    # live Makie view (not loaded by the core module)
└── test/
    └── runtests.jl
```

## Dependencies

Julia 1.10+. Core stays lean: `StaticArrays`, `Random`, `LinearAlgebra`. Visualization adds `Makie` + `GLMakie`.

> Absolutely vile. Ship it.
