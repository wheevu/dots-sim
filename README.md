# dots-sim

![Julia](https://img.shields.io/badge/Julia-1.10%2B-9558B2?logo=julia&logoColor=white)
![Tests](https://github.com/wheevu/dots-sim/actions/workflows/ci.yml/badge.svg)
![status](https://img.shields.io/badge/status-M4%20language%20(nascent)-2ea44f)

*Tiny neural networks evolve inside increasingly questionable environments.*

I made stupid dots evolve brains. Then I gave them increasingly stupid problems.

The dots are tiny agents with eyes/sensors, a microscopic neural network, movement controls, energy, genes, and the ability to reproduce badly. Each generation, the survivors pass mutated brains to their children. Then we watch natural selection commit crimes.

## The brain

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
| `the_dots_discover_language` | Lewis signalling game; a whisper of a shared code | `experiments/the_dots_discover_language.jl` |

Run any of them:

```bash
julia --project=. experiments/eat_the_damn_food.jl
```

## The boring stuff

Underneath the comedy this is real material: genetic algorithms, neuroevolution, mutation operators, crossover, selection pressure, population genetics, evolutionary stable strategies, emergent behavior, agent-based simulation, ecosystem dynamics, parallel simulation, and statistical analysis.

You can track best fitness over generations, population diversity, species clusters, genetic distance, average lifespan, predator/herbivore ratio, lineage survival, and brain complexity. Somewhere around generation 14,000, the dots may learn to lie.

## Evidence (the bastards actually evolved)

Run `experiments/the_bastards_evolved.jl` and it drops five artifacts into `experiments/evidence/`. Here is the money shot:

<p align="center"><img src="experiments/evidence/evolution.gif" width=50%></p>

Watch it properly: the first half is generation 1, flailing. Then the title flips and generation 200 glides. That is not a cut. That is a few hundred rounds of "survive, reproduce, mutate, repeat."

Best and average fitness climb, because selection has nothing else to optimize:

![fitness over generations](experiments/evidence/fitness.png)

And the population's bodies change. These are the trait distributions of generation 1 (faint) overlaid on generation 200 (solid), for speed, vision, metabolism, and aggression.

In this food-only world aggression has no useful phenotype, so its spread is neutral drift rather than selection. Speed, vision, and metabolism are under real selection pressure, which is exactly why their distributions move and aggression's mostly doesn't.

![trait distributions: gen 1 vs gen 200](experiments/evidence/traits.png)

The same dots, a few hundred generations apart, side by side:

| generation 1 | generation 200 |
| --- | --- |
| ![generation 1](experiments/evidence/generation_1.png) | ![generation 200](experiments/evidence/generation_200.png) |

Nothing cheated. No gradients. No supervisor. Just a floor of food, a death sentence for standing still, and a mutation operator with commitment issues.

## Milestone 0 status

The engine is implemented and tested headlessly (12-check suite, fitness demonstrably climbs across generations). All six experiments run, and the live Makie view is smoke-tested across the base, lava, signal, and predation branches.

The evidence package is in: `experiments/the_bastards_evolved.jl` renders fitness curves, gen-1-vs-gen-N trait distributions, a per-tick evolution GIF, and stills. The visuals share one pastel theme (`viz/theme.jl`) across the live view and the evidence plots.

## M1 — the dots discover ecology

Turn predation on and the dots discover that some dots are food. `experiments/the_dots_discover_ecology.jl` tracks kills, food eaten, survivors, the predator fraction, and per-lineage diet across 600 generations:

![ecology: kills, predators, and lineage diet](experiments/evidence/ecology.png)

The dashed line marks the generation a lineage's diet tipped mostly to meat. What actually evolves is a violent equilibrium: across runs the population settles into a band where most survivors are predators and the kill count stays high, generation after generation. It is not the clean cowards-vs-bastards split the M1 sketch promised. The reason is structural and honest: grazing food is a free lunch, so even a killer keeps eating plants, which caps any lineage's meat fraction near 0.5, and the predation pressure is strong enough to wipe out rather than coexist with pure grazers. A real niche split would need a harder constraint (carnivores unable to graze, or much scarcer food), which is M1.5, not M1. Evolution did not make every number go up. It built a permanent war.

## M2 — the dots discover society

Turn signalling on in a food world and the dots invent politics. A dot cooperates by broadcasting a friendly signal and not attacking; it defects by attacking; a friendly signal paired with an attack is a lie. Two cooperators near each other share a synergy bonus; a defector robs any cooperator it meets. `experiments/the_dots_learn_to_lie.jl` runs 600 generations and watches the behaviour mix:

![society: cooperation, defection, and lies](experiments/evidence/society.png)

Cooperation appears first and spreads fast (synergy is worth more than grazing). Then the liars arrive: dots that signal friendly and attack anyway, robbing the trusting. Without memory, a lone cooperator is always exploited and cooperation dies in generation one. So the dots carry a grudge: each dot keeps its own memory of the bloodlines it has met and refuses to cooperate with a lineage that cheated it before (the grudge itself is not inherited; newborns start naive). That individual memory of bloodlines is what lets cooperation survive the invasion. The end state is not utopia and not war: a stable, mixed ecology of cooperators, honest aggressors, and a persistent fraction of liars.

How stable? `experiments/the_liars_wont_die.jl` pokes at the equilibrium directly: purge the liars, build a utopia of pure cooperators, inject 10% liars and watch them regrow across seeds; then do the reverse and watch cooperation survive a liar dystopia. The mixture returns in both directions. Deceit is not a phase the dots grew out of; it is part of the equilibrium. Somewhere around generation 14,000, the dots may learn to lie.

## M3 — the dots discover death

They age, they die, their bodies remain. Then somebody realizes the bodies are food. `experiments/the_dots_discover_death.jl` gives every dot an evolvable `longevity` gene with real upkeep (a body built to last costs more to run every tick), retires dots that outlive it, leaves the body behind holding whatever energy was left, and lets bodies rot. No new brain outputs were needed: a corpse just broadcasts `S_SIGNAL = -1`, the universal smell of death, and evolution has to decide whether that means flee or lunch.

![death: causes of death, evolved lifespan, the corpse economy, age distribution](experiments/evidence/death.png)

The arc: early generations die on schedule in droves and somebody discovers the dead are edible, with a brief feast era while corpses are everywhere. Then evolution notices that not dying is worth paying upkeep for. The mean longevity gene climbs from its starting 1.0 toward ~1.7, most dots now outlive the horizon, the corpse supply dries up, and scavenging settles into a lean permanent niche fed by the few who still starve. Evolution did not abolish death. It rationed it.

## M3.5 — the dots discover cannibalism

Turn predation and death on at once and the two experiments collide. When a killer's victim dies it leaves a carcass carrying body mass, so a predator can eat what it killed. A corpse holds energy, so killing becomes farming: you make the food, then you eat the food. `experiments/the_dots_discover_cannibalism.jl` runs 600 generations with both systems live:

![cannibalism: kills, corpse eaten, evolved aggression, meat share](experiments/evidence/cannibalism.png)

Predation is the engine: the aggression gene climbs from ~0.7 to saturate near the 3.0 ceiling, and kills are the steady currency of the world. Critically, corpses eaten tracks kills nearly one-for-one, meaning predators are not just killing - they are eating their own kills and the dead they leave behind. The subtle part: with abundant plants, corpse meat stays only a few percent of the total calorie budget. Cannibalism is a persistent, reliable niche, not the main dish. Evolution found a way to feed itself with violence, and it was not the cheapest way to feed, so it never fully took over.

## M4 — the dots discover language (a seed, not the flower)

Turn signalling on with no food and no predators, and the only thing left to do is talk. `experiments/the_dots_discover_language.jl` runs a Lewis signalling game: each tick the nearest two dots are paired, one is the speaker and one is the listener. The speaker is in one of two hidden states (energy parked high or low, a proxy for "safe" vs "needs help"); the listener can only see the speaker's broadcast, not its state. Both are paid a bonus only when the listener's reaction matches the speaker's actual state. A shared, decodable code is the only way to make money, so the selective pressure is exactly the classic language-evolution setup.

![language: mutual information and a stranger's decode accuracy](experiments/evidence/language.png)

And here is the honest part. In a population of fixed 8x8x6 brains broadcasting one continuous signal, the game gets stuck in the Lewis deadlock: listeners will not bother decoding until speakers reliably differ, and speakers will not bother differing until listeners decode. It escapes only weakly. Across a 900-generation run the dots develop a *detectable but fragile* shared signal: a stranger reading the broadcast decodes the speaker's hidden state at about 66% accuracy, against 50% for a coin flip, and the mutual information between state and signal settles near 0.08 bits (a clean code would be 1.0). Both states broadcast positive, just slightly apart, so the "vocabulary" is real but a whisper. Evolution did not invent a language. It invented the *beginning* of one, and the same tiny-brain limit that makes the rest of this repo funny is exactly what keeps the words from landing.

To push it past the whisper you would need to break the symmetry on purpose: discrete signal words instead of a continuous one, bigger brains, or a small speaker-honesty shaping term that rewards an informative broadcast directly. That is a different experiment. What is here is the honest baseline, and it is the right thing to measure before cheating the result.

## Behavioral representation learning

The offline pipeline exports society trajectories from Julia and trains compact PyTorch temporal encoders without strategy labels.
It includes leakage-safe splits, train-only normalization, sequence baselines, post-hoc probes, and reproducible run artifacts.

Start with `docs/representation-learning.md`.
The initial measured result is a bounded pilot, not a final scientific conclusion.

The first bounded pilot is now recorded in `docs/BEHAVIOR_REPRESENTATION_STUDY.md`.
It established seed-isolated held-out embeddings, but produced no cooperation or deception cases, so the central Society hypothesis remains unresolved.

Study 2 expanded the matrix to 16 seeds, four Society scenario families, and 10,240 trajectories.
It produced 4,021 honest-cooperator and 1,337 liar-labelled trajectories, but the descriptor-aligned model comparison is still incomplete.
See `docs/BEHAVIOR_REPRESENTATION_STUDY2.md`.

The research layer is now Julia-first: `research/` owns Arrow analysis, lifetime descriptors, dataset reports, leakage audits, PCA, regression metrics, aligned descriptor probes, retrieval, embedding diagnostics, and optional Makie figures.
It also owns baseline construction, seed splitting, shortcut diagnostics, lineage-distance analysis, and stable report aggregation.
Python remains the narrow PyTorch backend for model definitions, objectives, training, checkpoints, and embedding inference.

The migration is parity-first.
`research/src/Contracts.jl` is the shared scientific contract, and Python analysis code is not removed until Julia outputs match its fixture behavior.
The former Python analysis aggregator has now been retired; Julia's `Analysis.jl` is the maintained implementation.

```bash
julia --project=research research/analyze.jl report --dataset DATASET --output report.toml
julia --project=research research/evaluate.jl --dataset DATASET --embeddings EMBEDDINGS.arrow --output evaluation.toml
```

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
│   └── evidence/       # generated plots + GIF (run the_bastards_evolved.jl to refresh)
├── viz/
│   ├── visualize.jl    # live Makie view (not loaded by the core module)
│   └── theme.jl        # shared pastel palette for all visuals
└── test/
    └── runtests.jl
```

## Dependencies

Julia 1.10+. Core stays lean: `StaticArrays`, `Random`, `LinearAlgebra`. Visualization adds `Makie` + `GLMakie`.
