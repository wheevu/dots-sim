# Behavioral representation learning

The first experiment uses the M2 society profile from `the_dots_learn_to_lie.jl`, not the signal-only demo.
Julia remains the simulation and export layer.
Python reads immutable Arrow transitions, splits by seed or seed-lineage fallback, and fits normalization on training rows only.
Windows are created after splitting and never cross trajectory boundaries.

The primary encoder sees sensors, raw actions, energy, movement deltas, interaction events, and emitted signal.
It excludes lineage, experiment, generation, genome, absolute position, and nearby-agent summaries.
Continuous behavioral descriptors are primary evidence.
Fixed post-hoc categories live in `representation/configs/behavior_thresholds.toml`.

The frozen hypothesis is that self-supervised temporal embeddings recover useful behavioral structure without strategy labels.
Handcrafted lifetime summaries may win and must be reported.
If the hypothesis fails, preserve the run, identify missing information, run one targeted follow-up, and do not tune thresholds until separation appears.

Contrastive learning is deferred because same-trajectory windows are unsafe automatic negatives.
See SimTS, SIP-LDL, and SoftCLT: https://arxiv.org/abs/2303.18205, https://arxiv.org/abs/2312.11939, https://arxiv.org/abs/2312.16424.

```bash
python -m dots_repr export --experiment society --seed 1 --generations 2 --output data/society-1
python -m dots_repr validate data/society-1 --json
python -m dots_repr split data/society-1 --output splits.json --seed 0
python -m dots_repr train --config representation/configs/milestone1.toml --dataset data/society-1 --splits splits.json --runs-dir runs
```

No scientific run is committed yet.
The fixture, exporter smoke test, and CPU suite establish pipeline behavior only.
Lineage is an initial bloodline, not exact parentage, and social counters are per-agent credits rather than uniform pair-event counts.
