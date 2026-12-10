# Society Representation Study 2

## Diagnosis from Study 1

Study 1 used only three seeds, two generations, eight dots, and short trajectories.
Its test set had no cooperation or deception cases.
The Society mechanics also document that defection wins from generation one under the default reward structure.
The likely causes were insufficient evolutionary time, sparse repeated interactions, and a small population, not a missing representation model.

## Frozen protocol

The counts in this section describe the historical Study 2 export recorded by its original source commit.
They are retained for provenance and are not measurements of the current `society-v2` implementation.

The committed matrix is `representation/configs/study2_matrix.toml`.
It contains four legitimate Society parameter families: cooperation-favorable, neutral-mixed, defection-favorable, and high-interaction.
Each family has four independent seeds, 20 generations, 32 dots, 20 food items, and 100 ticks per generation.
The matrix was committed before data generation.

The generated dataset contains 1,001,007 rows, 10,240 trajectories, 16 seeds, 512 seed-lineage groups, and mean trajectory length 97.75 ticks.
The event totals are 1,725,942 cooperation interactions, 192,551 defection interactions, 133,627 deception interactions, and 222,166 attack attempts.
Post-hoc frozen labels contain 4,562 aggressors, 4,021 honest cooperators, 1,337 liars, and 320 other trajectories.

The split is seed-isolated with 11 training seeds, two validation seeds, and three test seeds.
The measured trajectory and seed-lineage overlap counts are zero.

## Preliminary model result

Transformer and GRU models were each trained with seeds 11, 22, and 33 using the same frozen split, normalization, 10,894 versus 8,686 parameters, and two epochs.
The current saved comparison reports a negative cooperation R2 proxy of -0.8043 for both architectures.
This proxy is intentionally not promoted to a scientific regression metric because it compares test predictions against a train-mean reference rather than a fitted descriptor regression probe.

Therefore Study 2 has achieved its primary data-viability goal, but has not yet earned a defensible claim that temporal representations beat raw, PCA, or handcrafted baselines.
The deception question is now answerable by sample count, but the complete descriptor-aligned probe, retrieval, objective-ablation, early-life, shortcut, temporal-shuffle, and fresh-seed analyses remain required.

## Evidence and limitations

Machine-readable dataset evidence is in `docs/evidence/study2_summary.json`.
Study 1 remains unchanged in `docs/BEHAVIOR_REPRESENTATION_STUDY.md`.
The dataset paths used for this run were local scratch paths and are not committed as binary artifacts.
The historical export used the Society semantics present at its source commit.
Current exports must record their source commit, dirty-tree hash, and experiment-spec hash before comparison.

## Julia-first consolidation

The follow-on research layer keeps PyTorch only where it is materially useful: model definitions, self-supervised objectives, training, checkpoints, and embedding inference.
Julia now owns the scientific data path and aligned evaluation primitives in `research/src/Research.jl`, `research/src/Scientific.jl`, and `research/src/Evaluation.jl`.
Dataset validation, split construction, raw/PCA/handcrafted baseline preparation, shortcut diagnostics, lineage comparisons, and aggregation are implemented in the same Julia layer.
This boundary avoids reimplementing automatic differentiation while keeping dataset interpretation, statistics, descriptors, PCA, regression, retrieval, and provenance in the simulator's native language.
