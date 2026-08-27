# dots-sim behavioral representation study

## Research question

Can self-supervised temporal encoders recover held-out social behavior from dot trajectories without strategy labels?

## Study status

This is a bounded pilot, not evidence of deception discovery.
The Society simulation mechanics were unchanged.

The executed pilot used seeds `4101`, `4102`, and `4103`, two generations, eight dots per run, ten ticks per generation, and the existing Society profile.
It produced 480 transition rows, 48 trajectories, and 24 `(seed, lineage)` groups.
The split was seed-isolated: 16 trajectories per train, validation, and test split.
The leakage audit reported zero overlapping trajectories and zero overlapping seed-lineage groups.

## Models and objective

The Transformer used 10,894 parameters and the GRU used 8,686 parameters.
Both used one CPU training epoch and the current masked sensor plus masked action objective.
The MLP, PCA, handcrafted, shuffled-control, early-life, cross-generation, genotype-aware, and fresh-seed studies were not executed in this pilot.

## Results

The test set contained 16 trajectories: 13 algorithmically labelled `aggressor` and 3 `other`.
No cooperative trajectories occurred, so the honest-cooperator versus liar question was undefined.
The cooperation-rate range was `[0.0, 0.0]`.

The Transformer linear probe reached accuracy `0.6875` and macro-F1 `0.6135`.
The GRU reached accuracy `0.8750` and macro-F1 `0.7949`.
These figures are descriptive pilot results, not a fair architecture comparison because the sample is tiny, imbalanced, and the model training was not replicated across three training seeds.

The strongest supported finding is that the current pipeline can produce seed-isolated held-out embeddings and detect the dominant aggressor/other split in this small sample.
The strongest negative finding is that this run contains no cooperation or deception signal, so it cannot test the central Society hypothesis.

## Interpretation and limitations

The primary hypothesis is unresolved.
The stronger claim that a Transformer beats raw or PCA features is unsupported.
The GRU outperformed the Transformer in this pilot, but this is not a robust model ranking.
The missing cooperation/deception events likely reflect insufficient generations, sparse interactions, or both.
The next permitted follow-up is a larger Society export with the same frozen thresholds and no model retuning.

Exact pipeline commits include `434010a`, `1407be2`, `9b97773`, `48a9b14`, `25c8e8e`, `3c2578a`, and `1d4045a`.
CPU execution used Python 3.11, PyTorch 2.10, and Julia 1.12.6 on macOS.
