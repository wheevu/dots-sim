# Trajectory schema v2

## Dataset layout

An export directory contains Arrow transition files, `genealogy.arrow`, and `manifest.toml`.
The manifest records schema version `dots-repr-2`, dataset protocol version 2, file checksums, row counts, schema fingerprint, RNG type, seed, source state, Julia runtime metadata, and canonical experiment configuration.

`trajectory/export_trajectories.jl verify --dataset <dir>` checks the manifest, every declared checksum, the Arrow schema fingerprint, schema version values, and total row count.

`genealogy.arrow` is a compact one-row-per-birth table containing persistent birth and genome IDs, both parent IDs, birth generation, seed, and founder lineage.

## Identity

`trajectory_id` identifies one persistent birth in one evaluated generation under one dataset protocol.
It is computed once per agent-generation and reused for every row.

`birth_id` is persistent for an agent's life.
`dot_id` is only the generation-local slot and must not be used as genealogy.
`genome_id`, `parent_a_id`, `parent_b_id`, and `birth_generation` preserve the reproduction graph.

`environment_id` contains scenario family, protocol version, and a prefix of the full experiment-spec hash.
`dataset_id` also incorporates schema, seed, generation count, and source identity.

## Source identity

Strict mode refuses an unknown commit or a dirty worktree.
Normal mode records whether the tree is dirty and hashes tracked diff plus untracked file contents.
This prevents two dirty source states at the same commit from producing the same dataset ID.

## Event semantics

Event columns store per-row deltas derived from trace counters.
Society rows distinguish cooperation, ordinary defection, punishment, attempted deception, and successful robbery.
`social_opportunities_delta` is the denominator for behavioral rates and prevents absence of contact from being treated as a behavioral choice.

Eat intent, attack intent, and signal intent are thresholded binary decisions.
Raw action magnitudes remain in the action columns.
`cause` is an unsigned integer enum: 0 alive, 1 starvation, 2 killed, and 3 old age.

Language rows include `private_state` and `signal_source_birth_id`.
The source ID comes from the same pairing function used by the sensor and communication reward.

## Schema changes

Adding a column or changing a column's meaning requires a schema-version increment.
Changing a canonical scenario without changing its protocol version is forbidden because it would make prior evidence ambiguous.
Historical exports should remain paired with their original source commit and experiment-spec hash.
