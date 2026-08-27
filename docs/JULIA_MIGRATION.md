# Julia-first migration ledger

The migration preserves historical Study 1 and Study 2 artifacts.
Each subsystem is retired only after a Julia implementation and focused tests exist.

| Subsystem | Julia owner | Python status |
| --- | --- | --- |
| Analysis aggregation | `research/src/Analysis.jl` | retired |
| Study orchestration | `research/study2.jl` | retired |
| Dataset contracts | `research/src/Contracts.jl` | retired |
| Dataset validation and splits | `research/src/Dataset.jl` | retired |
| Descriptors and metrics | `research/src/Research.jl`, `Scientific.jl` | retired |
| Baselines and retrieval | `research/src/Baselines.jl`, `Evaluation.jl` | retired |
| Figures | `research/src/Figures.jl`, `research/figures.jl` | retired |
| Scientific CLI orchestration | Julia research CLIs; Python retains model compatibility commands | retired |
| Models and training | PyTorch package | retained |

The retired Python analysis files are intentionally absent from the maintained backend package.
Historical model-output formats remain accepted only at the PyTorch boundary.

The remaining Python data files are model-bound adapters: they turn Arrow rows into PyTorch tensors and preserve checkpoint inference compatibility.
They do not own simulation semantics, split policy, descriptors, baselines, or scientific metrics.

The Python model backend remains intentionally untouched.
The next retirements require Arrow-based parity fixtures, not only unit tests over similar arrays.
