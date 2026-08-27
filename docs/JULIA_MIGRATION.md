# Julia-first migration ledger

The migration preserves historical Study 1 and Study 2 artifacts.
Each subsystem is retired only after a Julia implementation and focused tests exist.

| Subsystem | Julia owner | Python status |
| --- | --- | --- |
| Analysis aggregation | `research/src/Analysis.jl` | retired |
| Dataset contracts | `research/src/Contracts.jl` | compatibility pending |
| Dataset validation and splits | `research/src/Dataset.jl` | compatibility pending |
| Descriptors and metrics | `research/src/Research.jl`, `Scientific.jl` | compatibility pending |
| Baselines and retrieval | `research/src/Baselines.jl`, `Evaluation.jl` | compatibility pending |
| Figures | `research/src/Figures.jl` | compatibility pending |
| Models and training | PyTorch package | retained |

The Python model backend remains intentionally untouched.
The next retirements require Arrow-based parity fixtures, not only unit tests over similar arrays.
