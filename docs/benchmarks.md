# Core tick benchmark

The benchmark measures one `step_world!` call with food, tracing, and optional mechanics disabled.
World construction is outside the timed expression.
The benchmark uses five samples and one evaluation per sample.

Measured on 2026-08-30 with Julia 1.12.6, Apple M1, macOS, one Julia thread, and the current working tree.
These numbers are a baseline for the pending spatial-index work, not a hardware-independent promise.

| dots | minimum ns/tick | ticks/s | allocations | bytes |
| ---: | ---: | ---: | ---: | ---: |
| 200 | 233,416 | 4,284 | 3,446 | 161,728 |
| 1,000 | 1,780,084 | 562 | 17,055 | 798,720 |
| 10,000 | 110,096,042 | 9.08 | 170,057 | 7,987,392 |

Re-run with:

```bash
julia --project=benchmarks benchmarks/step_world.jl
```

The script emits Julia-version, operating-system, architecture, thread count, timing, allocation, and throughput metadata as TOML.
