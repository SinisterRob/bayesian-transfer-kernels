# Initial Criterion baseline

Linux x86-64, Rust 1.100.1, optimized build. These estimates describe a single host. They are not CI thresholds.

| Operation | Criterion point estimate |
|---|---:|
| Gaussian update | 12.02 ns |
| Two-component robust update | 35.58 ns |
| Count-to-waiting rate transfer and one update | 1.42 ns |

Reproduce with `cargo bench --locked --bench transfer -- --warm-up-time 0.2 --measurement-time 1 --sample-size 30`.

## Multi-fidelity development baseline

The same command on Linux x86-64 with Rust 1.100.1 produced the following estimates. Training and querying are timed separately.

| Operation | Criterion point estimate |
|---|---:|
| Condition on 48 runs, two fidelities | 28.42 µs |
| One reference prediction from the conditioned model | 1.63 µs |
| Fit a control coefficient on 1,024 pairs | 8.65 µs |
