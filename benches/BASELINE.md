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

## README benchmark protocol

The [performance chart](../README.md#performance) reports Criterion median latencies from a separate run on an Intel Core i9-14900K with Linux x86-64 and Rust 1.100.1. The process ran on logical CPU 8 with 60 samples per kernel. The earlier tables above retain the original 30-sample estimates.

```bash
taskset -c 8 cargo bench --locked --bench transfer -- --warm-up-time 1 --measurement-time 3 --sample-size 60
```

Choose an available logical CPU on your host. Read `median.point_estimate` in nanoseconds from each `target/criterion/<kernel>/new/estimates.json`. The chart and table round each median to two decimal places in the displayed unit.

## Adaptive borrowing and conditioning

The three additions to the chart use the same pinned CPU, toolchain and settings in a separate run. The four tasks are the historical estimates from the borrowing example. Both integrations include posterior mixture construction and interval refinement under the default policy.

| Benchmark | Median |
|---|---:|
| `condition_linear_2x1` | 129.01 ns |
| `random_effects_4` | 108.23 µs |
| `normalized_power_4x4` | 155.40 µs |
