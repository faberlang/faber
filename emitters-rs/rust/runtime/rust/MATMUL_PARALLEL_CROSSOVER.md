# Dense-float row-parallel crossover

The ignored runtime unit test `matmul_parallel_float_crossover_measurement` compares one-worker and row-parallel dense float kernels without depending on an application or benchmark fixture. It uses deterministic bounded f32/f64 inputs, checks complete outputs bit-for-bit before timing, includes result allocation, alternates serial/parallel order across seven samples, and reports medians. Worker count follows the runtime's normal availability cap and honors `OMP_NUM_THREADS`.

Run it in an optimized runtime build:

```sh
OMP_NUM_THREADS=4 cargo test --manifest-path runtime/rust/Cargo.toml \
  --release --lib matmul_parallel_float_crossover_measurement \
  -- --ignored --nocapture
```

The sample shapes vary product count, aspect ratio, and row count. This is a direct serial/parallel kernel comparison, not a NumPy or scenario-specific benchmark. One exploratory Apple M5 Max run with four workers yielded these f32 medians:

| Shape | Products | Serial | Parallel | Serial / parallel |
| --- | ---: | ---: | ---: | ---: |
| 64×64×64 | 262,144 | 8.8 µs | 48.5 µs | 0.18× |
| 96×96×96 | 884,736 | 29.5 µs | 68.8 µs | 0.43× |
| 128×128×128 | 2,097,152 | 94.4 µs | 75.3 µs | 1.25× |
| 192×192×192 | 7,077,888 | 314.8 µs | 135.2 µs | 2.33× |
| 256×256×256 | 16,777,216 | 601.0 µs | 236.0 µs | 2.55× |
| 16×256×256 | 1,048,576 | 46.2 µs | 50.4 µs | 0.92× |
| 64×128×256 | 2,097,152 | 90.7 µs | 73.0 µs | 1.24× |

Small shapes clearly lose to scoped-thread startup. The measured crossover varies with worker budget and shape, so the shared dispatch threshold is conservative: 16,000,000 products keeps lower-work calls serial while admitting the 256-cubed medium workload. The former 128,000,000-product threshold admitted only very large dense products. No dimensions are special-cased. Measurements are host-specific and exploratory; rerun before retuning.

Both float-specialized and generic parallel entry points use the same cutoff. Ascending-k accumulation, view/batch fallbacks, worker caps, output allocation, and scalar fallbacks are unchanged. Scenario verification and medium/large NumPy comparisons remain separate and validate every output element.
