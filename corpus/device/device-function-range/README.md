# Range loops in recipe-decomposed device functions

This fixture exercises a `for range 0 ‥ 3 let k` in an ordinary device-function
body, not inside `thread lane`. A matmul before the loop, three loop-carried
matmuls, and a final transpose form five ordered device kernels per function.
Both range forms produce `[16, 48, 17, 49]`, for ten kernels and eight output lines.

The decomposition pass specializes statically decidable integer/bool control flow
into a straight-line snapshot. Every surviving definition has a fresh local ID,
including promoted compiler temporaries, so separate iterations cannot share a
producer identity. Counter and carrier-overflow guards are evaluated on the
static path; their unused storage does not reach the emitter. Source MIR is not
mutated. The constructor and device emitters reconstruct the same snapshot.

Expansion is limited to 4096 block visits and 4096 surviving statements. Dynamic
branches, parameter/projected writes, non-collection calls and other unsupported
operations fail closed with a diagnostic recommending a statically bounded range
or a lane-form kernel. This is not host execution of a dynamic device loop, and
does not change the existing lane-form loop lowering.

Targeted build-machine proofs:

```sh
cargo test -p radix-mir --lib device_function_range_control_flow
cargo test -p faber --features interpreter --lib device_function_range_control_flow
```

The latter includes a Metal image/buffer-identity regression, a sequential-runner
output pin, and a physical Metal output comparison. The hardware comparison skips
when no Metal device is available; a skip is not a hardware proof.
