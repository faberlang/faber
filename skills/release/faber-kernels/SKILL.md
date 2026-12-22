---
name: faber-kernels
description: "Write shaped compute kernels and choose CPU or GPU devices."
---

# Kernels and shaped data

Load this skill only for compute tasks. `kernel` is the canonical declaration
head; legacy `@ kernel` before `fn` is also accepted. A kernel is not an
ordinary host function: host I/O and unbounded heap collections are not device
work. Keep input preparation and output handling on the host; use shaped
`tensor<T, [N, M]>`, `vector`, or `matrix` values in compute code and respect
shape and element types. See `faber corpus search kernel` for complete examples.

```fab
import from "norma:console" let console

kernel scale_default(f32 x) → f32 {
    return x * 2.0
}

@ public
kernel scale_relaxed(f32 x) relaxed → f32 {
    return x * 2.0
}

@ public
kernel scale_unsafe(f32 x) unsafe → f32 {
    return x * 2.0
}

fn tier_count() → signed {
    return 3
}

main {
    console.print("§"(tier_count()))
}
```

A shaped kernel launch takes a mutable output explicitly; this example
converts each lane and reads the result on the host:

```fab
import from "norma:console" let console

@ public
kernel floornum<size N>(tensor<f32, [N]> qs, mut tensor<i32, [N]> cells) → void {
    for from qs at [i] thread lane let q {
        cells[[i]] ← q ↦ i32 via floor ⊥ 0
    }
}

main {
    let list<f32, [7]> values ← [2.9, -0.5, 7.0, 0.25, -2.7, 31.999, 3000000000.0]
    let tensor<f32, [7]> qs ← values ↦ tensor<f32, [7]>
    mut tensor<i32, [7]> cells ← ti32[7] {}
    floornum(qs, mut cells)

    for exclusive 7 let k {
        console.print("§"(cells[[k]]))
    }
}
```

## Execution and operations

Select a supported device with `faber run --device cpu`, `--device metal`, or
`--device cuda`; hardware and build support differ. `faber targets` and
`faber run --help` describe the installed toolchain. `auto` is GPU-only;
choose CPU explicitly when no compatible GPU is present. Check the program
before running it. `for from tensor at [i] thread lane let value` describes a
lane walk; shaped reductions use `reduce via sum from tensor` (and `at` for
coordinates). Shape mismatches are not silently truncated. A host read of a
device result requires a synchronization boundary; avoid host operations
inside a device region. Use `do device { ... } catch e { ... }` only for
legal device-region operations.

The default kernel tier preserves checked indexing and IEEE-correct float math
(with permitted contraction/reordering). `relaxed` permits approximate math;
`unsafe` additionally permits removing unproven index checks where implemented.
`--safe` lowers tiers, but does not guarantee precise CUDA math. Device support
for numeric widths varies; e.g. `f64` is supported on CPU and CUDA, not Metal.

