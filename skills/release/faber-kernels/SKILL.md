---
name: faber-kernels
description: "Write shaped compute kernels, reductions, stencils, and choose CPU, GPU, or cluster devices."
---

# Kernels and shaped data

Load this skill for compute tasks. `kernel` is the canonical declaration head
(legacy `@ kernel fn` stays accepted); mark host-launchable kernels `@ public`
(calling an unmarked helper kernel from host code is `E0683`). Kernels take
shaped data (`tensor<T, [N, M]>`, `vector`, `matrix`) and scalars, and may call
`pure static` helper functions or private kernels, never host I/O or unbounded
heap collections. See `faber corpus search kernel` for complete examples.

```fab
import from "norma:console"

@ public
kernel floornum<size N>(tensor<f32, [N]> qs, mut tensor<i32, [N]> cells) → void {
    for from qs at [i] thread lane let q {
        cells[[i]] ← q ↦ i32 via floor ⊥ 0
    }
}

@ public
kernel matvec<size R, size C>(tensor<f32, [R, C]> w, tensor<f32, [C]> x, mut tensor<f32, [R]> y) → void {
    y ⇇ w ⋅ x
}

main {
    let tensor<f32, [5]> qs ↤ [2.9, -0.5, 7.0, 0.25, -2.7]
    mut tensor<i32, [5]> cells ← ti32[5] {}
    floornum(qs, mut cells)
    console.out ⇇ "floor: §\n"(cells)

    let tensor<f32, [2, 3]> w ↤ [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let tensor<f32, [3]> v ↤ [1.0, 0.0, -1.0]
    mut tensor<f32, [2]> y ← tf32[2] {}
    matvec(w, v, mut y)
    console.out ⇇ "gemv: §\n"(y)
}
```

## Operations, views, and reductions

- **Lane loops & output writes:** `for from t at [i] thread lane let v` runs
  one worker per element with compile-time independence proofs (`E0884`). Never
  rebind a `mut` tensor parameter with `←` (`E1561`); write elements with
  `out[[i]] ← v` or whole-tensor storage with `out ⇇ expr`.
- **Whole-tensor ops:** elementwise product `⊙`, contraction/GEMV `⋅` (`y ⇇ w ⋅ x`),
  elementwise shaped comparisons `⊏ ⊑ ⊐ ⊒`, `fma(a, b, c)`, `√ x`, `permute`,
  `transpose`, `concat`, `argsort([axis k])`, and `topk<size K>([axis k])`.
- **Stencils:** `x.shift([dr, dc]).edge<via clamp>()` or `.edge<via wrap>()`
  (the `via` word is required; omitting it is `E1575`).
- **Reductions & scans:** `reduce via sum|max|min|product|all|any from t` (or
  `∑`/`∏`/`∀`/`∃` with `∴ expr`), carried-state `reduce ... carry init as acc`
  (with `stop`), and prefix `scan via sum|max|min ... from t at [i] thread lane`.

## Devices, tiers, regions, and performance

Before benchmarking, optimizing or reporting kernel performance, read
`faber skill read faber BENCHMARKS.md`. Grade useful work against the
applicable hardware ceiling. Report kernel and end-to-end efficiency
separately and investigate results below yellow in production or research.

- **Device selection:** omitted `--device` defaults to **`cpu`** (`--threads N`,
  `--partitions N`). Explicit GPU devices are `--device metal`, `--device cuda`,
  and `--device amd` — explicit requests never silently fall back (`E_DEVICE_UNAVAILABLE`).
  Use `--cluster <file|env>` and `faber worker --join <host:port>` for multi-node
  device-mesh clusters.
- **Regions:**
  - `do device { … } catch e { … }`: keeps tensors resident on device across
    launches (steady loops run with zero host allocation after iteration 1);
    host effects or reads inside the block are refused (`E0677`, `E0689`).
  - `do batch { … } catch e { … }`: defers kernel fault delivery to `catch`;
    reading a device tensor inside the block warns `W0061` (forces sync).
  - `do eligible { … }`: permits device placement of compiler-proven eligible
    ordinary functions inside the block.
- **Fast paths & lints:**
  - Shared-input GEMV (`y ⇇ w ⋅ x`) fuses across `f32`, `f16`, and `bf16` with
    fault-free direct lowering and defined cross-lane reduction folds.
  - `f16`/`bf16` dense tensors store natively at 2 B/element with zero-copy
    little-endian byte views.
  - Keep `W0053` (unproven kernel index — bound with a ranged type or guard),
    `W0061` (sync inside `do batch`), and `W0062` (narrowing local guard) clean.
- **Tiers & widths:** default tier checks unproven indices and keeps IEEE
  per-op rounding (contraction/reordering allowed); `relaxed` adds approximate
  math; `unsafe` may elide unproven index checks. Verify with `--safe` and
  `--deterministic`. `f64` runs on CPU and CUDA, not Metal (`E_DEVICE_UNSUPPORTED`).
