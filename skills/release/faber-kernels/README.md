# Shaped Compute Kernels & Devices

Most of a program is ordinary host code: parse input, decide, write output. A few parts are arithmetic over large rectangular arrays of numbers where every element runs the same work independently. Faber writes those parts as **kernels** in the same language and compiler, choosing the execution device (`cpu`, `metal`, `cuda`, `amd`, or a multi-node cluster) at launch time rather than rewriting into a separate shader language.

> Individual constructs live in Part II (`faber explain kernel`, `faber explain thread`, `faber explain eligible`, ...). Load this chapter only for compute work; everything else in the guide is host code.

## Host Code and Kernel Code

A kernel uses the `kernel` declaration head (legacy `@ kernel fn` stays accepted), operates on shaped data (`tensor<T, [N, M]>`, `vector`, `matrix`) and scalars, and never performs host effects (no console, no files, no unbounded heap collections). Kernels may call other kernels and `pure static` helper functions.

| | Host function (`fn`) | Kernel (`kernel`) |
| --- | --- | --- |
| Runs on | host, one thread | parallel lanes on a device (CPU workers or GPU) |
| Data | any type | shaped numeric data and scalars |
| Effects | I/O, allocation, anything | pure device compute only |
| Called from | host or `pure static` from kernels | kernels; host code only if marked `@ public` |
| Output | `return` value | `return` value or `mut` tensor parameter |

An unmarked kernel is private to other kernels; launching it from host code is refused (`E0683`):

```fab reject=E0683
kernel twice(tensor<f32, [4]> x, mut tensor<f32, [4]> out) → void {
    for from x at [i] thread lane let v {
        out[[i]] ← v * 2.0
    }
}

main {
    let tensor<f32, [4]> x ↤ [1.0, 2.0, 3.0, 4.0]
    mut tensor<f32, [4]> out ← tf32[4] {}
    twice(x, mut out)
}
```

## Lanes: One Element, One Worker

`for from x at [i] thread lane let v` runs one lane per element in parallel. The compiler proves iteration independence (each lane writes only coordinates it owns) and rejects racy writes (`E0884`). Tensor coordinates use double brackets (`out[[i]]`, `out[[r, c]]`); coordinates proven inside the shape need no runtime check (unproven indices warn `W0053`, fixable with a ranged type or bounds guard).

```fab run
+++ faber
import from "norma:console"

@ public
kernel saxpy<size N>(f32 a, tensor<f32, [N]> x, tensor<f32, [N]> y, mut tensor<f32, [N]> out) → void {
    for from x at [i] thread lane let xi {
        out[[i]] ← a * xi + y[[i]]
    }
}

main {
    let size N ← 5
    let tensor<f32, [size N]> x ↤ [1.0, 2.0, 3.0, 4.0, 5.0]
    let tensor<f32, [size N]> y ↤ [10.0, 10.0, 10.0, 10.0, 10.0]
    mut tensor<f32, [size N]> out ← tf32[N] {}

    saxpy(2.0, x, y, mut out)
    console.out ⇇ "§\n"(out)
}

+++ text stdout
[12.0, 14.0, 16.0, 18.0, 20.0]
```

Key pieces: `<size N>` is a size generic enforcing equal extents across `x`, `y`, and `out`; `let size N ← 5` is a runtime size witness; `mut out` at the call site marks the written buffer (`E1550` if omitted); and `tf32[N] {}` allocates a zero-filled `tensor<f32, [N]>`.

## Shapes Are Part of the Type

A `tensor<T, [n_1, n_2, ...]>` holds $\prod_k n_k$ elements. Static mismatches fail at check time (`E1168`), and runtime witness mismatches stop at launch rather than silently truncating:

```fab reject=E1168
@ public
kernel add(tensor<f32, [4]> x, tensor<f32, [3]> y, mut tensor<f32, [4]> out) → void {
    for from x at [i] thread lane let v {
        out[[i]] ← v + y[[i]]
    }
}

main {
}
```

Rearranging coordinates (`out[[c, r]]`) is legal whenever the mapping is one-to-one:

```fab run
+++ faber
import from "norma:console"

@ public
kernel transpose_scale<size R, size C>(tensor<f32, [R, C]> m, f32 k, mut tensor<f32, [C, R]> out) → void {
    for from m at [r, c] thread lane let v {
        out[[c, r]] ← v * k
    }
}

main {
    let size R ← 2
    let size C ← 3
    let tensor<f32, [size R, size C]> m ↤ [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    mut tensor<f32, [size C, size R]> t ← tf32[C, R] {}

    transpose_scale(m, 10.0, mut t)
    console.out ⇇ "§\n"(t)
}

+++ text stdout
[10.0, 40.0, 20.0, 50.0, 30.0, 60.0]
```

## Whole-Tensor Operations, GEMV, Reductions, Scans, and Stencils

Plain `*` between two tensors is refused (`E1282`): write `⊙` for elementwise product and `⋅` for contraction/GEMV. Whole-tensor and structured ops include:

- **Contraction & fused GEMV (`⇇ ⋅`):** `y ⇇ w ⋅ x` lowers directly to fault-free GEMV, and multiple GEMVs sharing an input vector fuse across `f32`, `f16`, and `bf16` weights using a defined cross-lane reduction fold. Native `f16`/`bf16` dense tensors store at 2 B/element with zero-copy little-endian byte views and no redundant host zero-fill.
- **Elementwise & layout ops:** `fma(a, b, c)`, shaped comparisons `⊏ ⊑ ⊐ ⊒`, `permute`, `transpose`, `concat`, `argsort([axis k])`, and `topk<size K>([axis k])` returning `[values, indices]`.
- **Reductions & prefix scans:** `.sum([axis k])`, `.mean()`, `reduce via sum|max|min|product|all|any` (`∑`/`∏`/`∀`/`∃` + `∴`), carried-state `reduce ... carry init as acc` (ending paths with `return next` or `stop`), and `scan via sum|max|min ... from xs at [i] thread lane`.

```fab run
+++ faber
import from "norma:console"

@ public
kernel energy<size N>(tensor<f32, [N]> x) → f32 {
    let tensor<f32, [N]> squares ← x ⊙ x
    return squares.sum()
}

@ public
kernel matvec<size R, size C>(tensor<f32, [R, C]> w, tensor<f32, [C]> x, mut tensor<f32, [R]> y) → void {
    y ⇇ w ⋅ x
}

main {
    let tensor<f32, [5]> x ↤ [1.0, 2.0, 3.0, 4.0, 5.0]
    let tensor<f32, [2, 3]> grid ↤ [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let tensor<f32, [3]> v ↤ [1.0, 0.0, -1.0]
    mut tensor<f32, [2]> y ← tf32[2] {}

    matvec(grid, v, mut y)
    console.out ⇇ "§ § §\n"(energy(x), grid.sum(axis 1), y)
}

+++ text stdout
55.0 [6.0, 15.0] [-2.0, -2.0]
```

### Stencils Without Index Arithmetic

Build shifted views with an explicit boundary policy — `.edge<via clamp>()` repeats border elements and `.edge<via wrap>()` wraps periodically (`via` is required; omitting it is `E1575`):

```fab run
+++ faber
import from "norma:console"

@ public
kernel blur2d<size R, size C>(tensor<f32, [R, C]> src, mut tensor<f32, [R, C]> out) → void {
    let tensor<f32, [R, C]> left ← src.shift([0, 1]).edge<via clamp>()
    let tensor<f32, [R, C]> right ← src.shift([0, -1]).edge<via clamp>()
    for from src at [r, c] thread lane let cur {
        out[[r, c]] ← (left[[r, c]] + cur + right[[r, c]]) ÷ 3.0
    }
}

main {
    let tensor<f32, [2, 3]> grid ↤ [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    mut tensor<f32, [2, 3]> smooth ← tf32[2, 3] {}

    blur2d(grid, mut smooth)
    console.out ⇇ "§\n"(smooth.flatten())
}

+++ text stdout
[1.3333334, 2.0, 2.6666667, 4.3333335, 5.0, 5.6666665]
```

## Numbers on a Device Are Not Host Numbers

On the **host**, float expressions evaluate in `f64` and round once at the store. Inside a **kernel**, every operation rounds at its own declared width on every device including `cpu`. Take $(2^{24} + 0.5) + 0.5 - 2^{24}$ in `f32`:

$$\operatorname{fl}_{32}\bigl(\operatorname{fl}_{32}\bigl(\operatorname{fl}_{32}(2^{24} + 0.5) + 0.5\bigr) - 2^{24}\bigr) = 0,$$

whereas single-rounded host evaluation yields $1$:

```fab run
+++ faber
import from "norma:console"

@ public
kernel lane_eval(tensor<f32, [1]> bigs, mut tensor<f32, [1]> out) → void {
    for from bigs at [i] thread lane let big {
        out[[i]] ← big + 0.5 + 0.5 - big
    }
}

main {
    let f32 big ← 16777216.0
    let f32 host ← big + 0.5 + 0.5 - big
    console.out ⇇ "host: §\n"(host)

    let tensor<f32, [1]> bigs ↤ [16777216.0]
    mut tensor<f32, [1]> out ← tf32[1] {}
    lane_eval(bigs, mut out)
    console.out ⇇ "lane: §\n"(out[[0]])
}

+++ text stdout
host: 1.0
lane: 0.0
```

### Tiers, Widths, and In-Place Writes

| Declaration | Floats | Indexing |
| --- | --- | --- |
| `kernel f(...)` (default) | IEEE per operation; contraction and reordered reductions permitted | every unproven index checked (`W0053`) |
| `kernel f(...) relaxed` | approximate division/sqrt/transcendentals, flushed denormals, reassociation | as default |
| `kernel f(...) unsafe` | as `relaxed` | unproven checks may be removed |

`faber run --safe` lowers every kernel to default tier; `--deterministic` additionally forbids contraction and reduction reordering.

```fab run
+++ faber
import from "norma:console"

@ public
kernel ratio_default<size N>(tensor<f32, [N]> a, tensor<f32, [N]> b, mut tensor<f32, [N]> out) → void {
    for from a at [i] thread lane let x {
        out[[i]] ← x ÷ b[[i]] + √ x
    }
}

@ public
kernel ratio_relaxed<size N>(tensor<f32, [N]> a, tensor<f32, [N]> b, mut tensor<f32, [N]> out) relaxed → void {
    for from a at [i] thread lane let x {
        out[[i]] ← x ÷ b[[i]] + √ x
    }
}

main {
    let size N ← 4
    let tensor<f32, [size N]> a ↤ [1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [size N]> b ↤ [3.0, 7.0, 9.0, 11.0]
    mut tensor<f32, [size N]> exact ← tf32[N] {}
    mut tensor<f32, [size N]> fast ← tf32[N] {}

    ratio_default(a, b, mut exact)
    ratio_relaxed(a, b, mut fast)

    let tensor<f32, [size N]> gap ← (exact - fast).abs()
    mut f32 worst ← 0.0
    for from gap let g {
        if g ≻ worst {
            worst ← g
        }
    }
    console.out ⇇ "within tolerance: §\n"(worst ≺ 0.001)
}

+++ text stdout
within tolerance: true
```

`f64` runs on `cpu` and `cuda`, and is refused by name on Metal (`E_DEVICE_UNSUPPORTED`). Mixing float widths in one kernel expression is `E1183`, and rebinding a `mut` tensor parameter with `←` is `E1561` (use `⇇` or a lane loop):

```fab reject=E1183
@ public
kernel mix(f32 a, f64 b) → f32 {
    return a + b
}

main {
}
```

```fab reject=E1561
@ public
kernel copy_over(tensor<f32, [4]> x, mut tensor<f32, [4]> out) → void {
    out ← x
}

main {
}
```

## Devices, Regions, and Cluster Scaling

When `--device` is omitted (and `[device] device` is unset in `faber.toml`), kernels default to **`cpu`**. Explicit GPU requests **never silently fall back** (`E_DEVICE_UNAVAILABLE`):

| Value | Runs kernels on | Notes |
| --- | --- | --- |
| `cpu` *(default)* | host worker threads | `--threads N`, `--partitions N` |
| `metal` | Apple GPU | scales to 65,536 logical partitions via shared command queue & pipeline cache |
| `cuda` | NVIDIA GPU | driver (`libcuda`) + direct PTX emission; supports `--partitions N` |
| `amd` | AMD GPU (HIP) | ROCm/HIP backend |

For multi-node execution across an N-D device mesh with autonomous worker-side collectives (binomial-tree broadcast, mesh-ring AllGather), launch workers with `faber worker --config <FILE>` or `faber worker --join <HOST:PORT> --token-file <FILE>` and attach the coordinator via `faber run --cluster <TOPOLOGY|env> --partitions N`.

### Device, Batch, and Eligible Regions

- **`do device { ... } catch err { ... }`:** keeps tensors resident on device across launches and delivers steady-loop zero host allocation after iteration 1. Host effects or reads of device values inside the block are refused (`E0677`, `E0689`).
- **`do batch { ... } catch err { ... }`:** defers recoverable kernel fault delivery to `catch`; reading a device tensor inside the block warns `W0061` because it forces early synchronization.
- **`do eligible { ... }`:** grants placement permission for ordinary functions the compiler has proven device-eligible (paired with `--device-mode eligible`).
- Keep `W0062` clean when narrowing locals inside kernels: declare locals in their proven width rather than forcing extra runtime narrowing guards.

```fab run
+++ faber
import from "norma:console"

@ public
kernel bump(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void {
    for from src at [i] thread lane let v {
        dst[[i]] ← v + 1.0
    }
}

main {
    let tensor<f32, [4]> a ↤ [1.0, 2.0, 3.0, 4.0]
    mut tensor<f32, [4]> b ← tf32[4] {}
    mut tensor<f32, [4]> c ← tf32[4] {}

    do device {
        bump(a, mut b)
        bump(b, mut c)
    }
    catch err {
        panic "device fault"
    }
    console.out ⇇ "§\n"(c)
}

+++ text stdout
[3.0, 4.0, 5.0, 6.0]
```

## Summary

| Question | Faber's answer |
| --- | --- |
| What is a kernel? | `kernel` over shaped data; `@ public` allows host launch (`E0683`) |
| How are lanes and stencils written? | `for from t at [i] thread lane let v`; `t.shift([...]).edge<via clamp \| wrap>()` (`E1575`) |
| How do I write output buffers? | `out[[i]] ← v` or `out ⇇ expr` (e.g. fused GEMV `y ⇇ w ⋅ x`); never `out ← x` (`E1561`) |
| How do kernel floats differ? | per-operation rounding at declared width vs. host `f64` single rounding |
| How do I avoid host round-trips? | `do device { ... } catch err { ... }` keeps buffers resident (zero steady-loop host alloc) |
| Which device runs by default? | `cpu`; explicit `metal`/`cuda`/`amd` fail closed; `--partitions` & `--cluster` scale out |
