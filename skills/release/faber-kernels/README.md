# Shaped Compute Kernels & Devices

Most of a program is ordinary host code: parse input, decide, print. A few parts are arithmetic over large rectangular blocks of numbers, where the same operation applies to every element and the elements do not depend on each other. Faber writes those parts as **kernels**. A kernel is source code in the same language, compiled by the same compiler, and the *device* that runs it (CPU worker threads, an Apple GPU through Metal, an NVIDIA GPU through CUDA) is a run-time choice, not a rewrite. There is no separate shader language, no host-device glue layer, and no vendor toolkit in the source.

> This chapter covers the mental model: what a kernel may do, how shapes are checked, what the numbers mean on a device, and how to pick one. Individual forms live in Part II (`faber explain kernel`, `faber explain thread`, ...), and the performance reference in the language guide explains how to measure honestly. Load this chapter only for compute work; everything else in the book is host code.

## Host Code and Kernel Code

A kernel is a function with a different contract. It is declared with the `kernel` head instead of `fn`, it takes shaped data (`tensor<T, [N, M]>`, `vector`, `matrix`) and scalars, and it never performs host effects: no console, no files, no unbounded heap collections. The host *prepares inputs*, *launches* the kernel and *reads the result*; the kernel does arithmetic in between.

| | Host function (`fn`) | Kernel (`kernel`) |
| --- | --- | --- |
| Runs on | the host, one thread | lanes on a device (CPU workers or a GPU) |
| Data | any type | shaped numeric data and scalars |
| Effects | I/O, allocation, anything | none that touch the host |
| Called from | host or kernels | kernels; host code only if marked `@ public` |
| Output | `return` value | `return` value or a `mut` tensor parameter |

A kernel the host launches is marked `@ public`. An unmarked kernel is a *private helper* for other kernels: calling it from host code is refused (`E0683`), so the launch boundary is always visible in the source. The older spelling `@ kernel` before `fn` is still accepted, but `kernel` is canonical.

```fab reject=E0683
kernel twice(tensor<f32, [4]> x, mut tensor<f32, [4]> out) → void {
    for from x at [i] thread lane let v {
        out[[i]] ← v * 2.0
    }
}

main {
    let tensor<f32, [4]> x ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    mut tensor<f32, [4]> out ← tf32[4] {}
    twice(x, mut out)
}
```

## Lanes: One Element, One Worker

The core kernel statement is the lane loop. `for from x at [i] thread lane let v` visits every element of `x`, binds its coordinate to `i` and its value to `v`, and runs the body once per element, *in parallel*. Parallel here is a promise the compiler checks: it must be able to prove the iterations independent, which in practice means each lane writes only the output coordinate it owns. A body that cannot be proven independent is refused (`E0884`) rather than run with a data race.

Tensors are indexed by *coordinate*, written with double brackets: `out[[i]]` for one axis, `out[[r, c]]` for two. A coordinate that the compiler can prove inside the shape needs no run-time check.

```fab
import from "norma:console" let console

@ public
kernel saxpy<size N>(f32 a, tensor<f32, [N]> x, tensor<f32, [N]> y, mut tensor<f32, [N]> out) → void {
    for from x at [i] thread lane let xi {
        out[[i]] ← a * xi + y[[i]]
    }
}

main {
    let size N ← 5
    let tensor<f32, [size N]> x ← [1.0, 2.0, 3.0, 4.0, 5.0] ↦ tensor<f32, [size N]>
    let tensor<f32, [size N]> y ← [10.0, 10.0, 10.0, 10.0, 10.0] ↦ tensor<f32, [size N]>
    mut tensor<f32, [size N]> out ← tf32[N] {}

    saxpy(2.0, x, y, mut out)
    console.print("§"(out))
}
```

Four things in this program carry the whole model:

- `<size N>` is a **size generic**. The kernel is written once for any length and is specialized at each launch. The *same* `N` appears on `x`, `y` and `out`, which states, in the signature, that the three have equal length.
- `let size N ← 5` is a **size witness**: a run-time value that has been promised to be a size, so it may appear inside a tensor type. A plain `signed` never becomes a size by inference.
- `mut out` and the call-site `mut` mark the one tensor the kernel writes. Forgetting the marker at the call is an error (`E1550`), so the writer is visible where the kernel is launched.
- `tf32[N] {}` allocates a zero-filled `tensor<f32, [N]>`. `tf32` is the short spelling for an `f32` tensor.

The program prints `[12.0, 14.0, 16.0, 18.0, 20.0]`; in a verification run the CPU device and Metal printed the same values.

## Shapes Are Part of the Type

A shape is a list of extents, $[n_1, n_2, \dots]$, and a `tensor<T, S>` holds exactly $\prod_k n_k$ elements. The compiler treats a shape the way it treats an element type: operands that must agree and do not are rejected, never silently truncated. When the extents are known while compiling, a coordinate that can run past the end is a diagnostic (`E1168`); here the lanes walk four elements of `x`, but `y` has three:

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

When an extent is only known at run time (a size witness), the same rule is enforced at the launch: handing `saxpy` an `x` of length 5 and a `y` of length 4 stops the run with `tensor runtime shape mismatch: 4 != 5` instead of reading past the end. For 2-D data the coordinate has two parts, and a kernel may change the shape on the way through, so long as the signature says how:

```fab
import from "norma:console" let console

@ public
kernel transpose_scale<size R, size C>(tensor<f32, [R, C]> m, f32 k, mut tensor<f32, [C, R]> out) → void {
    for from m at [r, c] thread lane let v {
        out[[c, r]] ← v * k
    }
}

main {
    let size R ← 2
    let size C ← 3
    let tensor<f32, [size R, size C]> m ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] ↦ tensor<f32, [size R, size C]>
    mut tensor<f32, [size C, size R]> t ← tf32[C, R] {}

    transpose_scale(m, 10.0, mut t)
    console.print("§"(t))
}
```

Each lane writes the coordinate `[c, r]` that is a one-to-one rearrangement of its own `[r, c]`, which is why the writes cannot collide. The program prints `[10.0, 40.0, 20.0, 50.0, 30.0, 60.0]`: a tensor prints in row-major order, so this is the $3 \times 2$ result with rows $(10, 40)$, $(20, 50)$ and $(30, 60)$.

## Whole-Tensor Operations and Reductions

Many kernels need no explicit loop. Elementwise arithmetic between equal-shape tensors uses dedicated glyphs, because `*` between two tensors is deliberately refused (`E1282`: the elementwise product is `⊙`, and the contraction is `⋅`). Reductions are methods: `sum()`, `mean()`, and `max`/`min` along an axis with `axis n`. A kernel may *return* a result instead of filling an output, which is the natural form for a reduction:

```fab
import from "norma:console" let console

@ public
kernel energy<size N>(tensor<f32, [N]> x) → f32 {
    let tensor<f32, [N]> squares ← x ⊙ x
    return squares.sum()
}

@ public
kernel row_sums<size R, size C>(tensor<f32, [R, C]> grid) → tensor<f32, [R]> {
    return grid.sum(axis 1)
}

@ public
kernel col_sums<size R, size C>(tensor<f32, [R, C]> grid) → tensor<f32, [C]> {
    return grid.sum(axis 0)
}

main {
    let tensor<f32, [5]> x ← [1.0, 2.0, 3.0, 4.0, 5.0] ↦ tensor<f32, [5]>
    let tensor<f32, [2, 3]> grid ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] ↦ tensor<f32, [2, 3]>

    console.print("§"(energy(x)))
    console.print("§"(row_sums(grid)))
    console.print("§"(col_sums(grid)))
}
```

The kernel `energy` computes $\sum_i x_i^2 = 55$, and the program prints `55.0`, `[6.0, 15.0]` and `[5.0, 7.0, 9.0]`. Bind the intermediate (`squares`) before reducing it, as above: a reduction takes a tensor *local*.

A reduction adds in an order the runtime chooses, because a parallel sum is a tree rather than a left-to-right chain. Floating-point addition is not associative, so two correct runs can differ in the last bits. Judge results against a tolerance, not byte for byte.

### Neighbors Without Index Arithmetic

Stencil codes read each element's neighbors. Instead of computing offset indices, a kernel builds *shifted views* with an explicit rule for the boundary, then reads every view at the lane's own coordinate:

```fab
import from "norma:console" let console

@ public
kernel blur<size N>(tensor<f32, [N]> x, mut tensor<f32, [N]> out) → void {
    let tensor<f32, [N]> left ← x.shift([1]).edge<clamp>()
    let tensor<f32, [N]> right ← x.shift([-1]).edge<clamp>()
    for from x at [i] thread lane let c {
        out[[i]] ← (left[[i]] + c + right[[i]]) ÷ 3.0
    }
}

main {
    let size N ← 5
    let tensor<f32, [size N]> x ← [1.0, 2.0, 3.0, 4.0, 5.0] ↦ tensor<f32, [size N]>
    mut tensor<f32, [size N]> smooth ← tf32[N] {}

    blur(x, mut smooth)
    console.print("§"(smooth))
}
```

`edge<clamp>()` repeats the border value, so the first lane averages $(1 + 1 + 2)/3$ and the last averages $(4 + 5 + 5)/3$; `edge<wrap>()` makes the field periodic instead. The result is `[1.3333334, 2.0, 3.0, 4.0, 4.6666665]`. A view is not a copy, so it costs nothing until it is read.

## Numbers on a Device Are Not Host Numbers

Numeric meaning splits between host and kernel, deliberately. On the **host**, a floating-point expression is evaluated in `f64` and rounded *once*, when it is stored into its destination. Inside a **kernel**, every operation rounds at its own declared width, on every device including `--device cpu`. Take $(2^{24} + 0.5) + 0.5 - 2^{24}$ in `f32`. The exact value is $1$. With one rounding at the end the result is $1$, but rounding after each operation, with $\operatorname{fl}_{32}$ the nearest `f32`, gives

$$\operatorname{fl}_{32}\bigl(\operatorname{fl}_{32}\bigl(\operatorname{fl}_{32}(2^{24} + 0.5) + 0.5\bigr) - 2^{24}\bigr) = 0,$$

because $2^{24} + 0.5$ is not representable in `f32` and rounds back to $2^{24}$ each time.

```fab
import from "norma:console" let console

@ public
kernel lane_eval(tensor<f32, [1]> bigs, mut tensor<f32, [1]> out) → void {
    for from bigs at [i] thread lane let big {
        out[[i]] ← big + 0.5 + 0.5 - big
    }
}

main {
    let f32 big ← 16777216.0
    let f32 host ← big + 0.5 + 0.5 - big
    console.print("host: §"(host))

    let tensor<f32, [1]> bigs ← [16777216.0] ↦ tensor<f32, [1]>
    mut tensor<f32, [1]> out ← tf32[1] {}
    lane_eval(bigs, mut out)
    console.print("lane: §"(out[[0]]))
}
```

Run with `faber run --device cpu`, this prints `host: 1.0` and `lane: 0.0`. Neither is a bug: they are two documented rules. Two consequences follow. Never compare a kernel's result to a host computation byte for byte; use a tolerance that scales with the size of the data. And do not call a literal expression "a float" before it is stored: expressions over literals and `π` are exact, and round once into the width of the destination.

### Tiers: How Much Exactness to Trade

A kernel declares how much numeric freedom it grants the compiler. The tier word follows the parameter list:

| Declaration | Floats | Indexing |
| --- | --- | --- |
| `kernel f(...)` (default) | IEEE per operation; fused multiply-add and reordered reductions permitted | every unproven index checked |
| `kernel f(...) relaxed` | also approximate division and square root, fast transcendentals, flushed denormals, reassociation | as default |
| `kernel f(...) unsafe` | as `relaxed` | unproven checks may be removed; out of range is undefined |

Integer and decimal results are exact at every tier. `faber run --safe` (or `[device] safe = true`) lowers every kernel to the default tier, which is the way to confirm that a `relaxed` kernel has not changed the answer; `--deterministic` additionally forbids contraction and reduction reordering, so a run is reproducible bit for bit on one target. CUDA's default-tier transcendental functions meet documented error bounds but are not correctly rounded, and `--safe` does not change that.

```fab
import from "norma:console" let console

@ public
kernel ratio_default<size N>(tensor<f32, [N]> a, tensor<f32, [N]> b, mut tensor<f32, [N]> out) → void {
    for from a at [i] thread lane let x {
        out[[i]] ← x ÷ b[[i]] + x.sqrt()
    }
}

@ public
kernel ratio_relaxed<size N>(tensor<f32, [N]> a, tensor<f32, [N]> b, mut tensor<f32, [N]> out) relaxed → void {
    for from a at [i] thread lane let x {
        out[[i]] ← x ÷ b[[i]] + x.sqrt()
    }
}

main {
    let size N ← 4
    let tensor<f32, [size N]> a ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [size N]>
    let tensor<f32, [size N]> b ← [3.0, 7.0, 9.0, 11.0] ↦ tensor<f32, [size N]>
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
    console.print("within tolerance: §"(worst ≺ 0.001))
}
```

The program prints `within tolerance: true`. That is the right shape for tier work: one launch at the default tier as the reference, one at the tier being evaluated, and a comparison against a stated tolerance.

### Which Widths Run Where

Support for a numeric width depends on the device, and a missing width is refused *by name* rather than silently narrowed. `f64` kernels run on the CPU device and on CUDA; Metal has no native `f64` lane and refuses the kernel (`E_DEVICE_UNSUPPORTED`) with advice to select `--device cpu`. Host integer arithmetic is exact at any width, but device kernels are limited to 64-bit integers, and mixing float widths in one kernel expression is an error that asks for an explicit conversion:

```fab reject=E1183
@ public
kernel mix(f32 a, f64 b) → f32 {
    return a + b
}

main {
}
```

The kernels also reject a whole-tensor `←` into a `mut` tensor parameter (`E1561`): a kernel parameter is a device buffer, and `←` would try to re-point it. Write into it with the copy-into glyph `⇇` or with a lane loop.

```fab reject=E1561
@ public
kernel copy_over(tensor<f32, [4]> x, mut tensor<f32, [4]> out) → void {
    out ← x
}

main {
}
```

## Choosing a Device

The device is configuration, not source. `faber run` takes `--device`, and a `[device]` table in `faber.toml` sets a package default (the command line wins):

| Value | Runs kernels on | Notes |
| --- | --- | --- |
| `auto` | a GPU the machine offers | never selects the CPU; with no GPU, a kernel launch is refused |
| `cpu` | worker threads | `--threads N`; `--partitions N` splits one logical device |
| `metal` | an Apple GPU | needs a Metal host |
| `cuda` | an NVIDIA GPU | needs the NVIDIA driver (`libcuda`) and the `faber-emit-cuda` PTX emitter (no LLVM/`clang` toolchain on `PATH`); very old architectures are refused |
| `amd` | an AMD GPU through HIP | one partition; non-direct-HSACO kernels may invoke `clang` / `ld.lld` on `PATH` |

An explicit device request **never falls back**. Asking for `cuda` on a machine with no CUDA runtime stops with `E_DEVICE_UNAVAILABLE`, naming the device, rather than quietly running somewhere else. `faber targets` lists what the installed toolchain supports, `faber run --help` describes the options, and `faber check <path> --device cpu` builds the device image without running it and prints placement advice (informational, never an error).

When data should stay on the device between launches, put the launches in a `do device { ... } catch e { ... }` region. The region is checked: it may launch kernels but must not touch the host. Printing inside it, or reading a value the device computed (`c[[0]]`), is refused by name (`E0677`, `E0689`), and results stay resident until the host reads them after the region ends.

```fab
import from "norma:console" let console

@ public
kernel bump(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void {
    for from src at [i] thread lane let v {
        dst[[i]] ← v + 1.0
    }
}

main {
    let tensor<f32, [4]> a ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    mut tensor<f32, [4]> b ← tf32[4] {}
    mut tensor<f32, [4]> c ← tf32[4] {}

    do device {
        bump(a, mut b)
        bump(b, mut c)
    }
    catch err {
        panic "device fault"
    }
    console.print("§"(c))
}
```

The second launch reads the first launch's result without a round trip through the host, and the program prints `[3.0, 4.0, 5.0, 6.0]`. That is why the print sits after the region.

## Summary

| Question | Faber's answer |
| --- | --- |
| What is a kernel? | a `kernel` declaration over shaped data; `@ public` makes it launchable from host code (`E0683`) |
| Where is parallelism written? | `for from t at [i] thread lane let v`; independence is proven (`E0884`), not assumed |
| How are shapes checked? | in the type: known extents at compile time (`E1168`), size witnesses at launch |
| How do I write the output? | a `mut` tensor parameter marked `mut` at the call, or a returned value; never `←` onto a parameter (`E1561`) |
| Are kernel numbers host numbers? | no: host expressions round once at the store, kernel operations round per operation |
| How do I trade exactness for speed? | the tier word: default, `relaxed`, `unsafe`; `--safe` and `--deterministic` verify |
| Which device runs it? | `--device` or `[device]`; defaults to `cpu`, explicit GPU requests fail closed |

See `faber explain` for each form, the numerics paper for the full rationale behind per-operation rounding, and the types chapter for the numeric store policies that kernels share with the host.
