# Global flood: compiler and library gaps

Found while building the skeleton (2026-11-08, `peer/main` at `65fa3810c7`),
each by a probe that runs on `--device cpu` and `--device interpreter`. The
skeleton works around every one; the workaround is part of the solver
contract (`src/kernels.fab`, CONTRACT) until the gap is fixed. A fix makes
the workaround removable, not wrong. Keep this ledger current: add a row when
a new gap is found, mark it fixed with the commit that fixed it.

| ID | Gap | Evidence | Workaround here | Kind |
| --- | --- | --- | --- | --- |
| GF1 | The native CPU lane engine converts a negative `i32` to `f64` as unsigned: `-1 ↦ f64` is 4294967295.0 (zero- instead of sign-extension). The reference device is right. | Probe below: `--device cpu` prints `[1110.0, 4294967295120.0, 2121.0, 4294967294120.0]`, `--device interpreter` prints `[1110.0, -1090.0, 2121.0, -2079.0]`. Found as 64 of 192 seam faces failing `check_tables` on cpu only. | Integer tables are never negative (mirror codes 1..4). | miscompile |
| GF2 | Constructing a `vector` or class value inside a kernel body sends the kernel to the interpreted lane engine. | `info[ENGINE002] … kernel body construct statement`; vector-element tensors (`tensor<vector<f64, size 4>, …>`) also go there (`assignment to undeclared slot`). | Scalar f64 bodies; 3-vectors per component; state as four scalar planes (structure of arrays). | native gap |
| GF3 | Reductions (`reduce via max/sum`) run on the interpreted lane engine on cpu. | `info[ENGINE002] kernel wave_speed … kernel body slot carrier: Struct(…)`. | None; the CFL max and the diagnostics sums run interpreted. A hot-path cost at scale. | native gap |
| GF4 | A rank-2 reduction body may not read a second tensor: `b[[i, j]]` is `SEM010 reducta_body_effect` (`host_allocation`). Rank-1 bodies may read `b[i]`. | `faber check` on `return v * b[[i, j]]` in a rank-2 `reduce via sum`. | Write the per-cell value to a scratch plane in a lane kernel, then reduce the plane's own binder (one extra pass). | analysis gap |
| GF5 | An index by an imported `const i32` is not proven in range; a same-module const is. | `WARN033 unproven_kernel_index` on `prm[params.PRM_GRAVITY]`; none on `prm[LOCAL_K]`. | Read `prm` / `clock` slots into locals before the lane loop, so the checked read runs once per launch, not per lane. | analysis gap |
| GF6 | A kernel scalar parameter of an 8-byte type has no CPU device encoding. | `E_DEVICE_UNSUPPORTED … scalar parameter of 8-byte element type has no device encoding (only 32-bit scalars)`. | Run parameters live in an f64 tensor (`prm`, 32 slots), like the clock. | device gap |
| GF7 | A bodiless `@ unstable` kernel in a module the run imports fails the package's device analysis with no span. | `PKG001 nucleum_fragment_effect`, `span: <none>`, when `solver.fab`'s declarations sat in `kernels.fab`. | Declarations live in `solver.fab`, which nothing imports until each kernel is written. | analysis gap |
| GF8 | Integer arithmetic on a lane coordinate trips the integer-range prover. | `SEM008 nucleum_extent_unproven` / `nucleum_trapping_store` on `let i32 f ← i / p` (also numpy-bench gap 17). | Lane coordinates become `i ↦ f64`; integer results are stored with `↦ i32 via floor ⊥ 0`. | analysis gap |
| GF9 | `norma:math` has no `atan`, `atan2` or `acos`, and `f64` has no such methods. | `SEM004 unknown_method` on `x.atan()`; `lib/norma/src/math.fab` exports sin, cos, tan, exp, ln, log10, sqrt, pow. | `sphere.atan`, a binary64 series after two half-angle reductions. | library gap |
| GF10 | On `peer/main` the JIT host refuses vector-element tensors (`clif-jit declined: device value (tensor)`) and refuses to fall back to the interpreter. | Fixed on the `peer/sim-a2-flood-2` lane (`9a1a8aa2c4`), not merged at the time. | Scalar planes only (GF2 already requires them). | host gap |
| GF11 | In a kernel **without a lane loop** the native CPU engine mishandles the body three ways: (a) a direct `.sin()` / `.cos()` fails the program's device decomposition; (b) a value read back from a slot of a mut tensor after the same body stored to that tensor is silently wrong; (c) some plain slot-copy bodies are declined as a "shader function". Lane-looped sin/cos are bit-correct. | (a) `probe/readback.fab` on cpu: `E_DEVICE_NONE_ADMITTED … kernel decomposition failed: collection op ScalarMath(Sin) has no kernel plan`; (b) the first `kinematics` on cpu printed om/al slots equal to sin/cos of theta·0.4697 while theta itself (locals read before the stores) was bit-exact and the interpreter matched Python to 1e-14 (`probe/` + `reference/kinematics_probe.py`); (c) `probe/readback3.fab` on cpu: `ENGINE001 clif-jit declined the host half … shader function`. Control: `probe/sincos.fab` (lane loop) is bit-identical on both devices. | No-lane kernels (`advance`, `kinematics`) read every slot into locals before the first store, and their trig is the `sin64` / `cos64` Taylor series in `kernels.fab` (the `sphere.atan` pattern), never ScalarMath(Sin/Cos). Lane kernels keep `.sin()` / `.cos()`. | miscompile |
| GF12 | A lane kernel reading a tensor at an **arithmetic-derived index** (e.g. `((j ↦ f64) + 1.0) ↦ i32 via floor ⊥ 0` used as an index) is declined by the native CPU engine (`clif-jit declined … shader function`), so a per-neighbour stencil cannot shift-compute its indices. Table-sourced indices (a value read from an i32 table, used as-is, including table-of-table chains) are native (`fill_ghosts` proves it). | One-construct probes: `a[[i, sc_p1]]` and `a[[i, tab[[i, sc_p1]]]]` decline on cpu, run on reference; `let i32 mr ← tab[[i, j]]; a[[mr, mc]]` runs native. Found as `update` declining until every ±1 index became a table read. | `sphere.neighbour_tables` builds the six +/-1 panel coordinates as i32 tables (writes may use arithmetic); `rhs_x` / `rhs_y` / `combine` read every neighbour and face position through them. | native gap |
| GF13 | The native CPU engine binds at most **31 tensor buffers per kernel** and does not split a wider kernel: `kernel storage-buffer count 54 exceeds the 31-buffer binding maximum; the decomposition must split the body` (E_DEVICE_NONE_ADMITTED), or the whole run is declined as a "shader function" depending on shape. | A synthetic 54-parameter kernel fails with the message above; the first one-piece `update` (55 buffers) declined the run. | The stage is three kernels: `rhs_x`, `rhs_y` (the two axes of L(cur), 28 buffers each) and `combine` (the RK2 combination, Euler force, stage-2 friction and Coriolis, radial removal, dry clip; 33 buffers — under the limit with the flux planes it reads coming through the rhs planes). | native gap |
| GF14 | Passing **one tensor into two parameter slots of the same launch** when an earlier launch wrote it makes the device program builder declare the same dependency edge twice: `dependency edge LaunchId(..) → LaunchId(..) is declared more than once` (uncoded tool error, run refused). Aliasing without a prior writer is fine. | Minimal probe: `fill(mut t); twice(t, t, …)` fails; `twice(t, t, …)` alone runs. Found as first stage's `base A, cur A` (the PLAN launch graph's own shape) refusing the run. | First stage passes a device-made copy of the start state as `base` (`copy_plane` × 4 before `combine`; the copies are the build's, removable when fixed). | runtime bug |
| GF15 | A kernel whose parameters are **all mut tensors** (no read-only input) has no native CPU plan: `kernel ABI synthesis failed: indexed view kernel requires at least one input` (E_DEVICE_NONE_ADMITTED). The same refusal inside a host `fn` is masked as a `clif-jit declined … shader function` decline, hiding the real cause. The reference device runs it. | Probe below: `probe/noinput.fab` on cpu refuses with the message above, on `--device interpreter` prints `probe,2.0`. Found as `w2probe`'s `open_faces` (two mut planes, constant stores) declining the whole run, first as a bare "shader function" with no kernel named. | The kernel takes one read-only plane along (the bed) and stores `1.0 + 0.0 * bed`, exactly 1.0 for every finite bed. | native gap |

Design constraints met on the way (working as specified, recorded so nobody
re-tries them): a lane may not read another coordinate of a tensor it writes
(`SEM010 filum_independence_unproven: written_storage_neighbor_read`), so
ghost fill and RK stages are never in place; a lane over `[i, j]` may not
write `[i, j, k]` (`write_not_own_coordinate`), and a rank-3 lane cannot prove
a rank-2 shift-view read in range, so per-axis face data is two rank-2
planes, not one rank-3 tensor.

## GF15 probe

`probe/noinput.fab` (a kernel with only mut-tensor parameters; run it on
both devices):

```faber
@ public
kernel k<size R, size C>(mut tensor<f64, [R, C]> open_x, mut tensor<f64, [R, C]> open_y) → void {
    for from open_x at [i, j] thread lane let old {
        open_x[[i, j]] ← 1.0
        open_y[[i, j]] ← 1.0
    }
}

main {
    let size R ← 4
    let size C ← 4
    mut tensor<f64, [R, C]> ox ← tensor<f64, [R, C]> {}
    mut tensor<f64, [R, C]> oy ← tensor<f64, [R, C]> {}
    do device {
        k(mut ox, mut oy)
    }
    catch err {
        print "probe,fail"
    }
    print "probe,§"(ox.flatten()[0] + oy.flatten()[3])
}
```

## GF1 probe

```faber
@ public
kernel k<size H, size W>(tensor<i32, [H, W]> t, mut tensor<f64, [H, W]> out) → void {
    for from out at [i, j] thread lane let old {
        let i32 c ← t[[i, j]]
        mut f64 acc ← 0.0
        if c ≢ 0 {
            let f64 code ← c ↦ f64
            let f64 sign ← code ≻ 0.0 ✓ 1.0 ✗ -1.0
            mut f64 back ← 0.0
            if code.abs() ≡ 1.0 {
                back ← 1.0
            } else {
                back ← 2.0
            }
            acc ← code * 1000.0 + sign * 100.0 + back * 10.0 + (sign * 2.0 ≡ code ✓ 1.0 ✗ 0.0)
        }
        out[[i, j]] ← acc
    }
}

main {
    let size H ← 1
    let size W ← 4
    mut list<i32> tl ← []
    tl.append(1)
    tl.append(-1)
    tl.append(2)
    tl.append(-2)
    let tensor<i32, [H, W]> t ← tl ↦ tensor<i32, [H, W]>
    mut tensor<f64, [H, W]> o ← tensor<f64, [H, W]> {}
    do device {
        k(t, mut o)
    }
    catch err {
        print "fail"
    }
    print o.flatten()
}
```
