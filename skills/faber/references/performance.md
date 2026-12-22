# Performance: state the fact, then measure the emitted path

This is the canonical, verified performance reference for Faber source — host
and device. It states the source forms the compiler can use, the route rules
that decide more than the shape does, and the measured distance between the
shapes; numbers below trace to named corpus/session receipts and none
were re-measured for this file. Measurement rules use paired, interleaved, fresh
processes via `faber perf` and `case.toml [perf]`. Kernel tiers, device limits and launch syntax are
cross-linked from `SKILL.md`, `references/idioms.md`, and
`references/patterns.md`; loop spelling is `grammar/sources/source.fg`
(`itera_stmt`, `itera_clause`, `apud_clause`, `filum_clause`, `reducta_expr`).

## The one-line model

Faber's fast forms are source-level facts the compiler can use, not a promise
that every backend currently exploits them. The route (which executor runs the
loop) decides more than the source shape does; the shape decides whether the
compiler can prove the loop at all.

`.dot4` uses scalar lane expansion on the host and lowers to native device integer-dot instructions on GPU targets (PTX `dp4a`, NVPTX `idp4a`, AMDGCN `sdot4`/`udot4`, and Metal MSL helper).

## Route before shape

One kernel source runs on every route; the route is configuration, never
source (`--device NAME`, or a `[device]` table in `faber.toml`):

- `--device cpu --threads N` — CPU workers; `--partitions N` splits one
  logical device across partitions sharing the thread budget.
- `--device metal` / `--device cuda` — GPU devices; CUDA below `sm_80` is
  refused with a capability error.
- `--device interpreter` — the sequential oracle. Plain `faber run` refuses an
  interpreter landing (`E0051`/`E0052`, exit 69) instead of printing a
  slow number; only `--device interpreter` runs on it.
- Host programs build `-t rust --release` for the AOT path. CLIF-JIT is a
  correctness route: dense-float matmul takes an unboxed fast path and host
  scalar math calls `libm` directly, but general scalar codegen remains off
  rustc.

The MIR interpreter (`faber run --device interpreter`) is a
correctness oracle, never a performance row — runner/CLIF numbers quoted as
GPU claims are invalid by rule and wrong by 2-3 orders in the receipts. When a
kernel is the cost, route choice spans orders of magnitude: fusion-containment
at 256 particles ran 2.960 s on the sequential reference, 1.218 s on four CPU
threads, and 0.271 s on Metal; bio-md contacts ran 8.77 s as host Rust loops
and 3.89 ms as Metal lanes. CPU-device workers do scale lane-shaped work
(heat2d 4 workers = 2.57x its 1-worker time), but per-visit kernel sequences
stay launch-bound however many threads you add.

## Hot-loop pairs on the host

| Slower shape | Prefer | Cost reason and checked corpus exemplar |
|---|---|---|
| Computed offsets such as `values[3 * node + component]` | When data is a flat sequence, walk `for from values let value` directly; if the computation needs coordinates, state the range and index clearly. | A computed offset does not expose a simple relation to the collection's length and needs a checked read. The direct element binder avoids an element-index operation and is the only host form that currently emits no per-element index check. The contrast is in `corpus/reference/concept/performance-computed-index/performance-computed-index.fab`. |
| A sequential loop over independent work | `for … thread` when host work is independent; a lane `kernel` for numeric tensor work that should run on a device. | Parallel scheduling costs can outweigh a small loop; kernels keep tensor work in the device execution path instead of doing scalar host element traffic. The same map appears as sequential host, host-threaded, and kernel forms in `corpus/reference/concept/performance-host-thread-kernel/performance-host-thread-kernel.fab`. |
| Append into a dynamically growing result list | Declare the known capacity with `list<T, [N]>` when it is a real contract. | Dynamic append may grow storage and reallocate; a sized list exposes the capacity fact. See the reconciliation below — it is a size contract, not a reserve hint. Both append-built alternatives are in `corpus/reference/concept/performance-sized-list/performance-sized-list.fab`. |
| Call a small helper for every item in a hot loop | Inline only if measurements justify it; otherwise retain the abstraction. | A non-inlined call adds call overhead and can limit optimization, but inlining varies by compiler and backend. The helper and equivalent inlined arithmetic are paired in `corpus/reference/concept/performance-helper-hot-loop/performance-helper-hot-loop.fab`. |
| Host-threaded iteration over tensor elements | Use a lane kernel when the work is numeric tensor work and device placement is appropriate. | Host threading still performs host-side element work; a kernel maps independent coordinates to device lanes. Device dispatch is not free, so keep small work on the host. Both host-thread and kernel forms, alongside sequential host, are in `corpus/reference/concept/performance-host-thread-kernel/performance-host-thread-kernel.fab`. |

### Host lane list copies

On the Rust target, a host `for from src at [i] thread lane let v` whose
body is just `dst[i] ← v` can use the persistent worker pool for a scalar
list copy. The compiler must prove the source and destination disjoint and
checks that the destination is long enough before dispatch. Same-root or
unproved aliases, short destinations, handled loops, and other bodies keep
the sequential path; do not assume arbitrary lane arithmetic is parallel.
Small copies may not amortize scheduling. See
`corpus/behavior/thread-loop/host-list-copy/main.fab`.

MIR also extracts a conservative parallel-classified subset into host lane
launches: named lists or rank-one tensors (and tensor range slices evaluated
once), one coordinate, and supported scalar work ending in one indexed store.
Lane-indexed reads, staged scalar locals, and scalar captures are supported;
a broadcast read such as `other[0]`, bounded lists, and other computed sources
can fall back to ordinary lowering. Keep accesses lane-local when expressing
independent maps, but measure the actual route rather than assuming a launch.
See `corpus/reference/concept/host-lane-launch/direct-index.fab` and
`staged-scalar.fab`.

### Index checks and the plain-slice lowering

On the host, the direct element binder `for from xs let x` needs no source
index and is the form that emits no per-element index check. A computed index
is not a recognizable proof of bounds. Proven range chains over statically
shaped tensors now lower to plain slices: a rank-3-or-higher chain of proven
ranges over one dense source/destination pair, written as `for range` clauses
with no `at [...]` coordinates, no `thread lane`, and no `catch`, emits a
row-major linear binding with per-row plain slices and no per-element index
check; any unproven access declines to the checked fallback, which keeps the
Faber trap. This is the rank-three plain-slice lowering, and it is the
compiler-side fix for the old "host loops over tensor indexes" gap: the bio-md
Rust host path dropped from 0.809 s to 0.0258 s on RMSD (31.3x), 0.570 s to
0.0236 s on radius of gyration (24.1x), and 7.28 s to 0.756 s on contacts
(9.6x) in one paired 2026-11-24 session — beating serial Numba on RMSD
(0.0258 s against 0.032 s). The older Oct-28 receipts that measured the same
source 12-42x slower than Numba describe the tree before this lowering; do not
carry them forward as the current host cost. For lists, `for exclusive
xs.length()` with `xs[i]` is the intended explicit range/index form, but a
proven-but-checked access there is still a compiler finding to report, not a
reason to distort the source. Do not use `unsafe`, manual clamping, or a
different loop to hide a check; inspect generated output and report the site.

```fab
import from "norma:console"

main {
    let tf32[2, 2, 2] grid ← tf32[2, 2, 2] {}
    mut f32 total ← 0.0

    for exclusive 2, exclusive 2, exclusive 2 let i, j, k {
        total ← total + grid[[i, j, k]]
    }

    console.out ⇇ "§\n"(total)
}
```

### Sized lists: a capacity contract, not a reserve hint

`list<T, [N]>` (and the ranged `[lo ‥ hi]` forms) state a capacity
contract the checker and the runtime enforce. What they buy is workload
specific:

- Reservation removes reallocation: the counted list-append receipt went from
  18-21 reallocations to zero, and requested allocation bytes roughly halved.
- Wall time did not follow: the same receipt measured no-reservation/reserved
  medians of 1.023x (medium) and 0.659x (large) — "does not establish a
  consistent elapsed-time improvement". The earlier faber 1.18.1 pair in the
  table below measured the sized variant about 36% faster on its workload.
- A bounded capacity can also add shape guards: on native host targets the
  emitted append enforces the bound, and the scipy-fft check census found
  finite list ranges "add shape guards; do not use them as a reserve hint".

Write the size where the bound is a real invariant (a never-empty
`list<T, [1 … ∞]>` list also makes `first()` / `last()` non-optional); measure the
backend before claiming speed. The kernel-side extent fact — `size` generics —
is the always-on form (see Lane kernels below).

### Dated host measurements (faber 1.18.1 receipt)

The following historical measurements were made on macOS 27.0.1, Apple M5 Max,
with a branch-built `faber 1.18.1` from source commit `aea74f45` (release
build). They were not re-measured during this consolidation and predate the
plain-slice lowering; they are retained as the original pair receipts.

| Pair and engine | Input/work | Form A: 3 runs; median | Form B: 3 runs; median |
|---|---|---|---|
| Computed index vs direct binder — Rust release executable | 200,000 nodes × 3 components (600,000 list elements), 50 sum sweeps (30,000,000 element visits), checksum `8999985000000` | `values[3 * node + component]`: 0.024665 s, 0.024695 s, 0.024424 s; **median 0.024665 s** | `for from values let value`: 0.025701 s, 0.025668 s, 0.025036 s; **median 0.025668 s** |
| Dynamic append vs sized-list append — Rust release executable | 200,000 integers (`0 ‥ 199999`) appended and summed 50 times, checksum `999995000000` | unbounded `list<signed>`: 0.022833 s, 0.023296 s, 0.023249 s; **median 0.023249 s** | `list<signed, [200000]>`: 0.015161 s, 0.014722 s, 0.014899 s; **median 0.014899 s** |

These results are specific to those workloads and that machine. The direct
binder avoids the host element-index check, but its median was about 4% slower
in that Rust-release run, so the source fact is not a universal speed
guarantee. Two further workload-specific observations from the same study:
eliminating unnecessary copying changed a 32×8×8 Rust-release run from 3.80 s
to 0.171 s, and host `ref` parameters measurably paid in that workload (3.04 s
to 2.02 s at 64×16×16); cross-module inference remains open compiler work.

## Lane kernels

A device kernel is a `kernel` declaration (la `nucleum`); `for from t at [i]
thread lane` distributes tensor elements over lanes. The patterns below are
the verified shapes.

### One lane per element, one writer per coordinate

Every per-element pass is a lane loop whose body writes only its own
coordinate of the output tensor(s). The `thread` clause demands proven
iteration independence (`E0884` otherwise): each
lane writes storage the checker can attribute to its own coordinate. A
rank-matched lane may write at a permutation of its own bare coordinates
(`out[[p, i]]` for domain `[N, P]`, output `[P, N]`) — a bijective one-writer
proof at lane depth one, not arbitrary scatter. Writing several columns of one
rank-2 output from a rank-1 lane loop is refused
(`inconsistent_written_coordinate`), which forces the right shape: one rank-1
output tensor per column. For a per-element pass, use a `mut` tensor output.
bio-md contacts — one lane per pair, 250M pair-frames in 3.89 ms, exact, 96x
the best expert library — is this shape.

### Scalar reductions from entry kernels

A public entry kernel can return a scalar: for example,
`corpus/behavior/kernel-launch/scalar-energy-sum/main.fab` sums four squared
`f32` samples and expects `30.0`. This is not a blanket ABI refusal. On the C
profile, tensor grid reductions need a verified execution plan: the floating
`f32`/`f64` sum and product subset is supported, including term bodies with
read-only captures. C folds in fixed 1,024-lane blocks. Other forms have
separate limits: integer grid product is refused with `E1765` ("integer grid
product outside the C exact fold"); integer sum has a separate exact-fold
subset. `count`, `any`, and `all` grid reductions outside the floating subset
are refused with `E1765` ("grid reduction outside the C floating subset").
Floating max, min, argmax and argmin declarations can build when their plans
are verified; an entry kernel without a verified plan is refused with `E1765`
("kernel without a verified C grid-reduction execution plan"). Do not infer
that arbitrary argmax/argmin shapes or captured effects are supported: a
non-integer-index arg-extremum result (such as a rank-two coordinate tuple) is
refused with `E1765` ("grid arg-extremum result outside an integer index"). C
emission is served by the external `faber-emit-c` plugin.

The example expects `30.0`; check it after merge on the default route with
`faber corpus corpus/behavior --filter kernel-launch/scalar-energy-sum`.
That check does not establish an explicit device selection. Explicit CPU and
Metal selections remain unverified; a CPU result or fallback is not evidence
of Metal execution.

### Inner loops over known extents; bounds the compiler can place

Inside a lane, sequential work walks a declared range whose bound the checker
can prove: a `size` generic in the signature (`<size F, size N>`), a literal,
or a bound an enclosing `if` proves for an immutable binding. A range proven
ascending walks one direction with no step-sign test, an exclusive unit-step
range has no overflow guard, and Metal gets a counted, unrolled loop.
Measured on the same 32-step loop in a 960-lane kernel: literal bound 1.2 us
per launch, a `size` generic at a literal shape 1.2 us (the instance reads its
size as the literal), a guarded or immutable-copy bound 1.5 us, an unproven
bound 2.3 us. A mutable or converted copy of a guarded bound loses the guard's
floor. Strides are literal-step ranges: `for range p ‥ 960 step 32 let k` —
3.8 us in that measurement; a run-time positive step is
admitted and traps on a non-positive step before any iteration. Indexes the
checker cannot prove stay checked — `W0053`, one
compare per lane per access; bounding the index with a ranged type (such as `saturating<signed, 0 ‥ N>`) or
a bounded search removes the compare where it matters.

### Device-resident state: `do device`

State, parameters and step bookkeeping live in tensors on the device; the host
reads back on a schedule, not per step. `do device { … } catch err { … }` is a
checked device-resident region: kernel launches, entry-known loops and guards,
and no host effect, host call or allocation inside (refused by name);
`faber check --device <cpu|metal|cuda> <package>` prints each region's inputs, launches per iteration and
host-sync count. Kernel results stay on the device by default — residency is
the natural state. Reductions that feed control (a CFL max, dt) are `reduce
via …` lanes writing a device tensor, with a small no-lane kernel turning them
into the next step's value; nothing about the step decision crosses to the
host. The a2-flood ledger is the journey: 142.3 s with wait-per-commit became
59.6 s with in-flight command windows (2.4x, the largest single step), and
moving the 15-minute samples on-device — reductions and gauges computed in the
region, a few dozen numbers read back — took the solve to 57.5 s with GPU
utilization 0.952 and byte-identical depth output.

```fab
import from "norma:console"

@ public
kernel bump(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void {
    for from src at [i] thread lane let v {
        dst[[i]] ← v + 1.0
    }
}

main {
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [4]> a ↤ flat
    mut tensor<f32, [4]> b ← empty

    do device {
        bump(a, mut b)
    }
    catch err {
        panic "device fault"
    }

    console.out ⇇ "§\n"(b.flatten())
}
```

Inside `do batch { … } catch err { … }` (the deferred-fault block; legacy
`do all` is the same spelling slot), reading a tensor on the host after an
earlier launch in the same block wrote it triggers `W0061`
because it forces an early synchronization before the block exit.

### Math tiers: `kernel … relaxed`

Three ordered tiers: `kernel name(…) { … }` (default: checked indexing,
IEEE-correct floats, FMA contraction and reordered reductions allowed),
`kernel name(…) relaxed { … }` (adds approximate `/` and `sqrt`, fast
transcendentals, denormal flush, reassociation), and `kernel name(…) unsafe {
… }` (includes `relaxed`; may drop unproven index checks — out-of-range is
undefined). `faber run --safe` (or `build --safe`, `[device] safe = true`)
lowers every kernel to the default tier for a verification pass; keep that
receipt beside the fast one. Default-vs-relaxed is worth about 2x on a
division-heavy solver (a2-flood's own note, corroborated by drone-mission's
1.88-1.91x default-tier refresh). Integer and decimal results stay exact at
every tier, so integer kernels lose nothing by staying default. Do not use
`relaxed` to cover a reduction order: `relaxed` means approximate `/`, `sqrt`
and transcendentals, a different kind of inexactness (see the reduction-order
rule below).

### Stencil neighbors: `shift(...).edge<...>()` views

For a single-block whole-tensor elementwise kernel, the views can also be
consumed directly in a `⇇` expression, without materializing neighbor planes:
`dst ⇇ src.shift([1, -3]).edge<via wrap>() + src.shift([7, -11]).edge<via wrap>()`.
This supported shape includes runtime extents; see
`corpus/device/c4-shift-view-whole-tensor/src/main.fab`.

Neighbor reads are view reads at the lane's own coordinate:
`src.shift([0, -1]).edge<via clamp>()` (or `edge<via wrap>()` for periodic fields)
bound before the lane loop. The stencil radius is a constant the compiler
sees, a view read carries no bounds check, and computed boundary ghosts are
guard code on the lane coordinate — not a materialized halo. Do not call
`.materialize()` on shifted tensors just to read neighbors; materialize only
when the algorithm needs an independent copy. On the rust route a view of
built-in `shift` + `edge` layers reads through per-axis offset tables (other
view layers keep the slower per-element path). The chemical-diffusion A/B:
host-materialized planes at 604 ms fell to 19.4 ms with the runtime fixes and
18.4 ms as in-kernel views (serial Numba 1.67 ms on the same bar); on Metal
the view form is the only one that keeps the stencil on the device, and
whole-process wall went 1.7 s → 0.4 s. The whole a2-flood solver runs in this
shape end to end.

```fab
@ public
kernel smooth<size N>(tensor<f32, [N]> src, mut tensor<f32, [N]> dst) relaxed → void {
    let tensor<f32, [N]> left ← src.shift([1]).edge<via wrap>()
    let tensor<f32, [N]> right ← src.shift([-1]).edge<via wrap>()
    for from src at [i] thread lane let v {
        dst[[i]] ← (left[[i]] + right[[i]] + 2.0 * v) / 4.0
    }
}

main {
    pass
}
```

### Reductions and row operations are language forms

A sum, max, min, count or argmax over a tensor is `reduce via …` (or the
glyph heads `∑ ∏ ∀ ∃` with the compact body `∴ expr`; shapes in
`grammar/sources/source.fg` `reducta_expr`). The compiler turns it into a parallel tree
across the workgroup; a hand-split form leaves each lane a long chain of
dependent loads. An RMSNorm statistic over 960 values: `reduce via sum` plus a
960-lane apply runs in 4.1 us against 7.7 us for the hand-split partials.
Zero-start ranges have the sugar `reduce via sum inclusive 4` (=
`from 0 … 4`) and `exclusive n` (= `from 0 ‥ n` for positive n). Unlike explicit two-bound ranges, implied-zero ranges never descend: negative bounds and `exclusive 0` produce empty reductions, while `inclusive 0` visits 0 once. Empty `reduce via` reductions yield the operator identity, or `none` for `max`/`min`/`first`. Call-site `coalesce` after
a possibly-empty `max`/`min` is legal and canonical, filling only an empty
source without seeding the fold; `coalesce` on non-optional reductions (such
as `sum`) or inside the reduction clause is refused. Grouped reductions
(`per [key[i]]`) scale with the bucket count on Metal today — 256 buckets over
1.39M cells cost 2.8 ms against about 0.04 ms for one plain sum — so use few
buckets, or per-bucket plain sums for byte keys. A reduction order chosen by
the runtime (a split GEMV, a workgroup tree) is a different, equally valid
algorithm: judge it against an exact oracle at real shapes with a bound that
scales with the reduction length (about √n · 2⁻²⁴ · Σ|xᵢ| for f32), and check
route agreement relative to Σ|xᵢ|, not to the result.

```fab
import from "norma:console"

main {
    console.out ⇇ "§\n"(reduce via sum from 0 … 4)
    console.out ⇇ "§\n"(reduce via sum inclusive 4)
    console.out ⇇ "§\n"(reduce via sum exclusive 0)
}
```

Row operations likewise: `.softmax()`, `.rms_norm(...)`, `.layer_norm(...)`
own their parallel bodies (a row's statistics shared per workgroup when the
width divides it; a fixed fold order that any launch width computes
identically). Softmax at `[256, 49152]` went from 14.37 ms to 0.415 ms when
one workgroup owned each wide row — about 2x MLX. Never hand-split a softmax
or a norm to get speed. In a loop that runs a row operation every token,
copy it into a buffer allocated once (`out ⇇ x.softmax()` in the kernel, a
`mut` output at the call): a fresh result costs a fixed ~0.5 us per call.

For uncached causal GQA, use `q.attention<via causal>(k, v, 0.5)` in a
return-form kernel. Q has shape `[kv_heads, q_per_kv, seq, head_dim]`, K and
V `[kv_heads, seq, head_dim]`; the fused result is `[seq, hidden]`. The
scale is explicit and accepts literals, runtime `f32` parameters, or scalar arithmetic expressions in both uncached and cached forms.

For cached attention, use
`q.attention<via causal>(k, v, scale, valid_len, query_pos)`. K and V
have shape `[kv_heads, capacity, head_dim]`. The scale can be a runtime
`f32` parameter, and both `valid_len` and `query_pos` are runtime `i32`
arguments. For single-token decode, `valid_len = query_pos + 1`. In both
forms, omitted policy and `<via full>` fail closed at lowering until the
non-causal kernel is available.

### GEMV and GEMM are the `⇇ ⋅` glyph

A matrix × vector product is `y ⇇ w ⋅ x` (a kernel `mut` tensor parameter is
device storage, so the write is the copy-into `⇇`; a whole-tensor `←` there is
`E1561`), and a matrix product is `y ⇇ x ⋅ w`. The
compiler owns the parallel form — row tiles shared across a workgroup,
four-wide loads, a `simd_sum` reduction — and each body beats the hand-written
splits in the receipts (decode GEMVs 2.75 ms per token against 4.3 ms
hand-split; the output head at 527 GB/s). Several independent projections of
one input are plain glyph statements in one kernel (`q ⇇ wq ⋅ x`, `k ⇇ wk ⋅
x`, `v ⇇ wv ⋅ x`): on Metal, direct statically shaped f32 products into
distinct `mut` outputs share one launch — the plain form is 2.9x faster than
its old three-launch form with no weight-layout change, and within 4.5% of
hand-stacked weights. Do not stack weight buffers or hand-fuse split-K
partials to chase it. Before choosing a tile on a new target, count the
workgroups one launch gives at the shapes that matter and time with launches
serialized the way Faber runs them; a benchmark that lets independent
launches overlap favors large tiles that lose under Faber's dispatch.

For a one-row product with weights stored out-major `[N, K]`, write
`y ⇇ x ⋅ w.transpose()` (or bind the transposed view first). Single-device
Metal, CUDA, spanned CUDA, AMD, and CPU fold the view into the product without
a transpose temporary; spanned Metal (and WGSL) keep a separate transpose recipe.
This is a plan-dependent optimization, not a guarantee for every shape or target.
A transpose used by both a matmul and another consumer may instead be
materialized: the Metal stage-evidence case has three stages for that shared
view versus two for a folded transpose followed by an elementwise consumer.
Avoid sharing the view when it is not needed elsewhere, and inspect the plan
rather than assuming fusion (`corpus/device/companion-transpose-stages`).

### Launch cost and read-back cost

From the launch-cost receipts (2026-11-08, M5 Max, Metal): a dependent launch
costs 1.1-1.7 us whatever its lane count (1 to 49,152), dimensionality,
scalars or math; each extra buffer adds about 0.1 us; rotating kernels or
buffers adds almost nothing; composition is free (a decoder layer costs the
sum of its kernels, 151 us against 148.5 us). A small kernel that costs 3-12
us is spending that time in its own serial loops, not on launching — a
kernel with fewer lanes than the GPU has cores, each walking hundreds of
dependent loads, is latency-bound however few bytes it moves. Reads are the
expensive side: a Metal launch without a read is 1.5 us; launch + host read
is 152 us, a full GPU round trip per read. Count read-backs per step before
counting launches, batch step groups inside one `do device` region, keep
control values on the device, and compute what the host needs on the device
and read the small result.

## Data at the edges: bulk `via le`

Files enter and leave as bulk conversions, never per-element decode loops:

```text
let tensor<f32, [H, W]> elev ↤ fs.read_bytes(dir + "/elev.f32") via le
let list<b8> raw ↤ floats via le
```

The conversion is one typed pass over the buffer; the byte length must equal
`product(shape) · width` exactly. a2-flood's per-element decode loop measured
120.7 s where the bulk load sits inside an ~18 s debug-run wall; bio-md loads
120 MB in 30 ms — the fastest load of any variant in its comparison, Python
included; fusion's host input path fell 19.185 s → 4.296 s with identical GPU
time. Run-time extents are supported (a literal or an in-scope `size`
binding); the Rust emitter declines a `size` *parameter* or an expression
extent — read a local binding instead. The reverse encode
(`tensor ↦ list<b8> via le|be`) supports bulk conversion of tensors with
supported scalar element types on the runner, Rust and clif-jit. Vector element
types are refused (`E1426`); compute on the
device and read a small result instead.

## Numeric facts at the store

Math happens in the ether, and only at the store do boundary conditions apply.
A declared boundary is a compiler fact: where the fact settles the question the
check is not emitted; where the policy is mechanical the store is one
instruction family; where neither applies the compiler fails closed rather
than guessing.

- Kernel coordinates, lane binders, size reads, reduction coordinates and
  scans are `i32`; unsized `signed` in a kernel is `E0680`.
  Host `at [...]` coordinate binders are `trapping<signed, 0 ‥ E>`.
- Kernel legality admits unranged `trapping<f16|bf16|f32|f64>` cells, subject
  to target support; stores check finiteness. KIR can omit extremum NaN checks
  when both operands are proven finite, including trapping-cell reads and
  finite literals, while preserving signed-zero ordering. Do not assume an
  arbitrary intermediate remains finite. `saturating<float>` and ranged
  float cells remain refused in kernels.
- Integer counters that live in lanes are `wrapping` (or `i32`/`i64` where the
  range fits); long f32 sums use compensated accumulation; an f32 counter is
  exact to 2^24. A trapping store the range rule cannot prove is checked at
  run time and traps through the kernel's fault record; a proof removes the
  check. A constant that cannot fit is a build error
  (`E1069`), never a runtime trap.
- `i64`, `u64`, `wrapping<u64>`, `saturating<u64>` and `d64` are legal kernel
  values with per-target support (Metal carries them). `f64` is legal on the
  CPU device and CUDA (native binary64) and refused on Metal, WGSL, and AMD;
  implicit `f64` widening requires explicit conversion
  (`E1183`). Plan `f32` (or
  `d64`/`i64` where carried) from the start on the refusing targets.
- Ranged integer cells (`trapping<i32, 0 ‥ A>`, `saturating<u32, 0 ‥ 8>`,
  `wrapping<u32, 0 ‥ 5>`) are admitted in kernels and their policies are
  enforced in device lowering; ranged *float* cells are refused in kernels
  (`E0684`). On host targets, ranged integer
  stores run in the MIR interpreter, on `clif-jit` and in Rust, and ranged
  float stores run on `clif-jit` and in Rust; other executable targets decline
  by name (`E0986`). A range is applied once, at
  the store.
- Cross-policy stores need no conversion: a value of any integer policy stores
  into a cell and the destination's policy applies to the exact value
  (ruling 51, built). `↦` stays legal, and crossing number families (integer /
  decimal / float) still needs it. Narrow every counter only where the value's
  proven interval already fits the annotation — loop-guard facts are not
  inputs to the arithmetic proof, and an annotation the prover cannot read
  adds a guard (`W0062`), not a speedup.
- Host and kernel floats differ (ruling 2026-11-21): on the host a float
  expression computes in f64 and rounds once at the store; in kernels, on
  every device (`--device cpu` included), floats round at their declared width
  after each operation, with FMA and reduction reordering allowed at the
  default tier (`--deterministic` pins both) and results judged against the
  tolerance policy. Compare kernel output within tolerance, never byte for
  byte against a host-semantics value.
- Bit patterns are `bN` markers, never mathematical integers: moving the
  scipy-fft bit-reversal permutation to `b64` made repeated exact
  width/capability helpers disappear.

### The performance-lint family

`W0053` (unproven kernel index: one compare per lane per unproven access),
`W0061` (a host read inside `do batch`/`do all` of a tensor
an earlier launch in the same block wrote) and `W0062`
(narrowing annotation guard) are scoped to device-intent blocks — kernels,
`do device` and `do batch` — and stay silent in ordinary host code. Treat a
warning as a source-fact request: bound the index, move the read after the
block, or drop the annotation.

## Measuring honestly

- GPU numbers only come from real device paths. The runner and CLIF are
  oracles. Confirm the route by the absence of `E0051`/`E0052`; on the
  CPU device, check `--stats-file`'s native-versus-evaluator counters before
  trusting a number (a Cranelift decline is now refused loudly, not silent).
- Under `faber run --device <gpu> --stats`, read
  `device.runtime.gpu_launch_count`, `cpu_launch_count`, `launch_count`,
  `command_submit_count`, `blocking_wait_count` and `blocking_wait_ns` in the
  run artifact. `--stats` is not a neutral meter for launch-bound rows — it
  changes the pipeline; take speed ratios from unmetered whole-process wall
  and launch counts from `--stats`.
- `faber perf corpus/bench` and `faber perf corpus/bench-gpu` with
  `case.toml [perf]` are the package benchmarks; `faber perf --compare <base>
  <cand>` compares revisions. Ratios are observations and never gate.
- Pair and interleave: fresh processes, alternating order reversed on odd
  rounds, several passes (one pass can be wrong by a factor of five on a
  shared machine), power state recorded. Shared-host noise is ±15% (bio-md) —
  design the margin so the claim survives it.
- Measure a unit cost as a slope between two sizes, not one wall (a single
  small run is setup-dominated); time launch-sensitive shapes at `2ᵏ − 1`,
  `2ᵏ` and `2ᵏ + 1`, not only the round number; compare the wall, not the
  per-entry `--stats` sum, across builds.
- Kernel fault identity: an error that escapes a lane follows the kernel fault
  rule — the lowest failing lane's first throw site wins, identical at every
  thread count, delivered at loop completion to the enclosing catch or caller,
  or at the next host read or the `do batch` handler inside `do batch`. Writes
  from other lanes on a failing loop are unspecified.
- `return thread` ends the current lane but is refused as
  `E1037` until lowering supports it.
- `for … thread` marks independent host iteration; a direct host effect in a
  lane body (such as `print`) is refused (`unproved_call_effect`).
  `--threads N` runs kernels on CPU workers; `auto` is GPU-only. Metal/CUDA
  operation support is per target — check the chosen device and cite a checked
  corpus exemplar rather than assuming support.

## Checked corpus exemplars

All checks below used a branch-built `faber` binary; each returned `ok`:

- `corpus/reference/concept/performance-computed-index/performance-computed-index.fab` — computed index vs direct binder.
- `corpus/reference/concept/performance-helper-hot-loop/performance-helper-hot-loop.fab` — helper call vs inline body.
- `corpus/reference/concept/performance-sized-list/performance-sized-list.fab` — dynamic vs sized append-built lists.
- `corpus/reference/concept/performance-host-thread-kernel/performance-host-thread-kernel.fab` — sequential host vs host-thread vs lane kernel.
- `corpus/reference/concept/performance-fast-forms/performance.fab` — direct range and lane-kernel reference.

The exemplars are generated into the `full` and `public` corpus suites.
Spelling follows the live loop grammar in `grammar/sources/source.fg` and the
neighboring corpus.

## Where the rest lives

- `SKILL.md` — kernel declaration heads and tiers, `do device` legality,
  stencil view law.
- `references/idioms.md` — construct choice (reductions, glyphs, lockstep
  walks) before any loop.
- `grammar/sources/source.fg` — loop, range, scan and reduction grammar.
