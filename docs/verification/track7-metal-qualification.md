# Track 7 Metal and CPU KIR qualification (`#4463`)

> **Evidence posture:** This page records **executed** real Metal (`Apple M5 Max`) and CPU KIR qualification evidence for [`faberlang/faber#4463`](https://github.com/faberlang/faber/issues/4463), closing Track 7 (`#4401`) under Epic `#4374`. It strictly separates:
>
> 1. **Executed session-level KIR dispatch** (`SessionKernelDispatcher::dispatch_field_kir`) for the 8-cell ring transition field (`#4462`) and the filtered nested `Link` `argmax` winner kernel (`#4461`) on **real Metal** and **CPU KIR**;
> 2. **Authored Faber source admission boundaries** (where `i64` lane indices in `corpus/device/automaton-ring-kir/src/main.fab` are refused by Metal target requirements, and live mapping values remain refused on source emitters and non-lane device kernels); and
> 3. **Unqualified backends:** **CUDA, WGSL, and AMD are NOT qualified** by this report.
>
> When Metal hardware is absent or fails to open, the qualification test prints `METAL_HARDWARE_UNAVAILABLE` explicitly and returns without claiming a Metal hardware pass or silently falling back to CPU.

## Related contracts and evidence

- [`docs/design/domain-indexed-fields.md`](../design/domain-indexed-fields.md) — approved field layout, snapshot, masked-bridge, packed-word disjointness, and failure-phase contract (`#4439`).
- [`docs/design/function-space-targets.md`](../design/function-space-targets.md) — published finite function-space and Track 7 device admission/refusal matrix (`#4278`, `#4417`, `#4455`, `#4463`).
- [`docs/verification/automaton-ring-oracle.md`](./automaton-ring-oracle.md) — host oracle, `LastInputFastest` vs. Wolfram digit orientation, and snapshot-safe field reuse (`#4446`).
- [`docs/verification/space-conformance.md`](./space-conformance.md) — ordinary spaces, structured point axes, and finite function spaces.
- [`docs/verification/relation-calculus-conformance.md`](./relation-calculus-conformance.md) — Track 4 bounded relation calculus conformance and target refusals (`#4438`).

## Verification suites and toolchain

| Component | Source / binary | Revision / note |
| --- | --- | --- |
| Track 7 Metal + CPU KIR qualification test | [`crates/faber-device-tests/tests/device/track7_metal_qualification_test.rs`](../../crates/faber-device-tests/tests/device/track7_metal_qualification_test.rs) (wired in [`device_test.rs`](../../crates/faber-device-tests/tests/device/device_test.rs)) | Branch `peer/issue-4463` from `edc879fb6`; runs `MetalPrinter` (`emitters-rs/metal`) + `MetalRuntime<SystemMetalDriver>` and `ClifPrinter` + `CpuRuntime` through `SessionKernelDispatcher::dispatch_field_kir`. |
| Track 7 `#4462` CPU KIR unit test | [`crates/faber-device-runtime/src/device/automaton_ring_kir_test.rs`](../../crates/faber-device-runtime/src/device/automaton_ring_kir_test.rs) | Existing CPU KIR test at `edc879fb6`. |
| Track 7 `#4461` nested winner decoder | [`crates/faber-device-runtime/src/device/space_point_result.rs`](../../crates/faber-device-runtime/src/device/space_point_result.rs) | `VirtualPointResult::new_for_space` and `reconstruct_checked` exposed `pub` (zero behavior change) so `faber-device-tests` calls the production decoder directly. |
| Authored CLI probes | `target/debug/faber-bare` `1.46.0` (built at `cd5321ef2`, prior to `#4459`–`#4462`) | Host-only variant without linked external emitter plugins; `E1765` source-emitter preflight and `E1741` device refusals run in-process. `corpus/device/automaton-ring-kir` and `corpus/device/virtual-space-parity` do not use the new `#4459`–`#4462` surface directly, so CPU runs succeed on `faber-bare`. |

## Executed results: counts, device, launch coverage, transfers, and discrepancies

### 1. Session-level KIR dispatch (`track7_metal_qualification_test.rs`)

| Case | Target / device | Launch coverage (`workgroup × grid`) | Launches | Uploads (bytes) | Downloads (bytes) | In-loop doubling uploads / downloads | Discrepancies |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 8-cell ring transition field (`field<RuleBoard, point<Board>>`, `u8[65536]`) + partial-tile cover (`250/256`) | **Metal** (`Apple M5 Max`, `target="metal"`) | `ring_transition_init`: `96 × 683` (`65,568` threads, `32` guarded); `ring_double_step`: `96 × 683`; `ring_partial_tile_cover`: `64 × 4` (`256` threads, `6` guarded) | `init × 1`, `double × 8`, `cover × 1` | `5` (`132,608` B) | `5` (`197,888` B) | **`0` / `0`** (`reused_mirror=true` on all 8 rounds) | **`0`** across `65,536` gen-1, `65,536` gen-128, `65,536` gen-256, retained gen-1 snapshot, and `256` partial-tile slots |
| 8-cell ring transition field + partial-tile cover (parity leg) | **CPU KIR** (`CpuRuntime`, `target="cranelift"`) | Same (`96 × 683`, `96 × 683`, `64 × 4`) | `init × 1`, `double × 8`, `cover × 1` | `5` (`132,608` B) | `5` (`197,888` B) | **`0` / `0`** (`reused_mirror=true` on all 8 rounds) | **`0`** vs. independent scalar oracle AND **`0`** byte-for-byte vs. Metal |
| `#4461` filtered nested `Link = (Worker, Worker)` `argmax` winner (4 score tables) | **Metal** (`Apple M5 Max`, `target="metal"`) | `link_argmax_winner`: `1 × 1` | `4 × 1` | `3` / case (`24` B) | `1` / case (`4` B) | n/a | **`0`**: `unique_pos1→1` `(0,2)`, `unique_pos2→2` `(2,0)`, `tie_first_admitted→1` `(0,2)`, `holes_dominated→1` `(0,2)` |
| `#4461` filtered nested `Link = (Worker, Worker)` `argmax` winner (parity leg) | **CPU KIR** (`CpuRuntime`, `target="cranelift"`) | `link_argmax_winner`: `1 × 1` | `4 × 1` | `3` / case (`24` B) | `1` / case (`4` B) | n/a | **`0`** vs. expected nested `point<Link>` AND **`0`** vs. Metal |

All ring checks enforce zero silent fallback: `receipt.old_path.is_empty()` and `receipt.kir_not_yet.is_empty()`, with exact backend strings (`"metal"` on Metal, `"cranelift"` on CPU KIR).

**Named rule orientation pins verified on both Metal and CPU KIR (`LastInputFastest` vs. Wolfram):**

- **Rule 110** (`Rule[118]`, Wolfram `110`): gen-256 checksum **`35,190`**.
- **Shift-left** (`Rule[85]`, Wolfram `170`): gen-1 `Board[1] → 2` (retained in snapshot after all 8 swaps), gen-256 `Board[1] → 1`, gen-256 checksum **`32,640`**.
- **Shift-right** (`Rule[15]`, Wolfram `240`): gen-1 `Board[1] → 128`, gen-256 `Board[1] → 1`.
- **Identity** (`Rule[51]`, Wolfram `204`) and **constants** (`Rule[0]`, `Rule[255]`): verified for all `256` boards at gen 1 and gen 256.
- **Partial-tile unique coverage:** slots `0‥250` match input `0‥250` with `hits[i] ≡ 1`; trailing excess slots `250‥256` stay untouched at sentinel `0xAA` and `hits[i] ≡ 0`.

### 2. Authored corpus CLI runs (`faber-bare` `1.46.0`, `--device cpu`)

| Corpus package | stdout | Launches (`cpu` / `gpu`) | Uploads (bytes) | Downloads (bytes) | Device cleared / peak allocated | `wall_ms` | `old_path` / `not_yet` |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| [`corpus/device/automaton-ring-kir`](../../corpus/device/automaton-ring-kir/src/main.fab) | `65536 65536 35190 32640 250` | `11` / `0` (`k0×1`, `k1×8`, `k2×1`, `k3×1`) | `3` (`1,536` B) | `28` (`132,352` B) | `196,608` B / `4,392,448` B | `10,939` | none |
| [`corpus/device/virtual-space-parity`](../../corpus/device/virtual-space-parity/src/main.fab) | Matches golden (`writes`, `nested`, `generic`, `sum: 624`, `f32: 156.0`, `winner_patch: 8 4 256`, `winner_tied: -4 3`, `group_row: 1 -1 0`, `group_col: 2 0 0`, `large: 1000`) | `22` / `0` (11 KIR entries × 2) | `2` (`96` B) | `17` (`196` B) | — / `4,203,092` B | `280` | `None` / `None` |

### 3. Resident device payload

| Structure | Backing element / shape | Resident byte cost | Notes |
| --- | --- | ---: | --- |
| Single ring transition table (`field<RuleBoard, point<Board>>`) | `u8[65536]` (compact, no mask) | **`65,536` B** (`64` KiB) | `256/256` canonical `u8` ordinals (`0` unused bit patterns) |
| Double-buffer ping-pong working set (`buf_a`, `buf_b`) | `2 × u8[65536]` | **`131,072` B** (`128` KiB) | Zero host downloads or re-uploads during all 8 doubling rounds |
| Partial-tile subset cover (`src`, `dst`, `hits`) | `u8[256]`, `u8[256]`, `u32[256]` | **`1,536` B** | `256 + 256 + 1,024` B |
| `#4461` nested `Link` `argmax` winner (`scores`, `mask`, `out_pos`) | `i32[4]`, `u8[4]`, `u32[1]` | **`24` B** | `16 + 4 + 4` B; winner decoded on host via `VirtualPointResult` |

## Direct KIR and MSL text inspection

All four Metal kernels emitted by `faber_emit_metal::kir::MetalPrinter` were read directly as text and asserted for exact buffer widths, bounds guards, and absence of wide buffers (`device [const] ulong*` / `device [const] long*`), `float`, `double`, or runtime FFI (`faber_`) calls.

### `kir_ring_double_step` (MSL excerpt)

```metal
kernel void kir_ring_double_step(
    device const uchar* b_b0 [[buffer(0)]],
    device uchar* b_b1 [[buffer(1)]],
    device atomic_uint* kir_fault [[buffer(2)]],
    uint3 kir_tid [[thread_position_in_threadgroup]],
    uint3 kir_gid [[threadgroup_position_in_grid]],
    uint3 kir_gsz [[threads_per_threadgroup]],
    uint kir_sl [[thread_index_in_simdgroup]])
{
    const ulong kir_global_lane_x = (ulong)kir_gid.x * (ulong)kir_gsz.x + (ulong)kir_tid.x;
    const long v0 = ((long)kir_global_lane_x);
    if ((v0 < ((long)65536u))) {
        b_b1[v0] = (uchar)b_b0[((v0 & ((long)65280u)) | ((long)((uint)b_b0[v0])))];
    }
}
```

### `kir_ring_partial_tile_cover` (MSL excerpt)

```metal
kernel void kir_ring_partial_tile_cover(
    device const uchar* b_b0 [[buffer(0)]],
    device uchar* b_b1 [[buffer(1)]],
    device uint* b_b2 [[buffer(2)]],
    device atomic_uint* kir_fault [[buffer(3)]],
    ...)
{
    const ulong kir_global_lane_x = (ulong)kir_gid.x * (ulong)kir_gsz.x + (ulong)kir_tid.x;
    const long v0 = ((long)kir_global_lane_x);
    if ((v0 < ((long)250u))) {
        b_b1[v0] = (uchar)b_b0[v0];
        b_b2[v0] = (uint)((uint)((uint)((uint)((uint)b_b2[v0]) + (uint)1u)));
    }
}
```

### `kir_link_argmax_winner` (MSL excerpt)

```metal
kernel void kir_link_argmax_winner(
    device const int* b_b0 [[buffer(0)]],
    device const uchar* b_b1 [[buffer(1)]],
    device uint* b_b2 [[buffer(2)]],
    device atomic_uint* kir_fault [[buffer(3)]],
    ...)
{
    const ulong kir_global_lane_x = (ulong)kir_gid.x * (ulong)kir_gsz.x + (ulong)kir_tid.x;
    const long v0 = ((long)kir_global_lane_x);
    if ((v0 == ((long)0u))) {
        uint v1 = 0u;
        int v2 = 0;
        uint v3 = 0u;
        for (uint v4 = 0u; v4 < 4u; v4 += 1u) {
            if ((((uint)b_b1[v4]) != 0u)) {
                const int v5 = b_b0[v4];
                if (((v1 == 0u) || (v5 > v2))) {
                    v1 = 1u;
                    v2 = v5;
                    v3 = v4;
                }
            }
        }
        b_b2[v0] = (uint)v3;
    }
}
```

**Observations from inspecting emitted KIR and MSL text:**

1. **Exact buffer widths:** All buffers use narrow element pointers (`device [const] uchar*`, `device const int*`, `device uint*`). The 64-bit `ulong`/`long` types appear only in Metal's lane-index prelude (`kir_global_lane_x`) and scalar index expressions.
2. **Wrapping shift requirement:** `MetalPrinter` deliberately refuses exact `ArithOp::Shl` with `not_yet("an exact left shift (its lost bits need a fault)")`. Both `build_ring_init_kir` and authored `corpus/device/automaton-ring-kir` use wrapping shifts (`ArithOp::WrapShl` / `wrapping<u32>`).
3. **Explicit narrowing requirement:** `MetalPrinter` refuses a plain `i64 → u32` store (`not_yet("a plain store of i64 into a u32 cell")`) and an un-converted variable assignment that widens beyond `u32`. `ring_transition_init` and `ring_partial_tile_cover` emit explicit `convert<u32>`.
4. **Codegen polish notes (correctness unaffected, out of scope for `#4463`):**
   - `kir_ring_transition_init` widens `expr::sub(7, pat)` to `long` and emits a checked `kir_sub_overflows(v5, v6)` branch even though `pat ∈ 0‥8`.
   - `kir_ring_partial_tile_cover` emits redundant nested `(uint)` casts on `b_b2[v0] = ...`.
   - In the pre-existing CPU KIR unit test [`automaton_ring_kir_test.rs`](../../crates/faber-device-runtime/src/device/automaton_ring_kir_test.rs), `Launch::linear(workgroup, groups)` is called with `(PARTIAL_GRID, PARTIAL_WG)` and `(SUBSET_GRID, SUBSET_WG)` transposed. `track7_metal_qualification_test.rs` uses the exact `(PARTIAL_WG, PARTIAL_GRID)` (`96 × 683`) and `(SUBSET_WG, SUBSET_GRID)` (`64 × 4`) order verified directly in the KIR dump.

## Deliberate target refusals and admission boundary

| Probe / surface | Target | Exact observed refusal / status |
| --- | --- | --- |
| `ScalarFieldViewDescriptor` with mapping-valued key domain (`board_space`) | Device field ABI | `Err(ScalarFieldViewError::MappingDomain)` |
| `ScalarFieldViewDescriptor` with `MappingSource::Closure` | Device field ABI | `Err(ScalarFieldViewError::ClosureMappingRefused)` |
| `ScalarFieldViewDescriptor` with `65`-input mapping (`2^65 > 2^64`) | Device field ABI | `Err(ScalarFieldViewError::OversizedMappingCarrier)` |
| `lower_scalar_field_binding` with writable packed-word `u4` carrier | KIR lane lowering | Refused (`Err(...)`) |
| `corpus/behavior/composite-mapping-config/main.fab` | `c`, `go`, `python`, `rust`, `swift`, `ts` (`faber-bare` `1.46.0` `--no-ir-cache`) | All 6 return `error[E1765]: ... finite function-space values and queries are not supported on the <target> target` |
| `corpus/behavior/function-space-device-reject/main.fab` | `emit -t metal` and `check --device cpu` | Both return `error[E1741]`: `unsupported MIR lowering: device mapping point lookup outside a lane-form kernel (bounded u8 ordinal table)` and `device mapping application outside a lane-form kernel (bounded u8 ordinal table)` |
| `corpus/device/automaton-ring-kir/src/main.fab` | Metal target-width admission (`metal_refused_kernels` on `edc879fb6` and `faber-bare emit -t metal`) | `ring_init` refused with `kernel_target_requirements_not_met: kernel 'ring_init' is not admitted for Metal: the 'i64' value it needs has no native Metal lane` (`E0500` on `faber-bare`) |
| `corpus/device/virtual-space-parity/src/main.fab` | Metal target-width admission (`metal_refused_kernels` on `edc879fb6`) | `refused=[]` (no width refusal; full `faber-bare run --device metal` could not print MSL only because `faber-bare` lacks a linked Metal emitter plugin) |
| `corpus/behavior/composite-mapping-config/main.fab` & `composite-mapping-inverse-budget/main.fab` | `faber-bare emit -t metal` | `error[E0470]: metal requires at least one device kernel` |
| `corpus/device/automaton-ring-kir/src/main.fab` | `c`, `go`, `swift`, `ts` (`faber-bare` `--no-ir-cache`) | `error[E1765]: ... inf_target_unsupported` (plain tensors + `unsigned`, no live mapping values; `python`/`rust` report unavailable in bare variant) |
| CUDA, WGSL, AMD | — | **Not qualified** by `#4463` |

## Exact commands run

```bash
cargo test --locked -p faber-device-tests --test device_suite track7_metal_qualification -- --nocapture --test-threads=1
cargo test --locked -p faber-device-runtime automaton_ring_kir -- --nocapture
cargo test --locked -p faber-device-runtime space_point_result -- --nocapture
./target/debug/faber-bare run --library-home native --device cpu corpus/device/automaton-ring-kir
./target/debug/faber-bare run --library-home native --device cpu corpus/device/virtual-space-parity
./target/debug/faber-bare emit --library-home native -t metal corpus/device/automaton-ring-kir/src/main.fab
./target/debug/faber-bare emit --library-home native --no-ir-cache -t metal corpus/behavior/function-space-device-reject/main.fab
./target/debug/faber-bare check --library-home native --no-ir-cache --device cpu corpus/behavior/function-space-device-reject/main.fab
for t in c go python rust swift ts; do ./target/debug/faber-bare emit --library-home native --no-ir-cache -t "$t" corpus/behavior/composite-mapping-config/main.fab; done
```
