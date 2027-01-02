# `faber-emit-wgsl`

Pure-Faber external emitter plugin for [Faber](https://github.com/faberlang/faber) that emits WebGPU Shading Language (`.wgsl`) modules from two explicit input tiers:

- **Default HIR tier (`--input-tier hir`):** consumes canonical `+++ sexp hir` (schema `185`, via `norma:hir/envelope`) and emits scalar/struct WGSL modules and helper-only shaders.
- **Opt-in KIR compute kernel tier (`--input-tier kir`):** consumes canonical `+++ sexp kir` (schema `1`, target `wgsl`) and emits validated `@compute` WGSL kernels plus optional `--json` dispatch and storage-buffer reflection metadata.

---

## Architecture: HIR-Default & Opt-In KIR

### Why `capabilities` stays HIR-only

The host external-emitter dispatcher (`crates/faber-ir-driver/src/emitter_plugin.rs`) prepares every entry advertised in a plugin's `input_tiers` before invoking the plugin, `crates/faber-emitter-protocol/src/lib.rs` requires `kir_target` whenever `"kir"` appears in `input_tiers`, and `crates/faber-ir-driver/src/emitter_plugin_validate.rs` rejects host `--kir-target` and `--reflection` overrides on external emit targets.

Advertising `input_tiers: ["hir", "kir"]` would therefore force KIR lowering on every `faber emit --target wgsl` / `--target wgsl-text` call and break helper-only or scalar HIR shaders without a kernel entry point. Consequently:

- `faber-emit-wgsl capabilities` remains HIR-only: `protocol_version: 1`, `target: "wgsl"`, `output_extension: "wgsl"`, `supports_package: false`, `supports_build: false`, `supports_run: false`, `input_tiers: ["hir"]`, `schema_versions: {"hir": 185}` (derived dynamically from `norma:hir/envelope.schema_version()`). Neither `"kir"` nor `"kir_target"` is added to the capabilities descriptor.
- Plugin discovery and alias normalization (`canonical_external_target("wgsl-text") == "wgsl"`) remain unchanged.

### Explicit selection without guessing

KIR input and reflection output are selected strictly by explicit plugin CLI flags — never by file extension, source syntax, or sniffing `+++ sexp` headers:

- **`--input-tier <hir|kir>`** (default: `hir`):
  - Omitting the flag or passing `--input-tier hir` consumes canonical `+++ sexp hir`.
  - Passing `--input-tier kir` consumes canonical `+++ sexp kir` (schema `1`, target descriptor `id == "wgsl"` and `kind == "wgsl"`).
  - `--kir` is not reused for input selection because other emitters use `--kir` to mean "include KIR comments in emitted output".
- **`--json`**: emits a JSON envelope `{"schema":1,"target":"wgsl","wgsl":...,"reflection":...}` containing the emitted WGSL source and WebGPU binding/dispatch reflection metadata (valid for `--input-tier kir`; refused with exit `2` on HIR). Omitting `--json` writes plain `.wgsl` text to stdout (or `-o <path>`). Note that `reflection.total_lanes` can exceed `Number.MAX_SAFE_INTEGER` (`2^53 - 1`) on extreme 3D grids (`65535^3 * 256 = 72054295553376000`), so browser JS hosts needing exact >53-bit lane counts should compute the product from `dispatch_workgroups` and `workgroup_size` using `BigInt`.
- **File and stdin behavior:** passing `[path|-]` or omitting the path reads the full byte buffer in memory before emission; at most one positional argument is accepted (extra positionals fail with exit `64`); read/write failures fail with exit `66` (`wgsl_io_error`); failures write a single structured JSON refusal to stderr, leave stdout empty, and never overwrite an existing `-o` output file.

### Entry selection

- **HIR tier (`hir`):** emits `@compute @workgroup_size(1) fn main()` only when the HIR module defines a `main` block; helper-only modules emit declarations and functions with no `@compute` entry point. An entry block with arguments or `async` fails closed with exit `2` (`wgsl_target_unsupported_not_yet`, shape `entry with arguments or async`).
- **KIR tier (`kir`):** lowers a single `stages[].work.Kernel` with `domain == "Lane"` and `span == "First"` into `@compute @workgroup_size(wx, wy, wz) fn <entry>(...)` with `@group(0) @binding(...) var<storage, ...>` declarations.

---

## Clean Local Build, Required Tools, and Expected Failures

### Build from a clean output directory

```bash
OUT_DIR=$(mktemp -d)
faber build --library-home native -t clif emitters/wgsl/src/main.fab -o "$OUT_DIR"
"$OUT_DIR/faber-emit-wgsl" capabilities
```

Clean up `"$OUT_DIR"` with `trash "$OUT_DIR"` when finished.

### Required tools per verification layer

| Layer | Tools required | Missing-tool / skip behavior |
| --- | --- | --- |
| **Build, HIR, & KIR emission** | `faber`, `fsh` (`--library-home native`) | Required for all compiler/plugin/script runs |
| **Static WGSL validation** | `naga` (from `naga-cli`) | Requested Naga validation fails clearly (`error: naga validator unavailable at ...`, exit `1`) if missing; passing `--skip-naga` explicitly reports `VALIDATOR SKIPPED (not validated by naga)` instead of a pass |
| **Real WebGPU execution** | `node` (built-ins only, zero npm deps) + Chrome/Chromium with WebGPU | Missing browser binary or WebGPU adapter reports explicit `UNAVAILABLE` (exit `3`), never a pass |

### HIR baseline commands & schema pairing

The HIR plugin path reads `norma:hir/envelope.schema_version()` (`185`). When invoking the single-step or piped HIR route against a `faber` compiler binary, the compiler's emitted HIR schema must match the plugin's `schema_versions.hir` (for example, pairing a `173`-emitting compiler with a `185`-expecting plugin fails closed with exit `2` / `wgsl_schema_error`, or host `E1933`).

For in-process HIR baseline verification matching the tree's `norma:hir/envelope`:

```bash
faber test --library-home native emitters/wgsl/src/main.fab
```

When `faber-emit-wgsl` is paired with a schema-matched compiler on `PATH`, the HIR helper, compute shader, and `wgsl-text` alias routes are:

```bash
faber emit --library-home native --target wgsl emitters/wgsl/tests/fixtures/helper/scalar_helper_only.fab
faber emit --library-home native --target wgsl-text emitters/wgsl/tests/fixtures/run/math_kernel.fab
faber emit --library-home native --target hir emitters/wgsl/tests/fixtures/helper/scalar_helper_only.fab \
  | "$OUT_DIR/faber-emit-wgsl" emit -
```

### Two-step KIR compute emission & `--json` reflection

Using the in-tree `emitters/wgsl/tests/fixtures/kir/flat_copy.fab` kernel directly (zero handwritten WGSL or binding maps):

```bash
# Plain WGSL output
faber emit --library-home native -t kir --kir-target wgsl \
  emitters/wgsl/tests/fixtures/kir/flat_copy.fab \
  | "$OUT_DIR/faber-emit-wgsl" emit --input-tier kir -

# WGSL + WebGPU reflection envelope (--json)
faber emit --library-home native -t kir --kir-target wgsl \
  emitters/wgsl/tests/fixtures/kir/flat_copy.fab \
  | "$OUT_DIR/faber-emit-wgsl" emit --input-tier kir --json -
```

### Static Naga validator & fixture checks

```bash
# Verify compiler-produced KIR fixtures match expected structure
fsh emitters/wgsl/tests/generate_kir_fixtures.fab --check --library-home native

# Run static KIR emit + reflection + Naga validator suite (built-in 3 + extra verification kernels)
fsh emitters/wgsl/tests/validate_kernels.fab \
  --faber faber \
  --plugin "$OUT_DIR/faber-emit-wgsl" \
  --library-home native \
  --kernel emitters/wgsl/tests/fixtures/kir/copy_reordered.fab \
  --kernel emitters/wgsl/tests/fixtures/kir/triangle_normals_64.fab \
  --kernel emitters/wgsl/tests/fixtures/kir/triangle_normals_70_stride12.fab \
  --kernel emitters/wgsl/tests/fixtures/kir/guarded_log_64.fab \
  --kernel emitters/wgsl/tests/fixtures/kir/guarded_log_514.fab \
  --kernel emitters/wgsl/tests/fixtures/kir/terrain_relief_6x6.fab \
  --kernel emitters/wgsl/tests/fixtures/kir/terrain_relief_5x10.fab \
  --kernel emitters/wgsl/tests/fixtures/kir/spectral_gain_64.fab \
  --kernel emitters/wgsl/tests/fixtures/kir/spectral_gain_130.fab
```

### Real WebGPU browser execution (all 4 verification families)

```bash
fsh emitters/wgsl/tests/verify_webgpu_copy.fab --faber faber --plugin "$OUT_DIR/faber-emit-wgsl" --library-home native
fsh emitters/wgsl/tests/verify_webgpu_triangles.fab --faber faber --plugin "$OUT_DIR/faber-emit-wgsl" --library-home native
fsh emitters/wgsl/tests/verify_webgpu_guarded_log.fab --faber faber --plugin "$OUT_DIR/faber-emit-wgsl" --library-home native
fsh emitters/wgsl/tests/verify_webgpu_terrain.fab --faber faber --plugin "$OUT_DIR/faber-emit-wgsl" --library-home native
fsh emitters/wgsl/tests/verify_webgpu_spectral.fab --faber faber --plugin "$OUT_DIR/faber-emit-wgsl" --library-home native
```

### Wide-data (64-bit) refusal examples

Run the cross-layer boundary test suite:

```bash
faber test --library-home native emitters/wgsl/tests/int64_boundary.fab
```

CLI refusal examples by exact layer:

1. **Compiler admission / KIR lowering layer** (refuses `i64`/`u64`/`f64` kernels before any KIR is emitted; exit `65`, empty stdout, `E0478` / `Int64` requirement on stderr):

   ```bash
   printf '+++ toml\nlocale = "en"\n\n+++ faber\n@ public\nkernel i64_lane(tensor<i64, [64]> a, mut tensor<i64, [64]> o) → void {\n    for from a at [i] thread lane let x {\n        o[[i]] ← x + 1\n    }\n}\n' > "$OUT_DIR/i64_refusal.fab"
   faber emit --library-home native -t kir --kir-target wgsl "$OUT_DIR/i64_refusal.fab"
   ```

2. **WGSL emitter CLI layer** (direct KIR input carrying an `I64` storage buffer or `int64` target feature refuses with exit `2`, empty stdout, and structured JSON on stderr):

   ```bash
   # Refused at binding planner (wgsl_kir_binding_refused / storage-type)
   sed 's/("elem" (object ("Value" (object ("Scalar" (string "F32"))))))/("elem" (object ("Value" (object ("Scalar" (string "I64"))))))/g' \
     emitters/wgsl/tests/fixtures/kir/flat_copy.kir \
     | "$OUT_DIR/faber-emit-wgsl" emit --input-tier kir -
   # stderr: {"kind":"refusal","category":"unsupported","issue":"wgsl_kir_binding_refused","target":"wgsl","shape":"storage-type","message":"stage `k0`, buffer `b0`: unsupported scalar storage type `I64` (WGSL storage bindings only support `F32`, `I32`, `U32`)"}

   # Refused at KIR target admission (wgsl_kir_target_refused / target-descriptor)
   sed 's/\\"packed\\"/\\"int64\\"/' emitters/wgsl/tests/fixtures/kir/flat_copy.kir \
     | "$OUT_DIR/faber-emit-wgsl" emit --input-tier kir -
   # stderr: {"kind":"refusal","category":"unsupported","issue":"wgsl_kir_target_refused","target":"wgsl","shape":"target-descriptor","message":"program `k0`: unsupported `wgsl` target feature `int64`"}
   ```

---

## Supported KIR Kernel Subset, Limits, Address Proofs, and Refusal Boundary

Verification is split across **three separate layers**:

1. **Compiler admission / KIR lowering:** `faber emit --library-home native -t kir --kir-target wgsl`
2. **Static WGSL validation:** `faber-emit-wgsl emit --input-tier kir` + `naga`
3. **Observed WebGPU hardware execution:** `emitters/wgsl/tests/webgpu_harness/` real browser GPU dispatch and readback

### Supported KIR subset & WGSL limits (`emitters/wgsl/src/kir_*.fab`)

- **Stage & launch (`kir_admit.fab`):** single-program, single-stage `Kernel` with `domain == "Lane"` and `span == "First"`. Target descriptor must match `schema == 1`, `id == "wgsl"`, `kind == "wgsl"`, `math_library == "wgsl-builtins"`, `subgroup_width == 1`, `uniform_control_required == true`, empty `fragments` and `routines`, and only WGSL-allowed feature tokens. Launch grid and workgroup must be 3D positive `Literal` dimensions within `workgroup_size <= [256, 256, 64]`, `workgroup_threads <= 256`, and `grid <= 65535` per axis (or tighter descriptor bounds).
- **Bindings (`kir_bindings.fab`):** up to `8` bound `@group(0)` storage buffers (`read` for `Read`, `read_write` for `Write` / `ReadWrite`), `Value(Scalar(...))` element types `F32` → `f32`, `I32` → `i32`, `U32` → `u32` (4-byte stride, `Element` or 4-byte-aligned `Bytes` alignment). Unused `Buffer` parameters are omitted from WGSL bindings and recorded in `reflection.unused_carriers` (`treatment: "omitted_unused_carrier"`). Note: `I32`/`U32` scalar storage and arithmetic are supported on **direct 32-bit KIR** (`--input-tier kir` when KIR stays in `I32`/`U32`); see the compiler-KIR gap note under *Explicitly unsupported features* for end-to-end Faber `tensor<i32>`/`tensor<u32>` source kernels.
- **Expressions & math (`kir_expr.fab`, `kir_math.fab`, `kir_mem.fab`, `kir_locals.fab`):**
  - Typed `f32`, `i32`, `u32`, and `bool` locals and constants; `GroupId`, `ThreadId`, and `GroupSize` builtins (`X`/`Y`/`Z`).
  - `W1` `Load` and `Plain` `W1` `Store` against bound storage buffers.
  - Arithmetic & bitwise ops: `Add`, `Sub`, `Mul` on `f32`/`i32`/`u32`; `Div` on `f32`; `Div` and `Rem` on `u32` (admitted under W3C WGSL §8.3 defined-on-zero semantics; `i32` `Div`/`Rem` and `f32` `Rem` are refused); `BitAnd`, `BitOr`, `BitXor` on `i32`/`u32`; `And`, `Or` on `bool`.
  - Unary ops: `Neg` (`f32`/`i32`), `Not` (`bool`), `BitNot` (`i32`/`u32`).
  - Comparisons: `Eq`, `Ne`, `Lt`, `Le`, `Gt`, `Ge` (`Eq`/`Ne` on `bool` as well).
  - Eager-safe `Select` (`select(otherwise, then, cond)`): arms admit pure scalar expressions only; potentially trapping or effectful arms (`Load`, `Div`/`Rem`, `Math`, `Fma`, ranged/non-`Plain` `Convert`, etc.) are refused with `wgsl_kir_select_refused` (`unsafe-eager-select`).
  - Plain scalar `Convert`: identity conversions and `i32`/`u32` → `f32` with `NearestEven` rounding (`Plain`, unranged).
  - Bounded math intrinsics: `f32` `Sqrt` → `sqrt`, `Log` → `log`, and `Fma(a, b, c)` → `fma(a, b, c)` under `Bounded` determinism across `Default`, `Relaxed`, and `Unsafe` tiers. All three are refused under `Deterministic` determinism (`wgsl_kir_math_refused`, `determinism-contract`).
- **Control flow (`kir_control.fab`):** structured `If`/`Else` blocks with lexical scopes, early `Return`, and partial-workgroup tail guards.
- **Address proof rules (`kir_bounds.fab` + `kir_index.fab`):** exact arbitrary-precision (`inf`) interval proofs over wide (`I64`/`U64`) lane/address expressions (`Add`, `Sub`, `Mul`, unary `Neg` on `I64`/`I32`, `Plain` unranged `Convert`, and `U32` `Div`/`Rem` with `a.lo >= 0` and strictly positive proven divisor `b.lo >= 1`) derived from bounded literal launch dimensions. Proved wide expressions narrow strictly into 32-bit `u32`/`i32` storage indices and guard comparison operands with zero 64-bit WGSL tokens emitted. Unproved ranges, intermediate overflow, `>32-bit` bounds, non-`Plain`/ranged `Convert` policies, unassigned wide variables, and escaping wide values fail closed (`wgsl_kir_wide_refused`).

### Real 64-bit refusal boundary (`emitters/wgsl/tests/int64_boundary.fab`)

- **Compiler layer:** refuses 64-bit data kernels and locals (`i64`/`u64`/`f64`) at `faber emit -t kir --kir-target wgsl` because the `wgsl` target descriptor omits `Int64` and `Float64`.
- **WGSL emitter layer:** independently refuses direct KIR documents carrying `int64`/`float64` target features (`wgsl_kir_target_refused`), `I64`/`U64`/`F64` buffer parameters including unused carriers (`wgsl_kir_binding_refused`), `Store.value` or non-index wide escapes (`wgsl_kir_wide_refused` / `escaping-wide-value`), unnarrowed `I64`/`U64` locals/literals (`wgsl_kir_wide_refused`), `F64` locals/literals (`wgsl_kir_type_refused` / `unsupported-f64`), and unproved/overflowing wide address trees (`wgsl_kir_wide_refused`).

### Explicitly unsupported features

- Cooperative / workgroup / subgroup kernels (non-`Lane` domains), `Routine` stages, multi-stage or multi-program KIR graphs, non-`First` stage spans, and dynamic (`Extent`) launch dimensions.
- `Loop`, `For`, `Break`, `Continue`, `Barrier`, `Fence`, `Atomic`, `Fold`, `Scan`, tile operations (`FragFill`, `FragLoad`, `FragStore`, `TileMma`, `Matmul2d`), and `Fault` statements inside lane bodies.
- Shared arrays, private arrays, scratch buffers, and `Vector` / `Record` / `Packed` / `Decimal128` / `F16` / `Bf16` / `I8` / `U8` / `I16` / `U16` / `Bool` / `B*` storage buffer types.
- True 64-bit scalar data (`i64`, `u64`, `f64`), signed integer `div`/`rem`, float `rem`, bit shifts (`Shl`/`Shr`), explicit wrapping ops, non-`Plain` / ranged `Convert`, and `Deterministic` math intrinsics (`Sqrt`/`Log`/`Fma`).
- **End-to-end Faber `tensor<i32>` / `tensor<u32>` source lowering (current compiler-KIR gap):** while direct 32-bit KIR (`--input-tier kir`) supports `I32`/`U32` storage buffers and 32-bit `Add`/`Sub`/`Mul`/`Unary(Neg)` (wrapping narrow data expressions are not rejected unless widened into `I64`/`U64`), `faber emit -t kir --kir-target wgsl` currently widens loaded `I32`/`U32` elements to `I64`/`U64` and emits `I64` overflow `Fault` guards on trapping arithmetic, so end-to-end Faber `tensor<i32>`/`tensor<u32>` kernels (and `i ↦ f32` casts over them) are currently refused at the compiler-KIR boundary.

### Refusal behavior & exit codes

Every failure writes one structured JSON object to stderr and leaves stdout empty:

```json
{"kind":"refusal","category":"...","issue":"...","target":"wgsl","shape":"...","message":"..."}
```

| Exit code | Meaning | Example |
| --- | --- | --- |
| `0` | Success | Valid WGSL text (or `--json` envelope on KIR) written to stdout or `-o` |
| `2` | Target, schema, or contract refusal | Unsupported 64-bit type/feature, wrong KIR target, non-`Lane` stage, HIR schema mismatch, HIR `--json`, or refused KIR math/control/mem/bounds |
| `64` | CLI usage error | Unknown subcommand/flag, invalid `--input-tier`, missing flag value, extra positional argument |
| `65` | Wire, section, limit, ref, or S-expression error | Missing/duplicate section, tier mismatch (`hir` vs `kir`), malformed S-expression, limit exceeded, broken KIR ref |
| `66` | I/O error | Missing/unreadable input file or unwritable `-o` output path (`wgsl_io_error`) |

### Routing Matrix

| Command | Selected tier | Input | Output (stdout) | Failure / status |
| --- | --- | --- | --- | --- |
| `faber-emit-wgsl capabilities` | — | none | HIR-only protocol v1 JSON (`input_tiers: ["hir"]`, `hir: 185`) | Exit `0` |
| `faber emit --target wgsl shader.fab` | HIR (host) | file | Plain WGSL (no `main` for helper-only) | Exit `2` / `65` / `70` on schema mismatch |
| `faber emit --target wgsl-text shader.fab` | HIR (host alias → `wgsl`) | file | Plain WGSL | Exit `2` / `65` / `70` on schema mismatch |
| `faber emit --target wgsl - < shader.fab` | HIR (host) | stdin | Plain WGSL | Exit `2` / `65` / `70` on schema mismatch |
| `faber emit --target hir shader.fab \| faber-emit-wgsl emit -` | HIR (explicit) | stdin | Plain WGSL | Exit `2` / `65` JSON refusal |
| `faber-emit-wgsl emit doc.hir` | HIR (default) | file | Plain WGSL (no `main` for helper-only) | Exit `2` / `65` / `66` JSON refusal |
| `faber-emit-wgsl emit --input-tier hir doc.hir` | HIR (explicit) | file or `-` | Plain WGSL | Exit `2` / `65` / `66` JSON refusal |
| `faber emit --library-home native -t kir --kir-target wgsl kernel.fab` | KIR export | file or `-` | `+++ sexp kir` document (schema `1`, target `wgsl`) | Compiler KIR refusal (e.g. exit `65` `E0478` on `i64`) |
| `faber-emit-wgsl emit --input-tier kir kernel.kir` | KIR (explicit) | file or `-` | Plain WGSL compute shader | Exit `2` / `65` / `66` JSON refusal |
| `faber-emit-wgsl emit --input-tier kir --json kernel.kir` | KIR (explicit) | file or `-` | JSON envelope separating `wgsl` and `reflection` | Exit `2` / `65` / `66` JSON refusal |
| `faber emit --target wgsl --kir-target wgsl kernel.fab` | Host rejected | file | none | Host usage error (`--kir-target` disallowed on external targets) |
| `faber emit --target wgsl --reflection kernel.fab` | Host rejected | file | none | Host usage error (`--reflection` disallowed on external targets) |
| `faber-emit-wgsl emit kernel.kir` | HIR (default, no guessing) | file or `-` | none | Exit `65` (`wgsl_section_error`, `missing IR section`) |
| `faber-emit-wgsl emit --input-tier kir doc.hir` | KIR (explicit, no guessing) | file or `-` | none | Exit `65` (`wgsl_section_error`, `missing IR section`) |
| `faber-emit-wgsl emit --input-tier <other> ...` | Rejected | any | none | Exit `64` (`wgsl_usage_error`) |

---

## Reproducible Parity Results (Measured Locally)

### Execution environment

- **Compiler:** installed `faber 1.45.0-danger-zone`
- **Static WGSL validator:** `naga 30.0.0`
- **Harness runtime:** `node v24.22.1` (Node built-ins only, zero npm dependencies)
- **Browser / WebGPU:** `HeadlessChrome/159.0.0.0`
- **WebGPU adapter:** `apple / metal-3` (`isFallbackAdapter: false`)

### Measured fixture results (all 4 WebGPU verification families + copy baseline)

| Family (Issue) | Fixture / Case | Dimensions & Buffers | Launch Geometry (`wg` × `grid` = lanes) | Naga Static Validation | Tolerance | Observed `max_abs_error` | Mismatches / Sentinel & Negative Controls |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Copy baseline (`#985`) | `flat_copy` | 64 `f32` (`b0` → `b1`) | `[64, 1, 1]` × `[1, 1, 1]` = `64` | PASS | `0.0` | `0.0` | `0` mismatches |
| Copy baseline (`#985`) | `copy_reordered` | 64 `f32` (`b1` → `b0`, reversed args) | `[64, 1, 1]` × `[1, 1, 1]` = `64` | PASS | `0.0` | `0.0` | `0` mismatches; negative controls PASS (`corrupted_entry`, `corrupted_binding`, `wrong_expected_value`, exit `1`) |
| Tiled triangles (`#986`) | `triangle_normals_64` | 64 tris, stride 9 (`576` in → `256` out; `b0`, `b2`; `b1` omitted) | `[64, 1, 1]` × `[1, 1, 1]` = `64` | PASS | `1.0e-5` | `1.451508232719334e-6` | `0` mismatches, `0` sentinel mismatches; area err bound `<= 4.644826344701869e-5` (`<= 1.0e-4`) |
| Tiled triangles (`#986`) | `triangle_normals_70_stride12` | 66 active / 70 lanes, stride 12 (`128` buf tris; `b0`, `b2`; `b1` omitted) | `[64, 1, 1]` × `[2, 1, 1]` = `128` | PASS | `1.0e-5` | `1.451508232719334e-6` | `0` mismatches, `0` sentinel mismatches; area err bound `<= 4.7899771679738024e-5` (`<= 1.0e-4`) |
| Guarded `log` (`#987`) | `guarded_log_64` | 64 `f32` (`b0` → `b1`) | `[64, 1, 1]` × `[1, 1, 1]` = `64` | PASS | `1.0e-5` | `1.2363233139467411e-6` | `0` mismatches, `0` sentinel mismatches (`0` sentinel slots) |
| Guarded `log` (`#987`) | `guarded_log_514` | 514 `f32` (`b0` → `b1`, 62 tail sentinel slots) | `[64, 1, 1]` × `[9, 1, 1]` = `576` | PASS | `1.0e-5` | `1.2363233139467411e-6` | `0` mismatches, `0` sentinel mismatches; negative controls PASS (`sentinel_mismatch_514`, `valid_lane_513_mismatch`, exit `1`) |
| Padded terrain (`#988`) | `terrain_relief_6x6` (flat) | 6×6 cells (`8×8` padded, stride 8, 4 bound `f32` buffers) | `[64, 1, 1]` × `[1, 1, 1]` = `64` | PASS | `1.0e-5` | `0.0` | `0` mismatches |
| Padded terrain (`#988`) | `terrain_relief_6x6` (sloped) | 6×6 cells (`8×8` padded, stride 8, 4 bound `f32` buffers) | `[64, 1, 1]` × `[1, 1, 1]` = `64` | PASS | `1.0e-5` | `7.152557368605983e-8` | `0` mismatches; negative controls PASS (`swapped_halo_6x6_stride8`, `off_by_one_shift_6x6_stride8`, exit `1`) |
| Padded terrain (`#988`) | `terrain_relief_5x10` (flat) | 5×10 cells (`7×12` padded, stride 12, 4 bound `f32` buffers) | `[64, 1, 1]` × `[1, 1, 1]` = `64` | PASS | `1.0e-5` | `0.0` | `0` mismatches |
| Padded terrain (`#988`) | `terrain_relief_5x10` (sloped) | 5×10 cells (`7×12` padded, stride 12, 4 bound `f32` buffers) | `[64, 1, 1]` × `[1, 1, 1]` = `64` | PASS | `1.0e-5` | `7.379622690706356e-8` | `0` mismatches |
| Spectral gain (`#989`) | `spectral_gain_64` (settings A `[1.5, 0.2]`) | 64 bins, 4 bound `f32` buffers (`b0`..`b3`) | `[64, 1, 1]` × `[1, 1, 1]` = `64` | PASS | `1.0e-5` | `1.0849959586334279e-7` | `0` mismatches, `0` sentinel mismatches |
| Spectral gain (`#989`) | `spectral_gain_64` (settings B `[0.4, 0.35]`, no recompile) | 64 bins, 4 bound `f32` buffers (reuses compiled WGSL) | `[64, 1, 1]` × `[1, 1, 1]` = `64` | PASS | `1.0e-5` | `6.552601250486845e-8` | `0` mismatches, `0` sentinel mismatches; negative controls PASS (`corrupted_binding`, `wrong_expected_value`, exit `1`) |
| Spectral gain (`#989`) | `spectral_gain_130` (settings A `[1.5, 0.2]`) | 130 bins, 4 bound `f32` buffers (62 tail sentinel slots) | `[64, 1, 1]` × `[3, 1, 1]` = `192` | PASS | `1.0e-5` | `1.0849959586334279e-7` | `0` mismatches, `0` sentinel mismatches |

### External applications (separate status)

External application kernels — including Strata (`Facets.fab` / 93,120-face reference vase) and Ether (`Scope.fab` / `Relief.fab` / `Spectrum.fab`) — are **NOT imported into this repository and were NOT executed in this verification run**. All published validation and WebGPU execution numbers above come strictly from the self-contained in-tree fixtures under `emitters/wgsl/tests/fixtures/`.

---

## Testing Summary

- **In-process HIR & KIR unit/contract tests:** `faber test --library-home native emitters/wgsl/src/main.fab` (`13 passed; 0 failed`)
- **64-bit boundary suite:** `faber test --library-home native emitters/wgsl/tests/int64_boundary.fab` (`3 passed; 0 failed`)
- **KIR fixture regeneration/check:** `fsh emitters/wgsl/tests/generate_kir_fixtures.fab --check --library-home native`
- **Static Naga suite:** `fsh emitters/wgsl/tests/validate_kernels.fab --faber faber --plugin "$OUT_DIR/faber-emit-wgsl" --library-home native` (3 built-in + 9 `--kernel` fixtures = 12 kernels validated by `naga`, 5 negative checks, 3 self-checks)
- **WebGPU execution suites:** `verify_webgpu_copy.fab`, `verify_webgpu_triangles.fab`, `verify_webgpu_guarded_log.fab`, `verify_webgpu_terrain.fab`, `verify_webgpu_spectral.fab`
- **Legacy Python HIR suite (optional):** `python3 emitters/wgsl/tests/verify.py` (or `--kir-only`)
