# IR Cache Experiment U: Post-Semantic Intra-Module Per-Function Backend Caching (CLIF Stencils and Wasm)

- **Tracking**: `#736` (Experiment U — standalone incrementalism experiment following `#727`, S2 gate `#734`, and companion Experiment T `#735` / [`ir-cache-packed-store-experiment-t.md`](ir-cache-packed-store-experiment-t.md))
- **Base revision**: `40ba7621` (`main`, docs-only rebase over `3eaf7f67` where binaries were built; includes default-on IR cache `v2` PR `#884` and unified kernel prep `#883`)
- **Date**: `2026-12-20`
- **Measured binaries** (`faber 1.41.0`, `release` profile, matched to in-tree `emitters/wasm`, built outside production modifications):
  - **Default `faber`**: SHA-256 `18a9cf3d372ac9d4195027fcc28bb7f47d4ce368350f998088081282eeab1af6`
  - **Matched `faber-emit-wasm`**: SHA-256 `f13cdc901b1c2754ce03b880b096867f0e1e30845518a2a9c0de5af6ce685477` (protocol `1`, HIR schema `169`, `package_omit_local_providers: true`, `package_compact_hir: true`, `package_bfab_versions: [1]`, `package_module_digests: true`)
- **Host / Toolchain**: `Darwin`, `arm64`, `rustc 1.99.1`, `cargo 1.99.1`, Python `3.13.18`, Node `v24.22.1`, isolated Cranelift `0.136.2` stencil prototype (no changes to workspace `Cargo.toml`, `Cargo.lock`, or production crates)
- **Production compiler status**: **Unchanged.** All prototypes, synthetic `.fab` fixtures, and benchmark runs executed in an isolated temporary directory outside the repository.
- **Verdict**: **`CONDITIONAL GO` (narrow, deferred behind frontend/BFAB and Experiment T `seg-log-4m`)**
  - **Soundness**: Post-semantic keying is **mandatory**. Live `faber run --device cpu` counterexamples confirm a 1-line caller edit leaves an `f32` helper's AST, signature, imports, and flags 100% identical while changing its rounding semantics (`1.0e20` ↔ `inf`) via `device_helper_specialize.rs`.
  - **CLIF stencil backend (Cranelift `0.136.2` `incremental-cache`)**: **Technically viable (`2.54×–3.29×` backend compile speedup, `21.46×` packed Zstd-1 compression, full `cc` link/run parity across 1-body edits, full declaration reversal, and sibling data-literal shifts)** — **but** on 20-line synthetic functions end-to-end `build -t clif` spends ~98% of wall time outside Cranelift codegen (`35.2 ms` saved of `2,695.6 ms` = **`1.3%`** on `pkg_500`). Re-measure on large-body real workloads (e.g. `emitters/wasm/src/emit.fab`) before investing, and back storage with Experiment T's `seg-log-4m` ring (`5` files, `0` syncs) rather than loose per-function files (`1.13×` vs `21.46×` compression).
  - **Wasm backend (`emitters/wasm`)**: **`NO-GO` before Track O / BFAB (`#645`) and symbolic relocation.** Even skipping `100%` of function lowerings (`501/501`) saves only **`55.5 ms` (`9.6%` of child / `2.8%` of uncached build)** on `pkg_500` because compact HIR parsing + `sym_ctx_digest` + Wasm binary encoding dominate child time (~88%–90%), and `sym_ctx_digest` invalidates `100%` of siblings on `add_fn_top`, `add_fn_bottom`, and `reorder_two` (3 of 6 realistic edits).
  - **Frontend semantic body-skipping**: **Deferred** until strict per-body dependency validation, global check recomputation, line-offset diagnostic remapping, and zero-divergence shadow mode are proven (§6).

---

## 1. Executive Summary

| Track / Metric | Headline Measurement | End-to-End Ceiling (Single-File `pkg_500`, `10,522` LOC) | Recommendation |
| --- | --- | --- | :---: |
| **Soundness (`host_only` ↔ `dual_called` ↔ `dev_only`)** | Byte-identical `shared(f32)` flips `1.0e20` ↔ `inf` on a 1-line caller edit (`faber run --device cpu`) | AST/signature keys are **unsound**; post-semantic keying required | **Mandatory gate** |
| **CLIF stencil prototype (`cranelift 0.136.2`)** | `n=150`: `15.54 → 4.93 ms` (**`3.15×`**); `n=500`: `55.06 → 19.88 ms` (**`2.77×`**); `3/3` link+run parity tests PASS | Saves `35.2 ms` of `2,695.6 ms` (**`1.3%`**) on synthetic 20-line helpers; higher potential on large-body functions | **Conditional Go** (behind `seg-log-4m` + big-body profile) |
| **CLIF stencil compression (loose vs packed)** | `n=500`: `114,600 B` raw → `101,143 B` loose Zstd-1 (**`1.13×`**) vs **`5,341 B` packed Zstd-1 (`21.46×`, `11 B/fn`)** | **`18.9×` smaller** packed; validates `#735` `seg-log-4m` prerequisite | **Pack via `#735`** |
| **Wasm L3 100% lowering skip (`emitters/wasm`)** | `n=150`: `209.7 → 198.2 ms` child (`11.5 ms` saved); `n=500`: `576.4 → 521.0 ms` child (`55.5 ms` saved) | **`1.8%` (`n=150`) to `2.8%` (`n=500`)** of uncached end-to-end build time | **No-Go now** (after `#645` / BFAB) |
| **Wasm `sym_ctx_digest` invalidation (`n=150`)** | `pure_body`, `add_local`, `add_string` keep `sym_ctx_digest`; `add_fn_top`, `add_fn_bottom`, `reorder_two` invalidate **100%** of siblings | Current single-file `module_digest` invalidates **100%** on all 6 edits | **Retain full ctx** until symbolic reloc |
| **Single-file `v2` cache overhead on miss (`pkg_500`)** | `wasm_nocache`: `1,992.7 ms` (`1,416.3 ms` parent) vs `v2` L1-miss + L3-hit: **`3,880.6 ms`** (`3,343.0 ms` parent) | Nearly **`2×` regression** when single-file cannot skip frontend and pays full-file publish | **Fix first** (high-value target) |

---

## 2. Large Single-File Pipeline Breakdown (`150` and `500` Functions)

Two synthetic runnable single-file `.fab` packages (`edition = "balbus"`, `locale = "en"`) were generated outside the repository with a `class AccState` struct, string literals, loops, conditionals, helper calls, a `@ public fn compute_all(int seed)` export, and a `main` block printing the checksum via `console.out`:

- **`pkg_150`**: `150` helper functions + `compute_all` (`151` total), **`3,172` lines**, `10.80 MB` pretty HIR (`emit -t hir`), `133,030 B` `.wasm`, verified native CLIF execution (`108562`).
- **`pkg_500`**: `500` helper functions + `compute_all` (`501` total), **`10,522` lines**, `33.63 MB` pretty HIR (`emit -t hir`), `9.48 MB` compact HIR transport (`transport_bytes_written = 9,476,861 B`), `410 KB` `.wasm`, verified native CLIF execution (`1062607`).

### 2.1 End-to-End Stage Timings (Quiet Median-of-5 Runs)

A Python timing shim installed at an isolated `HOME/.faber/emitters/faber-emit-wasm` recorded exact child `faber-emit-wasm` wall time and `FABER_WASM_FRAGMENT_STATS_FILE` counters on every launch.

| Stage / Scenario | `pkg_150` (`3,172` LOC) | `pkg_500` (`10,522` LOC) | Parent / Child Split (`pkg_500`) | Notes |
| --- | ---: | ---: | :---: | --- |
| `faber check --no-ir-cache` *(initial sweep)* | `1,231.3 ms` | `5,864.4 ms` | — | Parse + semantic + checks |
| `faber emit --no-ir-cache -t hir` *(initial sweep)* | `414.8 ms` | `1,892.6 ms` | — | Pretty HIR (`10.8 MB` / `33.6 MB`) |
| `faber build --no-ir-cache -t clif` *(quiet)* | `1,556.3 ms` *(init `768.3 ms`)* | **`2,695.6 ms`** | — | Samples `[2695.6, 2497.3, 2498.8, 2753.5, 2910.8]` |
| `faber build --no-ir-cache -t wasm` *(quiet)* | **`640.7 ms`** | **`1,992.7 ms`** | `1,416.3 ms` (71.1%) / `576.4 ms` (28.9%) | Full cold Wasm lowering, no cache |
| `faber build -t wasm` **warm L1** *(init sweep)* | **`150.4 ms`** | **`131.5 ms`** | `131.5 ms` / **`0 ms`** (`0` launches) | **`15.2×` vs uncached** (`pkg_500`) |
| `faber build -t wasm` **L3 100% hit** *(quiet, toggle)* | `1,061.9 ms` | **`3,880.6 ms`** | `3,343.0 ms` (86.1%) / **`521.0 ms`** (13.9%)* | `501/501` funcs skipped, `0` lowered |
| **Max delta from skipping 100% of Wasm lowering** | **`11.5 ms`** | **`55.5 ms`** | `5.5%` (`n=150`) / **`9.6%` (`n=500`)** of child | Only **`1.8%` / `2.8%`** of uncached build |

*\*For `pkg_500` `wasm_l3_100%_hit`, the isolated shim path caused iterations 0–1 to seed the two toggled states (`584.8 ms`, `602.6 ms` child, `hits = 0`), while iterations 2–4 were true `100%` L3 hits (`[520.95, 537.63, 481.44] ms`, median **`520.95 ms`**, `hits = 1`, `skipped_funcs = 501`, `lowered_funcs = 0`). Raw `FABER_IR_CACHE=1` single-file `edit1` phase counts confirmed `preflight.modules_analyzed = 1`, `modules_skipped_frontend = 0`, `last_frontend_skip_reason = "no modules were eligible to skip"`, `hir_snapshots_encoded = 1`, `hir_provider_snapshots_encoded = 6`, `transport_bytes_written = 9,476,861 B`.*

### 2.2 Key Bottleneck Observations

1. **In Wasm, lowering is a tiny fraction of single-file edit time.** Echoing L4 ([`ir-cache-wasm-output-fragments-l4.md`](ir-cache-wasm-output-fragments-l4.md) §6 item 4, where skipping `200/204` functions on `m80` yielded only `~1.10×`), skipping **all `501/501` functions** inside `pkg_500` saved only `55.5 ms` against the uncached child (`576.4 ms → 521.0 ms`, `9.6%`), leaving **`~521 ms`** spent parsing the `9.48 MB` compact HIR text transport, computing `sym_ctx_digest`, and encoding the `.wasm` binary.
2. **Single-file edit regression under `v2` caching:** When a single-file 10,522-line package is edited, `v2` cannot hit L1 and cannot skip the sole module (`no modules were eligible to skip`), yet the parent still pays full-file HIR validation, `FBRB` Zstd-1 encoding, transport staging, and generation commit (`parent = 3,343 ms` vs `1,416 ms` uncached — **`2.36×` slower parent**, `1.95×` slower end-to-end). Note this matches the single-file-edit gap identified in `#736` and is a substantially higher-leverage optimization target than per-function Wasm lowering cache.
3. **`emit -t mir` note:** Standalone single-file `faber emit -t mir` declined `pkg_150/main.fab` with `unsupported MIR lowering: projection base that does not resolve to a local value` (`rc=65`), whereas package-mode `faber build -t clif` compiled, linked, and executed both `pkg_150` and `pkg_500` cleanly (`108562`, `1062607`).

---

## 3. Soundness Analysis & Live Bidirectional Host/Device Counterexample

### 3.1 Why AST / Signature-Level Keying Is Unsound in Faber

Two live semantic passes mutate a function's lowering or demand solely from **caller-side** changes elsewhere in the module:

1. **Dual-called float helper specialization (`crates/radix-semantic/src/passes/device_helper_specialize.rs:1-25, 249-297, 774-841`):**
   - Host float arithmetic computes in `f64` and rounds once at the store (`crates/radix-semantic/src/passes/float_widen.rs:1-36`).
   - Device kernels round per operation at the declared width (`f32`, `f16`, `bf16`).
   - `specialize_for_host_widen` intersects `retargetable` device-demanded helpers with `host_reachable` helpers (`dual_called`, lines `249-252`), clones any helper whose body would be rewritten by `float_widen` (or transitively calls one, lines `774-841`) into a fresh `<name>__device` `HirItem` with new `DefId`/`HirId`s, retargets device-context call sites to the clone, and leaves the original helper outside `device_callables` so host widening rewrites it to `f64`.
2. **Bidirectional constant-argument seeding & transitive summary propagation (`crates/radix-semantic/src/passes/kernel_requirements/call_graph.rs:194-290, 714-824`):**
   - `seed_constant_kernel_arguments` (`lines 194-207`) and `seed_single_callee` (`lines 238-290`) scan all direct kernel call sites for private non-recursive callees. If every site supplies constant integer arguments, the callee is re-analyzed with those constant tuples; adding a single non-constant call site in *any* caller reverts the callee to its conservative unknown-parameter row (`lines 246-248`).
   - `propagate_callee_requirements` (`lines 714-745`) and `apply_callee_summaries` (`lines 770-824`) then propagate widths, extent conditions, trapping stores, recursion flags, and admission failures upward from callees to every transitive caller.

### 3.2 Live Rounding-Sensitive Counterexample (`faber run --device cpu`)

Across all three programs below, `shared` is **byte-for-byte identical** — same name, AST, signature, imports, and compiler flags:

```faber
fn shared(f32 hi) → f32 {
    return (hi * hi) / hi
}
```

With `hi = 1.0e20` (`f32`):
- **Host (`f64` widened):** `((1e20_f64 * 1e20_f64) / 1e20_f64) ↦ f32 = 100000000000000000000.0`.
- **Device (per-op `f32`):** `(1e20_f32 * 1e20_f32) = +inf`, then `+inf / 1e20_f32 = inf`.

| Variant | Caller Edit (1 line) | Observed `faber run --device cpu` Output | Effect on `shared` (Unchanged AST/Sig) |
| --- | --- | --- | --- |
| **`host_only`** | `kernel k` does `o[[i]] ← x`; `main` calls `shared(hi)` | `host=100000000000000000000.0 kernel=100000000000000000000.0` | Widened to `f64`; no `shared__device` clone |
| **`dual_called`** | `kernel k` changed to `o[[i]] ← shared(x)` | `host=100000000000000000000.0 kernel=inf` | Cloned to `shared__device` (`f32` per-op); `k` retargeted; `shared` stays `f64` |
| **`dev_only`** | `main` drops `shared(hi)`; only `kernel k` calls `shared(x)` | `kernel=inf` | **`shared` itself** stays per-op `f32` (`inf`); no clone |

- **Direction 1 (`host_only ↔ dual_called`):** Changing only a kernel caller creates/destroys `shared__device` and changes the kernel's call target and rounding (`1e20 ↔ inf`).
- **Direction 2 (`dev_only ↔ dual_called`):** Changing only a host caller flips `shared`'s **own** lowered body between per-op `f32` (`inf`) and widened `f64` (`1e20`).

### 3.3 Exact Post-Semantic Per-Function Key Contract

Per-function backend caching MUST execute **strictly after** semantic analysis, `kernel_requirements` constant seeding & propagation, `device_helper_specialize`, and `float_widen`. Lookup key (SHA-256 over canonical length-prefixed encoding):

1. **Identity:** Stable qualified definition name + concrete generic instantiation arguments + specialization role (`host` vs `device` clone lineage) — never raw transient `DefId`/`HirId` or file line numbers.
2. **Normalized body IR:** Canonicalized post-widening/post-specialization IR (MIR for CLIF; post-semantic HIR for Wasm) with local slots, block IDs, and internal refs alpha-normalized in traversal order, excluding source spans.
3. **Referenced layouts:** Canonical field order, field types, optionality, JSON wire keys, enum variant layouts, and generic parameters for every referenced struct/enum/union (including `StructMeta` nullability adjustments from `crates/radix-mir-clif/src/emit.rs:180-250`).
4. **Resolved callees & imports:** Canonical qualified target symbols, ABI signatures, error channels, and runtime import identities for every direct/indirect callee (not raw module-local `FuncId` or `wasm_fn_idx`).
5. **Constants & literal pool references:** Folded constant values and literal payload hashes referenced by the body (relocatable symbol identity rather than data-section offset).
6. **Closure environments & lowering policy:** `MirClosureEnvironment` capture layouts, `policy_key`, `opt_level`, `is_pic`, `enable_multi_ret_implicit_sret`, `use_colocated_libcalls`, rounding/device-mode flags (`DeviceRoute` counted-function membership, `EntryMode`), and optional parameter overrides.
7. **Target / ISA / ABI / producer version:** Target triple, ISA feature hash (`isa.isa_flags_hash_key()`), pointer width, calling convention, Cranelift `VersionMarker` (or Wasm `FRAG_FORMAT_VERSION` + `FRAG_HIR_SCHEMA_VERSION`), and producer compiler build digest.

**Verification against the counterexample:**
- `host_only → dual_called`: `kernel k`'s normalized IR changes (new call to `shared__device`) and `shared__device` has a distinct specialization role + post-widening `f32` body → **zero false hits**.
- `dev_only → dual_called`: `shared`'s post-widening normalized IR itself changes (`f32` ops → `f64` widened ops + `↦ f32` root conversion) → **cache miss and clean recompile**, while `shared__device` matches only the declared-width `f32` stencil.
- Constant-argument seeding change in `call_graph.rs`: recomputing demand before lookup updates any affected specialization or lowering policy before a cache query is issued.

---

## 4. CLIF Backend — Cranelift `0.136.2` `incremental-cache` Stencil Prototype

### 4.1 Audit of `radix-mir-clif` vs. `cranelift-object` `0.136.2`

Direct inspection of `crates/radix-mir-clif/Cargo.toml:15-20`, `crates/radix-mir-clif/src/lower.rs:1564-1566`, `crates/radix-mir-clif/src/lower/jit.rs:131-138`, and the pinned Cranelift `0.136.2` registry sources:

- `radix-mir-clif` pins `cranelift-codegen = "=0.136.2"` (`features = ["std", "unwind", "host-arch"]` — `incremental-cache` is **not** currently enabled; enabling it adds `enable-serde`, `postcard`, and `sha2`).
- `lower_program` (`lower/jit.rs:131-138`) constructs `ObjectBuilder::new(isa, "radix-mir-clif", default_libcall_names())` and does **not** call `.unwind_info(true)`. `ObjectBuilder::new` defaults `unwind_info: false` (`cranelift-object-0.136.2/src/backend.rs:128`).
- `lower.rs:1564-1566` calls `state.module.define_function(func_id, &mut context)`.
- In `cranelift-object-0.136.2/src/backend.rs:442-489`:
  - `define_function_with_control_plane` (`lines 442-475`) calls `ctx.compile(self.isa(), ctrl_plane)?`, captures `compiled.create_unwind_info(self.isa())?` when `self.unwind.is_some()`, maps `buffer.relocs()` via `ModuleReloc::from_mach_reloc(&reloc, &ctx.func, func_id)`, calls `define_function_inner`, and appends FDEs via `self.unwind.as_mut().add_function(...)`.
  - **`define_function_bytes` (`lines 477-489`) skips unwind capture completely** (`self.unwind` is private at `backend.rs:251`, and `unwind_info` doc lines `157-160` state this explicitly).
- On Mach-O (`Darwin arm64`), `cranelift-object`'s `UnwindBuilder::finish` (`src/unwind.rs:89-98`) returns `Ok(())` when no FDEs were emitted (so an empty or leaf-only module does not panic in our probe), while its doc comment warns non-empty Mach-O `__TEXT,__eh_frame` emission is unimplemented and panics at `finish`.
- **Crucial finding:** `CompiledCodeStencil::apply_params(&func.params)` (`cranelift-codegen-0.136.2/src/machinst/mod.rs:604-611`) returns a full `CompiledCode`, and `compiled.create_unwind_info_of_kind(&*isa, UnwindInfoKind::SystemV)` (`machinst/mod.rs:781-803`) **succeeds and produces identical unwind metadata** to a full `ctx.compile(...)`! Our prototype verified `unwind_replay_parity: PASS present=true equal_to_full=true`.
- **Relocation independence across reordering:** `ModuleReloc::from_mach_reloc` (`cranelift-module-0.136.2/src/module.rs:40-49`) reads `func.params.user_named_funcs()[reff]` at replay time, NOT baked `FuncId`/`DataId` numbers inside the stencil. So as long as `ctx.func.params` binds each local `UserExternalNameRef` to the *current* module's `(namespace, index)`, replaying stencils works even when every function and data object is declared in reverse order!

### 4.2 Standalone `--release` Prototype Measurements (`cranelift 0.136.2`)

An isolated Rust crate compiled outside the workspace pinned all Cranelift crates to `=0.136.2` (`incremental-cache` + `cranelift-object` + `zstd 0.13.6`). Each function contains loops, shifts/rotates, local SSA variables, reads from a sibling NUL-terminated data literal (`symbol_value` + `uload8`), calls to an imported C runtime symbol (`rt_mix`), and sparse calls to sibling helpers, plus a `fab_entry` driver. Timings are **median of 5 iterations** (`obj` linked with `cc -O2` and executed for parity checks).

| Metric | `n = 150` Functions | `n = 500` Functions | Notes |
| --- | ---: | ---: | --- |
| Emitted `.o` size | `40,184 B` | `133,152 B` | `649` / `2,166` total relocations |
| Full `define_function` total | `15.54 ms` | `55.06 ms` | `compile`: `14.75 ms` / `52.71 ms`; `ir`: `0.48 ms` / `1.55 ms`; `emit`: `0.13 ms` / `0.33 ms` |
| Cold `compile_stencil` + `serialize_compiled` | `19.86 ms` (`0.78×`) | `76.73 ms` (`0.72×`) | One-time serialization overhead |
| Warm `0`-edit replay (`150/150` / `500/500` hits) | `7.84 ms` (**`1.98×`**)* | `19.02 ms` (**`2.89×`**) | Compilation genuinely skipped |
| Warm `1`-edit replay (`149/150` / `499/500` hits) | **`4.93 ms` (`3.15×` total / `3.51×` compile)** | **`19.88 ms` (`2.77×` total / `2.99×` compile)** | `key_overhead`: `1.59 ms` (`n=150`) / **`9.86 ms` (`n=500`, 50% of replay!)** |
| Raw `postcard` stencil size | `34,344 B` (`229 B/fn`) | `114,600 B` (`229 B/fn`) | In-memory serialized `CachedFunc` |
| **Loose** per-stencil Zstd-1 | `30,256 B` (`202 B/fn`, **`1.14×`**) | `101,143 B` (`202 B/fn`, **`1.13×`**) | Individual ~229 B blobs barely compress |
| **Packed** concatenated Zstd-1 / Zstd-3 | — | **`5,341 B` (`11 B/fn`, `21.46×`)** / `5,176 B` (`22.14×`) | **`18.9×` smaller than loose per-file Zstd-1!** |
| `UnwindInfoKind::SystemV` present | `150/150` (`0` absent) | `500/500` (`0` absent) | Identical to full compile on replay parity probe |

*\*In the initial un-probed prototype run, `n=150` `warm_0edit` measured `4.32 ms` (`3.75×` total / `4.22×` compile) and `n=500` `key_overhead` measured `6.32 ms` (`30%` of replay).*

### 4.3 Link & Execute Correctness Parity Matrix (`cc -O2`, `n = 150`)

| Test Case | Hits / Misses | Executed Output | Parity vs. Fresh Full Compile |
| --- | :---: | :---: | :---: |
| Baseline seeded replay | `150 / 0` | `7095560498949055268` | **PASS** (exact match) |
| **Edit 1 function body** (`f_75` bias changed) | **`149 / 1`** | `7775664245085738746` | **PASS** (differs from base, exact match with fresh edit) |
| **Reverse ALL function & data declarations** (`FuncId` & `DataId` reversed!) | **`150 / 0`** | `7095560498949055268` | **PASS** (relocations resolve via `ctx.func.params`) |
| **Edit sibling data literal** (`str_lit_0000` lengthened, shifting offsets) | **`150 / 0`** | `7748443329887355692` | **PASS** (differs from base, exact match with fresh edit) |

### 4.4 Concrete API Path for Preserving Unwind, Relocations, Alignment, and Shims in `radix-mir-clif`

1. **Avoid double-hashing:** `compute_cache_key` consumes **`30%–50%`** of replay wall time (`6.32–9.86 ms` on `n=500`). When `radix-mir-clif` already computes the post-semantic per-function key (§3.3, binding Cranelift `VersionMarker`, `isa_flags_hash_key`, and flags), it can look up stencils directly by that digest and call `try_finish_recompile(&ctx.func, &blob)` without calling `compute_cache_key` on Cranelift IR a second time (retaining `compute_cache_key` behind a debug/shadow verification flag).
2. **Preserve unwind metadata before enabling `unwind_info(true)`:** Because `cranelift-object` `0.136.2`'s `define_function_bytes` skips `self.unwind` capture and `ObjectModule::unwind` is private, production code must **not** call `define_function_bytes` on unwind-enabled ELF/COFF builds. Instead, choose one of:
   - **Preferred (minimal):** Upstream or carry a small `ObjectModule::define_function_compiled(&mut self, func_id, ctx, compiled: &CompiledCode)` helper (matching `backend.rs:451-474` without calling `ctx.compile`) — reuses `compiled.buffer.alignment`, `ModuleReloc::from_mach_reloc`, `compiled.create_unwind_info(self.isa())`, and `UnwindBuilder::add_function`.
   - **Alternative:** Emit `.text`, relocations, and `.eh_frame` directly through `object::write::Object` when replaying cached stencils.
3. **Always regenerate entry shims fresh:** `define_entry_shims` (`faber_clif_incipit`, C `main`, `--help` text, display tokens) is tiny and depends on module-wide entry metadata; never cache shims per function.
4. **Storage prerequisite (`#735`):** Never write one loose file per function. Store packed stencils inside Experiment T's **`seg-log-4m`** rotating immutable segments + log-delta index (`~4–5` files, `0` fsyncs, zero-write read-only hits, `21.46×` Zstd-1 compression).
5. **Ceiling caveat:** On our synthetic `pkg_500` module (`10,522` LOC of 20-line helpers), saving `35.2 ms` of Cranelift codegen out of `2,695.6 ms` end-to-end is only **`1.3%`**. Before scheduling production implementation, profile `faber build -t clif` on a real large-body workload (such as `emitters/wasm/src/emit.fab`, `6,392` lines with complex functions) to verify whether Cranelift codegen accounts for a large enough share (≥20%–30%) to justify the complexity.

---

## 5. Wasm Backend (`emitters/wasm`) Context & Relocation Study

### 5.1 What `fragment_cache.fab` Currently Binds

In `emitters/wasm/src/fragment_cache.fab:514-635`, `compute_sym_ctx_digest` hashes:
- `units` (`canonical_key`, display tokens, order-sensitive)
- `mod.types` (exact type index ordering)
- `mod.imports` (runtime imports and struct constructors, exact `type_idx`)
- `mod.structs` (`def_id`, `genus_id`, fields, `ctor_import_idx`, JSON wire keys)
- **`fn_decls`** — including **final `fd.type_idx` and `fd.wasm_fn_idx`** (lines `591-592`) and policy keys
- `struct_methods`, `iface_impls`, `struct_fn_sidx/slot/ty_id`
- `const_decls` (full S-expression AST subtrees, span-stripped)

Meanwhile, string literals already use **`StrReloc`** (`code_pos`, `old_leb_len`, `text`; `replay_fn_body`, lines `925-946`), which re-interns each string dynamically via `mod.intern_string(rel.text)` and patches the LEB128 offset during replay.

### 5.2 Empirical 6-Category Edit Invalidation Results (`n = 150`, `3,172` LOC)

Each variant modified `wasm_edit_base` (`151` functions, `133,030 B` `.wasm`, `121,859 B` `.fwlf`), built with matched `faber` + `faber-emit-wasm`, and decoded the real `FWLF` binary header:

| Edit Category | `module_digest` Same? | `sym_ctx_digest` Same? | `.fwlf` Bytes / Funcs | Current Module-Level L3 (`.fwlf`) | Per-Fn Cache Retaining `sym_ctx_digest` | Why |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| `base` | `true` | `true` (`9c9429bf898dfe64`) | `121,859 B` / `151` | HIT (`151/151`) | HIT (`151/151`) | Unchanged |
| **1. `pure_body`** *(constant edit in `helper_0075`)* | `false` | **`true`** (`9c9429bf898dfe64`) | `121,859 B` / `151` | **MISS (`0/151`)** | **HIT (`150/151`)** | Same `fn_decls`, types, imports, consts |
| **2. `add_local`** *(new local in `helper_0075`)* | `false` | **`true`** (`9c9429bf898dfe64`) | `121,967 B` / `151` | **MISS (`0/151`)** | **HIT (`150/151`)** | Locals are function-private |
| **3. `add_string`** *(new string literal in `helper_0075`)* | `false` | **`true`** (`9c9429bf898dfe64`) | `121,877 B` / `151` | **MISS (`0/151`)** | **HIT (`150/151`)** | `StrReloc` handles data offset dynamically |
| **4a. `add_fn_top`** *(new helper at top)* | `false` | **`false`** (`2b4f63ba2876ac02`) | `122,030 B` / `152` | **MISS (`0/152`)** | **MISS (`0/152`)** | `fn_decls` length + `wasm_fn_idx` shifted |
| **4b. `add_fn_bottom`** *(new helper at bottom)* | `false` | **`false`** (`f4f0d18b98182d74`) | `122,030 B` / `152` | **MISS (`0/152`)** | **MISS (`0/152`)** | `fn_decls` length changed |
| **5. `reorder_two`** *(swap `helper_0050` ↔ `helper_0100`)* | `false` | **`false`** (`505050adc9e8f99c`) | `121,859 B` / `151` | **MISS (`0/151`)** | **MISS (`0/151`)** | `fn_decls` order + `wasm_fn_idx` shifted |

### 5.3 Recommendation for Wasm

**`NO-GO` on per-function Wasm caching before Track O / BFAB (`#645`) and symbolic relocation.**

1. **Low ceiling:** Even if symbolic relocation achieved a `100%` sibling hit rate across all 6 edit categories, skipping 100% of Wasm function lowerings saves only **`11.5 ms` (`1.8%`)** on `pkg_150` and **`55.5 ms` (`2.8%`)** on `pkg_500`.
2. **Wrong bottleneck:** `faber-emit-wasm` spends **~88%–90%** of its wall time (`~481–538 ms` on `pkg_500`) parsing the `9.48 MB` compact HIR S-expression text, computing `sym_ctx_digest`, and assembling the `.wasm` binary — exactly the cost Track O / BFAB binary IR (`#645`) is designed to remove.
3. **High complexity if rushed:** Removing `fd.wasm_fn_idx`, `fd.type_idx`, and `mod.imports` indices from `sym_ctx_digest` requires adding full symbolic call/type/import/table-slot relocation records to `CachedFnBody` (extending `StrReloc`) and maintaining fail-closed bounds checks on every LEB128 patch — all to save `< 3%` of build time today. Retain the current bound `sym_ctx_digest` verbatim.

---

## 6. Deferred: Frontend Semantic Body-Skipping Prerequisites

Consistent with `#736` and `#720`, **intra-module frontend semantic body-skipping stays deferred.** Before any prototype attempts to skip analyzing unchanged function bodies inside a single `.fab` file, all five prerequisites must hold:

1. **Explicit, validated per-body dependency manifests:** Every skipped body must declare and verify its complete read set — referenced template/default parameter bodies, compile-time constant reads, inferred effect summaries, closure captures, generic instantiations, and recursive/mutually-recursive SCC membership (any missing or ambiguous evidence forces a wider recheck).
2. **Unconditional global pass recomputation:** Device demand (`kernel_requirements` constant seeding & transitive summaries), `device_helper_specialize`, `float_widen`, export/interface surface checks, and whole-module coherence checks must always run across the full module graph.
3. **Source-order diagnostic remapping:** Cached diagnostics emitted by skipped bodies must have byte/line spans shifted across preceding line-count edits, merged with freshly emitted diagnostics in exact source order, and **only then** passed through warning policy (`--deny-warnings`) and diagnostic caps.
4. **Shadow-mode zero-divergence gate:** Run skipped-body analysis in shadow mode alongside full analysis on large single-file packages (including real codebase files like `emitters/wasm/src/emit.fab`) and require **0** divergences across HIR output, semantic tables, device specialization, and diagnostics.
5. **Adversarial negative tests:** Include both directions of the rounding-sensitive host/device counterexample (§3.2), constant-argument seeding transitions (`call_graph.rs`), macro/default-body edits, closure capture shifts, and recursive-group edits.

---

## 7. Phased Implementation Roadmap (Ready for Sub-Issue Decomposition)

Rather than prematurely implementing per-function backend caches that save `1.3%–2.8%` on synthetic small-body files, sequence the work by measured end-to-end payoff:

| Phase | Scope | Dependencies | Expected Payoff / Exit Gate |
| --- | --- | --- | --- |
| **Phase 0 (Do Next — High ROI)** | Profile & cut **single-file parent time** (`1,416 ms` uncached / `3,343 ms` `v2` L1-miss on `pkg_500`): separate frontend analysis vs HIR validation vs `FBRB` Zstd-1 encode vs generation publish, and skip redundant publication when `frontend_skip_fallbacks` fires on a single-file package | None (`#727` landed) | Eliminates the **`2×` single-file `v2` edit regression** (`3.88 s → ~1.5–1.9 s` target) |
| **Phase 1 (Profile Gate for CLIF)** | Measure `radix-mir-clif` codegen share on **real large-body packages** (e.g. `emitters/wasm` itself, `6,392`-line `emit.fab`, plus ML/numeric kernels) using per-phase timers | None | Proceed to Phase 2 **only if** Cranelift `ctx.compile` accounts for ≥20% of edit build wall time |
| **Phase 2 (CLIF Stencil Core)** | Enable `incremental-cache` on `cranelift-codegen = "=0.136.2"`; implement post-semantic key (§3.3) skipping duplicate `compute_cache_key`; add `define_function_compiled` preserving unwind info on ELF/COFF; keep entry shims uncached; store packed stencils inside `#735`'s `seg-log-4m` ring | Phase 1 GO + `#735` `seg-log-4m` implementation | Zero-write read-only hits, `21×` packed compression, `< 6` store files, full parity on `edit1_body`, `reverse_decls`, `sibling_data_edit`, and **both** directions of §3.2 |
| **Phase 3 (Wasm Re-entry)** | Re-evaluate per-function Wasm caching + symbolic call/type/import relocations **only after** Track O / BFAB (`#645`) eliminates compact HIR text parsing in `faber-emit-wasm` | `#645` (BFAB v1) | Re-benchmark lowering share inside `faber-emit-wasm`; only implement symbolic relocation if lowering becomes ≥40% of child wall time |
| **Phase 4 (Frontend Body-Skipping)** | Implement §6 prerequisites behind shadow-mode comparator on large single-file packages | Phase 0 + Phase 2 | `0` divergences across full shadow corpus + negative tests before enabling |

---

## 8. Reproducible Verification Notes

All experiments ran in an isolated temporary directory (`TMP_DIR="$(mktemp -d)"`, cleaned with `trash "$TMP_DIR"`, never `rm`) with zero repository edits:

1. **Matched release binaries:** `cargo build --locked --release -p faber`, copied to `$TMP_DIR/faber-default`; built in-tree Wasm emitter with `"$TMP_DIR/faber-default" build -t clif -o "$TMP_DIR" emitters/wasm` and installed behind a Python timing shim at `$TMP_DIR/fake_home/.faber/emitters/faber-emit-wasm`.
2. **Rounding-sensitive soundness check:** Generated `soundness_host_only`, `soundness_dual_called`, and `soundness_dev_only` (byte-identical `fn shared(f32 hi) → f32 { return (hi * hi) / hi }`) and executed each with `"$TMP_DIR/faber-default" run <file> --device cpu`.
3. **Single-file pipeline & Wasm invalidation suite:** Generated `pkg_150` (`3,172` LOC) and `pkg_500` (`10,522` LOC) plus the 6 `wasm_edit_*` variants (`pure_body`, `add_local`, `add_string`, `add_fn_top`, `add_fn_bottom`, `reorder_two`); recorded median-of-5 timings across `check`, `emit -t hir`, `build -t clif`, `build -t wasm` (`--no-ir-cache`, warm L1, `edit1`, toggled 100% L3 hit), and parsed `FWLF` binary headers for `module_digest` / `sym_ctx_digest` / `func_count`.
4. **Cranelift `0.136.2` stencil prototype:** Standalone `--release` Cargo crate pinning `cranelift-{codegen,frontend,module,native,object} = "=0.136.2"` (`incremental-cache` enabled) and `zstd = "0.13.6"`; benchmarked `n = 150` and `n = 500` (median of 5), measured loose vs packed Zstd-1/Zstd-3, checked `SystemV` unwind replay parity, and linked/executed all parity objects with `cc -O2`.
