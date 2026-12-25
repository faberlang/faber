# LLVM incremental `-O3`, CGU partitioning, and ThinLTO boundary

Status: normative Phase 0 design document (`emitters/llvm`, #2386 / #2398).

Companion contracts:

- Lowering contract: [`llvm-lir-contract.md`](llvm-lir-contract.md) (#2393)
- LIR wire format: [`lir-wire-v1.md`](lir-wire-v1.md)
- IR versioning & capabilities: [`ir-versioning-and-capabilities.md`](ir-versioning-and-capabilities.md)
- Post-semantic caching soundness: [`ir-cache-per-function-experiment-u.md`](ir-cache-per-function-experiment-u.md) (#736)
- Packed store findings: [`ir-cache-packed-store-experiment-t.md`](ir-cache-packed-store-experiment-t.md) (#735)
- BFAB v1 container spec & O4 gate: [`bfab-v1-spec.md`](bfab-v1-spec.md) (#351), [`bfab-production-decision-o4.md`](bfab-production-decision-o4.md) (#621)

This document settles the Phase 4 incremental `-O3` ThinLTO, codegen-unit (CGU) partitioning, `V2Store` cache-integration, and polyglot distributed ThinLTO boundaries before Phases 1–3 implement codegen. Nothing in this document changes compiler, runtime, cache, or plugin behavior on its own.

## 1. Deterministic CGU partitioning and linkage

### 1.1 Goals and single-CGU vs multi-CGU modes

Canonical LIR (`crates/radix-lir/src/program.rs`) models a compiled `Program` as four collections: `data: Vec<DataObject>`, `imports: Vec<Import>`, `functions: Vec<Function>`, and `entries: Vec<Entry>`.

- **Phases 1–3 (single-CGU mode, `K = 1`):** One LIR `Program` lowers to one textual LLVM 18+ `.ll` module (`llvm-lir-contract.md` §1.2–§1.3). All internal `Function`s use `internal` linkage (`@__faber_fn_<id>`) and all `DataObject`s use `private` linkage (`@__faber_data_<id>`).
- **Phase 4 (multi-CGU mode, `K ≥ 1`):** The emitter partitions `Function`s and `DataObject`s deterministically into `K` CGUs (`cgu-0` .. `cgu-(K-1)`), plus an uncached entry-adapter CGU (`entry`) whenever `program.entries` is non-empty. Unchanged CGUs reuse cached bitcode (`.bc`) / ThinLTO objects without rerunning LLVM optimization passes or codegen, while `lld` performs incremental ThinLTO across CGUs.

Both modes execute the **same lowering code**; only the partition map, symbol-naming policy, and linkage/visibility hooks differ.

### 1.2 Partitioning algorithm

CGU assignment MUST be a pure function of validated `Program` contents and the explicit partition configuration (`cgu_count` / target byte threshold). It MUST NOT depend on wall-clock time, PIDs, filesystem paths, memory addresses, or hash-map (`HashMap` / `DenseMap`) iteration order.

1. **Compute deterministic item keys:**
   - Each `Function` receives a canonical sort key: `(stable_fn_key(f), f.id.0)`.
   - Each `DataObject` receives a canonical sort key: `(stable_data_key(d), d.id.0)`.
2. **Assign functions to CGUs (`0..K`):**
   - For `K == 1`: every `Function` maps to CGU `0`.
   - For `K > 1`: sort `functions` strictly by canonical sort key, then assign each function either:
     - **Size-balanced deterministic bins (default for `K > 1`):** greedy assignment using a deterministic estimated instruction weight (`sum(block.insts.len() + 1)` across `f.blocks`) to the lowest-total-weight CGU (breaking ties by lowest CGU index `0..K`), or
     - **Modulo stable key (opt-in incremental stability mode):** `hash64(stable_fn_key(f)) % K`, which minimizes cross-CGU reshuffling when unrelated functions are added or removed at the cost of slightly higher size variance.
   - Whichever policy is selected is encoded explicitly in the CGU cache key (§2.3) and partition manifest.
3. **Assign `DataObject`s:**
   - Scan `Op::DataAddr(data_id)` across all `Function`s (sorted by CGU index, then `Function` key) to build the exact set `referrers(data_id)` of CGUs referencing each `DataObject`.
   - **Zero referrers:** omit from emitted CGUs (or retain in CGU `0` only if required by an authored `section` obligation).
   - **Single referrer (`|referrers(d)| == 1`):** co-locate `d` in its sole referencing CGU with `private` linkage so ThinLTO and backend optimizers can constant-fold or dead-strip it without cross-module symbols.
   - **Multiple referrers (`|referrers(d)| > 1`):** assign `d` to a single deterministic owning CGU — either `min(referrers(d))` or a dedicated read-only data CGU (`data`) — emitted as a definition with cross-CGU linkage (§1.4); every other referencing CGU emits an `external constant` / `external global` declaration matching `d.readonly`, `d.align`, and `d.section`.
4. **Isolate entry adapters (`Entry`):**
   - `EntryKind::Main` (`@__faber_program_entry_v1`), `EntryKind::Export`, and `EntryKind::Test` wrappers (`llvm-lir-contract.md` §5.4) emit into a dedicated `entry` CGU (or directly in CGU `0` when `K == 1`).
   - Entry adapters are tiny, depend on whole-program entry metadata and localized display tokens, and MUST NOT be cached across builds (matching Experiment U §4.4 item 3).
5. **Emit declarations lazily in sorted order:**
   - Each CGU emits `declare` statements **only** for the `Import`s, cross-CGU `Function`s, cross-CGU `DataObject`s, and LLVM intrinsics actually referenced within that CGU, sorted lexicographically by LLVM symbol name.
   - No CGU may depend on the declaration order of items in `Program` or on unreferenced peer CGUs.

### 1.3 Stable symbol names, `ModuleID`, and `source_filename`

#### `ModuleID` and `source_filename`

LLVM ThinLTO computes a module hash over each module's bitcode (including its module identifier/metadata) to disambiguate promoted `internal` / `private` symbols across modules. Temporary paths, PIDs, or absolute checkout directories destroy reproducibility and cause false cache misses in both `V2Store` and `lld --thinlto-cache-dir`.

| Mode | `; ModuleID` | `source_filename` | Forbidden content |
| --- | --- | --- | --- |
| Single-CGU (`K = 1`) | `"<sanitized_program_name>"` | `"<sanitized_program_name>"` | Temp dirs, absolute host paths, PIDs, timestamps, random suffixes |
| Multi-CGU (`K > 1`) | `"<sanitized_program_name>::cgu-<NNN>"` | `"<sanitized_program_name>::cgu-<NNN>"` | Temp dirs, absolute host paths, PIDs, timestamps, random suffixes |
| Entry CGU (`K > 1`) | `"<sanitized_program_name>::entry"` | `"<sanitized_program_name>::entry"` | Temp dirs, absolute host paths, PIDs, timestamps, random suffixes |
| Dedicated data CGU (if used) | `"<sanitized_program_name>::data"` | `"<sanitized_program_name>::data"` | Temp dirs, absolute host paths, PIDs, timestamps, random suffixes |

`<sanitized_program_name>` contains only portable logical program identity (e.g. package name or normalized logical module name). `<NNN>` is zero-padded decimal CGU index (`000`, `001`, ...).

#### Symbol names across single-CGU vs multi-CGU

In `crates/radix-lir/src/program.rs`, `FuncId` and `DataId` are sequential numeric IDs unique within one `Program` snapshot, while `Function.name` and `DataObject.name` are not guaranteed unique (`llvm-lir-contract.md` §5.2 notes distinct `DataObject`s may share a `name`).

- **Phases 1–3 (`K = 1`, single `Program` snapshot):** `@__faber_fn_<id>` and `@__faber_data_<id>` (`llvm-lir-contract.md` §5.2–§5.3) are unique, unprefixed (LLVM adds Mach-O leading `_`), and deterministic for that `Program`.
- **Phase 4 (`K > 1`, cross-CGU):** numeric `FuncId`/`DataId` shift whenever an unrelated item is inserted or reordered, invalidating sibling CGUs whose bodies did not change. Therefore, Phase 4 MUST derive cross-CGU symbol names through the same centralized symbol-naming hook:
  - **Functions:** `@__faber_fn_<stable_slug>_<disambig>` where `<stable_slug>` is derived from a canonical sanitized `Function.name` and `<disambig>` is a deterministic short digest (or ordinal only within a collision group sorted by signature + body hash) that stays stable across unrelated insertions/reorderings.
  - **DataObjects:** `@__faber_data_<content_sha256_prefix>` for `readonly` objects (naturally deduplicating identical literals across CGUs) or `@__faber_data_<stable_slug>_<disambig>` for mutable globals (preserving distinct object identity whenever `DataAddr` is observable).
  - **Entries:** `@__faber_program_entry_v1` (`ccc`) for `EntryKind::Main`, and `"<entry.name>"` for `EntryKind::Export` / `EntryKind::Test`, enforcing the reserved-symbol guard (`llvm_reserved_entry_symbol`, `llvm-lir-contract.md` §5.4).
  - **Imports:** exact `"<imp.name>"` (`ccc`), matching `runtime/clif/src/rt_v1.rs` and C ABI libraries.

All symbols in `.ll` / `.bc` remain **unprefixed**; Mach-O leading underscores are inserted by LLVM's backend, never written by `emitters/llvm`.

### 1.4 Linkage and visibility matrix across CGUs

ThinLTO summary-based importing can import `external` definitions across CGUs freely and promote `internal`/`private` definitions only when needed for inlining — provided non-exported cross-CGU definitions have `external` linkage so callers in peer CGUs can link against them even without inlining.

| Program item | Single-CGU (`K = 1`, Phases 1–3) | Multi-CGU (`K > 1`, Phase 4) | Visibility (ELF / Mach-O) | Visibility (COFF / Win64) |
| --- | --- | --- | --- | --- |
| `Function` referenced only in its owning CGU | `internal` | `internal` | *(local)* | *(local)* |
| `Function` referenced from another CGU (or `Entry` target) | `internal` | `external` (`dso_local`) | `hidden` | *(default, no `dllexport`)* |
| `EntryKind::Main` adapter (`@__faber_program_entry_v1`) | `external` (`define ccc i32`) | `external` (`define ccc i32`) | `hidden` (linked with `ISA_ENTRY_TRAMPOLINE_C`) | *(default)* |
| `EntryKind::Export` / `EntryKind::Test` wrapper | `external` | `external` | `default` | *(default / explicit export)* |
| `DataObject` referenced only in its owning CGU | `private` | `private` | *(local)* | *(local)* |
| `DataObject` referenced from multiple CGUs | `private` | `external` (`dso_local`) in owner; `external` declaration in peers | `hidden` | *(default, no `dllexport`)* |
| `Import` (`faber-rt-v1` / C ABI) | `declare ccc` | `declare ccc` (only in CGUs that call it) | *(external decl)* | *(external decl)* |
| LLVM intrinsic (`@llvm.*`) | `declare` | `declare` (only in CGUs that use it) | *(intrinsic)* | *(intrinsic)* |

Additional linkage rules:

1. **Calling convention exactness:** `fastcc` (`CallConv::FaberFast`) vs `ccc` (`CallConv::PlatformC`) MUST match between every `define` and every cross-CGU `declare`. Calling a `fastcc` function through a `ccc` declaration (or vice versa) is UB in LLVM. `CallIndirect` keeps its explicit call-site `sig.cc` (`llvm-lir-contract.md` §3.23).
2. **`readonly` vs `global` and `unnamed_addr`:** Preserve `DataObject.readonly` (`constant` vs `global`), `DataObject.align`, and authored `DataObject.section` on both definitions and cross-CGU declarations. Do **not** attach `unnamed_addr` to mutable globals or to `readonly` objects whose pointer identity may be compared; `local_unnamed_addr` is permitted on `internal`/`hidden` definitions only when address comparison semantics are unaffected (or omit conservatively in Phase 4 initial bring-up).
3. **Authored linker sections:** Preserve `Function.section` and `DataObject.section` verbatim on their owning definition (`llvm-lir-contract.md` §5.2–§5.3). Never invent optimization sections (such as `.text.hot` or `.text.unlikely`). Incompatible sections on a target fail closed (`llvm_unsupported_section`).
4. **No duplicate definitions:** Every `Function` and `DataObject` has exactly **one** owning CGU emitting its definition. All other CGUs emit declarations only.

### 1.5 Mandatory invariants for Phases 1–3

Phases 1–3 MUST preserve the following invariants from day one so Phase 4 CGU partitioning and ThinLTO drop in without rewriting codegen:

1. **Centralized symbol-naming hook:** Route every `Function`, `DataObject`, `Import`, and `Entry` symbol reference through single helper functions (`fn_symbol(id)`, `data_symbol(id)`, `import_symbol(id)`), never inline `format!("@__faber_fn_{id}")` strings inside instruction emission.
2. **Centralized linkage & visibility hook:** Route every `define`, `global`/`constant`, and `declare` header through helpers parameterized by `(is_cross_cgu, is_exported, target_profile)` so flipping `K = 1` → `K > 1` changes only those helpers.
3. **Deterministic iteration everywhere:** Never iterate over `HashMap` / `HashSet` when emitting definitions, declarations, imports, intrinsics, metadata nodes, or CGU tables. Emit items in deterministic sorted order so byte-identical inputs produce byte-identical `.ll`.
4. **Portable `ModuleID` and `source_filename`:** Never embed temp directory paths, absolute checkout paths, PIDs, wall-clock timestamps, or random IDs in `.ll`, `.bc`, comments, module flags, or metadata.
5. **Self-contained per-function lowering:** Lowering one `Function` reads only that `Function` plus read-only metadata (`Sig`s, `DataObject` headers, `Import` signatures) and records referenced declarations in a per-CGU set. No mutable global state leaks order-dependence between functions (e.g., no cross-function numbering of `!prof` metadata beyond deterministic per-CGU counters, no shared `alloca` hoisting).
6. **Zero hard-coded layout/offset assumptions:** Reference every `DataObject` symbolically via `data_symbol(id)` and every `Function` via `fn_symbol(id)` — never pack all `DataObject`s into one monolithic byte array indexed by global byte offsets, which would invalidate every CGU on a single string literal edit.
7. **Strict semantic flags preserved for cross-module inlining:** Never emit `nsw`, `nuw`, `exact`, `inbounds`, `fast`, `nnan`, `ninf`, `nsz`, or `contract` (`llvm-lir-contract.md` §3). ThinLTO cross-module inlining propagates IR flags across CGU boundaries; keeping strict semantics ensures inlining never introduces poison/UB or changes rounding.
8. **Exact alignment, volatility, and trap contracts:** Preserve `AlignFact::effective_bytes`, `MemFlags::volatile`, `BlockHint` advisory `!prof` weights, and `@__faber_rt_v1_trap_kind_site` `TrapKind` discriminants (`llvm-lir-contract.md` §3.3, §3.16–§3.17, §5.5).
9. **Entry adapter isolation:** Keep `@__faber_program_entry_v1` and `Export`/`Test` wrapper emission in a dedicated function separate from internal LIR function lowering so Phase 4 can emit them into an uncached `entry` CGU directly.
10. **Exact `target triple` and `target datalayout`:** Emit identical triple and datalayout across all CGUs participating in a single link (omitted only in explicit target-neutral preview mode). ThinLTO refuses or miscompiles modules with mismatched datalayouts.

## 2. `V2Store` and L3 plugin fragment staging integration

### 2.1 Existing `V2Store` and Wasm L3 staging contract

Phase 4 LLVM CGU caching reuses the live `V2Store` architecture in `crates/radix-program/src/ir_cache/store_v2.rs`, unified budget accounting in `crates/radix-program/src/ir_cache/store_v2_budget.rs`, and parent-owned plugin fragment staging in `crates/faber/src/commands/ir_cache_wasm_fragments.rs`:

- **Isolated v2 root (`store_v2.rs`):** `STORE_V2_RELATIVE_ROOT = "target/faber/ir/v2"` (`STORE_V2_SCHEMA_VERSION = 2`), physically separate from legacy v1 (`target/faber/ir/v1`). Shared subdirectories include `heads/<route>.json`, `generations/<generation_id>.json`, `blobs/`, `tmp/`, `outputs/`, `wasm-fragments/`, and `budget-state.json`.
- **Two-lock ordering contract (`store_v2.rs`):**
  1. `lifetime.lock` is always acquired **first**: readers and publishers hold `LifetimeSharedLease` (read-only file handle, **zero disk writes** on pure reads, never upgraded to exclusive); GC and explicit clean acquire `LifetimeExclusiveLease` via non-blocking `try_lock()`.
  2. `commit.lock` is always acquired **second** (after `lifetime.lock`) as an exclusive `CommitLockGuard`, held briefly solely for head compare-and-swap and budget admission checks.
  - On contention: GC returns `V2GcOutcome::DeferredContended` and clean returns `V2CleanOutcome::Busy`. When reliable OS advisory locking is unavailable, operations fail closed with `V2StoreError::LockUnavailable` / `V2MissReason::LockUnavailable`. `V2Store::probe_locks` returns non-enumerating `V2LockProbe` / `V2LockContentionStatus`.
- **Unified storage budget (`store_v2_budget.rs`, `maintenance.rs`):**
  - Default ceiling `DEFAULT_MAX_BYTES = 256 MiB`, default stale temp age `DEFAULT_STALE_TMP_AGE = 60 min`, reservation stale age `RESERVATION_STALE_AGE = 5 min`, accounting refresh interval `ACCOUNTING_REFRESH_INTERVAL = 30 s`, bounded temporary overshoot `budget_overshoot_limit` (`max_bytes / 16`, capped at `16 MiB`).
  - Publishers call `V2Store::reserve_budget(budget, incoming_bytes, protected_routes)` returning an RAII `V2BudgetReservation` (holding **no** OS lock across its lifetime; finalized via `commit` / `commit_rescan` or auto-released on `Drop`). `budget-state.json` updates only on writes, reservations, and GC — never on warm reads.
- **Parent-owned staging & atomic publication (`ir_cache_wasm_fragments.rs`):**
  - Child emitter plugins **never** write directly into shared cache directories.
  - `WasmFragmentSession::open` acquires a `LifetimeSharedLease` via `store.acquire_lifetime_shared_for_write()`, creates a private per-invocation staging directory `<v2_root>/tmp/wasm-frag-stage-<pid>-<seq>/` guarded by `StageDirGuard`, and passes the child three environment variables: `FABER_WASM_FRAGMENT_CACHE_DIR` (read-only lookup dir), `FABER_WASM_FRAGMENT_STAGE_DIR` (private staging dir), and `FABER_WASM_FRAGMENT_MAX_STAGE_BYTES` (bounded cap, `min(budget.max_bytes, MAX_WASM_FRAG_STAGE_BYTES)` where `MAX_WASM_FRAG_STAGE_BYTES = 64 MiB`).
  - **Field drop-order invariant:** `stage_guard` drops **before** `lifetime_lease` so staging cleanup always completes while the shared lease is held.
  - `finish_and_publish` waits for clean child exit (and emitter digest re-verification), validates every staged file in Rust (non-symlink regular file, canonical containment under `canonical_stage`, exact filename-to-digest stem match, size cap, magic/version/schema header, structural bounds, exact EOF, and checksum), removes the private staging directory while still holding `lifetime_lease`, **releases `lifetime_lease` before calling `V2Store::reserve_budget`** (so GC can acquire exclusive `lifetime.lock` if headroom is needed), then acquires a fresh `LifetimeSharedLease` and publishes each valid artifact atomically (`hard_link` for new destinations, `rename` when replacing a corrupt destination).
  - If the parent is killed mid-emission, the OS releases `lifetime.lock` immediately; the child only holds its private `tmp/` stage path, and subsequent `collect_garbage` / `clean` runs reap orphaned staging dirs safely.
- **Durability and local checkout trust boundary (`store_v2.rs`):**
  - Disposable v2 cache writes skip `sync_all`, `sync_data`, and parent-directory `fsync` to avoid write amplification. Integrity digests protect against accidental corruption, truncation, and crash reordering inside a trusted local checkout.
  - **Explicit trust boundary:** SHA-256 digests are **not** cryptographic signatures against an adversary with write access to the checkout or cache directory. Reusing cached native-code bitcode (`.bc`) or object files (`.o`) inherits this exact local-checkout trust boundary and must NOT be treated as safe across untrusted shared cache directories without external signing/isolation.

### 2.2 Mapping LLVM CGU `.bc` and ThinLTO artifacts onto `V2Store`

Phase 4 adds a parallel emitter-scoped subtree under `target/faber/ir/v2/` without altering existing `heads/`, `blobs/`, `outputs/`, or `wasm-fragments/` semantics:

| `V2Store` component | Wasm L3 precedent (live) | Phase 4 LLVM CGU mapping |
| --- | --- | --- |
| Shared read-only lookup dir | `wasm-fragments/<emitter_sha256>/<module_digest>.fwlf` | `llvm-fragments/<emitter_sha256>/<cgu_cache_key>.bc` (plus optional `.o` for non-LTO incremental rebuilds) |
| Private per-invocation staging dir | `tmp/wasm-frag-stage-<pid>-<seq>/` | `tmp/llvm-frag-stage-<pid>-<seq>/` |
| Child environment variables | `FABER_WASM_FRAGMENT_{CACHE_DIR,STAGE_DIR,MAX_STAGE_BYTES}` | `FABER_LLVM_FRAGMENT_{CACHE_DIR,STAGE_DIR,MAX_STAGE_BYTES}` |
| Named route head (`V2HeadRoute`) | `wasm-build`, `wasm-emit` (alongside `lir`) | `llvm-build`, `llvm-emit` (distinct from `V2HeadRoute::lir()`) |
| Parent validation before publish | `validate_fwlf_bytes` (magic, version, HIR schema, bounds, trailer) | Regular non-symlink + canonical containment + filename-to-key match + size cap + LLVM bitcode wrapper/magic (`0x0B17C0DE` or `BC\xC0\xDE`) + embedded key/digest check (and optional `llvm-bcanalyzer` / verify hook in debug/doctor mode) |
| Atomic publication | `hard_link` (new) / `rename` (corrupt replace) under fresh `LifetimeSharedLease` + `V2BudgetReservation` | Identical protocol via shared staging helper extracted from `ir_cache_wasm_fragments.rs` |
| `lld` local ThinLTO cache | *(not applicable)* | Optional `target/faber/ir/v2/llvm-thinlto-cache/` (or external path when caller supplies `--thinlto-cache-dir`), registered in unified budget accounting and `clean` |
| Unified maintenance & audit | `store_v2_budget.rs` (`scan_wasm_fragments_subtree`), `store_v2.rs` (`V2StoreStatus`, `collect_garbage_with_policy`, `clean`, `clean_all`), `cache.rs`, `cache_doctor.rs` (`check_wasm_fragments`) | Extend the same five integration points for `llvm-fragments/` (and `llvm-thinlto-cache/` when inside `v2`), keeping `faber cache doctor` strictly read-only |

**Operational invariants for Phase 4:**

1. `faber-emit-llvm` **never** writes directly into `target/faber/ir/v2/llvm-fragments/`. It reads read-only from `FABER_LLVM_FRAGMENT_CACHE_DIR` and writes new artifacts only into `FABER_LLVM_FRAGMENT_STAGE_DIR` up to `FABER_LLVM_FRAGMENT_MAX_STAGE_BYTES`.
2. Parent cleanup removes `tmp/llvm-frag-stage-*` while holding `LifetimeSharedLease`, then releases that lease before invoking `V2Store::reserve_budget` so GC cannot self-defer against its own parent process.
3. All cached CGU artifacts count against the single unified `StorageBudget` in `budget-state.json`, are reclaimed by `faber cache gc` / `faber cache clean`, and are audited read-only by `faber cache doctor`.
4. **Packed storage consideration (Experiment T #735):** Unlike Experiment U's tiny ~229-byte per-function Cranelift stencils (which compressed `1.13×` loose Zstd-1 vs `21.46×` packed Zstd-1), CGU-level LLVM `.bc` files are coarser units (`K` bounded, typically tens of KiB to MiB each). Start with loose per-CGU `.bc` files matching `wasm-fragments/`; re-evaluate Experiment T's `seg-log-4m` ring only if real projects produce high small-file counts or metadata overhead.

### 2.3 Keying soundness rule (Experiment U #736)

Experiment U ([`ir-cache-per-function-experiment-u.md`](ir-cache-per-function-experiment-u.md) §3) proved with a live `faber run --device cpu` counterexample that **AST-level and signature-level cache keys are unsound in Faber**:

- The byte-identical function `fn shared(f32 hi) → f32 { return (hi * hi) / hi }` (`hi = 1.0e20`) silently flips observable output between `1.0e20` (host `f64`-widened) and `inf` (device per-op `f32`) based solely on a 1-line edit in a **caller** (`host_only` ↔ `dual_called` ↔ `dev_only`), via `crates/radix-semantic/src/passes/device_helper_specialize.rs` and `crates/radix-semantic/src/passes/float_widen.rs`.
- Constant-argument seeding in `crates/radix-semantic/src/passes/kernel_requirements/call_graph.rs` likewise mutates a callee's lowering demand solely from caller-side call sites.

**Mandatory Phase 4 CGU keying rule:** Every cached per-CGU `.bc` / `.o` entry MUST be keyed strictly **post-semantic and post-LIR lowering** — never from raw source AST hashes, declaration signatures, or unlowered HIR.

A CGU cache key is a domain-separated, length-prefixed SHA-256 over:

1. **Key & wire versions:** CGU cache key schema version, LIR `WireFamily` (`canonical` vs `legacy`), and LIR format/schema major version (`1`).
2. **Producer & toolchain identity:** `faber-emit-llvm` binary SHA-256, `producer_build_identity` (unknown/empty fails closed — never reuses), LLVM major/minor/patch version string (or tool binary digest).
3. **Target & codegen profile:** `target triple`, `target datalayout`, `-mcpu` / `-mattr` feature string, optimization tier (`-O0`..`-O3`), relocation/code model, ThinLTO summary emission flag, and partition policy/count (`K`, strategy).
4. **Canonicalized post-lowering LIR slice:** Every `Function` assigned to this CGU (in deterministic sorted order), including its `sig` (`cc`, `params`, `rets`), `section`, `slots`, `blocks` (with `BlockHint`, alpha-normalized `BlockId`/`ValId`/`SlotId`, all `Inst` ops/flags/alignments/orderings, and all `Term`s including `TrapKind` and `site`). Source spans and line numbers are excluded.
5. **Referenced `DataObject`s:** For each co-located `DataObject`, its `readonly`, `align`, `section`, and exact `bytes`; for each cross-CGU `DataObject` declaration, its stable symbol name, `readonly`, `align`, and `section`.
6. **Referenced external declarations:** Sorted list of `(symbol_name, sig)` for every cross-CGU `Function` and `Import` referenced by this CGU.

Because `float_widen`, `device_helper_specialize`, and `kernel_requirements` propagation all complete *before* canonical LIR is emitted, both directions of Experiment U's counterexample (`host_only → dual_called` and `dev_only → dual_called`) produce distinct LIR instruction sequences and distinct CGU keys automatically — zero false hits.

## 3. Whole-program `HostLirCache` vs per-module LIR and BFAB v1 boundary

### 3.1 Live inventory: `host_lir.rs` vs `frontend_skip.rs` and `host_mir.rs`

| Dimension | `HostLirCache` (`crates/radix-program/src/ir_cache/host_lir.rs`) | `FrontendSkip` (`frontend_skip.rs`, `semantic_digest.rs`) | `HostMirCache` (`host_mir.rs`) |
| --- | --- | --- | --- |
| Cache schema / wire version | `HOST_LIR_CACHE_SCHEMA_VERSION = 1`; `HostLirWireFamily::{Legacy, Canonical}` (`lir_schema_version = 1`) | `FRONTEND_SKIP_SCHEMA_VERSION = 1`; `SEMANTIC_DIGEST_SCHEMA_VERSION = 1` | `HOST_MIR_CACHE_SCHEMA_VERSION = 2`; `HOST_MIR_WIRE_SCHEMA_VERSION = 4` (`fbhm-v1`) |
| Granularity today | **Whole-program / entry-level** (`package_transport = true` for `HostLirRoute::Linked && spec.manifest_backed` in `crates/faber/src/commands/emit_lir.rs:892`, domain-separated from single-file/portable `package_transport = false` in both `DerivationKey` and outer `cache_key` SHA-256) | **Per-module** declaration-only provider skipping inside a package | **Per-module** plain-host local MIR caching |
| Store backing & route | `ManagedCache` over `GenerationStore::for_v2_route(store_root, V2HeadRoute::lir())`, `PayloadEncoding::Text`, `StoreFaultPolicy::FailOpen` (`emit_lir.rs:996`) | Pinned generation manifest (`FrontendSkipModuleEvidence` + `FrontendSkipLibraryFacts`) | `ManagedCache` (`ArtifactTier::Mir`) |
| Key basis | `module`, `input_ir_digest` (whole `PackageInputFingerprint::digest`), `imported_interface_digests`, `producer_version`, `producer_build_identity` (unknown fails closed), `edition`, `target_id` (e.g. `clif-host`), `HostLirAbiProfile` (`ptr_bytes`, `endian`, `stack_align`, `red_zone_bytes`, `simd_bytes`, `max_fast_returns`, `call_conv`, `layout_version`, `features`), `HostLirLoweringSettings` (`thread_arena`, `infer_kernel_helpers`, `extra_switches`), `package_transport` | `source_sha256`, `SemanticInterfaceDigest` (`DigestFreshness::Provable`, spans separated into `ProvenanceTable`), `ResolvedImportContract`, `ModuleRouteFacts`, `frontmatter_routes`, `local_edges`, `external_providers` | `source_digest`, `validated_hir_digest`, `imported_nominal_layouts_digest`, `imported_function_params_digest`, `imported_interface_digests`, `resolved_imports`, `HostMirLoweringPolicy` (`device_kernels = false`, `infer_kernel_helpers`, `air_lanes_as_host`, `no_fuse`, `profile_id`) |
| Eligibility / fail-closed gates | 3 gates: (1) exact `(module, ArtifactTier::Lir, tier_profile, derivation_key, metadata_digest)` match, (2) `BlobStore` length/SHA-256/safe-path verification, (3) caller revalidation (`validate_lir_sexp_bytes_for_family`). Warning-bearing builds stay uncached (`uncached_warnings_output`). | Strict non-device subset: zero warnings/errors, zero kernels/`@ nucleum`, zero `comptime`, zero generics/defaults/field-walk templates, zero CLI/test roots, unchanged external inputs | Strict plain-host subset: rejects `device_kernels`, kernels, eligible device helpers, tensor-edge-policy providers, generics, CLI programs, non-canonicalizable imported params, AIR backward bundles, imported device interfaces, removed templates, or unproven sidecars |

*(Note on stale comment in `host_lir.rs`: `HostLirCacheKeyError::PackageLirDisabled` still exists in the enum definition with a doc comment mentioning disabled package LIR, whereas `HostLirCacheKey::derive` and `emit_lir.rs:892` actively support and domain-separate `package_transport = true` — verified by `host_lir_test.rs` and `emit_lir_test.rs`.)*

### 3.2 Empirical measurement gate for per-module LIR lowering in Phase 4

Today, `HostLirCache` caches whole-program linked package LIR (`package_transport = true`), meaning any single-function body edit misses the `HostLirCache` entry and re-lowers the full package to LIR text before handing it to `faber-emit-llvm` for CGU splitting and `.bc` caching.

Do **not** speculatively extend `host_lir.rs` to per-module LIR units ahead of measurement. In Phase 4, run a quiet median-of-5 benchmark comparing **(A) whole-program `HostLirCache` + emitter-side CGU splitting** against **(B) per-module LIR lowering + per-module CGU caching** across three representative workloads:

1. A large single-file package (e.g., `emitters/wasm`, ~6,400 LOC main file, and synthetic `pkg_500`-scale `~10,500` LOC from Experiment U),
2. A medium multi-module package (`m12`–`m36` scale), and
3. A large multi-module package (`m80` scale).

Record stage-level wall time on **warm 1-body-edit builds** for: (i) frontend/HIR + `frontend_skip`, (ii) MIR lowering, (iii) LIR lowering + validation + text serialization, (iv) IPC transport read/decode in `faber-emit-llvm`, (v) CGU `.ll → .bc` optimization/codegen, and (vi) ThinLTO link.

**GO / NO-GO gate:** Extend `host_lir.rs` to per-module LIR units alongside emitter-side CGU splitting **only if all four** hold:

1. Upstream LIR lowering + validation + text serialization + transport decode accounts for **≥ 20%** of warm 1-body-edit end-to-end wall time on at least one representative multi-module workload (`m36`/`m80`).
2. Emitter-side CGU splitting alone cannot recover that cost (because the dominant cost occurs before `faber-emit-llvm` begins CGU codegen).
3. Per-module LIR reuse adopts explicit fail-closed eligibility gates matching `host_mir.rs` and Experiment U §3.3 (no cross-module `device_helper_specialize`, `kernel_requirements` constant seeding, or `float_widen` false hits — verified against both directions of Experiment U's counterexample).
4. **No single-file edit regression:** Remembering Experiment U §2.2 (where `v2` single-file L1-miss + publish turned a `1,992.7 ms` uncached build into `3,880.6 ms` when the sole module could not skip), single-file edit wall time under per-module LIR caching must not regress past `1.05×` of the uncached / whole-program baseline.

### 3.3 Why canonical text LIR stays default (and BFAB v1 stays optional)

Canonical text LIR (`+++ sexp lir`, `(lir (format 1) (requires (...)) ...)`) remains the **default IPC and cache transport format** for `emitters/llvm`.

[`bfab-v1-spec.md`](bfab-v1-spec.md) (#351) defines an experimental, opt-in binary container (`56`-byte header + `72`-byte sorted TOC entries + independent per-section SHA-256 + per-section string tables + optional `ITEM_INDEX`, with `TOC[i].tier_schema_version` carrying each tier's canonical `format` major and `(requires (...))` inside the section payload). BFAB v1 is strictly forbidden from inline text v1 `+++ signature` trailers (`signed_binary_forbidden`; cache authentication uses external manifest SHA-256 digests).

In the O4 production decision study ([`bfab-production-decision-o4.md`](bfab-production-decision-o4.md), #621, tested at `7d8aa938a1022fd37d57a34fd9378f528899a3b0`), BFAB v1 received **`NO-GO / REVISE`** and `H7` (#356, persisted BFAB cache variants) remains **deferred**:

| O4 gate criterion | Required | `m36-x4-b535` | `m80-x5-b535` | Status |
| --- | :---: | :---: | :---: | :---: |
| Output SHA-256 & runtime parity (`m8`–`m80`) | `PASS` | `PASS` (`10/10`) | `PASS` (`10/10`) | PASS |
| Transport byte size (informational) | smaller | `0.285×` (`7.4 MB` vs `26.0 MB`) | `0.284×` (`16.8 MB` vs `59.1 MB`) | PASS |
| Concurrent PGID peak RSS ratio | `≤ 1.00×` | `0.989×` (`1,346.9` vs `1,361.5 MiB`) | `0.990×` (`3,122.1` vs `3,154.0 MiB`) | PASS |
| Interleaved E2E wall-time ratio | `≤ 0.95×` | **`1.157×`** (`2.256` vs `1.949 s`) | **`1.158×`** (`5.189` vs `4.481 s`) | **FAIL** |

Both sides contributed to the O4 wall-time miss on `m80`: parent Rust BFAB writer added `+0.210 s` (`1.092×`) and the Faber plugin reader added `+0.578 s` (`1.253×`).

**Conditions for adding BFAB v1 as an optional LIR binary transport later:**

1. O4 re-entry gates pass on `m36` and `m80` (with `--no-ir-cache` cold isolation): `all_parity_ok == true`, concurrent PGID peak RSS `≤ 1.00×` compact text, writer-only `≤ 1.00×` compact text, and E2E wall time `≤ 0.95×` compact text.
2. Independent Rust codec and pure-Faber reader maintain `63/63` golden-vector parity against `docs/design/bfab-v1-vectors/manifest.json`.
3. LIR-specific measurements confirm BFAB v1 beats canonical text LIR end-to-end on LIR payloads directly (HIR transport ratios do not automatically transfer to smaller LIR payloads).
4. Even after passing (1)–(3), BFAB v1 remains **opt-in behind explicit capability negotiation** (`"lir"` section with `tier_schema_version = 1`), never replacing canonical text LIR as the default without a separate promotion decision.

## 4. Polyglot distributed ThinLTO contract

### 4.1 `--emit=bc` and ThinLTO summary bitcode

Textual `.ll` remains the zero-toolchain default of `faber emit -t llvm` (`llvm-lir-contract.md` §1.2). Compiled bitcode is an explicit toolchain-assisted route:

- **`--emit=bc` (plain bitcode):** Produces LLVM 18+ opaque-pointer bitcode matching the selected `target triple` and `target datalayout`, without assuming LTO linking.
- **`--emit=bc` with ThinLTO summary (opt-in `--thinlto` / `-flto=thin`):** Emits LLVM bitcode **including ThinLTO module summary blocks** (`MODULE_STRTAB_BLOCK`, `GLOBALVAL_SUMMARY_BLOCK`, `STRTAB_BLOCK` — e.g., produced via `opt -passes=module-summary` or `clang -x ir -flto=thin -c` with the pinned LLVM 18+ toolchain). Summary-less bitcode falls back to full LTO or fails ThinLink; ThinLTO inputs MUST carry summaries.
- **No non-deterministic metadata:** Emitted `.bc` files MUST omit wall-clock timestamps, temp paths, absolute checkout paths, and random seeds. `ModuleID` and `source_filename` follow §1.3.

### 4.2 Local incremental linking with `lld --thinlto-cache-dir=...`

When linking locally with `lld` under `-O3` / ThinLTO, pass the ThinLTO cache directory explicitly using the platform linker's flag form:

| Platform / object format | `lld` flavor | Cache directory flag | Cache pruning flag |
| --- | --- | --- | --- |
| Linux / ELF | `ld.lld` | `--thinlto-cache-dir=<dir>` | `--thinlto-cache-policy=cache_size_bytes=<bytes>` |
| macOS / Mach-O | `ld64.lld` | `-cache_path_lto <dir>` | `-cache_size_lto <bytes>` (or `prune_after_lto` / `max_percentage_cache_size_lto`) |
| Windows / COFF | `lld-link` | `/lldltocache:<dir>` | `/lldltocachepolicy:cache_size_bytes=<bytes>` |

*(Pass through a C compiler driver via `-Wl,...` as appropriate.)*

When Faber invokes `lld` automatically in Phase 4, `<dir>` defaults to a managed subdirectory under `target/faber/ir/v2/` covered by unified `StorageBudget` / `faber cache clean` (§2.2). When a caller supplies an explicit external cache directory (e.g., CI shared cache), Faber passes it through verbatim and does **not** run GC/clean against it.

Runtime linkage remains unchanged (`llvm-lir-contract.md` §1.2, §5.4): `libfaber_rt_clif.a` / `faber_rt_clif.lib` links through `crates/faber/src/package/clif_build.rs` (`ISA_ENTRY_TRAMPOLINE_C` / `ISA_NO_ENTRY_TRAMPOLINE_C`) over the `ccc` C ABI. `wasm32` remains refused (`llvm_narrow_ptr_unsupported`).

### 4.3 Deterministic per-module `*.thinlto.bc` index hygiene

Distributed ThinLTO splits linking into three hermetic, cacheable steps:

1. **ThinLink (index-only):** Pass all summary-bearing `.bc` inputs (in deterministic lexicographically sorted relative logical path order) from a workspace-relative working directory to `lld` with index-only flags:
   - `--thinlto-index-only=<obj-response-file>`
   - `--thinlto-emit-imports-files`
   - `--thinlto-prefix-replace=<input_prefix>;<output_prefix>` (relative logical paths only — never absolute temp dirs)
   - `--threads=1 --thinlto-jobs=1` (defensive determinism pin for remote-cache consumers; see LLVM < 24 notes below)
   - **Suffix-replace caveat (`--thinlto-object-suffix-replace=.bc;.o`):** Passing `.bc;.o` rewrites module paths inside `*.thinlto.bc`, `*.imports`, and `<obj-response-file>` from `<unit>.bc` to `<unit>.o`. On LLVM 23.1.5, invoking `clang -x ir -O3 -c bc/<unit>.bc -fthinlto-index=idx/<unit>.o.thinlto.bc` against `.bc`-named inputs prints `Error running ThinLTO backend: Error loading imported file bc/<unit>.o :`, **writes a 0-byte `<unit>.o`, and still exits `0`**. Therefore, either:
     - **Omit `--thinlto-object-suffix-replace`** when consuming Faber `.bc` files directly (produces `idx/<unit>.bc.thinlto.bc` and `idx/<unit>.bc.imports` referencing `bc/<unit>.bc`), or
     - **Rename/stage the bitcode inputs as `bc/<unit>.o`** (matching C/C++ `-flto=thin -c` conventions) whenever `--thinlto-object-suffix-replace=.bc;.o` is used.
   This step emits one `<unit>.thinlto.bc` import-index shard and one `<unit>.imports` file per input module without running backend codegen.

   **Verified ThinLink command recipes (Homebrew LLVM/LLD 23.1.5, run with `cwd` = workspace root containing `bc/`):**

   - **macOS / Mach-O (`ld64.lld`):**
     Note: `ld64.lld --help` omits `--thinlto-index-only`, `--thinlto-emit-imports-files`, `--thinlto-prefix-replace`, and `--thinlto-object-suffix-replace`, but Homebrew LLD 23.1.5 (and 22.1.8) accepts and implements them directly.

     ```sh
     ld64.lld \
       -arch arm64 -platform_version macos 14.0 14.0 \
       -e ___faber_program_entry_v1 -undefined dynamic_lookup \
       --thinlto-index-only=idx/thinlto.rsp \
       --thinlto-emit-imports-files \
       --thinlto-prefix-replace='bc/;idx/' \
       --threads=1 --thinlto-jobs=1 \
       bc/cgu-000.bc bc/cgu-001.bc bc/cgu-002.bc bc/cgu-003.bc bc/entry.bc \
       -o /dev/null
     ```

   - **Linux / ELF (`ld.lld`):**

     ```sh
     ld.lld -r \
       --thinlto-index-only=idx/thinlto.rsp \
       --thinlto-emit-imports-files \
       --thinlto-prefix-replace='bc/;idx/' \
       --threads=1 --thinlto-jobs=1 \
       bc/cgu-000.bc bc/cgu-001.bc bc/cgu-002.bc bc/cgu-003.bc bc/entry.bc \
       -o /dev/null
     ```

2. **Distributed backend compile (minimum-input sandbox):** Each backend action executes inside an isolated directory containing **only**:
   - `bc/<unit>.bc` (the CGU's own bitcode),
   - `idx/<unit>.bc.thinlto.bc` (its ThinLink index shard), and
   - every peer `bc/<peer>.bc` listed in `idx/<unit>.bc.imports` (no access to unimported sibling CGUs).

   ```sh
   clang -x ir -O3 -c bc/<unit>.bc \
     -fthinlto-index=idx/<unit>.bc.thinlto.bc \
     --target=<triple> -Wno-override-module -fno-ident \
     -o <unit>.o
   ```

   Always verify both `stderr` contains no `"Error running ThinLTO backend"` diagnostic and `<unit>.o` is non-empty, because `clang` exits `0` on the missing-imported-file failure noted above.

3. **Final native link (LTO disabled):** Links all `<unit>.o` objects plus `entry.o` (`ISA_ENTRY_TRAMPOLINE_C` / host C helpers) and `libfaber_rt_clif.a` with LTO disabled (`clang --target=<triple> entry.o <unit>.o ... libfaber_rt_clif.a <platform-flags> -o <out>`).

**Empirical validation (Phase 4e, Homebrew LLVM/LLD 23.1.5, summary version 14):**

Automated reproduction: `fsh --library-home native emitters/llvm/tests/verify_dist_thinlto.fab` (supports `--llvm-dir`, `--lld-dir`, `LLVM_HOME`, `LLD_HOME`).

| Check | Scope | Result |
| --- | --- | --- |
| Cross-directory SHA-256 identity | `K=4` (`4` code + `1` entry) in two distinct directory trees (`thin_dir_a` vs `thin_dir_b_alternate_tree`), `ld64.lld` (`aarch64-apple-darwin`) and `ld.lld` (`x86_64-unknown-linux-gnu`) | **11/11** outputs (`5` `*.thinlto.bc` + `5` `*.imports` + `thinlto.rsp`) byte-identical on both linkers |
| Host path leak scan | Raw bytes of all `*.thinlto.bc`, `*.imports`, and `thinlto.rsp` (`llvm-dis` prints the filesystem path it opened in `ModuleID`/`source_filename`, but the raw bitcode stores only relative `bc/<unit>.bc` paths) | **0 leaks** (no temp dirs, checkout paths, or user home prefixes) |
| Minimum-input sandbox & LTO-disabled parity | `5/5` CGUs compiled in isolated sandboxes; linked without LTO against `entry.o` + `libfaber_rt_clif.a` | Identical exit status `0` and stdout vs `K=1` `-O3` non-LTO baseline |
| 1-body-edit blast radius (`K=4`, `step_gamma` `+17 → +117`, stable symbols) | Both `ld64.lld` and `ld.lld` (`--threads=1`) | **1/5** `.bc` changed (`cgu-000.bc`); **0/5** `*.imports` and `thinlto.rsp` changed; **1/5** `*.thinlto.bc` unchanged (`cgu-001.bc`, which does not import `cgu-000.bc`); **4/5** `*.thinlto.bc` changed (`cgu-000.bc` + its 3 importers `cgu-002.bc`, `cgu-003.bc`, `entry.bc`) |
| Threading & input-order repeatability | `K=6` (`20` iterations each under default threads vs `--threads=1 --thinlto-jobs=1`) and `K=4` sorted vs reversed `.bc` input order | **1** unique digest set across all `20` runs in both modes on both `ld64.lld` and `ld.lld`; sorted and reversed inputs byte-identical (LLVM 22.1.8 `ld64.lld` likewise matched across `20/20` runs and reversed order on `K=4`) |
| Cross-major summary rejection | Feeding LLVM 23.1.5 `.bc` (summary version 14) into LLD 22.1.8 (`[1-12]`) | Rejected immediately (`Invalid summary version 14. Version should be in the range [1-12].`) |

**Why importer `*.thinlto.bc` shards changed on a 1-body edit:** Diffing `llvm-dis` output for importer `cgu-002.bc.thinlto.bc` before and after editing `step_gamma` in `cgu-000.bc` shows **only** the 160-bit module hash of `bc/cgu-000.bc` changed — zero summary flags, GUIDs, `insts` counts, or `*.imports` edges changed:

```diff
-^0 = module: (path: "bc/cgu-000.bc", hash: (1663295897, 3873718899, 3820404228, 1096037385, 3990419804))
+^0 = module: (path: "bc/cgu-000.bc", hash: (2821247853, 2354404101, 1148688018, 2829475955, 3860839002))
```

Unrelated CGUs that do not import the edited CGU (`cgu-001.bc`) keep byte-identical `*.thinlto.bc` shards and can reuse their cached `.o` files verbatim.

**LLVM `< 24` vs LLVM `24` `IndexBitcodeWriter` determinism note:** On these `K=4`/`K=6` fixtures, both Homebrew LLVM 23.1.5 and 22.1.8 emitted ascending GUID order in `*.thinlto.bc` and produced `1` unique digest set across `20` repeated runs even without `--threads=1`. However, upstream LLVM `< 24` contains `DenseMap`-backed iteration inside distributed subset index writing (`ModuleToSummariesForIndex`), where insertion order can vary when unrelated modules are added, removed, or processed concurrently; upstream LLVM `24` addresses this by materializing `SortedSummariesForIndex` sorted by `GlobalValue::GUID` (via `sortedGlobalValueSummariesRange()` / `llvm::stable_sort`). Remote-cache consumers on LLVM `< 24` SHOULD therefore keep **both** lexicographically sorted relative `.bc` inputs and `--threads=1 --thinlto-jobs=1` pinned (or pin a patched/LLVM `24+` `IndexBitcodeWriter`) rather than relying on small-graph multi-threaded runs staying deterministic at scale.

**Hygiene invariants for reproducible `*.thinlto.bc` shards:**

- **Relative paths only:** All paths embedded in `<unit>.imports`, `<obj-response-file>`, and `source_filename` MUST be workspace-relative logical paths produced via `--thinlto-prefix-replace` — zero `/tmp/...`, zero absolute checkout paths, zero machine usernames.
- **Deterministic input order:** Sort input `.bc` arguments lexicographically by logical path before invoking ThinLink so combined summary indices and tie-breaking remain byte-reproducible.
- **Consistent codegen flags:** Pass identical `-mcpu`, `-mattr`, `-O<N>`, relocation model, and target triple to both ThinLink and every distributed backend action.
- **Single-version LLVM pin:** All distributed backend workers and the ThinLink driver MUST run the exact same pinned LLVM major version (`18+`).

### 4.4 External hermetic build-graph compatibility (Bazel + `hermetic-llvm`)

To participate cleanly in polyglot hermetic build graphs (e.g., Bazel with `hermetic-llvm`) alongside C/C++, Rust, and Zig bitcode:

| Language / producer | Bitcode / LTO flag | Cross-language ABI | Key compatibility requirement |
| --- | --- | --- | --- |
| **Faber (`emitters/llvm`)** | `--emit=bc` + ThinLTO summary | `ccc` for `Export` / `Import` / `Main`; `fastcc` strictly intra-Faber | LLVM 18+ opaque pointers (`ptr`), strict numeric flags (no `fast-math`, `nsw`/`nuw`, `inbounds`), `source_filename` free of temp paths |
| **C / C++ (`clang`)** | `-flto=thin -c` | `ccc` (`extern "C"`) | No C++ exceptions unwinding through Faber `ccc` frames; Faber traps abort via `@__faber_rt_v1_trap_kind_site` (`noreturn`) |
| **Rust (`rustc`)** | `-Clinker-plugin-lto` | `extern "C"` (`ccc`) | Must match the exact LLVM major version of the hermetic toolchain (e.g., `hermetic-llvm`) so bitcode and ThinLTO summaries stay compatible |
| **Zig** | `-flto=thin` / LLVM bitcode | `callconv(.C)` (`ccc`) | Same pinned LLVM major version; matching `target triple` and `datalayout` |

**Cross-language invariants:**

1. **Single pinned LLVM major version:** ThinLTO summary compatibility and bitcode stability are guaranteed only within a matched LLVM version. Mixing LLVM major versions (for example, LLVM 18 Faber `.bc` with LLVM 20 Rust `-Clinker-plugin-lto` `.bc`) is unsupported; hermetic graphs MUST pin one LLVM toolchain major version across all participating languages.
2. **Matching `target triple` and `target datalayout`:** All bitcode inputs in a single ThinLink MUST share the exact same target triple and datalayout string.
3. **Namespace isolation:** Faber-internal symbols use the reserved prefixes `__faber_fn_`, `__faber_data_`, `__faber_program_entry_v1`, `__faber_rt_v1_`, and `__faber_clif_v1_` (`llvm-lir-contract.md` §5.2–§5.5) and `hidden` visibility on ELF/Mach-O when cross-CGU, avoiding collisions with C/C++/Rust/Zig symbols.
4. **No flag pollution across inlining:** Because Faber emits strict IEEE-754 floating-point ops, explicit shift masking, guarded divisions, wrapping integer ops, and non-`inbounds` GEPs (`llvm-lir-contract.md` §3), LLVM preserves Faber's per-instruction semantics even when inlining Faber helpers into C/C++/Rust/Zig callers compiled with more aggressive flags — and conversely, C/C++/Rust `nsw`/`fast-math` flags stay scoped to their own instructions.
5. **Hermetic remote caching:** Zero absolute paths, temp paths, PIDs, or timestamps in `.ll`, `.bc`, `*.thinlto.bc`, or `*.imports` ensures identical Bazel/REAPI action digests across developer laptops and remote CI workers.
