# HIR pass pipeline qualification (`#4871`)

> **Measured revision and environment:** Recorded at git revision
> `5cf9bf41ee7fa4601983de4bb5d2ce939c5c95ed` (`faber 1.46.0`, pass
> `protocol_version = 1`, canonical portable `hir_schema = 181`,
> `hir_shape_hash = "1731164610147263631"`). Behavioral Swift CLI verification
> in [`native/passes/verify.fab`](../../native/passes/verify.fab) could not run
> in-process via `faber-full` because Stage-1 pure-Faber compilation on this
> revision hits an upstream `HirId(0)` validation failure (see
> [Limitations](#limitations)); Swift and `swiftc -swift-version 6 -typecheck`
> parity were verified directly via the Cargo integration suites listed below.

## Providers and fixtures

| Component | Repo-relative path | Role / capabilities observed via `passes --json` |
| --- | --- | --- |
| Identity pass | [`native/passes/identity`](../../native/passes/identity) | `faber-pass-identity`, `supports_package = true`, `deterministic = true`, `cacheable = true` |
| Add-one pass | [`native/passes/add-one`](../../native/passes/add-one) | `faber-pass-add-one`, `supports_package = true`, `deterministic = true`, `cacheable = true` |
| Double pass | [`native/passes/double`](../../native/passes/double) | `faber-pass-double`, `supports_package = false`, `deterministic = true`, `cacheable = true` |
| Synthesize pass | [`native/passes/synthesize`](../../native/passes/synthesize) | `faber-pass-synthesize`, `supports_package = false`, `deterministic = true`, `cacheable = true` |
| Two-module fixture | [`native/passes/fixtures/two-module`](../../native/passes/fixtures/two-module) | Entry calls helper (`target = 10 -> 11`, `control = 100`, `entry_control = 1`) |
| Diamond fixture | [`native/passes/fixtures/diamond`](../../native/passes/fixtures/diamond) | Four-module diamond (`base -> {left, right} -> main`; `target = 5 -> 6`, `base_control = 50`, `entry_control = 1`) |
| Verification runner | [`native/passes/verify.fab`](../../native/passes/verify.fab) | Self-contained Faber runner (`56 passed, 0 failed, 5 unavailable`) + `4` co-located unit tests |

All four real pass binaries matched host wire identity
`schema_version = 181` and `shape_hash = "1731164610147263631"`.

## Reproduce

```sh
cargo build --locked -p faber --bin faber-bare
cargo build --locked -p faber-bundle --no-default-features --features emit-rust --bin faber-thin
cargo test --locked -p faber --test integration pass_emit
cargo test --locked -p faber --test integration pass_cache
cargo test --locked -p faber --test integration pass_order
cargo test --locked -p faber --test integration pass_synthesis
./target/debug/faber-thin check --no-package --library-home native --deny W0046 native/passes/verify.fab
./target/debug/faber-thin test --no-package --library-home native native/passes/verify.fab
./target/debug/faber-bare shell --library-home native - < native/passes/verify.fab
```

Running `passes --json` directly against a temporary directory holding the
CLIF-built `native/passes/*` executables:

```sh
FABER_BARE_PLUGIN_DIR="$PLUGIN_DIR" ./target/debug/faber-bare passes --json
```

## Target inventory and identity parity

`faber-bare` (with CLIF-built pure-Faber plugins) and `faber-thin` (in-process
`rust`) enumerated built-in driver targets and representative plugins. All
remaining repository targets in `emitters-rs/` and `emitters/` were inspected at
their `capabilities` declarations (`input_tiers`). Unexecuted targets are never
counted as passing.

| Target | Location | `input_tiers` | Pipeline eligibility | Observed result |
| --- | --- | --- | --- | --- |
| `hir` | built-in sink | `hir` (single-unit) | Eligible | **PASS** (`unit.fab` parity, `16667` bytes) |
| `rust` | `emitters-rs/rust` | `hir` | Eligible (`hir`-sole) | **PASS** (`unit.fab --library` parity, `627` bytes; `faber-thin`) |
| `python` | `emitters/python` | `hir` | Eligible (`hir`-sole) | **PASS** (`unit.fab` parity, `52289` bytes) |
| `haskell` | `emitters/haskell` | `hir` | Eligible (`hir`-sole) | **PASS** on scalar fixture (`675` bytes); `unit.fab` refused (`[not_yet] expression assert`) |
| `fortran` | `emitters/fortran` | `hir` | Eligible (`hir`-sole) | **PASS** on scalar fixture (`806` bytes); `unit.fab` refused (`[not_yet] expression assert`) |
| `swift` | `emitters-rs/swift` | `hir` | Eligible (`hir`-sole) | **UNAVAILABLE** in CLI (`faber-full` Stage-1 blocked); **PASS** in `pass_emit_package`, `pass_order`, `pass_synthesis` |
| `blood` | `emitters/blood` | `hir` | Eligible (`hir`-sole) | **UNAVAILABLE** (`[unsupported] unsupported annotations [hir]` on `unit.fab` / `[not_yet]` / refused on `scalar.fab`) |
| `odin` | `emitters/odin` | `hir` | Eligible (`hir`-sole) | **UNAVAILABLE** (`[not_yet] annotation` on `unit.fab`; scalar refusal) |
| `cobol` | `emitters/cobol` | `hir` | Eligible (`hir`-sole) | **UNAVAILABLE** (`comparison of non-integer values` on `unit.fab`; `module without an entry block` on `scalar.fab`) |
| `wgsl` | `emitters/wgsl` | `hir` | Eligible (`hir`-sole) | **UNAVAILABLE** (`[unsupported] primitive type signed`) |
| `c`, `go`, `ts`, `python` (rs) | `emitters-rs/{c,go,ts,python}` | `hir` | Eligible (`hir`-sole) | Not executed in CLI (`faber-full` Stage-1 blocked) |
| `pascal`, `wasm` | `emitters/{pascal,wasm}` | `hir` | Eligible (`hir`-sole) | Not built / executed in `verify.fab` |
| `sexp` | `emitters/sexp` | `hir,mir` | **Refused** (multi-tier) | Rejected cleanly by preflight (`neg 1`) |
| `basic`, `evm` | `emitters/{basic,evm}` | `hir,mir` | **Refused** (multi-tier) | Non-sole `hir` consumer (by capability declaration) |
| `stablehlo` | `emitters/stablehlo` | `air` | **Refused** (non-HIR) | Rejected cleanly by preflight (`neg 1`) |
| `wasm32` | `emitters/wasm32` | `lir` | **Refused** (non-HIR) | `available=false` (`requires --build-target`) |
| `aarch64`, `isa`, `llvm`, `x86_64` | `emitters/{aarch64,isa,llvm,x86_64}` | `lir` | **Refused** (non-HIR) | Non-HIR (`lir`) capability declaration |
| `amd`, `cuda`, `metal` | `emitters-rs/*`, `emitters/*` | `kir` | **Refused** (non-HIR) | Non-HIR (`kir`) capability declaration |
| `faber`, `metal`, `fhir`, `clif` | built-in driver | `-` | **Refused** (non-HIR) | Built-in non-HIR routes (`clif` rejected cleanly in `neg 1`) |

## Behavioral, consumer, and package results

### Non-commuting order, repetition, and helper synthesis

| Case | Pipelines checked | Observed `rust --library` output | Observed `python` output (`fab_<def_id>`) | Observed `hir` output |
| --- | --- | --- | --- | --- |
| Control | `(none)` / `-p identity` | `pub fn target() -> i64 { 3 }`, `control -> 3` | `return 3`, `return 3`, `"3"` | `(literal (int 3))`, `(literal (string "3"))` |
| Order A | `-p add-one -p double` | `target -> 8`, `control -> 3` | `return 8`, `return 3`, `"3"` | `(literal (int 8))`, `(literal (string "3"))` |
| Order B | `-p double -p add-one` | `target -> 7`, `control -> 3` | `return 7`, `return 3` | `(literal (int 7))` |
| Repetition | `-p add-one -p add-one` | `target -> 5`, `control -> 3` | `return 5`, `return 3` | `(literal (int 5))` |
| Synthesis | `-p synthesize` | `fn seed( -> 41)`, `fn seed_synthesized( -> 42)` | 2 `fab_*` fns returning `41` and `42` | `"seed_synthesized"` + `(literal (int 42))` |

### Swift 6 integration tests (`cargo test`)

All four pass integration targets passed on `HEAD`:

| Integration suite | Result | Verified behaviors |
| --- | --- | --- |
| `cargo test --locked -p faber --test integration pass_emit` | `7 passed; 0 failed` (`11.86s`) | Single-unit ordering, stdin/destination handling, failure sentinel preservation, `two-module` & `diamond` parity, mixed Swift equivalence |
| `cargo test --locked -p faber --test integration pass_cache` | `4 passed; 0 failed` (`10.86s`) | Cold/warm hits, `--no-ir-cache`, warning replay + `--deny-warnings`, uncacheable/nondeterministic passes, package isolation |
| `cargo test --locked -p faber --test integration pass_order` | `2 passed; 0 failed` (`13.51s`) | Non-commuting `add-one`/`double` on Swift `--library`, phase counts, sentinel untouched |
| `cargo test --locked -p faber --test integration pass_synthesis` | `1 passed; 0 failed` (`12.60s`) | `seed_synthesized` emitted in Swift `--library` and typechecked with `swiftc -swift-version 6 -typecheck` against `FaberRuntime.swiftmodule` |

### Multi-module package fixtures (`two-module`, `diamond`)

| Fixture | Pass | `rust` observed | `python` observed |
| --- | --- | --- | --- |
| `two-module` | baseline vs `--package -p identity` | Byte-identical (`1054` bytes) | Byte-identical (`52427` bytes) |
| `two-module` | `--package -p add-one` | `target=11`, `control=100`, `entry_control=1` | `return 11`, `return 100` |
| `diamond` | baseline vs `--package -p identity` | Byte-identical (`1641` bytes) | Byte-identical (`52609` bytes) |
| `diamond` | `--package -p add-one` | `target=6`, `base_control=50`, `entry_control=1` | `return 6`, `return 50` |

## Single frontend preparation and cache measurements

Measured on `faber-bare` emitting `python` with `-p add-one -p double` into an
isolated temporary `HOME` and instrumented via `FABER_PHASE_COUNTS_PATH`:

| Measurement | `preflight.analyses` | `prepare.analyses` | `transport.prepare_subprocesses` | `plugin.launches` | `ir_cache` state | Elapsed (debug) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Cold run | `1` | `0` | `0` | `1` | `enabled=true, exact_misses=1, exact_hits=0` | `575 ms` |
| Warm hit (identical invocation) | `0` | `0` | `0` | `0` | `enabled=true, exact_misses=0, exact_hits=1` | `364 ms` |
| `--no-ir-cache` bypass | `1` | `0` | `0` | `1` | `enabled=false, exact_hits=0, last_miss_reason="bypassed"` | — |

On `two-module` (`faber-thin -t rust`):
- Baseline zero-pass emits `target = 10` (`exact_misses` isolated from pass keys).
- `--package -p identity` misses on first run (`exact_hits = 0`) and matches baseline bytes (`10 -> 10`).
- `--package -p add-one` misses on first run (`11`), hits on repeat warm run (`exact_hits = 1`, `preflight.analyses = 0`, `11`).
- Re-running zero-pass emit afterwards still produces `10` (no cross-contamination into the unpassed entry).

## Negative controls

All six refusal and invalidation boundaries verified zero downstream
invocation (via per-executable invocation logs) and left the `-o` sentinel file
unchanged (`SENTINEL_UNTOUCHED\n`):

| Control | Setup | Outcome | Downstream counts / sentinel |
| --- | --- | --- | --- |
| 1. Incompatible final provider | `-p add-one` with `-t clif`, `-t stablehlo` (`air`), `-t sexp` (`hir,mir`) | Refused at preflight (non-zero exit) | `add-one = +0`, sentinel untouched |
| 2. Invalid middle-stage HIR | `-p add-one -p badhir -p double -t mockhir` | Stage 1 fails canonical HIR validation | `add-one = +1`, `double = +0`, `mockhir = +0`, sentinel untouched |
| 3. Nonzero pass exit | `-p add-one -p failpass -p double -t mockhir` (`exit 65`) | Stage 1 aborts pipeline | `add-one = +1`, `double = +0`, `mockhir = +0`, sentinel untouched |
| 4. Stale wire identity | `schema_version = 180` (`-1`), and bogus `shape_hash` | Refused at preflight | `staleschema = 0`, `badshape = 0`, `add-one = +0`, `mockhir = +0`, sentinel untouched |
| 5. Repeated-name stage 1 failure | `-p add-one -p add-one` on `9223372036854775806` | Stage 0 yields `MAX`, stage 1 fails `integer_overflow` | `add-one = +2`, `mockhir = +0`, sentinel untouched |
| 6. Changed-provider cache invalidation | Cached `mutable` pass (`add-one` -> `4`, warm `exact_hits = 1`), then wrapper bytes replaced (`double`) | Measured cache miss (`exact_hits = 0`, `exact_misses = 1`, `plugin.launches = 1`) and output changes `4 -> 6` | Output updated accurately without stale cache hit |

## Repository checks and limits

All Faber formatting, static check, unit test, and scripta hygiene checks pass
when invoked with `--no-package`:

| Check | Command / scope | Observed result |
| --- | --- | --- |
| Formatting | `faber-thin format --common --check` (via temp copy outside `native/passes`) | Pass (`formatted 0` diff after write) |
| Static analysis | `faber-thin check --no-package --library-home native --deny W0046 native/passes/verify.fab` | Pass (`ok`) |
| Unit tests | `faber-thin test --no-package --library-home native native/passes/verify.fab` | Pass (`4 passed; 0 failed`) |
| End-to-end runner | `faber-bare shell --library-home native - < native/passes/verify.fab` | Pass (`passed=56 failed=0 unavailable=5`, exit `0`) |
| Blank lines / section order / comments | `scripta/check-fab-blank-lines.py`, `scripta/check-fab-section-order.py`, `scripta/check-line-start-comments` | Pass (`0` errors on `native/passes/verify.fab` and all tracked files) |

### Limitations

1. **Upstream `faber-full` Stage-1 blocker (`HirId(0)`):** Running
   `./scripta/build-faber-full` on `5cf9bf41e` fails during Stage-1
   pure-Faber emitter compilation (`emitters/wgsl`, `emitters/wasm`,
   `emitters/fortran`, `native/agent`) with
   `error: src/main.fab: failed to validate canonical portable HIR: malformed hir snapshot: duplicate top-level item HirId(0)`.
   Consequently, `faber-full` could not be rebuilt on `HEAD`, CLI verification
   used fresh `faber-bare` + `faber-thin` + CLIF-built plugins, Swift CLI
   verification reported `[UNAVAILABLE]` in `verify.fab` (covered instead by
   Cargo integration tests), and `emitters-rs/{c,go,ts,python}` plus
   `emitters/{basic,evm,pascal,wasm,aarch64,cuda,isa,llvm,metal,x86_64}` were
   not executed in CLI.
2. **Workspace manifest lookup under `native/passes/`:**
   [`native/passes/faber.toml`](../../native/passes/faber.toml) defines
   `[workspace]` without `[package]`. Running `faber format`, `faber check`,
   `faber test`, or `faber shell` directly against `native/passes/verify.fab`
   without `--no-package` (or `-` stdin for `shell`) fails manifest discovery
   with `E0470: missing field 'package'`.
3. **Host-specific pure-Faber target exclusions:** `blood`, `odin`, `cobol`,
   and `wgsl` refuse the scalar/assertion verification fixtures due to missing
   target features (`[not_yet]` / `[unsupported]`), while `haskell` and
   `fortran` pass identity parity on the minimal scalar fixture (`scalar.fab`)
   because `unit.fab` includes `@ public` and `assert`.
