# HIR Transformation Passes (`native/passes/`)

Author and operator guide for Faber's external and linked HIR-to-HIR transformation pass pipeline (Epic `#4843`).

- **Protocol & architecture spec:** [HIR Pass Pipeline & Protocol v1 Specification](../../docs/design/hir-passes.md)
- **Qualification & parity report:** [HIR Pass Pipeline Qualification](../../docs/verification/hir-passes.md)
- **Shared Norma helpers (`faber:pass/*`):** [`native/norma/src/pass/`](../norma/src/pass/)

> [!WARNING]
> **Trust boundary:** External pass plugins (`faber-pass-<name>`) execute as subprocesses with the **invoking user's privileges**. There is **no sandboxing**. Only place trusted pass executables in your search paths, and do not assume any platform-specific passes are preinstalled.

---

## Reference Passes & Fixtures

This directory contains four standalone pure-Faber pass packages, two multi-module package fixtures, and an end-to-end verification runner:

| Component | Path | `supports_package` | `deterministic` / `cacheable` | Behavior |
| --- | --- | --- | --- | --- |
| `identity` | [`identity/`](identity/) | `true` | `true` / `true` | Validates `+++ sexp hir` documents or `EmitterPackage` v1 directories and returns HIR unchanged |
| `add-one` | [`add-one/`](add-one/) | `true` | `true` / `true` | Increments the immediate scalar integer return literal of `target()` across a unit or package |
| `double` | [`double/`](double/) | `false` | `true` / `true` | Doubles the immediate scalar integer return literal of `target()` in a single unit |
| `synthesize` | [`synthesize/`](synthesize/) | `false` | `true` / `true` | Appends a bounded private helper `<fn>_synthesized` returning `literal + 1` |
| `two-module` | [`fixtures/two-module/`](fixtures/two-module/) | — | — | Two-module package fixture (`src/helper.fab` + `src/main.fab`) |
| `diamond` | [`fixtures/diamond/`](fixtures/diamond/) | — | — | Four-module diamond dependency fixture (`base` → `{left, right}` → `main`) |
| `verify.fab` | [`verify.fab`](verify.fab) | — | — | Self-contained Faber verification suite (unit tests + end-to-end pipeline & negative controls) |

---

## Quickstart & Reproducible Pipeline

All commands below run from the repository root against a clean scratch workspace so nothing in your home directory or repo checkout is modified.

### 1. Build a matched compiler and pass providers

Build matched `faber-bare` (bare CLI, zero linked emitters) and `faber-thin` (links `rust` in-process) binaries, then build the pure-Faber pass providers into a temporary plugin directory inside a staged toolchain root:

```sh
cargo build --locked -p faber --bin faber-bare
cargo build --locked -p faber-bundle --no-default-features --features emit-rust --bin faber-thin

WORK_DIR="$(mktemp -d)"
TOOLCHAIN_DIR="$WORK_DIR/toolchain"
PLUGIN_DIR="$TOOLCHAIN_DIR/passes"
mkdir -p "$PLUGIN_DIR"

for pass in identity add-one double synthesize; do
  ./target/debug/faber-bare build -t clif --library-home native --out-dir "$PLUGIN_DIR" "native/passes/$pass"
done
```

> [!NOTE]
> `faber-thin` links the `rust` emitter in-process and discovers external passes from `$FABER_TOOLCHAIN_DIR/passes` (`"$PLUGIN_DIR"`). `faber-bare` additionally accepts `FABER_BARE_PLUGIN_DIR="$PLUGIN_DIR"` (searched directly, without a `passes/` subdirectory) for both `faber-pass-*` passes and bare fixture `faber-emit-*` emitters. Non-bare binaries (`faber-thin`, `faber-full`) ignore `FABER_BARE_PLUGIN_DIR`.

### 2. Query capabilities and discover providers

Query a pass executable directly (`capabilities` prints one UTF-8 JSON descriptor to `stdout` and exits `0`):

```sh
"$PLUGIN_DIR/faber-pass-add-one" capabilities
```

Discover passes through the compiler (`faber passes` and `faber passes --json` run bounded `capabilities` probes only and never invoke `transform`):

```sh
FABER_BARE_PLUGIN_DIR="$PLUGIN_DIR" ./target/debug/faber-bare passes
FABER_BARE_PLUGIN_DIR="$PLUGIN_DIR" ./target/debug/faber-bare passes --json
FABER_TOOLCHAIN_DIR="$TOOLCHAIN_DIR" ./target/debug/faber-thin passes --json
```

### 3. Inspect HIR and compare identity parity

Create a small single-unit input file in `"$WORK_DIR/unit.fab"`:

```sh
cat <<'EOF' > "$WORK_DIR/unit.fab"
+++ toml
locale = "en"

+++ faber
@ public
fn target() → signed {
    return 3
}

@ public
fn control() → signed {
    return 3
}

main {
    let string label ← "3"
    assert label ≡ "3"
}
EOF
```

Compare baseline zero-pass emission against `-p identity` (both `rust --library` and `hir` inspection):

```sh
./target/debug/faber-thin emit -t rust --library "$WORK_DIR/unit.fab" > "$WORK_DIR/base.rs"
FABER_TOOLCHAIN_DIR="$TOOLCHAIN_DIR" ./target/debug/faber-thin emit -p identity -t rust --library "$WORK_DIR/unit.fab" > "$WORK_DIR/id.rs"
diff -u "$WORK_DIR/base.rs" "$WORK_DIR/id.rs"

FABER_BARE_PLUGIN_DIR="$PLUGIN_DIR" ./target/debug/faber-bare emit -p identity -t hir "$WORK_DIR/unit.fab"
```

### 4. Run ordered and repeated passes

`-p` / `--pass` is repeatable and preserves exact stage order (`add-one` then `double` yields `(3 + 1) * 2 = 8`; `double` then `add-one` yields `(3 * 2) + 1 = 7`; `add-one` twice yields `5`), leaving `control()` and `"3"` untouched:

```sh
FABER_TOOLCHAIN_DIR="$TOOLCHAIN_DIR" ./target/debug/faber-thin emit -p add-one -p double -t rust --library "$WORK_DIR/unit.fab"
FABER_TOOLCHAIN_DIR="$TOOLCHAIN_DIR" ./target/debug/faber-thin emit -p double -p add-one -t rust --library "$WORK_DIR/unit.fab"
FABER_TOOLCHAIN_DIR="$TOOLCHAIN_DIR" ./target/debug/faber-thin emit -p add-one -p add-one -t rust --library "$WORK_DIR/unit.fab"

FABER_BARE_PLUGIN_DIR="$PLUGIN_DIR" ./target/debug/faber-bare emit -p add-one -p double -t hir "$WORK_DIR/unit.fab"
FABER_BARE_PLUGIN_DIR="$PLUGIN_DIR" ./target/debug/faber-bare emit -p synthesize -t hir "$WORK_DIR/unit.fab"
```

### 5. Run a multi-module package pipeline

Packages require `supports_package: true` on every pass and terminal emitter (`identity` and `add-one` support packages; `double`, `synthesize`, and the built-in `hir` sink do not):

```sh
cp -R native/passes/fixtures/two-module "$WORK_DIR/two-module"
FABER_TOOLCHAIN_DIR="$TOOLCHAIN_DIR" ./target/debug/faber-thin emit --package -p add-one -t rust --library "$WORK_DIR/two-module"
```

### 6. Intentional refusal & intact `-o` destination

Passing an incompatible non-HIR target (such as `-t clif`, `-t stablehlo`, or multi-tier `-t sexp`) or a stale/broken pass refuses cleanly at preflight, exits non-zero, runs zero pass transforms, and leaves an existing `-o` output file untouched:

```sh
printf 'SENTINEL_UNTOUCHED\n' > "$WORK_DIR/out.txt"
FABER_TOOLCHAIN_DIR="$TOOLCHAIN_DIR" ./target/debug/faber-thin emit -p add-one -t clif -o "$WORK_DIR/out.txt" "$WORK_DIR/unit.fab"
echo "exit=$?"
cat "$WORK_DIR/out.txt"
```

Clean up your temporary scratch directory with `trash` (never `rm`):

```sh
trash "$WORK_DIR"
```

### 7. Run the full verification suite

Run the co-located unit tests and end-to-end verification runner (`native/passes/verify.fab` builds all four passes and representative pure-Faber emitters into an isolated temp directory, checks parity, ordering, synthesis, packages, phase counts, cache isolation, and all six negative controls):

```sh
./target/debug/faber-thin test --no-package --library-home native native/passes/verify.fab
./target/debug/faber-bare shell --library-home native - < native/passes/verify.fab
```

---

## Architecture & Operational Semantics

### Name isolation & independent registries

- **Separate binary prefixes:** HIR passes use `faber-pass-<name>`; codegen emitters use `faber-emit-<name>`.
- **Separate in-process registries:** `crates/faber-emitter-api` maintains `InProcessPass` (`register_pass`, `register_pass_if_absent`, `get_pass`, `registered_passes`) independently from `InProcessEmitter` (`register`, `get`, `registered_targets`).
- **Role enforcement:** Every pass descriptor MUST declare `"role": "pass"`. Emitter descriptors (no `"role"` or any non-`"pass"` role, or any emitter-only capability field) are rejected.
- **No aliases:** Unlike emitters (`canonical_external_target`), pass names are matched byte-for-byte with no alias normalization. Every name must satisfy `valid_name` (`[A-Za-z0-9_-]+`).

### Provider discovery & resolution precedence

Both `faber passes` and `faber emit -p <name>` share `ProviderKind::Pass` discovery (`crates/faber-emitter-protocol/src/discovery.rs`):

1. **In-process linked passes:** `faber_emitter_api::get_pass(name)` (`in-process://faber-pass-<name>`). `ProviderKind::Pass` is never restricted by first-party target gating.
2. **`FABER_BARE_PLUGIN_DIR`:** Consulted first among disk locations **only** in bare binaries (`faber-bare`, where `restrict_first_party_targets(&[])` is active). Searches `$FABER_BARE_PLUGIN_DIR/faber-pass-<name>` directly.
3. **`<home>/.faber/development-links`:** Local development override directory (`HOME`, or `USERPROFILE` on Windows).
4. **Active toolchain `passes/`:** `$FABER_TOOLCHAIN_DIR/passes` (when `FABER_TOOLCHAIN_DIR` is non-empty) followed by `<canon_exe_dir>/../passes`.
5. **`<home>/.faber/current/passes`:** Managed toolchain `passes/` directory.
6. **`<home>/.faber/passes`:** Legacy flat fallback directory.
7. **`PATH`:** Each entry in `PATH`.

**Fail-closed authority (`pass_plan.rs`):** Once a highest-precedence provider is selected for `<name>`, that provider is authoritative. If it fails `capabilities` probing or contract validation, `plan_hir_pass_chain` and `faber passes` report the error (`available=no` in `faber passes`) and **never** fall through to a lower-precedence directory.

### Exact host wire matching & descriptor rules

`PassCapabilities::parse_slice` and `validate_with_host` (`crates/faber-emitter-protocol/src/pass.rs`) enforce:

- `protocol_version == 1` (`PROTOCOL_MAJOR`).
- `role == "pass"`.
- `name` matches the requested pass name byte-for-byte (`valid_name`).
- `supports_package`: explicit `bool`. (`deterministic` and `cacheable` are optional booleans defaulting to `false`.)
- `input` and `output` contracts each specify:
  - `tier == "hir"` (multi-tier keys such as `input_tiers`, `output_tiers`, `tiers`, `extra_tiers`, `schema_versions` and non-HIR tiers are rejected).
  - `schema_version == 181` (current host `HIR_SCHEMA` / `radix_hir_fhir::SCHEMA_VERSION`).
  - `shape_hash == "1731164610147263631"` (current host `radix_hir_fhir::wire_shape_hash()`), encoded strictly as a canonical base-10 unsigned 64-bit integer **JSON string** (never a JSON number/float, no leading zeros, no hex, no sign).
- No duplicate JSON keys at any depth, no trailing non-whitespace tokens, and no emitter-only keys (`target`, `output_extension`, `supports_build`, etc.).

### Version changes

When the compiler's `HIR_SCHEMA` (`181`) or `wire_shape_hash` (`"1731164610147263631"`) changes:

- Preflight (`plan_hir_pass_chain`) fails closed before any `transform` subprocess runs, before frontend preparation, and without touching `-o` outputs.
- `faber passes` / `faber passes --json` flags mismatched providers with `available=no` (`"available": false`) and prints the exact expected vs. actual `schema_version` / `shape_hash`.
- Even a shape-only drift (same `schema_version`, different `shape_hash`) is refused. Rebuild or update pass providers against the matching compiler's `faber:hir/envelope` (or `radix_hir_fhir`) to restore compatibility.

### Supported change classes & eligible targets

Every pass output crosses the authoritative host validator (`crates/radix-hir-fhir/src/pass_result.rs`) before advancing to the next stage or terminal emitter:

- **Admitted semantic deltas (`AdmittedPassDelta`):**
  - `Identity`: no semantic change (`source_identity.content_hash` must remain unchanged).
  - `ScalarIntReturnLiteralEdits`: type-preserving, in-range plain decimal integer literal edits (`Int` / `BigInt`, preserving an existing `HirUnOp::Neg` when present) in direct return position (`return` statements or block tail expressions, including inside `if`/`guard`/nested blocks) of ordinary synchronous non-generic non-kernel functions declaring a plain scalar integer return type (`signed`, `unsigned`, `int`, sized integers, or `trapping` ranged ints) with no dependent retained analysis facts.
  - `SynthesizedPrivateHelpers` (and `Combined` with literal edits): appending bounded module-private helper functions (`crates/radix-hir-fhir/src/pass_result/synthesis.rs`) with zero annotations/exports, fresh local `DefId` and `HirId`s, unique freshly-appended `interner` names, non-generic/parameterless/non-failable ordinary `SyncFinite` signatures, declared signed scalar integer return type from existing `previous.types`, single-statement direct integer-literal return bodies, nested declaration-derived spans, and minimal `function_facts` / `callable_discipline` / `kernel_eligibility` rows.
- **Forbidden mutations:** Modifying `source_identity.relative_path`, `portable_policy`, `types`, `resolver`, `libraries`, `resolved_uses`, `analysis_stamp`, `presentation`, `entry`, public/extern/non-function items, function signatures or qualifiers, adding/removing statements or branches, removing items/bodies, changing operators or non-return expressions, or emitting reversed (`start > end`) or mutated spans.
- **Eligible terminal targets (`pass_plan.rs`):**
  - Built-in `hir` inspection sink (`-t hir`, single-unit only; package mode is refused).
  - External or linked emitters whose `capabilities` declare `hir` as their **sole** `input_tiers` entry (`input_tiers.len() == 1 && input_tiers[0].tier == Tier::Hir`), `standalone_air == false`, matching protocol/HIR wire contract, and `supports_package == true` when running on a package.
  - **Refused targets:** Built-in non-HIR routes (`clif`, `air`, `mir`, `lir`, `kir`, `faber`, `metal`, `fhir`), non-HIR emitters (`stablehlo`, `llvm`, `isa`, `wasm32`, `metal`, `cuda`, `amd`, `aarch64`, `x86_64`), and multi-tier emitters (`sexp`, `basic`, `evm` which declare `hir, mir`).

### Diagnostics, source spans & failure before publication

- **Structured refusals:** Passes report errors on `stderr` as single-line JSON `Refusal` records (`kind: "refusal"` or `"target_refusal"`) paired with `sysexits.h`-style exit codes (`64` usage, `65` data error, `66` no input, `69` unavailable, `70` software, `73` cant-create, `78` config).
- **Stage attribution:** `PassStageFailure` (`crates/faber-emitter-protocol/src/pass.rs`) and `PassPipelineError` (`crates/faber-ir-driver/src/pass_pipeline.rs`) preserve zero-based `stage_index`, one-based stage number in messages, requested pass name, provider identity, original `source_identity.relative_path`, and offending `Span`.
- **Bounded process limits:** External `capabilities` probes cap at `10 s` timeout, `1 MiB` stdout, `256 KiB` stderr. External `transform` calls cap at `60 s` timeout, `64 MiB` stdout, `1 MiB` stderr (and package directories cap at `4 MiB` `package.json`, `16 MiB` per module, `128 MiB` total).
- **Failure before publication:** Preflight or any stage failure halts the pipeline immediately. Downstream pass stages and the terminal emitter are **never** invoked, and any existing `-o` output file is preserved untouched.

### Package handling (`--package`)

- Triggered by `--package` or passing a package directory / `faber.toml` (unless `--no-package` is set; stdin `-` is rejected in package mode).
- Every pass in the chain and the terminal emitter must advertise `supports_package: true`.
- External package passes are invoked in isolated temporary staging workspaces (`<staging>/input/` and `<staging>/output/`) as:
  ```sh
  faber-pass-<name> transform --package <input-dir> --out-dir <output-dir>
  ```
- `<input-dir>` contains `package.json` (`EmitterPackage` v1) and per-module `+++ sexp hir` documents; original source and IR cache directories are never exposed.
- After the pass exits, the host checks input non-clobber (exact SHA-256 snapshot), output path confinement and symlink prohibition, and runs atomic whole-package validation (`crates/radix-hir-fhir/src/pass_package.rs`) preserving module identities, entry selection, dependency graph, provider ownership, public interfaces, cross-module `ExternalDefinitionMap` coherence, and host-recomputed digests.

### Cache behavior (`pass_cache.rs`)

- **Gate:** Cache lookup and publication require **every** stage in the pipeline to advertise both `deterministic: true` and `cacheable: true` (`is_cache_eligible()`).
- **Pipeline-keyed isolation:** Transformed outputs live solely in `target/faber/ir/v2/outputs/` keyed by `PassPipelineFingerprintSpec` (host identity, ordered stage occurrences, per-provider executable SHA-256 or linked executable + `in-process://...` coordinate, terminal emitter identity/contract, options, and dependency digests). Zero-pass runs (`pass_pipeline_fingerprint: None`) and base HIR generations are completely isolated from pass-chain entries.
- **Invalidation & bypass:** Replacing or modifying any pass binary changes its SHA-256 digest and forces a cache miss. `--no-ir-cache` and stdin (`-`) bypass cache reads and writes. Drift checks on inputs and provider binaries abort publication if files change mid-run.
- **Warning replay:** Cached hits replay stored `diagnostic_replay_stderr` warnings (respecting diagnostic policy flags such as `--deny-warnings`).

### Linked in-process memory vs. external wire transport

- **External wire transport:**
  - Single-unit mode streams one `+++ sexp hir` document (`stdin` → `stdout`, or optional `[path|-]` and `-o <path>` on the plugin CLI). Extra tier sections, duplicate `+++ sexp hir` sections, or missing sections are rejected.
  - Package mode uses isolated `EmitterPackage` v1 directories via `transform --package <in-dir> --out-dir <out-dir>`.
- **Linked in-process memory (`InProcessPass`):**
  - Registered passes implementing `supports_sealed_ir() == true` receive `PassInput::SealedIr` (`&HirArtifact` in unit mode, `&SealedHirPackage` in package mode) and return `PassOutput::Unchanged` or `PassOutput::SealedIr(...)` with **zero** S-expression encoding or decoding.
  - `DispatchingUnitPassAdapter` and `DispatchingPackagePassAdapter` (`crates/faber-ir-driver/src/linked_pass.rs`) compose linked and external passes in any order and enforce the exact same C1/D1 validation gates on every stage.

### Zero-pass preservation

Invoking `faber emit` with zero `-p` / `--pass` flags short-circuits `plan_hir_pass_chain` immediately (`probe_count == 0`) with zero pass discovery, zero capability probes, and zero behavioral or cache-key changes to existing compiler routes.

---

## Writing a New Pure-Faber Pass

Use [`native/passes/identity/`](identity/) (unit + package) or [`native/passes/add-one/`](add-one/) as a template. Standard Norma helper modules in [`native/norma/src/pass/`](../norma/src/pass/) handle the boilerplate:

- `faber:pass/protocol`: `current_hir_contract()`, `PassCapabilities`, `write_capabilities()`, `validate_hir_unit_bytes()`, `write_pass_refusal()`.
- `faber:pass/cli`: parses `capabilities`, `transform [path|-] [-o <path>]`, and `transform --package <in-dir> --out-dir <out-dir>`.
- `faber:pass/package_transport`: `load_hir_package(input_dir)` and `emit_hir_package(out_dir, pkg)` for `supports_package: true` passes.
- `faber:hir/envelope`: live `schema_version()` (`181`) and `shape_hash()` (`"1731164610147263631"`) matching the compiler you build the pass with.

Every pass package in `native/passes/` includes co-located `+++ faber test` unit suites:

```sh
./target/debug/faber-thin test --library-home native native/passes/add-one/src/main.fab
```
