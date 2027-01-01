# HIR Pass Plugin Protocol & Pipeline Architecture (v1)

- **Tracking**: Epic [#4843](https://github.com/faberlang/faber/issues/4843) (implemented across Phases A–F; protocol descriptor defined in [#4852](https://github.com/faberlang/faber/issues/4852))
- **Status**: **Implemented (Phases A–F, Protocol v1)**
- **Related docs**: [Author & Operator Guide](../../native/passes/README.md), [Verification & Qualification Report](../verification/hir-passes.md), [IR Versioning & Capabilities Contract](ir-versioning-and-capabilities.md) ([#1328](https://github.com/faberlang/faber/issues/1328)), [Canonical IR & Backend Ownership](canonical-ir-and-backend-ownership.md)

---

## 1. Purpose & Boundary

HIR passes are HIR-to-HIR transformation plugins discovered and negotiated alongside emitters via `faber-emitter-protocol` and `faber-emitter-api`. Passes share the host's HIR wire identity, `+++ sexp hir` framing, `EmitterPackage` v1 directory layout, and `Refusal` / `Failure` / `exit_status` diagnostics, while remaining strictly separated from codegen emitters:

1. **Role separation:** A pass MUST advertise `"role": "pass"`. An executable advertising emission only (no `"role"` or any role other than `"pass"`) MUST NEVER be accepted as a transformation pass.
2. **HIR-only contract:** Passes accept HIR input and produce HIR output at the exact host HIR schema (`HIR_SCHEMA`) and 64-bit structural shape identity (`radix_hir_fhir::wire_shape_hash()`). Extra or non-HIR tiers (`air`, `mir`, `lir`, `kir`) are rejected.
3. **No final artifact publication:** Passes transform HIR into HIR only. They CANNOT publish final user artifacts, target manifests, runtime assets, or executables.
4. **Stage-by-stage host validation:** Every pass output MUST pass authoritative host HIR validation (`crates/radix-hir-fhir/src/pass_result.rs` for units; `crates/radix-hir-fhir/src/pass_package.rs` for packages) before becoming the input to the next pass stage or a terminal emitter.
5. **Zero-pass preservation:** Invoking `faber emit` with zero `-p` / `--pass` flags short-circuits pass planning immediately (`probe_count == 0`) with zero pass discovery, zero capability probes, and zero behavioral or cache changes to existing compiler routes.
6. **Trust boundary:** External `faber-pass-*` executables run as child processes with the **invoking user's privileges** (no sandboxing). Only install and run trusted pass binaries.
7. **Future wire cutover:** [#1328](https://github.com/faberlang/faber/issues/1328) owns future canonical Format-2 / `PROTOCOL_MAJOR = 2` wire cutover (replacing sequential `HIR_SCHEMA` and `wire_shape_hash` gates with `(format, revision)` and `requires`). Protocol v1 passes stay pinned to `HIR_SCHEMA` + exact decimal `wire_shape_hash`.

---

## 2. CLI Verbs, Flags & User Surface

### 2.1 Plugin CLI (`faber-pass-<name>`)

Pass executables speak two protocol v1 subcommand verbs (plus `--help`/`-h`, `--version`/`-V`, and `--capabilities` convenience aliases in `faber:pass/cli`):

- `capabilities`: Emit a single UTF-8 JSON capability descriptor to `stdout` and exit `0` with no side effects.
- `transform`: Execute the HIR-to-HIR transformation in either:
  - **Unit stream mode:** `transform [path|-] [-o|--output <path>]` (reads framed `+++ sexp hir` from `stdin` by default when omitted or `-`, writes framed `+++ sexp hir` to `stdout` by default).
  - **Package directory mode:** `transform --package <in-dir> --out-dir <out-dir>` (reads an isolated `EmitterPackage` v1 input directory and writes a complete transformed `EmitterPackage` v1 output directory; `--package` and `--out-dir` are mutually exclusive with unit paths and `-o`/`--output`).

Descriptor parsing in `faber-emitter-protocol` performs **zero process execution**; bounded spawning is owned by the host driver (`crates/faber-ir-driver/src/pass_plan.rs`, `pass_process.rs`, `pass_package_transport.rs`) after discovery.

### 2.2 Compiler CLI (`faber passes`, `faber emit -p`)

- `faber passes [--json]`: Discovers all highest-precedence linked and external HIR passes, executes bounded `capabilities` probes only (never invokes `transform`), validates each descriptor against the host HIR contract, and reports availability (`available=yes|no` or `"available": true|false` in JSON schema version `1` alongside host `protocol_version`, `hir_schema`, and `hir_shape_hash`).
- `faber emit -p <name>` / `--pass <name>` (repeatable, preserves order): Resolves and preflights the ordered pass chain and terminal target (`--target hir` for single-unit inspection, or any single-HIR-input external/linked emitter whose `input_tiers` is solely `[hir]` and `standalone_air == false`), prepares the input unit or package graph at most once, runs the ordered pipeline, and emits the terminal artifact.

---

## 3. Capability Descriptor JSON Schema (`capabilities`)

### 3.1 Required and Optional Fields

| Field | Type | Required | Rule |
| --- | --- | --- | --- |
| `protocol_version` | `u32` | Yes | Must equal `PROTOCOL_MAJOR` (`1`). |
| `role` | `string` | Yes | Must equal `"pass"`. |
| `name` | `string` | Yes | Must satisfy `valid_name` (`[A-Za-z0-9_-]+`) and match the exact requested pass name (no aliases). |
| `description` | `string` | No | Human-readable summary; defaults to `""`. |
| `supports_package` | `bool` | Yes | Explicit boolean declaring whether the pass supports `EmitterPackage` v1 directory mode. |
| `deterministic` | `bool` | No | Explicit boolean; defaults to `false` if absent. |
| `cacheable` | `bool` | No | Explicit boolean; defaults to `false` if absent. Cache reuse requires both `deterministic == true` and `cacheable == true`. |
| `input` | `object` | Yes | Input HIR wire contract (`tier`, `schema_version`, `shape_hash`). |
| `output` | `object` | Yes | Output HIR wire contract (`tier`, `schema_version`, `shape_hash`). |

Both `input` and `output` objects require:

| Field | Type | Required | Rule |
| --- | --- | --- | --- |
| `tier` | `string` | Yes | Must equal `"hir"`. Any other tier (`"air"`, `"mir"`, `"lir"`, `"kir"`, etc.) is rejected. |
| `schema_version` | `u32` | Yes | Must equal the host's `HIR_SCHEMA` (`radix_hir_fhir::SCHEMA_VERSION`). |
| `shape_hash` | `string` | Yes | Exact canonical decimal representation of the unsigned 64-bit shape hash (`radix_hir_fhir::wire_shape_hash()`). |

### 3.2 Canonical Decimal `shape_hash` Rule

`shape_hash` MUST be encoded as a JSON **string** containing a canonical base-10 unsigned 64-bit integer (`"0"` or `[1-9][0-9]*` within `0..=18446744073709551615`).

- **Never** encode `shape_hash` as a JSON number or pass it through IEEE-754 floating-point parsing (64-bit hashes routinely exceed $2^{53}$ and lose low bits).
- Reject non-strings (`123`), empty strings (`""`), signs (`"+1"`, `"-1"`), leading zeros (`"0123"`, `"00"`), hex (`"0x..."`), whitespace, decimals, and `u64` overflow.
- Both `input` and `output` contracts MUST match the host's `HIR_SCHEMA` and `wire_shape_hash()`. Same `schema_version` with a mismatched `shape_hash` (shape-only drift) MUST fail closed.

### 3.3 Strict Rejection Rules

The descriptor parser (`crates/faber-emitter-protocol/src/pass.rs`) rejects:

- Malformed JSON or trailing non-whitespace tokens.
- Duplicate keys at any JSON object depth (including inside `input`, `output`, and nested objects).
- Missing required fields (`protocol_version`, `role`, `name`, `supports_package`, `input`, `output`, or `tier` / `schema_version` / `shape_hash` inside `input`/`output`).
- Wrong `protocol_version` (`!= 1`).
- Missing or non-`"pass"` `role` (including emitter descriptors).
- Invalid or mismatched pass `name` (exact byte-for-byte match against the requested name; no aliases).
- Extra or unsupported tier declarations (`input_tiers`, `output_tiers`, `tiers`, `extra_tiers`, `schema_versions`, or non-`"hir"` `tier`).
- Emitter-only capability keys (`target`, `output_extension`, `library_output_extension`, `supports_build`, `distinct_build_verb`, `supports_run`, `package_files_v1`, `package_omit_local_providers`, `package_compact_hir`, `package_bfab_versions`, `package_module_digests`, `supports_emit_library`, `supports_rational`, `standalone_air`, `host_float_widen`, `mir_options`, `kir_target`, `cache_section`, `test_emission`).
- Non-boolean `supports_package`, `deterministic`, or `cacheable`.

### 3.4 Worked JSON Descriptor Example

```json
{
  "protocol_version": 1,
  "role": "pass",
  "name": "normalize-bounds",
  "description": "Canonicalize range bounds on HIR loop guards",
  "supports_package": true,
  "deterministic": true,
  "cacheable": true,
  "input": {
    "tier": "hir",
    "schema_version": 181,
    "shape_hash": "1731164610147263631"
  },
  "output": {
    "tier": "hir",
    "schema_version": 181,
    "shape_hash": "1731164610147263631"
  }
}
```

Minimal descriptor (omitting optional `description`, `deterministic`, and `cacheable`, so `deterministic` and `cacheable` both default to `false`):

```json
{
  "protocol_version": 1,
  "role": "pass",
  "name": "audit-effects",
  "supports_package": false,
  "input": {
    "tier": "hir",
    "schema_version": 181,
    "shape_hash": "1731164610147263631"
  },
  "output": {
    "tier": "hir",
    "schema_version": 181,
    "shape_hash": "1731164610147263631"
  }
}
```

---

## 4. Discovery, Precedence & Linked vs. External Dispatch

### 4.1 Independent Registries & Provider Precedence

`ProviderKind::Pass` (`crates/faber-emitter-protocol/src/discovery.rs`) keeps pass discovery strictly isolated from emitters (`faber-pass-<name>` vs. `faber-emit-<name>`):

- Linked in-process passes register into `PASS_REGISTRY` (`InProcessPass` in `crates/faber-emitter-api/src/lib.rs`, separate from emitter `REGISTRY`) via `register_pass` / `register_pass_if_absent`.
- Pass names never undergo emitter alias normalization (`canonical_external_target`) and are never blocked by `restrict_first_party_targets`.
- `discover_pass` and `discover_all_passes` resolve providers in this exact precedence order:
  1. Linked in-process pass (`in-process://faber-pass-<name>`).
  2. `FABER_BARE_PLUGIN_DIR` (checked **only** in bare binaries where `restrict_first_party_targets(&[])` was called, i.e., `faber-bare`, searching directly without a `passes/` subdirectory).
  3. `<home>/.faber/development-links` (`HOME`, or `USERPROFILE` on Windows).
  4. `$FABER_TOOLCHAIN_DIR/passes` (when non-empty) and `<canon_exe_dir>/../passes`.
  5. `<home>/.faber/current/passes`.
  6. `<home>/.faber/passes` (legacy flat fallback).
  7. Entries from `PATH`.

The highest-precedence provider selected for a pass name is authoritative: if it fails `capabilities` probing or host validation, the planner fails closed and never falls through to a lower-precedence provider. Capability probes are memoized per unique resolved provider within a single planning pass while preserving every ordered stage occurrence (including repeated pass names such as `-p add-one -p add-one`).

### 4.2 Linked In-Process Memory (`SealedIr`) vs. External Wire Transport

`DispatchingUnitPassAdapter` and `DispatchingPackagePassAdapter` (`crates/faber-ir-driver/src/linked_pass.rs`) compose linked and external passes in any order:

- **Linked `SealedIr` dispatch:** When an `InProcessPass` reports `supports_sealed_ir() == true`, the driver passes `PassInput::SealedIr(&HirArtifact)` (unit mode) or `PassInput::SealedIr(&SealedHirPackage)` (package mode) with zero S-expression serialization, accepting `PassOutput::Unchanged` or `PassOutput::SealedIr(...)` via a fail-closed concrete downcast before validation.
- **External & text-document dispatch:** External pass binaries (and linked passes with `supports_sealed_ir() == false`) receive `+++ sexp hir` unit documents (`stdin` -> `stdout`) or isolated `EmitterPackage` v1 directories (`transform --package <in-dir> --out-dir <out-dir>`).

---

## 5. Execution Transport, Authoritative Validation & Stage Failures

### 5.1 Unit Stream Mode

External unit streams carry **one** HIR document each way (`stdin` -> `stdout`), framed with `+++ sexp hir` (matching `split_document` framing with optional `+++ toml` header). Preamble text before `+++`, extra tier sections (`+++ sexp mir`, `+++ sexp air`, `+++ sexp lir`, `+++ sexp kir`), or missing/duplicate `+++ sexp hir` sections are rejected. External probes/transforms enforce bounded I/O and timeouts (`10 s` / `1 MiB` stdout / `256 KiB` stderr for `capabilities`; `60 s` / `64 MiB` stdout / `1 MiB` stderr for `transform`).

### 5.2 Isolated Package Mode

When `supports_package` is `true`, package mode uses invocation-owned temporary staging directories (`<staging>/input/` and `<staging>/output/` in `crates/faber-ir-driver/src/pass_package_transport.rs`):

- `<staging>/input/` contains only `package.json` (`EmitterPackage` v1) and per-module `+++ sexp hir` documents; original source directories and `target/faber/ir/v2` caches are never exposed.
- Passes MUST NOT modify `<input-dir>` (verified by post-run SHA-256 snapshot comparison) and MUST NOT publish outputs outside `<out-dir>`.
- `<staging>/output/` is checked for symlinks, path containment, safe relative module paths, unexpected extra files/subdirectories, UTF-8 validity, `+++ sexp hir` framing, and size ceilings (`4 MiB` `package.json`, `16 MiB` per module, `128 MiB` total) before D1 validation runs.

### 5.3 Mandatory Authoritative Host Validation Gates

Every candidate output crosses the host's authoritative validator before advancing to the next stage or terminal emitter:

- **Single-unit gate (`crates/radix-hir-fhir/src/pass_result.rs`):** Validates `SCHEMA_VERSION` + `wire_shape_hash()`, full S-expression decode / artifact integrity (`ExternalDefinitionMap` when applicable), `start <= end` and span immutability across all units and providers (`spans.rs`), immutable `source_identity.relative_path` and `portable_policy`, immutable type/interner/resolver/presentation/retained analysis tables, admitted semantic deltas (`AdmittedPassDelta::Identity`, `ScalarIntReturnLiteralEdits` in ordinary direct scalar integer returns with no dependent retained facts in `delta.rs`, and bounded module-private `SynthesizedPrivateHelpers` in `synthesis.rs`), deterministic transformed `content_hash` assignment, and live `loaded::reconstruct`.
- **Atomic whole-package gate (`crates/radix-hir-fhir/src/pass_package.rs`):** Validates input and candidate `EmitterPackage` envelopes, matches modules by stable identity (`effective_unit_id`, `source`, `segments`), rejects missing/added/duplicate units or altered entry/dependency/provider/metadata fields, runs per-unit C1 validation with module-scoped `ExternalDefinitionMap`, checks cross-module export/reference coherence across the whole generation, and recomputes host digests (`content_hash`, `module_digest`) atomically before returning `ValidatedPassPackage`.

### 5.4 Refusals, Failure Before Publication & `PassStageFailure`

Passes emit structured JSON refusal records on `stderr` using the shared `Refusal` model (`kind: "refusal"` or `"target_refusal"`) and `exit_status` codes (`USAGE = 64`, `DATA_ERROR = 65`, `NO_INPUT = 66`, `UNAVAILABLE = 69`, `SOFTWARE = 70`, `CANT_CREATE = 73`, `CONFIG = 78`).

Stage failures are represented by `PassStageFailure` in `crates/faber-emitter-protocol/src/pass.rs` (and `PassPipelineError` in `crates/faber-ir-driver/src/pass_pipeline.rs`), capturing:

- `stage_index`: zero-based stage index in the pass pipeline (rendered 1-based in human-facing stage diagnostics).
- `requested_pass`: exact requested pass name.
- `provider`: `PassProviderIdentity` (provider name, discovery path, in-process vs. external).
- `kind`: `PassStageFailureKind` (`InvalidDescriptor`, `ContractMismatch`, `Refusal`, `ExecutionFailed`, `InvalidOutput`).
- `expected_contract` / `actual_contract`: expected vs. observed protocol, role, name, tier, schema, or shape identity.
- `reason`: human-readable failure summary.
- `refusals` / `stderr_lines`: parsed `Refusal` records and verbatim non-refusal stderr lines.
- `status`: `exit_status` code convertible into `Failure`.

Any preflight or stage failure aborts immediately: downstream pass stages and the terminal emitter are never invoked, and any existing `-o` destination file remains untouched.

---

## 6. Pipeline-Keyed Output Cache (`pass_cache.rs`)

`crates/faber-ir-driver/src/pass_cache.rs` caches pass-transformed terminal outputs inside `target/faber/ir/v2/outputs/` under fail-closed isolation rules:

1. **Preflight first:** Cache lookup runs only *after* `plan_hir_pass_chain` succeeds, so missing, incompatible, or stale providers always fail closed before any cache hit.
2. **Eligibility gate:** Reads and writes require every stage in the pipeline to declare both `deterministic: true` and `cacheable: true` (`is_cache_eligible()`). `--no-ir-cache` and stdin (`-`) bypass cache reads and writes.
3. **Key isolation:** Cache keys bind `PassPipelineFingerprintSpec` — host HIR identity, ordered stage occurrences, SHA-256 digests of every external pass/emitter binary (or compiler executable digest + `in-process://...` identity for linked providers), terminal emitter options, and dependency digests. Zero-pass outputs (`pass_pipeline_fingerprint: None`) and base HIR generations stay completely isolated from pass-chain entries.
4. **Drift protection & warning replay:** Cold publication re-verifies source inputs and external binary SHA-256 digests before atomic write, never mutates base HIR generations, and replays stored `diagnostic_replay_stderr` warnings on warm hits.
