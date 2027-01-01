# HIR Pass Plugin Protocol & Capability Descriptor (v1)

- **Tracking**: [#4852](https://github.com/faberlang/faber/issues/4852) (B1 · Specify and parse the HIR pass capability descriptor)
- **Status**: **Active Protocol v1 Specification**
- **Related specs**: [IR Versioning & Capabilities Contract](ir-versioning-and-capabilities.md) ([#1328](https://github.com/faberlang/faber/issues/1328)), [Canonical IR & Backend Ownership](canonical-ir-and-backend-ownership.md)

---

## 1. Purpose & Boundary

External HIR passes are HIR-to-HIR transformation plugins discovered and negotiated alongside external emitters via `faber-emitter-protocol`. Passes share the host's HIR wire identity, `+++ sexp hir` framing, `EmitterPackage` v1 directory layout, and `Refusal` / `Failure` / `exit_status` diagnostics, while remaining strictly separated from codegen emitters:

1. **Role separation:** A pass MUST advertise `"role": "pass"`. An executable advertising emission only (no `"role"` or any role other than `"pass"`) MUST NEVER be accepted as a transformation pass.
2. **HIR-only contract:** Passes accept HIR input and produce HIR output at the exact host HIR schema (`HIR_SCHEMA`) and 64-bit structural shape identity (`radix_hir_fhir::wire_shape_hash()`). Extra or non-HIR tiers (`air`, `mir`, `lir`, `kir`) are rejected.
3. **No final artifact publication:** Passes transform HIR into HIR only. They CANNOT publish final user artifacts, target manifests, runtime assets, or executables.
4. **Stage-by-stage host validation:** Every pass output MUST pass host HIR validation before becoming the input to the next pass stage or an emitter.
5. **Future wire cutover:** [#1328](https://github.com/faberlang/faber/issues/1328) owns future canonical Format-2 / `PROTOCOL_MAJOR = 2` wire cutover (replacing sequential `HIR_SCHEMA` and `wire_shape_hash` gates with `(format, revision)` and `requires`). Protocol v1 passes stay pinned to `HIR_SCHEMA` + exact decimal `wire_shape_hash`.

---

## 2. CLI Verbs

Pass executables speak two protocol v1 subcommand verbs:

- `capabilities`: Emit a single UTF-8 JSON capability descriptor to `stdout` and exit `0` with no side effects.
- `transform`: Execute the HIR-to-HIR transformation in either unit mode (`stdin` -> `stdout`) or package mode (independent input directory -> independent output directory).

Descriptor parsing in `faber-emitter-protocol` performs **zero process execution**; spawning is owned by the host driver after discovery.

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
- Emitter-only capability keys (`target`, `output_extension`, `library_output_extension`, `supports_build`, `distinct_build_verb`, `supports_run`, `package_files_v1`, `standalone_air`, `mir_options`, `kir_target`, `test_emission`).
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
    "shape_hash": "1102591725344453730"
  },
  "output": {
    "tier": "hir",
    "schema_version": 181,
    "shape_hash": "1102591725344453730"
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
    "shape_hash": "1102591725344453730"
  },
  "output": {
    "tier": "hir",
    "schema_version": 181,
    "shape_hash": "1102591725344453730"
  }
}
```

---

## 4. Execution Transport, Validation, and Stage Failures

### 4.1 Unit Stream Mode

External unit streams carry **one** HIR document each way (`stdin` -> `stdout`), framed with `+++ sexp hir` (matching existing `split_document` framing). Extra tier sections (`+++ sexp mir`, `+++ sexp air`, `+++ sexp lir`, `+++ sexp kir`) or missing/duplicate `+++ sexp hir` sections are rejected.

### 4.2 Package Mode

When `supports_package` is `true`, package mode uses **independent input and output directories** following the existing `EmitterPackage` v1 layout (`package.json` plus per-module HIR files). Passes MUST NOT mutate the input directory in place and MUST NOT publish final compilation outputs outside the HIR transport directory.

### 4.3 Mandatory Host Validation Gate

Before a pass's output becomes the input to the next pipeline stage (or reaches a target emitter), the host MUST validate:

1. Wire framing (`+++ sexp hir` in unit mode; `EmitterPackage::validate` in package mode).
2. HIR decoding and structural/invariant validation via the host's HIR loader and validator (`radix_hir_fhir::loaded::load_sexp` / `validate_hir_artifact`).

If a pass fails validation or exits non-zero, the pipeline aborts immediately and never forwards unvalidated output downstream.

### 4.4 Refusals and `PassStageFailure`

Passes emit structured JSON refusal records on `stderr` using the shared `Refusal` model (`kind: "refusal"` or `"target_refusal"`) and `exit_status` codes (`USAGE = 64`, `DATA_ERROR = 65`, `NO_INPUT = 66`, `UNAVAILABLE = 69`, `SOFTWARE = 70`, `CANT_CREATE = 73`, `CONFIG = 78`).

Stage failures are represented by `PassStageFailure` in `crates/faber-emitter-protocol/src/pass.rs`, capturing:

- `stage_index`: zero-based stage index in the pass pipeline.
- `requested_pass`: exact requested pass name.
- `provider`: `PassProviderIdentity` (provider name, discovery path, in-process vs external).
- `kind`: `PassStageFailureKind` (`InvalidDescriptor`, `ContractMismatch`, `Refusal`, `ExecutionFailed`, `InvalidOutput`).
- `expected_contract` / `actual_contract`: expected vs observed protocol, role, name, tier, schema, or shape identity.
- `reason`: human-readable failure summary.
- `refusals` / `stderr_lines`: parsed `Refusal` records and verbatim non-refusal stderr lines.
- `status`: `exit_status` code convertible into `Failure`.
