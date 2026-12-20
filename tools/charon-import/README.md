# `charon-import`

Standalone, offline pure-Faber entry point for inspecting, validating, and emitting verified Faber library packages from caller-supplied structured LLBC JSON inputs.

## Posture

- **Pure Faber:** Runs directly with `fsh` or `faber run`; no Cargo dependency, no Charon build dependency, and no new `faber` production CLI target.
- **Extraction stays separate:** Accepts a caller-supplied LLBC JSON file path rather than invoking `cargo` or `charon`.
- **Pinned contract only:** Accepts only Charon `0.1.343` structured LLBC extracted with `--no-dedup-serialized-ast` (`Untagged` AST encoding) and companion provenance records with `schema_version = "1"`. Unstructured ULLBC and deduplicated AST encodings are rejected explicitly. Never falls back to parsing embedded Rust.
- **Bounded before parsing:** Enforces `--max-bytes` via `fs.byte_length` before reading file contents into memory, and enforces `--max-depth` via a single-pass iterative byte scanner before recursive JSON parsing.
- **Stage, verify, then promote:** `translate` / `import` run CLI, intake, validation, indexing, reachability, admission, and monomorphic direct-call lowering, stage the generated library package plus `import-report.json` in a fresh temporary directory, verify the staged package with live `faber check --lower`, and only then promote it to `--dest`. Failures never overwrite an existing package or expose incomplete output.

## Layout

- `faber.toml` — standalone package manifest (`name = "charon-import"`, `edition = "balbus"`, `locale = "en"`)
- `src/main.fab` — executable entry point (`#!/usr/bin/env fsh`), validation wiring, and exit handling
- `src/cli.fab` — argument parser (including `--max-bytes` and `--max-depth`), validation, and colocated unit tests
- `src/validate.fab` — file-size guard, iterative JSON depth/truncation pre-scanner, Charon/schema version checks, dedup/ULLBC rejection, target/pointer-width/overflow/SHA-256/root cross-validation, and colocated unit tests
- `src/index.fab` — declaration index for `fun_decls` / `type_decls` / `global_decls`, nested/inherent path resolution, reference extraction, anomaly detection (`dangling_ids`, `duplicate_ids`, `ambiguous_paths`), deterministic path-independent inventory serializer, root resolution, and colocated unit tests
- `src/reach.fab` — root-to-item reachability tracer walking signatures, generics, types, globals, and structured bodies (including nested `Switch`, `Loop`, `Sequence`, `Assert`, and `on_unwind` blocks), classifying every reachable dependency (`body`, `external_obligation`, `intrinsic`, `missing_definition`, `unsupported_reference`) with deterministic root-to-blocker paths, terminating cleanly on diamonds and cycles, plus colocated unit tests
- `src/diagnostic.fab` — diagnostic, inspection, and verified-translate JSON envelope builders (via `norma:json`) and colocated unit tests
- `src/package_emit.fab` — verified standalone Faber library package emitter (`emit_verified_package`), canonical library manifest writer (`faber.toml`), isolated `src/generated.fab` + `src/adapters/` layout, deterministic path-independent `import-report.json` serializer with SHA-256 digests, staging + live `faber check --lower` verification + atomic promotion, and colocated unit tests
- `tests/smoke.fab` — offline end-to-end smoke suite using the pinned `fixtures/charon/scalar/` input plus an admitted direct-call input with `cargo` and `charon` absent from `PATH`
- `tests/validate_test.fab` — offline validation suite exercising all Issue #439 acceptance and rejection cases with `cargo` and `charon` absent from `PATH`
- `tests/index_test.fab` — offline indexing suite exercising Issue #440 cases (pinned scalar replay, duplicate names/ambiguous roots, sparse IDs & inherent methods, dangling references, duplicate identities, unused skipped/error isolation, and byte-identical inventory across different input paths)
- `tests/reach_test.fab` — offline reachability suite exercising Issue #441 cases (calendar expanded vs unexpanded comparison, scalar fixture intrinsic + assert panic obligation + tuple type, synthetic diamonds/cycles, opaque helpers, indirect `FnPtr` / unknown callable forms, unreachable-item isolation, and path/root-order determinism)
- `tests/package_emit_test.fab` — offline end-to-end package emission suite exercising Issue #449 cases (double-import byte-for-byte determinism across destinations/input paths/root order, separate consumer `faber check --lower` + `faber run` + `faber build --target clif` with `rustc`/`cargo`/`charon` absent from `PATH`, unresolved dependencies, admission refusals, occupied destination preservation, simulated `faber check --lower` failure cleanup, and invalid `--package-name`)

## Invocation

Direct via `fsh` (recommended for clean stdout/stderr JSON envelopes):

```sh
fsh tools/charon-import/src/main.fab inspect \
  --input fixtures/charon/scalar/scalar.llbc.json \
  --root charon_scalar_fixture::add_pair \
  --root charon_scalar_fixture::clamp_u8 \
  --dest path/to/fresh-output-dir \
  --record fixtures/charon/scalar/scalar.provenance.json \
  [--max-bytes 67108864] \
  [--max-depth 256]
```

Via `faber run`:

```sh
faber run tools/charon-import -- inspect \
  --input fixtures/charon/scalar/scalar.llbc.json \
  --root charon_scalar_fixture::add_pair \
  --dest path/to/fresh-output-dir \
  --record fixtures/charon/scalar/scalar.provenance.json
```

Flags:

- `--input <path>` (required) — path to structured LLBC JSON file.
- `--root <item>` (required, repeatable) — non-empty item selector. When `--record` is supplied, every requested `--root` must appear in `selection.start_from`.
- `--dest <path>` (required) — destination directory path (must not already exist; never created on failure or during `inspect`).
- `--record <path>` (optional) — companion `schema_version = "1"` provenance JSON record; enables SHA-256 digest, target, pointer-width, overflow-mode, runtime-checks, representation, dedup-flag, and root-selection verification, and populates non-path source/notice fields in `import-report.json`.
- `--package-name <name>` (optional) — lowercase ASCII `[a-z][a-z0-9-]*` library package and provider name for `translate` / `import` (defaults to a sanitized crate name from `--record` or the first root's crate segment).
- `--max-bytes <N>` (optional, default `67108864` / 64 MiB) — positive integer byte limit checked before reading `--input` or `--record` into memory.
- `--max-depth <N>` (optional, default `256`) — positive integer JSON nesting depth limit checked iteratively before calling `norma:json.parse`.

Subcommands:

- `inspect` — validates flags, bounded file access, JSON nesting/syntax, pinned Charon/schema versions, structured non-dedup encoding, target/pointer-width/overflow facts, (when `--record` is provided) SHA-256 digest and root selection, builds the declaration index + resolves requested roots, and traces root-to-item reachability; writes a deterministic JSON summary (including `resolved_roots`, `global_decl_count`, path-independent `inventory`, and path-independent `reachability`) to stdout without creating `--dest`, even when blockers exist.
- `translate` / `import` — runs the full pipeline (`validate → index → reach → admit → lower_calls → package_emit`), stages a standalone Faber library package (`faber.toml`, `src/generated.fab`, empty `src/adapters/`, deterministic `import-report.json`), verifies the staged package with live `faber check --lower`, atomically promotes it to `--dest`, and writes a verified JSON envelope to stdout. Any failure cleans up staging and leaves `--dest` absent or untouched.
- `help` / `--help` / `-h` — prints usage to stdout and exits `0`.

Both `--flag value` and `--flag=value` forms are accepted.

## Output Streams & Diagnostic Envelope

- **Success (`inspect`):** compact sorted-key JSON object on **stdout**, carrying the validation metadata, `global_decl_count`, `resolved_roots` (resolved typed IDs such as `["fun:0","fun:1"]`), and a path-independent deterministic `inventory`:
  - `inventory.declarations` — sorted by `(kind_rank, id, slot_index)` where `fun < type < global`. Each entry retains `typed_id` (`"fun:<id>"`, `"type:<id>"`, `"global:<id>"`), `kind`, `id`, `slot_index`, canonical `path`, `name_segments`, `origin` (`"local"` | `"foreign"` | `"unknown"`), `opacity`, `status` (`"ok"` | `"skipped"` | `"error"` | `"missing"`), `error_reason`, `body_status` (`"structured"` | `"intrinsic"` | `"opaque"` | `"none"` | `"missing"` | `"error"`), `signature`, `span` (file name resolved from `translated.files`), and sorted `referenced_ids`.
  - `inventory.counts` — totals for `fun`, `type`, `global`, `ok`, `skipped`, `error`, `missing`, `local`, and `foreign`.
  - `inventory.anomalies` — sorted `dangling_ids` (references to nonexistent IDs or `null` slots) and `duplicate_ids` (colliding typed IDs across slots).
  - `inventory.ambiguous_paths` — paths shared by multiple distinct typed IDs (kept distinct in `declarations`; failing only when requested ambiguously).
  - Because `inventory` excludes CLI `--input`, `--dest`, and `--record` paths, its serialized JSON is byte-identical regardless of where the input file lives on disk.
  - Unused `Err` / skipped entries (such as Charon `reason: "NotUsed"`) stay visible in `inventory.declarations` without poisoning unrelated valid roots.
- **`reachability` (path- and root-order-independent dependency report):**
  - `reachability.roots` — sorted unique resolved root typed IDs.
  - `reachability.nodes` — every item reachable from `roots` (sorted by kind and numeric ID). Each entry carries `typed_id`, `kind`, `path`, `category` (`"body"` | `"external_obligation"` | `"intrinsic"` | `"missing_definition"` | `"unsupported_reference"`), `origin`, `body_status`, `is_root`, `is_blocker`, `blocker_reason`, and `root_path` (deterministic BFS path from a requested root to this node).
  - `reachability.edges` — deduplicated sorted edges with `from`, `to`, `edge_kind` (`"call"` | `"type"` | `"global"` | `"signature"` | `"indirect_call"`), and `detail`.
  - `reachability.bodies` — sorted typed IDs classified as `"body"` (shared callees and cycles appear once).
  - `reachability.blockers` — reachable nodes with `is_blocker: true` (`external_obligation`, `missing_definition`, `unsupported_reference`). Indirect calls (`FnPtr`, `Dynamic`, `Closure`, `Trait`, `TraitMethod`) and unknown callable forms are explicitly recorded here rather than dropped.
  - `reachability.counts` — totals for `body`, `external_obligation`, `intrinsic`, `missing_definition`, `unsupported_reference`, `blocker`, `node`, and `edge`.
  - `reachability.complete` — `true` iff `blockers` is empty. Unreachable unsupported/opaque/indirect items never appear or block an independent valid root.
- **Failure (all errors and unimplemented translation):** compact sorted-key JSON diagnostic on **stderr**:
  ```json
  {"item":"charon_scalar_fixture::does_not_exist","message":"requested root `charon_scalar_fixture::does_not_exist` is not present in provenance `selection.start_from`","reason":"root_selection_mismatch","source":null,"stage":"validate"}
  ```

Diagnostic fields:

| Field | Type | Notes |
| --- | --- | --- |
| `stage` | `string` | `"cli"`, `"intake"`, `"validate"`, `"index"`, or `"translate"` |
| `reason` | `string` | CLI: `"invalid_arguments"`, `"empty_selection"`, `"destination_exists"`; Intake: `"missing_input"`, `"invalid_input"`, `"unreadable_input"`, `"file_too_large"`, `"nesting_depth_exceeded"`, `"invalid_json"`; Validate: `"unsupported_charon_version"`, `"unsupported_schema_version"`, `"unsupported_representation"`, `"unstructured_llbc_unsupported"`, `"unsupported_dedup_encoding"`, `"llbc_has_errors"`, `"invalid_llbc_structure"`, `"invalid_provenance_record"`, `"missing_target_info"`, `"digest_mismatch"`, `"target_mismatch"`, `"pointer_width_mismatch"`, `"overflow_mode_mismatch"`, `"runtime_checks_mismatch"`, `"root_selection_mismatch"`; Index: `"unknown_root"`, `"ambiguous_root"`, `"dangling_id"`, `"duplicate_identity"`; Translate: `"not_implemented"` |
| `item` | `string \| null` | Selected root item (or offending token) when applicable |
| `source` | `{"file": string, "line": int, "column": int} \| null` | Optional source location (populated for `invalid_json` and `nesting_depth_exceeded`) |
| `message` | `string` | Human-readable explanation |

## Generated Library Layout & `import-report.json`

A successful `translate` / `import` run promotes a self-contained Faber library package:

```text
<dest>/
  faber.toml            # [package], [library] provider = "<pkg>", [paths] source = "src", [build] kind = "lib", targets = ["clif"], [locale] locale = "en"
  src/
    generated.fab       # isolated lowered module (helpers private, requested roots @ public)
    adapters/           # empty directory reserved for user-authored adapters (never overwritten)
  import-report.json    # deterministic sorted-key JSON report (zero volatile paths)
```

Consumers install or link the package under `[paths] library_home = "libhome"` and import generated exports with `import from "<pkg>:generated" let { ... }` or `import from "<pkg>:generated" let gen`.

`import-report.json` contains:

- `schema_version` (`"1"`)
- `package` — `name`, `version`, `edition`, `provider`, `kind`, `locale`, `targets`, and relative `layout`
- `source` — LLBC `charon_version`, `schema_version`, `target`, `pointer_width`, `overflow_checks`, `llbc_sha256`, `llbc_byte_length`, `max_depth_seen`, `digest_verified`, declaration counts, and optional non-path provenance fields (`crate_name`, `source_id`, `crate_manifest_sha256`, `crate_source_sha256`, `notice_origin`, `notice_file`, `notice_sha256`)
- `selected_roots` — sorted entries pairing requested path, resolved `typed_id`, allocated `faber_name`, and rename metadata; plus `exported_names`
- `tool_settings` — `tool`, `version`, `locale`, `max_bytes`, `max_depth`, `admission_policy`, `targets`
- `mappings` — `items` (`id_to_name`, `name_to_id`, `exported_renames`) and `adapters` (when present)
- `dependencies` — full `reachability` graph (`nodes`, `edges`, `bodies`, `blockers`, `counts`, `complete`)
- `unresolved_items` — blocker nodes from `reachability.blockers`
- `admission` — admission report summary (`admitted`, `policy`, `checked_items`, `refusals`, `diagnostics`)
- `generated_files` — sorted relative paths (`faber.toml`, `src/generated.fab`) with `byte_length` and SHA-256 content digests (excluding volatile staging/destination/input paths so repeated runs are byte-for-byte identical)

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | `inspect`, `translate` / `import` verified success, or `--help` |
| `2` | Reserved legacy `not_implemented` code |
| `64` | Invalid arguments, empty `--root` selection, invalid `--package-name`, or existing `--dest` |
| `65` | Oversized file, excessive JSON nesting, malformed/truncated JSON, validation/admission/lowering refusal, or unresolved dependency blocker |
| `66` | Missing, directory, or unreadable `--input` or `--record` |
| `70` | Staged verification failed (`faber check --lower` non-zero exit or unavailable) |
| `74` | Staging or destination promotion I/O failure |

## Testing

```sh
# Unit tests (CLI parsing, JSON envelope, depth pre-scanner, version matching, package names)
faber test tools/charon-import

# Offline smoke suite (pinned scalar fixture + admitted direct-call input, cargo and charon absent)
fsh tools/charon-import/tests/smoke.fab

# Offline validation suite (18 cases covering all Issue #439 checks)
fsh tools/charon-import/tests/validate_test.fab

# Offline declaration indexing suite (5 suites covering all Issue #440 checks)
fsh tools/charon-import/tests/index_test.fab

# Offline reachability suite (5 suites covering all Issue #441 checks)
fsh tools/charon-import/tests/reach_test.fab

# Offline verified package emission & consumer suite (Issue #449, rustc/cargo/charon absent)
fsh tools/charon-import/tests/package_emit_test.fab
```
