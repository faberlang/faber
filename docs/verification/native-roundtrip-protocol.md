# Native Frontend Roundtrip Protocol (`protocol.rs`, Schema v1)

This document specifies the versioned JSONL batch request and raw candidate response exchange contract implemented in [`crates/faber-corpus/src/native_roundtrip/protocol.rs`](../../crates/faber-corpus/src/native_roundtrip/protocol.rs) (Phase B · B1, `#5001`, part of epic `#23` / phase `#4989`).

- **Scope:** Wire contract, clean workspace export, fail-closed request/response validation, and independent Rust reference control export.
- **Out of scope:** CLI subcommand wiring and end-to-end replay (`#5263`), native worker implementation (`#5006`), and judge/canonicalization changes. The judge is not required to compile candidate outputs.

---

## 1. Clean Worker Workspace Layout

`export_batch_workspace` creates a fresh directory containing **only**:

```text
<workspace>/
├── inputs/<relative_input_path>   # exact original raw UTF-8 source bytes (no symlinks)
├── context/                       # copied declared library context tree (no symlinks)
├── output/                        # fresh empty output root for worker artifacts
└── requests.jsonl                 # versioned request records + terminal `end` record
```

The exporter refuses to overwrite an existing workspace directory and **never** exports `corpus.toml`, expected stream files, `results.jsonl`, `snapshot.json`, `blobs/`, target overrides, or declared diagnostics.

`inputs/<relative_input_path>` carries the exact original source bytes verified against A1 `input_sha256` with zero pre-normalization.

---

## 2. Wire Format & Framing

- UTF-8, **LF-only** (`\n`) newline-delimited JSON (JSONL).
- Bare CR bytes (`\r`), empty lines, missing trailing newline (incomplete write), and trailing lines after the terminal `end` record are rejected.
- Every record is discriminated by `"kind"` and carries `"schema": 1`.
- Unknown or extra fields are rejected at **every** nesting level (including `section_roles`, `provider`, `provenance`, `program_flags`, `test_flags`, `raw_program`, `raw_test`, diagnostics, `args`, and `span`).
- Case records and response records may appear in **any order** within a batch. Reconciliation matches by `case_id` and `read_batch_responses` returns responses sorted deterministically by `logical_path`.

---

## 3. Request Stream (`requests.jsonl`)

### `kind: "case"` (`BatchCaseRequest`)

| Field | Type | Description |
| --- | --- | --- |
| `kind` | `"case"` | Record discriminator |
| `schema` | `u32` | Protocol schema version (`1`) |
| `case_id` | `string` | Stable A1 `InventoryEntry::case_id` (clean relative `.fab` path) |
| `logical_path` | `string` | Logical A1 `InventoryEntry::path` (clean relative `.fab` path) |
| `original_sha256` | `string` | 64-char lowercase SHA-256 hex digest of original source bytes |
| `locale` | `string` | Resolved reader locale (`"en"`, `"la"`, etc.) |
| `relative_input_path` | `string` | Relative path under `inputs/` holding the original source bytes |
| `library_context_sha256` | `string` | 64-char lowercase SHA-256 hex digest of the copied `context/` tree |
| `section_roles` | `object` | `{ has_program: bool, has_test_section: bool, test_only: bool }` (no expected/oracle section labels) |

`test_only` must equal `!has_program && has_test_section`.

### `kind: "end"` (`BatchRequestEnd`)

| Field | Type | Description |
| --- | --- | --- |
| `kind` | `"end"` | Terminal discriminator (must be final line) |
| `schema` | `u32` | Protocol schema version (`1`) |
| `case_count` | `usize` | Exact count of preceding `case` records |
| `manifest_sha256` | `string` | 64-char lowercase SHA-256 hex digest of source A1 `manifest.jsonl` |
| `library_context_sha256` | `string` | 64-char lowercase SHA-256 hex digest matching every case |
| `batch_digest` | `string` | Order-independent SHA-256 over cases sorted by `(logical_path, case_id)` |

`batch_digest` hashes NUL-delimited `(case_id, logical_path, original_sha256, locale, relative_input_path, library_context_sha256, flags)` with `LF` after each row where `flags` is three ASCII `'0'`/`'1'` bytes for `(has_program, has_test_section, test_only)`.

---

## 4. Response Stream (`responses.jsonl`)

### `kind: "response"` (`CandidateCaseResponse`)

| Field | Type | Description |
| --- | --- | --- |
| `kind` | `"response"` | Record discriminator |
| `schema` | `u32` | Protocol schema version (`1`) |
| `case_id` | `string` | Stable ID matching request |
| `logical_path` | `string` | Logical path matching request |
| `original_sha256` | `string` | Original source digest matching request |
| `locale` | `string` | Locale matching request |
| `provider` | `ProviderInfo` | `{ name, version, revision, binary_sha256? }` (must match terminal `end.provider`) |
| `provenance` | `ResponseProvenance` | `{ library_context_sha256, effective_locale, generator_substituted, lane? }` |
| `outcome` | `string` | `"emitted" \| "source_error" \| "unsupported" \| "failed"` |
| `stage` | `string` | `"prepare" \| "source_analysis" \| "emit" \| "comment_preserve" \| "revalidate" \| "complete" \| "io"` |
| `program_flags` | `SectionEmitFlags?` | A6 flags `{ analysis_ran, generator_invoked, reanalysis_ran, reanalysis_passed }` |
| `test_flags` | `SectionEmitFlags?` | A6 flags for `+++ faber test` |
| `raw_program` | `RawSectionBody?` | `{ body, sha256, bytes }` (raw emitted program body; no `+++ ` framing) |
| `raw_test` | `RawSectionBody?` | `{ body, sha256, bytes }` (raw emitted test body; no `+++ ` framing) |
| `source_diagnostics` | `RecordedDiagnostic[]` | A6 structured diagnostics from `prepare`/`source_analysis`/`io` |
| `post_source_diagnostics` | `RecordedDiagnostic[]` | A6 structured diagnostics from `emit`/`comment_preserve`/`revalidate` |
| `reason` | `string?` | Oracle-free explanation for `unsupported` or `failed` (`None` for `emitted`) |

Each `RecordedDiagnostic` uses A6 fields exactly:
`{ severity: "error"|"warning"|"info", phase, code, diagnostic_id, issue, args: [{ name, value }], span: { start, end } | null, line }`.
Prose fields (`message`, `help`) are excluded and rejected.

### `kind: "end"` (`BatchResponseEnd`)

| Field | Type | Description |
| --- | --- | --- |
| `kind` | `"end"` | Terminal discriminator (must be final line) |
| `schema` | `u32` | Protocol schema version (`1`) |
| `response_count` | `usize` | Exact count of preceding `response` records |
| `manifest_sha256` | `string` | Must match request terminal `manifest_sha256` |
| `library_context_sha256` | `string` | Must match request terminal `library_context_sha256` |
| `provider` | `ProviderInfo` | Provider identity matching every response row |

---

## 5. Outcome & Anti-Cheat Rules

- **`emitted`**:
  - `stage` must be `"complete"`, `provenance.generator_substituted` must be `false`, `reason` must be omitted/`null`, and zero `"error"`-severity diagnostics may appear.
  - At least one of `has_program` or `has_test_section` must be `true`.
  - Each present section requires its matching A6 `SectionEmitFlags` with all four booleans `true` AND its `RawSectionBody` with matching UTF-8 byte length, matching SHA-256, and no unpeeled `"+++ "` document framing prefix.
  - Absent sections must omit both flags and body.
- **`source_error`**:
  - `stage` must be `"prepare"` or `"source_analysis"`.
  - Both `raw_program` and `raw_test` must be omitted/`null`.
  - `source_diagnostics` must contain at least one `"error"` diagnostic and `post_source_diagnostics` must be empty.
  - Supplied section flags must not all pass.
- **`unsupported`**:
  - `stage` must not be `"complete"`; no raw bodies; non-empty `reason` required.
- **`failed`**:
  - `stage` must not be `"complete"`; no raw bodies; non-empty `reason` or at least one `"error"` diagnostic required.

### Privacy & Exclusion Guarantees

Requests and responses never carry:
- `declared_diagnostic`, `declared_diagnostics`, `reject_tokens`, `target_overrides`, `bound_target`, `check_only`, `no_expected`
- `expected`, `expected_bytes`, `canonical`, `reconstructed`, `judged`, `outcome_kind`, `reject_checks`
- pre-normalized output, source passthrough fallbacks, or localized prose (`message`, `help`)

### Independent Rust Reference Control

`export_reference_responses` exports A6 `BaselineResultRow` entries directly into this exact transport:
- Reads raw `raw_program` / `raw_test` blobs from `snapshot_dir` with symlink-escape rejection and SHA-256 + byte-length verification.
- Strips all judged verdicts, expected tokens, reconstructed documents, canonical outputs, and judge-authored reasons.
- Handles `test_only` cases as full `emitted` responses when A3 genuinely emitted `raw_test` with passing `test_flags`.

---

## 6. Bounds & Limits (`ProtocolLimits`)

| Constant | Default | Purpose |
| --- | ---: | --- |
| `PROTOCOL_SCHEMA_VERSION` | `1` | Exact required schema version |
| `MAX_RECORD_BYTES` | `16 MiB` | Hard cap on any serialized JSONL line (bounded streaming read) |
| `MAX_BODY_BYTES` | `4 MiB` | Hard cap on any single input file or emitted section body |
| `MAX_BATCH_CASES` | `100,000` | Hard cap on cases per batch |
| `MAX_DIAGNOSTICS_PER_CASE` | `1,024` | Hard cap on `source_diagnostics + post_source_diagnostics` |
| `MAX_FIELD_BYTES` | `64 KiB` | Hard cap on metadata strings and diagnostic argument values |
| `MAX_PATH_BYTES` | `4,096` | Hard cap on `case_id`, `logical_path`, and `relative_input_path` |

---

## 7. Failure Semantics

Every violation returns `Err(String)` (fail closed):

| Invalid condition | Rejected by |
| --- | --- |
| Symlink escape outside suite root, library home, inputs root, or snapshot dir | `export_batch_workspace`, `read_verified_input_bytes`, `export_reference_responses` |
| Absolute paths, `..`, `.`, `\`, NUL, empty segments, non-`.fab` paths | request/response validation & workspace export |
| Oversized record, body, case count, diagnostic count, or metadata field | bounded reader & validators |
| Malformed JSON, invalid UTF-8, CR bytes, empty line | bounded JSONL readers |
| Incomplete write (missing trailing `\n`) | bounded JSONL readers |
| Missing terminal `end` record or trailing line after `end` | request/response readers |
| Stale input digest (`original_sha256` mismatch) or stale `library_context_sha256` | workspace export, input reader, response validator |
| Duplicate `case_id`, `logical_path`, or `relative_input_path` | request/response validators & control exporter |
| Extra unknown/forbidden/oracle field at any nesting depth | JSON key allow-list & `deny_unknown_fields` |
| Extra response not in request batch or missing response for requested case | response reconciliation |
| Locale mismatch, provider mismatch, substituted output, incomplete A6 flags, `+++ ` framing passthrough | response validator |

---

## 8. Data-Only Example (`#5006`)

The following minimal JSONL snippet illustrates the wire shape using pure placeholder metadata (real digests, bytes, and `batch_digest` values are emitted by `export_batch_workspace` and `export_reference_responses`).

### Request stream (`requests.jsonl`)

```jsonl
{"kind":"case","schema":1,"case_id":"case/example/a.fab","logical_path":"corpus/reference/case/example/a.fab","original_sha256":"0000000000000000000000000000000000000000000000000000000000000000","locale":"en","relative_input_path":"case/example/a.fab","library_context_sha256":"1111111111111111111111111111111111111111111111111111111111111111","section_roles":{"has_program":true,"has_test_section":false,"test_only":false}}
{"kind":"case","schema":1,"case_id":"case/example/b.fab","logical_path":"corpus/reference/case/example/b.fab","original_sha256":"2222222222222222222222222222222222222222222222222222222222222222","locale":"la","relative_input_path":"case/example/b.fab","library_context_sha256":"1111111111111111111111111111111111111111111111111111111111111111","section_roles":{"has_program":false,"has_test_section":true,"test_only":true}}
{"kind":"end","schema":1,"case_count":2,"manifest_sha256":"3333333333333333333333333333333333333333333333333333333333333333","library_context_sha256":"1111111111111111111111111111111111111111111111111111111111111111","batch_digest":"4444444444444444444444444444444444444444444444444444444444444444"}
```

### Response stream (`responses.jsonl`, reordered)

```jsonl
{"kind":"response","schema":1,"case_id":"case/example/b.fab","logical_path":"corpus/reference/case/example/b.fab","original_sha256":"2222222222222222222222222222222222222222222222222222222222222222","locale":"la","provider":{"name":"native_faber","version":"0.0.0","revision":"placeholder"},"provenance":{"library_context_sha256":"1111111111111111111111111111111111111111111111111111111111111111","effective_locale":"la","generator_substituted":false,"lane":"native_worker"},"outcome":"unsupported","stage":"prepare","source_diagnostics":[],"post_source_diagnostics":[],"reason":"test_only section emission not yet enabled"}
{"kind":"response","schema":1,"case_id":"case/example/a.fab","logical_path":"corpus/reference/case/example/a.fab","original_sha256":"0000000000000000000000000000000000000000000000000000000000000000","locale":"en","provider":{"name":"native_faber","version":"0.0.0","revision":"placeholder"},"provenance":{"library_context_sha256":"1111111111111111111111111111111111111111111111111111111111111111","effective_locale":"en","generator_substituted":false,"lane":"native_worker"},"outcome":"source_error","stage":"source_analysis","source_diagnostics":[{"severity":"error","phase":"parse","code":"E0001","diagnostic_id":"expected_expression","issue":null,"args":[],"span":{"start":0,"end":1},"line":1}],"post_source_diagnostics":[]}
{"kind":"end","schema":1,"response_count":2,"manifest_sha256":"3333333333333333333333333333333333333333333333333333333333333333","library_context_sha256":"1111111111111111111111111111111111111111111111111111111111111111","provider":{"name":"native_faber","version":"0.0.0","revision":"placeholder"}}
```

(When an outcome is `"emitted"`, `stage` is `"complete"`, `reason` is omitted, and the applicable `program_flags`/`raw_program` and/or `test_flags`/`raw_test` fields carry the verified raw emitted bytes and SHA-256 digest.)
