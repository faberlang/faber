# Standardized Compiler Diagnostic Codes (`[EWI]nnnn`)

**Status:** approved 2026-12-01 (operator direction). This design note specifies the flat, fixed-width compiler diagnostic code standard replacing legacy multi-letter prefixes (`SEM010`, `PARSE001`, `CODEGEN001`, `TARGETLANE001`, …) and two-level `.issue` / `:issue` `snake_case` slugs across `radix`, `faber`, locale packs, and the conformance corpus.

## Motivation

Measured on `main` on 2026-12-01 with the now-deleted `scripta/diagnostic-census.py --strict` (Phase 6, `prior work`); the figures below are that historical snapshot, not a currently runnable workflow. Compiler diagnostics accumulated four structural problems:

1. **Inconsistent prefix lengths (2 to 10 characters):** Nineteen+ prefixes exist across `crates/` and `locale/en/pack.toml` — `IO` (2), `ADM`/`GAS`/`IMP`/`LEX`/`PKG`/`SEM` (3), `INFO`/`TOOL`/`WARN` (4), `DEFID`/`PARSE` (5), `ENGINE`/`LOCALE` (6), `CODEGEN` (7), `INTERNAL` (8), and `TARGETLANE` (10).
2. **Lopsided two-level buckets:** A few bucket codes absorbed hundreds of unrelated causes (`SEM010` carries 269 issues, `SEM011` carries 224, `SEM008` carries 203, `PARSE001` carries 170, `SEM016` carries 96), while 36 `WARNnnn` bucket codes carry only 39 issues total. Sixty-six bucket base rows in `locale/en/pack.toml` are never emitted bare at all.
3. **Mixed Latin and English in user-visible `snake_case` slugs:** Roughly 310 of the 1,617 issue rows mix Latin keywords into English slugs (for example `PARSE001:itera_binder_conversio_requires_name`, `CODEGEN001:reducta_carry_target_unsupported_not_yet`, `SEM018:answer_annotation_requires_functio`), alongside non-snake outliers (`PKG001:E_INVALID_ARGS`, `CODEGEN001:clif-subset`).
4. **Unregistered emit sites and `faber explain` friction:** Fifteen prefixes (`ADM001`, `CODEGEN002`–`006`, `DEFID001`, `IMP001`, `INTERNAL001`, `IO001`, `LOCALE001`, `PARSE052`, `TARGETLANE001`, `TOOL001`, `TOOL002`) are emitted directly from production Rust without entries in `locale/en/pack.toml`, and `faber explain SEM010` returns only a generic bucket sentence unless the caller already knows the exact `.issue` slug.

## Standard Specification

### 1. Code Format and Prefixes

Every compiler diagnostic has a fixed 5-character code matching `^[EWI][0-9]{4}$`:

| Prefix | Severity | Range | Live census count | Headroom |
| --- | --- | --- | ---: | ---: |
| `E` | `Severity::Error` | `E0001`–`E9999` | 1,669 (`E0001`–`E1669`) | 83.3% free |
| `W` | `Severity::Warning` | `W0001`–`W9999` | 66 (`W0001`–`W0066`) | 99.3% free |
| `I` | `Severity::Info` | `I0001`–`I9999` | 7 (`I0001`–`I0007`) | 99.9% free |

- **Three prefixes only (`E`, `W`, `I`):** Domain-specific prefixes (such as `K`, `P`, or `DEPR`) are deliberately avoided. Every prefix corresponds 1-to-1 with default `Severity`, while keeping the single-letter `[A-Z][0-9]{4}` shape cleanly extensible if a genuinely orthogonal namespace is ever needed.
- **No semantic meaning in numbers:** Codes are allocated in pure creation order per prefix (`E0001`, `E0002`, …). Numbers encode neither compiler phase (`DiagnosticPhase` remains a separate field) nor diagnostic category.
- **Immutability and retirement:** Mirroring `crates/radix-runtime-contract/src/fault_codes.rs`, once a code is published it is fixed forever and never edited or reused. When a diagnostic is removed (including when a deprecated feature is purged), its code moves to `RETIRED_DIAGNOSTIC_CODES`.

### 2. Pure 1-to-1 Flat Identity (Retire `.issue` Entirely)

Every distinct diagnostic receives its own `[EWI]nnnn` code. The two-level `CODE.issue` / `CODE:issue` model and all `snake_case` issue slugs are retired from every external and artifact surface:

- **Terminal output:** Expanded diagnostics display `error[E0412]: <localized message>` (with `warning[W0012]` / `info[I0001]`). Compact `--no-diagnostics` output displays `error[E0412] <file>:<line>`.
- **Named arguments preserved:** Structured `DiagnosticArg` facts (`name`, `expected`, `found`, `target`, …) remain unchanged for locale-pack template interpolation and structured tests; only the `"issue"` discriminator argument disappears.
- **`faber explain <code>`:** `faber explain E0412` (with `--diagnostics-locale` and `--json`) resolves directly to that diagnostic's exact message and help template with no dot-slug guessing. A CLI listing/browsing route exposes the flat lookup table directly.
- **Locale packs (`locale/<id>/pack.toml`):** Flatten from nested `[diagnostics.<CODE>.issues.<slug>]` to flat `[diagnostics.<E|W|I>nnnn]` tables (`message`, optional `help`). The nested `issues` table on `DiagnosticTemplate` is removed once migration completes.
- **Corpus headers:** Negative exemplars declare bare flat codes (`diagnostics = ["E0412"]`) instead of `CODE:issue`.

### 3. Central Registry in `radix-diagnostics`

A single central registry (`crates/radix-diagnostics/src/registry.rs`, Phase 2 / `prior work`) becomes the sole authority for compiler diagnostic identity:

- **`DiagnosticId` enum:** Clean English ASCII PascalCase Rust identifiers (Seam 2 compliant — no Latin stems leaking into internal identifiers). Compiler passes and unit tests assert typed `DiagnosticId` values rather than magic numeric strings.
- **`DIAGNOSTIC_CODES` table:** Static metadata rows (`id`, `code`, `severity`, plus extensible classification metadata) backed by `RETIRED_DIAGNOSTIC_CODES: &[&str]`.
- **Zero unregistered emit sites:** All 15 previously un-cataloged production Rust prefixes (`ADM001`, `CODEGEN002`–`006`, `DEFID001`, `IMP001`, `INTERNAL001`, `IO001`, `LOCALE001`, `PARSE052`, `TARGETLANE001`, `TOOL001`, `TOOL002`) fold into `DIAGNOSTIC_CODES`. Split-severity legacy codes such as `PARSE052` (emitted as both error and warning) separate cleanly into `E####` and `W####` entries.
- **Replacing string-suffix classification:** Consumers that currently classify diagnostics by `issue` string patterns (for example corpus target-refusal detection checking `_target_unsupported` / `_not_yet` in `crates/faber/src/commands/corpus.rs`, and `is_suggestion_error` checking `SEM001:unknown_identifier` / `SEM008:undefined_name` in `crates/radix-module/src/diagnostics/convert.rs`) switch to typed `DiagnosticId` matches or structured registry metadata.
- **Extensibility for deprecation & warning groups:** The registry entry shape is designed so companion language-evolution work (`prior work` / `prior work`) can attach warning-group bitsets (`deprecated`, `future-incompat`, `perf`, `style`) and `DeprecationSpec` metadata directly to `DiagnosticEntry` without introducing separate code prefixes or `CODE:issue` selectors. Severity promotion (for example `--deny` or an edition escalating a `W####` deprecation warning to `Severity::Error`) keeps the diagnostic's stable `W####` code while changing its emitted `Severity`.

### 4. Stage-1 Registry Gate

`scripta/check-diagnostic-registry.py` (added in Phase 2 / `prior work` and tightened in Phase 6 / `prior work`) enforces:

1. Every active and retired code matches `^[EWI][0-9]{4}$`.
2. Zero duplicate codes across `DIAGNOSTIC_CODES` and `RETIRED_DIAGNOSTIC_CODES`, and zero duplicate `DiagnosticId` variants.
3. Monotonic creation-order numbering per prefix (`0001..N` covered exactly by active ∪ retired).
4. Strict prefix↔severity agreement (`E` ↔ Error, `W` ↔ Warning, `I` ↔ Info).
5. Post-flip (Phase 6): exact 1-to-1 key parity between `DIAGNOSTIC_CODES` and `locale/{en,la}/pack.toml` (forbidding `[diagnostics.*.issues.*]` tables and legacy compiler prefixes, with only a temporary exemption for runtime `ERR001`–`ERR037`).

### 5. Run-Time Fault Codes (`ERR001`–`ERR037`)

Run-time fault codes in `crates/radix-runtime-contract/src/fault_codes.rs` (`ERR001`–`ERR037`, tracked by `prior work` and `docs/design/built-in-error-codes.md`) are **deliberately left untouched** during compiler diagnostic standardization so active `prior work` work (`prior work`–`prior work`) proceeds uninterrupted. Alignment of runtime fault codes to the unified single-letter + 4-digit format is tracked separately in `prior work` once `prior work` closes.

## Census Baseline (2026-12-01, historical)

The frozen initial allocation table is committed in `docs/design/diagnostic-code-allocation.tsv` (tab-separated `code`, `diagnostic_id`, `severity`, `old_code`, `old_issue`, `status`) and remains the allocation baseline. `scripta/check-diagnostic-registry.py` cross-checks the live registry against it by default (the explicit form is `--baseline docs/design/diagnostic-code-allocation.tsv`), failing when a registry entry is absent from the table and when a table row is absent from the registry. Allocating a code therefore means adding the row to both `crates/radix-diagnostics/src/registry.rs` and the table at the next monotonic number per prefix; a removed diagnostic moves to `RETIRED_DIAGNOSTIC_CODES` and `status = retired` instead of releasing its frozen `[EWI]nnnn` code for reuse.

The census tooling that seeded this table was deleted in Phase 6 (`prior work`). It was generated by `python3 scripta/diagnostic-census.py --strict --check-baseline` against `locale/en/pack.toml` and `crates/`; that command is historical and no longer exists:

| Category | Count | Notes |
| --- | ---: | --- |
| Total top-level codes in `locale/en/pack.toml` | 170 | 133 compiler codes + 37 deferred runtime `ERR001`–`ERR037` |
| Compiler leaf codes (no `.issues.*`) | 26 | Kept as-is (`LOCALE004`, `PARSE000`, `SEM003`, `WARN007`, …) |
| Compiler bucket base rows emitted bare | 41 | Kept (`CODEGEN001`, `INFO001`, `LOCALE002`, `PKG001`, `SEM001`, `WARN001`, …) |
| Compiler bucket base rows pruned (dead fallback-only) | 66 | Never emitted bare; pruned to avoid zombie codes |
| Compiler `.issues.*` rows in `locale/en/pack.toml` | 1,617 | Each receives a unique flat `[EWI]nnnn` code |
| Un-cataloged production Rust entries (15 prefixes) | 57 | Folded into registry (`ADM001`, `CODEGEN002`–`006`, `DEFID001`, `IMP001`, `INTERNAL001`, `IO001`, `LOCALE001`, `PARSE052`, `TARGETLANE001`, `TOOL001`, `TOOL002`) |
| Unclassified production emit sites | 0 | Verified by the 2026-12-01 `--strict` census |
| **Total initial `[EWI]nnnn` allocations** | **1,741** | **1,669 `E` + 65 `W` + 7 `I`** |

Verify the live registry (including parity with the committed baseline table) with the stage-1 gate:

```bash
python3 scripta/check-diagnostic-registry.py --baseline docs/design/diagnostic-code-allocation.tsv
```

## Rollout Plan (`prior work`, completed, kept as historical record)

Phases 1–6 landed; Phase 7 (runtime `ERRnnn` alignment) remains open. The census and codemod scripts listed below were deleted in Phase 6, so no step here is a currently runnable instruction.

To keep `main` green and minimize merge friction with concurrent PRs:

1. **Phase 1 (`prior work`):** This design note + `scripta/diagnostic-census.py` and fixture tests.
2. **Phase 2 (`prior work`):** Add `crates/radix-diagnostics/src/registry.rs` (`DiagnosticId`, `DIAGNOSTIC_CODES`, `RETIRED_DIAGNOSTIC_CODES`) and stage-1 `scripta/check-diagnostic-registry.py` gate (additive).
3. **Phase 3 (`prior work`):** Support flat `[EWI]nnnn` lookup in `LocalePack`, diagnostic renderer, corpus harness, and `faber explain` (additive).
4. **Phase 4 (`prior work`):** Migrate all compiler producers and catalogs onto typed `DiagnosticId` behind a single centralized compatibility bridge (incremental per-layer PRs).
5. **Phase 5 (`prior work`):** Run a deterministic registry-driven codemod (`scripta/migrate-diagnostic-codes.py`) to atomically flip all installed locale packs, corpus headers, Rust tests, emission output, and skills/docs to flat `[EWI]nnnn`.
6. **Phase 6 (`prior work`):** Delete `.issue` / `:issue` parsing, legacy prefix paths, and temporary census/codemod scripts; tighten static gates to enforce 1-to-1 `[EWI]nnnn` parity.
7. **Phase 7 (`prior work`, blocked on `prior work`):** Align runtime `ERRnnn` fault codes and remove the temporary `ERRnnn` static-gate exemption.

## Related Standards

- [`diagnostic-prose-style.md`](diagnostic-prose-style.md) — English prose baseline rules (`message` vs `help` separation, lowercase fragments, backtick quoting, `{placeholder}` usage) enforced by `scripta/check-diagnostic-prose-style.py`.
