# Charon Import Workflow (Library Authors)

End-to-end guide for extracting a pinned Rust API slice into structured LLBC JSON, importing it offline into a standalone Faber library package, verifying it with `faber check --lower`, executing native CLIF binaries without Rust or Charon present, comparing upstream revisions, and eventually handing ownership to `#23`.

See [`SUPPORTED_SUBSET.md`](SUPPORTED_SUBSET.md) for the measured support matrix and refusal list, and [`matrix.json`](matrix.json) for the machine-readable rollup cross-checked by `tools/charon-diff/tests/workflow_replay_test.fab`.

## Toolchain Requirements by Stage

| Stage | Rust (`rustc` / `cargo`) | Charon (`0.1.343`) | Faber (`faber` / `fsh`) | Host C Linker (`cc`) | Network |
| --- | :---: | :---: | :---: | :---: | :---: |
| 1. Pinned extraction (`fixtures/charon/src/extract.fab`, `tools/charon-extract/`) | **Required** (`nightly-2026-11-25`) | **Required** (`nightly-2026.12.19`) | **Required** | Required by Cargo | Optional (`--offline` with pinned lockfile) |
| 2. Offline import (`tools/charon-import/`) | Not needed | Not needed | **Required** | Not needed | **Offline** |
| 3. Generated-package check (`faber check --lower`) | Not needed | Not needed | **Required** | Not needed | **Offline** |
| 4. Native CLIF execution (`faber build --target clif` + consumer binary) | Not needed | Not needed | **Required** | **Required** | **Offline** |
| 5. Revision comparison (`revision_diff.fab` across saved packages) | Not needed | Not needed | **Required** | Not needed | **Offline** |
| Optional: Rust bootstrap verification (`faber emit --target rust`) | **Required** (`rustc`) | Not needed | **Required** | Required by `rustc` | **Offline** |

> **Pinned extraction reference:** Charon `0.1.343 (a6031c2cc17e5e9612bcaa7257c715e2d3d49a61)` (`nightly-2026.12.19`), Rust `nightly-2026-11-25` (`rustc 1.102.0-nightly (739adecd4 2026-11-24)`), target `aarch64-apple-darwin` (64-bit pointer width), `-C overflow-checks=yes`. Canonical large-crate profile: `charon-clean` (`tools/charon-extract/src/profile.fab`).

## Stage 1 — Pinned Extraction (Online or Offline Lockfile)

Extraction is strictly opt-in and separate from `charon-import`. It produces a normalized, source-stripped, path-redacted replay LLBC JSON file plus a companion `schema_version = "1"` provenance record.

### Extract with `fixtures/charon/src/extract.fab`

```sh
fsh fixtures/charon/src/extract.fab \
  --crate-dir fixtures/charon/scalar \
  --out-llbc /tmp/scalar.llbc.json \
  --out-record /tmp/scalar.provenance.json \
  --root charon_scalar_fixture::add_pair \
  --root charon_scalar_fixture::clamp_u8 \
  --overflow-checks on \
  --mir elaborated \
  --notice-origin "First-party synthetic fixture; Apache-2.0 OR MIT"
```

### Canonical clean profile for large crates (`charon-clean`)

For crate-scale extraction, use the codified `charon-clean` profile in `tools/charon-extract` instead of `--preset aeneas` (which causes exponential control-flow block duplication) or `--opaque` on foreign crates whose enums are pattern-matched (which causes `has_errors: true` opaque-discriminant warnings). Foreign function bodies remain opaque by default while matched foreign enum types remain transparent:

```sh
fsh tools/charon-extract/src/main.fab profile charon-clean
# charon cargo --sysroot default --no-code-duplication --no-doc-comments \
#   --hide-marker-traits --hide-allocator --erase-body-lifetimes \
#   --treat-box-as-builtin --reconstruct-matches --reconstruct-fallible-operations \
#   --reconstruct-panic-calls --reconstruct-asserts --consts values \
#   --mir elaborated --format json -- --lib
```

### Bound extraction wall time, RSS, and output size with `tools/charon-extract`

```sh
fsh tools/charon-extract/src/main.fab run \
  --out /tmp/bounded.llbc.json \
  --report /tmp/extraction-report.json \
  --profile charon-clean \
  --cwd crates/radix-kir-math \
  --max-seconds 180 \
  --max-rss-mib 4096 \
  --max-output-bytes 134217728 \
  --poll-interval-ms 50 \
  -- --locked
```

Forward additional Charon options (such as `--start-from <item>`, `--mono`, or `--include '<core-helper>'`) via repeatable `--arg <val>`, and additional Cargo arguments after `--`. Do **not** pass `--ullbc` — `charon-import` rejects unstructured LLBC at `stage: "validate"`, `reason: "unstructured_llbc_unsupported"`.

> **Legacy replay-fixture encoding:** `charon-clean` omits `--no-dedup-serialized-ast` so large crate extractions stay compact (`Value`/`Shared` deduplicated AST nodes). Existing `tools/charon-import/src/validate.fab` replay-fixture checks still require `--no-dedup-serialized-ast` (`Untagged` encoding) until deduplicated-AST ingestion lands; add `--arg --no-dedup-serialized-ast` only when producing a legacy replay fixture for `fixtures/charon/`.

See [`fixtures/charon/README.md`](../../fixtures/charon/README.md) and [`tools/charon-extract/README.md`](../charon-extract/README.md) for digest semantics, stop reasons, and polling limitations.

## Stage 2 — Offline Import (`tools/charon-import/`)

Everything from Stage 2 onward runs **100% offline with zero Rust and zero Charon**.

### Direct executable CLIs (`main.fab`, `calendar_import.fab`)

Inspect any pinned LLBC fixture without creating `--dest`:

```sh
fsh tools/charon-import/src/main.fab inspect \
  --input fixtures/charon/scalar/scalar.llbc.json \
  --root charon_scalar_fixture::add_pair \
  --root charon_scalar_fixture::clamp_u8 \
  --dest /tmp/unused-inspect-dest \
  --record fixtures/charon/scalar/scalar.provenance.json
```

Import the pinned `time-core 0.1.9` calendar slice into a fresh directory:

```sh
fsh tools/charon-import/src/calendar_import.fab \
  --input fixtures/charon/calendar/expanded.llbc.json \
  --record fixtures/charon/calendar/expanded.provenance.json \
  --root time_core::util::days_in_year \
  --export time_core::util::is_leap_year \
  --package-name time-core-calendar \
  --dest /tmp/time-core-calendar
```

### Specialized pure-Faber library modules (verified entry points)

Until `main.fab` unifies dispatch across every specialized lowering pass (see [`SUPPORTED_SUBSET.md#remaining-blockers`](SUPPORTED_SUBSET.md#remaining-blockers)), the specialized modules are importable pure-Faber libraries (no top-level `main { }`) exercised by their dedicated verification scripts. Because Faber forbids parent-directory imports (`E0570`) from scripts outside a package, each script stages `tools/charon-import/src/*.fab` into a disposable temp directory beside its driver.

| Module | Capability | Copyable Verification Command |
| --- | --- | --- |
| `src/hamming_import.fab` | Monomorphic `strsim::hamming` with `Chars` cursor adapter, `Option`/`Result` ADTs, and `NOTICE` preservation | `fsh tools/charon-diff/tests/hamming_validation_test.fab` |
| `src/lexer_import.fab` | `radix_lexer::scan::is_trojan_bidi_control` over all 1,112,064 Unicode scalars (CLIF + Rust bootstrap) | `fsh tools/charon-diff/tests/lexer_bidi_test.fab` |
| `src/alignment_import.fab` | `align_up_u32` / `align_up_u64` with explicit remainder-by-zero panic guards and `trapping<W>` | `fsh tools/charon-diff/tests/macho_alignment_test.fab` |
| `src/lower_closure.fab` | Zero-environment noncapturing closure receiver elision + capture refusals | `fsh tools/charon-import/tests/lower_closure_test.fab` |
| `src/elide_temps.fab` | Conservative single-use scalar temp elision (`23 → 15` bindings on calendar) | `fsh tools/charon-import/tests/elide_temps_test.fab` |
| `src/inventory.fab` | Multi-origin `NOTICE` preservation, 4-way ownership tracking, and `charon-inventory.json` | `fsh tools/charon-import/tests/inventory_test.fab` |

## Stage 3 — Generated-Package Verification (`faber check --lower`)

Verify the generated standalone library package with zero Rust/Charon on `PATH`:

```sh
faber check --lower /tmp/time-core-calendar
faber check --lower /tmp/time-core-calendar/src/generated.fab
```

`calendar_import.fab` and `package_emit.emit_verified_package` already run `faber check --lower` inside a staging directory before atomically promoting to `--dest`, so a failed import leaves `--dest` absent or untouched.

## Stage 4 — Native CLIF Build & Execution

Place the generated library under a consumer's `[paths] library_home = "libhome"` and build with `faber build --target clif`:

```toml
# /tmp/calendar-consumer/faber.toml
[package]
name = "calendar-consumer"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"
library_home = "libhome"

[build]
kind = "bin"
target = "clif"

[locale]
locale = "en"
```

```faber
# /tmp/calendar-consumer/src/main.fab
+++ toml
locale = "en"

+++ faber
import from "norma:console"
import from "time-core-calendar:generated" let { days_in_year, is_leap_year }

main {
    console.out ⇇ "2024: leap=§ days=§\n"(is_leap_year(2024), days_in_year(2024))
}
```

```sh
mkdir -p /tmp/calendar-consumer/libhome
cp -R /tmp/time-core-calendar /tmp/calendar-consumer/libhome/time-core-calendar
faber check --lower /tmp/calendar-consumer
faber build --target clif --out-dir /tmp/calendar-consumer-out /tmp/calendar-consumer
/tmp/calendar-consumer-out/calendar-consumer
```

Expected output: `2024: leap=true days=366`.

> **Multi-file generated libraries:** For packages with sibling modules beside `src/generated.fab` (such as `strsim-hamming` with `src/adts.fab` and `src/adapters/chars_cursor_adapter.fab`), see `tools/charon-diff/tests/hamming_validation_test.fab` for staging those modules into `src/<pkg>/` while the `library_home` intra-package sibling import issue (`E0470`) remains open.

### Replay the full offline workflow & matrix cross-check

```sh
fsh tools/charon-diff/tests/workflow_replay_test.fab
```

That harness replays Stage 2–5 inside a fresh temp directory, explicitly verifies `rustc`, `cargo`, and `charon` are absent from `PATH` when checking/building/running the native CLIF consumer, checks deliberate failure detection, and asserts every count in [`matrix.json`](matrix.json) and [`SUPPORTED_SUBSET.md`](SUPPORTED_SUBSET.md) matches live `stage_report.fab` output.

## Stage 5 — Revision Comparison (`revision_diff.fab`)

Always re-import a new upstream revision into a **separate** fresh directory and compare it against the previous package without mutating either:

```sh
# Import revision 2 (time-core 0.1.8) into a fresh directory
fsh tools/charon-import/src/calendar_import.fab \
  --input fixtures/charon/calendar-rev2/expanded.llbc.json \
  --record fixtures/charon/calendar-rev2/expanded.provenance.json \
  --root time_core::util::days_in_year \
  --export time_core::util::is_leap_year \
  --package-name time-core-calendar \
  --dest /tmp/time-core-calendar-rev2

# Replay full two-revision diff, conflict guard, adapter preservation, and rev2 parity
fsh tools/charon-import/tests/revision_diff_test.fab
```

`revision_diff.compare_revisions(prev_dir, cand_dir, opts)` compares files, SHA-256 digests, public signatures, upstream notices, adapter identities, tool settings, item mappings, and newly unresolved dependencies. `revision_diff.check_apply_guard(report)` refuses to apply whenever conflicts or newly unresolved dependencies exist.

## Local Adapter Ownership & Re-Import Safety

`tools/charon-import/src/inventory.fab` records a 4-way ownership model in `charon-inventory.json`:

| Ownership | Typical Paths | On Re-Import | If Locally Edited |
| --- | --- | --- | --- |
| `generated` | `faber.toml`, `src/generated.fab` (and generated `src/adts.fab`) | Replaced only in a fresh candidate directory; diffed by SHA-256 | Flagged as `local_edit_to_generated_file` (or `local_delete_of_generated_file`); `safe_to_apply = false` |
| `notice` | `notices/*.txt` (verbatim upstream `NOTICE` / license text) | Verified by SHA-256 digest and preserved verbatim | Flagged as `local_edit_to_notice_file`; `safe_to_apply = false` |
| `adapter` | `src/adapters/*` | **Preserved untouched**; identity/version changes reported separately | Survives re-import cleanly (no conflict) |
| `user` | `README.md`, handwritten modules, tests, local notes | **Preserved untouched** | Survives re-import cleanly (no conflict) |

## One-Time Migration Handoff to `#23`

When one-time migration completes and ownership moves from `charon-import` to hand-maintained Faber source under `#23`, `revision_diff.migration_handoff_plan()` emits this exact disposition table (`regenerate_after_handoff = false` for every row):

| Path Pattern | Current Ownership | `#23` Disposition | Regenerate After Handoff? | Rationale |
| --- | --- | --- | :---: | --- |
| `src/generated.fab` | `generated` | `become_hand_maintained` | No | Generated Faber source becomes normal hand-maintained source code. |
| `faber.toml` | `generated` | `become_hand_maintained` | No | Package manifest becomes normal hand-maintained project configuration. |
| `src/adapters/*` | `adapter` | `retain_or_absorb` | No | Handwritten adapters remain normal Faber modules or are absorbed into native package code; never overwritten. |
| `notices/*.txt` | `notice` | `retain_permanently` | No | Verbatim upstream `NOTICE` and license attribution files must be retained permanently for provenance compliance. |
| `charon-inventory.json` | `metadata` | `archive_stop_regenerating` | No | Importer ownership inventory may be archived for historical provenance audit and no longer regenerated. |
| `import-report.json` | `metadata` | `archive_stop_regenerating` | No | Importer run report may be archived as migration evidence and no longer regenerated. |
| `README.md` / user files | `user` | `retain_permanently` | No | User-owned documentation and edits are always preserved untouched. |
