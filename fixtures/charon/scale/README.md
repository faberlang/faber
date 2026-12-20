# Charon Scale Measurements (Issue #465, Epic #430)

Repeatable, opt-in measurement harness comparing Charon `0.1.343` extraction modes on a pinned emitter-sized Rust library target (`crates/radix-hir-faber`, `-p radix-hir-faber --lib`) alongside a small control crate (`fixtures/charon/scalar`), keeping extraction metrics strictly separate from offline importer inspection metrics.

No raw LLBC dumps are committed. Bulk outputs and temporary `CARGO_TARGET_DIR` directories live outside the repository and are cleaned up on exit unless `--keep-work-dir` is passed.

## Files

| File | Purpose |
| --- | --- |
| `measure_scale.fab` | Standalone pure-Faber runner (`#!/usr/bin/env fsh`) invoking `tools/charon-extract/src/main.fab` for bounded extraction and `tools/charon-import/src/main.fab` separately for bounded inspection |
| `verify_scale_receipt.fab` | Fast offline verifier checking `measurements.json` schema, equal budgets across modes, decline diagnostics, forced-stop receipt, size budget (`< 256 KiB`), path hygiene, and a tiny `charon-import` control replay |
| `measurements.json` | Compact (`27,536` byte) sorted-key JSON receipt of the recorded run below |

## Pinned Environment & Budgets

- **Revision:** `1a481c85c8f0bcf8d861bea688fc7aff60427b3b`
- **Charon:** `0.1.343 (a6031c2cc17e5e9612bcaa7257c715e2d3d49a61)` (release tag `nightly-2026.12.19`)
- **Rust:** `nightly-2026-11-25` (`rustc 1.102.0-nightly (739adecd4 2026-11-24)`)
- **Target / Host:** `aarch64-apple-darwin` / `Darwin arm64`
- **Base Charon flags:** `cargo --sysroot default --no-dedup-serialized-ast --no-doc-comments --mir elaborated --format json` (plus `--no-code-duplication` or `--ullbc`)
- **Extraction budgets (all comparison runs):** `--timeout-ms 120000`, `--max-rss-mib 4096`, `--max-output-bytes 536870912` (`512 MiB`), `--poll-interval-ms 50`
- **Inspection budgets (all comparison runs):** `--max-bytes 67108864` (`64 MiB`), `--max-depth 256`, `--timeout-ms 60000`, `--max-rss-mib 4096`
- **Forced low-budget stop:** `--max-output-bytes 16777216` (`16 MiB`) on `radix_hir_faber::module::FaberCodegen::generate` (default structured LLBC)

## Measured Results

All sizes are decimal bytes (with MiB in parentheses where helpful). RSS is sampled process-group RSS (`ps -axo pid=,pgid=,stat=,rss=`, KiB × 1024).

### 1. Extraction & Structure (Separate from Importer Inspection)

| Suite / Scope | Cache | Mode | Output Bytes | Wall (ms) | Peak RSS (MiB) | Stop Reason | Fun (Ok / Err) | Types | Globals | Local / Opaque / Intr | Stmts | Loops | Switches | Blocks |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `scalar_control` (`add_pair`, `clamp_u8`) | cold | `default_structured` | 68,043 | 547 | 130.0 | `completed` | 7 (6 / 1) | 3 | 1 | 2 / 3 / 1 | 45 | 0 | 2 | — |
| `scalar_control` | warm | `default_structured` | 68,043 | 182 | 16.5 | `completed` | 7 (6 / 1) | 3 | 1 | 2 / 3 / 1 | 45 | 0 | 2 | — |
| `scalar_control` | warm | `no_code_duplication` | 68,355 | 269 | 109.0 | `completed` | 7 (6 / 1) | 3 | 1 | 2 / 3 / 1 | 46 | 1 | 2 | — |
| `scalar_control` | warm | `ullbc` | 67,480 | 185 | 11.3 | `completed` | 7 (6 / 1) | 3 | 1 | 2 / 3 / 1 | 35 | — | 2 | 12 |
| `radix_hir_faber::module::empty_presentation` | cold | `default_structured` | 4,896,137 (4.7 MiB) | 19,799 | 1,869.6 | `completed` | 12 (4 / 8) | 146 | 2 | 1 / 3 / 0 | 4 | 0 | 0 | — |
| `radix_hir_faber::module::empty_presentation` | warm | `default_structured` | 4,896,137 (4.7 MiB) | 767 | 438.9 | `completed` | 12 (4 / 8) | 146 | 2 | 1 / 3 / 0 | 4 | 0 | 0 | — |
| `radix_hir_faber::module::empty_presentation` | warm | `no_code_duplication` | 4,896,137 (4.7 MiB) | 760 | 436.9 | `completed` | 12 (4 / 8) | 146 | 2 | 1 / 3 / 0 | 4 | 0 | 0 | — |
| `radix_hir_faber::module::empty_presentation` | warm | `ullbc` | 4,895,972 (4.7 MiB) | 760 | 427.6 | `completed` | 12 (4 / 8) | 146 | 2 | 1 / 3 / 0 | 1 | — | 0 | 3 |
| `radix_hir_faber::module::FaberCodegen::generate` | warm | `default_structured` | 367,246,633 (350.2 MiB) | 3,340 | 606.3 | `completed` | 1,846 (1,521 / 325) | 626 | 1,435 | 900 / 619 / 2 | 220,026 | 151 | 5,869 | — |
| `radix_hir_faber::module::FaberCodegen::generate` | warm | `no_code_duplication` | 259,962,083 (247.9 MiB) | 3,076 | 603.8 | `completed` | 1,846 (1,521 / 325) | 626 | 1,435 | 900 / 619 / 2 | 111,405 | 1,251 | 2,398 | — |
| `radix_hir_faber::module::FaberCodegen::generate` | warm | `ullbc` | 240,797,395 (229.6 MiB) | 2,809 | 602.5 | `completed` | 1,846 (1,521 / 325) | 626 | 1,435 | 900 / 619 / 2 | 80,701 | — | 2,093 | 20,926 |

`empty_presentation` is type-heavy (146 type declarations, 4 structured statements), so all three modes emit nearly identical byte counts. On `FaberCodegen::generate` (control-flow-heavy):

- `--no-code-duplication` reduces output bytes by **29.2%**, statements by **49.4%**, and `Switch` nodes by **59.1%**, at the cost of **8.28× more `Loop` wrappers** (`151` → `1,251`). Peak extraction RSS is essentially unchanged (`606.3` vs `603.8 MiB`) and wall time drops slightly (`3,340` → `3,076 ms`).
- `--ullbc` saves only **5.2 percentage points** more raw bytes than `--no-code-duplication` (`247.9` → `229.6 MiB`) and **13.9 percentage points** more statements (`111,405` → `80,701`) while discarding structured control flow (`20,926` basic blocks).
- On the tiny `scalar_control` fixture, `--no-code-duplication` slightly *increases* size (`+312` bytes, `+1` statement, `+1` synthetic loop).

### 2. Importer Inspection (`tools/charon-import/src/main.fab inspect`)

| Suite / Scope | Cache | Mode | Input Bytes | Status | Exit | Wall (ms) | Peak RSS (MiB) | Max Depth | Decline Stage / Reason |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `scalar_control` | cold | `default_structured` | 68,043 | `accepted` | 0 | 1,353 | 163.7 | 42 | — |
| `scalar_control` | warm | `default_structured` | 68,043 | `accepted` | 0 | 1,332 | 163.6 | 42 | — |
| `scalar_control` | warm | `no_code_duplication` | 68,355 | `accepted` | 0 | 1,366 | 164.4 | 42 | — |
| `scalar_control` | warm | `ullbc` | 67,480 | `declined` | 65 | 1,332 | 161.9 | — | `validate` / `unstructured_llbc_unsupported` |
| `empty_presentation` | cold | `default_structured` | 4,896,137 | `accepted` | 0 | 14,975 | 2,366.5 | 73 | — |
| `empty_presentation` | warm | `default_structured` | 4,896,137 | `accepted` | 0 | 15,080 | 2,324.8 | 73 | — |
| `empty_presentation` | warm | `no_code_duplication` | 4,896,137 | `accepted` | 0 | 14,946 | 2,377.1 | 73 | — |
| `empty_presentation` | warm | `ullbc` | 4,895,972 | `declined` | 65 | 14,512 | 2,209.7 | — | `validate` / `unstructured_llbc_unsupported` |
| `FaberCodegen::generate` | warm | `default_structured` | 367,246,633 | `declined` | 65 | 1,117 | 154.6 | — | `intake` / `file_too_large` |
| `FaberCodegen::generate` | warm | `no_code_duplication` | 259,962,083 | `declined` | 65 | 1,104 | 153.5 | — | `intake` / `file_too_large` |
| `FaberCodegen::generate` | warm | `ullbc` | 240,797,395 | `declined` | 65 | 1,195 | 153.9 | — | `intake` / `file_too_large` |

Two practical bottlenecks stand out:

1. **Importer memory dominates on accepted multi-MiB files.** Inspecting `empty_presentation` (`4.7 MiB` JSON) took `~15.0 s` and `~2.2–2.38 GiB` sampled peak RSS (`~500×` raw JSON byte size) inside `fsh` / `norma:json` + declaration indexing. By contrast, `fs.byte_length` rejected `FaberCodegen::generate` (`230–350 MiB`) in `~1.1 s` at `~154 MiB` RSS without reading the file into memory.
2. **All three `FaberCodegen::generate` outputs exceed the default `64 MiB` importer cap.** Keeping `--max-bytes` enforced by default prevents OOM runs until the importer uses streaming or compact binary/native-backed indexing.

### 3. Forced Low-Budget Stop Receipt

| Scope | Budget (`max_output_bytes`) | Observed Bytes | Wall (ms) | Peak RSS (MiB) | Stop Reason | Exit | Usable | Retry | Group Cleaned | Unusable Marker | Inspection |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- | --- | --- | --- |
| `FaberCodegen::generate` (warm, `default_structured`) | 16,777,216 (16 MiB) | 46,137,313 (44.0 MiB) | 2,814 | 595.9 | `output_size_limit` | 125 | `false` | `false` | `true` | `true` | skipped (`invoked: false`) |

Note the polling overshoot (`44.0 MiB` observed vs `16 MiB` budget at `--poll-interval-ms 50`), consistent with `charon-extract`'s documented `hard_limits_enforced: false` sampled monitoring model.

## Recommendation

- **Keep `default_structured`** (`--no-dedup-serialized-ast --no-doc-comments --mir elaborated --format json`) as the default for pinned fixtures and current `charon-import` compatibility. On small inputs it avoids synthetic loop overhead and matches existing provenance contracts.
- **Evaluate opt-in `--no-code-duplication`** for larger emitter-sized extractions *once* the downstream translator supports forward-break-from-`loop` control flow: it cuts `FaberCodegen::generate` output bytes by **29.2%** and statements by **49.4%** with no RSS penalty.
- **Do not adopt `--ullbc`** for `charon-import`: it saves only **5.2%** more bytes than `--no-code-duplication`, loses structured control flow, and is explicitly declined at `stage: "validate"`, `reason: "unstructured_llbc_unsupported"`.
- **Keep explicit `--max-bytes` / process-group limits mandatory** and prioritize lower-memory JSON intake/indexing before raising the `64 MiB` importer cap for emitter-sized inputs.

## Reproduction & Verification

Run from the repository root (requires `fsh`, `faber`, `python3`, `charon 0.1.343`, and `rustup` toolchain `nightly-2026-11-25`):

```sh
# Full measurement run (writes compact JSON only; cleans up temp LLBC/target dir)
fsh fixtures/charon/scale/measure_scale.fab \
  --out-report /tmp/charon-scale-measurements.json

# Fast control-only smoke run (fixtures/charon/scalar only)
fsh fixtures/charon/scale/measure_scale.fab \
  --control-only \
  --out-report /tmp/charon-scale-control.json

# Offline verification of the committed receipt + tiny charon-import control
fsh fixtures/charon/scale/verify_scale_receipt.fab

# Static checks
faber check --lower fixtures/charon/scale/measure_scale.fab
faber check --lower fixtures/charon/scale/verify_scale_receipt.fab
faber format --check fixtures/charon/scale
```

## Monitoring Method & Limitations

- Wall time, RSS, and output size are polled estimates from `tools/charon-extract/src/main.fab` at `--poll-interval-ms 50` (`hard_limits_enforced: false`). Short spikes between samples can exceed budgets briefly before termination (see forced stop above).
- RSS sums non-zombie processes matching the owned Unix PGID via `ps -axo pid=,pgid=,stat=,rss=` (`KiB * 1024`); shared pages may be double-counted.
- Structural counts (statements, blocks, loops, switches, local/opaque/intrinsic counts) are collected offline by a separate Python helper after extraction finishes so they are never mixed into extraction or importer timings.
- All single-process warm runs show short-lived sampling variance (for example `scalar_control` warm `no_code_duplication` sampled higher peak RSS during brief rustc startup than `default_structured`).
