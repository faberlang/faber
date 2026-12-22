# Format 2 Canonical IR Conformance Vectors

Language-neutral conformance vectors for [`docs/design/ir-format-2-spec.md`](../ir-format-2-spec.md) (`[2, 0]`, `PROTOCOL_MAJOR = 2`). Both Rust (`radix-wire` / `radix-hir-fhir`) and Faber (`norma:sexp` / `norma:bfab` / `norma:hir`) implementations must pass every vector in [`manifest.json`](manifest.json) with identical validation outcomes.

## Positive vectors

- `valid-plain.hir.fab` — standalone plain HIR `.fab` document (`(format 2 0)`, `(requires ())`).
- `valid-rational.hir.fab` — standalone rational HIR `.fab` document (`(format 2 0)`, `(requires (rational-v1))`).
- `valid-minimal-bare.sexp` — minimal bare Format-2 payload without `.fab` wrapper.
- `valid-unknown-advisory-key.sexp` — forward-compatibility vector with an unknown advisory record field (`z-advisory-hint`) and unknown optional root section (`z-future-advisory-section`); readers must validate structural bounds and skip both without error.

## Negative vectors

- `invalid-missing-format.sexp` — missing `(format 2 0)` header.
- `invalid-unsupported-format.sexp` — `(format 3 0)` (`E1933`).
- `invalid-unsupported-revision.sexp` — `(format 2 1)` (`E1933`).
- `invalid-unsorted-keys.sexp` — record keys out of ascending UTF-8 byte order.
- `invalid-duplicate-keys.sexp` — duplicate key inside one record.
- `invalid-forbidden-meta.sexp` — forbidden `(meta ...)` bag.
- `invalid-unsupported-requires.sexp` — unadvertised `future-feature-v1` tag (`E1979` pre-body refusal).
- `invalid-unsorted-requires.sexp` — unsorted tags inside `(requires (...))`.

## BFAB v1 packing & acceptance thresholds

- **TOC `tier_schema_version` packing:** `(format << 16) | revision` (`[2, 0]` → `0x0002_0000` = `131072`; legacy `169` → `0x0000_00A9` = `169`).
- **Fixed `item_index` seek offsets:** `item_index[1]` = `(format 2 0)`, `item_index[5]` = `(requires (...))`, `item_index[8]` = first root section.
- **Benchmark acceptance gates (release build on representative corpus):**
  - BFAB payload size `<= 0.65x` pretty Format-2 text size.
  - Pretty Format-2 text size `<= 1.35x` legacy schema 169 text size.
  - BFAB encode and decode each `<= 15 ms` per 100 KiB of text payload.
