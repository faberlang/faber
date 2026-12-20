# Charon Refusal & Boundary Control Fixture (Issue #454)

Minimal, zero-dependency, offline Rust crate (`charon_controls_fixture`) and
its pinned Charon `0.1.343` normalized LLBC artifact for exercising overflow,
width-sized shift, out-of-bounds indexing, mutation-before-failure,
interior-mutability aliasing, and observable-`Drop` controls.

## Files

| File | Purpose |
| --- | --- |
| `Cargo.toml` | Standalone Rust crate manifest (`edition = "2021"`, zero dependencies) |
| `Cargo.lock` | Pinned offline lockfile for reproducible `charon cargo -- --locked --offline` extraction |
| `src/lib.rs` | Seven synthetic control functions covering admitted checked/wrapping arithmetic and refused shapes |
| `controls.llbc.json` | Normalized, source-stripped, path-redacted, sorted-key compact LLBC JSON (`250,633` bytes, `< 256 KiB`) |
| `provenance.json` | Companion `schema_version = "1"` extraction provenance record |

## Control Functions

| Function | Purpose |
| --- | --- |
| `checked_add_u32(a, b)` | `a + b` under `-C overflow-checks=yes` (traps on overflow; lowered to `trapping<u32>` by `lower_checked_arith`) |
| `wrapping_add_u32(a, b)` | `a.wrapping_add(b)` (wraps cleanly to `0` on `u32::MAX + 1`) |
| `shift_left_u32(x, s)` | `x << s` width-sized shift control (`s = 32`, `s = 33`) |
| `index_array(xs, i)` | `xs[i]` fixed-size array indexing control (`i = 4` out of bounds) |
| `mutate_before_panic(slot)` | Mutates `*slot = 99` before overflowing `*slot + u32::MAX` |
| `aliased_collection(first, second)` | Two shared `&Cell<[u32; 2]>` handles aliasing one collection |
| `observable_drop(log)` | Constructs `Guard<'a>` whose `Drop` mutates `*self.log` |

## Regeneration

Run from the repository root:

```sh
fsh fixtures/charon/src/extract.fab \
  --crate-dir fixtures/charon/controls \
  --out-llbc fixtures/charon/controls/controls.llbc.json \
  --out-record fixtures/charon/controls/provenance.json \
  --root charon_controls_fixture::checked_add_u32 \
  --root charon_controls_fixture::wrapping_add_u32 \
  --root charon_controls_fixture::shift_left_u32 \
  --root charon_controls_fixture::index_array \
  --root charon_controls_fixture::mutate_before_panic \
  --root charon_controls_fixture::aliased_collection \
  --root charon_controls_fixture::observable_drop \
  --overflow-checks on \
  --mir elaborated \
  --notice-origin "First-party synthetic control fixture in faberlang/faber (fixtures/charon/controls); Apache-2.0 OR MIT"
```

## Verification

```sh
fsh tools/charon-diff/tests/refusal_controls_test.fab
```
