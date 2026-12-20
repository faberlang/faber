# Two-crate boundary fixture (`fixtures/charon/boundary`)

Pinned two-crate Rust fixture extracted with Charon `0.1.343` for `charon-import` crate-boundary stop lists and pre-imported Faber library bindings (Issue #664).

## Layout

- `crate_a/` — boundary dependency crate providing `Point`, `Direction`, `scale_add`, `clamp_i32`, `unmapped_secret`, and `mismatch_target`.
- `crate_b/` — consumer crate depending on `crate_a` and exposing:
  - `compute_score(base, bonus, factor)` — calls bound `crate_a::scale_add` and `crate_a::clamp_i32`
  - `call_unmapped(x)` — calls `crate_a::unmapped_secret` (absent from `boundary.json`; negative control for `boundary_unmapped_call`)
  - `call_mismatch(x, y)` — calls `crate_a::mismatch_target` (mismatched in `boundary_mismatch.json`; negative control for `boundary_signature_mismatch`)
- `crate_b.llbc.json` — normalized, path-scrubbed Charon `0.1.343` LLBC extraction of `crate_b`.
- `faber_lib/crate_a/` — handwritten pure-Faber library package implementing `crate_a` (`provider = "crate_a"`, module `crate_a:math`).
- `boundary.json` — declarative `charon-import-boundary-v1` manifest binding `crate_a` types/enums/functions to `crate_a:math`.
- `boundary_mismatch.json` — negative-control manifest with an intentionally mismatched signature for `crate_a::mismatch_target`.

## Reproduction

```sh
charon cargo --sysroot default --no-dedup-serialized-ast --no-doc-comments \
  --mir elaborated --format json \
  --start-from crate_b::compute_score \
  --start-from crate_b::call_unmapped \
  --start-from crate_b::call_mismatch \
  --dest-file crate_b.raw.llbc.json -- -p crate_b
```
