# Charon Structs Fixture (Issue #659)

Zero-dependency, offline Rust fixture (`charon_structs_fixture`, Apache-2.0 OR
MIT) extracted with pinned Charon `0.1.343` (`--mir elaborated`, `--format json`,
`-C overflow-checks=yes`) for pure-Faber concrete struct, nested aggregate, and
field projection lowering.

## Included Types & Functions

- **Named struct with reserved Faber keyword field:** `Point { x: i32, y: i32, from: i32 }`
- **Tuple struct:** `Size(u32, u32)`
- **Nested struct:** `Rect { origin: Point, size: Size }`
- **Unit struct:** `Marker`
- **Functions:**
  - `make_rect(x, y, from, w, h) -> Rect`
  - `rect_summary(r: Rect) -> i32`
  - `translate_and_resize(r: Rect, dx: i32, new_h: u32) -> Rect`
  - `swap_point_xy(p: Point) -> Point`
  - `id_marker(m: Marker) -> Marker`
- **Negative controls (must fail closed during lowering):**
  - `RawBits` (`union` -> `unsupported_union_type`)
  - `WithRawPtr` (raw pointer field -> `unsupported_field_type`)
  - `WithCell` (`core::cell::Cell<u32>` field -> `shared_mutation`)
  - `UnsizedTail` (unsized `[u8]` tail field -> `unsized_struct_field`)

## Regeneration

Run from the repository root:

```sh
fsh fixtures/charon/src/extract.fab \
  --crate-dir fixtures/charon/structs \
  --out-llbc fixtures/charon/structs/structs.llbc.json \
  --out-record fixtures/charon/structs/provenance.json \
  --root charon_structs_fixture::make_rect \
  --root charon_structs_fixture::rect_summary \
  --root charon_structs_fixture::translate_and_resize \
  --root charon_structs_fixture::swap_point_xy \
  --root charon_structs_fixture::id_marker \
  --root charon_structs_fixture::neg_union \
  --root charon_structs_fixture::neg_raw_ptr \
  --root charon_structs_fixture::neg_cell \
  --root charon_structs_fixture::neg_unsized \
  --overflow-checks on \
  --mir elaborated \
  --notice-origin "First-party synthetic fixture in faberlang/faber (fixtures/charon/structs); Apache-2.0 OR MIT"
```
