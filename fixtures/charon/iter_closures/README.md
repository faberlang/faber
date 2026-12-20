# Charon Iterator Combinators & Read-Only Capturing Closures Fixture (Issue #666)

Zero-dependency, offline Rust fixture (`charon_iter_closures_fixture`, Apache-2.0
OR MIT) extracted with pinned Charon `0.1.343` (`--mir elaborated`, `--mono`,
`--format json`, `-C overflow-checks=yes`) for lowering non-escaping read-only
capturing closures and standard slice/vec/BTreeMap/BTreeSet iterator combinators.

## Artifacts

| File | Description |
| --- | --- |
| `Cargo.toml` | Zero-dependency offline Rust fixture crate (`charon_iter_closures_fixture`) |
| `Cargo.lock` | Pinned Cargo lockfile |
| `src/lib.rs` | Positive iterator combinator + read-only capture functions and negative controls |
| `pos_slice.llbc.json` | `has_item_id`, `all_above_min`, `find_first_above` (`.iter()`, `.any()`, `.all()`, `.find()`, `Option::map`) |
| `pos_collect.llbc.json` | `scale_and_filter_collect`, `zip_enum_weighted_collect` (`.into_iter()`, `.zip()`, `.enumerate()`, `.map()`, `.filter()`, `.collect()`) |
| `pos_btree.llbc.json` | `btree_map_filter_keys`, `btree_set_scale_collect` (`BTreeMap::iter`, `BTreeSet::iter` deterministic sorted iteration) |
| `pos_chain.llbc.json` | `chain_readonly_capture` (chained `.filter().map().collect()` followed by `.iter().any()` and branch) |
| `neg_escape_mut.llbc.json` | `neg_escaping_return`, `neg_stored_closure`, `neg_mut_capture`, `neg_escaping_mut_capture` |
| `neg_indirect_hash.llbc.json` | `neg_dyn_fn`, `neg_fn_ptr`, `neg_hash_map_iter`, `neg_hash_set_iter` |
| `provenance.json` | Schema v1 provenance record with raw and scrubbed SHA-256 digests |

## Pinned Extraction Settings

- **Charon:** `0.1.343`
- **Flags:** `charon cargo --sysroot default --no-doc-comments --no-dedup-serialized-ast --mir elaborated --no-code-duplication --erase-body-lifetimes --remove-unused-clauses --mono --hide-allocator --hide-marker-traits --opaque alloc::_ --opaque std::_ --opaque core::_ --format json -- --locked --offline`
- **RUSTFLAGS:** `-C overflow-checks=yes`
- **Target:** `aarch64-apple-darwin` (64-bit pointer width)

## Hygiene

- Every LLBC JSON file is normalized, key-sorted, span-stripped, source-stripped,
  and scrubbed of local filesystem prefixes (zero private home-directory paths).
- All local function and closure bodies remain verbatim (no collapsed bodies).
- Every file is strictly under `256 KiB`.
