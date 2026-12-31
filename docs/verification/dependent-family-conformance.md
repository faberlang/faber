# Bounded space families, dependent sums, and sections conformance

> **Scope and evidence posture:** This document records **executed** host
> verification, cross-module serialization/reload/invalidation proofs, and
> explicit target refusals for Track 3 (`#4397`) and its closing issue
> [`#4428`](https://github.com/faberlang/faber/issues/4428) under Epic
> [`#4374`](https://github.com/faberlang/faber/issues/4374). The reviewed
> contract lives in
> [`docs/design/bounded-space-families.md`](../design/bounded-space-families.md)
> and the shared finite function-space admission baseline lives in
> [`docs/design/function-space-targets.md`](../design/function-space-targets.md).
> Host execution ran on `clif-jit`; non-host source emitters and device targets
> are recorded as compile-time refusals (`E2061`).

## Verification toolchain

- **Compiler build:** `faber-bare` `1.46.0` (debug build from `main` at
  `1bcc00828`, plus this PR's dependent family/binder serialization and
  `SpaceRef::Apply` package-linking fixes), run with `--library-home native`.
- **Execution engine:** `clif-jit` (host). Non-CLIF targets (`c`, `go`,
  `python`, `rust`, `swift`, `ts`, `metal`, `--device cpu`, and `hir-faber`
  re-emission) enforce `host_bound_space_supported()` and refuse live sum/product
  operations with `E2061` (`SpaceBinderLiveUnsupported`).

## Linked corpus fixtures and observed results

| Fixture | Locale / Kind | Exercised surface | `clif-jit` / Check | Refusals |
| --- | --- | --- | --- | --- |
| [`corpus/product/dependent-family-import/`](../../corpus/product/dependent-family-import/main.fab) (`faber.toml`, `domain.fab`, `main.fab`) | `en` product package | Cross-module import of `Team`, `Roster(point<Team> t)`, `AllAssignments = ∑ t ∈ Team { Roster(t) }`, `CompleteSchedules = ∏ t ∈ Team { Roster(t) }`, empty-fiber `Sum204` / `Prod204`, and unchanged ordinary function space `PlainMap = Pixel → Bit`; verifies all **9** tagged sum members and all **24** mixed-radix sections against independent loops on cold (`--no-ir-cache`), warm, and reloaded runs | **pass** (`exit 0`, stdout `9 24 6 0 8`, `665.029 ms`) | **`E2061`** on `c`, `go`, `python`, `rust`, `swift`, `ts`, `metal`, and `--device cpu` |
| [`corpus/behavior/dependent-family-la/main.fab`](../../corpus/behavior/dependent-family-la/main.fab) | `la` behavior | Latin spellings: `spatium`, `punctum`, `insignatus`, `bivalens`, `ante`, `sine`, `∑`, `∏`, `→`, `longitudo()`, `ordinalis()`; verifies all **9** sum members, all **24** sections, empty fiber `[2, 0, 4]` → `6` / `0`, and unchanged `Mappa = PunctumVisus → Bit` | **pass** (`exit 0`, stdout `9 24 6 0 8`, `323.142 ms`) | **`E2061`** on `c`, `go`, `python`, `rust`, `swift`, `ts`, `metal`, and `roundtrip` (`Target::HirFaber`) |

## Cross-module serialization, cache reload, and invalidation

This PR closes the serialization gap left by `#4705` so families, dependent
sums (`∑`), and dependent products (`∏`) round-trip cleanly across module and
cache boundaries without persisting producer `DefId`s or `LexSymbol`s:

- **`crates/radix-types/src/space.rs`:** `remap_space_metadata_symbols` now
  remaps interner symbols inside `space_binders`, `space_binder_exprs`,
  `space_families` (including `dependent_domain`), `space_dependent_domains`,
  `space_method_bodies`, and `space_applications`. Added `remove_space_family`.
- **`crates/radix-semantic-core/src/file_interface.rs` & `scope/interface.rs`:**
  Added portable `InterfaceDependentSpace` / `InterfaceSpaceBoundExpr` /
  `InterfaceSpaceBinder` descriptors (`InterfaceSpaceFamily::dependent_domain`
  and `InterfaceSpaceExport::binder`). Hydration allocates fresh consumer-local
  `DefId`s, registers collision-safe `SpaceApplicationWitness` anchors for sum
  payloads, pre-interns constituent point types, and rejects out-of-bounds
  value-parameter, non-earlier-axis, inverted-span, or oversized
  `binder_param_index` metadata.
- **`crates/radix-module/src/program/{compile,interface_snapshot}.rs` & `hir/artifact.rs`:**
  Exported `space_binder` declarations (keeping unmodeled compositions such as
  `Staff × Team` refused with `FamilyWitnessUnsupported`), and restored
  `family` and `binder` metadata on cached unit reload.
- **`crates/radix-ir-cache/src/ir_cache/{declaration_summary,semantic_digest}.rs`:**
  Bumped `DECLARATION_SUMMARY_SCHEMA_VERSION` to `8`, added `SummaryDependentSpace`
  and `SummarySpaceBinder` with strict structural validation, and included both
  in `semantic_digest` (alpha-erasing binder parameter spellings while hashing
  every bound, operator, dependency, and fiber shape).
- **`crates/radix-program-mir/src/{cli_plan,lower}.rs`:**
  Rehomed `SpaceRef::Apply` spans alongside `SpaceRef::Refine` spans and
  copied `space_applications` witnesses during package MIR linking so imported
  dependent-sum payload types (`point<Roster(t)>`) link without false `E0470`
  rejections while unmapped spans still fail closed.

### Executed roundtrip and invalidation checks

| Check | Test | Observed result |
| --- | --- | --- |
| Direct, cached, and reloaded counts (`9` / `24`) + provider bound edit (`slot ≽ 3` → `slot ≽ 2` invalidates digest and yields `8` / `16`) + stale schema & tampered witness rejection | `radix-program-cache`: `persisted_dependent_family_sum_and_product_reconstruct_invalidate_and_reject_stale` | **pass** (`0.18s`) |
| Generic `point P` and `space S` queries vs. concrete queries after cross-module import | `radix-program-cache`: `imported_generic_point_query_matches_concrete_after_import_and_refuses_mir` | **pass** (see note on `E1744` below) |
| Shadowed-consumer binder isolation & unbound index rejection | `radix-semantic`: `family_binders_isolate_shadowed_consumers_and_reject_unbound_indices` | **pass** (`0.01s`) |
| `DeclarationSummary` JSON roundtrip & stale/unbound rejection | `radix-ir-cache`: `family_summary_roundtrips_and_rejects_unbound_or_stale_payloads` | **pass** (`0.01s`) |
| Family export serialization & unmodeled composition refusal | `radix-module`: `family_exports_serialize_witnesses_and_reject_unmodeled_compositions` | **pass** (`0.04s`) |
| Refined/applied point import requires a checked span mapping | `radix-program-mir`: `refined_point_import_requires_a_checked_span_mapping` | **pass** |
| Cold (`--no-ir-cache`) and warm (2× default cache) cross-module execution | `faber-bare run --library-home native ... corpus/product/dependent-family-import` | **pass** (`9 24 6 0 8` on all 3 runs) |
| Count inspection without enumerating members | `faber-bare debug spaces corpus/product/dependent-family-import/domain.fab` | `Team: exact 3`, `Roster: unresolved domain or extent`, `AllAssignments: exact 9`, `CompleteSchedules: exact 24`, `Roster204: unresolved domain or extent`, `Sum204: exact 6`, `Prod204: exact 0`, `Bit: exact 2`, `Pixel: exact 3`, `PlainMap: exact 8` |

## Host query and target refusal matrix

| Target / Route | Erased declaration / folded count | Live dependent family, sum, or section | Exact observed evidence |
| --- | --- | --- | --- |
| `clif-jit` (host) | **Supported** (`debug spaces`, exact counts `9`, `24`, `6`, `0`, `8`) | **Supported** (compact tagged sums, mixed-radix sections, ordinary `Pixel → Bit`) | `dependent-family-import` (`en`) and `dependent-family-la` (`la`) both pass with `exit 0` and stdout `9 24 6 0 8`. |
| Unspecialized generic `point P` / `space S` queries | **Typechecks cleanly** (returns `inf`, matches concrete `p.ordinal()` / `S.length()` after import) | **Refused at MIR lowering (`E1744`)** | Confirmed by `imported_generic_point_query_matches_concrete_after_import_and_refuses_mir` and existing `radix-mir-lower`: `generic_space_and_point_queries_fail_closed_at_mir_lowering_without_placeholder`. |
| `c`, `go`, `python`, `rust`, `swift`, `ts` source emitters | — | **Refused with `E2061`** (`SpaceBinderLiveUnsupported`) | Verified on both `dependent-family-import/main.fab` and `dependent-family-la/main.fab` across all 6 source targets. |
| `metal` device emission & `--device cpu` kernel check | — | **Refused with `E2061`** (`SpaceBinderLiveUnsupported`) | Verified on `emit -t metal` (`en`, `la`) and `check --device cpu` (`en`). |
| `hir-faber` (`roundtrip` / `format`) | **Supported** on declarations without live binder ops (`domain.fab` passes `format --common --check`) | **Refused with `E2061`** | `host_bound_space_supported()` currently gates `Target::HirFaber`; `corpus --target roundtrip` returns `E2061` on live sum/product operations. |

## Known boundaries and out-of-scope items

- **Generic point/space query monomorphization at MIR lowering:** Typechecking
  and return-width rules (`inf`) work across module imports (`#4482`), while
  unspecialized generic `p.ordinal()` / `S.length()` calls fail closed at MIR
  lowering with `E1744` until generic space/point monomorphization lands.
- **Non-host `roundtrip` formatting:** `format --common --check` passes on
  `domain.fab` (declarations only) and refuses live sum/product expressions in
  `main.fab` with `E2061` because `Target::HirFaber` is gated by
  `host_bound_space_supported()`.
- **Ordinary function spaces:** `PlainMap = Pixel → Bit` (`length() = 8`,
  `m = PlainMap[5]`, `m(Pixel[0]).value = true`, `m(Pixel[1]).value = false`,
  `m(Pixel[2]).value = true`, `m.ordinal() = 5`) remains unchanged in both
  `en` and `la`.
- **Nested dependent binders and device execution:** Tracked separately under
  device lowering (`#4401`) and mutable/instantiated spaces (`#4400`).
