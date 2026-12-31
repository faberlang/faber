# Relation calculus conformance and target matrix

> **Scope and evidence posture:** This document records **executed** host
> verification and explicit target refusals for Track 4 (`#4398`) and its
> closing issue [`#4438`](https://github.com/faberlang/faber/issues/4438) under
> Epic [`#4374`](https://github.com/faberlang/faber/issues/4374). The reviewed
> contract lives in
> [`docs/design/finite-relations.md`](../design/finite-relations.md) and the
> shared finite function-space admission baseline lives in
> [`docs/design/function-space-targets.md`](../design/function-space-targets.md).
> No private paths or hardware execution claims are made here: host execution
> ran on `clif-jit`, and unsupported source emitters and device targets are
> recorded as compile-time refusals.

## Verification toolchain

- **Compiler build:** `faber-bare` `1.46.0` (debug build from `main` at
  `344ec668f`, including Track 4 prerequisites `#4431`–`#4437`), run with
  `--library-home native`.
- **Provider check:** `faber-bare targets` reports in-process `faber`, `metal`,
  `fhir`, and `clif` (`clif-jit` execution). The six HIR source emitters (`c`,
  `go`, `python`, `rust`, `swift`, `ts`) run the shared `E1765` preflight gate
  in `faber-bare`; they are not linked into `faber-bare` for code emission.

## Linked corpus fixtures and observed results

| Fixture | Locale / Kind | Exercised surface | `clif-jit` / Check | `roundtrip` |
| --- | --- | --- | --- | --- |
| [`corpus/reference/concept/relation-calculus/relation-calculus.fab`](../../corpus/reference/concept/relation-calculus/relation-calculus.fab) | `en` reference | Full `3 × 2` oracle (**all 64** values `0 … 63` checked against curried `A → (B → Bit)`), `converse()` involution (`38 ↔ 42`), `union`/`intersection`/`difference` Boolean laws, `pairs()` vs `A.length() * B.length()`, `left_fiber()`/`right_fiber()` many-to-one fiber & double counting, `3 × 2` by `2 × 4` `compose()` triple-loop witness oracle + empty-middle composition, placement relation (`Task ↔ Slot`), directed graph (`Node ↔ Node`) with valid zero `(Node[0], Node[0])` at ordinal `256` and directed `(Node[0], Node[2])`, `Link` (`224`) vs `WorkerRel` (`1,024` pairs / `2^1024`) | **pass** (`exit 0`, stdout `64 38 42 2 3 256 224`, `582.924 ms`) | **pass** (`383.816 ms`) |
| [`corpus/behavior/relation-calculus-la/main.fab`](../../corpus/behavior/relation-calculus-la/main.fab) | `la` behavior | Latin spellings: `spatium`, `axis insignatus`, `punctum`, `↔`, `conversa()`, `unio()`, `intersectio()`, `differentia()`, `paria()` (`ps[i].left` / `ps[i].right`), `fibra_sinistra()`, `fibra_dextra()`, `compone()`, empty middle, placement (`Collocatio`), directed graph (`Arcus`, valid zero `256`), `Nexus` (`224` / `1024`) vs `OpifexRel` (`2^1024`) | **pass** (`exit 0`, stdout `42 2 2778 256 224 1024`, `395.498 ms`) | **pass** (`330.94 ms`) |
| [`corpus/product/relation-calculus-import/`](../../corpus/product/relation-calculus-import/main.fab) (`faber.toml`, `domain.fab`, `main.fab`) | `en` product package | Cross-module import of `Worker`, `Link`, `Topology`, `WorkerRel`, `A`/`B`/`C`, `Rel`/`Rev`/`Right`/`Comp`, `Node`/`Edge`, `Task`/`Slot`/`Placement` across `./domain`; verifies `converse`, pointwise ops, `pairs`, fibers, `compose` (`38 ; 173 = 2778`), placement, directed graph, and `224` vs `1,024` distinction | **pass** (`exit 0`, stdout `2778 256 224 1024`, `462.374 ms`) | `not-applicable` (product package directory per `corpus/product/corpus.toml`) |
| [`corpus/reference/reject/relation-middle-mismatch/relation-middle-mismatch.fab`](../../corpus/reference/reject/relation-middle-mismatch/relation-middle-mismatch.fab) | `en` negative reference | Equal-size distinct middle domains (`Bit ↔ Row` composed with `Column ↔ Bit`, both middle domains of length `3`) | **refused (designed: `E2037`)**, `exit 65`, `0 failed` (`134.841 ms`) | — |
| [`corpus/behavior/relation-device-reject/main.fab`](../../corpus/behavior/relation-device-reject/main.fab) | `en` device check-only | Kernel lookup `Rel[ord]` and application `r(A[0], B[0])` | **`E1741`** on both `emit -t metal` and `check --device cpu` | — |

Existing prerequisite fixtures and unit suites remain in tree and are linked
from [`docs/design/function-space-targets.md`](../design/function-space-targets.md)
and [`docs/verification/space-conformance.md`](./space-conformance.md):
`corpus/behavior/function-space-device-reject/main.fab` (`E1741`),
`corpus/behavior/composite-mapping-inverse-budget/main.fab` (`exit 70` inverse
budget), and `corpus/product/structured-point-oracle/`.

## Bounded relation calculus oracle highlights

### 1. Canonical `3 × 2` oracle (`0 … 63`), transpose, and many-to-one fiber

On `A = 0 ‥ 3`, `B = 0 ‥ 2`, `Rel = A ↔ B` (`m·n = 6` pairs, `2^6 = 64`
relations), `relation-calculus.fab` checks every ordinal `ord ∈ 0 ‥ 64`
against both the bit-position oracle and the curried finite function space
`CurriedOracle = A → (B → Bit)`:

- `r(A[i], B[j]) ≡ curried(A[i])(B[j]).value ≡ bit_at(ord, 5 - (i * 2 + j))`.
- `r.converse().converse() ≡ r` and preserves canonical ordinal `ord`.
- For `r = Rel[38]` (`100110_2` = `{(a0, b0), (a1, b1), (a2, b0)}`):
  - **All pairs vs. selected edges:** `A.length() * B.length() = 6` candidate
    pairs, while `r.pairs()` has length `3`: `[(0, 0), (1, 1), (2, 0)]` in
    canonical right-fastest order.
  - **Transpose (`converse` / `conversa`):** `r.converse()` on `B ↔ A` has
    ordinal **`42`** (`101010_2`), distinct from `38`; applying converse a
    second time returns ordinal **`38`**.
  - **Many-to-one fiber:** `r.right_fiber(B[0])` returns **`[A[0], A[2]]`**
    (length **`2`**, many-to-one); `r.right_fiber(B[1])` returns `[A[1]]`
    (length `1`); `r.left_fiber(A[0])` returns `[B[0]]` (length `1`).
  - **Double counting:** `∑ |left_fiber(a)| = ∑ |right_fiber(b)| = |r.pairs()|`
    verified for all 64 relations.

### 2. Pointwise algebra and bounded composition

- Pointwise `union`, `intersection`, and `difference` match expected ordinals
  (`38 ∪ 27 = 63`, `38 ∩ 27 = 2`, `38 ∖ 27 = 36`), identity/empty/full laws,
  and De Morgan laws.
- Composition `3 × 2` (`Rel`) with `2 × 4` (`Right`) into `3 × 4` (`Comp`)
  matches an independent triple-loop Boolean witness oracle on `(0, 255)`,
  `(38, 0)`, `(38, 173)` (`ordinal = 2778`), and `(63, 255)`.
- Empty middle: `RightEmpty[0]` (`A ↔ Empty`) composed with `LeftEmpty[0]`
  (`Empty ↔ A`) yields the unique empty relation in `A ↔ A` (`ordinal = 0`,
  `pairs().length() = 0`).
- Equal-size distinct middle: `Bit ↔ Row` composed with `Column ↔ Bit` (both
  middle domains of length `3`) is refused statically with **`E2037`** (`space
  relation ≡ cannot be proven statically`).

### 3. Placement relation and directed graph

- **Placement relation (`Task ↔ Slot`):** `Placement[38]` represents 3 active
  assignments out of `3 × 2 = 6` candidate `(task, slot)` pairs, with a
  many-to-one fiber of length `2` on `Slot[0]`.
- **Directed graph (`Node ↔ Node`, `id ∈ [0, 2, 5]`):**
  - **Valid zero association:** `Edge[256]` (`100000000_2`) contains only
    `(Node[0], Node[0])`. Its ordinal is **`256`** (not `0`), membership
    `zero_self(Node[0], Node[0])` is `true`, and `pairs()`, `left_fiber(Node[0])`,
    and `right_fiber(Node[0])` each have length `1`.
  - **Directedness:** `Edge[64]` (`001000000_2`) holds on `(Node[0], Node[2])`
    (ids `(0, 5)`) and is `false` on `(Node[2], Node[0])`.

### 4. Distinctness of 224 eligible links vs. 1,024-pair self-relation

Inspected directly via `faber-bare debug spaces corpus/product/relation-calculus-import/domain.fab`:

| Domain | Definition | Admitted pairs / inputs | Dense capacity | Exact space cardinality |
| --- | --- | ---: | ---: | --- |
| `Worker` | `team ∈ exclusive 4`, `slot ∈ exclusive 8` | `32` | `32` | `32` |
| `Link` | Same-team, non-self `(sender, receiver)` pairs of `Worker` | `224` (`4 × 8 × 7`) | `1,024` (`32 × 32`) | `224` |
| `Topology` | `Link → Bit` | `224` links | — | `2^224` (`225`-bit count) |
| `WorkerRel` | `Worker ↔ Worker` | `1,024` (`32 × 32`) | `1,024` (`32 × 32`) | `2^1024` (`1,025`-bit count) |

- `WorkerRel` admits self-edges such as `(Worker[0], Worker[0])` at ordinal
  `1 ⇐ 1023` (where `(Worker[0], Worker[1])` is `false`); `Link` excludes
  all self-edges and all cross-team pairs by definition.
- Both `Topology` (`2^224`) and `WorkerRel` (`2^1024`) materialize exact counts
  well within the `131,072`-bit numeric budget without enumerating relations.

## Target admission and refusal matrix

Live relation values and queries are **strictly separated** from erased
declarations and folded counts:

| Target / Route | Erased declaration / folded count | Live relation value / query | Exact observed evidence |
| --- | --- | --- | --- |
| `clif-jit` (host) | **Supported** (`debug spaces`, `.length()` exact counts up to `131,072` bits) | **Supported** (bounded traversal & inverse limits) | `relation-calculus.fab`, `relation-calculus-la/main.fab`, and `relation-calculus-import` all pass (`exit 0`). |
| Formatter (`roundtrip` / `--common`) | **Supported** | **Supported** (syntax preservation) | All 5 non-reject `.fab` files report `1 files already formatted` under `--common --check`; `roundtrip` passes for both `en` and `la`. |
| `c`, `go`, `python`, `rust`, `swift`, `ts` source emitters | **Passes `E1765` preflight gate** (count-only `Link.length()` with declared `WorkerRel = Worker ↔ Worker` reaches `unknown target 'rust': unavailable in this compiler variant` on `faber-bare`, not `E1765`) | **Refused with `E1765`** (`function_space_target_unsupported_not_yet`) | All 18 probes (`6` targets × `en`, `la`, `product/main.fab`) returned `error[E1765]: ... finite function-space values and queries are not supported on the <target> target`. Also verified by `radix-mir-lower` tests below. |
| `metal` device emission | No live relation value involved in folded count | **Refused with `E1741`** | `emit -t metal corpus/behavior/relation-device-reject/main.fab` returned `E1741` at both `Rel[ord]` (`unsupported MIR lowering: device relation point lookup`) and `r(A[0], B[0])` (`unsupported MIR lowering: device relation application`). |
| `clif-jit` kernel (`--device cpu`) | — | **Refused with `E1741`** | `check --device cpu corpus/behavior/relation-device-reject/main.fab` returned the same two `E1741` refusals. |
| Over-budget scans / device relation `pairs` & `fibers` | — | **Refused explicitly** (`relation_pairs_scan_budget`, `MirError::not_yet`) | Verified by targeted `radix-mir-lower` tests below. |

## Verification commands run

```sh
# Format and check (all pass; --deny W0046 enforced)
./target/debug/faber-bare format --common --check corpus/reference/concept/relation-calculus/relation-calculus.fab
./target/debug/faber-bare format --common --check corpus/behavior/relation-calculus-la/main.fab
./target/debug/faber-bare format --common --check corpus/product/relation-calculus-import/domain.fab
./target/debug/faber-bare format --common --check corpus/product/relation-calculus-import/main.fab
./target/debug/faber-bare format --common --check corpus/behavior/relation-device-reject/main.fab
./target/debug/faber-bare check --library-home native --deny W0046 corpus/reference/concept/relation-calculus/relation-calculus.fab
./target/debug/faber-bare check --library-home native --deny W0046 corpus/behavior/relation-calculus-la/main.fab
./target/debug/faber-bare check --library-home native --deny W0046 corpus/product/relation-calculus-import/domain.fab
./target/debug/faber-bare check --library-home native --deny W0046 corpus/product/relation-calculus-import/main.fab

# Live CLIF-JIT corpus execution and roundtrip
./target/debug/faber-bare corpus corpus/reference --filter relation-calculus --target clif-jit
./target/debug/faber-bare corpus corpus/behavior --filter relation-calculus-la --target clif-jit
./target/debug/faber-bare corpus corpus/product --filter relation-calculus-import --target clif-jit
./target/debug/faber-bare corpus corpus/reference --filter relation-middle-mismatch --target clif-jit
./target/debug/faber-bare corpus corpus/reference --filter relation-calculus --target roundtrip
./target/debug/faber-bare corpus corpus/behavior --filter relation-calculus-la --target roundtrip

# Space count inspection & device refusals
./target/debug/faber-bare debug spaces corpus/product/relation-calculus-import/domain.fab
./target/debug/faber-bare emit -t metal --library-home native corpus/behavior/relation-device-reject/main.fab
./target/debug/faber-bare check --library-home native --device cpu corpus/behavior/relation-device-reject/main.fab

# Targeted MIR-lowering refusal tests (3 passed; 0 failed)
cargo test --locked -p radix-mir-lower --lib relation_pairs_refuses_unaffordable_scan_and_device_lowering
cargo test --locked -p radix-mir-lower --lib fibers_refuse_over_budget_device_and_source_emitters
cargo test --locked -p radix-mir-lower --lib relation_points_reject_past_end_and_device_lowering
```

## Stated support level vs. pending Section 8 surface

The following operations from
[`docs/design/finite-relations.md`](../design/finite-relations.md) §8 are
**implemented and exercised** on `main` (`344ec668f`):

- Domain operator `A ↔ B`, ordinal selection `R[ord]`, pair application
  `r(a, b)`, equality `≡` / `≢`, `R.length()`, `r.ordinal()`, `R.ordinal(r)`
- `converse` / `conversa`, `union` / `unio`, `intersection` / `intersectio`,
  `difference` / `differentia`, `pairs` / `paria`, `left_fiber` /
  `fibra_sinistra`, `right_fiber` / `fibra_dextra`, `compose` / `compone`

The following items from §8 are **not yet registered** in
`crates/radix-intrinsics/src/registry.rs` on `344ec668f` and are intentionally
excluded from the runnable fixtures:

- `R.left()` / `R.right()` (`R.dominium()` / `R.codominium()`)
- `r.has(a, b)` / `r.habet(a, b)` (pair membership currently uses `r(a, b)`)

Additional observations from execution:

- **List indexing with `unsigned`:** `relation-calculus.fab` keeps `pair_idx`
  typed `signed` because MIR lowering currently rejects `unsigned` list
  indices with `E0470` (`invalid MIR: array index is not int`), matching the
  existing observation in `docs/verification/space-conformance.md` and
  `docs/verification/point-indexed-ownership.md`.
- **Latin `pairs()` record field names:** `r.paria()` returns
  `record<left: point<L>, right: point<R>>`, so Latin source accesses
  `ps[i].left` and `ps[i].right`.
- **Scope:** This closing PR adds only corpus fixtures and verification
  documentation with no compiler changes. Device kernel lowering (`#4401`) and
  mutable/versioned relations (`#4402`) remain outside `#4398`.
