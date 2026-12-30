# Structured point axes, projections, and nested layout laws

This specification records the operator-approved semantics for [#4404](https://github.com/faberlang/faber/issues/4404) (part of [#4395](https://github.com/faberlang/faber/issues/4395) under [#4374](https://github.com/faberlang/faber/issues/4374)). It governs **Rulings 2–5**, separating named point-valued coordinates from flat Cartesian composition (`×`), defining compact inner membership indexing, distinguishing individual point-store checks from whole-source axis compatibility, and cataloguing domain queries and decline boundaries.

> **Status: specification only — implementation is parked.**
> Every Faber snippet using named point axes, individual membership traps, or point-receiver intrinsics illustrates the **target contract**, not currently implemented compiler behavior. See [Current support vs. target contract](#current-support-vs-target-contract) and [`docs/verification/space-conformance.md`](../verification/space-conformance.md) for measured live support.

## Authority & boundary

- **Settled operator rulings (approved before this document):**
  - [Ruling 2 — Nested coordinates and rank](https://github.com/faberlang/faber/issues/4404#issuecomment-8232900192) (Option A)
  - [Ruling 3 — Compact inner membership](https://github.com/faberlang/faber/issues/4404#issuecomment-8232928116) (Option A)
  - [Ruling 4 — Destination membership semantics](https://github.com/faberlang/faber/issues/4404#issuecomment-8233189373)
  - [Ruling 5 — Axis types and axis domains](https://github.com/faberlang/faber/issues/4404#issuecomment-8233377149) (Option B)
- **Related settled rulings referenced for completeness:**
  - [Ruling 1 — Implied zero-start ranges on axes](https://github.com/faberlang/faber/issues/4403#issuecomment-8232875776) (`#4403`)
  - [Ruling 6A/6B/7 — Intrinsic method convention, `p.ordinal()`, and name collisions](https://github.com/faberlang/faber/issues/4418#issuecomment-8233746439) (`#4418`, tracked for `#4480`)
- **Derived consequences:** All tables, worked examples, ordinal formulas, and query-behavior rows below follow mathematically from Rulings 2–5 and existing space semantics.
- **No new language surface proposed:** This document introduces no undecided syntax, ownership rules, or compatibility changes. Downstream implementation PRs (`#4405`–`#4411`, `#4478`–`#4480`) are listed in [Downstream tracking](#downstream-tracking); any new diagnostic codes or phrasing choices belong to those PRs.

---

## Core laws (Rulings 2–5)

### Ruling 2 — Nested coordinates and rank

1. Every explicitly declared `axis` in a `space` contributes **exactly one** logical dimension (rank +1).
2. A point-valued axis preserves the **complete identity and type** of its underlying domain (`point<D>`).
3. Nested coordinates retain their own fields, methods, and projections (for example `sender.team`, `sender.slot`, or `sender.method()`).
4. Multiple named axes may range over the **same** underlying domain without name collision because each axis owns a distinct coordinate name (for example `sender` and `receiver` over `Worker`).
5. Existing flat Cartesian product (`×`) semantics remain **unchanged** (including collision diagnostics; see [Flat Cartesian product vs. named point axes](#flat-cartesian-product-vs-named-point-axes)).
6. Physical storage and execution layout may differ from logical rank as long as observable indexing, membership, and ordering follow these laws.
7. A named function-valued axis (for example `axis point<Topology> t ∈ Topology`) likewise contributes **exactly one** logical dimension.

### Ruling 3 — Compact inner membership

A nested axis introduces **no holes inherited from its inner space**.

1. A nested axis has logical extent equal to the inner space's admitted member count: `Inner.length()`.
2. The outer positional index along that axis is the inner point's **compact ordinal** in `Inner` (`0 ‥ Inner.length()`).
3. Each selected inner point retains its own coordinate values, its **original positions** inside `Inner`, its methods, and its domain identity.
4. Constraints (`with` / `without`) declared on the **outer** space can introduce their own holes under existing outer-space semantics (preserving remaining outer positional indices).
5. An empty inner domain (`Inner.length() ≡ 0`) produces an outer axis of extent `0`; the outer space has capacity `0` and length `0`.
6. Physical padding, bitmasks, or sparse tables are permitted when observable indexing, `shape()`, `capacity()`, `length()`, `indices(p)`, and `ordinal(p)` obey rules 1–5.

### Ruling 4 — Destination membership semantics (individual stores)

Applies to **individual point stores** (bindings, assignments, typed call arguments, and typed returns):

1. A destination type `point<Dest>` establishes a **destination membership invariant**.
2. The compiler **must reject** a statically established membership violation, including runtime assignments (`←`) of statically known values.
3. The compiler **must accept** statically established membership **without** emitting a runtime check.
4. Static proof may come from:
   - the **individual value** (for example a known `Worker` with ID `6` stored into `point<Senior>`),
   - **source-domain containment** (for example `point<Senior>` stored into `point<Worker>` when `Senior ⊆ Worker`), or
   - **established control-flow facts** (for example inside `if worker ∈ Senior`).
5. When membership remains unresolved across **compatible origins**, the destination enforces membership **once at runtime using trapping semantics** (evaluating the source once and trapping before publishing an invalid store).
6. No extra `trapping` keyword is required for ordinary point assignments.
7. Membership preserves **underlying coordinate values**; it never reinterprets a source ordinal as a destination ordinal (`Senior` ordinal `0` denotes `Worker` ID `4`, which has ordinal `4` in `Worker`).
8. Unrelated domains remain incompatible regardless of coincidental coordinate names, values, or equal cardinality.

> **Current compiler note:** [`crates/radix-types/src/types/table_relations.rs`](../../crates/radix-types/src/types/table_relations.rs#L812) currently checks only `self.space_ref_subset(source, destination) == Some(true)`. Individual-value proof, control-flow narrowing, and single runtime trapping checks are tracked in `#4478` and `#4479`.

### Ruling 5 — Axis types and axis domains (whole-source compatibility)

Applies to **axis declarations** (distinct from Ruling 4 on individual stores):

1. The **axis type** determines the static type of the coordinate value (`p.<axis>`).
2. The **axis domain** determines the available choices, ordering, and extent.
3. **Every admitted member** of the source domain must satisfy the declared coordinate type.
4. A statically established incompatibility is a **compile-time error**; a later `with` or `without` constraint on the outer space **cannot** repair an invalid axis declaration.
5. Domain restrictions do **not** implicitly narrow the declared coordinate type, although the compiler may retain proven membership facts for optimization and downstream checks.
6. Implicit filtering, coercion, and ordinal reinterpretation are prohibited.

#### Ruling 4 vs. Ruling 5 side-by-side

Assume `Worker` has admitted IDs `0..7` and `Senior = Worker { with id ≽ 4 }` has admitted IDs `4..7`.

```fab
# Target syntax — NOT yet implemented (#4405–#4407, #4478–#4479)
space Worker {
    axis unsigned id ∈ 0 ‥ 8
}

space Senior = Worker {
    with id ≽ 4
}
```

| Construct | Example (target surface) | Verdict | Resulting type / extent / runtime behavior |
| --- | --- | --- | --- |
| Individual store — known valid | `let point<Senior> s ← Worker[6]` | **Accept** | Proven by individual value (ID `6 ∈ Senior`); no runtime check. |
| Individual store — known invalid | `let point<Senior> s ← Worker[2]` | **Compile error** | Proven violation (ID `2 ∉ Senior`), rejected even with `←`. |
| Individual store — proven subset | `let point<Worker> w ← senior` | **Accept** | Proven by `Senior ⊆ Worker`; no runtime check. Preserves ID (`Senior[0]` → `Worker` ID `4`, `Worker` ordinal `4`). |
| Individual store — control-flow proof | `if worker ∈ Senior { let point<Senior> s ← worker }` | **Accept** | Proven by dominating guard; no runtime check. Fact invalidates if `worker` is mutated. |
| Individual store — unresolved compatible | `let point<Senior> s ← worker` | **Accept w/ trap** | Compatible origin, unknown membership; runtime check runs once, evaluates RHS once, traps if `worker ∉ Senior`. |
| Individual store — unrelated domain | `let point<Other> o ← worker` | **Compile error** | Unrelated domain origins are incompatible even with identical coordinate values or counts. |
| Axis decl — widened type | `axis point<Worker> supervisor ∈ Senior` | **Legal** | Extent `4` (`Senior.length()`). Declared type of `p.supervisor` is `point<Worker>`. Outer pos `0` selects `Worker` ID `4` (never ID `0`). |
| Axis decl — exact type | `axis point<Senior> supervisor ∈ Senior` | **Legal** (alternative) | Extent `4` (`Senior.length()`). Declared type of `p.supervisor` is `point<Senior>`. Outer pos `0` selects `Senior` ID `4`. |
| Axis decl — too-narrow type | `axis point<Senior> supervisor ∈ Worker` | **Compile error** | Not every admitted member of `Worker` satisfies `point<Senior>` (IDs `0..3` fail). Later `with supervisor.id ≽ 4` cannot repair it. |

---

## Flat Cartesian product vs. named point axes

Existing flat composition (`×`) stays untouched:

| Property | Flat product `A × B` (existing) | Named point axes (target, Ruling 2) |
| --- | --- | --- |
| Rank of `Worker` (2 axes) combined with `Worker` (2 axes) | Rejected (`E1997`: duplicate axis `team`) | Rank **2** (`sender: point<Worker>`, `receiver: point<Worker>`) |
| Rank of `Worker` (2 axes) combined with `Role` (1 axis) | Rank **3** (flat: `team`, `slot`, `role`) | Rank **2** (`worker: point<Worker>`, `role: point<Role>`) |
| Same-domain self-composition `Worker × Worker` | **Compile error `E1997`** (`SpaceDuplicateAxis`) | **Legal** with distinct axis names (`sender`, `receiver`) |
| Colliding method/axis names across `×` operands | **Compile error `E1998`** (`SpaceDuplicateMethod`) | No collision; inner methods live on `p.sender.<m>()` / `p.receiver.<m>()` |
| Projection access | Flat `p.team`, `p.slot`, `p.role` | Nested `p.sender.team`, `p.sender.slot`, `p.receiver.team` |
| Outer `shape()` when inner has holes | Preserves inner axis holes directly | Compact inner extent `Inner.length()` per axis (Ruling 3) |
| Set compatibility (`∪`, `∩`, `∖`) | Same axes, positions, and method bindings (`E2030` otherwise) | Same rule applied to outer axis names, declared point types, and bindings |

The existing collision diagnostics remain unchanged:
- **`E1997` (`SpaceDuplicateAxis`):** emitted when a flat `×` product (or single declaration) repeats an axis name.
- **`E1998` (`SpaceDuplicateMethod`):** emitted when a flat `×` product (or single declaration) repeats a method or member name.
- **`E2030` (`SpaceSetIncompatible`):** emitted when set operations (`∪`, `∩`, `∖`) or relation checks compare incompatible spaces.

---

## Worked example 1: 32 × 32 candidate endpoints and 224 links

This is the motivating example from `#4374` and Ruling 2. The snippet below shows the **target syntax** (note: `exclusive 4` / `exclusive 8` uses [Ruling 1 (`#4403`)](https://github.com/faberlang/faber/issues/4403#issuecomment-8232875776); the currently accepted explicit equivalents are `0 ‥ 4` and `0 ‥ 8`).

```fab
# Target syntax — NOT yet implemented (#4403, #4405–#4409)
space Bit {
    axis bool value ∈ [false, true]
}

space Worker {
    axis unsigned team ∈ exclusive 4
    axis unsigned slot ∈ exclusive 8
}

space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
    with sender.team ≡ receiver.team
    without sender.slot ≡ receiver.slot
}

space AllPairs {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
}

space Topology = Link → Bit
```

### Domain metrics summary

| Space | Logical rank | `shape()` | `capacity()` | `length()` | Member type / identity |
| --- | ---: | --- | ---: | ---: | --- |
| `Bit` | 1 | `[2]` | `2` | `2` | `point<Bit>` (`false`, `true`) |
| `Worker` | 2 | `[4, 8]` | `32` | `32` | `point<Worker>` (`team`, `slot`) |
| `AllPairs` | 2 | `[32, 32]` | `1,024` | `1,024` | `point<AllPairs>` (`sender: point<Worker>`, `receiver: point<Worker>`) |
| `Link` | 2 | `[32, 32]` | `1,024` | `224` | `point<Link>` (`sender: point<Worker>`, `receiver: point<Worker>`) |
| `Topology` (`Link → Bit`) | — | — | `2^224` | `2^224` | `point<Topology>` (224-bit ordinal; count needs 225 bits) |
| `AllPairs → Bit` | — | — | `2^1024` | `2^1024` | `point<AllPairs → Bit>` (1,024-bit ordinal; count needs 1,025 bits) |

If a space declares `axis point<Topology> topo ∈ Topology`, that named function-valued axis contributes **1** dimension (extent `2^224`), per Ruling 2. `Topology` (`2^224` members) and `AllPairs → Bit` (`2^1024` members) are distinct domains.

### Inner `Worker` indexing (last axis varies fastest)

`Worker` has no holes, so for every worker `(team, slot)`:
- `ordinal = team * 8 + slot`
- `team = ordinal / 8`, `slot = ordinal % 8`

| `Worker` compact ordinal | Original `Worker` indices `[team, slot]` | `team` | `slot` |
| ---: | --- | ---: | ---: |
| `0` | `[0, 0]` | `0` | `0` |
| `1` | `[0, 1]` | `0` | `1` |
| `6` | `[0, 6]` | `0` | `6` |
| `7` | `[0, 7]` | `0` | `7` |
| `8` | `[1, 0]` | `1` | `0` |
| `9` | `[1, 1]` | `1` | `1` |
| `30` | `[3, 6]` | `3` | `6` |
| `31` | `[3, 7]` | `3` | `7` |

### Block breakdown of the 1,024 candidate pairs

| Team block (`sender.team`, `receiver.team`) | Block count | Candidate pairs per block | Self-loops (`sender.slot ≡ receiver.slot`) | Admitted links per block | Total candidates | Total excluded | Total admitted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Same team (`t ≡ t`, `t ∈ 0‥4`) | `4` | `8 × 8 = 64` | `8` (excluded) | `8 × 7 = 56` | `256` | `32` | **`224`** |
| Cross team (`t₁ ≢ t₂`) | `4 × 3 = 12` | `8 × 8 = 64` | `0` (already cross-team) | `0` | `768` | `768` | `0` |
| **Grand total** | **`16`** | `64` | — | — | **`1,024`** | **`800`** | **`224`** |

### Representative `Link` outer positions and compact ordinals

Outer dense position is `sender_idx * 32 + receiver_idx` (last axis `receiver` varies fastest). Outer constraints (`with` / `without`) create **outer holes** without renumbering remaining outer positions; compact `Link` ordinals skip outer holes.

| Outer indices `[s, r]` | Outer dense pos | `sender` `(team, slot)` | `receiver` `(team, slot)` | Outer predicate status | Compact `Link` ordinal |
| --- | ---: | --- | --- | --- | ---: |
| `[0, 0]` | `0` | `(0, 0)` | `(0, 0)` | Excluded (`sender.slot ≡ receiver.slot`) | — |
| `[0, 1]` | `1` | `(0, 0)` | `(0, 1)` | Admitted | `0` (`Link[0]`) |
| `[0, 7]` | `7` | `(0, 0)` | `(0, 7)` | Admitted | `6` (`Link[6]`) |
| `[0, 8]` | `8` | `(0, 0)` | `(1, 0)` | Excluded (`sender.team ≢ receiver.team`) | — |
| `[1, 0]` | `32` | `(0, 1)` | `(0, 0)` | Admitted | `7` (`Link[7]`) |
| `[1, 1]` | `33` | `(0, 1)` | `(0, 1)` | Excluded (`sender.slot ≡ receiver.slot`) | — |
| `[1, 2]` | `34` | `(0, 1)` | `(0, 2)` | Admitted | `8` (`Link[8]`) |
| `[7, 6]` | `230` | `(0, 7)` | `(0, 6)` | Admitted | `55` (`Link[55]`) |
| `[7, 7]` | `231` | `(0, 7)` | `(0, 7)` | Excluded (`sender.slot ≡ receiver.slot`) | — |
| `[8, 9]` | `265` | `(1, 0)` | `(1, 1)` | Admitted | `56` (`Link[56]`) |
| `[31, 30]` | `1,022` | `(3, 7)` | `(3, 6)` | Admitted | `223` (`Link[223]`) |
| `[31, 31]` | `1,023` | `(3, 7)` | `(3, 7)` | Excluded (`sender.slot ≡ receiver.slot`) | — |

Verification checks:
- `Link.rank()` = `2`, `Link.shape()` = `[32, 32]`, `Link.capacity()` = `1024`, `Link.length()` = `224`.
- `Link.indices(Link[0])` = `[0, 1]`; `Link[0].sender.team` = `0`, `Link[0].sender.slot` = `0`, `Link[0].receiver.slot` = `1`.
- `Link.indices(Link[56])` = `[8, 9]`; `Worker.indices(Link[56].sender)` = `[1, 0]`, `Worker.indices(Link[56].receiver)` = `[1, 1]`.
- `Link.indices(Link[223])` = `[31, 30]`; `Link.ordinal(Link[223])` = `223`.
- Team 0 contributes `56` links (`Link[0] .. Link[55]`); team 1 begins at `Link[56]`; team 3 ends at `Link[223]`.

---

## Worked example 2: Filtered three-position inner domain (both index layers)

Ruling 3 guarantees that a filtered inner domain introduces **no holes** into an outer axis that draws from it. The two index layers remain strictly distinct:
- **Outer layer:** outer positional index along the nested axis = **compact inner ordinal** (`0 ‥ Inner.length()`).
- **Inner layer:** the selected `point<Inner>` retains its **original inner position** inside `Inner`'s declared shape (holes are not renumbered inside `Inner`), its coordinate value, its methods, and its domain identity.

### Case A — IDs `[0, 1, 2]` with middle ID `1` excluded (Ruling 3 example)

```fab
# Target syntax — NOT yet implemented (#4405–#4409)
space Worker {
    axis unsigned id ∈ [0, 1, 2]
    without id ≡ 1
}

space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
}
```

#### Inner layer (`Worker`)

`Worker` has `rank() = 1`, `shape() = [3]`, `capacity() = 3`, `length() = 2`:

| Coordinate `id` | Original `Worker` position (`Worker.indices(w)`) | Membership | Compact `Worker` ordinal (`Worker.ordinal(w)`) |
| ---: | --- | --- | ---: |
| `0` | `[0]` | Admitted | `0` (`Worker[0]`) |
| `1` | `[1]` | **Excluded (inner hole)** | — |
| `2` | `[2]` | Admitted | `1` (`Worker[1]`) |

#### Outer layer (`Link`, unconstrained)

`Link` has `rank() = 2`, `shape() = [2, 2]`, `capacity() = 4`, `length() = 4` (no holes inherited from `Worker`):

| Outer compact ordinal | Outer indices `[i, j]` (`Link.indices(p)`) | Outer dense pos | `sender.id` | `sender` orig `Worker` pos | `sender` compact `Worker` ord | `receiver.id` | `receiver` orig `Worker` pos | `receiver` compact `Worker` ord |
| ---: | --- | ---: | ---: | --- | ---: | ---: | --- | ---: |
| `0` (`Link[0]`) | `[0, 0]` | `0` | `0` | `[0]` | `0` | `0` | `[0]` | `0` |
| `1` (`Link[1]`) | `[0, 1]` | `1` | `0` | `[0]` | `0` | `2` | `[2]` | `1` |
| `2` (`Link[2]`) | `[1, 0]` | `2` | `2` | `[2]` | `1` | `0` | `[0]` | `0` |
| `3` (`Link[3]`) | `[1, 1]` | `3` | `2` | `[2]` | `1` | `2` | `[2]` | `1` |

For `Link[3]`:
- Outer indices are `[1, 1]`.
- Each endpoint has coordinate `id = 2`, original `Worker` position `[2]`, and compact `Worker` ordinal `1`.

#### Adding an outer constraint on top of the compact inner axes

If `Link` additionally declares `without sender.id ≡ receiver.id`, the **outer** space acquires its own holes while its shape stays `[2, 2]`:
- `Link.shape()` = `[2, 2]`, `Link.capacity()` = `4`, `Link.length()` = `2`.
- Outer positions `[0, 0]` and `[1, 1]` are outer holes.
- `Link[0]` has outer indices `[0, 1]` (`sender.id = 0`, `receiver.id = 2`).
- `Link[1]` has outer indices `[1, 0]` (`sender.id = 2`, `receiver.id = 0`).

### Case B — Cross-check: IDs `[10, 20, 30]` with middle ID `20` excluded (`#4374` & `#4480`)

This cross-checks the derived invariant cited in `#4374` and `#4480`:

| Coordinate `id` | Original inner position | Membership | Compact inner ordinal | Outer positional index (when used as a nested axis) |
| ---: | ---: | --- | ---: | ---: |
| `10` | `0` | Admitted | `0` | `0` |
| `20` | `1` | **Excluded (inner hole)** | — | *(absent — never appears on outer axis)* |
| `30` | `2` | Admitted | `1` | `1` |

Member `30` simultaneously reports:
- coordinate value `id = 30`,
- original inner position `2` (`Inner.indices(p) = [2]`),
- compact inner ordinal `1` (`Inner.ordinal(p) = 1`),
- nested outer positional index `1` (`Outer.indices(outer_p)` contains `1` at that axis).

### Case C — Empty inner domain

If `Empty = Worker { without id ≽ 0 }` (admitted count `0`), then an outer space with `axis point<Empty> e ∈ Empty` and `axis point<Bit> b ∈ Bit` has:
- `shape() = [0, 2]`,
- `capacity() = 0`,
- `length() = 0`,
- no valid outer positional index or ordinal lookup (`Outer[0]` traps).

---

## Domain queries, member order, and decline boundaries

Existing domain operations on a concrete space `S` (`crates/radix-intrinsics/src/registry.rs`):

| Query | Meaning under Rulings 2–5 | Current live support | Target / decline conditions |
| --- | --- | --- | --- |
| `S.rank()` | Number of explicitly declared outer axes (1 per named point or function axis; flat `×` sums operands). | Flat ordinary spaces | Exact integer for ordinary spaces. Mapping spaces currently refuse `rank()` with `E2039` (only `capacity()`, `length()`, and `ordinal()` pass the mapping-receiver gate). |
| `S.shape()` | List of outer axis extents. For a nested axis over `Inner`, extent is `Inner.length()` (never `Inner.capacity()`). | Flat ordinary spaces | Declines when an axis extent depends on unresolved size parameters (`E2042`) or when inner count is deferred/unresolvable (`E2043`). Mapping spaces have no positional shape (`E2039`). |
| `S.capacity()` | Product of outer axis extents (rectangular capacity including outer holes only). | Flat ordinary spaces; mapping spaces within count budget | Declines with `E2041` (`> 131,072`-bit numeric budget), `E2042` (unresolved size params), `E2043` (deferred predicate count), or `E0972` (destination integer too narrow). Note: factored display via `faber debug spaces` has a separate `4,096`-byte display limit. |
| `S.length()` | Count of admitted outer members (excluding outer holes). | Flat ordinary spaces; mapping spaces within count budget | Same decline conditions as `S.capacity()` (`E2041`, `E2042`, `E2043`, `E0972`). For an empty inner domain, yields `0`. |
| `S[i]` | Member at compact outer ordinal `i` (last axis varies fastest). Traps if `i` is out of range or `S` is empty. | Flat ordinary spaces; mapping spaces on CLIF host (ordinals `< 2^64` on oversized codomain shortcut) | Device targets refuse mapping lookup (`E1741`). Source emitters refuse mapping values (`E1765`). MIR declines unimplemented layouts via `MirError::not_yet`. |
| `S.ordinal(p)` | Compact ordinal of point `p` interpreted in domain `S`. `S` may be a superset (for example `Worker.ordinal(senior)`). | Flat ordinary spaces; bounded closure mappings on CLIF host | Preserves coordinate identity; never reinterprets ordinals. Closure inverse budget: `≤ 256` admitted inputs, `≤ 256` dense positions for nonempty input, and `inputs × bit_length(codomain_count) ≤ 4,096`. Host `space_query.rs` declines device queries, non-concrete layouts, wide filtered queries, and extents/ordinals exceeding host index arithmetic (`MirError::not_yet`). |
| `S.indices(p)` | Original outer positional indices of point `p` in domain `S` (compact inner ordinals for nested axes; original positions for flat axes). | Flat ordinary spaces | Mapping spaces have **no** positional indices (refused with `E2039`). Same host `space_query.rs` limits on device/non-concrete/oversized queries. |
| `p.ordinal()` / `p.indices()` | Convenience receivers equivalent to `S.ordinal(p)` / `S.indices(p)` for `p`'s declared domain `S` (Rulings 6A/6B/7, `#4418`). | **Not yet implemented** (tracked in `#4480`) | Inherits exact widths, budgets, and decline rules of `S.ordinal(p)` / `S.indices(p)`. User-declared methods colliding with applicable intrinsics are rejected (Ruling 7). |

### Related static and runtime refusal codes

| Code | Meaning | Trigger context |
| --- | --- | --- |
| `E1997` (`SpaceDuplicateAxis`) | Duplicate axis name | Flat `×` product or repeated axis name in one `space` |
| `E1998` (`SpaceDuplicateMethod`) | Duplicate method/member name | Flat `×` product or repeated member name in one `space` |
| `E2001` (`SpaceAxisDuplicateCoordinate`) | Duplicate coordinate value in axis domain | Axis literal list or specialized range collision |
| `E2006` (`SpaceAxisElementTypeMismatch`) | Axis coordinate/bound type mismatch | Coordinate or bound incompatible with declared axis type |
| `E2022` (`SpaceCapacityOverflow`) | Capacity overflow | Rectangular capacity exceeds representable limit |
| `E2025` (`SpacePointDuplicateCoordinate`) | Duplicate coordinate in point literal | Same axis assigned twice in point construction |
| `E2026` (`SpacePointCoordinateOutOfDomain`) | Coordinate outside axis domain | Static point literal outside axis choices |
| `E2027` (`SpacePointExcludedByPredicate`) | Point violates `with`/`without` predicate | Static point literal falls in a hole |
| `E2030` (`SpaceSetIncompatible`) | Incompatible space operands | `∪`, `∩`, `∖`, or relation on mismatched axes/bindings |
| `E2037` (`SpaceRelationNotProvable`) | Space relation cannot be proven statically | Subset/equality check undecided statically |
| `E2039` (`SpaceMappingNotImplemented`) | Unsupported finite function-space op | Unimplemented mapping query or positional operation |
| `E2040` (`SpaceMappingClosureUnproven`) | Unproven mapping closure | Closure not proven total/deterministic into target space |
| `E2041` (`SpaceCountBudgetExceeded`) | Exceeds `131,072`-bit count budget | Numeric `capacity()` / `length()` beyond budget |
| `E2042` (`SpaceCountUnresolved`) | Unresolved size parameter | Numeric count on unspecialized generic space |
| `E2043` (`SpaceCountPredicateDeferred`) | Deferred predicate count | Membership predicate not countable statically |
| `E1741` | Device mapping refusal | Metal/device emission of mapping lookup or application |
| `E1765` | Source-emitter mapping refusal | C, Go, Python, Rust, Swift, TS emitters on mapping values |

For measured per-target evidence on existing spaces and finite function spaces, see [`docs/verification/space-conformance.md`](../verification/space-conformance.md) and [`docs/design/function-space-targets.md`](function-space-targets.md).

---

## Current support vs. target contract

| Capability | Current live support | Target contract (`#4404`) |
| --- | --- | --- |
| Flat ordinary spaces (`Patch<size Side>`) | Supported on host (`clif-jit`, `clif`) and device KIR (`cranelift`, `metal4`) | Unchanged |
| Flat product `×` collision errors (`E1997`, `E1998`) | Enforced in `radix-semantic` | Unchanged |
| Implied zero-start axis ranges (`exclusive N`, `inclusive N`) | Not yet accepted (`0 ‥ N` / `0 … N` required) | Ruling 1 (`#4403`) |
| Named point-valued axes (`axis point<Worker> sender ∈ Worker`) | Not yet resolved or lowered | Rulings 2 & 3 (`#4405`–`#4409`) |
| Compact inner membership extent (`Inner.length()`) | Not yet applicable | Ruling 3 (`#4407`–`#4409`) |
| Axis type vs. axis domain compatibility | Scalar/range axes only (`E2006`) | Ruling 5 (`#4405`, `#4407`) |
| Individual point store checks (`point<Worker>` → `point<Senior>`) | Global subset only (`table_relations.rs:812`) | Ruling 4 (`#4478`, `#4479`) |
| `S.rank()`, `S.shape()`, `S.capacity()`, `S.length()`, `S[i]`, `S.ordinal(p)`, `S.indices(p)` | Supported on flat ordinary spaces (mapping limits above) | Extended to nested point axes (`#4408`) |
| `p.ordinal()` / `p.indices()` on point receiver | Not yet implemented | Rulings 6A/6B/7 (`#4480`) |
| Function spaces `D → C` | CLIF host only; `E1741` on device, `E1765` on source emitters | Named function axis contributes 1 dim (Ruling 2) |

---

## Downstream tracking

All implementation work remains **parked** until operator authorization. The work order from [`#4395`](https://github.com/faberlang/faber/issues/4395) is:

| Issue | Deliverable | Direct prerequisites | Relationship to `#4404` |
| --- | --- | --- | --- |
| [`#4403`](https://github.com/faberlang/faber/issues/4403) | Accept implied zero-start ranges in finite axis domains | Independent | Supplies Ruling 1 (`exclusive 4`, `exclusive 8`) |
| [`#4405`](https://github.com/faberlang/faber/issues/4405) | Resolve an admitted space as a named point-coordinate domain | `#4404` | Implements Rulings 2 & 5 resolution + cycle checks |
| [`#4406`](https://github.com/faberlang/faber/issues/4406) | Type nested point projections and normalize endpoint predicates | `#4405` | Implements Ruling 2 projection typing |
| [`#4407`](https://github.com/faberlang/faber/issues/4407) | Count and encode structured coordinates using inner member order | `#4406` | Implements Ruling 3 compact inner indexing & Ruling 5 |
| [`#4408`](https://github.com/faberlang/faber/issues/4408) | Lower structured point construction, projection, and host queries | `#4407` | Host MIR lowering for nested points and queries |
| [`#4409`](https://github.com/faberlang/faber/issues/4409) | Traverse and reduce filtered named coordinates on the host | `#4408` | Host traversal and reductions over `Link` |
| [`#4410`](https://github.com/faberlang/faber/issues/4410) | Preserve nested domain references and paths through imports and caches | `#4406`, `#4373` | Cross-module and v2 IR cache persistence |
| [`#4411`](https://github.com/faberlang/faber/issues/4411) | Publish the repeated-domain host conformance case | `#4403`, `#4409`, `#4410`, `#4479`, `#4480` | End-to-end 32-worker / 224-link conformance proof |
| [`#4478`](https://github.com/faberlang/faber/issues/4478) | Classify individual point stores by destination membership | `#4404` | Implements Ruling 4 static classification |
| [`#4479`](https://github.com/faberlang/faber/issues/4479) | Enforce unresolved point membership once at a host destination | `#4478` | Implements Ruling 4 single runtime trap on host |
| [`#4480`](https://github.com/faberlang/faber/issues/4480) | Expose point ordinal and positional queries through existing domain operations | `#4404` | Implements Rulings 6A/6B/7 on point receivers |

Separate follow-on specifications (`#4418` families, `#4429` relations, `#4439` fields, `#4447` instance lifecycle) own their own unsettled design choices and are outside the scope of this document.

### Items deferred to implementation PRs for operator review

This specification adds **no** new language syntax or semantics beyond approved Rulings 2–5. During implementation, reviewers should confirm:

- Exact diagnostic code assignments and English/Latin wording for new Ruling 4/5 compile-time errors (for example static invalid point store vs. invalid whole-source axis domain) in `#4478` and `#4405`.
- Exact target-refusal diagnostics on source emitters and device backends for structured point axes and unresolved runtime point membership checks (`#4408`, `#4479`).
