# Bounded Space Families, Dependent Sums, and Sections

**Status:** Specification draft — **implementation paused** (PR for `faberlang/faber#4418`, Part of `#4397` under `#4374`).

**Scope:** Specification only. This document adds no grammar productions, locale pack entries, diagnostics, or Rust compiler changes. All downstream implementation issues (`#4419`–`#4428`, `#4481`, `#4482`) remain parked until the operator approves the open decisions listed in [Open Decisions for Operator Approval](#6-open-decisions-for-operator-approval).

## 1. Authority and Label Legend

Every statement and code example in this document carries one of four labels:

- **Current baseline** — behavior verified in the live compiler at the time of writing. See [`docs/verification/space-conformance.md`](../verification/space-conformance.md) and [`docs/design/function-space-targets.md`](function-space-targets.md).
- **Settled ruling** — operator-approved architectural or language decision recorded on `#4374` or `#4418`.
- **Derived outcome** — mathematical or semantic consequence forced by the settled rulings, finite-domain definitions, and existing Faber rules.
- **Proposed choice** — starting point or concrete alternative presented for operator approval. Proposed syntax is tagged `[proposed]` in comments and must not be assumed final for parser work.

### Current Baseline Summary

At the current baseline (`grammar/sources/source.fg`, `crates/radix-types/src/space.rs`, `crates/radix-intrinsics/src/registry.rs`, `crates/radix-mir-lower/src/lower/runtime.rs`):

- `spatium_decl := 'spatium' IDENTIFIER generic_params? ('{' space_member* '}' | '=' space_expr)` accepts compile-time `generic_params` (such as `<size Side>`), **not** runtime value parameters `(point<T> team)`.
- `space_axis_decl := 'axis' ('magnitudo' | type_annotation) IDENTIFIER '∈' space_axis_domain` accepts static finite axis domains only (`E2003` `SpaceAxisDomainRuntimeDependent` and `E2018` `SpacePredicateRuntimeInput` reject runtime values in axis domains and predicates).
- `space_expr` supports postfix specialization/refinement (`S<...>`, `S { ... }`), product (`×`), intersection (`∩`), union (`∪`), difference (`∖`), and right-associative finite function spaces (`→`).
- Existing intrinsic methods on concrete `Space` receivers are registered in `crates/radix-intrinsics/src/registry.rs` with canonical Latin keys: `longitudo` (`length`), `rank` (`rank`), `shape` (`shape`), `capacitas` (`capacity`), `ordinalis` (`ordinal`), and `indices` (`indices`). Concrete `Point` receivers currently have no built-in intrinsic methods.
- **Note on example syntax:** Illustrative examples below use `exclusive N` (Latin `ante N`) for zero-start axis ranges per settled `#4403` Ruling 1; current baseline examples in the corpus use `0 ‥ N`.
- Point assignability in `crates/radix-types/src/types/table_relations.rs` checks `self.space_ref_subset(source, destination) == Some(true)` (proven subset containment).
- Finite function-space target admission refuses live mapping values and queries on C, Go, Python, Rust, Swift, and TypeScript source emitters (`E1765`) and device MIR mapping lookup/application (`E1741`). Only CLIF host execution runs live mapping selection, application, and bounded closure inversion. See [`docs/design/function-space-targets.md`](function-space-targets.md).

---

## 2. Settled Rulings

### 2.1 Operator Decision 3 — Bounded Value Dependency (`#4374`)

Indexed space families introduce **bounded value dependency**:

1. A family may accept compile-time generic witnesses alongside immutable runtime value arguments.
2. The compiler retains only the evidence required to check **membership**, **projection**, and **application**.
3. A family argument alone introduces **no extra identity** (see [Section 2.7](#27-revised-ruling-8--family-application-and-identity-4418-comment-8234092529)).
4. **Explicitly out of scope (deferred):** unrestricted first-class space values, arbitrary space-returning functions, runtime type-level computation, and general dependent typing. Spaces remain domain declarations and type indices, never ordinary runtime values passed to arbitrary functions or stored in collections.

### 2.2 Approved Generic Parameter Forms (`#4418` comment `8233377917`)

Two alternative declaration heads are **approved** for parameterizing spaces over domains and point types:

```fab
// Form A: domain witness `space T`, point argument `point<T> team`
space Worker<space T, size MaxSlots>(point<T> team) {
    // `T` is a domain witness; `MaxSlots` is a compile-time size witness;
    // `team` is an immutable value argument of type `point<T>`.
}

// Form B: point-type parameter `point P`, point argument `P team`
space Worker<point P, size MaxSlots>(P team) {
    // `P` is a point type such as `point<Team>`.
    // Substituting `P = point<Team>` yields parameter `point<Team> team`.
}
```

Latin locale (`locale = "la"`) equivalents using canonical keywords (`spatium`, `punctum`, `magnitudo`):

```fab
// Form A (la)
spatium Worker<spatium T, magnitudo MaxSlots>(punctum<T> team) { ... }

// Form B (la)
spatium Worker<punctum P, magnitudo MaxSlots>(P team) { ... }
```

**Settled rules:**

- Both parameter kinds (`space T` and `point P`) are distinct from each other, from `size N` compile-time witnesses, from numeric generic families (`<float F>`, `<decimal D>`, `<signed I>`, `<unsigned U>`, `<bits B>`, `<word W>`, `<page P>`), and from the value argument `(…)`.
- Retain the originating domain of a `point P` parameter through substitution and monomorphization (tracked in `#4481`).
- There is **no generic point value** and **no implicit link** between independently declared `space T` and `point P` parameters (for example, `space Foo<space T, point P>(P x)` does **not** imply `P ≡ point<T>`).
- Swapped kinds (passing a point type where `space T` is expected, or a space name where `point P` is expected, or a point value in a type-argument slot) must be rejected at resolve/typecheck time.
- Generic parameter ordering relative to existing `generic_params` (`type_param_list`, `size_param_list`, `policy_param_list` in `grammar/sources/source.fg`) follows the existing rule that type/domain/point-type parameters precede `size` parameters, which precede `via` policy parameters.
- Member requirements (e.g., `team.members()`), inference, and specialization-site elision are **not** settled by this ruling; see [OD-4](#od-4--generic-member-requirements-inference-and-specialization-spelling).

### 2.3 Ruling 6A — Intrinsic Method Convention (`#4418` comment `8233746439`)

- Space and point intrinsics use **ordinary method-call syntax** (`S.length()`, `p.ordinal()`).
- **No new property or getter syntax** is introduced.
- Generic `space S` and `point P` parameters expose their guaranteed intrinsic methods under the same capability-based resolution principles as generic numeric families (tracked in `#4482`).
- User-declared coordinates (axes) and user-declared methods remain distinct from compiler-defined intrinsics. A user-defined method such as `members()` does not become an intrinsic and is not conferred by an unconstrained `point P` parameter.

### 2.4 Ruling 6B — Point Intrinsic `ordinal()` (`#4418` comment `8233784477`)

- **Every point type** exposes the `ordinal()` intrinsic (Latin `ordinalis()`), subject to its declared domain's ordinal capabilities:
  $$p.\text{ordinal}() \equiv S.\text{ordinal}(p)$$
  where $S$ is the point's current declared domain (not a recovered original or parent domain; domain recovery is outside this baseline).
- The return type obeys the **existing ordinal type and width rules** (`crates/radix-semantic/src/passes/typecheck/intrinsics.rs`):
  - Exact capacity/count where $c - 1 \le 2^{63} - 1$: default host integer (`signed`/`i64`).
  - Larger known exact bound: `unsigned[bit_len(c - 1)]` (with `u64` at 64 bits).
  - Unresolved or deferred capacity exceeding static width bounds: `inf`.
- Existing computational budgets, target restrictions, and failure semantics apply unchanged:
  - Mapping-point closure inversion budget (current baseline): at most `256` admitted inputs, at most `256` dense positions for nonempty inputs, and `inputs × bit_length(codomain_count) ≤ 4096`.
  - Oversized mapping codomain shortcut limit: ordinals below `2^64` for codomains provably at least `2^64`; at or above `2^64`, targeted runtime refusal.
  - Target refusals: `E1765` on source emitters and `E1741` on device MIR mapping lookup/application.
- Generic `point P` parameters expose `p.ordinal()` with the same mathematical meaning and call-site domain capabilities.
- Explicit domain-relative queries such as `Worker.ordinal(senior)` remain available and retain identical meaning (useful when evaluating a subdomain point against a superdomain).

### 2.5 Standard Query Family Surface (`#4374`)

The table below unifies existing concrete space intrinsics with the settled and planned generic/point queries. English and Latin method names reflect `locale/en/pack.toml`, `locale/la/pack.toml`, and `crates/radix-intrinsics/src/registry.rs`.

| Receiver | English call | Canonical Latin key | Current baseline | Target status | Semantics & result limits |
| --- | --- | --- | --- | --- | --- |
| Concrete or generic `space S` | `S.length()` | `longitudo` | Concrete only | Settled convention (6A); generic in `#4482` | Admitted member count; width follows `intrinsics.rs` (`i64`, `unsigned[W]`, or `inf`). Rejected on unapplied families. |
| Concrete or generic `space S` | `S.capacity()` | `capacitas` | Concrete only | Settled convention (6A); generic in `#4482` | Dense rectangular capacity (or exact mapping count for `D → C`); same width rules. Rejected on unapplied families. |
| Concrete or generic `space S` | `S.ordinal(p)` | `ordinalis` | Concrete only | Settled convention (6A); generic in `#4482` | Compact ordinal of `p` in `S` (`p`'s domain must be `S` or proven subset). Existing budgets & target refusals apply. |
| Positional `space S` | `S.rank()` | `rank` | Concrete only | Settled convention (6A); generic in `#4482` | Axis count of positional domain. Unavailable (no placeholder) on mapping spaces or unapplied families. |
| Positional `space S` | `S.shape()` | `shape` | Concrete only | Settled convention (6A); generic in `#4482` | Dense positional extents array. Unavailable on non-rectangular/ragged domains unless [OD-3](#od-3--ragged-layout-evidence-surface) defines a descriptor. |
| Positional `space S` | `S.indices(p)` | `indices` | Concrete only | Settled convention (6A); generic in `#4482` | Original positional axis indices of `p` in `S` (unaffected by holes). Unavailable on mapping spaces. |
| Concrete `space S` | `S[i]` | *(index syntax)* | Concrete only | Existing indexing syntax | Member at compact ordinal `i`; traps if out of range. Mapping spaces obey `D → C` ordinal rules. |
| Point `p` of declared domain `S` | `p.ordinal()` | `ordinalis` | Not yet implemented | **Settled (Ruling 6B)** (`#4480`, `#4482`) | Equivalent to `S.ordinal(p)` under `S`'s exact width, budget, target, and failure rules. |
| Point `p` of positional domain `S` | `p.indices()` | `indices` | Not yet implemented | **Planned** (`#4374`; confirm in [OD-6](#od-6--point-indices-intrinsic-and-remaining-query-rules)) | Equivalent to `S.indices(p)` when `S` is positional; unavailable on mapping points. |

Notes:
- **Generic capability guard:** An unconstrained `space S` parameter exposes only queries guaranteed for every admissible space (or guaranteed at monomorphization with call-site rejection when an unsupported positional query is instantiated on a mapping space — never inventing a placeholder shape or silent zero). Exact generic capability bounds are tracked in `#4482`.
- **Subdomain relativity:** If `Senior` is a strict subset of `Staff`, and `point<Senior> p` is passed where `point<Staff>` is expected, `p.ordinal()` uses `p`'s **current declared domain** (`Senior` inside a `point<Senior>` context; `Staff` inside a `point<Staff>` context or via explicit `Staff.ordinal(p)`).
- **Mapping points without positions:** A `point<Pixel → Bit>` has an `ordinal()` (subject to the closure inverse budget if closure-backed), but no positional `indices()` or rectangular `shape()`.

### 2.6 Ruling 7 — Intrinsic Name Collisions (`#4418` comment `8233974172`)

Option A is **approved**:

- Reserve applicable intrinsic method names on **spaces**, **points**, **relations**, and **fields**.
- Reject user-declared methods that collide with an applicable intrinsic at declaration time with an explanatory diagnostic naming the conflicting receiver category and reserved intrinsic.
- Generic and concrete calls must retain the same mathematical meaning (no shadowing where a generic `P.ordinal()` calls the intrinsic while a concrete `p.ordinal()` calls a user method).
- Unrelated receiver types (such as `class`, `record`, or `enum` values) retain full freedom to declare methods with those names.

**Negative example (rejected at declaration under Ruling 7):**

```fab
// [target contract: rejected under Ruling 7 — `ordinal` is reserved on points]
space Ticket {
    axis unsigned code ∈ exclusive 16
    fn ordinal() → unsigned ∴ code + 1
}
```

*Latin equivalent (`locale = "la"`):*

```fab
// [target contract: rejected under Ruling 7 — `ordinalis` is reserved on points]
spatium Ticket {
    axis insignatus code ∈ ante 16
    functio ordinalis() → insignatus ∴ code + 1
}
```

**Positive control (accepted — unrelated receiver type):**

```fab
// Valid: `class` is not a space, point, relation, or field.
class Label {
    let unsigned rank_num
    fn ordinal() → unsigned {
        return self.rank_num + 1
    }
}
```

*Boundary note for Ruling 7:* Confirm in [OD-6](#od-6--point-indices-intrinsic-and-remaining-query-rules) the exact per-receiver reservation list for `relation` and `field` (whose own specifications are `#4429` and `#4439`).

### 2.7 Revised Ruling 8 — Family Application and Identity (`#4418` comment `8234092529`)

This ruling **supersedes** any earlier proposal to reject a local point solely because its originating family arguments differ:

1. A parameterized space describes a **mathematical family of domains**, parameterized by compile-time generic witnesses and/or immutable runtime value arguments.
2. **Generic specialization** (`Worker<size 8>`) and **value application** (`Staff(team)`) remain distinct operations.
3. **Different arguments may produce equivalent domains.** The compiler may establish equivalence or containment using the domain definitions, existing identity rules, and available proofs (for example, constant families, equal evaluated bounds, or identical normalized predicates).
4. **Equal cardinality alone NEVER establishes compatibility.** Two domains with the same `length()` are incompatible unless their admitted member domains and identity rules match.
5. **Family application introduces no implicit tag, no extra coordinate, and no fresh nominal identity per argument.**
6. **A dependent sum explicitly preserves the originating index** as part of its member identity.
7. **Independent mutable runtime identity is established through instantiation** (separate epic `#4400`), never by family application.

#### Worked Example — Constant Family, Equivalent Domains, Equal Cardinality, and Tagged Sums

```fab
// [proposed] illustrative surface for Revised Ruling 8
space Team {
    axis unsigned id ∈ exclusive 2    // 0 = Engineering, 1 = Marketing
}

// Constant family: slot domain does not depend on `team`.
space ConstantSlots(point<Team> team) {
    axis unsigned slot ∈ exclusive 4  // always {0, 1, 2, 3}
}

// Non-constant family with disjoint equal-size fibers.
space DisjointSlots(point<Team> team) {
    axis unsigned slot ∈ exclusive 4
    with (when team.id ≡ 0 then slot ≺ 2 else slot ≽ 2)
}
```

| Pair of domains | Admitted members | Cardinality | Compatible? | Why (Revised Ruling 8) |
| --- | --- | --- | --- | --- |
| `ConstantSlots(Engineering)` vs `ConstantSlots(Marketing)` | `{0, 1, 2, 3}` vs `{0, 1, 2, 3}` | 4 vs 4 | **Yes (provably equivalent)** | Definition is constant in `team`; arguments produce the exact same local domain without introducing an implicit team tag. |
| `DisjointSlots(Engineering)` vs `DisjointSlots(Marketing)` | `{0, 1}` vs `{2, 3}` | 2 vs 2 | **No** | Equal cardinality alone never establishes compatibility; admitted member sets are disjoint. |
| Dependent sum `(Engineering, 0)` vs `(Marketing, 0)` over `ConstantSlots` | Tagged pairs `(0, 0)` vs `(1, 0)` | 8 total pairs | **Distinct members** | The dependent sum explicitly retains the originating base index as part of member identity. |

Because family application alone adds no tag, two workers sharing local slot `0` in `ConstantSlots(Engineering)` and `ConstantSlots(Marketing)` represent the same local slot coordinate; distinguishing them as distinct members requires either a dependent sum (which carries the `Team` index) or distinct runtime instances (created by instantiation under `#4400`).

---

## 3. Core Concepts & Derived Mathematical Outcomes

### 3.1 Partial Family Alias vs Full Application

A family that still awaits one or more runtime value arguments is **partially applied** and denotes a family, **not** a single finite domain:

```fab
// [proposed] `Staff` supplies generic witness `size 8` but awaits `point<Team> team`.
space Worker<size MaxSlots>(point<Team> team) {
    axis unsigned slot ∈ exclusive MaxSlots
    with slot ≺ team.limit
}

space Staff = Worker<size 8>
```

**Derived outcomes:**

- `Staff` is a **partial family alias**. It has **no** single `length()`, `capacity()`, `shape()`, `rank()`, or `ordinal()` space.
- Writing `Staff.length()`, `point<Staff>`, or `for from Staff` is a **typecheck error** (see [Section 5](#5-failure-phases-and-diagnostics)).
- Supplying the immutable value argument yields a domain instance relative to that scoped argument: `Staff(team)` (or `Worker<size 8>(team)`).
- Generic specialization (`<size 8>`) and value application (`(team)`) remain syntactically and semantically distinct; a runtime value is never promoted to a compile-time generic specialization.

### 3.2 Filtering Envelope vs Direct Dependent Extent (Derived Case)

Two distinct ways of bounding an axis by a runtime unsigned value `n` produce **different** capacities, lengths, and store-failure semantics.

1. **Fixed unsigned extent `M` filtered by `index ≺ n`:**
   - Admitted set: $[0, M) \cap [0, n) = [0, \min(M, n))$.
   - `capacity()` = **$M$** (fixed envelope).
   - `length()` = **$\min(M, n)$**.
   - **Original positions are preserved** (indices stay in `[0, M)`).
   - Exceeding the filtering envelope (`n ≻ M`) **cannot by itself trigger a store trap**, because the axis domain is bounded by `M` and the filter only selects the intersection.

2. **Direct dependent extent `n` (`axis unsigned index ∈ exclusive n`):**
   - Admitted set: $[0, n)$.
   - `capacity()` = **$n$**.
   - `length()` = **$n$**.
   - Enforcing an upper bound `n ≼ M` requires a **separate explicit check** (e.g., `require n ≼ M throw ...` or `assert n ≼ M`).

| Runtime `n` | Fixed `M = 8` filtered by `index ≺ n`: admitted set | Filtered `capacity()` | Filtered `length()` | Direct extent `n`: `capacity()` | Direct extent `n`: `length()` | Store trap on `n ≻ 8`? |
| --- | --- | --- | --- | --- | --- | --- |
| `0` | `∅` | `8` | `0` | `0` | `0` | No |
| `2` | `{0, 1}` | `8` | `2` | `2` | `2` | No |
| `8` | `{0, 1, 2, 3, 4, 5, 6, 7}` | `8` | `8` | `8` | `8` | No |
| `10` | `{0, 1, 2, 3, 4, 5, 6, 7}` | `8` | `8` | `10` | `10` | **No** (envelope filter); direct extent holds 10 unless explicitly bounded by `require`/`assert` |

**Literal filter vs asserted bound (worked example):**

```fab
// [proposed] Filtered envelope — n = 10 succeeds with capacity 8 and length 8.
space FilteredSlots(unsigned n) {
    axis unsigned slot ∈ exclusive 8
    with slot ≺ n
}

// [proposed] Direct dependent extent — n = 10 succeeds with capacity 10 and length 10.
space DirectSlots(unsigned n) {
    axis unsigned slot ∈ exclusive n
}

// Hard bound requires an explicit check before applying the family:
fn make_bounded_count(unsigned n) → unsigned {
    assert n ≼ 8    // explicit trap if n ≻ 8
    return n
}
```

### 3.3 Holes, Positions, and Compact Ordinals (Worked Example)

Consistent with the current baseline (`corpus/reference/keyword/spatium/spatium.fab` and `docs/verification/space-conformance.md`), holes remove members without renumbering surviving dense axis positions:

```fab
// Current baseline syntax (except `p.ordinal()`, which is Settled Ruling 6B / #4480).
space Item {
    axis unsigned id ∈ [10, 20, 30]
    without id ≡ 20
}
```

| Member | Coordinate `id` | Dense position (`Item.indices(p)`) | Compact ordinal (`Item.ordinal(p)` / `p.ordinal()`) |
| --- | --- | --- | --- |
| First admitted | `10` | `[0]` | `0` |
| Excluded hole | `20` | `[1]` *(not admitted)* | *(none)* |
| Second admitted | `30` | **`[2]`** | **`1`** |

- `Item.capacity()` is `3`, `Item.shape()` is `[3]`, `Item.rank()` is `1`, and `Item.length()` is `2`.
- **Nested positions** are checked independently: in a product `Outer × Inner`, an outer hole leaves outer dense positions intact and inner dense positions `[0, inner_extent)` intact; each axis tracks its own original position while compact ordinals skip excluded points.
- **Mapping points:** A point `point<Pixel → Bit>` has compact ordinal `0..7` (in base-`2` output order with the last input changing fastest) and exposes `p.ordinal()` within existing inversion limits, but has **no** positional `indices()` or rectangular `shape()`.

### 3.4 Dependent Sums and Dependent Products / Sections (Derived Cases)

Given a finite base domain $B$ and a family $F(b)$ yielding a finite domain for each admitted $b \in B$:

- **Dependent sum** ($\sum_{b \in B} F(b)$): each member is a tagged pair $(b, x)$ where $b \in B$ and $x \in F(b)$.
  - Total cardinality: $\left|\sum_{b \in B} F(b)\right| = \sum_{b \in B} |F(b)|$.
  - **Identity:** the base tag $b$ is explicitly retained as part of the member's identity (Revised Ruling 8). The same local value `0` under two distinct base tags `(b₀, 0)` and `(b₁, 0)` remains two distinct members.
  - **Compact ordinal layout** (for `#4426`): concatenate admitted fibers in base compact-ordinal order using prefix offsets $\text{off}_k = \sum_{j < k} |F(b_j)|$. Recovering $(b, x)$ from global ordinal $g$ finds the unique fiber with $\text{off}_k \le g < \text{off}_{k+1}$ and local ordinal $g - \text{off}_k$.

- **Dependent product / section** ($\prod_{b \in B} F(b)$): each member is a total dependent choice $s$ assigning one admitted point $s(b) \in F(b)$ to every admitted $b \in B$.
  - Total cardinality: $\left|\prod_{b \in B} F(b)\right| = \prod_{b \in B} |F(b)|$ (with empty product $= 1$).
  - **Mixed-radix codec** (for `#4427`): encode choice ordinals $(o_0, \dots, o_{k-1})$ with variable radices $(|F(b_0)|, \dots, |F(b_{k-1})|)$, last base member changing fastest (matching the existing `D → C` mapping-ordinal convention).

| Base $B$ | Fiber lengths $[|F(b)|]$ | Sum pairs $\sum |F(b)|$ | Sections $\prod |F(b)|$ | Notes |
| --- | --- | --- | --- | --- |
| Empty ($|B| = 0$) | `[]` | **`0`** | **`1`** | Empty sum has no pairs; empty product has the unique empty section (vacuous choice). |
| 3 members | **`[2, 0, 4]`** | **`6`** | **`0`** | Fiber 1 is empty: sum skips it (`2 + 0 + 4 = 6`); no total section can choose an element at fiber 1 (`2 × 0 × 4 = 0`). |
| 3 members | **`[2, 3, 4]`** | **`9`** | **`24`** | Sum pairs: `2 + 3 + 4 = 9`; sections: `2 × 3 × 4 = 24`. |
| Constant $F(b) \equiv C$ | $[|C|, \dots, |C|]$ | $|B| \cdot |C|$ | $|C|^{|B|}$ | Recovers ordinary Cartesian pairs $B \times C$ and total functions $B \to C$ up to explicit packaging. |

**True ragged axis & empty fiber (worked example, proposed syntax):**

```fab
// [proposed] Binder syntax is pending Operator Approval (see OD-1).
space Team {
    axis unsigned id ∈ exclusive 3
}

// Fiber lengths: Team 0 → 2, Team 1 → 0 (empty fiber), Team 2 → 4.
space Roster(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
    without t.id ≡ 1
}

// Dependent sum over Team: 2 + 0 + 4 = 6 tagged members.
space AllAssignments = sum t ∈ Team { Roster(t) }        // [proposed — see OD-1]

// Dependent product (sections) over Team: 2 × 0 × 4 = 0 sections.
space CompleteSchedules = product t ∈ Team { Roster(t) } // [proposed — see OD-1]
```

*For `[2, 3, 4]` (changing `without t.id ≡ 1` to `without t.id ≡ 1 and slot ≽ 3`):* `AllAssignments` has `9` tagged members (offsets `[0, 2, 5, 9]`), and `CompleteSchedules` has `24` sections (mixed radices `[2, 3, 4]`). A section `s` satisfies:
- `s(Team[0])` ∈ `{0, 1}` (radix 2),
- `s(Team[1])` ∈ `{0, 1, 2}` (radix 3),
- `s(Team[2])` ∈ `{0, 1, 2, 3}` (radix 4).

And with `Roster` returning a constant domain `Slot` of length `4`, `sum t ∈ Team { Slot }` is isomorphic to `Team × Slot` (up to explicit sum-member packaging) and `product t ∈ Team { Slot }` is isomorphic to `Team → Slot`.

### 3.5 Non-Materialization and Cost Budgets

Finite examples above **do not** imply that every family, sum, or section count must be materialized eagerly:

- **Distinct costs:** naming a family, validating a single member, counting symbolically, computing a single ordinal, and enumerating every member remain separate operations.
- **Inherited `#4278` budgets:**
  - `faber debug spaces --numeric`: `131072`-bit materialization limit.
  - Expression display: `4096`-byte limit.
  - Closure-backed `ordinal()` inversion: ≤ `256` admitted inputs, ≤ `256` dense positions for nonempty inputs, `inputs × bit_length(codomain_count) ≤ 4096`.
  - Oversized concrete mapping codomain (`≥ 2^64`) lookup/application shortcut: ordinals `< 2^64`.
- **No implicit enumeration or fallback:** if a count cannot be folded symbolically or exceeds its budget, report the explicit count/budget diagnostic (matching existing `E2041`/`E2042`/`E2043` categories) rather than looping over members silently.

---

## 4. Proposed Starting Points (Scoping, Arguments, and Escape)

Starting points carried from `#4374` (subject to operator confirmation in [Section 6](#6-open-decisions-for-operator-approval)):

1. **Immutable scoped arguments:** Value arguments passed to a space family must be immutable (`let` bindings, immutable parameters, compile-time constants, or point values). Passing a `mut` variable without freezing/snapshotting it into an immutable witness binding is rejected so a family's domain cannot mutate out from under live points.
2. **Explicit specialization first:** Initial implementation (`#4419`, `#4420`, `#4481`) uses explicit generic specialization (`Worker<size 8>(team)` or `Worker<Team, size 8>(team)`). Automatic inference of `space T` / `point P` / `size N` from call sites is held for operator review ([OD-4](#od-4--generic-member-requirements-inference-and-specialization-spelling)).
3. **Local application:** Applying a family to a runtime witness (`let point<Staff(team)> p ← ...`) is valid within the lexical scope where `team` and any bound witnesses remain alive and immutable.
4. **Diagnose escaping dependent values:** Under the starting-point policy, returning or storing a `point<Staff(team)>` (or a section/sum member whose domain evidence references local `team`) outside the scope where its evidence can be retained is diagnosed at typecheck time. Whether to permit an owning/packaged escape form is [OD-2](#od-2--dependent-value-escape-policy).

---

## 5. Failure Phases and Diagnostics

This table records **when** each class of invalid program must fail. Specific new diagnostic codes (`E2xxx`) are deferred to [OD-7](#od-7--diagnostic-code-allocation-and-failure-channel).

| Condition | Failure phase | Behavior / rationale |
| --- | --- | --- |
| Unknown equality between dependent domains or arguments (unproven equivalence where compatibility is required) | **Typecheck** | Reject statically; never assume equal cardinality implies equality (Revised Ruling 8). |
| Swapped generic kinds (e.g., `space` where `point` expected, value in type slot, invented tie between independent `T` and `P`) | **Resolve / Typecheck** | Reject explicitly (`#4481`). |
| Cyclic axis references (e.g., `a` bounded by `b` and `b` bounded by `a`, or self-bound) | **Typecheck / Normalization** | Reject statically via topological dependency check (`#4421`). Existing cyclic derived-space definitions use `E1999` (`SpaceDerivedCycle`). |
| Cyclic space family definition | **Resolve / Typecheck** | Reject statically (`E1999` `SpaceDerivedCycle` precedent). |
| Partial family alias used where a concrete domain is required (`Staff.length()`, `point<Staff>`, `for from Staff`) | **Typecheck** | Reject statically — a partially applied family has no single domain, cardinality, or shape. |
| Calling `S.rank()`, `S.shape()`, or `S.indices(p)` on a non-positional domain (e.g., mapping space `D → C`) | **Typecheck** (or monomorphization check for generic `S`) | Reject statically; never synthesize a placeholder shape. |
| Calling `S.shape()` on a true ragged dependent sum/section | **Typecheck** (pending [OD-3](#od-3--ragged-layout-evidence-surface)) | Must not lie with a rectangular extent array. |
| Intrinsic name collision on a space, point, relation, or field declaration | **Resolve / Typecheck (declaration)** | Reject user method declaration with explanatory diagnostic (Ruling 7). Unrelated receivers accepted. |
| Impure, mutating, allocating, or unsupported expression in a dependent axis bound or family predicate | **Typecheck / Normalization** | Reject statically (extends existing `E2017`–`E2021` predicate rules; exact subset in [OD-5](#od-5--admissible-pure-expressions-and-cyclic-axis-rules)). |
| Mutable value passed as a family value argument | **Typecheck** | Reject statically — family arguments must be immutable witnesses. |
| Dependent value escaping the scope of its witness evidence | **Typecheck** | Diagnose statically unless an approved owning/packaged escape form ([OD-2](#od-2--dependent-value-escape-policy)) retains the evidence. |
| Empty base in sum / product | **Valid (not an error)** | Sum has `length() == 0`; product/section has `length() == 1` (unique empty section). |
| Empty fiber in sum / product | **Valid (not an error)** | Sum skips empty fiber (`sum` of remaining lengths); product/section has `length() == 0`. |
| Indexing `S[i]` on an empty domain or out-of-range ordinal | **Runtime trap** | Matches existing `S[i]` trap semantics. |
| Runtime `n ≻ M` on fixed extent `M` filtered by `index ≺ n` | **Valid (not a trap)** | Admitted set is `[0, min(M, n))`, capacity stays `M`. Hard upper bound requires explicit `require`/`assert`. |
| Runtime point store failing destination membership check | **Runtime check** (per `#4404` Ruling 4; channel in [OD-7](#od-7--diagnostic-code-allocation-and-failure-channel)) | Must not silently admit an out-of-domain point. |
| Unrestricted space-valued function (`fn f(...) → space`) or space stored in a variable/collection | **Parse / Resolve / Typecheck** | Explicitly excluded by Operator Decision 3. |
| Cross-module import/cache mismatch on family binders or substituted witness kinds | **Import / Cache validation** | Reject stale/mismatched serialized family descriptors (`#4423`). |
| Live mapping/family values on unsupported source emitters or device targets | **Target admission** | Explicit refusal (`E1765` / `E1741`); no silent narrowing or CPU fallback. |

---

## 6. Open Decisions for Operator Approval

Implementation of `#4419`–`#4428`, `#4481`, and `#4482` must confirm the following **seven** design decisions. None of these are silently assumed settled by this specification.

### OD-1 — Partial Family Alias and Domain Binder Spellings

- **Context:** We need concrete syntax for (a) partial family aliases, (b) dependent sum (`Σ`) binders, and (c) dependent product/section (`Π`) binders, with full `en` and `la` locale parity (`grammar/sources/source.fg` and `locale/{en,la}/pack.toml`). Notice that `summa`/`sum` and `factum`/`product` already exist as glossary keywords in `locale/en/pack.toml` and `locale/la/pack.toml`.
- **Proposed starting point:**
  - Partial alias reuses existing `=` syntax:
    - `en`: `space Staff = Worker<size 8>`
    - `la`: `spatium Staff = Worker<magnitudo 8>`
  - Dependent sum and product reuse existing `sum`/`product` (`summa`/`factum`) with explicit domain binder in `space_expr`:
    - `en`: `sum t ∈ Team { Roster(t) }` and `product t ∈ Team { Roster(t) }`
    - `la`: `summa t ∈ Team { Roster(t) }` and `factum t ∈ Team { Roster(t) }`
- **Alternatives:**
  - **Alt A (glyph binders):** `∑ t ∈ Team → Roster(t)` and `∏ t ∈ Team → Roster(t)` — compact and mathematical, but risks visual overlap with reduction glyphs `∑`/`∏` and right-associative function-space `→`.
  - **Alt B (typed binder):** `sum point<Team> t ∈ Team { Roster(t) }` — repeats the point type at the binder site; more verbose but makes the binder type explicit without checking `Team`.
  - **Alt C (parenthesized body):** `sum (t ∈ Team) Roster(t)` — avoids braces clashing visually with `space_refinement` `{ with ... }`.
- **Affects:** `#4419`, `#4424`, `#4425`.

### OD-2 — Dependent Value Escape Policy

- **Context:** A value like `point<Staff(team)>` references the runtime witness `team`. If a function creates a local `let point<Team> team ← ...` and tries to return a `point<Staff(team)>`, the caller may not have `team` in scope to verify membership, projection, or ordinal queries.
- **Proposed starting point (`#4374`):** **Strict lexical scope.** Diagnose any escaping dependent value whose witness evidence is not in scope at the return/storage boundary. Require callers who need a value to outlive `team` to widen explicitly into a non-dependent total space (such as the dependent sum `AllAssignments` that explicitly packages `(team, local_point)`).
- **Alternatives:**
  - **Alt A (owning/packaged escape):** Automatically package `(witness, value)` as an existential/dependent-sum wrapper when a value escapes, retaining runtime evidence. Trade-off: introduces implicit runtime payload and blurs Revised Ruling 8's distinction between an untagged local point and an explicitly tagged sum member.
  - **Alt B (explicit `pack` / `tag` constructor):** Keep implicit escape rejected, and provide an explicit conversion from `(team, point<Staff(team)>)` into `point<sum t ∈ Team { Staff(t) }>` so tagging is always author-written.
- **Affects:** `#4420`, `#4425`, `#4426`.

### OD-3 — Ragged Layout Evidence Surface

- **Context:** Rectangular spaces have fixed per-axis extents (`shape() → [3, 3]`, `indices(p) → [2]`). A true ragged dependent sum (e.g., lengths `[2, 0, 4]`) or section (mixed radices `[2, 3, 4]`) does **not** have a single dense rectangular shape across its local fibers.
- **Proposed starting point:**
  - `S.length()` returns the exact total count (`9` or `24` in the `[2, 3, 4]` example).
  - `S.capacity()` returns the sum/product of fiber **capacities** when every fiber has a fixed envelope (e.g., `[4, 4, 4]` → sum capacity `12`, section capacity `64`) — or is unavailable for unbounded/direct-dependent ragged families without a uniform envelope.
  - Rectangular `S.shape()` is **rejected** at typecheck on ragged sums/sections (no misleading placeholder array).
  - Expose base-plus-local coordinates explicitly via sum projection (`p.base` / `p.value` or equivalent binder pattern — syntax TBD alongside OD-1) rather than flattening ragged fibers into a fake rectangular `indices()`.
- **Alternatives:**
  - **Alt A (explicit ragged descriptor method):** Add a dedicated `S.fiber_lengths()` or `S.layout()` intrinsic returning a layout descriptor. Trade-off: adds a new intrinsic name that must be reserved under Ruling 7 and may materialize large bases (`|B|`).
  - **Alt B (bounding-box shape):** Return the rectangular envelope shape `[|B|, max_b |F(b)|]`. Trade-off: conflates capacity envelope with ragged structure and fails when fibers have heterogeneous ranks.
- **Affects:** `#4425`, `#4426`, `#4427`, `#4482`.

### OD-4 — Generic Member Requirements, Inference, and Specialization Spelling

- **Context:** The approved generic forms (`#4418` comment `8233377917`) distinguish `space T` and `point P`, but leave open: (1) how a body constrains a generic `team` argument to expose user-defined methods (e.g., `team.members()`), (2) whether `space T` may be inferred from `point<Team> team` at application sites, and (3) exact call/application specialization spelling.
- **Proposed starting point:**
  - **Explicit-only specialization** in the first milestone: `Worker<Team, size 8>(team)` for Form A and `Worker<point<Team>, size 8>(team)` for Form B.
  - **No space interfaces or user-method bounds** in this baseline (matches `#4482`: an unconstrained `point P` does not confer `members()`; concrete receivers keep their own methods).
  - Only compiler intrinsics (Rulings 6A/6B) are exposed on generic `space S` and `point P` parameters.
- **Alternatives:**
  - **Alt A (infer `T`/`P` from value argument):** Allow `Worker<size 8>(team)` when `team` has a concrete `point<Team>` type, eliminating redundant type arguments. Trade-off: complicates partial alias vs full application parsing and error reporting.
  - **Alt B (structural/interface bounds on spaces):** Allow `space T implements HasMembers` or `point P implements ...`. Trade-off: introduces a new constraint system explicitly deferred by `#4482`.
- **Affects:** `#4419`, `#4420`, `#4481`, `#4482`.

### OD-5 — Admissible Pure Expressions and Cyclic Axis Rules

- **Context:** Dependent bounds (`axis unsigned slot ∈ exclusive expr`) and family predicates (`with expr`) evaluate against immutable family arguments and earlier axes. We must define the exact pure-expression subset and dependency-order rules so normalization terminates, stays deterministic, and matches host/device semantics.
- **Proposed starting point:**
  - Reuse the existing space predicate/method purity rules (`E2010`–`E2021`): allow literals, immutable family value arguments, `size` witnesses, **strictly earlier** declared axes (by declaration order), point coordinate projections (`.field`), exact integer arithmetic (`+`, `-`, `*`, floor `/`, `%`), integer comparisons (`≡`, `≢`, `≺`, `≼`, `≻`, `≽`), Boolean connectives (`and`, `or`, `¬`), and single-level `when c then a else b`.
  - **Reject:** calls to arbitrary functions/methods, allocations, mutations, closures, floating-point comparisons in bounds, forward references to later axes, and self-references (strict declaration-order DAG; no cycle solver needed).
  - **Dependent equality:** syntactic/normalized structural equivalence of pure expressions plus known constant folding and existing `flow_range` / `Z3` facts where already integrated; unproven equalities fail at typecheck rather than deferring to runtime.
- **Alternatives:**
  - **Alt A (allow pure `space` methods in bounds):** Permit calling the point's own zero-arg pure methods (e.g., `team.limit()`). Trade-off: expands cross-module/cache serialization (`#4423`) and cycle detection (must inspect method call graph alongside axis DAG).
  - **Alt B (order-independent axis DAG with topological sort):** Allow an earlier axis to reference a later axis as long as no cycle exists. Trade-off: complicates human reading order and error locality compared to strict earlier-axis scoping.
- **Affects:** `#4421`, `#4422`, `#4423`, `#4425`.

### OD-6 — Point `indices()` Intrinsic and Remaining Query Rules

- **Context:** Ruling 6B settled `p.ordinal()` (`ordinalis`). The `#4374` query table also lists `p.indices()` (`indices`) for points of positional domains, and Ruling 7 covers `spaces`, `points`, `relations`, and `fields`.
- **Decisions requested:**
  1. Confirm that `p.indices()` ≡ `S.indices(p)` (Latin `p.indices()` ≡ `S.indices(p)`) is approved for every point of a positional domain `S`, returning the exact same positional index array type and failing on mapping/non-positional points identically to `S.indices(p)`.
  2. Confirm the exact reserved intrinsic name sets for `space`, `point`, `relation`, and `field` receivers so Ruling 7 diagnostics do not over-reserve names on `relation` or `field` before `#4429`/`#4439` finalize their method surfaces.
  3. Confirm whether `S.ordinal(p)` and `p.ordinal()` share the exact same diagnostic on generic `point P` when instantiated over a domain that lacks a supported target lowering (e.g. `E1765`/`E1741`) or exceeds the closure-inverse budget.
- **Affects:** `#4480`, `#4482`, `#4429`, `#4439`.

### OD-7 — Diagnostic Code Allocation and Failure Channel

- **Context:** Existing space diagnostics occupy `E1981`–`E2043` (`docs/design/diagnostic-code-allocation.tsv`). Family binders, partial aliases, dependent escape, Ruling 7 collisions, and explicit hard-bound checks need finalized diagnostic entries and failure channels.
- **Decisions requested:**
  1. Confirm whether explicit runtime membership/hard-bound violations trap (matching `S[i]` and `assert`) or offer a separate `⇥` fault variant (matching `.at()` / `.slice()`).
  2. Approve allocating new `E2xxx` codes (during `#4419`–`#4428` implementation PRs, keeping `docs/design/diagnostic-code-allocation.tsv` and `locale/{en,la}/pack.toml` in sync) rather than overloading existing generic type-mismatch codes.
- **Affects:** `#4419`–`#4428`, `#4481`, `#4482`.

---

## 7. Downstream Implementation Map

| Issue | Deliverable | Relevant sections of this spec | Blocked by operator decisions |
| --- | --- | --- | --- |
| `#4419` | Parse, bind, and re-emit parameterized space declarations and applications | §2.2, §3.1, §4 | OD-1, OD-4 (alias & param syntax) |
| `#4420` | Check scoped family witnesses and dependent point compatibility | §2.7, §3.1, §4, §5 | OD-2, OD-4, OD-5 |
| `#4421` | Normalize finite dependent bounds and reject cyclic axis references | §3.2, §5 | OD-5 |
| `#4422` | Evaluate a bound family once and iterate its admitted host members | §3.2, §3.3, §3.5 | OD-5 |
| `#4423` | Serialize family binders and validate substitution on import | §2.2, §2.7, §5 | OD-1, OD-5 |
| `#4424` | Add domain-valued summation and product binders to space expressions | §3.4 | OD-1 |
| `#4425` | Type dependent sums and products and retain bounded count expressions | §3.4, §3.5 | OD-1, OD-3, OD-5 |
| `#4426` | Lower compact tagged sums and recover local member ordinals | §2.7, §3.4 | OD-2, OD-3 |
| `#4427` | Select and apply sections with a mixed-radix host codec | §3.4, §3.5 | OD-3 |
| `#4428` | Verify dependent binder round trips and publish family conformance | §3.2–§3.5, §5 | All above |
| `#4481` | Resolve `space` witnesses and `point` type parameters as distinct generic kinds | §2.2 | OD-4 (specialization elision only; core forms settled) |
| `#4482` | Resolve generic space and point queries by receiver capability | §2.3, §2.4, §2.5, §2.6 | OD-6 |

---

## 8. Evidence and Reference Links

- **Architecture & planning:** `faberlang/faber#4374` (Composable computational spaces and typed instantiation), `#4397` (Bounded space families, dependent sums and sections), `#4418` (this specification).
- **Current space conformance evidence:** [`docs/verification/space-conformance.md`](../verification/space-conformance.md).
- **Finite function-space target admission:** [`docs/design/function-space-targets.md`](function-space-targets.md).
- **Live grammar and locale registries:** [`grammar/sources/source.fg`](../../grammar/sources/source.fg), [`locale/en/pack.toml`](../../locale/en/pack.toml), [`locale/la/pack.toml`](../../locale/la/pack.toml), [`docs/design/diagnostic-code-allocation.tsv`](diagnostic-code-allocation.tsv).
- **Live corpus exemplars (current baseline):**
  - [`corpus/reference/keyword/spatium/spatium.fab`](../../corpus/reference/keyword/spatium/spatium.fab)
  - [`corpus/reference/concept/function-space/function-space.fab`](../../corpus/reference/concept/function-space/function-space.fab)
  - [`corpus/behavior/function-space-la/main.fab`](../../corpus/behavior/function-space-la/main.fab)
