# Bounded Space Families, Dependent Sums, and Sections

This is the approved specification for [#4418](https://github.com/faberlang/faber/issues/4418) and Track 3 ([#4397](https://github.com/faberlang/faber/issues/4397)). The [combined operator ruling](https://github.com/faberlang/faber/issues/4374#operator-ruling-for-tracks-37) governs the new family surface. The implementation order follows the issue prerequisites.

## 1. Authority and support

See [space conformance](../verification/space-conformance.md) and [function-space targets](function-space-targets.md) for the compiler baseline. Examples marked as target syntax require downstream compiler work.

The [approved generic forms](https://github.com/faberlang/faber/issues/4418#issuecomment-8233377917), [Ruling 6A](https://github.com/faberlang/faber/issues/4418#issuecomment-8233746439), [Ruling 6B](https://github.com/faberlang/faber/issues/4418#issuecomment-8233784477), [Ruling 7](https://github.com/faberlang/faber/issues/4418#issuecomment-8233974172), and [Revised Ruling 8](https://github.com/faberlang/faber/issues/4418#issuecomment-8234092529) govern the existing decisions in this specification.

### Current Baseline Summary

At the current baseline (`grammar/sources/source.fg`, `crates/radix-types/src/space.rs`, `crates/radix-intrinsics/src/registry.rs`, `crates/radix-mir-lower/src/lower/runtime.rs`):

- `spatium_decl := 'spatium' IDENTIFIER generic_params? ('{' space_member* '}' | '=' space_expr)` accepts compile-time `generic_params` (such as `<size Side>`), **not** runtime value parameters `(point<T> team)`.
- `space_axis_decl := 'axis' ('magnitudo' | type_annotation) IDENTIFIER '∈' space_axis_domain` accepts static finite axis domains only (`E2003` `SpaceAxisDomainRuntimeDependent` and `E2018` `SpacePredicateRuntimeInput` reject runtime values in axis domains and predicates).
- `space_expr` supports postfix specialization/refinement (`S<...>`, `S { ... }`), product (`×`), intersection (`∩`), union (`∪`), difference (`∖`), and right-associative finite function spaces (`→`).
- Existing intrinsic methods on concrete `Space` receivers are registered in `crates/radix-intrinsics/src/registry.rs` with canonical Latin keys: `longitudo` (`length`), `rank` (`rank`), `shape` (`shape`), `capacitas` (`capacity`), `ordinalis` (`ordinal`), and `indices` (`indices`). Concrete `Point` receivers support `ordinal()` and positional `indices()`. See [PR #4511](https://github.com/faberlang/faber/pull/4511).
- **Note on example syntax:** Illustrative examples below use `exclusive N` (Latin `ante N`) for zero-start axis ranges per settled `#4403` Ruling 1; both forms are covered by the structured-point conformance fixtures.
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
# Form A: domain witness `space T`, point argument `point<T> team`
space Worker<space T, size MaxSlots>(point<T> team) {
    # `T` is a domain witness; `MaxSlots` is a compile-time size witness;
    # `team` is an immutable value argument of type `point<T>`.
}

# Form B: point-type parameter `point P`, point argument `P team`
space Worker<point P, size MaxSlots>(P team) {
    # `P` is a point type such as `point<Team>`.
    # Substituting `P = point<Team>` yields parameter `point<Team> team`.
}
```

Latin locale (`locale = "la"`) equivalents using canonical keywords (`spatium`, `punctum`, `magnitudo`):

```fab
# Form A (la)
spatium Worker<spatium T, magnitudo MaxSlots>(punctum<T> team) { ... }

# Form B (la)
spatium Worker<punctum P, magnitudo MaxSlots>(P team) { ... }
```

**Settled rules:**

- Both parameter kinds (`space T` and `point P`) are distinct from each other, from `size N` compile-time witnesses, from numeric generic families (`<float F>`, `<decimal D>`, `<signed I>`, `<unsigned U>`, `<bits B>`, `<word W>`, `<page P>`), and from the value argument `(…)`.
- Retain the originating domain of a `point P` parameter through substitution and monomorphization (tracked in `#4481`).
- There is **no generic point value** and **no implicit link** between independently declared `space T` and `point P` parameters (for example, `space Foo<space T, point P>(P x)` does **not** imply `P ≡ point<T>`).
- Swapped kinds (passing a point type where `space T` is expected, or a space name where `point P` is expected, or a point value in a type-argument slot) must be rejected at resolve/typecheck time.
- Generic parameter ordering relative to existing `generic_params` (`type_param_list`, `size_param_list`, `policy_param_list` in `grammar/sources/source.fg`) follows the existing rule that type/domain/point-type parameters precede `size` parameters, which precede `via` policy parameters.
- [Section 6](#6-approved-family-surface) governs specialization and member requirements.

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
| Positional `space S` | `S.shape()` | `shape` | Concrete only | Settled convention (6A); generic in `#4482` | Dense positional extents array. Requires rectangular layout evidence. |
| Positional `space S` | `S.indices(p)` | `indices` | Concrete only | Settled convention (6A); generic in `#4482` | Original positional axis indices of `p` in `S` (unaffected by holes). Unavailable on mapping spaces. |
| Concrete `space S` | `S[i]` | *(index syntax)* | Concrete only | Existing indexing syntax | Member at compact ordinal `i`; traps if out of range. Mapping spaces obey `D → C` ordinal rules. |
| Point `p` of declared domain `S` | `p.ordinal()` | `ordinalis` | Concrete points (`#4480`) | Generic in `#4482` | Equivalent to `S.ordinal(p)` under `S`'s exact width, budget, target, and failure rules. |
| Point `p` of positional domain `S` | `p.indices()` | `indices` | Concrete positional points (`#4480`) | Generic in `#4482` | Equivalent to `S.indices(p)` when `S` is positional; unavailable on mapping points. |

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
# [target contract: rejected under Ruling 7 — `ordinal` is reserved on points]
space Ticket {
    axis unsigned code ∈ exclusive 16
    fn ordinal() → unsigned ∴ code + 1
}
```

*Latin equivalent (`locale = "la"`):*

```fab
# [target contract: rejected under Ruling 7 — `ordinalis` is reserved on points]
spatium Ticket {
    axis insignatus code ∈ ante 16
    functio ordinalis() → insignatus ∴ code + 1
}
```

**Positive control (accepted — unrelated receiver type):**

```fab
# Valid: `class` is not a space, point, relation, or field.
class Label {
    let unsigned rank_num
    fn ordinal() → unsigned {
        return self.rank_num + 1
    }
}
```

The same receiver-specific rule applies as relation and field intrinsics are introduced under [#4429](https://github.com/faberlang/faber/issues/4429) and [#4439](https://github.com/faberlang/faber/issues/4439).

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
# illustrative surface for Revised Ruling 8
space Team {
    axis unsigned id ∈ exclusive 2    // 0 = Engineering, 1 = Marketing
}

# Constant family: slot domain does not depend on `team`.
space ConstantSlots(point<Team> team) {
    axis unsigned slot ∈ exclusive 4  // always {0, 1, 2, 3}
}

# Non-constant family with disjoint equal-size fibers.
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
# `Staff` supplies generic witness `size 8` but awaits `point<Team> team`.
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
| `10` | `{0, 1, 2, 3, 4, 5, 6, 7}` | `8` | `8` | `10` | `10` | **No** (envelope filter); direct extent holds 10 unless explicitly bounded by `assert` |

**Literal filter vs asserted bound (worked example):**

```fab
# Filtered envelope — n = 10 succeeds with capacity 8 and length 8.
space FilteredSlots(unsigned n) {
    axis unsigned slot ∈ exclusive 8
    with slot ≺ n
}

# Direct dependent extent — n = 10 succeeds with capacity 10 and length 10.
space DirectSlots(unsigned n) {
    axis unsigned slot ∈ exclusive n
}

# Hard bound requires an explicit check before applying the family:
fn make_bounded_count(unsigned n) → unsigned {
    assert n ≼ 8    // explicit trap if n ≻ 8
    return n
}
```

### 3.3 Holes, Positions, and Compact Ordinals (Worked Example)

Consistent with the current baseline (`corpus/reference/keyword/spatium/spatium.fab` and `docs/verification/space-conformance.md`), holes remove members without renumbering surviving dense axis positions:

```fab
# Current baseline, including the point query implementation in #4480.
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

**Empty fiber (target syntax):**

```fab
# Target syntax for the approved dependent binders.
space Team {
    axis unsigned id ∈ exclusive 3
}

# Fiber lengths: Team 0 → 2, Team 1 → 0 (empty fiber), Team 2 → 4.
space Roster(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
    without t.id ≡ 1
}

# Dependent sum over Team: 2 + 0 + 4 = 6 tagged members.
space AllAssignments = ∑ t ∈ Team { Roster(t) }

# Dependent product (sections) over Team: 2 × 0 × 4 = 0 sections.
space CompleteSchedules = ∏ t ∈ Team { Roster(t) }
```

*For `[2, 3, 4]` (changing `without t.id ≡ 1` to `without t.id ≡ 1 and slot ≽ 3`):* `AllAssignments` has `9` tagged members (offsets `[0, 2, 5, 9]`), and `CompleteSchedules` has `24` sections (mixed radices `[2, 3, 4]`). A section `s` satisfies:
- `s(Team[0])` ∈ `{0, 1}` (radix 2),
- `s(Team[1])` ∈ `{0, 1, 2}` (radix 3),
- `s(Team[2])` ∈ `{0, 1, 2, 3}` (radix 4).

And with `Roster` returning a constant domain `Slot` of length `4`, `∑ t ∈ Team { Slot }` is isomorphic to `Team × Slot` (up to explicit sum-member packaging) and `∏ t ∈ Team { Slot }` is isomorphic to `Team → Slot`.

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

## 4. Witness scope and compatibility

An applied domain is valid wherever its immutable argument and the evidence
needed to interpret its values remain in scope. Bind a mutable argument to
an immutable witness before applying a family. When a local point must
outlive its witness, explicitly construct a tagged dependent-sum member
from the base point and a point in its fiber. The tagged member carries the
evidence needed for destructuring. Implicit existential packaging is outside
this contract.

Domain compatibility uses existing identity, normalization, and proof rules.
An unresolved equivalence requirement fails at typecheck. Individual point
stores follow [Ruling 4](https://github.com/faberlang/faber/issues/4404#issuecomment-8233189373).

---

## 5. Failure Phases and Diagnostics

This table records **when** each class of invalid program must fail. The enforcing implementation owns diagnostic allocation and locale parity.

| Condition | Failure phase | Behavior / rationale |
| --- | --- | --- |
| Unknown equality between dependent domains or arguments (unproven equivalence where compatibility is required) | **Typecheck** | Reject statically; never assume equal cardinality implies equality (Revised Ruling 8). |
| Swapped generic kinds (e.g., `space` where `point` expected, value in type slot, invented tie between independent `T` and `P`) | **Resolve / Typecheck** | Reject explicitly (`#4481`). |
| Cyclic axis references (e.g., `a` bounded by `b` and `b` bounded by `a`, or self-bound) | **Typecheck / Normalization** | Reject statically using earlier-axis scope (`#4421`). Existing cyclic derived-space definitions use `E1999` (`SpaceDerivedCycle`). |
| Cyclic space family definition | **Resolve / Typecheck** | Reject statically (`E1999` `SpaceDerivedCycle` precedent). |
| Partial family alias used where a concrete domain is required (`Staff.length()`, `point<Staff>`, `for from Staff`) | **Typecheck** | Reject statically — a partially applied family has no single domain, cardinality, or shape. |
| Calling `S.rank()`, `S.shape()`, or `S.indices(p)` on a non-positional domain (e.g., mapping space `D → C`) | **Typecheck** (or monomorphization check for generic `S`) | Reject statically; never synthesize a placeholder shape. |
| Calling `S.shape()` on a true ragged dependent sum/section | **Typecheck** | Rectangular queries require layout evidence. |
| Intrinsic name collision on a space, point, relation, or field declaration | **Resolve / Typecheck (declaration)** | Reject user method declaration with explanatory diagnostic (Ruling 7). Unrelated receivers accepted. |
| Impure, mutating, allocating, or unsupported expression in a dependent axis bound or family predicate | **Typecheck / Normalization** | Reject statically (extends existing `E2017`–`E2021` predicate rules; see [Section 6](#6-approved-family-surface)). |
| Mutable value passed as a family value argument | **Typecheck** | Reject statically — family arguments must be immutable witnesses. |
| Dependent value escaping the scope of its witness evidence | **Typecheck** | Diagnose statically. An explicitly tagged sum value retains its base witness. |
| Empty base in sum / product | **Valid (not an error)** | Sum has `length() == 0`; product/section has `length() == 1` (unique empty section). |
| Empty fiber in sum / product | **Valid (not an error)** | Sum skips empty fiber (`sum` of remaining lengths); product/section has `length() == 0`. |
| Indexing `S[i]` on an empty domain or out-of-range ordinal | **Runtime trap** | Matches existing `S[i]` trap semantics. |
| Runtime `n ≻ M` on fixed extent `M` filtered by `index ≺ n` | **Valid (not a trap)** | Admitted set is `[0, min(M, n))`, capacity stays `M`. Hard upper bound requires explicit `assert`. |
| Runtime point store failing destination membership check | **Runtime trap** when an unproved destination membership check fails, per [Ruling 4](https://github.com/faberlang/faber/issues/4404#issuecomment-8233189373). | A statically known violation is a compile-time error. |
| Unrestricted space-valued function (`fn f(...) → space`) or space stored in a variable/collection | **Parse / Resolve / Typecheck** | Explicitly excluded by Operator Decision 3. |
| Cross-module import/cache mismatch on family binders or substituted witness kinds | **Import / Cache validation** | Reject stale/mismatched serialized family descriptors (`#4423`). |
| Live mapping/family values on unsupported source emitters or device targets | **Target admission** | Explicit refusal (`E1765` / `E1741`); no silent narrowing or CPU fallback. |

---

## 6. Approved family surface

- **Specialization and aliases.** Use `Worker<Team, size 8>(team)` for
  `space T` and `Worker<point<Team>, size 8>(team)` for `point P`.
  `space Staff = Worker<size 8>` (Latin `spatium Staff = Worker<magnitudo 8>`)
  names a specialized family awaiting a value. `Staff(team)` applies it.
  Initial specialization is explicit. Inference and new interface bounds
  are outside this contract. Unconstrained points expose guaranteed intrinsics.
- **Binders.** Use `∑ t ∈ Team { Roster(t) }` and `∏ t ∈ Team { Roster(t) }`
  in space expressions in both locales. The binder names an admitted point of
  the base and is scoped to the braced domain body. Numeric reductions retain
  their expression grammar. [#4424](https://github.com/faberlang/faber/issues/4424)
  owns nested binders, precedence and round trips.
- **Ragged layout.** `length()` denotes the exact admitted count, subject to
  operation limits. `capacity()` requires an established envelope and uses the
  sum or product of fiber capacities. Tagged projection or destructuring
  exposes the base and local components. Rectangular queries require
  rectangular layout evidence. Sections use last-input-fastest order.
- **Bounds.** Permit literals, immutable arguments, size witnesses, strictly
  earlier axes, coordinate projections and existing admitted arithmetic and
  Boolean expressions. A zero-argument point method is admissible when
  existing space purity checks establish totality and determinism for the
  inputs in scope. Reject forward references, cyclic dependencies, arbitrary
  calls and effects. See [#4421](https://github.com/faberlang/faber/issues/4421).
- **Queries.** `p.ordinal()` and positional `p.indices()` use the corresponding
  query on the point's declared domain. [#4480](https://github.com/faberlang/faber/issues/4480)
  implements concrete receivers. [#4482](https://github.com/faberlang/faber/issues/4482)
  carries their domain capabilities, widths, budgets and refusals through
  generic resolution. Reserve only applicable names under Ruling 7.

## 7. Downstream implementation map

| Issues | Deliverable |
| --- | --- |
| `#4419`, `#4420`, `#4481` | Parse explicit specialization and scoped value arguments, validate compatibility and retain distinct generic kinds |
| `#4421`–`#4423` | Normalize bounds, evaluate admitted host members, and preserve binders across imports and caches |
| `#4424`–`#4427` | Parse and type the binders, lower tagged sums and implement the mixed-radix section codec |
| `#4428` | Publish family conformance evidence |
| `#4482` | Resolve generic queries by receiver capability |

---

## 8. Evidence and Reference Links

- **Architecture & planning:** `faberlang/faber#4374` (Composable computational spaces and typed instantiation), `#4397` (Bounded space families, dependent sums and sections), `#4418` (this specification).
- **Current space conformance evidence:** [`docs/verification/space-conformance.md`](../verification/space-conformance.md).
- **Dependent family, sum, and section conformance evidence (`#4428`):** [`docs/verification/dependent-family-conformance.md`](../verification/dependent-family-conformance.md).
- **Finite function-space target admission:** [`docs/design/function-space-targets.md`](function-space-targets.md).
- **Live grammar and locale registries:** [`grammar/sources/source.fg`](../../grammar/sources/source.fg), [`locale/en/pack.toml`](../../locale/en/pack.toml), [`locale/la/pack.toml`](../../locale/la/pack.toml), [`docs/design/diagnostic-code-allocation.tsv`](diagnostic-code-allocation.tsv).
- **Live corpus exemplars (current baseline):**
  - [`corpus/reference/keyword/spatium/spatium.fab`](../../corpus/reference/keyword/spatium/spatium.fab)
  - [`corpus/reference/concept/function-space/function-space.fab`](../../corpus/reference/concept/function-space/function-space.fab)
  - [`corpus/behavior/function-space-la/main.fab`](../../corpus/behavior/function-space-la/main.fab)
