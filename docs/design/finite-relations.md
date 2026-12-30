# Finite binary relations: point laws and operator surface

This specification satisfies [#4429](https://github.com/faberlang/faber/issues/4429)
(Part of [#4398](https://github.com/faberlang/faber/issues/4398) under
[#4374](https://github.com/faberlang/faber/issues/4374)). It defines the semantic
contract for typed finite binary relations independent of surface spelling,
records the current compiler boundary, and isolates every unsettled syntax,
naming, snapshot, and cost-limit choice for operator approval before `#4430`+
implementation begins.

**No syntax, grammar, parser, type-checker, or runtime changes ship in this PR.**
Every code example that uses proposed relation syntax is explicitly labeled
**proposed — not yet parsed/executed**.

---

## 1. Status ledger: settled rulings vs. open proposals

| Item | Status | Authority |
| --- | --- | --- |
| Distinct semantic type for binary relations; reuse finite mapping representations where appropriate | **Settled** | Operator Decision 2 ([#4374](https://github.com/faberlang/faber/issues/4374)) |
| A relation is a subset of ordered pairs `(a, b)` over two endpoint domains `A` and `B`; either endpoint may be fixed for a query; symmetry requires an extra constraint | **Settled** | Operator Decision 2 ([#4374](https://github.com/faberlang/faber/issues/4374)) |
| Ordinary method-call syntax for intrinsics (no new getter/property syntax); generic `space S` / `point P` parameters preserve intrinsic semantics | **Settled** | Ruling 6A ([#4418](https://github.com/faberlang/faber/issues/4418#issuecomment-8233746439)), Ruling 6B ([#4418](https://github.com/faberlang/faber/issues/4418#issuecomment-8233784477)) |
| Applicable intrinsic method names are reserved on spaces, points, relations, and fields; conflicting user-declared methods are rejected with an explanatory diagnostic | **Settled** | Ruling 7 ([#4418](https://github.com/faberlang/faber/issues/4418#issuecomment-8233974172)) |
| Domain equivalence/containment follows domain definitions and proofs; equal cardinality alone never establishes compatibility | **Settled** | Revised Ruling 8 ([#4418](https://github.com/faberlang/faber/issues/4418#issuecomment-8234092529)) |
| Mathematical reference oracle `A → (B → Bit)`, canonical right-fastest ordering, counting laws, fiber double-counting, converse involution, empty-side/middle laws, snapshot/equality/cost laws, and preservation of numeric contraction | **Derived** | Follow mathematically from Decision 2, Ruling 8, and existing finite function spaces (`docs/verification/space-conformance.md`) |
| Relation domain operator spelling, precedence, associativity, and keyword alternative | **Open — operator approval required** | Section 8, Decision D1 |
| Endpoint names, membership query, fiber queries, converse, Boolean algebra, and relational composition spellings (en & la) | **Open — operator approval required** | Section 8, Decision D2 |
| True-pair domain view / snapshot formation syntax and lifetime semantics | **Open — operator approval required** | Section 8, Decision D3 |
| Operational limits for relation equality, closure-backed ordinal inversion, and cross-domain refinement composition | **Open — operator approval required** | Section 8, Decision D4 |
| Target admission / refusal policy beyond CLIF host execution | **Open — operator approval required** | Section 8, Decision D5 |

### Scope boundary

Graph algorithms (reachability, shortest paths, connected components, cycles),
numerical solver policy, device kernel lowering (`#4401`), and versioned/mutable
relation support (`#4402`) are **outside** `#4398` and this baseline contract.

---

## 2. Current baseline vs. target specification

The following facts describe `main` as verified in this repository (see
[`space-conformance.md`](../verification/space-conformance.md) and
[`function-space-targets.md`](function-space-targets.md)):

| Area | Current state on `main` | Target across `#4430`–`#4438` |
| --- | --- | --- |
| Grammar (`grammar/sources/source.fg`) | `space_expr` parses postfix `S<...>` / `S { ... }`, `×`, `∩`, `∪` / `∖`, and right-associative `→`. Glyph `↔` (`U+2194`) is recorded only as an unclaimed `corpus-stray` finding (lines 709–715). | Parse and format binary relation domains with preserved endpoint identity (`#4430`). |
| Types (`crates/radix-types`) | `SpaceRef` has `Named`, `Specialize`, `Refine`, `Mapping`, and `Binary`. No distinct relation variant exists. Domain checks use `space_ref_subset` / `space_ref_relation` (`E2037`). | Distinct relation space & point types retaining ordered endpoint identity (`#4431`). |
| Mapping execution (`crates/radix-mir-lower/src/lower/space_mapping.rs`) | CLIF host supports compact mapping selection, application, iteration, reduction, and bounded closure inversion. Empty input domain yields cardinality `1` even when codomain is unmaterializable. | Reuse compact mapping representation for relation point selection, membership application, and inversion (`#4432`). |
| Mapping budgets | Factored inspection display: `4096` bytes (`crates/faber/src/commands/space_inspect.rs`). Numeric count materialization: `131072` bits. Closure inverse guard: `≤ 256` admitted inputs, `≤ 256` dense positions for nonempty input, and `inputs × bit_length(codomain_count) ≤ 4096`. Small-ordinal shortcut for oversized codomains: `< 2^64`. | Explicit relation-specific equality and inversion limits without silent truncation or implicit dense allocation (Section 5.4, Decision D4). |
| Non-host targets | Rust, C, Go, Python, Swift, and TypeScript source emitters refuse finite function-space values with `E1765`. Metal refuses mapping lookup/application with `E1741`. | Explicit target refusal for unimplemented relation values/queries; no CPU fallback (Decision D5, `#4438`). |
| Tensor/matrix operators (`grammar/sources/source.fg`, `skills/faber/references/operators.md`) | `⋅` inner product/matmul, `×` cross product (on tensors) / Cartesian product (on spaces), `⊗` outer/Kronecker, `⊙` Hadamard product, `⊘` Hadamard divide, `⊺` (`U+22BA`) postfix rank-2 transpose. | **Completely unchanged.** |
| Existing space intrinsics (`crates/radix-intrinsics/src/registry.rs`, `locale/en/pack.toml`) | `longitudo` (`length`), `capacitas` (`capacity`), `ordinalis` (`ordinal`), `indices` (`indices`), `rank`, `shape`. | Carried through generic receivers; relation intrinsics added and reserved under Ruling 7. |

For reference, the **existing** finite function-space surface in
[`corpus/reference/concept/function-space/function-space.fab`](../../corpus/reference/concept/function-space/function-space.fab)
already executes on `clif-jit`:

```fab
# Existing baseline (supported on clif-jit today; NOT a relation type)
space Bit {
    axis bool value ∈ [false, true]
}

space Pixel {
    axis unsigned index ∈ 0 ‥ 3
}

space Image = Pixel → Bit          # 8 members; Image[5] maps Pixel[0]→true, Pixel[1]→false, Pixel[2]→true
space Logic = Bit → Bit            # 4 members; tables 00, 01, 10, 11
```

In `locale = "la"`, the corresponding baseline spells `spatium`, `axis bivalens`,
`falsum`/`verum`, `punctum<Logica>`, `.longitudo()`, and `.ordinalis(...)`
(see [`corpus/behavior/function-space-la/main.fab`](../../corpus/behavior/function-space-la/main.fab)).

---

## 3. Mathematical reference oracle and canonical encoding

This section defines the meaning of a finite binary relation independently of
its source spelling. Throughout Section 3 and Section 4, mathematical notation
such as `rel(A, B)`, `R^T`, `fiber_left(r, a)`, `fiber_right(r, b)`, and `r ; s`
denotes semantic operations, **not** settled Faber syntax.

### 3.1 Independent membership oracle: `A → (B → Bit)`

Let `Bit` be the ordered two-member domain `[false, true]` with compact
ordinals `false ↦ 0` and `true ↦ 1`.

Let `A` be a finite ordered space with `m = |A|` admitted points
`a_0, a_1, ..., a_{m-1}` in compact ordinal order, and let `B` be a finite
ordered space with `n = |B|` admitted points `b_0, b_1, ..., b_{n-1}` in
compact ordinal order.

A binary relation `r` in the relation space `rel(A, B)` is semantically
equivalent to a total curried Boolean function in the existing finite function
space:

```text
oracle(r) ∈ A → (B → Bit)
```

Membership of an ordered pair `(a, b)` with `a ∈ A` and `b ∈ B` is:

```text
holds(r, a, b)  ⟺  oracle(r)(a)(b).value ≡ true
```

The oracle is a **semantic reference**, not a mandate to allocate a dense
`m × n` bit table or enumerate all `2^(m·n)` relations.

### 3.2 Canonical right-fastest admitted ordering and digits

Existing finite function spaces encode output ordinals in input order with the
**last input changing fastest** (most-significant digit at input ordinal `0`,
least-significant digit at the last input ordinal).

Applying that rule recursively to `A → (B → Bit)`:

1. Each inner value `row_i = oracle(r)(a_i) ∈ B → Bit` is an `n`-bit numeral
   whose bit for `b_j` has weight `2^(n - 1 - j)`. The codomain size is `2^n`.
2. The outer function encodes `[row_0, row_1, ..., row_{m-1}]` in base `2^n`,
   where `row_i` has weight `(2^n)^(m - 1 - i) = 2^((m - 1 - i)·n)`.
3. Therefore, every ordered pair `(a_i, b_j)` has:
   - Compact **pair ordinal**: `k = i · n + j ∈ 0 ‥ m·n` (row-major, right-fastest: `j` varies fastest).
   - Canonical **binary digit** at position `k`: `d_k = 0` for `false` (absent), `d_k = 1` for `true` (present).
   - **Bit weight** in the relation ordinal: `2^((m - 1 - i)·n + (n - 1 - j)) = 2^(m·n - 1 - k)`.
   - **Canonical relation ordinal**:
     ```text
     ord(r) = ∑_{i=0}^{m-1} ∑_{j=0}^{n-1} d_{i·n + j} · 2^(m·n - 1 - (i·n + j))  ∈ 0 ‥ 2^(m·n)
     ```

**Exact agreement with `(A × B) → Bit`:**
Because the Cartesian product space `A × B` orders pairs right-fastest
(`(a_i, b_j)` at ordinal `k = i·n + j`), flattening `A → (B → Bit)` yields the
exact same `(m·n)`-bit ordinal as `(A × B) → Bit` for every subset of `A × B`.
Despite sharing this ordinal bijection, `rel(A, B)` remains a **distinct
semantic type** from both `A → (B → Bit)` and `(A × B) → Bit` (Operator
Decision 2).

---

## 4. Derived mathematical laws

Every law below follows from Section 3, Operator Decision 2, and Revised
Ruling 8.

1. **Order matters (directed pairs).** A relation stores ordered pairs `(a, b)`.
   Even when `A` and `B` are the same domain (`rel(A, A)`), `(a, b)` and `(b, a)`
   are distinct pairs whenever `a ≠ b`. Symmetry (`∀ a, b. holds(r, a, b) ⇔ holds(r, b, a)`)
   does **not** hold by default; it requires an explicit constraint or check.
2. **Exact cardinality.** For `m = |A|` and `n = |B|` admitted endpoints:
   - Pair space cardinality (maximum possible true pairs): `m · n`.
   - Relation space cardinality (number of distinct relations): `2^(m · n)`.
   - A relation point ordinal requires up to `m · n` bits; the space count
     requires `m · n + 1` bits.
   - In particular, a `3 × 2` relation space has `m·n = 6` pairs and
     `2^6 = 64` possible values (ordinals `0 … 63`).
3. **Empty endpoint.** If `m = 0` OR `n = 0`:
   - There are `0 · n = 0` (or `m · 0 = 0`) admitted ordered pairs.
   - There is exactly `2^0 = 1` possible relation: the unique empty graph with
     ordinal `0` and `0` true pairs.
   - This holds even if the nonempty endpoint domain has a count too large to
     materialize numerically (matching the empty-domain rule in
     `crates/radix-mir-lower/src/lower/space_mapping.rs:51-55`).
   - Membership queries cannot be called with a valid point of the empty side,
     and the true-pair domain is empty.
4. **Empty middle in composition.** For `r ∈ rel(A, B)` and `s ∈ rel(B, C)`,
   relational composition `t = r ; s ∈ rel(A, C)` is defined by existential
   witness over `B`:
   ```text
   holds(r ; s, a, c)  ⟺  ∃ b ∈ B. holds(r, a, b) ∧ holds(s, b, c)
   ```
   When `B` is empty (`|B| = 0`), the existential quantifier ranges over zero
   witnesses and is **identically `false`** for every `(a, c) ∈ A × C`. Thus
   `r ; s` is the unique empty relation on `rel(A, C)` with ordinal `0`, even
   when `A` and `C` are nonempty.
5. **Fixed-endpoint fibers and double counting.** For `r ∈ rel(A, B)`:
   - Fixing left endpoint `a ∈ A` yields the **left fiber** (outgoing image):
     `fiber_left(r, a) = { b ∈ B | holds(r, a, b) }`, ordered by `B`'s compact order.
   - Fixing right endpoint `b ∈ B` yields the **right fiber** (incoming preimage):
     `fiber_right(r, b) = { a ∈ A | holds(r, a, b) }`, ordered by `A`'s compact order.
   - **Double-counting law:** summing fiber lengths on either side counts the
     exact same true pairs:
     ```text
     ∑_{a ∈ A} |fiber_left(r, a)|  =  ∑_{b ∈ B} |fiber_right(r, b)|  =  |true_pairs(r)|
     ```
6. **Converse and involution.** For `r ∈ rel(A, B)`, the converse `r^T` lies in
   `rel(B, A)` (endpoints **swapped** — domain compatibility follows the swap):
   ```text
   holds(r^T, b, a)  ⟺  holds(r, a, b)
   ```
   Double converse recovers both the original membership **and** the original
   canonical ordinal: `(r^T)^T = r` and `ord((r^T)^T) = ord(r)`. When `m ≥ 2`
   and `n ≥ 2`, `ord(r^T)` may differ from `ord(r)` because right-fastest pair
   ordering swaps from `A`-major to `B`-major (for example, in the `3 × 2`
   table in Example 5, `38` maps to `42`), although equality can still hold for
   specific relations such as `0`, `1`, `32`, and `63`.
7. **Compatible pointwise Boolean / set algebra.** For two relations `r, s` over
   **compatible ordered endpoints** `(A, B)`, pointwise union (`∨`), intersection
   (`∧`), difference (`∖`), symmetric difference (`⊻`), complement (`¬r`), and
   subset/superset comparisons (`⊆`, `⊂`, `⊇`, `⊃`) agree pointwise with the
   corresponding Boolean operations on `oracle(r)` and `oracle(s)`.
8. **Composition algebra.** For compatible `r ∈ rel(A, B)`, `s ∈ rel(B, C)`,
   `t ∈ rel(C, D)`:
   - Associativity: `(r ; s) ; t = r ; (s ; t)` in `rel(A, D)`.
   - Identity: `id_A ; r = r` and `r ; id_B = r`, where `holds(id_X, x, x') ⇔ x = x'`.
   - Converse anti-homomorphism: `(r ; s)^T = s^T ; r^T` in `rel(C, A)`.
   - Note that relational composition uses Boolean **OR-of-ANDs**, **not**
     integer/float sum-of-products.
9. **Domain compatibility — never numeric equality.** Two relation spaces
   `rel(A, B)` and `rel(C, D)` are compatible for equality, pointwise algebra, or
   subset tests only when `A` is compatible with `C` AND `B` is compatible with
   `D` under Faber's domain identity/equivalence rules (Revised Ruling 8).
   Composition `r ; s` for `r ∈ rel(A, B)` and `s ∈ rel(C, D)` requires the
   middle domains `B` and `C` to be domain-compatible. **Equal numeric
   cardinality (`|B| = |C|`) NEVER substitutes for domain compatibility.**
10. **Preserve existing numeric/tensor arithmetic and contraction.** Tensor
    operators `⋅` (dot/matvec/matmul), `×` (cross product on tensors; Cartesian
    product on spaces), `⊗` (outer/Kronecker), `⊙` (Hadamard product), `⊘`
    (Hadamard divide), and `⊺` (rank-2 tensor transpose) retain their exact
    current meanings and types. Boolean relational composition MUST NOT overload
    or alter numeric tensor contraction.

---

## 5. Three-way distinction, snapshots, equality, and costs

### 5.1 Domain comparisons vs. relation points vs. true-pair domains

Implementations, diagnostics, and user documentation MUST keep these three
entities distinct:

| Concept | What it denotes | Example for `3 × 2` (`|A|=3, |B|=2`) | Cardinality |
| --- | --- | --- | --- |
| **1. Domain set comparison** | Static/proven relation between two **space domains** (`SpaceRelation`: `≡`, `≢`, `⊂`, `⊆`, `⊃`, `⊇`; `E2037` if unproven). | Comparing `rel(A, B)` with `rel(A, B)` or `rel(B, A)` or `A × B`. Note: `rel(A, B)` and `rel(B, A)` have equal cardinality (`64`) but are distinct domains whenever `A ≠ B`. | N/A (yields `bool` or compile-time error) |
| **2. Relation point** | One **member** `r` of the relation space `rel(A, B)`. Encodes a subset of all `m·n` ordered pairs as a single immutable value point. | `r = rel(A, B)[38]`, bit pattern `100110_2`, representing `{(a0, b0), (a1, b1), (a2, b0)}`. | Space has `2^(m·n) = 64` relation points; `r` is `1` point with ordinal `38 ∈ 0 ‥ 64`. |
| **3. True-pair domain** | The **ordered finite domain** of pairs `(a, b) ∈ A × B` for which `holds(r, a, b)` is `true`, in right-fastest compact order (`#4433`). | `true_pairs(r)` = `[(a0, b0), (a1, b1), (a2, b0)]`. | `|true_pairs(r)| = 3 ∈ 0 … 6` (bounded by `m·n`, **not** `2^(m·n)`). |

A relation point's own `ordinal()` is in `0 ‥ 2^(m·n)` (a `6`-bit ordinal for
`3 × 2`), while a member pair inside `true_pairs(r)` has pair position in
`0 ‥ |true_pairs(r)|` (compact) and base-domain pair ordinal in `0 ‥ m·n`.
Never confuse a relation point's ordinal with a pair ordinal or with a fiber
length.

### 5.2 Snapshot rules

- A relation point in `#4398` is an **immutable value**, matching function-space
  points (`#4278`).
- Forming a **true-pair domain** (`#4433`) or a **fixed-endpoint fiber**
  (`#4434`) captures an immutable snapshot of the relation's membership at the
  point of formation.
- Because `#4398` relations are immutable values, a snapshot cannot drift under
  subsequent variable rebinding (`mut _ r ← next_rel` rebinds the local slot to
  a new relation point without mutating the old value or any derived view).
- When `#4402` later introduces versioned mutable relation support, views and
  snapshots MUST remain bound to the version from which they were taken (stale
  versions are checked explicitly rather than silently reading live updates).
- Snapshot formation MUST NOT be implicit during ordinary domain naming or
  counting.

### 5.3 Equality rules

There are **two distinct equality questions**:

1. **Relation-domain equality** (`rel(A, B) ≡ rel(C, D)`): compares the space
   definitions via `space_ref_relation` (existing `E2037` if statically
   unprovable). Equal cardinality `2^(|A|·|B|) = 2^(|C|·|D|)` is insufficient.
2. **Relation-point equality** (`r1 ≡ r2` for `r1 ∈ rel(A, B)` and
   `r2 ∈ rel(C, D)`):
   - **Domain gate (static):** `A` must be compatible with `C` and `B` with `D`
     under domain identity/equivalence rules. Comparing points from equal-size
     distinct domains is a **compile-time type error**, never `false`.
   - **Value semantics:** `r1 ≡ r2` iff `∀ a ∈ A, ∀ b ∈ B. holds(r1, a, b) ≡ holds(r2, a, b)`.
   - **Canonical ordinal equivalence:** for identical ordered endpoints `(A, B)`,
     `r1 ≡ r2` iff `ord(r1) ≡ ord(r2)`.
   - **Cost limit:** for two ordinal-backed points, equality compares their
     canonical ordinals directly (linear in ordinal bit width, **not**
     enumerating pairs). For closure-backed points whose ordinal inversion
     exceeds the inverse budget (Section 5.4), equality MUST refuse explicitly
     rather than silently falling back to unbounded pair enumeration or
     reporting an approximate answer (see Decision D4).

### 5.4 Unaffordable-inverse and cost/budget rules

Naming a relation space, holding one relation point, querying one pair,
counting the space, and inverting a closure to a canonical ordinal have
**separate costs**:

| Operation | Cost / existing limit on `main` | When limit is exceeded |
| --- | --- | --- |
| Naming `rel(A, B)` | Symbolic endpoint metadata only; O(1) independent of `|A|`, `|B|`. | Never forces enumeration or table allocation. |
| Factored space count | Exact symbolic `2^(m · n)` (`4096`-byte display cap in `space_inspect.rs`). | Display cap reports limit explicitly; never truncates. |
| Numeric space count | `131072`-bit materialization limit (`docs/verification/space-conformance.md`). | Reports budget refusal; factored count remains exact. |
| Single pair membership `holds(r, a, b)` | One digit extraction (ordinal-backed) or one closure call (closure-backed). | Direct evaluation remains permitted even when ordinal inversion is unaffordable. |
| Ordinal-backed `r.ordinal()` | Returns stored compact `(m·n)`-bit ordinal directly (within `inf` budget). | No enumeration required. |
| Closure-backed `r.ordinal()` (unaffordable inverse) | Existing `space_mapping.rs` inverse guard: `≤ 256` admitted inputs (`m · n ≤ 256`), `≤ 256` dense positions for nonempty input, and `inputs × bit_length(2) ≤ 4096`. | **Traps explicitly** with the inverse-budget message (never truncates, never allocates a dense table silently, never falls back silently). |
| True-pair domain / fiber traversal | Proportional to scanned positions or stored sparse entries (bounded by explicit view/budget rules in `#4433`–`#4434`). | Explicit refusal/budget trap; never triggered implicitly by naming/counting. |

**Concrete budget consequence for `#4374`'s motivating example:**
- `Worker` has `32` workers (`4 × 8`).
- `Worker ↔ Worker` has `32 × 32 = 1024` admitted ordered pairs. Its count
  `2^1024` needs `1025` bits (well within `131072` bits), and each ordinal needs
  `1024` bits. However, `1024 > 256`, so inverting an arbitrary **closure-backed**
  `Worker ↔ Worker` relation via the current mapping-inverse guard is
  **unaffordable** and must trap cleanly (while direct pair queries and
  ordinal-backed points still work).
- `Link` has `224` eligible directed links (`4 × 8 × 7`), so `224 ≤ 256`, but
  `Link`'s dense rectangular capacity is `32 × 32 = 1024 > 256`. Under the
  current `descriptor.capacity() <= 256` guard in `space_mapping.rs:531`,
  closure inversion on `Link → Bit` is **also** refused today unless a compact
  admitted-pair enumerator raises or splits that guard (tracked as Decision D4).

---

## 6. Ruling 7: reserved intrinsic method names on relations

Under Ruling 7 ([#4418](https://github.com/faberlang/faber/issues/4418#issuecomment-8233974172)),
applicable intrinsic method names are **reserved** on spaces, points, relations,
and fields. Declaring a user method on a relation space or relation point whose
name collides with an applicable intrinsic MUST be rejected at declaration time
with an explanatory diagnostic. Unrelated receiver types (ordinary classes,
records, unrelated spaces without that capability) retain those names freely.

The exact final spelling of relation-specific intrinsic names is pending
Decision D2. Once approved, the exact approved set enters the Ruling 7
reservation table. Illustratively (using the proposed D2 names `converse` and
`ordinal`):

```fab
# Illustrative only — proposed — not yet parsed/executed

# NEGATIVE (must be rejected under Ruling 7):
# Conflicting user-defined intrinsic name on a relation space/point receiver.
space TeamLinks = Worker ↔ Worker {
    fn converse() → signed { return 0 }   # ERROR: reserved intrinsic `converse` on relation
}

# POSITIVE CONTROL (must remain allowed):
# Unrelated receiver type retains the name freely.
class Dialogue {
    let string topic

    fn converse() → string {
        return topic
    }
}
```

Generic `space S` and `point P` parameters expose only the intrinsic methods
guaranteed by their bounds, and concrete/generic calls keep identical
mathematical meaning (Ruling 6A/6B).

---

## 7. Required worked examples and verification oracles

All proposed-syntax snippets below use the **proposed D1/D2 starting-point
spellings** (`↔`, `.has(a, b)`, `.left_fiber(a)`, `.right_fiber(b)`,
`.converse()`, `.pairs()`, `.compose(s)`) solely to illustrate the semantics.
**Every snippet using relation syntax is proposed — not yet parsed/executed.**

### Example 1: Directed same-domain relation vs. constrained `Link → Bit` (`#4374`)

```fab
# Existing space declarations from #4374 (proposed relation line marked)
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

space Topology = Link → Bit              # 2^224 members (224 eligible links)
space WorkerRel = Worker ↔ Worker        # PROPOSED — not yet parsed/executed: 2^1024 members (32 × 32 = 1024 ordered pairs)
```

| Property | `Link → Bit` (`Topology`) | `Worker ↔ Worker` (`WorkerRel`) |
| --- | --- | --- |
| Domain | Constrained 224-link domain (same team, no self-links) | Unrestricted 32 × 32 ordered pairs (includes cross-team & self-links) |
| Pair / input count | `4 × 8 × 7 = 224` | `32 × 32 = 1024` |
| Space cardinality | `2^224` (`225`-bit count) | `2^1024` (`1025`-bit count) |
| Point ordinal width | `224` bits | `1024` bits |
| Directed edge `(w0, w1)` | Does **not** imply `(w1, w0)` | Does **not** imply `(w1, w0)` |
| Self-edge `(w0, w0)` | Excluded by `without sender.slot ≡ receiver.slot` | Admitted (ordered pair present iff bit is `1`) |
| Interchangeable types? | **No.** Distinct domains and distinct semantic types. | **No.** Distinct domains and distinct semantic types. |

Because `Worker ↔ Worker` is directed, a relation containing only
`(Worker[0], Worker[1])` reports `true` for `(Worker[0], Worker[1])` and
`false` for `(Worker[1], Worker[0])`. Symmetry requires an explicit constraint
or check (e.g. `r ≡ r.converse()`).

### Example 2: Empty endpoint and empty middle

```fab
# Proposed — not yet parsed/executed
space Empty {
    axis unsigned id ∈ 0 ‥ 0
}

space Tag {
    axis unsigned code ∈ 0 ‥ 3
}

space LeftEmpty = Empty ↔ Tag      # m = 0, n = 3 → 0 pairs, 2^0 = 1 relation (ordinal 0)
space RightEmpty = Tag ↔ Empty     # m = 3, n = 0 → 0 pairs, 2^0 = 1 relation (ordinal 0)
space TagToTag = Tag ↔ Tag         # m = 3, n = 3 → 9 pairs, 2^9 = 512 relations
```

- `LeftEmpty` and `RightEmpty` each have exactly `1` relation point (ordinal
  `0`) whose true-pair domain is empty (`0` true pairs).
- Composing `r ∈ RightEmpty` (`Tag ↔ Empty`) with `s ∈ LeftEmpty`
  (`Empty ↔ Tag`) yields the unique **empty relation** in `TagToTag`
  (`ordinal = 0`, `0` true pairs), even though `Tag` has `3` admitted points.
- The same law holds when an empty domain arises from a refinement such as
  `Tag { without code ∈ 0 ‥ 3 }` (still `m = 0`, `2^0 = 1` relation, composition
  identically `false`).

### Example 3: Valid zero association (present zero vs. absent vs. hole)

```fab
# Proposed — not yet parsed/executed
space Node {
    axis unsigned id ∈ [0, 2, 5]   # coordinate 0 is an admitted member; id 1 is absent (not in domain)
}

space Edge = Node ↔ Node           # 3 × 3 = 9 pairs, 2^9 = 512 relations
```

Consider `r ∈ Edge` containing only the pair `(Node[0], Node[0])` whose
endpoint coordinate value on both sides is **`0`**:

- Pair ordinal of `(0, 0)` is `k = 0 · 3 + 0 = 0`; bit weight is `2^8 = 256`.
- `ord(r) = 256` (`100000000_2`), **not** `0`.
- `holds(r, Node[0], Node[0])` is **`true`** (present zero association).
- `true_pairs(r)` has length `1` and contains `(Node[0], Node[0])` (compare
  [`space-map-observations.md`](space-map-observations.md): a valid zero yields
  `(0, true)`, distinct from an excluded cell `(0, false)`).
- `fiber_left(r, Node[0])` has length `1` containing `[Node[0]]`;
  `fiber_right(r, Node[0])` has length `1` containing `[Node[0]]`.
- By contrast, the empty relation `e = Edge[0]` (`000000000_2`) has
  `holds(e, Node[0], Node[0]) ≡ false` and empty fibers — absent, not zero.
- Querying an excluded coordinate (e.g. `id = 1`, which is not in `Node`) is a
  domain-membership error, not `false`.

### Example 4: Two equal-size distinct domains

```fab
# Proposed — not yet parsed/executed
space Row {
    axis unsigned i ∈ 0 ‥ 3        # |Row| = 3
}

space Column {
    axis unsigned j ∈ 0 ‥ 3        # |Column| = 3 (same numeric size, DIFFERENT domain!)
}

space LeftRel = Bit ↔ Row          # 2 × 3 = 6 pairs, 64 relations
space RightRel = Column ↔ Bit      # 3 × 2 = 6 pairs, 64 relations
space RowRel = Row ↔ Bit           # 3 × 2 = 6 pairs, 64 relations
```

- `LeftRel` and `RightRel` share a middle dimension of `3`, **but `Row` and
  `Column` are distinct domains**. Composing `l ∈ LeftRel` with `r ∈ RightRel`
  **MUST be rejected statically** (type error for incompatible middle domains).
- Similarly, `RowRel` (`Row ↔ Bit`) and `RightRel` (`Column ↔ Bit`) both have
  `6` pairs and `64` possible relations, **but** equality (`row_r ≡ col_r`),
  pointwise union/intersection/difference, and subset checks between them
  **MUST be rejected statically**.
- Numeric equality of extents (`3 ≡ 3`) or of space counts (`64 ≡ 64`) never
  permits cross-domain operations.

### Example 5: Explicit `3 × 2` right-fastest ordering, digits, and converse

Let `A = [a0, a1, a2]` (`m = 3`) and `B = [b0, b1]` (`n = 2`). There are
`m·n = 6` ordered pairs and `2^6 = 64` possible relations (`0 … 63`).

**Ordered pair table (right-fastest compact order, matching `A → (B → Bit)`):**

| Pair ordinal `k` | Ordered pair `(a_i, b_j)` | Curried index `(i, j)` | Canonical digit `d_k` | Bit weight `2^(5 - k)` |
| ---: | --- | --- | --- | ---: |
| `0` | `(a0, b0)` | `(0, 0)` | MSB of `row_0` | `32` (`2^5`) |
| `1` | `(a0, b1)` | `(0, 1)` | LSB of `row_0` | `16` (`2^4`) |
| `2` | `(a1, b0)` | `(1, 0)` | MSB of `row_1` | `8` (`2^3`) |
| `3` | `(a1, b1)` | `(1, 1)` | LSB of `row_1` | `4` (`2^2`) |
| `4` | `(a2, b0)` | `(2, 0)` | MSB of `row_2` | `2` (`2^1`) |
| `5` | `(a2, b1)` | `(2, 1)` | LSB of `row_2` | `1` (`2^0`) |

In the curried oracle `A → (B → Bit)`, `B → Bit` has `4` values (`00=0, 01=1, 10=2, 11=3`),
so `ord(r) = row_0 · 16 + row_1 · 4 + row_2`.

**Selected canonical oracle rows (including singletons, converse, and extremes):**

| `ord(r)` | Digits `d_0 d_1 d_2 d_3 d_4 d_5` (`0`=false, `1`=true) | Curried `[row_0, row_1, row_2]` | True pairs | Left fiber lengths `[|a0|, |a1|, |a2|]` | Right fiber lengths `[|b0|, |b1|]` | Sum check | Converse `ord(r^T)` on `B ↔ A` (`2 × 3`) | Double converse `ord((r^T)^T)` |
| ---: | :---: | :---: | --- | :---: | :---: | ---: | ---: | ---: |
| `0` | `000000` | `[0, 0, 0]` | `∅` | `[0, 0, 0]` | `[0, 0]` | `0 = 0 = 0` | `0` (`000000`) | `0` |
| `1` | `000001` | `[0, 0, 1]` | `{(a2, b1)}` | `[0, 0, 1]` | `[0, 1]` | `1 = 1 = 1` | `1` (`000001`) | `1` |
| `2` | `000010` | `[0, 0, 2]` | `{(a2, b0)}` | `[0, 0, 1]` | `[1, 0]` | `1 = 1 = 1` | `8` (`001000`) | `2` |
| `4` | `000100` | `[0, 1, 0]` | `{(a1, b1)}` | `[0, 1, 0]` | `[0, 1]` | `1 = 1 = 1` | `2` (`000010`) | `4` |
| `8` | `001000` | `[0, 2, 0]` | `{(a1, b0)}` | `[0, 1, 0]` | `[1, 0]` | `1 = 1 = 1` | `16` (`010000`) | `8` |
| `16` | `010000` | `[1, 0, 0]` | `{(a0, b1)}` | `[1, 0, 0]` | `[0, 1]` | `1 = 1 = 1` | `4` (`000100`) | `16` |
| `32` | `100000` | `[2, 0, 0]` | `{(a0, b0)}` | `[1, 0, 0]` | `[1, 0]` | `1 = 1 = 1` | `32` (`100000`) | `32` |
| `38` | `100110` | `[2, 1, 2]` | `{(a0, b0), (a1, b1), (a2, b0)}` | `[1, 1, 1]` | `[2, 1]` | `3 = 3 = 3` | `42` (`101010`) | `38` |
| `63` | `111111` | `[3, 3, 3]` | all 6 pairs | `[2, 2, 2]` | `[3, 3]` | `6 = 6 = 6` | `63` (`111111`) | `63` |

Notice on `ord(r) = 38` (`100110`):
- `r` holds on `(a0, b0)`, `(a1, b1)`, `(a2, b0)`.
- `r^T` on `B ↔ A` (ordered `(b0, a0) [32], (b0, a1) [16], (b0, a2) [8], (b1, a0) [4], (b1, a1) [2], (b1, a2) [1]`)
  holds on `(b0, a0)`, `(b0, a2)`, `(b1, a1)`, giving digits `101010_2` and
  ordinal **`42 ≠ 38`**.
- Applying converse a second time returns `{(a0, b0), (a1, b1), (a2, b0)}` with
  digits `100110_2` and ordinal **`38`**.
- The full `#4438` conformance oracle checks **all 64** values `0 … 63` against
  `A → (B → Bit)` for membership, left/right fibers, double counting, converse
  involution, and pointwise Boolean algebra, plus a `3 × 2` by `2 × 4`
  composition oracle (`#4398`).

---

## 8. Open Decisions for Operator Approval

The items below are **proposed starting points — NOT settled rulings**.
Operator sign-off is requested before `#4430`+ implementation begins.

### D1. Relation domain operator spelling, precedence, and associativity

- **Context:** `↔` (`U+2194`) is currently unclaimed by any EBNF production in
  `grammar/sources/source.fg` (only a `corpus-stray` finding noting prose use
  for bidirectional conversions). `space_expr` currently has five tiers:
  postfix (`S<...>`, `S { ... }`), `×`, `∩`, `∪`/`∖`, and right-associative `→`.
- **Proposal (recommended):** Claim `↔` (`U+2194`) in `space_expr` **only** (no
  conflict with prose bitcast notation, which never appears inside a
  `space_expr`), at the **same tier as `→`** (below `∪`/`∖` and `×`, so
  `A × B ↔ C` parses as `(A × B) ↔ C`), and make `↔` **non-associative** (so
  `A ↔ B ↔ C` requires explicit parentheses `(A ↔ B) ↔ C` or `A ↔ (B ↔ C)`).
  Multiline continuation allowed, matching `×`, `∩`, `∪`, `∖`, `→`.
  - *Latin locale:* same glyph `↔` (glyphs are untranslated across packs).
  - *Example:* `space WorkerRel = Worker ↔ Worker` (**proposed — not yet parsed/executed**).
- **Alternatives:**
  - *Alt D1a — Keyword / type-constructor form:* `relation<A, B>` (la `relatio<A, B>`)
    or `rel<A, B>`. Zero new glyph, zero visual overlap with prose `↔` for
    bitcasts, but breaks visual symmetry with `×` and `→` in space algebra.
  - *Alt D1b — Right-associative `↔`:* matches `→`, but currying is meaningful
    for functions (`A → B → C`), not for binary relations (`A ↔ B ↔ C` is
    ambiguous to human readers).
  - *Alt D1c — Tighter than `∪`/`∖`, looser than `×`:* lets `R ∪ S` combine
    relation expressions unparenthesized in `space_expr`, though unioning two
    relation *spaces* is rarer than relating compound endpoint spaces like
    `A ∪ B ↔ C`.
- **Decision needed:** Approve glyph `↔` vs. `relation<A, B>` (la `relatio<A, B>`),
  exact precedence tier relative to `→` and `∪`/`∖`, and non-associativity.

### D2. Endpoint names, membership, fibers, converse, algebra, and composition spellings

Every name below must preserve existing tensor arithmetic (`⋅`, `×`, `⊗`, `⊙`,
`⊘`, `⊺`) and follow Ruling 6A (ordinary method calls, no new getters) and
Ruling 7 (reserved on relations once approved).

| Operation | Proposed spelling (`en` / `la`) | Alternatives | Notes |
| --- | --- | --- | --- |
| Endpoint domains (space query) | `R.left()` / `R.right()` (la: `R.sinistra()` / `R.dextra()`) | `R.domain()` / `R.codomain()` (la: `dominium` / `codominium`), `R.source()` / `R.target()` (la: `fons` / `scopus`) | `sinistra`/`dextra` currently exist as bit-shift keys in `locale/en/pack.toml`; choose distinct keys if avoiding reuse (`ad_sinistram`/`ad_dextram` or `dominium`/`codominium`). `domain`/`codomain` echo function-space terminology; `left`/`right` avoid falsely implying totality/directionality in fibers. |
| Pair membership query | `r(a, b)` **and/or** `r.has(a, b)` (la: `r.habet(a, b)`) | `(a, b) ∈ r` (requires pair-tuple syntax); `r.contains(a, b)` | `r(a, b)` mirrors `f(x)` on mapping points; `r.has(a, b)` mirrors `set`/`map` membership (`habet` already exists in `locale/en/pack.toml`). |
| Fixed-endpoint fibers (`#4434`) | `r.left_fiber(a)` / `r.right_fiber(b)` (la: `r.fibra_sinistra(a)` / `r.fibra_dextra(b)`) | `r.image(a)` / `r.preimage(b)` (la: `imago` / `praeimago`); `r.from(a)` / `r.to(b)`; unified `r(a, ?)` / `r(?, b)` | `image`/`preimage` align directly with mapping inverse images (`#4434`). Partial-application hole `?` would overload the name-hole glyph (`skills/faber/SKILL.md`), so methods are cleaner. |
| Converse (`#4435`) | `r.converse()` (la: `r.conversa()`) | Reuse postfix `r⊺` (`U+22BA`, currently tensor rank-2 transpose); `r.flip()` | `r.converse()` avoids conflating relation reversal with floating-point matrix transpose; `r⊺` is concise if desired. |
| Pointwise Boolean/set algebra (`#4435`) | Reuse existing set/Boolean glyphs on compatible relation points: `∪` / `∩` / `∖` (or `∨` / `∧` / `⊻`), complement `¬r`, inclusion `⊆` / `⊂` / `⊇` / `⊃`, equality `≡` / `≢` | Method-only forms `.union(s)`, `.intersection(s)`, `.difference(s)`, `.complement()` (already exist as `unio`, `intersectio`, `differentia` for `set<T>`) | Do **not** overload `+`, `-`, `*`, `⋅`, `⊗`, `⊙`, `⊘` on relations. Choose between set glyphs (`∪`/`∩`/`∖`) and Boolean glyphs (`∨`/`∧`/`⊻`). |
| Relational composition (`#4436`) | `r.compose(s)` (la: `r.compone(s)`) | New glyph `r ∘ s` (`U+2218`, unclaimed in `source.fg`) or `r ; s` | `r.compose(s)` needs zero new lexer tokens and keeps `⋅` strictly numeric. If operator glyph `∘` is later added, confirm argument order: relational/diagrammatic `(r ; s)(a, c) ⟺ ∃b. r(a, b) ∧ s(b, c)` vs. functional `(f ∘ g)(x) = f(g(x))`! (That ambiguity is a strong reason to favor explicit `r.compose(s)` initially.) |

- **Decision needed:** Approve the `en` and `la` spellings for each row above
  (and confirm which names enter the Ruling 7 reserved set).

### D3. True-pair view / snapshot formation syntax and semantics (`#4433`)

- **Proposal (recommended):** Explicit method call `r.pairs()` (la: `r.paria()`)
  returning an ordered finite domain (snapshot) of the true ordered pairs of
  `r` in canonical right-fastest order (`(a_i, b_j)` sorted by `i * n + j`),
  with no implicit pair enumeration during space naming, counting, or `r`
  binding.
  - Because `#4398` relation points are immutable values, `r.pairs()` behaves
    as an immutable snapshot; iterations and reductions over `r.pairs()` yield
    each true pair exactly once in right-fastest order.
  - An empty relation returns an empty domain of length `0` (not `null` and
    not a fault).
- **Alternatives:**
  - *Alt D3a — Direct iteration `for from r let p`:* convenient, but blurs the
    distinction between `r` (one point of `A ↔ B`) and its true-pair domain
    (which `#4429` explicitly requires keeping distinct).
  - *Alt D3b — Explicit constructor / cast `pairs(r)` or `r ↦ …`:* avoids adding
    a method name, but departs from Ruling 6A's ordinary method-call convention.
  - *Alt D3c — Pair element representation:* ordered record/class with named
    endpoint fields (e.g. `p.left`, `p.right` matching D2) vs. positional 2-tuple
    `[a, b]`.
- **Decision needed:** Approve `r.pairs()` (la `r.paria()`), explicit-only
  formation (no direct `for from r`), and pair element shape (named fields vs.
  2-tuple).

### D4. Operational limits of equality, ordinal inversion, and composition

- **Proposal (recommended):**
  1. **Closure-backed ordinal inversion:** reuse the existing mapping-inverse
     guard in `crates/radix-mir-lower/src/lower/space_mapping.rs` (`≤ 256`
     admitted ordered pairs, `≤ 256` dense positions for nonempty input,
     `inputs × bit_length(2) ≤ 4096`), trapping explicitly on excess.
  2. **Relation-point equality (`r1 ≡ r2`):**
     - Ordinal-backed vs. ordinal-backed: exact canonical ordinal compare (O(bit
       width), **no** `256`-pair limit — works on `Worker ↔ Worker` `1024`-bit
       ordinals).
     - Involving a closure-backed point: invert under the inverse guard above;
       if unaffordable, **refuse explicitly** rather than silently running an
       unbounded scan or claiming inequality.
  3. **Composition middle domain:** require exact domain compatibility
     (`R.right() ≡ S.left()` under domain identity/equivalence); reject
     equal-size distinct domains AND defer implicit subset-widening across
     refinement-filtered middle domains until explicitly requested.
  4. **Sparse / constrained relation inversion (e.g. `Link` with `224` admitted
     pairs inside `1024` dense positions):** keep the existing `256`
     dense-position guard initially so `#4432` can reuse `space_mapping.rs`
     verbatim; track compact admitted-pair inversion as a separate follow-up
     if needed.
- **Alternatives:**
  - *Alt D4a — Raise the inverse guard for `Bit` codomains* (e.g. up to `1024`
    or `4096` admitted pairs so `Worker ↔ Worker` closures can invert).
  - *Alt D4b — Allow bounded pair-by-pair equality comparison on two closures*
    without full ordinal inversion (short-circuiting on first mismatch, same
    `≤ 256` or higher explicit cap).
  - *Alt D4c — Permit refinement-subset composition* where `R.right()` is a
    proven subset of `S.left()` (or vice versa) with explicit witness semantics.
- **Decision needed:** Confirm whether to reuse the `256` / `256` / `4096`-bit
  guard unchanged for `#4432`, what equality rule applies to closure-backed
  points, and whether composition requires strict middle-domain equivalence.

### D5. Non-host target refusal policy

- **Proposal (recommended):** Mirror [`function-space-targets.md`](function-space-targets.md):
  erased declarations and folded counts remain ordinary compile-time facts on
  all targets; live relation values and queries execute on CLIF host first
  (`#4432`–`#4436`), while source emitters (Rust, C, Go, Python, Swift, TS)
  and device profiles (Metal, WGSL, CUDA, AMD) refuse live relation values by
  name (reusing or paralleling `E1765` / `E1741`) with no implicit dense table
  allocation and no CPU fallback. Device lowering belongs to `#4401`/`#4402`.
- **Decision needed:** Confirm whether relation refusals reuse `E1765` /
  `E1741` or allocate dedicated diagnostic codes.

---

## 9. Downstream issue map

| Issue | Deliverable | Depends on |
| --- | --- | --- |
| `#4430` | Parse and format binary relation domains with endpoint identity | `#4429` + D1 approval |
| `#4431` | Resolve a distinct relation type and count admitted ordered pairs | `#4430` |
| `#4432` | Select, apply and invert compact relation points on the host | `#4431` + D2/D4 approval |
| `#4433` | Expose an ordered domain of the true pairs of a relation | `#4432`, `#4408` + D3 approval |
| `#4434` | Expose fixed-endpoint fibers and mapping inverse images | `#4432`, `#4422` + D2 approval |
| `#4435` | Implement converse and compatible pointwise relation operations | `#4432` + D2 approval |
| `#4436` | Compose typed relations through a shared endpoint on the host | `#4432` + D2/D4 approval |
| `#4437` | Transport ordered relation endpoints through imports and IR caches | `#4431` |
| `#4438` | Publish a bounded relation calculus oracle and target matrix (all 64 `3 × 2` relations + `3 × 2` by `2 × 4` composition oracle + equal-size distinct middle rejection) | `#4433`–`#4437` + D5 approval |
