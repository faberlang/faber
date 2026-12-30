# Domain-indexed fields: view, initialization, and layout contract

**Status:** Specification proposal for [#4439](https://github.com/faberlang/faber/issues/4439) (Part of [#4399](https://github.com/faberlang/faber/issues/4399) under [#4374](https://github.com/faberlang/faber/issues/4374)). **Implementation is paused** pending operator approval of the open surface decisions in [Section 7](#7-open-decisions-for-operator-approval).

This document defines the contract for domain-indexed **fields** backed by existing tensor storage. It separates three things that must not be conflated:

1. **Current compiler facts** — verified behavior in the live repository today (linked to source and verification docs).
2. **Settled architectural rulings and required invariants** — approved by the operator in [#4374](https://github.com/faberlang/faber/issues/4374) and [#4418](https://github.com/faberlang/faber/issues/4418), plus required invariants from [#4439](https://github.com/faberlang/faber/issues/4439).
3. **Proposed surface choices awaiting operator approval** — concrete starting proposals, alternatives (including Latin locale equivalents), and trade-offs for downstream issues [#4440](https://github.com/faberlang/faber/issues/4440)–[#4446](https://github.com/faberlang/faber/issues/4446) and [#4458](https://github.com/faberlang/faber/issues/4458).

All code examples using field types are **proposed target specifications — not executed programs**. Existing space/tensor examples cite their verified status explicitly.

---

## 1. Current compiler baseline (verified facts)

Before introducing fields, the live tree provides the following building blocks:

| Area | Current state | Source / evidence |
| --- | --- | --- |
| **Space `map` result** | Produces an ordinary structural record `record<values: tensor<T, S>, valid: tensor<bool, S>>` indexed by zero-based base positions `S`, with `valid` authoritative (`(0, true)` vs `(0, false)`). No field type exists yet. | [`docs/design/space-map-observations.md`](space-map-observations.md), [`docs/verification/space-conformance.md`](../verification/space-conformance.md) |
| **Point assignability** | `Type::Point(source)` assigns to `Type::Point(destination)` only when `space_ref_subset(source, destination) == Some(true)`. Unknown or incompatible domains return `None` and do not grant containment. | [`crates/radix-types/src/types/table_relations.rs`](../../crates/radix-types/src/types/table_relations.rs), [`crates/radix-types/src/space.rs`](../../crates/radix-types/src/space.rs) |
| **Tensor backing kinds** | Dense kinds cover `f32`, `f64`, `i32`, `i64`, `u8`, `u32`, `u64`, `bool` (stored as a zero-or-one byte). Boxed/widened kinds cover `bf16`, `f16`, `i8`, `i16`, `u16`, `cf32`, `cf64`, `string`, optional dense, and record rows. Non-native bit-packed integers (`u1`–`u63`, `i2`–`i63`) and parameterized floats use LSB-first 32-bit word buffers (`DenseStorage::PackedWords` / `DenseStorage::PackedFloatWords`) padded to `ceil(inner_cols * bits / 32)` `u32` words per row with trailing padding bits zero. | [`crates/radix-mir-clif/src/abi.rs`](../../crates/radix-mir-clif/src/abi.rs), [`crates/radix-mir-clif/src/lower/tensor_kind.rs`](../../crates/radix-mir-clif/src/lower/tensor_kind.rs), [`crates/radix-mir-values/src/dense.rs`](../../crates/radix-mir-values/src/dense.rs) |
| **Mapping point arithmetic** | Individual finite function-space members expose compact ordinal bounds checking (`contains_ordinal`) and coordinate lookup (`output_ordinal`) without materializing the full space cardinality. | [`crates/radix-types/src/space_mapping_point.rs`](../../crates/radix-types/src/space_mapping_point.rs) |
| **Device mapping boundary** | Live mapping values are currently refused with `E1765` on the six source emitters (`c`, `go`, `python`, `rust`, `swift`, `ts`), `E1741` on device MIR lookup, and `function_space_device_value_not_yet` on KIR Metal/WGSL profiles. CLIF host supports bounded mapping execution and closure inversion (`≤ 256` admitted inputs, `≤ 256` dense positions if nonempty, `inputs × bit_length(codomain_count) ≤ 4096`). | [`docs/design/function-space-targets.md`](function-space-targets.md), [`docs/verification/space-conformance.md`](../verification/space-conformance.md) |
| **Disjoint write proofs** | Thread-independence checks certify disjoint lane writes through `RowOwnership` (`Leading`, `LeadingPrefix`, `ChannelAxes`, `Flattened`) over physical tensor coordinates. Field-layout translation and sub-word/packed-word conflicts are not yet modeled. | [`crates/radix-semantic/src/passes/thread_independence/ownership.rs`](../../crates/radix-semantic/src/passes/thread_independence/ownership.rs) |
| **Locale packs** | `spatium`/`space`, `punctum`/`point`, `tensor`/`tensor`, and `tabula`/`map` are established keywords. The word `field` exists as an annotation/metadata key in both `en` and `la`, not a type keyword. In `locale/la/pack.toml`, Latin prose already uses `campus` to mean a class/record struct field. | [`locale/en/pack.toml`](../../locale/en/pack.toml), [`locale/la/pack.toml`](../../locale/la/pack.toml) |

Note on `tensor<bool, S>` construction: as recorded in [`docs/design/space-map-observations.md`](space-map-observations.md), direct `tensor<bool, [2, 2]> {}` initialization was rejected by the checker in the earlier focused host check; boolean masks are already producible via comparison or `map` output initialization. Field initialization must not assume unverified `bool` default constructors exist on every target.

---

## 2. Settled architectural rulings

The following decisions are **settled** and govern all proposals below:

1. **Operator Decision 1 (#4374):** Fields are a distinct domain-indexed type backed by existing tensor storage. Ordinary tensors and the existing space `map` result (`record<values: tensor<T, S>, valid: tensor<bool, S>>`) remain unchanged and compatible.
2. **Rulings 2–5 (#4404):** Spaces preserve flat products in compact order. Each named axis contributes one dimension. Destination membership governs individual stores, and whole-source compatibility governs axis declarations.
3. **Ruling 6A & 6B (#4418):** Built-in queries use ordinary method-call syntax (no new getters). `p.ordinal()` equals `S.ordinal(p)` in `p`'s current declared domain `S`, and explicit domain-relative queries (`S.ordinal(p)`, `S.indices(p)`) remain available.
4. **Ruling 7 (#4418):** Applicable intrinsic method names are reserved on spaces, points, relations, and fields. User-declared methods that collide with an applicable intrinsic on those receivers are rejected at declaration with an explanatory diagnostic. Unrelated receiver types retain the name.
5. **Revised Ruling 8 (#4418):** Family specialization and value application remain distinct. Equal cardinality never establishes compatibility. Different family arguments may yield provably equivalent domains; application adds no implicit coordinate or fresh nominal tag. Dependent sums retain their originating index, and instantiation establishes mutable identity.

---

## 3. Required semantic invariants

These invariants are **mandatory** regardless of which surface spellings are approved in [Section 7](#7-open-decisions-for-operator-approval).

### 3.1 Compatibility with ordinary tensors and space `map`
- Ordinary `tensor<T, S>` indexing, bounds, assignment, and reduction semantics do not change.
- Space-source `map` continues to return `record<values: tensor<T, S>, valid: tensor<bool, S>>` using the source's rank, extents, and zero-based positions (including holes), with all cells initialized before return.
- A field is never implicitly interchangeable with its backing `tensor<T, S>` or with a `map` observation record. Crossing between them requires an explicit view/conversion operation.

### 3.2 Domain-relative interpretation before addressing
- Every field carries three static identities: its **domain** `D`, its **element type** `T`, and its **layout / access contract** (compact vs rectangular masked, read-only vs writable).
- Indexing a field with a point `p` **always interprets `p` in the field's receiving domain `D` first**, and only then translates the resolved member into a backing-storage address:
  - **Compact backing:** physical element index = `D.ordinal(p)` (dense range `0 ‥ D.length()`).
  - **Rectangular (masked) backing:** physical coordinates = `D.indices(p)` (zero-based positional coordinates inside `D`'s base shape `S`, checked against `valid[D.indices(p)]`).
- A subset point `s` of `Sub ⊆ D` passed to a field over `D` MUST derive `D.ordinal(s)` (compact) or `D.indices(s)` (rectangular) — **never** `Sub.ordinal(s)`.
- For IDs `[10, 20, 30]` with `20` excluded:
  - Key `30` reads **position `2`** in a rectangular backing (`[10, 20(hole), 30]`).
  - Key `30` reads **slot `1`** in a compact backing (`[10, 30]`).

### 3.3 Domain identity over shape
- A key whose domain `U` is unrelated to `D` has **no automatic access** to a field over `D`, even when `U` and `D` have identical rank, extents, capacity, and cardinality.
- Reordering or substituting equal-length domains cannot silently reassign field values.
- Unproved key transport (where neither domain equality nor subset containment is proven, and no explicit checked conversion is performed) is rejected before lowering to a raw tensor offset.

### 3.4 Valid zero vs masked hole
- A real zero stored at an admitted member is a valid payload value and must never be conflated with an excluded position or missing entry.
- In a rectangular masked backing, the validity mask is authoritative:
  - Admitted zero: `values[pos] ≡ 0` and `valid[pos] ≡ true`.
  - Excluded hole: `valid[pos] ≡ false` (payload holds an initialized default, never interpreted as a member result).
- In a compact backing, excluded members have no slot at all; every allocated slot `0 ‥ D.length()` belongs to an admitted member, so a stored `0` is unambiguously a valid value.

### 3.5 No uninitialized reads and no host resources in device buffers
- Every cell exposed by a field view must be initialized before the view becomes observable. Views over uninitialized or partially written backing storage are forbidden.
- Excluded positions in a rectangular masked backing must still hold an initialized default of `T` (preserving the [`space-map-observations.md`](space-map-observations.md) invariant) so backing memory is never indeterminate.
- Device-resident field backings may hold only device-admissible, canonical value payloads. Host-only resources — including closures, heap strings, arbitrary host objects, live arena/buffer handles, `inf`, `rational`, and unproved host mapping handles — are excluded from device buffers and refused explicitly by target admission.
- Serialized field signatures and IR cache metadata carry domain, element, access, and layout contracts only — never live backing handles or pointers (see [#4445](https://github.com/faberlang/faber/issues/4445)).

### 3.6 Snapshot and version safety
- A retained immutable snapshot of a field must continue to observe the values (and, for masked fields, validity state) captured when the snapshot was taken.
- Reusing or overwriting a mutable backing buffer (for example during double-buffered stepping or a new relation/edge-set generation) **must not** silently mutate an existing retained snapshot or cause it to observe a new edge set / domain revision.
- A bare integer ordinal does not identify a domain revision, snapshot generation, or buffer version.

### 3.7 Disjoint destination writes at the physical storage unit (for `#4458`)
Logical uniqueness of point keys is **necessary but not sufficient** for race-free concurrent writes in `thread lane` loops. Disjointness must hold at the **physical storage unit** of the backing buffer:

| Backing element storage | Physical write unit | Concurrent lane rule |
| --- | --- | --- |
| Dense scalar (`f32`, `f64`, `i32`, `i64`, `u8`, `u32`, `u64`, `bool` byte) | One addressable element cell | Distinct physical indices (via proven bijective `D.ordinal(p)` for compact or `D.indices(p)` for rectangular) are disjoint writes. |
| Bit-packed integer / float (`DenseStorage::PackedWords` / `PackedFloatWords`) | One 32-bit `u32` word (row-padded LSB-first, `ceil(inner_cols * bits / 32)` words per row) | **Two distinct elements falling in the same `u32` word collide** under ordinary read-modify-write stores! Concurrent lane writes require either (a) one whole word / whole row owned per lane, (b) non-overlapping word ranges proven from `(bits, inner_cols, physical_index)`, or (c) an explicit target-supported atomic word update. |
| Multi-cell / boxed carrier (e.g., complex `[re, im]`, record row) | The full element stride owned by one key | Disjoint iff no two keys share any overlapping sub-cell offset within the backing. |
| Aliased writable views | Underlying storage root, not view binding | Two writable field bindings backed by the same storage root (or overlapping slice) are **not** disjoint even if they carry different domain types or shifted offsets. |

For filtered domains with holes and nonzero offsets:
- A lane loop over `D` writing a **compact** field over `D` maps lane ordinal `k` to unique slot `k` (dense bijection `0 ‥ D.length()`), provided the storage unit is not shared across slots.
- A lane loop over `Sub ⊆ D` writing a **rectangular** field over `D` maps lane member `p` to unique position `D.indices(p)` (injective because `Sub` is a subset of `D`'s positions and `D`'s position map is injective), provided no hole is written and no two elements share a read-modify-write packed word.
- A gather reading from a **distinct** immutable previous field snapshot `prev` while writing to `curr` is safe when `prev` and `curr` are proven backed by non-overlapping storage roots.
- Indirect/data-dependent write indices (e.g., `dst[f(p)] ← v` without an injectivity proof on `f`) and overlapping writable aliases are rejected.

Existing tensor `RowOwnership` diagnostics remain intact.

---

## 4. Compact and rectangular layout & conversion checks

### 4.1 Layout properties

| Property | Compact layout | Rectangular (masked) layout |
| --- | --- | --- |
| Backing tensor shape | `[D.length()]` (1-D, dense) | `D.shape()` (rank `D.rank()`, base extents `S`) |
| Backing element count | `D.length()` | `D.capacity()` (product of `D.shape()`) |
| Storage for excluded members | None (omitted) | Present, initialized to default of `T`, marked `false` in `valid` |
| Mask tensor | Not required (membership is structural) | `valid: tensor<bool, S>` (authoritative) |
| Requires positional domain? | No — requires exact compact ordinal capability (`D.length()`, `D.ordinal(p)`). | Yes — requires positional layout (`D.rank()`, `D.shape()`, `D.indices(p)`). |
| Key-to-address formula | `D.ordinal(p)` | `D.indices(p)` (with `valid[pos] ≡ true`) |
| Empty domain (`D ∖ D`, base shape `[3]`) | Shape `[0]`, 0 slots | Shape `[3]`, 3 default values, 3 `false` mask bits |
| Zero-length axis (`shape [0, 3]`) | Shape `[0]`, 0 slots | Shape `[0, 3]`, 0 values, 0 mask bits |
| Ragged / non-rectangular domain | Supported whenever exact ordinals exist | **Refused** unless a separate padded rectangular envelope is defined explicitly |

A domain with a **deferred or unknown cardinality** (or an unavailable count exceeding the target/allocation limit) cannot allocate a compact backing silently. An unavailable count is never treated as zero.

### 4.2 Backing validation checks (at view formation / conversion)

Before exposing a **compact** field view over existing storage `buf` for domain `D` and element type `T`:
1. **Domain cardinality check:** `D.length()` is exact and representable in the target allocation index width (overflow checked before allocation).
2. **Element kind & representation check:** `buf`'s element kind matches `T` exactly (no silent width narrowing or reinterpretation between signed/unsigned, float formats, or dense vs packed). For bounded mapping point payloads (`#4444`), verify the carrier width holds every admitted ordinal and reject noncanonical unused bit patterns on construction/readback.
3. **Initialization check:** `buf` is fully initialized (`0 ‥ D.length()`).
4. **Extent & element-count check:** `buf` is 1-D with length equal to `D.length()` (or, if explicitly sliced/strided under a future extension, exact byte count and element count match `D.length()` with verified contiguity).
5. **Alignment & byte-count check:** Backing buffer byte length and alignment satisfy `T`'s storage layout without overflow (`elem_count × elem_bytes` for dense; exact row-padded word count for `PackedWords`/`PackedFloatWords`).
6. **Lifetime & access check:** `buf` outlives the field view, host-only resources are absent when targeting device buffers, and write permission requires an exclusive/mutable backing.
7. **Layout order check:** Entries follow `D`'s canonical compact member order (rightmost declared axis varying fastest for product domains; input-order mapping table with last input varying fastest for function spaces).

Before exposing a **rectangular (masked)** field view over `(values, valid)` for domain `D` and element type `T`:
1. **Positional capability check:** `D` has positional layout facts (`D.rank()`, `D.shape()`, `D.indices(p)`). Unpadded ragged domains and pure mapping domains (no positional indices) are refused.
2. **Shape & rank match:** `values.shape()` and `valid.shape()` both equal `D.shape()` exactly (same rank and same extent on every axis, in declared axis order — never just equal product capacity).
3. **Element kind check:** `values` carries `T` exactly and `valid` carries `bool`.
4. **Initialization check:** Both `values` and `valid` are fully initialized over all `D.capacity()` positions.
5. **Mask agreement check:** For a domain `D` with statically known membership, every position `pos` where `valid[pos]` is `true` must correspond to an admitted member of `D` (or the view enforces the intersection / rejects mismatch — see [Open Decision 3](#73-mask-authority-and-snapshotversion-retention)). Excluded positions must have `valid[pos] ≡ false`.
6. **Lifetime & access check:** Same as compact check 6.

### 4.3 Conversions between representations

| Conversion | Preconditions & checks | Behavior on holes & zeros | Failure mode |
| --- | --- | --- | --- |
| **Observation record `{ values, valid }` → rectangular field over `D`** | Checks 1–6 above; verifies `valid` agrees with `D` (or rejects positions where `valid[pos] ≡ true` for an excluded position or `valid[pos] ≡ false` for a required member — see Decision 3). | Preserves `(0, true)` as admitted zero and `(0, false)` as excluded hole. Does not evaluate any mapped body again. | Shape/rank/kind/order mismatch or mask disagreement fails explicitly before returning the field. |
| **Rectangular field over `D` → observation record `{ values, valid }`** | Domain `D` has positional shape `S`. | Produces ordinary `record<values: tensor<T, S>, valid: tensor<bool, S>>` with all holes initialized to `T`'s default and `valid` set accurately. | Refused if `D` is non-positional or `T` lacks a supported initialized default. |
| **Compact field over `D` → rectangular field over `D`** | `D` is positional with known `D.shape()`; `T` has an initialized default. | Allocates/fills `values` with default of `T` and `valid` with `false`, then scatters each compact slot `k` (`0 ‥ D.length()`) to `D.indices(D[k])` and sets `valid` to `true`. Real zeros get `(0, true)`. | Refused if `D` is non-positional, `T` lacks a default, or `D.capacity()` overflows. |
| **Rectangular field over `D` → compact field over `D`** | `D` has exact `D.length()` and canonical compact order; `valid` agrees with `D`'s admitted members. | Gathers each admitted member `D[k]` from `D.indices(D[k])` into slot `k`. Excluded positions are skipped and never fault; real zeros are copied as `0`. | Refused if any required member has `valid ≡ false` (incomplete observation) or count overflows. |
| **Field over `D1` → field over `D2`** | No implicit conversion. Allowed only via an explicit conversion with a proof that `D1` and `D2` denote equivalent domains (Revised Ruling 8) or explicit key-mapping pass. | If `D1` and `D2` differ in member order or identity, silent reinterpretation is forbidden. | Rejected at compile time if domains are unrelated or inequivalent. |

---

## 5. Required examples (illustrative target semantics)

> **Status note:** All snippets below illustrate **proposed syntax** (pending [Section 7](#7-open-decisions-for-operator-approval)) to make the required semantic invariants concrete. They have **not** been compiled or executed. Type spelling `field<D, T>` and initializer forms are placeholders for Decision 1.

### 5.1 Example 1 — Valid zero vs masked hole

```fab
space Row {
    axis unsigned id ∈ [10, 20, 30]
    without id ≡ 20
}

# Proposed space map (existing record contract in space-map-observations.md):
let record<values: tensor<signed, [3]>, valid: tensor<bool, [3]>> obs ←
    map from Row at [i] let p → signed {
        if p.id ≡ 10 then return 0
        return p.id ↦ signed
    }
```

Expected table (base shape `[3]`, capacity `3`, length `2`):

| Position | `id` | `obs.values[pos]` | `obs.valid[pos]` | Meaning |
| --- | --- | --- | --- | --- |
| `0` | `10` | `0` | `true` | **Admitted real zero** |
| `1` | `20` | `0` (default) | `false` | **Excluded hole** (never ran body) |
| `2` | `30` | `30` | `true` | Admitted value |

In a rectangular masked field derived from `obs`:
- Reading key `Row[0]` (`id = 10`) returns `0` (admitted).
- Key `id = 20` is not a member of `Row`; it cannot be passed as a `point<Row>`, and `obs.valid[1]` is `false`.
- In a compact field over `Row`, backing storage is `[0, 30]` (length `2`). Slot `0` holds the valid zero; hole `20` has no slot.

### 5.2 Example 2 — Middle hole: compact vs rectangular addressing

Using the same `Row` (`[10, 20, 30]` with `20` excluded):

```fab
let point<Row> p30 ← Row[1]   # compact ordinal 1 is member (id = 30)
assert p30.id ≡ 30
assert Row.ordinal(p30) ≡ 1
assert Row.indices(p30) ≡ [2]
```

| Field backing for `Row` | Backing shape | Physical read for `p30` (`id = 30`) | Backing contents |
| --- | --- | --- | --- |
| **Compact** | `[2]` | slot **`1`** (`Row.ordinal(p30)`) | `[v10, v30]` |
| **Rectangular (masked)** | `[3]` | position **`2`** (`Row.indices(p30)`) | `[v10, default(false), v30]` |

The logical value read via `p30` is identical (`v30`) in both layouts.

### 5.3 Example 3 — Shifted subset ordinal (`Senior` point into full `Worker` field)

```fab
space Worker {
    axis unsigned id ∈ [10, 20, 30]
}

space Senior = Worker {
    without id ≡ 20
}

# `Senior` has compact members [10, 30]; `Worker` has compact members [10, 20, 30].
let point<Senior> s ← Senior[1]      # s.id ≡ 30
assert s.ordinal() ≡ 1               # ordinal in Senior (Ruling 6B)
assert Worker.ordinal(s) ≡ 2         # ordinal in Worker (receiving domain!)
assert Worker.indices(s) ≡ [2]       # position in Worker
```

When indexing a field `w_score` declared on the **full domain `Worker`**:
- `s` is proven assignable to `point<Worker>` because `Senior ⊆ Worker`.
- `w_score[s]` **must** interpret `s` in `Worker` before addressing `w_score`'s backing:
  - Compact `Worker` field (length `3`): reads slot **`2`** (`Worker.ordinal(s)`), NOT slot `1` (`s.ordinal()`).
  - Rectangular `Worker` field (shape `[3]`): reads position **`2`** (`Worker.indices(s)`).
- Reading slot `1` would silently return worker `20`'s score — a correctness bug forbidden by [Invariant 3.2](#32-domain-relative-interpretation-before-addressing).

### 5.4 Example 4 — Empty domains (filtered-empty vs zero-length axis)

Two distinct empty domains exist and must not be conflated:

| Empty form | Base shape `S` | `capacity()` | `length()` | Compact backing | Rectangular backing |
| --- | --- | --- | --- | --- | --- |
| **Filtered-empty** (`Row ∖ Row`) | `[3]` | `3` | `0` | shape `[0]`, 0 elements | `values`: shape `[3]` all default; `valid`: shape `[3]` all `false` |
| **Zero-length axis** (`axis unsigned x ∈ exclusive 0`) | `[0]` | `0` | `0` | shape `[0]`, 0 elements | `values`: shape `[0]`, 0 elements; `valid`: shape `[0]`, 0 elements |

In both cases:
- Body of a `map` runs **0 times**.
- No valid `point<Empty>` value can be constructed, so keyed lookup is unreachable at runtime (and `Empty[0]` traps).
- Reductions over the empty domain follow each operator's existing empty semantics (`sum` yields `0`, `min` yields `none` / empty optional).

### 5.5 Example 5 — Equal extents, different domain identities (compile-time rejection)

```fab
space TeamA {
    axis unsigned slot ∈ exclusive 4
}

space TeamB {
    axis unsigned slot ∈ exclusive 4
}

# Both have rank 1, shape [4], capacity 4, length 4 — yet are DISTINCT domains.
# Proposed reject: domain mismatch (diagnostic code to be allocated in #4440+)
fn read_mismatch(field<TeamA, f32> scores, point<TeamB> b) → f32 {
    return scores[b]   # REJECTED: point<TeamB> is not in TeamA
}
```

Similarly, a domain `Reversed` with `[3, 2, 1, 0]` has the same shape `[4]` and set of integer values as `exclusive 4`, but different order/identity; it cannot silently index or convert to a field over `TeamA`.

### 5.6 Example 6 — Ruling 7 intrinsic name collision (negative and positive controls)

Per [Ruling 7 (#4418)](https://github.com/faberlang/faber/issues/4418#issuecomment-8233974172):
- **Negative control (rejected at declaration):** Declaring a user method with a reserved intrinsic name (e.g., `ordinal`, `length`, `capacity`, `shape`, `rank`, `indices`, or any field-specific intrinsic approved in Decision 6) on a space, point, relation, or field receiver is rejected with a diagnostic explaining the conflict.
- **Positive control (accepted):** An unrelated class/struct such as `class Packet { fn ordinal() → unsigned { ... } }` retains the name `ordinal` with no conflict.

### 5.7 Example 7 — Packed storage unit collision (for `#4458`)

Consider a compact field of `u4` (4-bit packed integer) over a 16-member domain backed by `DenseStorage::PackedWords`:
- Backing has `ceil(16 × 4 / 32) = 2` `u32` words.
- Members `0..7` pack into `words[0]`; members `8..15` pack into `words[1]`.
- In a `thread lane` loop, lane `0` writing member `0` and lane `1` writing member `1` are **logically distinct keys** but **collide on `words[0]`** under ordinary read-modify-write stores!
- Therefore `#4458` must either reject concurrent ordinary RMW writes into shared `u32` words, require word-level ownership / atomic word updates, or lower to a non-packed byte/word carrier when targeting concurrent lanes without atomics.

---

## 6. Out of scope for the initial contract

Per [#4374](https://github.com/faberlang/faber/issues/4374) and [#4439](https://github.com/faberlang/faber/issues/4439), the following are explicitly **deferred / excluded** from this initial specification:
- Live retargeting (re-binding an existing field view to a different backing buffer or domain revision in place).
- Implicit coercion between fields and ordinary tensors or space `map` records.
- Implicit enumeration of large or symbolic-count domains to materialize compact buffers.
- Unrestricted first-class spaces or arbitrary space-returning functions.
- Live state migration across domain revisions.
- Graph algorithms, numerical solver policy, or scheduling policy.
- General non-CPU device support for arbitrary mapping point closures (follows [`docs/design/function-space-targets.md`](function-space-targets.md)).

---

## 7. Open decisions for operator approval

Every item below introduces genuinely new syntax, semantics, ownership, or compatibility behavior not yet settled by [#4374](https://github.com/faberlang/faber/issues/4374) or [#4418](https://github.com/faberlang/faber/issues/4418). **Operator sign-off is required before implementing the affected surface in [#4440](https://github.com/faberlang/faber/issues/4440)+.**

### 7.1 Type spelling, formation/initializer syntax, and indexing syntax

| Dimension | Proposed starting point | Alternatives |
| --- | --- | --- |
| **Type name (`en` / `la`)** | **Needs decision.** Avoid `tabula` (already `map` in both locales). In `en`, `field<D, T>` matches [#4374](https://github.com/faberlang/faber/issues/4374) prose. In `la`, `campus` already denotes struct/class fields throughout `locale/la/pack.toml` diagnostics, so consider **`ager<D, T>`** (classical Latin for an open tract/field, zero collision) vs `campus<D, T>` (accepting prose disambiguation) vs `area<D, T>`. | Keep layout out of the type (`field<D, T>` with runtime/internal layout tag), OR put layout in the type (`field<D, T, via compact>` / `field<D, T, via masked>`). Putting layout in the type lets `#4441`/`#4445`/`#4458` check layout statically with zero dispatch overhead, at the cost of a third optional type parameter (defaulting to `compact`?). |
| **Formation / initializer** | Explicit checked view constructors (no live retargeting): e.g. `field<D, T>.from_compact(buf)` / `field<D, T>.from_masked(obs)` (or free/method `view_compact<D>(buf)` / `obs.as_field<D>()`), plus zero/fill initialization `field<D, T> { ... }` only where `T` has a supported default. | Extend `map from D` with an opt-in destination (`map from D into field<D, T>`), keeping bare `map from D` returning the existing observation record. Or a dedicated `field<D, T> ↤ buf` conversion form matching Faber's `↤` glyph law. |
| **Read syntax** | Follow Faber's **three-read collection law**: `f[p]` (traps if invalid/stale), `f.get(p) → T ∪ none`, `f.at(p) → T ⇥ IndexFault` (Wait: since `p: point<D>` is already statically proven to be a member of `D`, clarify when `.get`/`.at` can fail — only on mismatched/incomplete runtime masks or stale snapshots, or omit `.get` for compact fields!). | Keep `f[p]` only (total for valid compact fields over initialized `D`, traps on masked holes when mask disagrees) — avoids misleading `T ∪ none` on statically total compact fields. |
| **Write syntax** | `f[p] ← v` for single-point store into writable `mut field<D, T>`, and `dst ⇇ src` for whole-field compatible copy/write (matching tensor `⇇`). | Restrict initial `#4442` slice to compact read-only views + explicit buffer write only; add `f[p] ← v` once alias checks land in `#4441`. |

**Key question for operator:** Should layout (`compact` vs `masked`) be part of the **static type** (e.g., `field<D, T>` defaulting to compact vs `field<D, T, via compact|masked>`, enabling static layout checks in `#4440`/`#4445`/`#4458`) or a **runtime representation** behind one `field<D, T>` type? And what should the `en` and `la` keyword spellings be (especially `ager` vs `campus` in `la`)?

### 7.2 Borrow vs copy view semantics, borrow duration, and mutable aliasing rules

| Dimension | Proposed starting point | Alternatives |
| --- | --- | --- |
| **View ownership class** | **Option A (Borrowed view, recommended starting point):** A checked view over existing tensor storage behaves like Faber's **bounded `ref` view** (class 2 in `skills/faber/SKILL.md`): read-only view freezes source writes (`E1535`-equivalent) and `own` moves (`E1537`-equivalent) until last use; cannot be stored in non-`ref` cells (`E1832`-equivalent), returned if local-backed (`E1539`-equivalent), or captured by closures (`E1538`-equivalent). | **Option B (Owning container / aliasing handle):** A field acts like class 3 (`tensor`/`list`): `let` aliases the backing ref-counted buffer, `mut` permits mutation with deep read-only checks (`E1662`), `copy` deep-duplicates. Simpler to return and store in structs (needed for `#4446` snapshots!), but requires runtime refcount/generation tracking for snapshot isolation. |
| **Hybrid option** | **Option C:** Owned `field<D, T>` (aliasing container, safe to return and snapshot via refcount + immutable snapshot freeze) **plus** borrowed `ref field<D, T>` for zero-copy views over an external caller-owned tensor without moving or copying. | Pure Option A everywhere (copy to escape/snapshot). |
| **Mutable aliasing** | Exclusive `mut`: creating a `mut` field view over `buf` freezes all other reads/writes to `buf` for the duration of the view. Two `mut` views over the same storage root are rejected. | Runtime borrow-flag checking (dynamic trap on conflict). |
| **Live retargeting** | **Excluded** in initial proposal (per `#4374`). | Defer to a later RFC. |

**Key question for operator:** Choose **Option A** (strict borrowed `ref` view only), **Option B** (owning/aliasing container like `tensor`), or **Option C** (owned `field` + borrowed `ref field`). Note that `#4446`'s retained snapshots and double-buffer swaps directly depend on whether a field can outlive a local construction scope without copying.

### 7.3 Mask authority and snapshot/version retention

| Dimension | Proposed starting point | Alternatives |
| --- | --- | --- |
| **Mask authority on `from_masked(obs)`** | `valid` is authoritative for observation records (preserving `space-map-observations.md`). At checked view formation against static domain `D`, **Option A (Strict validation):** check all `D.capacity()` positions so every `valid[pos]` matches `D`'s membership predicate exactly (fail formation if any hole is marked `true` or any member is marked `false`). | **Option B (Trust + runtime guard):** assume caller's `valid` matches `D` if shapes match, checking `valid[pos]` at each read (cheaper O(1) formation, but violates total `D` lookup if an admitted member is marked `false`). **Option C (Sub-domain mask):** allow `valid` to be strictly sparser than `D` (turning reads into `T ∪ none` / failable). |
| **Snapshot / version retention** | **Option A (Immutable copy / sealed buffer):** `snapshot()` seals or copies the backing into an immutable owning buffer; subsequent writes/reuses of the original mutable buffer cannot affect it. Zero runtime version checks on reads. | **Option B (Generation-stamped handles):** each mutable backing carries a monotonic generation counter; snapshots capture `(buffer_id, generation)` and reject reads after reuse/overwrite with a stale-snapshot fault. Prevents silent aliasing without copying, but fails reads instead of keeping old data observable! (Note: `#4374` requires that *"A retained immutable snapshot must remain observable as captured"*, which favors **Option A** or **Option C** copy-on-write over pure invalidation.) **Option C (Copy-on-write / double-buffer swap):** retain an `Rc`/refcount on the immutable buffer; attempting to reuse a buffer whose refcount > 1 clones before mutating (or swaps to a fresh buffer). |

**Key question for operator:** Confirm **Option A** (strict mask validation at `from_masked` time) vs **B/C**, and confirm **Option A** (immutable sealed/copied snapshot) vs **Option C** (CoW / refcounted double-buffer swap) for `#4446` snapshot retention.

### 7.4 Failure channel and failure phases

| Phase | Proposed behavior | Open choice |
| --- | --- | --- |
| **Compile time** | Reject: domain mismatch (`TeamA` vs `TeamB`), unproved subset transport, invalid/missing type arguments, unsupported element type `T`, non-positional domain with masked layout, uninitialized backing, read-only write attempts, conflicting Ruling 7 method names, host resources in device fields, and unsafe packed-word/aliased lane writes (`#4458`). | Allocate dedicated diagnostic codes in `docs/design/diagnostic-code-allocation.tsv` during `#4440`+ (none assigned in this spec PR). |
| **Checked view formation / conversion** | Runtime checks that cannot be proven statically (e.g., runtime-sized buffer length, alignment, element count overflow, mask-vs-domain agreement, noncanonical packed mapping payload in `#4444`). | **Option A:** Fallible via `⇥` error channel (requires explicit `⊥ fallback`, `do/catch`, or caller `⇥`). Reuse existing `IndexFault` / `RangeFault` / `ConversionFault` vs introduce a new prelude fault union `FieldFault`? **Option B:** Trap on invalid formation (simpler call sites, matches `tensor` shape traps). **Option C:** Return `field<D, T> ∪ none`. |
| **Keyed read / write (post-formation)** | Once a field view has passed formation checks, compact `f[p]` is **total** for valid `p: point<D>` (zero per-access bounds check needed!). Masked `f[p]` is total if formation validated exact mask agreement (Option A in 7.3), or checks `valid[pos]` and traps/faults if Option B/C in 7.3 is chosen. | If stale-version handles exist (only under Decision 7.3 Option B), specify whether stale access traps or fails on `⇥`. |
| **Device targets** | Explicit compile-time target refusals (no silent CPU fallback, no silent width narrowing, no implicit enumeration), matching `docs/design/function-space-targets.md`. | Follow existing `E1741` / `E1765` target refusal conventions. |

**Key question for operator:** For checked formation/conversion failures that cannot be proven at compile time, should constructors return `⇥ FieldFault` (new prelude fault union), reuse existing `IndexFault`/`RangeFault`/`ConversionFault`, return `∪ none`, or trap?

### 7.5 Bounded mapping point carriers (`#4444` boundary)

When a field element `T` is a bounded mapping point `point<A → B>` (e.g., 8-cell automaton boards or rules):
- **Canonical packing:** stored as an existing fixed-width integer carrier (`u8`, `u16`, `u32`, `u64`, etc.) holding the compact mapping ordinal.
- **Noncanonical bit rejection:** if the carrier has unused bit patterns (e.g., a domain of cardinality `200` stored in `u8`), values `≥ 200` are noncanonical and must be rejected on checked view formation and/or readback.
- **Open choice:** Should the carrier width be **inferred automatically** as the smallest dense/packed integer width fitting `|A → B|` (e.g., `u8` for 256 boards), or **declared explicitly** in the field/conversion (e.g., `via u8`)? And should noncanonical values be checked **eagerly on view formation** (O(N), total reads afterward) or **lazily on readback** (O(1) formation, checked reads)?

### 7.6 Exact reserved intrinsic method list on fields (Ruling 7)

Under settled [Ruling 7 (#4418)](https://github.com/faberlang/faber/issues/4418#issuecomment-8233974172), applicable intrinsic method names are reserved on field receivers. Proposed candidate set for operator confirmation:

- Domain/layout queries forwarded from the field's domain/layout: `length()`, `capacity()`, `rank()`, `shape()`, `ordinal(p)`, `indices(p)` (only where the domain/layout provides them, matching `#4374`).
- Field access/conversion methods (contingent on Decisions 7.1 and 7.3): `get(p)`, `at(p)`, `snapshot()`, `as_compact()`, `as_masked()`. (Exact names depend on Decisions 7.1–7.3.)

Note that user-defined methods on unrelated classes/structs retain all of these names.

---

## 8. Downstream implementation mapping

Once the operator approves [Section 7](#7-open-decisions-for-operator-approval), downstream issues consume this contract as follows:

| Issue | Responsibility | Key sections of this spec |
| --- | --- | --- |
| [#4440](https://github.com/faberlang/faber/issues/4440) | Distinct field type carrying domain & element identity (parser, type table, HIR, formatter, `en`/`la` locales) | §§2, 3.1, 3.3, 5.5, 5.6, 7.1, 7.6 |
| [#4441](https://github.com/faberlang/faber/issues/4441) | Checked indexing, writes, domain-to-layout translation, read-only vs writable alias enforcement | §§3.2, 3.3, 5.2, 5.3, 7.1, 7.2 |
| [#4442](https://github.com/faberlang/faber/issues/4442) | Compact scalar field construction & access on CLIF over existing tensor storage | §§3.4, 3.5, 4.1, 4.2, 5.1, 5.2, 5.4, 7.4 |
| [#4443](https://github.com/faberlang/faber/issues/4443) | Explicit bridge between `map` observation records and rectangular masked fields | §§3.1, 3.4, 4.2, 4.3, 5.1, 7.3 |
| [#4444](https://github.com/faberlang/faber/issues/4444) | Bounded mapping point elements in fixed-width tensor carriers with noncanonical payload rejection | §§3.5, 4.2, 7.5 |
| [#4445](https://github.com/faberlang/faber/issues/4445) | Serialization of field layout contracts through imports and IR cache reload (no live handles in metadata) | §§3.5, 4.1, 7.1 |
| [#4446](https://github.com/faberlang/faber/issues/4446) | Snapshot-safe field reuse qualified by the 8-cell automaton host oracle | §§3.6, 4.3, 7.2, 7.3 |
| [#4458](https://github.com/faberlang/faber/issues/4458) | Lane-to-storage disjoint write proofs including `PackedWords` / `PackedFloatWords` physical storage units | §§3.7, 5.7 |

---

## 9. Related documents and issues

- [`docs/design/space-map-observations.md`](space-map-observations.md) — existing space `map` `{ values, valid }` observation contract.
- [`docs/design/function-space-targets.md`](function-space-targets.md) — current finite function-space target admission and refusals.
- [`docs/verification/space-conformance.md`](../verification/space-conformance.md) — current host/device space conformance evidence.
- [`crates/radix-mir-values/src/dense.rs`](../../crates/radix-mir-values/src/dense.rs) — `DenseStorage::PackedWords` and `DenseStorage::PackedFloatWords` 32-bit word layout.
- [`crates/radix-semantic/src/passes/thread_independence/ownership.rs`](../../crates/radix-semantic/src/passes/thread_independence/ownership.rs) — existing `RowOwnership` disjoint-write proofs.
- [`crates/radix-types/src/space_mapping_point.rs`](../../crates/radix-types/src/space_mapping_point.rs) — compact mapping point ordinal arithmetic.
- Issues: [#4374](https://github.com/faberlang/faber/issues/4374) (parent epic), [#4399](https://github.com/faberlang/faber/issues/4399) (fields epic), [#4439](https://github.com/faberlang/faber/issues/4439) (this specification), [#4418](https://github.com/faberlang/faber/issues/4418) (Rulings 6A, 6B, 7, and Revised Ruling 8), [#4404](https://github.com/faberlang/faber/issues/4404) (Rulings 2–5), [#4458](https://github.com/faberlang/faber/issues/4458) (disjoint field-lane writes).
