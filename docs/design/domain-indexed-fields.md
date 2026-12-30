# Domain-indexed fields: view, initialization, and layout contract

This specification records the approved field contract for
[#4439](https://github.com/faberlang/faber/issues/4439) and Track 5
([#4399](https://github.com/faberlang/faber/issues/4399)). The [combined operator ruling](https://github.com/faberlang/faber/issues/4374#operator-ruling-for-tracks-37)
also governs the field-dependent part of Track 7
([#4401](https://github.com/faberlang/faber/issues/4401)). Field examples use
target syntax and require downstream compiler work.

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

The field contract carries forward [Operator Decision 1](https://github.com/faberlang/faber/issues/4374#operator-decisions), [Rulings 2–5](https://github.com/faberlang/faber/issues/4404#issuecomment-8232900192), [destination membership](https://github.com/faberlang/faber/issues/4404#issuecomment-8233189373), [Ruling 6A](https://github.com/faberlang/faber/issues/4418#issuecomment-8233746439), [Ruling 6B](https://github.com/faberlang/faber/issues/4418#issuecomment-8233784477), [Ruling 7](https://github.com/faberlang/faber/issues/4418#issuecomment-8233974172), and [Revised Ruling 8](https://github.com/faberlang/faber/issues/4418#issuecomment-8234092529).

1. **Operator Decision 1 (#4374):** Fields are a distinct domain-indexed type backed by existing tensor storage. Ordinary tensors and the existing space `map` result (`record<values: tensor<T, S>, valid: tensor<bool, S>>`) remain unchanged and compatible.
2. **Rulings 2–5 (#4404):** Spaces preserve flat products in compact order. Each named axis contributes one dimension. Destination membership governs individual stores, and whole-source compatibility governs axis declarations.
3. **Ruling 6A & 6B (#4418):** Built-in queries use ordinary method-call syntax (no new getters). `p.ordinal()` equals `S.ordinal(p)` in `p`'s current declared domain `S`, and explicit domain-relative queries (`S.ordinal(p)`, `S.indices(p)`) remain available.
4. **Ruling 7 (#4418):** Applicable intrinsic method names are reserved on spaces, points, relations, and fields. User-declared methods that collide with an applicable intrinsic on those receivers are rejected at declaration with an explanatory diagnostic. Unrelated receiver types retain the name.
5. **Revised Ruling 8 (#4418):** Family specialization and value application remain distinct. Equal cardinality never establishes compatibility. Different family arguments may yield provably equivalent domains; application adds no implicit coordinate or fresh nominal tag. Dependent sums retain their originating index, and instantiation establishes mutable identity.

---

## 3. Required semantic invariants

These invariants apply to the [approved field surface](#7-approved-field-surface).

### 3.1 Compatibility with ordinary tensors and space `map`
- Ordinary `tensor<T, S>` indexing, bounds, assignment, and reduction semantics do not change.
- Space-source `map` continues to return `record<values: tensor<T, S>, valid: tensor<bool, S>>` using the source's rank, extents, and zero-based positions (including holes), with all cells initialized before return.
- A field is never implicitly interchangeable with its backing `tensor<T, S>` or with a `map` observation record. Crossing between them requires an explicit view/conversion operation.

### 3.2 Domain-relative interpretation before addressing
- Every field carries three static identities: its **domain** `D`, its **element type** `T`, and its **layout / access contract** (compact vs rectangular masked, read-only vs writable).
- Indexing a field with a point `p` **always interprets `p` in the field's receiving domain `D` first**, and only then translates the resolved member into a backing-storage address:
  - **Compact backing:** physical element index = `D.ordinal(p)` (dense range `0 ‥ D.length()`).
  - **Rectangular (masked) backing:** physical coordinates = `D.indices(p)` (zero-based positional coordinates inside `D`'s base shape `S`, with mask agreement established at formation).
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
2. **Element kind & representation check:** `buf`'s element kind matches `T` exactly (no silent width narrowing or reinterpretation between signed/unsigned, float formats, or dense vs packed). For bounded mapping point payloads (`#4444`), verify the carrier width holds every admitted ordinal and reject noncanonical unused bit patterns at checked formation.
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
5. **Mask agreement check:** For every position `pos`, `valid[pos]` must exactly match `D`'s membership. Admission requires `true` and exclusion requires `false`. See [mask validation](#73-mask-validation-and-immutable-snapshots).
6. **Lifetime & access check:** Same as compact check 6.

### 4.3 Conversions between representations

| Conversion | Preconditions & checks | Behavior on holes & zeros | Failure mode |
| --- | --- | --- | --- |
| **Observation record `{ values, valid }` → rectangular field over `D`** | Checks 1–6 above; verifies `valid` agrees with `D` (or rejects positions where `valid[pos] ≡ true` for an excluded position or `valid[pos] ≡ false` for a required member). | Preserves `(0, true)` as admitted zero and `(0, false)` as excluded hole. Does not evaluate any mapped body again. | Shape/rank/kind/order mismatch or mask disagreement fails explicitly before returning the field. |
| **Rectangular field over `D` → observation record `{ values, valid }`** | Domain `D` has positional shape `S`. | Produces ordinary `record<values: tensor<T, S>, valid: tensor<bool, S>>` with all holes initialized to `T`'s default and `valid` set accurately. | Refused if `D` is non-positional or `T` lacks a supported initialized default. |
| **Compact field over `D` → rectangular field over `D`** | `D` is positional with known `D.shape()`; `T` has an initialized default. | Allocates/fills `values` with default of `T` and `valid` with `false`, then scatters each compact slot `k` (`0 ‥ D.length()`) to `D.indices(D[k])` and sets `valid` to `true`. Real zeros get `(0, true)`. | Refused if `D` is non-positional, `T` lacks a default, or `D.capacity()` overflows. |
| **Rectangular field over `D` → compact field over `D`** | `D` has exact `D.length()` and canonical compact order; `valid` agrees with `D`'s admitted members. | Gathers each admitted member `D[k]` from `D.indices(D[k])` into slot `k`. Excluded positions are skipped and never fault; real zeros are copied as `0`. | Refused if any required member has `valid ≡ false` (incomplete observation) or count overflows. |
| **Field over `D1` → field over `D2`** | No implicit conversion. Allowed only via an explicit conversion with a proof that `D1` and `D2` denote equivalent domains (Revised Ruling 8) or explicit key-mapping pass. | If `D1` and `D2` differ in member order or identity, silent reinterpretation is forbidden. | Rejected at compile time if domains are unrelated or inequivalent. |

---

## 5. Required examples (illustrative target semantics)

Field expressions below illustrate target behavior. The existing space-map
record is the interoperability boundary.

### 5.1 Example 1 — Valid zero vs masked hole

```fab
space Row {
    axis unsigned id ∈ [10, 20, 30]
    without id ≡ 20
}

# Existing observation record contract.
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
# Expected rejection: domain mismatch.
fn read_mismatch(field<TeamA, f32> scores, point<TeamB> b) → f32 {
    return scores[b]   # REJECTED: point<TeamB> is not in TeamA
}
```

Similarly, a domain `Reversed` with `[3, 2, 1, 0]` has the same shape `[4]` and set of integer values as `exclusive 4`, but different order/identity; it cannot silently index or convert to a field over `TeamA`.

### 5.6 Example 6 — Ruling 7 intrinsic name collision (negative and positive controls)

Per [Ruling 7 (#4418)](https://github.com/faberlang/faber/issues/4418#issuecomment-8233974172):
- **Negative control (rejected at declaration):** Declaring a user method with a reserved intrinsic name (e.g., `ordinal`, `length`, `capacity`, `shape`, `rank`, `indices`, or a field intrinsic admitted by the receiver) on a space, point, relation, or field receiver is rejected with a diagnostic explaining the conflict.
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

## 7. Approved field surface

### 7.1 Static layout and access

Field type identity includes domain, element type, and layout. Express the
compact default as `field<D, T>` (Latin `ager<D, T>`), with explicit layout
forms `field<D, T, via compact>` and `field<D, T, via masked>`. A layout
conversion is explicit. Both reader locales preserve layout in signatures
and serialization.

Use explicit checked compact and masked formation over initialized backing
(e.g. `from_compact` and `from_masked`). A masked view requires a positional
domain and exact mask agreement. After formation, `f[p]` is total for an
admitted key in the receiving domain or a proven subset. A writable field
supports `f[p] ← value`. Optional and failable keyed reads are outside
this initial total-access surface.

### 7.2 Borrowed views and exclusive mutation

Start with scoped, zero-copy views of caller-owned backing. A shared read
view holds the values and mask read-only for the borrow. A writable view
has exclusive access to the backing during the borrow, with the membership
mask held fixed. Enforce lifetime and alias constraints using existing
ownership rules. Local-backed borrows cannot escape through returns,
storage or closure capture. The same backing cannot be retargeted under a
live view.

### 7.3 Mask validation and immutable snapshots

The ordinary observation record treats `valid` as authoritative. Formation
of a typed masked field checks that every positional bit agrees with the
domain, including excluded holes and admitted members. Preserve admitted zero
values. A failed mask check rejects formation before any key can be read.

Snapshot creation is explicit. An owning immutable snapshot remains readable
as captured after the source is dropped, reused or swapped. Copying, sealing
or copy-on-write can implement that guarantee. A write to a different
version cannot make a retained snapshot stale. [#4446](https://github.com/faberlang/faber/issues/4446)
tests retention and double-buffer independence.

### 7.4 Failure phases

Reject statically known incompatibilities during compilation. Checked
formation and explicit conversion use `⇥` for failures that depend on runtime
inputs, including extent, alignment, mask or carrier validation. Reuse
applicable typed fault cases. Reads and writes with valid typed keys use
the already-validated layout. Unsupported device representations and unsafe
write aliases fail at target admission or static ownership checking.

### 7.5 Bounded mapping elements

Store canonical mapping ordinals in an existing fixed-width integer carrier.
Use the checked bounded-carrier convention from
[the mapping device classification](https://github.com/faberlang/faber/issues/4455)
where applicable. The carrier must represent every admitted ordinal. Check
noncanonical payloads on formation or checked conversion and preserve
canonicality on stores. The layout and ABI record the chosen carrier.

### 7.6 Applicable queries and reservation

Forward domain queries where their capabilities apply, including `length()`,
`capacity()`, `rank()`, `shape()`, `ordinal(p)` and `indices(p)`. Domain
positions and ordinals keep their meanings when the backing layout differs.
Reserve applicable field intrinsics as they are introduced, following
[Ruling 7](https://github.com/faberlang/faber/issues/4418#issuecomment-8233974172)
and the precedent in [#4480](https://github.com/faberlang/faber/issues/4480).
Unrelated receivers retain those names.

---

## 8. Downstream implementation mapping

The downstream issues consume the [approved contract](#7-approved-field-surface) in prerequisite order.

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
