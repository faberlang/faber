# Range narrowing

The checker keeps the integer facts the language already establishes about a
value, and consumers use them. This note states where those facts come from,
what a symbolic bound is, when a fact dies, and how the mechanism is shared with
null narrowing. It describes what `radix-semantic` does; the code is
`passes/typecheck/flow_range.rs` (algebra, snapshots, undo) and
`passes/typecheck/control.rs` (condition refinement, invalidation, joins).

## Sources

A fact is produced only from a construct that actually guarantees it.

| Source | Fact |
| ------ | ---- |
| `for range a ‥ b let i` | `a ≤ i < b` (a half-open stem; `…` includes `b`) |
| iterating a list/text with its index | `0 ≤ i < length` of that source |
| lane loops, reductions | lane/axis coordinates of the enclosing shape |
| `trapping<T, lo ‥ hi>` read | the value lies in `lo ‥ hi` |
| `if i ≺ n`, `if i ≥ n`, `if i ≡ cx` | the comparison holds on its branch |
| `⊔` / `⊓` clamp | the value lies between the clamp bounds |
| `mod e` | `0 ≤ value < e` for a positive `e` |
| expression range rule | `u8 + u8 → u16` and its neighbours |

Loop and guard facts are installed per edge, not per program point: a `dum`
condition is re-tested before every iteration, so its then-facts are seeded
fresh at body entry, and an `if` condition seeds only its taken edge.

## Symbolic bounds

An endpoint is `Const(i128)` or a `BoundKey`:

- `LiveLength { source, version }` — the live length of a list/text binding,
  tagged with a mutation version.
- `Binding(def)` — the value of an immutable binding (a captured loop endpoint,
  a `let`), identified by definition, never by initializer or spelling.
- `Axis(AxisIdentity)` — a tensor-axis extent: a size parameter, a runtime
  extent identity, or an affine/exact-division term over one.

Only literals and *identical* symbolic keys compare; each side stores at most
one endpoint, and a join drops an incomparable side. A missing endpoint means
"no bound", never an empty interval. This is deliberately not algebra: a fact is
a proof only when there is nothing to reason about.

The extent bound is what lets a clamp or a loop over an axis carry a proof:
"inside axis `k` of tensor `t`" is `0 ≤ i < Axis(t, k)`, so a device index that
the program already clamped to its own extent needs no bounds check. The
structural identity is resolved terms, not numeric index IDs.

## Invalidation

A fact holds only while its source cannot change.

- A store into a `mut` binding ends that binding's facts; the store restores
  the binding's flow base.
- A mutation of a list source (`append`, `pop`, a projected store, any call that
  may write a mutable source) bumps the length version. A surviving endpoint
  whose recorded version no longer matches is stripped at the next join, so a
  stale length cannot prove a read.
- Text contents are not changed in place, so a text length version survives
  reads; a call that can write mutable sources still kills facts derived from
  mutable sources.
- Loop entry drops facts for bindings the body assigns and for mutable sources
  the body may write, before the condition's taken facts are installed.
- On exiting a loop, facts established by the body do not survive: the
  continuation resumes from the post-invalidation entry snapshot.

Snapshots restore edge state and never the fresh-version counter, so two
separately mutated edges cannot accidentally share a newly minted identity.

## Consumers

- `flow_range_access` discharges the handler requirement of failable `at`
  (`0 ≤ i < len`) and `slice` (`0 ≤ start ≤ end ≤ len`); everything unproven
  keeps the requirement and the same diagnostic.
- `flow_range_index` records proven accesses; MIR lowers them to `ProvenIndex`,
  which device and host bounds checks may omit. No later stage derives a proof
  of its own, and `ProvenIndex` is treated as `Index` by a consumer that ignores
  proof.
- Store trap checks use the same facts for a value proven to fit its cell.
- An authored `⊥` default on a proven failable call stays legal; the checker
  records it as a dead call default, and a Norma regression test holds the
  library at zero such sites.

## Sharing with null narrowing

Range and null facts are one mechanism, not two. A refinement set is a list of
`(FactKey, FactValue)`:

- `FactKey` is `Binding`, `Field { base, path }`, or `EqualLengths`.
- `FactValue` carries both halves: `ty` (the null/type refinement, e.g. a
  non-null core) and `range` (the integer interval).

So a condition produces its then-facts and else-facts once, each entry may
refine the type, the interval, or both, and the same machinery installs them on
a branch edge, undoes them at a store, and joins them at a merge. Only the
producer and consumer know which half they care about.

## Limits

Facts are not inferences. `while i ≺ s.length()` with a starting `i ← 0` proves
nothing about `i ≥ 0`: the declaration is not a guard, and an assignment ends
the previous fact. Code that wants the proof writes the loop as
`for range 0 ‥ s.length() let i`, or guards both ends
(`if i ≥ 0 and i ≺ s.length()`). Contradictory intervals are not an unreachable
edge; they simply fail to prove.
