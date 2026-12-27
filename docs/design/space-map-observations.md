# Mapping spaces to ordinary tensors

This design settles [#3060](https://github.com/faberlang/faber/issues/3060). Space mapping and the saved-value reduction example remain implementation work in [#3061](https://github.com/faberlang/faber/issues/3061); the examples below are expectations, not claims of current execution. Spaces and tensors remain distinct: this design introduces no tensor indexed by a space type, implicit conversion between them, or change to `↠`, `↞`, or ordinary tensor semantics.

## Map result

For a space with base shape `S`, a space-source map whose body has result type `T` produces an ordinary structural record with these fields:

- `values`: `tensor<T, S>`. Each member position contains its saved body result; each excluded position contains the existing initialized default for `T`.
- `valid`: `tensor<bool, S>`. Each member position is `true`; each excluded position is `false`.

Both fields use the source's rank, extents and zero-based **positions**, including holes. They are ordinary tensors: their access, bounds, assignment and reduction rules do not change. All cells must be initialized before the record is returned. An implementation may represent the tensors differently internally, but must behave as if it had initialized both fields, and must never read an uninitialized payload. `valid` is authoritative: a valid zero gives `(0, true)`, distinct from an excluded cell `(0, false)` when the existing default is zero. Reading an in-bounds excluded value is safe and returns the default, which is not a mapped result; out-of-bounds access has ordinary tensor behavior.

Admit only body result types `T` for which existing tensor storage and a usable initialized default are supported. An explicit map result annotation, when present, determines `T` under the existing map typing rules; otherwise infer it from the body. An empty space still requires an inferable or explicit `T`. Refuse unsupported result types by name rather than silently narrow them, invent a default, or introduce nullable tensor elements. For example, `i32` and `f32` tensors have an initialized zero in the focused host check described below. This evidence is not a claim that every tensor element type or target is supported.

The map source is evaluated once, membership is checked before the body, and the body runs exactly once for each member and never for a hole. If an admitted evaluation fails, ordinary map failure behavior applies; no partially completed result is returned. The existing head is the intended spelling, for example `map from Patches at [i, j] let p → i32 { return p.samples() ↦ i32 ⊥ 0 }`. Dispatch on a space produces the record above. Dispatch on a record or rebuildable class remains the existing field map, including its field typing, reconstruction, purity and rejection rules: `map from r let x { return x }` still maps the fields of `r`. Multiple or mixed space sources are outside this contract; do not infer positional alignment between unrelated domains.

## Consuming saved values

The result is a record of ordinary tensors, not a new iterable domain. To reduce the saved results while retaining the original membership, explicitly iterate or reduce over the **same space** and use its positional binders to index `values`. The space traversal excludes holes before the reduction term runs. Alternatively, an ordinary tensor traversal may check the `valid` mask before consuming a value; it must retain ordinary tensor and reduction behavior. No reduction over the record itself is introduced. A caller that modifies the tensors or pairs them with a different domain is responsible for maintaining consistency; there is no hidden coupling or implicit conversion.

For the bounded example from [#3018](https://github.com/faberlang/faber/issues/3018), the intended #3061 usage is:

```fab
let record<values: tensor<i32, [3, 3]>, valid: tensor<bool, [3, 3]>> observations ← map from Patches at [i, j] let p → i32 {
    return p.samples() ↦ i32 ⊥ 0
}
let signed total ← reduce via sum from Patches at [i, j] let p {
    return observations.values[[i, j]]
}
let signed minimum ← (reduce via min from Patches at [i, j] let p {
    return observations.values[[i, j]]
}) coalesce 0
```

This is a future execution expectation, not a tested program. The `i32` conversion fallback is unreachable for this bounded example's values (4 through 256). The reductions visit only valid positions, read saved cells, and do not invoke `p.samples()` again. Grouping by a positional coordinate uses the original space's buckets and existing empty-bucket behavior. The bound positions suffice for these tensor accesses; no point-to-position call is needed inside the loop.

Space lookup and tensor positions are separate. `Patches[k]` is the kth **compact member ordinal**, with the rightmost axis varying fastest; `Patches.indices(p)` gives point `p`'s original position. For the example below, `Patches[4]` is `(edge = 4, channels = 4)` at `[1, 2]`, not `[1, 1]`. The latter is a hole. An invalid ordinal or an empty space cannot manufacture a point. Use the returned position to index either ordinary tensor when starting from a point; do not interpret a compact ordinal as a position.

## Verification oracle

Use the domain from #3018: `edge = [2, 4, 8]`, `channels = [1, 3, 4]`, with `(4, 3)` excluded. Map `p.samples()` (`edge * edge * channels`) to `i32`. The base shape is `[3, 3]`, capacity 9 and cardinality 8. Each table entry is `(values, valid)`; rows and columns follow axis order.

| `edge` position / `channels` position | 0 | 1 | 2 |
| --- | --- | --- | --- |
| 0 | `4`, true | `12`, true | `16`, true |
| 1 | `16`, true | `0`, false | `64`, true |
| 2 | `64`, true | `192`, true | `256`, true |

Valid values in compact member order are `[4, 12, 16, 16, 64, 64, 192, 256]`. Sum is **624**, minimum is **4**, and row sums are **32, 80, 512**, matching direct reductions. An additional zero-valued member demonstrates `(0, true)` versus `(0, false)`.

For `Patches ∖ Patches`, the base shape remains `[3, 3]`; all nine value cells are zero, all nine mask cells are `false`, and the body runs zero times. Reducing by traversing the empty space uses each operator's existing empty behavior: sum has its zero identity and minimum yields the ordinary empty optional result. A zero-length axis is different: its shape contains zero, both tensors have zero cells, and no position is in bounds.

Implementation verification must include an expression that would fault at excluded `(4, 3)`, instrumentation proving eight body evaluations and no extra evaluations during two saved-value reductions, and all eight ordinal-to-position round trips. Compare grouping and an empty result against explicit enumeration. Include negative cases for an incompatible result annotation, a tensor element without supported storage or default, out-of-bounds access, and treating a compact ordinal as a positional tuple. Verify existing field-map identity and rejection cases separately. These are expected tests, not executed evidence.

## Evidence for existing building blocks

A focused host test with the current compiler constructed `tensor<i32, [2, 2]> {}`, `tensor<f32, [2, 2]> {}` and `tensor<u8, [2, 2]> {}`; it read zero from each and wrote/read a one in the `u8` tensor. Another host test created a `tensor<bool, [2, 2]>` by comparing an initialized zero `u8` tensor with zero, read `false`, then wrote and read `true`. Direct `tensor<bool, [2, 2]> {}` initialization was rejected by the checker, so the bool evidence does not establish that constructor. The current parser accepts the map head with `at [i, j]`, a value binder and an output annotation, while a record source is rejected with `E1844` because field-map coordinates are unsupported. None of these checks executes a space map or the proposed chained reduction.
