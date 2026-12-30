# Inspecting space member counts

`faber debug spaces file.fab` checks one source file and reports each declared
space's member count. It does not execute the program or perform unbounded
traversal. For a constrained space with a small bounding capacity, it can count
members by visiting candidates up to the compiler's bounded predicate-counting
limit. Use `-` for standard input.

A count marked `exact` is a concrete value or factored expression. `symbolic`
marks unresolved size dependencies. Simple size parameters use their source names.
Some other unresolved index expressions appear as table-local `index#` identifiers.
`deferred predicate` means the compiler has not counted the admitted points. A bounding capacity is never presented as a
deferred member count.

`--numeric` asks for an exact integer. Materialization uses the compiler's
131,072-bit budget, with checks before multiplication and exponentiation. If a
concrete expression exceeds the budget, inspection retains the exact expression
and reports that numeric materialization is unavailable. An unresolved symbolic
expression or deferred predicate cannot be materialized. Expression rendering
has a separate 4,096-byte limit. Numeric output is bounded by the bit budget.
This developer inspection is for one source unit. It does not build an import
or package graph.

The example can be run from the repository root.

```sh
faber debug spaces --numeric docs/spaces/counts.fab
```

The source declares a binary codomain, a 1,024-point input domain, a generic
size, a constrained space, and a large product. `Exact` is printed as the
integer 2¹⁰²⁴. `Symbolic` reports the dependency `size(N)`. `Deferred` reports a
deferred predicate. `Factored` retains the exact power with exponent 3 × 10⁵⁸
and reports that it exceeds the numeric budget. An ordinary numeric source
query such as `.length()` has its own compiler diagnostic at the query when the
value cannot be materialized.
