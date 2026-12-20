# Charon Enums Fixture (Issue #665)

Zero-dependency, offline Rust fixture (`charon_enums_fixture`, Apache-2.0 OR
MIT) extracted with pinned Charon `0.1.343` (`--mir elaborated`, `--format json`,
`-C overflow-checks=off`) for pure-Faber general multi-variant enum, recursive
`Box<Self>` ADT, and exhaustive `match` lowering.

## Included Types & Functions

- **Unit-only enum:** `BinOp { Add, Sub, Mul }`
- **Recursive multi-variant enum:**
  - `Zero` (unit variant)
  - `Lit(i64)` (single-field tuple variant)
  - `Neg(Box<Expr>)` (recursive `Box<Self>` tuple variant)
  - `Bin { op: BinOp, lhs: Box<Expr>, rhs: Box<Expr> }` (named struct variant
    with nested enum and recursive `Box<Self>` fields)
- **Functions:**
  - `op_precedence(op: BinOp) -> i32` (or-pattern `BinOp::Add | BinOp::Sub` with
    empty fallthrough branch)
  - `eval_expr(e: &Expr) -> i64` (multi-arm exhaustive `match`, `BoxDerefTransmute`
    chains, recursive calls, nested `match op`, struct-variant payload reads)

## Regeneration

Run from the repository root:

```sh
fsh fixtures/charon/src/extract.fab \
  --crate-dir fixtures/charon/enums \
  --out-llbc fixtures/charon/enums/enums.llbc.json \
  --out-record fixtures/charon/enums/provenance.json \
  --root charon_enums_fixture::op_precedence \
  --root charon_enums_fixture::eval_expr \
  --overflow-checks off \
  --mir elaborated \
  --notice-origin "First-party synthetic fixture in faberlang/faber (fixtures/charon/enums); Apache-2.0 OR MIT"
```
