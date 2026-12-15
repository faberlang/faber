# `faber-emit-pascal`

Standalone pure-Faber external emitter plugin targeting Free Pascal 3.2 (`{$mode objfpc}{$H+}`) over canonical `+++ sexp hir`.

## Supported Subset

- **Scalars & exact intermediates:** `int` (`i64`), `i8`/`i16`/`i32`/`u8`/`u16`/`u32` (exact `Int64` arithmetic with store-boundary `FaberFit` checks), inferred 128-bit exact signed intermediates (`FaberWide` base-$10^9$ arithmetic), `float` (`f64`), `f32` (`Single` with exact integer-to-single and single-precision rounding helpers), `bool`, and UTF-8 `string` (including code-point `.length()`).
- **Named types:** payload-free `enum` declarations, plain-field `class` records (with COM interface reference identity and memoized graph-copy helpers when mutable records are nested or optional), and tagged optionals (`T ∪ none`, `null`, `is none`, `coalesce`).
- **Control flow & iteration:** `if`/`elif`/`else`, `guard`, `switch`/`match` (ordinals, enums, and text), `while`/`for ∞`/`repeat..until`, counted and dynamic direction-aware `for range` loops, range products, literal and dynamic lockstep walks (with equal-length checks and `while`/`until`/`if` head guards), and scalar range reductions (`sum`, `product`, `count`, `all`, `any`, `max`, `min`, `first`).
- **Evaluation order & refusals:** conservative call-graph effect analysis rejects expressions whose operand evaluation order would be observable under Free Pascal's unspecified operand/argument order. Everything outside the subset fails closed with structured JSON refusals (`exit 2`).

## Building & Verifying

```bash
# Type-check with zero warnings
faber check --lower --deny-warnings pascal/src/main.fab

# Build native plugin binary
faber build --target clif pascal/src/main.fab -o /tmp/faber-emit-pascal

# Run full differential Free Pascal (`fpc`) & refusal verification suite
python3 pascal/tests/verify.py
```
