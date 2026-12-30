# faber-emit-cobol

External `faber` emitter plugin that compiles analyzed Faber HIR (`+++ sexp hir`, validated through `norma:hir/envelope`, currently schema 175) into GnuCOBOL free-format source (`.cob`).

The plugin consumes the current console sink form (`sink-into`) and refuses
other HIR schemas before lowering. Range walks honor the HIR countdown flag,
positive entry-time steps, ascending inverted emptiness, and reverse endpoint
semantics.

## Supported subset

- Top-level `fn` declarations lowered to COBOL `FUNCTION-ID` units (with automatic `REPOSITORY` declarations, recursion, and mutual recursion) and `main` lowered to `PROGRAM-ID. FABER-MAIN` (supporting `main exit` status codes via `RETURN-CODE`).
- Trapping fixed-width integers (`int`, `i8`..`i64`, `u8`..`u64`) with store-time exact range checks (`ON SIZE ERROR` + `FABER-TRAP`), `wrapping<W>` (8/16/32-bit ring reduction), `saturating<W>` clamping, and inferred 128-bit exact integer intermediates via the embedded `FABER-WIDE` subprogram.
- `d64` fixed-point decimal arithmetic (`PIC S9(11)V9(8)` with half-even rounding at store and trimmed shortest-form display).
- Booleans, short-circuit `and`/`or` (including hoisted right-hand operands), `assert`, `if`/`else`, ternary expressions, `while`, `for range` (constant, dynamic, implied-zero, stepped, and 128-bit exact ranges, plus `while`/`until`/`if` head guards), `for` lockstep range iteration, and closed range reductions (`sum`, `product`, `count`, `all`, `any`, `max`, `min`, `first`, including optional extrema and lockstep reductions).
- Optional trapping integers (`T ∪ none`), `coalesce`, and `is none` / `not is none` / `≡ null` checks.
- Payload-free `enum` / `union` declarations with equality, `switch`/`match` (`EVALUATE`), and `Type.Variant` display.
- Plain scalar `class`/`struct` records lowered to COBOL group items with field access, field assignment, `copy` locals, and `copy` parameters (refusing shared-reference aliasing by name).
- `print`/`write`/`warn`/`debug` with literal text, constant text bindings, and `§` / `§N` format templates.
- Named fail-closed JSON refusals (exit code 2) for constructs outside the supported subset.

## Build & verify

```bash
faber check --lower --deny-warnings cobol/src/main.fab
faber build --target clif cobol/src/main.fab
python3 cobol/tests/verify.py
```
