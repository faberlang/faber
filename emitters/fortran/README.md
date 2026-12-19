# `faber-emit-fortran`

Pure-Faber external emitter plugin targeting Modern Fortran (`.f90`, `iso_fortran_env`) over canonical HIR 168 (`+++ sexp hir`). Stale or future HIR headers are refused with a structured schema diagnostic.

## Usage

```bash
faber check --lower --deny-warnings fortran/src/main.fab
faber build --target clif fortran/src/main.fab
python3 fortran/tests/verify.py
```

## Supported Subset

- Scalar types (`int` -> `integer(int64)`, `i8`/`i16`/`i32`/`i64`, `f32`/`f64`, `bool` -> `logical`, `string` -> `character(len=256)`)
- Module constants (`parameter`), derived types (`type :: ...`), `recursive function` and `recursive subroutine`
- Arithmetic, integer division, modulo, comparisons, logical and bitwise operators
- Control flow: `if` / `elif` / `else`, `while`, `for range` (exclusive `‥`, inclusive `…`, ascending/descending), `for exclusive`, `break`, `continue`, `return`
- `print` output via `write(*, ...)`
- Fail-closed structured JSON refusals on stderr (exit code `2`) for unsupported types and constructs
