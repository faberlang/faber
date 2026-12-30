# `faber-emit-fortran`

Pure-Faber external emitter plugin targeting Modern Fortran (`.f90`, `iso_fortran_env`) over canonical `+++ sexp hir`. Capability metadata and header admission derive the active HIR schema identity and shape hash from `norma:hir/envelope` (currently schema `173`). Stale schemas, mismatched shapes, and unsupported constructs (including spaces and targeted jumps) are refused with a structured JSON diagnostic.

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
