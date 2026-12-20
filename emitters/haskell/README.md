# `faber-emit-haskell`

Pure-Faber external emitter plugin for [Faber](https://github.com/faberlang/faber) that consumes canonical `+++ sexp hir` (schema `169`) and emits standards-compliant Haskell 2010 (`.hs`) source code.

## Building

```bash
faber check --lower --deny-warnings haskell/src/main.fab
faber build --target clif haskell/src/main.fab -o build-haskell
```

Place `faber-emit-haskell` on `PATH` and verify discovery:

```bash
faber targets | grep haskell
faber emit --target haskell path/to/program.fab
```

## Testing

```bash
python3 haskell/tests/verify.py
```

When `ghc` is installed on `PATH`, `verify.py` compiles each emitted `.hs` fixture with `ghc` and verifies exact stdout parity against `faber run`. Unsupported constructs fail closed with a structured JSON refusal on stderr and exit code `2`.
