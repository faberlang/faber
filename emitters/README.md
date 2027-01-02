# Public Faber emitters

Official pure-Faber external emitter plugins (`faber-emit-<target>`) for the [Faber](https://github.com/faberlang/faber) compiler.

Each top-level `<target>/` directory is a standalone pure-Faber package that consumes versioned `+++ sexp hir`, `+++ sexp mir`, `+++ sexp air`, or `+++ sexp lir` documents using `norma:sexp` — zero Rust crates, instant iteration via `fsh`, and native compilation via `faber build --target clif`.

## Layout

Each workspace member lives at top-level `<target>/` with its own `faber.toml`:

| Directory | Binary | IR Tier | Status |
| --- | --- | --- | --- |
| `odin/` | `faber-emit-odin` | `+++ sexp hir` | Implemented |
| [`blood/`](blood/) | `faber-emit-blood` | `+++ sexp hir` | Preview, scalar subset |
| `basic/` | `faber-emit-basic` | `+++ sexp hir` + `+++ sexp mir` | Implemented |
| `evm/` | `faber-emit-evm` | `+++ sexp hir` + `+++ sexp mir` | Implemented |
| `cobol/` | `faber-emit-cobol` | `+++ sexp hir` | Implemented |
| `pascal/` | `faber-emit-pascal` | `+++ sexp hir` | Implemented |
| `fortran/` | `faber-emit-fortran` | `+++ sexp hir` | Implemented |
| `haskell/` | `faber-emit-haskell` | `+++ sexp hir` | Implemented |
| `wgsl/` | `faber-emit-wgsl` | `+++ sexp hir` (default) + opt-in `+++ sexp kir` (`--input-tier kir`) | Implemented |
| `wasm/` | `faber-emit-wasm` | `+++ sexp hir` (`.wasm` + JS host) | Implemented |
| [`stablehlo/`](stablehlo/) | `faber-emit-stablehlo` | `+++ sexp air` | Preview, emit only |
| [`python/`](python/) | `faber-emit-python` | `+++ sexp hir` | Preview, scalar subset |
| [`sexp/`](sexp/) | `faber-emit-sexp` | `+++ sexp hir` + `+++ sexp mir` | Racket validation subset |
| [`isa/`](isa/) | `faber-emit-isa` | `+++ sexp lir` | Native objects; also the source of the [bundled provider](../emitters-gen/isa/README.md) |
| [`metal/`](metal/) | `faber-emit-metal` | `+++ sexp kir` | Implemented |
| [`llvm/`](llvm/) | `faber-emit-llvm` | `+++ sexp lir` | Implemented, opt-in (`.ll`, `.bc`/ThinLTO, `.o`, `.s`; LLVM 18+) |

## Building and testing

Run from the repository root with the matching compiler on PATH.

```sh
faber build --target clif --out-dir target/plugins emitters/wasm
target/plugins/faber-emit-wasm capabilities
FABER_EMIT_WASM_BIN="$PWD/target/plugins/faber-emit-wasm" python3 emitters/wasm/tests/verify.py
```

Each directory owns its source, fixtures, optional target runtime and an
`edge-probe.json` smoke case. Register every public package in
[`faber.toml`](faber.toml). A fresh compiler build needs no emitter.
Keep source imports inside the package or use Norma. Preserve the external
plugin handshake and test every requested tier against the same compiler
revision. An external provider for the same target may be installed independently.

## Provenance

The initial public package snapshot came from
[faberlang/faber-emit](https://github.com/faberlang/faber-emit/tree/05cb66e1896d3bac42a3622027afee9918ccc377).
Retain the accompanying [MIT](LICENSE-MIT) and [Apache 2.0](LICENSE-APACHE)
licenses. Maintain these packages here alongside the compiler.
