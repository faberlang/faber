# Rust emitters (`emitters-rs/`)

In-tree Rust emitter plugins (`faber-emit-<target>`) for the Faber compiler, living beside the pure-Faber emitters in [`../emitters/`](../emitters/).

Each `<target>/` directory builds a standalone `faber-emit-<target>` plugin over the versioned `+++ sexp hir`, `+++ sexp kir`, or `+++ sexp lir` contract, keeping a strict IR-only dependency boundary (no parser, semantic frontend, or device runtime in `[dependencies]`).

## Layout

| Directory | Binary | IR Tier |
| --- | --- | --- |
| `amd/` | `faber-emit-amd` | `+++ sexp kir` (LLVM IR + direct gfx942 HSACO) |
| `c/` | `faber-emit-c` | `+++ sexp hir` |
| `cuda/` | `faber-emit-cuda` | `+++ sexp kir` (NVIDIA PTX) |
| `go/` | `faber-emit-go` | `+++ sexp hir` |
| `isa/` | `faber-emit-isa` | `+++ sexp lir` (direct AArch64 / x86-64 native objects) |
| `metal/` | `faber-emit-metal` | `+++ sexp kir` (Apple Metal MSL) |
| `python/` | `faber-emit-python` | `+++ sexp hir` |
| `rust/` | `faber-emit-rust` | `+++ sexp hir` (+ embedded `runtime/rust`) |
| `swift/` | `faber-emit-swift` | `+++ sexp hir` |
| `ts/` | `faber-emit-ts` | `+++ sexp hir` |

## Building and staging locally

```sh
./scripta/build-emitters              # builds all 10 debug emitters into target/emitters/
./scripta/build-emitters --release    # builds release emitters into target/emitters/
./scripta/build-emitters rust metal   # builds a subset
```

`faber` discovers `<exe_dir>/../emitters/` automatically, so staging into `target/emitters/` makes `target/debug/faber` and `target/release/faber` pick up all in-tree emitters without extra `PATH` or `~/.faber/emitters` configuration. Shipping archives built by `scripta/locked-release-build` bundle `bin/faber` alongside `emitters/faber-emit-*`.
