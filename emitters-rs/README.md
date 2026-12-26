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
| `metal/` | `faber-emit-metal` | `+++ sexp kir` (Apple Metal MSL) |
| `python/` | `faber-emit-python` | `+++ sexp hir` |
| `rust/` | `faber-emit-rust` | `+++ sexp hir` (+ embedded `runtime/rust`) |
| `swift/` | `faber-emit-swift` | `+++ sexp hir` |
| `ts/` | `faber-emit-ts` | `+++ sexp hir` |

## Building and staging locally

```sh
./scripta/build-emitters              # builds debug emitters into target/emitters/
./scripta/build-emitters --release    # builds release emitters into target/emitters/
./scripta/build-emitters rust metal   # builds a subset
```

The full bundle links these emitters in-process. For isolated testing with staged binaries, run `FABER_BARE_PLUGIN_DIR="$PWD/target/emitters" target/debug/faber-bare targets`. Bare ignores installed first-party plugins unless a directory is explicitly selected.
