# Rust emitters (`emitters-rs/`)

In-tree Rust emitter libraries (`faber-emit-<target>`) for the Faber compiler, living beside the pure-Faber emitters in [`../emitters/`](../emitters/).

Each `<target>/` directory is a library-only crate (no `[[bin]]` target or `src/main.rs`) exporting `pub static PLUGIN: in_process::Emitter` over the versioned `+++ sexp hir` or `+++ sexp kir` contract, keeping a strict IR-only dependency boundary (no parser, semantic frontend, or device runtime in `[dependencies]`).

## Layout

| Directory | Crate | IR Tier |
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

## Building and testing

All nine crates are linked in-process via `faber_bundle::register()` in [`../crates/faber-bundle/src/lib.rs`](../crates/faber-bundle/src/lib.rs):

- `faber-full` (`crates/faber-bundle`, feature `all-emitters`) registers every Rust emitter (`all-rs-emitters`) and generated Faber emitter (`all-fab-emitters`).
- `faber-thin` (`crates/faber-bundle`, feature `emit-rust`) links `faber-emit-rust` (plus `faber-emit-metal` when `emit-metal` is enabled) for Stage-1 code generation.

Use the bundled CLI directly rather than standalone `faber-emit-*` binaries:

```sh
faber emit --target <target> path/to/file.fab
faber build --target <target> path/to/file.fab -o ./out
```

Run targeted crate checks and tests with Cargo:

```sh
cargo check --locked -p faber-emit-<target> --all-targets
cargo test --locked -p faber-emit-<target> <test_filter>
```

The external emitter plugin protocol and discovery mechanism remain available for third-party plugins and the pure-Faber emitters under [`../emitters/`](../emitters/).
