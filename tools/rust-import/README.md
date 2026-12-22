# Rust source importer

Experimental one-way translation of selected Rust source into editable English Faber. The two supported modules are [engine.rs](../../crates/radix-device-cpu/src/engine.rs) and [overlap.rs](../../crates/radix-device-cpu/src/overlap.rs). The tool reads them directly from this checkout.

## Run

Use Python 3.10 or newer, the normal Faber Rust build prerequisites, and rustup with the pinned nightly for rustc's private API. Install that toolchain once if needed.

```sh
rustup toolchain install nightly-2026-11-25 --profile minimal --component rustc-dev --component llvm-tools-preview
```

From the Faber repository root, run one of the following.

```sh
./tools/rust-import/translate engine
./tools/rust-import/translate overlap
./tools/rust-import/translate all
```

The first run builds the exporter, the compiler-side reader and the local Faber CLI. Subsequent runs reuse Cargo artifacts. No installed Faber binary or emitter plugin is required. The nightly exporter has a separate workspace and lockfile. The CLI and reader use the repository toolchain.

The default output is `target/rust-import/out/`. Set `--out-dir PATH` to change it. Treat that directory as generated output. Each successful run replaces the selected files. Copy any Faber source you want to maintain elsewhere before rerunning. `--cpu-dir PATH` selects a corresponding trusted crate checkout with a locked Cargo workspace and the same module and dependency layout.

| Selection | Output |
| --- | --- |
| `engine` | Engine functions, state, registry, and checked buffer operations |
| `overlap` | Cross-chunk overlap detection with the write record it uses |
| `all` | Both standalone modules, each with its own declarations |
| `partition`, `context`, `registry` | Progressively larger subsets of the engine |

## Pipeline

1. [The exporter](extract/src/main.rs) captures the written Rust syntax and separately runs rustc analysis on the crate to recover types and resolved operations. The driver obtains dependency metadata from Cargo.
2. [Structural rules](src/lower.py) translate the supported collection and control-flow patterns. [Arithmetic](src/engine_import.py), [state and callbacks](src/context_import.py), and [buffer access](src/access.py) extend that subset.
3. [The reader](../../crates/radix-module/examples/rust_import.rs) is a Cargo example owned by radix-module. It constructs syntax nodes and analyzes them through the compiler driver. The Faber emitter runs in a separate process using the serialized HIR.
4. The launcher checks and lowers the emitted source and requires stable re-emission after reparsing. Inspect the `.check` diagnostics, `.tree.json` translation, `.ast.json` syntax, `.calls.json` resolved-call evidence and `.hir` artifact alongside each `.fab`.

## Limits

The rules depend on the encountered Rust patterns and the 64-bit target. This is a trusted development tool for these source modules. It does not import arbitrary Cargo projects or preserve all attributes, visibility, borrowing, or source locations. The compact AST reader assumes well-formed internal data and uses synthetic spans. Review the generated code and test its behavior before adoption.

The engine output omits `DirectPtr::at` and `LaunchContext::direct_target`. The direct binding retains range metadata only. Callback and state mappings omit Rust thread-safety and raw-pointer contracts. The generated modules are independent previews and cannot simply be concatenated. Compiler acceptance alone does not establish behavioral equivalence.

## Smoke check

Run `python3 tools/rust-import/test_import.py` from the repository root. It launches the importer from a separate working directory and checks both complete module selections and the partition subset.
