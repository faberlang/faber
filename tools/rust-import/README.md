# Rust source importer

Experimental one-way translation of selected Rust source into editable English Faber. The two supported modules are [engine.rs](../../crates/radix-device-cpu/src/engine.rs) and [overlap.rs](../../crates/radix-device-cpu/src/overlap.rs). The tool reads them directly from this checkout.

## Run

Use `fsh` and `faber` on `PATH`, the normal Faber Rust build prerequisites, and `rustup` with the pinned nightly for rustc's private API. Install that toolchain once if needed:

```sh
rustup toolchain install nightly-2026-11-25 --profile minimal --component rustc-dev --component llvm-tools-preview
```

If the pinned toolchain or `rustc-dev` component is missing, `./tools/rust-import/translate` fails loudly with the exact install command above.

From the Faber repository root, run one of the following via [the `fsh` entry script](translate) (or `faber run tools/rust-import -- <selection>`):

```sh
./tools/rust-import/translate engine
./tools/rust-import/translate overlap
./tools/rust-import/translate all
```

The first run builds the exporter, the compiler-side reader and the local Faber CLI. Subsequent runs reuse Cargo artifacts. No external emitter plugin is required. The nightly exporter has a separate workspace and lockfile. The CLI and reader use the repository toolchain.

The default output is `target/rust-import/out/`. Set `--out-dir PATH` to change it. Treat that directory as generated output. Each successful run replaces the selected files. Copy any Faber source you want to maintain elsewhere before rerunning. `--cpu-dir PATH` selects a corresponding trusted crate checkout with a locked Cargo workspace and the same module and dependency layout.

| Selection | Output |
| --- | --- |
| `engine` | Engine functions, state, registry, and checked buffer operations |
| `overlap` | Cross-chunk overlap detection with the write record it uses |
| `all` | Both standalone modules, each with its own declarations |
| `partition`, `context`, `registry` | Progressively larger subsets of the engine |

## Pipeline

1. [The exporter](extract/src/main.rs) captures the written Rust syntax and separately runs rustc analysis on the crate to recover types and resolved operations. The driver obtains dependency metadata from Cargo.
2. [Structural rules](src/lower.fab) translate the supported collection and control-flow patterns using [shared AST helpers](src/ast.fab). [Arithmetic](src/engine_import.fab), [state and callbacks](src/context_import.fab), and [buffer access](src/access.fab) extend that subset, coordinated by [the CLI parser](src/cli.fab) and [the pure-Faber driver](src/driver.fab) (launched via [the package entry](src/main.fab) or [translate](translate)).
3. [The reader](../../crates/radix-module/examples/rust_import.rs) is a Cargo example owned by radix-module. It constructs syntax nodes and analyzes them through the compiler driver. The Faber emitter runs in a separate process using the serialized HIR.
4. The driver checks and lowers the emitted source and requires stable re-emission after reparsing. Inspect the `.check` diagnostics, `.tree.json` translation, `.ast.json` syntax, `.calls.json` resolved-call evidence and `.hir` artifact alongside each `.fab`.

## Limits

The rules depend on the encountered Rust patterns and the 64-bit target. This is a trusted development tool for these source modules. It does not import arbitrary Cargo projects or preserve all attributes, visibility, borrowing, or source locations. The compact AST reader assumes well-formed internal data and uses synthetic spans. Review the generated code and test its behavior before adoption.

The engine output omits `DirectPtr::at` and `LaunchContext::direct_target`. The direct binding retains range metadata only. Callback and state mappings omit Rust thread-safety and raw-pointer contracts. The generated modules are independent previews and cannot simply be concatenated. Compiler acceptance alone does not establish behavioral equivalence.

## Checks and smoke test

Run the unit tests in the package and the end-to-end smoke check from the repository root:

```sh
faber test tools/rust-import
fsh tools/rust-import/tests/smoke.fab
```

The smoke script launches `./tools/rust-import/translate` from a fresh temporary working directory and checks both complete module selections (`all`) and the `partition` subset.
