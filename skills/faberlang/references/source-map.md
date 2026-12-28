# Source Map

Where to look next in this repository. Layout moves; verify a path with `ls`
or `rg` before relying on it.

## Top level

| Path | Contents |
| ---- | -------- |
| `crates/` | 58 core Rust compiler, IR, device/cluster runtime, CLI, IDE/LSP/MCP, bootstrap, and hygiene crates |
| `runtime/` | host runtimes: `runtime/clif/` (`faber-host-clif`), `runtime/rt-v1-core/` (`faber-rt-v1-core`), `runtime/faults.fab` |
| `emitters/` | 20 pure-Faber external emitter packages registered in `emitters/faber.toml` (`isa`, `llvm`, `wasm`, `wasm32`, `metal`, `cuda`, `wgsl`, `stablehlo`, `aarch64`, `x86_64`, `python`, `blood`, `odin`, `basic`, `evm`, `cobol`, `pascal`, `fortran`, `haskell`, `sexp`) |
| `emitters-rs/` | 9 in-tree Rust emitter plugins (`amd`, `c`, `cuda`, `go`, `metal`, `python`, `rust`, `swift`, `ts`) + 5 AMD subcrates + `emitters-rs/rust/runtime/rust/` (`faber-rt-rust`) |
| `emitters-gen/` | 5 Stage-2 generated Rust emitter libraries (`fortran`, `haskell`, `isa`, `wasm`, `wgsl`) linked into `faber-bundle` |
| `native/` | pure-Faber in-tree libraries: `native/norma/` (Norma stdlib) and `native/radix-target/` (Stage-0 target/leaf policy source for `crates/radix-target-fab`) |
| `tools/` | 5 pure-Faber tool packages: `charon-extract`, `charon-import`, `charon-diff`, `rust-import`, `backend-bench` |
| `bootstrap.toml` | Stage-0 compiler release pin and per-host SHA-256 checksums for `scripta/generate-native` |
| `docs/design/` | frozen wire specs (`ir-format-2-spec.md`, `bfab-v1-spec.md`, `lir-wire-v1.md`), numeric/memory/cache/LLVM design reports |
| `locale/` | 14 sealed reader packs (`locale/registry.toml`, `locale/<id>/pack.toml`) |
| `grammar/` | `grammar/sources/` (editable grammar sources and generated `grammar.jsonl`) plus rendered compatibility matrices |
| `corpus/` | verification suites: `reference/` (single-file exempla), `product/` (packages), `behavior/`, `device/`, `norma/`, etc. — see `corpus/README.md` |
| `scripta/` | zero-compile CI checks, emitter/bootstrap generators, corpus/perf/hotspot helpers |
| `skills/` | `faber/`, `faberlang/`, `parallel/`, and embedded user-facing `release/` skills |

## Authoritative sources

| Surface | Path |
| ------- | ---- |
| Grammar source | `grammar/sources/{source.fg,sidecar.en.toml,prose.en.md}` |
| Grammar (generated, never hand-edit) | `grammar/sources/grammar.jsonl` (Markdown `EBNF*.md` renders via `scripta/grammar-pipeline.py --render`) |
| Language exempla & `faber explain` | `corpus/reference/` (`explains = [...]` and `embed = true` frontmatter) |
| Package fixtures | `corpus/product/` |
| Diagnostic registry & catalog | `crates/radix-diagnostics/src/registry.rs`, `crates/radix-semantic/src/catalog*.rs` |
| Diagnostic text | `locale/<id>/pack.toml`, `[diagnostics.<CODE>]` |
| CLI & subcommands | `crates/faber/src/cli/mod.rs`, `crates/faber/src/cli_surface.rs`, `crates/faber/src/commands/` |
| Verifier command | `crates/faber/src/commands/corpus.rs` and `crates/faber/src/commands/corpus/` |
| Norma standard library | `native/norma/src/` (125 `.fab` files across 36 namespaces), `native/norma/locale/` |

## Compiler & IR first stops

| Concern | First stop |
| ------- | ---------- |
| driver and phase orchestration | `crates/radix-module/src/lib.rs`, `crates/radix-module/src/driver/` |
| lexer, keywords | `crates/radix-lexer/src/` |
| parser & Entry Translation Wall | `crates/radix-parser/src/` |
| syntax tree (AST) | `crates/radix-syntax/src/` |
| diagnostics transport & registry | `crates/radix-diagnostics/src/` |
| semantic passes & registry | `crates/radix-semantic/src/passes/mod.rs` |
| typecheck & `flow_range` narrowing | `crates/radix-semantic/src/passes/typecheck/`, `passes/typecheck/flow_range.rs` |
| AST to HIR lowering | `crates/radix-semantic/src/lower/` |
| reader locale, CLI IR, file interfaces | `crates/radix-semantic/src/{locale,cli,file_interface}.rs` |
| type model | `crates/radix-types/src/` |
| compiler-owned intrinsics | `crates/radix-intrinsics/src/` |
| HIR & FHIR wire codec | `crates/radix-hir/src/`, `crates/radix-hir-fhir/src/` |
| S-expression & BFAB v1 wire codec | `crates/radix-sexp/src/`, `docs/design/bfab-v1-spec.md`, `docs/design/ir-format-2-spec.md` |
| AIR (reverse-mode AD & oracles) | `crates/radix-air/src/`, `crates/radix-air-nodes/src/`, `crates/radix-air-bridge/src/`, `crates/radix-air-oracle/src/` |
| MIR model, validation, lowering, FMIR | `crates/radix-mir/src/`, `crates/radix-mir-lower/src/`, `crates/radix-mir-values/src/`, `crates/radix-mir-fmir/src/` |
| LIR model, `proven_range` lowering, oracle | `crates/radix-lir/src/`, `crates/radix-lir-lower/src/proven_range.rs`, `crates/radix-lir-oracle/src/` |
| KIR model, lowering, math, oracle | `crates/radix-kir/src/`, `crates/radix-kir-lower/src/`, `crates/radix-kir-math/src/`, `crates/radix-kir-oracle/src/` |
| Cranelift host & CPU KIR backend | `crates/radix-mir-clif/src/`, `crates/radix-clif-shared/src/`, `crates/radix-kir-clif/src/`, `runtime/clif/src/`, `runtime/rt-v1-core/src/` |
| device, GPU & cluster runtime | `crates/radix-device-{core,cpu,cluster,metal,cuda,amd}/src/`, `crates/faber-device-runtime/src/`, `crates/faber-device-tests/` |
| `norma:isa` & `norma:object` | `native/norma/src/isa.fab`, `native/norma/src/isa/`, `native/norma/src/object/{macho,elf,coff}.fab` |
| Faber source emitter (`format` / `convert`) | `crates/radix-hir-faber/src/`, `crates/radix-hir-faber/src/trivia.rs`, `crates/radix-module/src/driver/faber_format/compile.rs` |
| HIR source naming & in-tree emitters | `skills/faberlang/references/hir-source-naming.md`, `crates/radix-codegen-shared/src/`, `emitters-rs/`, `emitters/`, `emitters-gen/` |
| emitter protocol, in-process API, bundle | `crates/faber-emitter-api/src/`, `crates/faber-emitter-protocol/src/`, `crates/faber-bundle/` |
| Stage-0/1/2 bootstrap & native `.fab` crates | `bootstrap.toml`, `native/radix-target/`, `crates/radix-target-fab/`, `crates/faber-gen-norma/`, `crates/faber-lir-bridge/`, `scripta/generate-native`, `scripta/generate-fab-emitters` |
| package analysis & default-on v2 IR cache | `crates/radix-program/src/`, `crates/radix-program/src/ir_cache/` |
| IDE / LSP / MCP | `crates/radix-ide/src/`, `crates/radix-lsp/src/`, `crates/radix-mcp/src/` |
| proba (`faber test`) | `crates/proba/src/` |
| workspace hygiene & Seam 2 budgets | `crates/radix-hygiene/tests/workspace_budgets.rs`, `crates/radix-hygiene/tests/naming_budgets.toml`, `crates/radix-hygiene/tests/emitter_isolation.rs` |

Target names and per-target support are live facts: run `faber targets`.

## Package and CLI

| Concern | Path |
| ------- | ---- |
| subcommand definitions and flags | `crates/faber/src/cli/mod.rs`, `crates/faber/src/cli_surface.rs` |
| command implementations | `crates/faber/src/commands/` |
| `fsh` (`faber shell`) runner | `crates/faber/src/commands/shell.rs`, `crates/faber/src/commands/shell_interactive.rs` |
| IR cache CLI & dual/standalone IR export | `crates/faber/src/commands/cache.rs`, `crates/faber/src/commands/cache_doctor.rs`, `crates/faber/src/commands/ir_export.rs` |
| package build, check, run | `crates/faber/src/package/` |
| explain, embedded corpus & build script | `crates/faber/src/explain.rs`, `crates/faber/src/reference.rs`, `crates/faber/build.rs`, `crates/faber/build_support/corpus_embed.rs` |
| embedded reader packs & locale selection | `crates/faber/build.rs`, `crates/faber/src/package/locale.rs`, `crates/radix-program/src/source_files.rs` |
| library home resolution | `crates/faber/src/library.rs` |

## Lookup strategy

- **Syntax question:** `grammar/sources/source.fg`, then the matching `corpus/` exemplar, then `crates/radix-parser/src/`.
- **"How is this written in Faber":** `faber explain <term>`, `faber corpus search <words>`, or `corpus/reference/`.
- **Compiler-owned collection methods:** `crates/radix-intrinsics/src/`, then `corpus/reference/` and `corpus/behavior/`.
- **A diagnostic:** search the flat `[EWI]nnnn` code (or `DiagnosticId` variant) across `crates/radix-diagnostics/src/registry.rs`, `crates/radix-semantic/src/`, and `locale/en/pack.toml`.
- **Wire / IR contract:** `docs/design/`, then the owning `crates/radix-{hir-fhir,air,mir,lir,kir}/src/` codec and `native/norma/src/{hir,air,mir,lir,kir}/`.

## Grep hints

```sh
rg -n "\b(fn|class|union|match|switch|kernel)\b" corpus
rg -n '^explains = ' corpus
rg -n "parse_match_stmt|parse_switch_stmt|parse_func|parse_class" crates
rg -n "SCHEMA_VERSION|CANONICAL_FORMAT_VERSION" crates
```
