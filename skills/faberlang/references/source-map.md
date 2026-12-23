# Source Map

Where to look next in this repository. Layout moves; verify a path with `ls`
or `rg` before relying on it.

## Top level

| Path | Contents |
| ---- | -------- |
| `crates/` | the Rust workspace (compiler, runner, CLI, support crates) |
| `native/norma/` | the Norma standard library: `src/`, `exempla/`, `locale/`, `faber.toml`, `cista.toml` (proof packages live in `corpus/norma/`) |
| `locale/` | language reader packs, one directory per locale, each with `pack.toml` |
| `grammar/` | `sources/` (the editable grammar sources and generated `grammar.jsonl`) plus matrices |
| `corpus/` | the corpus tree: `reference/` (language exempla), `behavior/`, `device/`, `norma/`, `product/`, etc. — see `corpus/README.md` |
| `corpus/reference/` | single-file language exempla with `+++ text stdout` goldens |
| `corpus/product/` | package fixtures with `faber.toml` |
| `runtime/` | host/target runtimes: `runtime/clif/`, `runtime/rust/`, `runtime/faults.fab` |
| `skills/` | the `faber`, `faberlang`, `parallel`, and embedded `release/` skills |

## Authoritative sources

| Surface | Path |
| ------- | ---- |
| Grammar source | `grammar/sources/{source.fg,sidecar.en.toml,prose.en.md}` |
| Grammar (generated, do not hand-edit) | `grammar/sources/grammar.jsonl` (Markdown `EBNF*.md` renders are on-demand via `scripta/grammar-pipeline.py --render`) |
| Language exempla | `corpus/reference/` (`explains = [...]` frontmatter owns `faber explain` terms) |
| Package fixtures | `corpus/product/` |
| Diagnostic registry & catalog | `crates/radix-diagnostics/src/registry.rs`, `crates/radix-semantic/src/catalog*.rs` |
| Diagnostic text | `locale/<id>/pack.toml`, `[diagnostics.<CODE>]` |
| CLI | `crates/faber/src/` (`cli/mod.rs`, `commands/`, `package/`) |
| Verifier command | `crates/faber/src/commands/corpus.rs` and `commands/corpus/` |
| Norma | `native/norma/src/` |

## Compiler first stops

| Concern | First stop |
| ------- | ---------- |
| driver and pipeline | `crates/radix-module/src/lib.rs`, `crates/radix-module/src/driver/` |
| lexer, keywords | `crates/radix-lexer/src/` |
| parser | `crates/radix-parser/src/` |
| syntax tree | `crates/radix-syntax/src/` |
| diagnostics transport | `crates/radix-diagnostics/src/` |
| semantic passes, typecheck | `crates/radix-semantic/src/passes/` |
| AST to HIR lowering | `crates/radix-semantic/src/lower/` |
| reader locale, CLI IR, file interfaces | `crates/radix-semantic/src/{locale,cli,file_interface}.rs` |
| type model | `crates/radix-types/src/` |
| intrinsics | `crates/radix-intrinsics/src/` |
| HIR | `crates/radix-hir/src/` |
| MIR lowering | `crates/radix-mir-lower/src/` |
| MIR model and validation | `crates/radix-mir/src/` |
| FMIR / FHIR images | `crates/radix-mir-fmir/src/`, `crates/radix-hir-fhir/src/` |
| HIR source naming and generated-code readability | `skills/faberlang/references/hir-source-naming.md`, then the owning `crates/radix-hir-*` emitter |
| Faber source emitter | `crates/radix-hir-faber/src/`, entry `radix-module/src/driver/faber_format/compile.rs`; trivia: `trivia.rs` (`TriviaIndex`, comment runs plus the blank-line-before fact, written by `write_stmts`) |
| External HIR/MIR emitters | `rust`, `ts`, `go`, `swift`, `python`, `c`, `wasm` are external `faber-emit-*` plugins |
| IDE / LSP / MCP | `crates/radix-ide/src/`, `crates/radix-lsp/src/`, `crates/radix-mcp/src/` |
| Cranelift backend | `crates/radix-mir-clif/src/`, CPU KIR printer `crates/radix-kir-clif/src/`, runtime `runtime/clif/src/` |
| package analysis | `crates/radix-program/src/` |
| proba (`faber test`) | `crates/proba/src/` |

Target names and per-target support are live facts: run `faber targets`.

## Package and CLI

| Concern | Path |
| ------- | ---- |
| subcommand definitions and flags | `crates/faber/src/cli/mod.rs` |
| command implementations | `crates/faber/src/commands/` |
| package build, check, run | `crates/faber/src/package/` |
| explain and the embedded reference | `crates/faber/src/explain.rs`, `reference.rs`, `crates/faber/build.rs` |
| embedded reader packs and locale selection | `crates/faber/build.rs`, `crates/faber/src/package/locale.rs` |
| library home resolution | `crates/faber/src/library.rs` |

## Lookup strategy

Syntax question: `grammar/sources/source.fg`, then the matching `corpus/` exemplar, then
the live parser.

"How is this written in Faber": the relevant exemplar, adjacent exempla for
style, then `grammar/sources/source.fg` for legality. Or run `faber explain <term>`.

Compiler-owned collection methods: `crates/radix-intrinsics/src/`, then
`corpus/reference/` and `corpus/behavior/`.

A diagnostic: search the flat `[EWI]nnnn` code (or its `DiagnosticId` variant) across
`crates/radix-diagnostics/src/registry.rs`, `crates/radix-semantic/src`, and `locale/en/pack.toml`.

## Grep hints

```sh
rg -n "\b(fn|class|union|match|switch)\b" corpus
rg -n '^explains = ' corpus
rg -n "parse_match_stmt|parse_switch_stmt|parse_func|parse_class" crates
```
