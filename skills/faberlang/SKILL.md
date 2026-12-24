---
name: "faberlang"
description: "Build, test and change the code in the Faber repository: the compiler crates (lexer, parser, semantic, HIR, MIR, runner), the faber CLI and package workflow, Norma, locale packs, grammar sources, and the corpus and corpus suite. Use when changing this repository itself. For writing, checking or reviewing .fab source, use the faber skill instead."
---

# Faberlang (maintainer)

Use this skill when the task is building or changing the software in this
repository. Use the `faber` skill (`skills/faber/`) when the task is writing
Faber source: programs, packages, exempla, translations. When a session does
both, keep the modes explicit: repository changes follow this skill;
language-surface questions follow `faber`.

## Status

Faber 1.x is experimental and unstable. The language changes between minor
releases, there is no compatibility promise, and a breaking change does not
need an alias or a migration path to land. This repository takes no outside
pull requests.

The repository contains the in-tree Faber re-emitter (`radix-hir-faber`)
listed in the crate map below. Rust, TypeScript, Go, Swift, Python, and C
emission live in external plugins (`faber-emit-rust`, `faber-emit-ts`,
`faber-emit-go`, `faber-emit-swift`, `faber-emit-python`, and `faber-emit-c`);
WebAssembly emission and its JS/browser host live in
`emitters/wasm/` (`faber-emit-wasm`), and Apple Metal KIR-to-MSL emission lives
in `emitters/metal/` (`faber-emit-metal`); see Pipeline below.

## First decision

| Task | Skill | Home |
| ---- | ----- | ---- |
| Write, check or translate `.fab` source | `faber` | `corpus/`, `native/norma/` |
| Lexer, parser, syntax tree, diagnostics | here | `crates/radix-lexer`, `radix-parser`, `radix-syntax`, `radix-diagnostics` |
| Semantic analysis, typecheck, HIR lowering | here | `crates/radix-semantic`, `radix-types`, `radix-hir` |
| MIR, Cranelift execution, portable images | here | `crates/radix-mir*` |
| `faber` CLI and package workflow | here | `crates/faber/` |
| Grammar text | here | `grammar/sources/` |
| Norma standard library | here | `native/norma/{src,exempla,locale}/`; proof packages `corpus/norma/` |
| Locale packs | here | `locale/<id>/pack.toml`, `native/norma/locale/` |
| Corpus and corpus suites | here | `corpus/<suite>/` (each with its `corpus.toml`) |

## Build and run

Keep local verification lean — this is a large Rust workspace, and full binary builds + corpus sweeps run post-merge (`build-faber-edge.yml` → `corpus.yml`) rather than on pull-request iterations.

- **Wall-clock discipline (be proactive):** Wall-clock time is the primary currency. Match scope to the ask, engineer tests and scripts for seconds rather than minutes (prefer in-process `+++ faber test`, batched multi-export fixtures, or parallel subprocess fan-out over serial cold CLI loops), and never copy or stack on top of an existing slow pattern just because prior code did it that way. Whenever something that should take seconds takes significantly longer, either fix the bottleneck directly or raise it explicitly as an issue to the managing agent or operator rather than papering over it.
- **Verification hierarchy:** The **corpus (`corpus/reference`, `corpus/product`, `corpus/behavior`) is the authoritative shipping gate** (Tier 2 promotes `faber-danger-zone` → `faber-edge` on green CLIF-JIT corpus). Add new language, compiler, and runtime coverage as corpus cases rather than new Rust unit tests. Keep existing Rust tests in tree (do not mass-delete them), and **when a Rust test breaks, look at migrating what it checks into a corpus test and removing the broken Rust test** — fix a Rust test in place only when it covers a non-corpus surface (CLI flags/commands, LSP, MCP, installer/update, or low-level host/device plumbing).
- **Default local verification:** Format touched Rust files (`rustfmt --edition 2024 <files>`), check only touched crates without linking debug test binaries, and run targeted tests or corpus cases by name:
  ```bash
  cargo check --locked -p <crate> --all-targets
  cargo test --locked -p <crate> <test_filter>
  ```
- **Avoid in normal PR work:** Workspace-wide `cargo build`, `cargo check --all-targets` (without `-p`), `cargo test --workspace`, workspace-wide `cargo clippy`, `cargo doc`, or `--features full-targets`.
- **Running `faber` locally:** Use an up-to-date installed `faber` (`faber update --edge` or `--danger-zone`) when probing unchanged compiler behavior. Rebuild `target/debug/faber` (`cargo build --locked -p faber`) only when your change specifically modifies the compiler/CLI binary and needs a live CLI probe:

```bash
cargo build --locked -p faber             # only when testing a modified CLI/compiler locally
cargo run --locked -p faber -- check <path>
target/debug/faber doctor                 # resolved library home and library availability
target/debug/faber targets                # live per-target capabilities of this build
target/debug/faber skill list             # list skills embedded in the binary
target/debug/faber skill read faber       # print a skill (optional file path follows)
target/debug/faber skill install all --dest .agents/skills  # install without overwriting
```

Pull-request CI (`.github/workflows/ci.yml`) runs fast (10–30s), zero-compile discrete checks on GitHub-hosted runners (`Rust Formatting`, `Grammar & Generated Artifacts`, `Locale Pack Parity & Validity`, `Diagnostic & Fault Registries`, `Explain Coverage`, `Faber Source Layout`, `Corpus Manifests & Oracles`, `Cargo Lockfiles & Crate Boundaries`, `Unwired & Ignored Tests`, etc.). Do not expect PR CI to compile the Rust workspace or run corpus suites.

Bare `cargo build` builds `workspace.default-members` (the Cranelift path closure,
including `crates/faber`, `radix-ide`, `radix-lsp`, `radix-mcp`, `faber-leaf`,
`proba`, and `runtime/clif`). Use `-p faber` to build just the CLI crate.
The `radix` crate is a library only: it has no binary.

`faber debug` carries single-file phase commands (`lex`, `parse`, `hir`, `mir`,
`cli-ir`), alongside `faber emit`, so most probes need only that binary. Use
`fsh -c` / `fsh -e` to run one-liners on the Cranelift JIT. Read diagnostics with
the default expanded `faber check` output or `faber explain <CODE>`;
`--no-diagnostics` selects the compact code-first identity (`error[E####]`).

`faber check --lower <file-or-package>` also lowers what it checked to MIR (the
mid-level intermediate representation the runner executes) and runs the MIR
validator, without running anything. It finds programs that pass semantic
analysis but cannot be lowered. Failures print as located diagnostics
(`error[E####]`), and the run ends with `<path>: checks but does not lower`. A
package with no entry unit, such as a library like Norma, is lowered module by
module.

When searching, remember that in ripgrep `-r` means `--replace`, not
"recursive" (directories are searched recursively by default): `rg -rn PATTERN`
rewrites every match to the letter `n` in the output, so `unwrap_or` looks like
`n_or`. Write `rg -n PATTERN`.

The binary embeds the locale packs, the `faber explain` reference (corpus
exempla whose frontmatter lists `explains`), the runtime support sources,
Norma (`native/norma/src`, `native/norma/locale`, manifests), and the `skills/release/`
tree (the user-facing release skills). After editing any of
those, rebuild `faber` before judging behavior.

## Crate map

All crates live under `crates/` unless noted; the workspace is `Cargo.toml` at
the root, and clippy pedantic is denied workspace-wide.

| Crate | Owns |
| ----- | ---- |
| `radix-lexer` | tokens, keywords, spans-adjacent lexing, interner |
| `radix-syntax` | the parsed syntax tree |
| `radix-parser` | recursive-descent parser and recovery |
| `radix-diagnostics` | diagnostic transport types and source spans |
| `radix-types` | semantic type model, `TypeTable`, `DefId` |
| `radix-intrinsics` | compiler-owned receiver intrinsic catalog |
| `radix-semantic` | collect, resolve, AST to HIR lowering, typecheck, post-typecheck analyses, the diagnostic catalog, reader-locale loading |
| `radix-hir` | HIR nodes and visitors |
| `radix-mir`, `radix-mir-lower` | MIR model and validation; HIR to MIR lowering |
| `radix-hir-fhir` | the portable analyzed-HIR artifact (FHIR) |
| `radix-hir-faber` | the HIR-backed Faber source emitter used by `format` and `convert`. Rust, TypeScript, Go, Swift, Python, and C emission are external plugins (`faber-emit-rust`, `faber-emit-ts`, `faber-emit-go`, `faber-emit-swift`, `faber-emit-python`, and `faber-emit-c`), discovered via `faber emit -t rust|ts|go|swift|python|c`, `faber build -t rust|ts|go|swift|python|c`, and `faber targets` |
| `radix-mir-clif`, `radix-kir-clif`, `runtime/clif` (package `faber-host-clif`) | the Cranelift MIR host backend, the Cranelift KIR CPU printer + lane-chunk ABI, and the runtime a CLIF-compiled program links |
| `radix-device-{core,cpu,cluster,metal,cuda,amd}`, `faber-device-runtime`, `faber-device-tests` | in-tree device runtime facade, CPU/Metal/CUDA/AMD drivers, authenticated worker/cluster protocol, session dispatch, and device integration tests |
| `faber-emitter-protocol` | shared external emitter plugin (`faber-emit-*`) discovery, capability negotiation, schema check, and refusal parsing protocol |
| `radix-target` | compilation-target identity, spelling, feature gating |
| `radix-codegen-shared` | shared text-emit utilities |
| `radix-runtime-contract`, `radix-abi` | the runtime contract and host ABI table |
| `radix-module` | the compiler driver: phase ordering, target dispatch, services; re-exports the leaves |
| `radix-program` | multi-file package analysis and artifact assembly |
| `radix` | thin library facade over `radix-module` and `radix-program` |
| `faber` | the CLI and package workflow (`src/commands/`, `src/package/`) |
| `faber-leaf` | native effect leaves (fs, stdio, process, clock, entropy, tcp, http, websocket) |
| `proba` | proba inventory and Cranelift JIT case execution (`faber test`) |
| `handroll` | std-only, zero-dependency primitives (entropy, sha256, the `Magnus` bignum) |
| `radix-hygiene` | the production-code hygiene budget scanner; each crate's `hygiene.toml` sets its ceilings, enforced by one workspace-wide test |

Crate layout moves. Search the live tree before trusting this table;
`references/source-map.md` lists first stops per concern.

## HIR source binding names

The HIR source emitters use one stable identifier prefix per lexical binding
kind: `p_` for every parameter and `l_` for every local. The prefix is always
present, not just for reserved words, builtins or names that shadow generated
helpers. It keeps bindings distinct from target keywords, builtins and emitter
runtime names, and prefix-plus-original-name is injective. A target may still
sanitize characters or resolve collisions when its identifier rules require
it; name policies for fields, generic type parameters, functions, types and
modules are separate: fields are serialization keys, generic parameters use
their target type-name policy, and functions/types/modules are caller-visible
API.

Swift has two-name parameter declarations: retain the authored external label
and use `label p_name: Type` internally, so callers continue to write
`label:`. Python has no external-label form; hand-written keyword-argument
callers therefore use the emitted `p_name`, while generated calls are
positional. Diagnostics and runtime messages retain the original Faber name.

Use the per-target emitter tests and toolchain tests to check declaration and
reference agreement.

## Pipeline

Lex, parse, then in `radix-semantic`: collect, resolve, lower to HIR, typecheck,
and the post-typecheck analyses (air-unroll, air-purity, borrow,
definite-assignment, exhaustiveness, return-path, lint; the registry in
`radix-semantic/src/passes` is the authority). Collection, resolution and
lowering errors stop the pipeline; typecheck and later passes collect into one
result. Backends take HIR or MIR from there, and `radix-module/src/driver/`
sequences it.

After analysis the work splits into two paths. The source-emission path takes
HIR (the typed, resolved program) and writes source text; this repository
carries `radix-hir-faber` (default), while Rust, TypeScript, Go, Swift, Python,
and C are served by external `faber-emit-*` plugins. The MIR path feeds the
native Cranelift backend behind `faber run` and `faber test`. `faber targets` lists
what the current build supports. Target identity lives in `radix-target`: its
enum variants are prefixed by lowering family (`Hir…` for HIR source backends,
`Mir…` for MIR backends), while the names users pass to `faber` flags are
separate spellings. The compiler lowers and serializes target artifacts; it
never runs target formatters, linters, build tools, host launchers or package
execution. Those belong to `faber`.

### Wasm and browser backend (operator ruling 2026-11-25; home updated 2026-12-11)

**Product policy (unchanged):** WebAssembly is a real browser compute path
beside TypeScript. Browser imports use opaque `i32` handles and linear-memory
`(ptr, len)` slices through `faber_rt_v1`. Browser-app WebAssembly is opt-in;
TypeScript remains a first-class controller emit.

**Implementation home (post-prior work):** there is **no** in-tree
`crates/radix-mir-wasm` or `runtime/wasm`. Emission and the unified JS host
(`core.mjs` / `browser.mjs` / `host.mjs`, `instantiateFaber`) live in the
external plugin `emitters/wasm/` (`faber-emit-wasm`). `faber
emit` / `faber build --target wasm` discover that plugin; radix keeps
`Target::MirWasm` as an external-target row (`is_available() == false`) and
inlines a `BROWSER_HOST` copy for browser-app compute loaders. The plugin
emits **`.wasm` binary directly** (no `wat2wasm` on the product path). Any
corpus recipe that still shells `wat2wasm` is a legacy single-file path and
must be named as such — not confused with package/`faber-emit-wasm` binary
output.

**Kernel scope:** Kernel/device launch is out of scope for WASM / browser-native Faber compute for now; WGSL is a separate track. The plugin capability refusal `wasm_unsupported_kernel` and historical `mir_wasm_kernel_*` refusals remain permanent for this product, not a browser-wasm completion burndown.

**`faber run`:** wasm `run` stays **false** on purpose. Execute via Node
`host.mjs` or `instantiateFaber` in page/worklet; do not expect
`faber run --target wasm`.

**Diagnostics:** wasm plugin/MIR refusals are **not** HIR-target **E1765**.
E1765 is the HIR-target “not yet supported” family. External wasm refusals
surface as the plugin’s structured refusal record; historical in-tree
MIR-wasm `mir_wasm_…` issues were **CODEGEN001** (E0008–E0018), not E1765.
Check live support with `faber targets` (and an installed
`faber-emit-wasm`), not stale WAT-lane prose.

## Grammar, locales, Norma

- Grammar sources are `grammar/sources/source.fg`, `sidecar.en.toml`,
  `prose.en.md`, and `glossary.<locale>.toml`. `grammar/sources/grammar.jsonl`
  is generated from `source.fg`: never edit it by hand. Regenerate with
  `python3 scripta/grammar-pipeline.py --emit` (Markdown `EBNF*.md` renders
  are on-demand via `--render` / `--render-locales`, not tracked in git);
  `scripta/check-grammar` fails on drift (Python 3.11 or newer).
- `grammar/EBNF_MATRIX.md` and `grammar/CONVERSIO_MATRIX.md` are rendered from
  `corpus/reference/measurement/` by `python3 scripta/render-matrices.py` (`--check` fails when
  they are stale). The measurement JSON for the columns whose backends ship here
  (`faber`) regenerates with `python3 scripta/emit-compat-json.py` and is
  checked byte for byte by `./scripta/check-compat-json-freshness` (it runs
  `crates/radix/examples/compat_measure.rs`). The other columns use external
  emitter plugins (`faber-emit-*`); their JSON is committed here from those
  measurements and the checker skips them. `corpus/reference/measurement/README.md` has
  the table.
- Locale packs live under `locale/<id>/pack.toml` (with optional
  `locale/<id>/diagnostics/*.toml` shards) and are registered in
  `locale/registry.toml` as either `role = "core"` (`en`, `la`) or
  `role = "translated"` (`ar`, `de`, `es`, `fr`, `he`, `hi`, `pt-BR`, `ru`,
  `th-TH`, `vi`, `zh-Hans`, `zh-Hant`, ...).
  - **Coding / feature PRs** touch only `en` and `la` (plus
    `grammar/sources/grammar.jsonl` when `source.fg` changes). If a coding PR retires a
    diagnostic code or surface key, run
    `python3 scripta/locale-pack-tool.py prune --all --write` to remove dead
    keys mechanically across translated packs.
  - **Periodic localization sweeps** drain deferred translated rows in dedicated
    translation passes: run `python3 scripta/locale-pack-tool.py pending --all --json`,
    translate per-locale with each pack's `locale/<id>/reader-locale.md` in
    context, update `grammar/sources/glossary.<id>.toml` when keywords change,
    and verify zero debt with `./scripta/check-locale-sweep`.
  Library member rows live beside the library (`native/norma/locale/{en,la}`).
- Norma is `native/norma/src/`, with exempla in `native/norma/exempla/`; its proof
  packages are test programs and live in `corpus/norma/`. Imports are flat
  `norma:*` modules with English names in every locale (`norma:fs`, `norma:console`, `norma:json`, …), resolved from the
  library embedded in the `faber` binary, so no sibling checkout or library-home
  setting is needed. The native I/O behind them is the shared crate
  `crates/faber-leaf`; there is no Rust crate for Norma. Compiler-owned
  collection methods are in `crates/radix-intrinsics/src/`, with exempla in
  `corpus/reference/` and `corpus/behavior/`.
- Library method names follow one stem per operation: the form of the stem, not
  an English suffix such as `Async` or `Stream`, carries time, flow and
  ownership. Do not invent a second root for the same operation; mirror the
  neighbouring members in `native/norma/src/`.

## Reader-locale contract

Every source file is assigned its reader `LocalePack` before lexing, per file:
an explicit override (`check --locale`, `convert --from`) wins, then the file's
frontmatter `locale`, then the package manifest, then the product default `en`.
`faber convert --to <LOCALE>` selects only the target pack and never becomes
the source pack of an untagged input. `faber format` and `faber convert` are
report-only by default; `--write` applies changed files only.
Summary lines go to stdout; exit 0 means clean, 1 means drift, 64 means usage
error, and refusals use their classified nonzero status. Package selection
lives in
`radix-program/src/source_files.rs`; the product default and embedded pack
loader are in `crates/faber/src/package/locale.rs`; the Faber re-emit seam is
`reemit_faber` in `radix-module/src/driver/faber_format/compile.rs`.

In a package manifest the code locale is the `[locale]` table (`locale = "en"`);
the older `[reader]` table name is still accepted as an alias. `--locale` (the
code locale) and `--diagnostics-locale` (the language of diagnostic messages)
are independent flags. A fallback between locale surfaces must be explicit and
reported, never silent.

## Diagnostics

Diagnostics are identified by flat `[EWI]nnnn` code (`E0001`–`E9999`, `W0001`–`W9999`,
`I0001`–`I9999`) and named arguments, never by prose. A new diagnostic is a registry
entry in `crates/radix-diagnostics/src/registry.rs`, a catalog entry in
`radix-semantic/src/catalog*.rs`, and message and help rows in the packs
(`locale/<id>/pack.toml`, `[diagnostics.<CODE>]`), `en` and `la` together. The
`*_pack_completeness_test.rs` tests in `radix-module/src/` and
`scripta/check-diagnostic-registry.py` enforce completeness. Tests assert code
and args; the hygiene test `non_renderer_tests_do_not_assert_diagnostic_text`
(`crates/radix-hygiene/tests/`) fails a test that matches diagnostic text. A
diagnostic that lacks structured facts (code, named arguments) is fixed at the
emission site; never match English fragments of the message and never add a
shim.

## Corpus and the public suite

- `corpus/reference/<kind>/<term>/<name>.fab` are single-file exempla (no `faber.toml`); each has
  a `+++ text stdout` section holding its stdout golden. The TOML header is a
  `+++ toml` section, or the bare `+++` pair when the file has no other section
  (`embed`, `term`, `explains`, `kind`, `grammar`, `category`, `summary`,
  `syntax`, `related`, `locale`). Public exempla opt into the binary's embedded
  corpus via `embed = true` (validated against `scripta/export-public/paths.txt`
  in `crates/faber/build.rs`). A file owns the `faber explain` terms it lists,
  and each term has exactly one owner.
- `corpus/product/<name>/` are packages with a `faber.toml`.
- Each suite is a directory under `corpus/` with its own `corpus.toml`
  (core suites: `reference`, `product`, `behavior`, `device`, `norma`, plus
  specialized suites `bench`, `bounded`, `narrow-integer-widening`, `training`;
  see `corpus/README.md`).
  Cases are discovered: a `.fab` file or a `faber.toml` package is a case, its
  oracle in its own header and sections. Targets use the harness default
  recipes. No runtime outcomes are committed: a target that cannot express a
  construct refuses it by name and reports `refused`, separate from failures.

```bash
target/debug/faber corpus list --category arithmetic --json
target/debug/faber corpus search <query> [--diagnostic E0297] [--reject]
target/debug/faber corpus show <id> [--locale la]
target/debug/faber corpus emit <id> --target <target>
target/debug/faber corpus run [--target clif-jit] [--filter <substring>] # embedded corpus by default
target/debug/faber corpus corpus/reference --target clif-jit             # or shorthand with disk path
target/debug/faber corpus corpus/reference --target roundtrip
target/debug/faber corpus corpus/reference --target clif-jit --filter <substring>
target/debug/faber corpus corpus/reference/<kind>/<term>/<name>.fab      # one file against its stdout section
```

Targets are chosen per run (`--target`); the public build has `clif-jit`,
`clif`, `roundtrip` and `mir`. A pass is `failed: 0`. The run log is JSON lines and
large: redirect it to a file and parse it, never print it.

Add an exemplar:

1. Write `corpus/reference/<kind>/<term>/<name>.fab` with a `+++ text stdout` section for its expected stdout.
2. Nothing else to register: the reference suite discovers the file, and its
   stdout section is the oracle. A target that cannot express the construct
   refuses it by name (`refused` in the summary); an output or exit mismatch
   is a failure, never an expected one.
3. A negative exemplar declares `diagnostics = ["E####"]` in its header
   (and `[case.expect] check_only = true` when it must not run).
4. Run the targets above with `--filter <term>`.

`corpus/product/` cases are full packages discovered by `faber.toml` (most are
runnable with `+++ text stdout` goldens; only cases setting `check_only = true`
are check-only). The case outcomes are `pass`, `rejects` and
`not-applicable`, and a run the target cannot serve reports `refused`; a
failing case is a regression or a stale expectation, never something to
silence.

## Compiler rules

- Grammar is law: check `grammar/sources/source.fg` and the nearest `corpus/` exempla
  before inventing a rule. Preserve explicit syntactic distinctions in the AST.
- Malformed input yields diagnostics and forward motion, never a panic or hang.
- Production code obeys the hygiene budgets: each crate's `hygiene.toml`
  gives monotonic ceilings for `unwrap`, `expect`, `panic!`, `todo!` and
  similar, and requires tests in companion `_test.rs` files, not inline modules.
  One workspace-wide test (`cargo test -p radix-hygiene --test workspace_budgets`)
  reads every member's `hygiene.toml`, so a crate adds no hygiene test of its
  own. Lowering a budget is fine; raising one needs a stated reason.
- Fix the phase that is wrong. A later phase compensating for an earlier one is
  a defect.
- Width limits apply only at the store: host integer arithmetic widens across
  exact power-of-two static containers (`u64 + u64 → u128`, `u64 - u64 → i128`;
  `inf` lifts any static bound, while device kernels stay within 64 bits), and
  a `wrapping`, `saturating` or `trapping` policy is applied once where
  the value lands in a sized cell. Never clamp or trap per operation.
- Float rounding differs between host and kernels (operator ruling
  2026-11-21):
  - **Host lowering** computes float expressions in `f64` and rounds once at
    the store. `f64` is the ceiling: `f64` arithmetic rounds per operation, no
    software double-double or `f128`. Literal-only expressions fold exactly
    (ruling 31). Built 2026-11-21 as the HIR pass `float_widen`
    (`radix-semantic/src/passes/float_widen.rs`, run by `qualify_for_target`
    after the literal fold), so every executable host route follows it. It
    skips kernel and device-helper bodies, generic callables (instantiated
    later) and the Faber/FHIR authored forms. Python rounds `f32` stores
    through `_faber_f32(...)`. See `docs/design/numeric-model.md`.
  - **Kernels** (every printer and device, the CPU device included) round
    floats at their declared width per operation. Fused multiply-add and
    reduction reordering are allowed at the default tier; `--deterministic`
    pins the defined order and forbids contraction. Results are judged by the
    tolerance policy, so kernel and host answers may differ in the last bits.
  - **Tests:** a kernel's float output is checked within tolerance (a
    self-checking case prints its verdict), never byte-compared against a
    host-semantics value. Byte-exact expected output is for host semantics or
    for `--deterministic` kernels on one target.
- The `size` type is the exact naturals, including zero. Runtime `signed` to
  `size` conversion is always an explicit lift at its checked store
  (`let size N ← n`, or `size n` in a tensor extent); a negative value is a
  recoverable error, and a bare identifier is never an implicit lift. An
  initialized `let size` is a write-once size witness, while `const size N = 64`
  is the compile-time form. An `signed`
  parameter does not become a size by inference: the explicit marker belongs
  where the run-time value is supplied. Reading a size value as read-only `signed`
  is safe widening. Keep the lift and force distinct in compiler changes;
  `corpus/reference/concept/size-law/size-law.fab` is the behavioral exemplar and
  `grammar/sources/source.fg` is the surface reference.
- The canonical kernel declaration head is `kernel` (la
  `nucleum`); legacy `@ kernel fn` stays accepted and is preserved by ordinary
  formatting, with rewriting reserved for explicit normalization. Both heads
  together are a named error. Internally either spelling is still a function
  with the existing kernel flag, fragment and tier.
- A target that cannot express a feature rejects it by name; the language is not
  narrowed to fit a target. Grouped arg-extrema are host reductions with one
  reduced source axis; axis syntax lowers to the same grouped statement. Kernel/AIR,
  TypeScript and Go remain closed by name. Carried-state reductions
  (`CarriedReduce`, `ReduceNext`, `ReduceStop`) lower to inline MIR folds in
  `radix-mir-lower` (no closure allocation) and run on `clif`; all six HIR
  source targets (`HirRust`, `HirPython`, `HirTypeScript`, `HirGo`, `HirSwift`,
  `HirC`) bypass the blanket `radix_codegen_shared::reject_carried_reduce` gate,
  qualify supported carried forms in their own emitters, and emit
  `reducta_carry_target_unsupported_not_yet` for unsupported shapes.
- The repository is self-contained: nothing in the tree reads or writes outside
  it. No test, script, generator, manifest or CI step climbs above the
  repository root (`../`), names a sibling checkout, hard-codes a home-directory
  path, or declares a Cargo `path =` dependency that leaves the repository, and
  no compiler crate depends on `runtime/*`. Inputs the caller supplies by
  environment variable (a model file, a hardware lane) are not tree content.
- Backend-specific tests live in the crate that owns the backend, not in the
  facade crate behind `#[cfg(feature = "…")]`. If a test is too broad to move,
  split the backend-owned proof out first.
- Keep a change to what the behavior requires. No opportunistic cleanup during
  feature work (do it in a change of its own), and keep formatter output in its
  own commit when practical.
- No Bun or Node in product work; Cargo only.
- Tests prove the target. Never weaken a test to get green.
- When this skill or any prose disagrees with the code, the code wins; fix the
  prose.

## Code standards

- Doc-comment tags record why a piece of code exists: `GRAMMAR:` (the grammar
  production it implements), `WHY:` (rationale), `EDGE:` (an edge case it
  handles), `TARGET:` (a per-target constraint), `PERF:` (a performance
  decision).
- Collect errors; never crash on malformed input.
- Comments explain why, not what. Prefer guard clauses.
- A `match` that serves as a proof surface is exhaustive with individual arms;
  group arms only when the group is a named domain invariant.
- Match arms route; nontrivial work goes into named helpers, not closures or
  arm-local blocks.
- Tests live in dedicated `_test.rs` files, not in inline
  `#[cfg(test)] mod tests`.

## Finding complexity hotspots

Use `scripta/hotspots` to deterministically locate high-leverage targets for
code review, simplification, and structural cleanup without reading the whole
workspace. It runs with no Cargo build and combines five lenses:

- **Cognitive complexity & nesting** (`cognitive`, `nesting`): uses
  `rust-code-analysis-cli` metrics plus scrubbed brace-depth measurement so
  deeply nested control flow stands out from flat `match` dispatch. Anonymous
  closures stay folded into their enclosing function while nested named `fn`
  and `impl` items are subtracted and scored separately.
- **Git churn × complexity** (`churn`): crosses cognitive load with recent
  commit and fix-commit counts (`--since`, default `90 days`) to surface
  complex code that keeps getting patched.
- **State-machine / struct smells** (`state-machine`): flags braced structs
  with scattered `bool` flags, `Option<T>` fields, parallel collections, or
  interior mutability where illegal states may be representable. Runs with
  stdlib Python alone (does not require `rust-code-analysis-cli`).
- **Provability / anti-proof signals** (`provability`): flags TLA+-style
  bounded-model-check blockers — torn-state `&mut self` mutations across early
  exits, manual save/restore pairs, `..Default::default()`, multi-variant
  enum wildcard `_ =>` arms, side-effect entanglement on stateful modules,
  `std::collections::HashMap`/`HashSet` state fields, and active state
  machines or continuation frames missing a companion `*_proof_test.rs`. Runs
  with stdlib Python alone (does not require `rust-code-analysis-cli`).
- **File bloat & test gaps** (`files`): ranks oversized production files by
  code size, cognitive load, `#[allow(clippy::...)]` / `unwrap` / panic counts,
  churn, and missing companion `_test.rs` / `_proof_test.rs` files.

```bash
./scripta/hotspots --core --lens all --top 15              # all lenses across Cargo.toml default-members
./scripta/hotspots --crate radix-semantic --brief --top 10 # Markdown review packet for one crate
./scripta/hotspots --core --lens nesting --top 20          # deeply nested control flow (cog/cyc & brace depth)
./scripta/hotspots --core --lens state-machine --top 20    # struct / state-machine refactor candidates
./scripta/hotspots --core --lens provability --top 20      # TLA+-style provability / anti-proof hotspots
./scripta/hotspots --core --lens churn --since "90 days"   # complex code with high recent fix churn
./scripta/hotspots --core --format json                    # deterministic JSON output
```

Key flags:

- Scope: `--core` (workspace `default-members`), `--crate <name>` (repeatable,
  including `runtime/<name>`), `--exclude-crate <name>`, `--path <prefix>`,
  `--diff <spec>`, `--pr <N>`, `--no-git`, `--include-tests`. Explicit scopes
  fail closed (exit `2`) when unresolved or empty.
- Lenses: `--lens composite` (default), `cognitive`, `nesting`, `churn`,
  `state-machine`, `provability`, `files`, `all`; tune thresholds with
  `--top N` and `--min-cognitive N`.
- Output: `--format text` (default), `--brief` / `--format md` (review packet
  with line spans, flags, recent commits, same-file struct/provability
  signals, and checklists), `--format json`. Pass `--rca-json <file>` to replay
  a saved `rust-code-analysis-cli -m -O json` stream.
- Prerequisite: function and file complexity lenses need
  `rust-code-analysis-cli` on `PATH` (install command printed on exit `2` if
  absent); `--lens state-machine` and `--lens provability` need only Python 3.

Treat hotspot output as a starting point for review rather than a mandate to
rewrite every flagged function. Verify whether complexity reflects genuine
domain branching (such as exhaustive grammar or IR dispatch) versus accidental
nesting or scattered state before refactoring, and keep cleanup changes in
commits of their own.

### Rust file-size hygiene (`scripta/check-file-hygiene`)

Tracked `.rs` files (outside `fixtures/`) follow a 4-tier line-count scale, with
test files (`*_test.rs`, `*_tests.rs`, `tests/**`) given a 2× multiplier:

| Tier | Production `.rs` | Test `.rs` (2×) | Posture |
| --- | --- | --- | --- |
| Green | `< 500` LOC | `< 1,000` LOC | Preferred target |
| Yellow | `500–999` LOC | `1,000–1,999` LOC | Normal |
| Orange | `1,000–1,999` LOC | `2,000–3,999` LOC | Acceptable for cohesive dispatchers/registries |
| Red | `≥ 2,000` LOC | `≥ 4,000` LOC | Strong recommendation to split; ratcheted in `scripta/check-file-hygiene.allow` |

Run `./scripta/check-file-hygiene --by-crate` for a full tier breakdown and
`./scripta/check-file-hygiene --lower` to tighten ceilings after splitting
red files.

## Refusal invariants

These current language boundaries have named diagnostics asserted in the tree:
prefix `static` module/member declarations (`E0319` / `E0320`; postfix `generis` / `static` is the active allocation-free callable modifier),
run-time `const` (`E0310`), `var` (`E0324`), missing binding type slot (`E0288`),
`const` binder (`E0286`), `ref` binder (`E0304`), `ref` field (`E0305`),
missing field modifier (`E0295`), and `E0870` for
`match` over open scrutinees. Run-time names are `let`, `mut`, `ref`; `const`
is compile-time only and takes `=`.

## `for`-head termination guards (`while` / `until`)

`itera_stmt` accepts at most one mutually exclusive termination guard — `while` (`dum`, continuation guard: breaks when false, seeds `cond` directly into `flow_range` and type narrowing) or `until` (`donec`, stop guard: breaks when true, seeds `¬cond`) — ahead of at most one `if` (`si`) filter guard, allowed on single-clause and lockstep `cum` heads and refused on comma multi-heads, `filum` loops, and reductions (`E1766`–`E1771`, `E1823`–`E1828`). AST (`ForGuard`/`ForGuardPolarity`) and HIR (`HirLoopGuard`/`HirLoopGuardPolarity` on `For`, `ForLockstep`, and `ForFields`) preserve polarity as a first-class tag so `radix-hir-faber` emits `while` vs `until` verbatim, `radix-mir-lower` branches directly without negating, and non-Faber HIR source emitters materialize both polarities via `radix_codegen_shared::for_guards::materialize_for_guards`.

## Eligibility scope markers

The contextual `idonea` identity (en `eligible`) occupies the single `fac`
modifier slot alongside `omnia`, `gregatim` (en `batch` / `DoBatch`), and
`machina`. Syntax, HIR, MIR lowering (`MirIntrinsic::EligibilityScope`), FMIR,
and CLIF handling are implemented. `DoEligible` marks a regular
breakable body. Execution permission covers only the body, including
synchronous callees, and restores surrounding permission on every exit.
Eligibility is independent of deferred faults: `defers_faults` admits `omnia`
(`DoAll`), `gregatim` (`DoBatch`), and `machina` (`DoDevice`). HIR enum changes
update FHIR schema/version and its derived wire-shape gate. Parser, formatter,
and artifact proofs do not establish device placement or runtime permission
behavior.

## Language-change checklist

A language change is more than compiler code. Touch, as applicable:

1. `grammar/sources/` (the generated grammar files follow, never by hand).
2. `corpus/` exempla with a `+++ text stdout` section, and negatives for new
   diagnostics (a `diagnostics` header).
3. Locale packs: `en` and `la` together (if retiring keys/codes, run
   `python3 scripta/locale-pack-tool.py prune --all --write`; translated pack
   additions wait for the periodic localization sweep verified by
   `./scripta/check-locale-sweep`).
4. The formatter round trip in `radix-hir-faber`, proven by the `roundtrip`
   target above.
5. The `faber` and `faberlang` skills. When updating `skills/faber/**` or other
   user-facing docs for a language or CLI change, make a clean break: document
   the current state only, never append "the old `X` is retired/removed/gone",
   and reserve wrong-guess entries in `skills/faber/**` for mainstream-language
   priors (`var`, `static`, `T?`, `?:`) rather than retired Faber-internal
   spellings — a compiler diagnostic already explains a retired form when old
   code is checked.

## More documentation

The public website https://faberlang.org holds the language guide, reference, cheat sheet, targets, toolchain notes and release notes. https://faberlang.org/llms.txt is an index written for language models. If the site and this repository disagree, the repository is the source of truth.

## References

- `references/naming.md` — Seam 2 Latin/English architectural wall, internal naming rules (R1–R7), and `radix-hygiene` ratchets
- `references/source-map.md` — first stops per concern, lookup and grep hints
- `references/compiler-work.md` — parser, AST, diagnostics and lowering work: stance, workflow, review format
- `references/corpus-triage.md` — iterative corpus failure classification, root-cause analysis and issue filing
- `references/hir-source-naming.md` — unconditional `p_`/`l_` HIR source binding prefixes and readability rules
- `references/compiler-source-presentation.md` — charters, roadsigns and rationale comments
- `references/whitepaper.md` — academic paper thesis, structure, peer comparisons, and reproducible empirical receipts

Read only the reference the task needs, then inspect the live paths.
