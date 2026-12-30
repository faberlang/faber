---
name: "faberlang"
description: "Build, test and change the code in the Faber repository: the 80-member Rust workspace (Five-IR + faber:isa pipeline, Cranelift/device/cluster runtimes, in-tree emitters-rs/ and Stage-2 emitters-gen/), pure-Faber emitters/ and tools/, Stage-0/1/2 bootstrap, the faber CLI and v2 IR cache, Norma, locale packs, grammar sources, and the corpus. Use when changing this repository itself. For writing, checking or reviewing .fab source, use the faber skill instead."
---

# Faberlang (maintainer)

Use this skill when building or changing the software in this repository. Use
the `faber` skill (`skills/faber/`) when writing, checking, or translating
`.fab` source: programs, packages, exempla, emitters, Norma modules, or tools.
When a session does both, keep the modes explicit: repository and compiler
changes follow this skill; language-surface questions follow `faber`.

## Status

Faber 1.x is experimental and unstable. The language changes between minor
releases, there is no compatibility promise, and a breaking change does not
need an alias or a migration path to land. External pull requests are currently
closed.

The repository is a **self-contained, 80-member Rust workspace** paired with
pure-Faber compiler libraries (`native/`), pure-Faber emitters (`emitters/`),
pure-Faber developer tools (`tools/`), grammar sources (`grammar/`), sealed
locale packs (`locale/`), and verification suites (`corpus/`).

## First decision

| Task | Skill | Home |
| ---- | ----- | ---- |
| Write, check, or translate `.fab` source | `faber` | `corpus/`, `native/norma/`, `emitters/`, `tools/` |
| Lexer, parser, syntax tree, diagnostics | here | `crates/radix-{lexer,syntax,parser,diagnostics}` |
| Semantic analysis, typecheck, `flow_range`, HIR | here | `crates/radix-{types,intrinsics,semantic,hir}` |
| AIR (compile-time AD) & oracles | here | `crates/radix-air{,-nodes,-bridge,-oracle}` |
| MIR, Cranelift host JIT/AOT, FMIR | here | `crates/radix-mir*`, `crates/radix-clif-shared`, `runtime/clif` |
| LIR (low-level SSA host IR) | here | `crates/radix-lir{,-lower,-oracle}`, `crates/faber-lir-bridge` |
| KIR (device kernel IR) & CPU KIR | here | `crates/radix-kir{,-lower,-math,-clif,-oracle}` |
| Device, GPU & cluster runtime | here | `crates/radix-device-*`, `crates/faber-device-{runtime,tests}` |
| Pure-Faber / Rust / Stage-2 emitters | here + `faber` | `emitters/`, `emitters-rs/`, `emitters-gen/`, `crates/faber-bundle` |
| Stage-0/1/2 bootstrap & native `.fab` crates | here | `bootstrap.toml`, `native/radix-target/`, `crates/radix-target-fab`, `crates/faber-gen-norma` |
| `faber` CLI, `fsh`, IR cache, IDE/LSP/MCP | here | `crates/faber/`, `crates/radix-{ide,lsp,mcp}` |
| Pure-Faber tools (Charon, `rust-import`, bench) | here + `faber` | `tools/` |
| Grammar text & matrices | here | `grammar/sources/` |
| Norma standard library | here + `faber` | `native/norma/{src,exempla,locale}/`; proof packages `corpus/norma/` |
| Locale packs | here | `locale/registry.toml`, `locale/<id>/pack.toml`, `native/norma/locale/` |
| Corpus and corpus suites | here | `corpus/<suite>/` (each with its `corpus.toml`) |

## Build, verify, and workflow discipline

Keep local verification lean. This is an 80-member Rust workspace; full binary
builds and corpus sweeps run post-merge (`build-faber-edge.yml` → `corpus.yml`)
rather than on pull-request iterations.

- **Wall-clock discipline (be proactive):** Optimize for elapsed seconds to a
  verified result. Engineer tests and harnesses for seconds rather than minutes
  (prefer in-process `+++ faber test`, batched multi-export fixtures, or
  parallel subprocess fan-out over serial cold CLI loops). Never copy or stack
  work on top of an existing slow pattern — fix the bottleneck or raise it
  explicitly.
- **Faber-only fast path (do NOT rebuild Rust):** For changes restricted to
  `.fab` code (`emitters/`, `native/norma/`, `tools/`, scripts, tests), use the
  installed `faber` (`faber update --edge` or `--danger-zone`) instead of
  rebuilding the Rust compiler. Format every changed `.fab` file in common mode
  and gate the complexity budget (`W0046`):
  ```bash
  faber format --common --write "$file"
  faber check --library-home native --deny W0046 "$file"
  faber test --library-home native "$file"   # for behavior / +++ faber test sections
  ```
- **Rust verification (lean Cargo):** Format touched Rust files
  (`rustfmt --edition 2024 <files>`), check only touched crates, and run
  targeted tests by filter. Rebuild `target/debug/faber-bare` only when your change
  modifies compiler/CLI Rust code and needs a live CLI probe:
  ```bash
  cargo check --locked -p <crate> --all-targets
  cargo test --locked -p <crate> <test_filter>
  cargo build --locked -p faber              # only when Rust compiler/CLI changed
  ```
- **Avoid in normal PR work:** Workspace-wide `cargo build`,
  `cargo check --all-targets` (without `-p`), `cargo test --workspace`,
  workspace-wide `cargo clippy`, `cargo doc`, or `--features full-targets`.
- **Verification hierarchy:** The **corpus (`corpus/reference`, `corpus/product`,
  `corpus/behavior`) is the authoritative shipping gate** (post-merge promotion
  runs CLIF-JIT corpus). Add new language, compiler, and runtime coverage as
  corpus cases rather than new Rust unit tests. Keep existing Rust tests in
  tree; when a Rust test breaks, prefer migrating what it proves into a corpus
  case and removing the broken Rust test, fixing a Rust test in place only for
  non-corpus surfaces (CLI flags, LSP, MCP, installer/updater, IR cache, or
  low-level host/device plumbing).
- **Prefer Faber (`fsh`) + co-located `+++ faber test` over Python / ad-hoc JS:**
  Python and ad-hoc JavaScript/Node are deprecated for new scripts, tooling,
  and test harnesses whenever Faber can do the job (write JS only where target
  runtime code genuinely executes in a browser/JS host, such as
  `emitters/wasm/runtime/*.mjs`). Write supporting scripts in Faber with a
  line-1 `#!/usr/bin/env fsh` shebang right before `+++ toml` and execute them
  via `fsh` (`faber shell`, `fsh -c '<stmts>'`, `fsh -e '<program>'`). For
  Faber-native packages (`emitters/`, `native/`, `tools/`), co-locate tests in
  the file being tested using `+++ faber test` (runnable via `faber test`).
- **Benchmark hardware efficiency.** Before designing benchmarks, optimizing
  compiler or runtime performance, or reporting results, read the
  [benchmark standard](../release/faber/BENCHMARKS.md)
  (`faber skill read faber BENCHMARKS.md`). Report the theoretical ceiling
  and efficiency grade for production or research. Investigate below yellow.
- **Inspect generated target code as text:** For performance-sensitive compiler,
  lowering, or emitter work, emit representative programs before and after the
  change and read the target output directly (`faber emit -t rust`, `-t lir`,
  `-t llvm`, `-t isa --asm`, or disassemble native objects). Passing tests
  routinely hide width escalation into runtime helpers, repeated overflow or
  bounds checks, redundant copies, allocations, or opaque runtime calls inside
  hot loops.
- **PR CI vs. post-merge & dormant workflows:** PR CI
  (`.github/workflows/ci.yml`) runs fast (10–30 s), zero-compile discrete
  checks (`Rust Formatting`, `No Secrets or Oversized Files`,
  `Grammar & Generated Artifacts`, `Locale Pack Parity & Validity`,
  `Diagnostic & Fault Registries`, `Explain Coverage`, `Faber Source Layout`,
  `Corpus Manifests & Oracles`, `Cargo Lockfiles & Crate Boundaries`,
  `Unwired & Ignored Tests`, and `Tooling Script Tests`). Full compilation and
  corpus sweeps run post-merge (`build-faber-edge.yml` → `corpus.yml`). Never
  delete disabled/dormant workflows in `.github/workflows/` as cleanup without
  explicit approval.
- **Safe deletion:** Never run `rm` anywhere in the tree; use `trash` if
  removing temporary or obsolete files.

### Essential CLI probes

For space declarations and point members, `faber explain space` and
`faber explain point` use the embedded reference example. IDE workspace
navigation follows imported axis and method uses to their defining space;
test selective and qualified imports when changing this path.

For finite mappings, start with `corpus/reference/concept/function-space/`
and `docs/verification/space-conformance.md`. `faber debug spaces <file>`
reports exact, symbolic or deferred counts. `--numeric` requests expansion
within the 131072-bit count budget, independently of the 4096-byte display
limit. Verify CLIF-host execution separately from source-emitter or device
admission. Closure-backed `.ordinal()` has its own bounded evaluation guard.
Successful direct application does not establish that inversion is affordable.

```bash
faber doctor                           # resolved library home and library availability
faber targets                          # live per-target capabilities of this build
faber check --lower <path>             # semantic check + MIR lowering & validation (no exec)
faber debug <phase> <path>             # lex | parse [--full] | hir | air | mir | cli-ir | abi | device-kernels
faber emit -t <target> [--asm] <path>  # emit target source/IR/assembly to stdout
faber cost [--min-class C1] <path>     # static MIR conversion/extern cost classes
faber perf <path>                      # structured benchmark runner & receipt comparator
faber cache status|clean|gc|doctor     # inspect or maintain target/faber/ir/v2
faber ir export-dual|strip-dual|export-standalone  # out-of-place dual/standalone HIR docs
faber doc norma[:<module>]             # inspect embedded Norma module index or API
faber format --common --check <path>   # verify common-mode formatting (styles: preserve, --common, --canonical, --compact, --width N)
faber migrate --list                   # list source migrations
faber lsp                              # built-in Language Server Protocol server (stdio)
faber mcp serve                        # built-in read-only Model Context Protocol server (stdio)
faber skill list|read|install          # inspect or install embedded skills/release/ skills
```

Additional CLI subcommands cover `shell` (`fsh`), `test`, `convert`, `explain`,
`library`, `lift`, `host`, `model`, `worker`, `controller`, `update`,
`versions`, and `uninstall` (see `crates/faber/src/cli/mod.rs`). Read
diagnostics with default expanded output or `faber explain <CODE>`;
`--no-diagnostics` prints compact code-first lines (`error[E####]`).

When searching with ripgrep, remember `-r` means `--replace`, not recursive
(ripgrep recurses by default): write `rg -n PATTERN`, never `rg -rn PATTERN`.

The `faber` binary embeds locale packs (`locale/`), the `faber explain`
reference and opt-in corpus (`corpus/`), runtime sources, Norma
(`native/norma/{src,locale}`), and `skills/release/`. After editing any of
those in Rust-built probes, rebuild `-p faber` before judging embedded behavior
(for `.fab` library edits during iteration, pass `--library-home native`).

## Crate map (80 workspace members)

The root `Cargo.toml` declares **80 workspace members** (**51**
`default-members` forming the Cranelift host/device/CLI/IDE closure;
`cargo build` builds `default-members`, while `-p <crate>` builds one crate).
Clippy pedantic is denied workspace-wide. Layout moves — verify paths with `ls`
or `rg`; see `references/source-map.md` for first stops per concern.

### Frontend (4)
| Crate | Owns |
| ----- | ---- |
| `crates/radix-lexer` | Span-adjacent lexer, canonical Latin keyword table (`TokenKind`, `KeywordId`), string interner |
| `crates/radix-syntax` | Parsed English-named syntax tree (AST) |
| `crates/radix-parser` | Recursive-descent parser, recovery, Entry Translation Wall (Latin tokens → English AST) |
| `crates/radix-diagnostics` | Flat `[EWI]nnnn` diagnostic registry (`registry.rs`), transport types, spans |

### Analysis & HIR (5)
| Crate | Owns |
| ----- | ---- |
| `crates/radix-types` | Semantic type model, `TypeTable`, `DefId`, parameterized float & numeric types |
| `crates/radix-intrinsics` | Compiler-owned receiver intrinsic catalog |
| `crates/radix-semantic` | Collect, resolve, AST→HIR lowering, typecheck (`flow_range`), post-typecheck analyses, diagnostic catalog, `LocalePack` |
| `crates/radix-hir` | HIR nodes, presentation sidecar, visitors |
| `crates/radix-hir-faber` | In-tree HIR-backed Faber source re-emitter (`format`, `convert`, `--common`/`--canonical`/`--compact`) |

### AIR — Autograd IR (4)
| Crate | Owns |
| ----- | ---- |
| `crates/radix-air` | Autograd IR data model, compile-time reverse-mode AD transforms, fusion, validation |
| `crates/radix-air-nodes` | Independent AIR AST nodes and reference executor (structural oracle boundary) |
| `crates/radix-air-bridge` | AIR→MIR re-lowering and output equivalence proofs |
| `crates/radix-air-oracle` | Test-side device-path oracle structurally isolated from production AIR→MIR |

### MIR & Cranelift Host (6)
| Crate | Owns |
| ----- | ---- |
| `crates/radix-mir` | MIR model, validator (`MirValidationContext`, `proven_int_ranges`), systems analysis, schema 2 / arena schema 4 S-exp codec |
| `crates/radix-mir-lower` | HIR→MIR lowering for host, routes, carried reductions, and device kernels |
| `crates/radix-mir-values` | Runtime value model and host contract shared by native device routes |
| `crates/radix-mir-fmir` | Portable MIR device wire schema (FMIR) and admission |
| `crates/radix-mir-clif` | Cranelift MIR host backend (JIT for `run`/`test`/`fsh`, AOT objects for `build -t clif`) |
| `crates/radix-clif-shared` | Shared Cranelift lane ABI and JIT helpers |

### LIR — Low-Level Host IR (3)
| Crate | Owns |
| ----- | ---- |
| `crates/radix-lir` | Target-free typed SSA CPU IR (schema 1, 8-byte canonical pointers), validator, capability tags |
| `crates/radix-lir-lower` | MIR→LIR lowering with `proven_range` elisions (overflow, div/mod, shifts, bounds, memzero) |
| `crates/radix-lir-oracle` | Standalone LIR reference interpreter oracle (depends on `radix-lir` alone) |

### KIR — Kernel IR (5)
| Crate | Owns |
| ----- | ---- |
| `crates/radix-kir` | Typed structured device-kernel IR (schema 1), interval/alignment/uniformity lattices |
| `crates/radix-kir-lower` | MIR→KIR lowering: record layouts, GEMV/reduction/scan recipes, lane kernels |
| `crates/radix-kir-math` | Transcendental lowering sequences with bit-exact reference evaluator |
| `crates/radix-kir-clif` | Cranelift KIR CPU printer and lane-chunk ABI (runs the same KIR on CPU as GPUs) |
| `crates/radix-kir-oracle` | Test-only host reference executor for staged KIR programs |

### Device, GPU & Cluster Runtime (8)
| Crate | Owns |
| ----- | ---- |
| `crates/radix-device-core` | Platform-neutral `DeviceRuntime`, `DeviceRegistry`, partition & `DeviceMesh` vocabulary |
| `crates/radix-device-cpu` | CPU `DeviceRuntime` over byte buffers, FIFO queue, N-worker pool |
| `crates/radix-device-cluster` | Authenticated distributed device worker protocol, mesh collectives |
| `crates/radix-device-metal` | Apple Metal device driver (`SharedMetalContext`, command queue & pipeline cache) |
| `crates/radix-device-cuda` | NVIDIA CUDA Driver API device runtime |
| `crates/radix-device-amd` | AMD HIP device runtime |
| `crates/faber-device-runtime` | Session kernel dispatcher (`SteadyProbe`), GPU/cluster orchestration facade |
| `crates/faber-device-tests` | Device, GPU, and cluster integration tests (test-only) |

### Wire, S-exp, ABI, Protocol & Bundle (8)
| Crate | Owns |
| ----- | ---- |
| `crates/radix-sexp` | Canonical S-expression value model, reader/printer, and bounded BFAB v1 binary codec |
| `crates/radix-hir-fhir` | Portable analyzed-HIR artifact (FHIR schema 169 + canonical S-exp / Format-2 contract) |
| `crates/radix-abi` | Compiler-owned host ABI contract table (runtime symbols and layout spellings) |
| `crates/radix-runtime-contract` | Shared runtime contract (display formatting, instants, tensor shape math) |
| `crates/radix-codegen-shared` | Shared codegen text utilities (`p_`/`l_` binding naming, `for_guards` materialization) |
| `crates/faber-emitter-api` | Zero-dependency `InProcessEmitter` trait, `EmitterInput::SealedIr`, process-wide registry |
| `crates/faber-emitter-protocol` | External `faber-emit-*` plugin discovery, capability negotiation, refusal parsing |
| `crates/faber-bundle` | Composable single-binary CLI linking in-process emitters (`faber-thin`, `faber-full`) |

### Driver, Package, Target & Bootstrap (7)
| Crate | Owns |
| ----- | ---- |
| `crates/radix-target-fab` | Stage-0 generated target & leaf policy core built from `native/radix-target/` |
| `crates/radix-target` | Compilation-target identity (`Hir…`, `Mir…`), spelling, feature gating |
| `crates/radix-module` | Single-module compiler driver: phase ordering, target dispatch, services |
| `crates/radix-program` | Multi-file package analysis, source selection, default-on `ir_cache` (`V2Store`) |
| `crates/radix` | Thin library facade over `radix-module` and `radix-program` (no binary) |
| `crates/faber-gen-norma` | Stage-2 Rust library generated from `native/norma/` (used by `emitters-gen/*`) |
| `crates/faber-lir-bridge` | Zero-serialization projection from `radix_lir::Program` to `faber_gen_norma::lir` |

### IDE, LSP & MCP (3)
| Crate | Owns |
| ----- | ---- |
| `crates/radix-ide` | Protocol-neutral semantic indexing and IDE analysis core |
| `crates/radix-lsp` | Language Server Protocol adapter over `radix-ide` (`faber lsp`) |
| `crates/radix-mcp` | Read-only Model Context Protocol server over `radix-ide` (`faber mcp`) |

### CLI, Effects, Testing & Hygiene (5)
| Crate | Owns |
| ----- | ---- |
| `crates/faber` | The `faber` CLI, package workflow, embedded Norma/locales/corpus/skills (`src/cli/`, `src/commands/`, `src/package/`) |
| `crates/faber-leaf` | Native effect leaves (fs, stdio, process, clock, entropy, db, tcp, http, websocket) |
| `crates/proba` | Test inventory, selection, and Cranelift JIT execution (`faber test`) |
| `crates/handroll` | Std-only zero-dependency primitives (entropy, sha256, `Magnus` bignum) |
| `crates/radix-hygiene` | Workspace-wide hygiene ratchets (`workspace_budgets`, `naming_hygiene`, `emitter_isolation`, `no_tool_env_reads`, `no_toolchain_command_new`, etc.) |

### Host Runtimes (`runtime/`, 2)
| Path | Package | Owns |
| ---- | ------- | ---- |
| `runtime/clif` | `faber-host-clif` | Root-arena CLIF host runtime linked into `clif-jit` and AOT `clif` executables (`runtime/faults.fab` defines runtime fault table) |
| `runtime/rt-v1-core` | `faber-rt-v1-core` | Platform-independent arena/region storage primitives (`Region`, `bump_extent`, `chunk`) |

### In-Tree Rust Emitters (`emitters-rs/`, 15)
| Path | Package | IR Tier / Role |
| ---- | ------- | -------------- |
| `emitters-rs/amd` | `faber-emit-amd` | `+++ sexp kir` plugin for AMD gfx942 (LLVM IR and direct HSACO) |
| `emitters-rs/amd/crates/radix-amd` | `radix-amd` | AMD wavefront register IR |
| `emitters-rs/amd/crates/radix-amd-gfx942` | `radix-amd-gfx942` | Direct gfx942 instruction encoder |
| `emitters-rs/amd/crates/radix-amd-hsaco` | `radix-amd-hsaco` | AMDHSA code object writer |
| `emitters-rs/amd/crates/radix-amd-lower` | `radix-amd-lower` | KIR admission and lowering to AMD wavefront IR |
| `emitters-rs/amd/crates/radix-kir-llvm` | `radix-kir-llvm` | KIR printer for LLVM GPU IR (AMDGCN, NVPTX) |
| `emitters-rs/c` | `faber-emit-c` | `+++ sexp hir` C11 emitter & builder plugin |
| `emitters-rs/cuda` | `faber-emit-cuda` | `+++ sexp kir` direct NVIDIA PTX emitter plugin (no LLVM/clang) |
| `emitters-rs/go` | `faber-emit-go` | `+++ sexp hir` Go emitter & builder plugin |
| `emitters-rs/metal` | `faber-emit-metal` | `+++ sexp kir` Apple Metal MSL emitter plugin |
| `emitters-rs/python` | `faber-emit-python` | `+++ sexp hir` Python emitter & package builder plugin |
| `emitters-rs/rust` | `faber-emit-rust` | `+++ sexp hir` Rust emitter plugin & `--library` generator |
| `emitters-rs/rust/runtime/rust` | `faber-rt-rust` | Faber runtime types linked by generated Rust (and `crates/*-fab` / `faber-gen-norma`) |
| `emitters-rs/swift` | `faber-emit-swift` | `+++ sexp hir` Swift emitter & builder plugin |
| `emitters-rs/ts` | `faber-emit-ts` | `+++ sexp hir` TypeScript emitter & Node builder plugin |

### Stage-2 Generated Rust Emitter Libraries (`emitters-gen/`, 8)
| Path | Package | Source |
| ---- | ------- | ------ |
| `emitters-gen/basic` | `faber-gen-basic` | Stage-2 in-process Rust library generated from `emitters/basic` |
| `emitters-gen/fortran` | `faber-gen-fortran` | Stage-2 in-process Rust library generated from `emitters/fortran` |
| `emitters-gen/haskell` | `faber-gen-haskell` | Stage-2 in-process Rust library generated from `emitters/haskell` |
| `emitters-gen/pascal` | `faber-gen-pascal` | Stage-2 in-process Rust library generated from `emitters/pascal` |
| `emitters-gen/isa` | `faber-gen-isa` | Stage-2 in-process native ISA emitter generated from `emitters/isa` (uses `faber-lir-bridge` for sealed LIR) |
| `emitters-gen/odin` | `faber-gen-odin` | Stage-2 in-process Rust library generated from `emitters/odin` |
| `emitters-gen/wasm` | `faber-gen-wasm` | Stage-2 in-process Rust library generated from `emitters/wasm` |
| `emitters-gen/wgsl` | `faber-gen-wgsl` | Stage-2 in-process Rust library generated from `emitters/wgsl` |

## Five-IR + Virtual ISA Pipeline

```text
Source (.fab) ──► radix-lexer ──► radix-parser ──► radix-syntax (AST)
                                                         │
                                                   radix-semantic
                                  (collect → resolve → lower → typecheck/flow_range
                                   → post-typecheck analyses)
                                                         │
                                                   [1] HIR (schema 169 / Format-2 [2, 0])
                     ┌───────────────────┬───────────────┴───────────────────┐
                     ▼                   ▼                                   ▼
            HIR Source Emitters      [2] AIR (schema 1)                 [3] MIR (schema 2/4)
         (radix-hir-faber, HIR       (reverse-mode AD,                       │
          emitters/ & emitters-rs/)   fusion → MIR or          ┌─────────────┼─────────────┐
                                      emitters/stablehlo)      ▼             ▼             ▼
                                                        Cranelift Host   [4] LIR (v1)  [5] KIR (v1)
                                                       (radix-mir-clif   (8B ptrs,     (device kernels)
                                                        JIT / AOT)       proven_range)     │
                                                                             │        ┌────┴────┐
                                                                             ▼        ▼         ▼
                                                                        faber:isa   CPU KIR   GPU KIR
                                                                      (30 modules)  (radix-  (metal/cuda/
                                                                      + faber:object kir-clif) amd/wgsl)
                                                                             │
                                                                  isa / llvm / wasm32 /
                                                                  aarch64 / x86_64
```

1. **Frontend & Semantic Analysis (`crates/radix-semantic/src/passes/mod.rs`):**
   Collect, resolve, lower to HIR, typecheck (with flow-sensitive range and null
   narrowing in `passes/typecheck/flow_range.rs`), then post-typecheck passes
   including `float_literal_fold`, `float_widen`, `arena`, `kernel_eligibility`,
   `thread_independence`, `kernel_legality`, `kernel_requirements`,
   `air_specialize`/`air_unroll`/`air_purity`, `borrow`/`borrow_region`,
   `definite_assignment`, `exhaustive`, `return_path`, `routes`,
   `header_comment` (`W0070`/`W0071`), `complexity` (`W0046`), and `lint`
   (`W0039`, `W0065`–`W0073`, etc.). Collection, resolution, and lowering errors
   stop the pipeline; typecheck and later passes accumulate diagnostics into one
   result. `crates/radix-module/src/driver/` sequences everything.
2. **Five IRs + Virtual ISA:**
   - **HIR (`crates/radix-hir`, `crates/radix-hir-fhir`):** Typed, resolved
     source IR. Current wire schema is `169`, with the frozen Format-2 `[2, 0]`
     all-keyed wire specification in `docs/design/ir-format-2-spec.md`.
   - **AIR (`crates/radix-air`):** Pure-functional autograd value graph above
     MIR (schema `1`) for compile-time reverse-mode VJP synthesis and fusion;
     re-lowers to MIR via `radix-air-bridge` or emits StableHLO via
     `emitters/stablehlo`.
   - **MIR (`crates/radix-mir`, `crates/radix-mir-lower`, `crates/radix-mir-fmir`):**
     Mid-level host/device IR (S-exp schema `2`, arena document schema `4`).
     Feeds Cranelift JIT/AOT (`radix-mir-clif`), LIR lowering, and KIR lowering.
   - **LIR (`crates/radix-lir`, `crates/radix-lir-lower`, `crates/radix-lir-oracle`):**
     Target-free typed SSA CPU IR (schema `1`, canonical 8-byte pointers;
     `docs/design/lir-wire-v1.md`). Consumes `MirValidationContext::proven_int_ranges`
     via `proven_range.rs` to elide overflow, division/modulo, shift, and bounds
     checks. Feeds `emitters/llvm`, `emitters/isa` (`emitters-gen/isa`),
     `emitters/wasm32`, `emitters/aarch64`, and `emitters/x86_64`.
   - **KIR (`crates/radix-kir`, `crates/radix-kir-lower`):** Typed, structured
     device-kernel IR (schema `1`) with interval, alignment, and uniformity
     lattices; executes on CPU via `radix-kir-clif` and lowers to Metal, CUDA
     PTX, and AMD LLVM IR / direct gfx942 HSACO.
   - **`faber:isa` + `faber:object`:** 30 pure-Faber virtual ISA modules
     (`native/norma/src/isa.fab` + 29 submodules under `native/norma/src/isa/`)
     paired with zero-dependency Mach-O, ELF, and COFF object writers
     (`native/norma/src/object/{macho,elf,coff}.fab`).
   - **Wire encoding (`crates/radix-sexp`):** Canonical S-expression documents
     (`+++ sexp {hir,air,mir,lir,kir}`) plus opt-in experimental **BFAB v1**
     binary framing (`--experimental-bfab`, `docs/design/bfab-v1-spec.md`).
3. **Three in-tree emitter homes:**
   - **`emitters/` (20 pure-Faber packages, `emitters/faber.toml`):**
     `isa`, `llvm`, `wasm`, `wasm32`, `metal`, `cuda`, `wgsl`, `stablehlo`,
     `aarch64`, `x86_64`, `python`, `blood`, `odin`, `basic`, `evm`, `cobol`,
     `pascal`, `fortran`, `haskell`, `sexp`. Standalone pure-Faber plugins
     consuming canonical S-exp IR via `faber:sexp` / `faber:{hir,air,mir,lir,kir}`,
     verified by `python3 scripta/check-public-emitters`.
   - **`emitters-rs/` (9 Rust plugins + AMD subcrates + `faber-rt-rust`):**
     `amd`, `c`, `cuda`, `go`, `metal`, `python`, `rust`, `swift`, `ts`. Keep a
     strict IR-only dependency boundary (no parser, semantic frontend, or device
     runtime; `crates/radix-hygiene/tests/emitter_isolation.rs` guards compiler
     ↔ emitter isolation). Link in-process via `faber-emitter-api` /
     `faber-bundle` (supporting zero-serialization `EmitterInput::SealedIr`);
     standalone binaries are built per-crate with cargo for bare-CLI
     isolated testing (`FABER_BARE_PLUGIN_DIR`), not distributed.
   - **`emitters-gen/` (5 Stage-2 generated Rust emitter crates):**
     `fortran`, `haskell`, `isa`, `wasm`, `wgsl`, generated from `emitters/*`
     and linked into `faber-bundle` (`faber-full`). `emitters-gen/isa`
     (`emit-isa`) uses `faber-lir-bridge` to project `radix_lir::Program`
     directly into generated Norma LIR without S-expression serialization.
4. **Compiler vs. CLI boundary:** The compiler lowers and serializes artifacts;
   it never invokes target formatters, linters, compilers, or launchers
   (`crates/radix-hygiene/tests/no_toolchain_command_new.rs`). Tool orchestration
   belongs to `crates/faber/` or standalone emitter builders.

## Stage-0 → Stage-1 → Stage-2 Bootstrap

Self-hosted Faber compiler libraries (`native/`) and bundled pure-Faber
emitters (`emitters-gen/`) build through a deterministic three-stage bootstrap:

1. **Stage-0 (`bootstrap.toml` → `crates/radix-target-fab`):**
   `bootstrap.toml` pins the Stage-0 `faber` release archive (SHA-256 verified
   per host triple). `scripta/generate-native` (wrapped by
   `scripta/regen-fab-crates`) emits `native/radix-target/` to
   `target/generated-native/radix-target.rs`, compiled by the thin wrapper
   crate `crates/radix-target-fab` against `faber-rt-rust`
   (`default-features = false`). No generated `.rs` files are committed in tree.
   Enforced by `python3 scripta/check-fab-crates` and
   `./scripta/check-target-fab-generated`.
2. **Stage-1 (`faber-thin` → `faber-gen-norma` + `emitters-gen/*`):**
   Build `cargo build --locked -p faber-bundle --bin faber-thin --no-default-features --features emit-rust`
   (links `faber_cli` + in-process `faber-emit-rust`). Wrapper build
   scripts (`emitters-gen/stage1_build.rs`, shared) invoke that
   `faber-thin` binary at build time to emit their package
   (`native/norma` fingerprinted into `faber-gen-norma`;
   `emitters/{fortran,haskell,pascal,isa,wasm,wgsl}` and
   `native/agent` with external Norma), failing closed when no thin
   binary (`FABER_THIN_BIN` or `target/{release,debug}/faber-thin`)
   and no pre-generated cache (`FABER_GENERATED_EMITTERS_DIR`) exist.
   Registration is the wrapper crate itself — there is no script
   target list. `./scripta/generate-fab-emitters [--faber PATH]
   [--out DIR] [TARGET ...]` is the orchestrator: it locates or
   builds `faber-thin`, then cargo-builds the selected gen crates
   with `FABER_THIN_BIN` set, refreshing the `--out` cache
   (write-if-changed) for locked-release reuse.
3. **Stage-2 (`faber-full`):**
   Build `cargo build --locked -p faber-bundle --bin faber-full` after
   Stage-1's thin exists. The default `all-emitters` feature is
   required (it also enables `agent`). Generation failures in
   wrapper build scripts fail the build directly. The managed
   `faber` command selects this variant by default.

## Default-on v2 IR Cache & Out-of-Place IR Docs

- **Package-local v2 IR cache (`target/faber/ir/v2`, `crates/radix-program/src/ir_cache/`):**
  Default-on Zstd-compressed blob store with a unified byte budget and
  zero-write warm hits. Pass **`--no-ir-cache`** whenever measuring cold compile
  times or isolating cache bugs. Inspect and maintain with:
  ```bash
  faber cache status [PATH] [--json]
  faber cache clean  [PATH] [--json]
  faber cache gc     [PATH] [--json]
  faber cache doctor [PATH] [--json]
  ```
- **Dual and standalone IR documents (`crates/faber/src/commands/ir_export.rs`):**
  `faber ir export-dual`, `faber ir strip-dual`, and
  `faber ir export-standalone` export or strip out-of-place dual/standalone HIR
  `.fab` documents (signed documents require `--allow-unsigned-copy`).

## Pure-Faber Tools (`tools/`)

Five pure-Faber packages live under `tools/` (checked with installed `faber`
and `--library-home native`):

| Directory | Purpose |
| --------- | ------- |
| `tools/charon-extract` | Extract Charon ULLBC/LLBC Rust IR fixtures for import testing |
| `tools/charon-import` | Lift Charon Rust IR into Faber source (`SUPPORTED_SUBSET.md`, `WORKFLOW.md`) |
| `tools/charon-diff` | Differential comparison harness for Charon-imported Faber output |
| `tools/rust-import` | Rust-to-Faber source importer (`tools/rust-import/translate`, `extract/`) |
| `tools/backend-bench` | Backend comparison and store/bootstrap microbenchmarks (`clif`, `llvm`, `isa`) |

## WebAssembly and browser backend

- **Product policy:** WebAssembly is an opt-in browser compute path beside
  TypeScript (browser-app controller emit stays TypeScript). Browser imports use
  opaque `i32` handles and linear-memory `(ptr, len)` slices over `faber_rt_v1`.
- **Two in-tree pure-Faber Wasm emitters:**
  - **`emitters/wasm/` (`faber-emit-wasm`) + Stage-2 `emitters-gen/wasm` (`faber-gen-wasm`):**
    HIR-to-`.wasm` binary emitter (direct binary output, no `wat2wasm`) paired
    with the unified JS host runtime in
    `emitters/wasm/runtime/{core,browser,host,tensor,vector}.mjs`
    (`instantiateFaber`).
  - **`emitters/wasm32/` (`faber-emit-wasm32`):** Greenfield LIR + `faber:isa`
    stack-planned Wasm 1.0 binary emitter with 64 KiB linear memory and Sermo
    `__faber_answer` host dispatch (`emitters/wasm32/README.md`).
- **Scope & execution:** GPU/device kernel launch is out of scope for Wasm
  (WGSL lives in its own emitter `emitters/wgsl` + `emitters-gen/wgsl`).
  `faber run --target wasm` stays `false` by design — run emitted `.wasm` via
  Node `host.mjs` or `instantiateFaber`. Wasm refusals are structured plugin
  refusals, not HIR-target `E1765`. Check live support with `faber targets`.

## HIR source binding names

HIR source emitters use unconditional kind prefixes: `p_` for every parameter
and `l_` for every local (`radix_codegen_shared::names::prefixed_binding_name`).
Fields, generic parameters, functions, types, and modules keep their own
caller-visible or serialization naming rules. Swift keeps authored external
labels (`label p_name: Type`); Python emits `p_name` (generated calls are
positional). Diagnostics and runtime messages retain original Faber names. See
`references/hir-source-naming.md`.

## Grammar, locales, Norma

- **Grammar (`grammar/sources/`):** Authoritative files are `source.fg`,
  `sidecar.en.toml`, `prose.en.md`, and `glossary.<locale>.toml`.
  `grammar/sources/grammar.jsonl` is generated from `source.fg` — never edit it
  by hand. Regenerate with `python3 scripta/grammar-pipeline.py --emit`
  (`--render` / `--render-locales` produce on-demand `EBNF*.md` renders);
  `./scripta/check-grammar` fails on drift.
- **Compatibility matrices:** `grammar/EBNF_MATRIX.md` and
  `grammar/CONVERSIO_MATRIX.md` render from `corpus/reference/measurement/` via
  `python3 scripta/render-matrices.py` (`--check` fails on drift). Regenerate
  the in-tree `faber` measurement JSON with
  `python3 scripta/emit-compat-json.py` (checked by
  `./scripta/check-compat-json-freshness`, running
  `crates/radix/examples/compat_measure.rs`).
- **Locale packs (`locale/registry.toml`):** **14** registered locales —
  **2 core** (`en`, `la`) and **12 translated** (`ar`, `de`, `es`, `fr`, `he`,
  `hi`, `pt-BR`, `ru`, `th-TH`, `vi`, `zh-Hans`, `zh-Hant`), each under
  `locale/<id>/pack.toml` (with optional `diagnostics/*.toml` shards).
  - **Coding / feature PRs** touch only `en` and `la` (plus
    `grammar/sources/grammar.jsonl` when `source.fg` changes). When retiring a
    diagnostic code or key, run
    `python3 scripta/locale-pack-tool.py prune --all --write`.
  - **Periodic localization sweeps** drain deferred translated rows: run
    `python3 scripta/locale-pack-tool.py pending --all --json`, translate using
    each locale's `locale/<id>/reader-locale.md`, update
    `grammar/sources/glossary.<id>.toml`, and verify with
    `./scripta/check-locale-sweep`.
  Library member translations live under `native/norma/locale/{en,la}`.
- **Norma (`native/norma/src/`):** **125** `.fab` files across **36** top-level
  namespaces — **26** user-facing namespaces (`console`, `crypto`, `csv`, `db`,
  `deque`, `encoding`, `fault`, `fs`, `http`, `json`, `kernel`, `machine`,
  `net`, `order`, `process`, `random`, `sexp`, `sink`, `sorted_map`, `tensor`,
  `text`, `time`, `toml`, `value`, `vector`, `websocket`), **9**
  compiler/IR/emitter namespaces (`air`, `emitter`, `hir`, `ir`, `isa`, `kir`,
  `lir`, `mir`, `object`), and **1** retired `math.fab` (rejected with `E1873`
  on public import and excluded from `faber doc norma`). Imports accept both
  `faber:<module>` and the `norma:<module>` alias, using English module names in every locale;
  use `faber doc norma` / `faber doc faber:<module>` to inspect live APIs.
  Native I/O leaves live in `crates/faber-leaf`; proof packages live in
  `corpus/norma/`. Compiler-owned receiver intrinsics live in
  `crates/radix-intrinsics/src/`.
- **Norma naming:** Follow one stem per operation; mirror neighboring members
  in `native/norma/src/` rather than inventing `Async`/`Stream` English
  suffixes.

## Reader-locale and format contract

Every source file gets its reader `LocalePack` before lexing, per file:
explicit override (`check --locale`, `convert --from`), then file frontmatter
`locale`, then package manifest `[locale]` (legacy alias `[reader]`), then
product default `en`. `faber convert --to <LOCALE>` selects only the target
pack. `--locale` (code) and `--diagnostics-locale` (messages) are independent.
`faber format` and `faber convert` are report-only by default (`--write` writes
changed files; exit `0` clean, `1` drift, `64` usage). Format styles are
mutually exclusive: `preserve` (default), `--common`, `--canonical`, and
`--compact`, with optional `--width N` wrapping. Package file selection lives
in `crates/radix-program/src/source_files.rs`, embedded pack loading in
`crates/faber/src/package/locale.rs`, and the Faber re-emit entry in
`crates/radix-module/src/driver/faber_format/compile.rs`.

## Diagnostics

Diagnostics are identified by flat `[EWI]nnnn` code (`E0001`–`E9999`,
`W0001`–`W9999`, `I0001`–`I9999`) and named arguments, never by prose. Adding a
diagnostic requires:

1. A registry entry in `crates/radix-diagnostics/src/registry.rs`,
2. A catalog entry in `crates/radix-semantic/src/catalog*.rs`, and
3. Message and help rows in `locale/{en,la}/pack.toml` (`[diagnostics.<CODE>]`).

Enforced by `crates/radix-module/src/*_pack_completeness_test.rs` and
`python3 scripta/check-diagnostic-registry.py`. Tests assert code and named
args; `non_renderer_tests_do_not_assert_diagnostic_text`
(`crates/radix-hygiene/tests/scanner.rs`) rejects tests matching diagnostic
prose.

## Corpus and the public suite

- `corpus/reference/<kind>/<term>/<name>.fab`: single-file exempla with
  `+++ toml` frontmatter (`embed`, `term`, `explains`, `kind`, `grammar`,
  `category`, `summary`, `syntax`, `related`, `locale`) and a
  `+++ text stdout` golden. Public entries under `reference`, `norma`, and
  `product` opt into the binary's embedded corpus via `embed = true` (or
  `explains = [...]`), collected by `crates/faber/build_support/corpus_embed.rs`
  (public-path policy in `scripta/public-paths.txt`). Each `faber explain` term
  has exactly one owner.
- `corpus/product/<name>/`: multi-file packages with `faber.toml`.
- Every suite directory under `corpus/` has a `corpus.toml` (core suites:
  `reference`, `product`, `behavior`, `device`, `norma`, plus specialized
  suites; see `corpus/README.md`). Cases are auto-discovered; targets refuse
  unsupported constructs by name (`refused`), distinct from `fail`.

```bash
faber corpus list --category arithmetic --json
faber corpus search <query> [--diagnostic E0297] [--reject]
faber corpus show <id> [--locale la]
faber corpus emit <id> --target <target>
faber corpus run [--target clif-jit] [--filter <substring>]
faber corpus corpus/reference --target clif-jit
faber corpus corpus/reference --target roundtrip
faber corpus corpus/reference/<kind>/<term>/<name>.fab
```

Run logs are JSONL and large — redirect to a file and parse them rather than
printing raw logs. For multi-target sweeps, use `./scripta/corpus-legs` and
`python3 scripta/corpus-legs-compare.py`.

To add a reference exemplar:
1. Write `corpus/reference/<kind>/<term>/<name>.fab` with `+++ text stdout`
   (or `diagnostics = ["E####"]` and `[case.expect] check_only = true` for
   negative exempla).
2. No manual registration is needed; run `--target clif-jit` and
   `--target roundtrip` with `--filter <term>`.

## Compiler rules

- **Grammar is law:** Check `grammar/sources/source.fg` and the nearest
  `corpus/` exempla before inventing a rule. Preserve explicit syntactic
  distinctions in the AST.
- **Recover cleanly:** Malformed input yields diagnostics and forward motion,
  never a panic or hang.
- **Hygiene budgets:** Each crate's `hygiene.toml` sets monotonic ceilings for
  `unwrap`, `expect`, `panic!`, `todo!`, and requires companion `_test.rs`
  files (never inline `#[cfg(test)] mod tests`). Enforced workspace-wide by
  `cargo test --locked -p radix-hygiene --test workspace_budgets`. Lowering a
  budget is welcome; raising one needs a stated reason.
- **Fix the phase that is wrong:** A later phase compensating for an earlier
  phase is a defect.
- **Destination-owned numeric semantics:** Host integer arithmetic widens
  across exact power-of-two static containers (`u64 + u64 → u128`,
  `u64 - u64 → i128`; `inf` lifts static bounds; device kernels stay within 64
  bits), applying `wrapping`, `saturating`, or `trapping` once at the store.
  Host float expressions compute in `f64` via `float_widen`
  (`crates/radix-semantic/src/passes/float_widen.rs`) and round once at the
  store (literal-only trees fold exactly via `float_literal_fold`). Kernels on
  every device (including CPU) round floats at declared width per operation
  (`--deterministic` pins defined fold order and forbids FMA contraction); test
  kernel float outputs within tolerance rather than byte-comparing against host
  values. See `docs/design/numeric-model.md`.
- **`size` invariants:** `size` is the exact naturals including zero. Runtime
  `signed` → `size` conversion requires an explicit checked lift
  (`let size N ← n` or `size n` in a tensor extent), never an implicit bare
  identifier; `const size N = 64` is compile-time. See
  `corpus/reference/concept/size-law/size-law.fab`.
- **Kernel heads & target refusals:** Canonical kernel head is `kernel` (la
  `nucleum`); legacy `@ kernel fn` remains accepted and preserved unless
  explicitly normalized. A target that cannot express a feature refuses it by
  name rather than narrowing the language.
- **Self-containment:** Nothing in the tree reads or writes outside the
  repository root (`../`), hard-codes home paths, or lets compiler crates
  depend on `runtime/*` (checked by `./scripta/check-radix-self-contained`).
- **Backend tests live with their backend:** Keep backend-owned proofs in the
  owning crate, never hidden behind `#[cfg(feature = "...")]` in facade crates.
- **Scope discipline:** Keep changes focused on what the behavior requires;
  never weaken tests or checks to get green. When prose disagrees with live
  code, code wins — fix the prose.

## Code standards

- Doc-comment tags record why code exists: `GRAMMAR:`, `WHY:`, `EDGE:`,
  `TARGET:`, `PERF:`.
- Comments explain why, not what. Prefer guard clauses.
- Proof-surface `match` arms are exhaustive and explicit; match arms route and
  delegate nontrivial work to named helpers.
- Tests live in dedicated companion `*_test.rs` files, not inline test modules
  (enforced by `./scripta/check-unwired-tests` and `radix-hygiene`).

## Complexity & file-size hygiene

- **Complexity hotspots (`./scripta/hotspots`):** Zero-compile analyzer
  combining `cognitive`, `nesting`, `churn`, `state-machine`, `provability`,
  and `files` lenses (`--core`, `--crate <name>`, `--diff <spec>`, `--brief`,
  `--format json`). `--lens state-machine` and `--lens provability` need only
  Python 3; function/file complexity lenses require `rust-code-analysis-cli`.
- **Rust file-size hygiene (`./scripta/check-file-hygiene`):** Tracks `.rs`
  LOC on a 4-tier scale (test files get a 2× multiplier): Green `<500`
  (`<1,000` test), Yellow `500–999`, Orange `1,000–1,999`, Red `≥2,000`
  (`≥4,000` test, ratcheted in `scripta/check-file-hygiene.allow`). Run
  `./scripta/check-file-hygiene --by-crate` to inspect and `--lower` after
  splitting red files.

## Refusal & control-flow invariants

- **Refusal boundaries:** Prefix `static` declarations (`E0319`/`E0320`;
  postfix `static` / `generis` is the allocation-free callable modifier),
  runtime `const` (`E0310`), `var` (`E0324`), missing binding type (`E0288`),
  `const`/`ref` binders (`E0286`/`E0304`), `ref` fields (`E0305`), missing
  field modifier (`E0295`), and `match` over open scrutinees (`E0870`).
- **`for`-head termination guards (`while` / `until`):** `itera_stmt` accepts
  at most one `while` (`dum`) or `until` (`donec`) termination guard ahead of
  at most one `if` (`si`) filter on single-clause and lockstep `with` heads
  (`E1766`–`E1771`, `E1823`–`E1828`). AST (`ForGuard`/`ForGuardPolarity`) and
  HIR (`HirLoopGuard`/`HirLoopGuardPolarity`) preserve polarity verbatim;
  non-Faber HIR source emitters materialize both via
  `radix_codegen_shared::for_guards::materialize_for_guards`.
- **Eligibility scopes (`do eligible` / `fac idonea`):** Occupies the `do`
  modifier slot alongside `all`, `batch`, and `device`. Marks a breakable body
  whose execution permission applies to synchronous callees and restores on
  every exit, independent of deferred faults (`all`, `batch`, `device`).

## Language-change checklist

When changing language surface or semantics, touch as applicable:

1. `grammar/sources/` (regenerate `grammar.jsonl` via
   `python3 scripta/grammar-pipeline.py --emit`; never hand-edit).
2. `corpus/` exempla (`+++ text stdout` goldens and negative `diagnostics` cases).
3. Locale packs `en` and `la` together (prune retired keys with
   `python3 scripta/locale-pack-tool.py prune --all --write`).
4. Formatter round-trip in `crates/radix-hir-faber` (`--target roundtrip`).
5. `skills/faber/`, `skills/release/`, and `skills/faberlang/`. Apply the
   clean-break rule in user-facing skills: document current state only, never
   append retired-form history.

## More documentation

https://faberlang.org hosts the public guide, reference, targets, and release
notes (`https://faberlang.org/llms.txt` for LLM indexing). When the site and
this repository disagree, this repository is the source of truth.

## References

- `references/source-map.md` — first stops per subsystem, lookup and grep hints
- `references/compiler-work.md` — parser, AST, diagnostics, and lowering workflow & fan-out caveats
- `references/naming.md` — Seam 2 Latin/English architectural wall, rules R1–R7, live `radix-hygiene` ratchets
- `references/corpus-triage.md` — iterative corpus failure bucketing, reproduction, and issue filing
- `references/hir-source-naming.md` — unconditional `p_`/`l_` HIR source binding prefixes and readability rules
- `references/compiler-source-presentation.md` — charters, roadsigns, rationale comments, and `.fab` doc headers
- `references/whitepaper.md` — technical paper thesis, structure, peer comparisons, and reproducible empirical receipts

Read only the reference the task needs, then inspect the live paths.
