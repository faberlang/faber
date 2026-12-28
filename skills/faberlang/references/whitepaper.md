# Whitepaper Reference

Use this reference when authoring, updating, or auditing academic-oriented
LaTeX technical papers for Faber (hosted canonically as the numbered paper
series under `papers/` in `faberlang/proof`, governed by
`proof/skills/papers/SKILL.md`). Do not treat a technical paper as a
LaTeX-formatted README, quickstart, or syntax manual: its job is to state a
clear language-design thesis, present the formal and architectural model, and
back every claim with reproducible empirical evidence from the live
repositories.

## Write for an outside reader

The reader is a programming-languages or systems researcher who has never used
Faber. Describe what Faber is and does now.

- **No rebuttals of positions the reader does not hold.** Don't write "Faber is
  not X" to correct a belief only an insider or an agent could have. State what
  it is.
- **No internal history.** Leave out earlier designs and prototypes, retired
  keywords and operators, renamed features, "legacy" forms, and diagnostics that
  only announce a retirement.
- **No internal process references.** Don't cite internal rulings, coordination
  handles, or internal discussions. State the rule itself.
- **Only implemented behavior.** Describe a feature only when the compiler at
  the pinned snapshot accepts and runs it (a `faber check` / `faber run` probe
  or a passing `corpus/` case). Ruled-but-unbuilt language changes, planned
  features, roadmaps, and "in progress" lists stay out entirely, however settled
  the design. Current limitations of implemented features belong in the
  limitations section, stated as facts, without promises of future work.
- **No issue or PR numbers.** Readers outside the project cannot open them.
  Describe the feature, fix, or limitation itself.
- **Contrast only with tools the reader knows** (PyTorch, JAX, Rust, CUDA,
  Triton, Halide, Mojo, Zig, Ada/SPARK), and only where the contrast explains a
  design choice.
- **No stale Faber version assumptions.** Identify the snapshot by the `faber`,
  `gradus`, and `proof` commit SHAs plus the build date, and each measurement by
  its date and commit. Versions of third-party baselines (MLX, Numba, NumPy,
  LLVM) stay, since comparisons cannot be reproduced without them.
- **Dating evidence is fine.** "An earlier measurement" or a dated sweep says
  when a number was taken; that is evaluation hygiene, not history.

The traps in the next section are for you, the writer. They say what not to
believe while researching. They are not material for the paper: never turn one
into a sentence.

## Ground-truth rule & known doc-lag traps

Always verify language, compiler, library, and benchmark facts against the live
code before writing or updating prose:

- **Language & compiler (`faber`):** `crates/faber/Cargo.toml` (default
  features and shipped targets), `crates/faber-bundle/Cargo.toml`,
  `emitters/faber.toml`, `emitters-rs/`, `emitters-gen/`,
  `grammar/sources/source.fg`, `corpus/`,
  `corpus/reference/measurement/compat/*.json`, `docs/design/`, and crate
  charters (`crates/radix-hir/src/lib.rs`, `crates/radix-air/src/lib.rs`,
  `crates/radix-mir/src/lib.rs`, `crates/radix-lir/src/lib.rs`,
  `crates/radix-kir/src/lib.rs`, `crates/radix-semantic/src/passes/mod.rs`).
- **ML / autograd library (`gradus`):** live `gradus/src/` (especially `gradus/src/quant/` and
  `gradus/src/model/`), `gradus/exempla/`, `gradus/docs/benchmark-method.md`, and `gradus/bench/baselines/`.
- **Real-world workloads & benchmarks (`proof`):** live `simulations/`,
  `workloads/`, `training/`, `inference/`, `bench-gpu/`, `stencil/`, `bench/`,
  and structured receipt outputs (`faber perf --json`).

Watch out for four ground-truth traps:

1. **Stale prose in READMEs and CLI notes:** Describe the live build from
   `crates/faber/Cargo.toml` (`default = ["run", "prebuilt-clif-runtime",
   "hir-faber", "hir-fhir"]`, where `run` includes Cranelift host JIT/AOT,
   CPU/Metal/CUDA/AMD device runtimes, and `proba`) and
   `crates/faber-bundle/Cargo.toml` (in-process composition of `emitters-rs/*`
   and Stage-2 `emitters-gen/*` alongside standalone plugin discovery).
2. **`gradus/README.md` vs. live `gradus/src/`:** Always check `gradus/src/quant/`
   and `gradus/exempla/` directly for resident device quantization formats and
   model workloads rather than relying on older README summaries.
3. **Ruled is not implemented:** A design decision or open issue does not mean a
   feature has landed on `main`. Decide from the compiler: probe with
   `faber check` / `faber run` and look for a passing `corpus/` case.
4. **Exact measurement & manifest paths:** Target compatibility JSONs in `faber`
   live under `corpus/reference/measurement/compat/*.json`.

## Core thesis and five design pillars

Frame technical papers around Faber's actual point in the programming-language
design space:

> *Faber is a mathematically regular, native-and-kernel-first language designed
> for an LLM-authored, human-reviewed workflow—combining exact
> destination-policy numerics, compiler-tracked local static facts, scoped
> compile-time policy generics, and a five-IR + virtual-ISA compilation
> pipeline to eliminate hand-rolled host, GPU, and ML boilerplate without
> sacrificing mechanical legibility or fail-closed safety.*

Anchor the narrative in five interlocking pillars:

1. **LLM-authored, human-reviewed ergonomics**
   - Mechanical, fail-closed grammar with structured `[EWI]nnnn` diagnostics and
     canonical formatting (`faber format --common | --canonical | --compact`).
   - Type-first declarations (`signed count`, `fn f(string name) → signed`),
     one-sign-one-job directional glyphs (`=` compile-time/structural, `←`
     runtime store/rebind, `↤` conversion-directed store, `↞`/`↠` shaped
     elementwise casts, `⇇` in-place copy-into / sink delivery, `↢` await-bind,
     `→` return, `⇥` recoverable error exit, `⊥` inline fallback, `∴` compact
     closure/reduction body), localized conditionals (`when … then … else`),
     ordering glyphs `≺`, `≻`, `≼`, `≽` (ASCII `<`/`>` reserved for generics),
     explicit ownership/access markers (`let`, `mut`, `ref`, `own`, `copy`),
     scoped `arena` functions/methods, and distinct type hole `_` vs. positional
     name hole `?`.
   - **14 sealed single-locale syntax packs** (`ar`, `de`, `en`, `es`, `fr`,
     `he`, `hi`, `la`, `pt-BR`, `ru`, `th-TH`, `vi`, `zh-Hans`, `zh-Hant` — 2
     core + 12 translated in `locale/registry.toml`): one canonical AST/IR,
     lossless surface conversion via `faber convert --to <locale>`, and
     locale-independent `[EWI]nnnn` diagnostic identity with zero cross-locale
     leakage inside a file (`E0438`).

2. **Five-IR + Virtual ISA native, mathematical, and kernel-first architecture**
   - Shared frontend (`radix-lexer`, `radix-parser`, `radix-syntax`,
     `radix-semantic`) producing **HIR** (schema `169` + frozen Format-2
     `[2, 0]` keyed wire spec), feeding HIR source emitters (`radix-hir-faber`,
     `emitters-rs/{c,go,python,rust,swift,ts}`, and HIR `emitters/*` including
     `emitters/wasm`, `emitters/wgsl`, `emitters/fortran`, `emitters/haskell`
     plus Stage-2 `emitters-gen/*`) and four lower/side IRs:
     - **AIR** (*above* MIR, `crates/radix-air`, schema `1`): pure-functional
       value graph for compile-time reverse-mode automatic differentiation
       (generated VJP companion functions, no runtime tape) and fusion,
       re-lowering to MIR via `radix-air-bridge` or emitting StableHLO via
       `emitters/stablehlo`.
     - **MIR** (`crates/radix-mir`, `crates/radix-mir-lower`, schema `2` / arena
       schema `4`): host/device mid-level IR feeding the default Cranelift host
       JIT/AOT backend (`crates/radix-mir-clif` with explicit root arena and
       pooled child `arena` frames in `runtime/clif`), portable FMIR
       (`crates/radix-mir-fmir`), LIR lowering, and KIR lowering.
     - **LIR** (*below* MIR for host/CPU/Wasm, `crates/radix-lir`,
       `crates/radix-lir-lower`, schema `1`, 8-byte canonical pointers): typed
       SSA CPU IR consuming `MirValidationContext::proven_int_ranges` via
       `crates/radix-lir-lower/src/proven_range.rs` to elide overflow,
       division/modulo, shift, and bounds checks, feeding `emitters/llvm`
       (opt-in LLVM 18+ `-O3`/ThinLTO backend), `emitters/isa` /
       `emitters-gen/isa`, `emitters/wasm32`, `emitters/aarch64`, and
       `emitters/x86_64` via the 30-module pure-Faber virtual ISA **`norma:isa`**
       and zero-dependency **`norma:object/{macho,elf,coff}`** writers.
     - **KIR** (*below* MIR for compute kernels, `crates/radix-kir`,
       `crates/radix-kir-lower`, schema `1`): typed, structured kernel IR
       targeting Apple Metal MSL (`emitters-rs/metal` and pure-Faber
       `emitters/metal`), NVIDIA CUDA direct PTX (`emitters-rs/cuda` and
       pure-Faber `emitters/cuda`, direct text without LLVM/clang), AMD LLVM GPU
       IR (`emitters-rs/amd/crates/radix-kir-llvm`) and direct AMDGCN gfx942
       HSACO (`emitters-rs/amd/crates/radix-amd-gfx942` + `radix-amd-hsaco` via
       `emitters-rs/amd`), and the Cranelift CPU device (`crates/radix-kir-clif`,
       running the same KIR on CPU as GPUs). WebGPU WGSL is implemented as a
       pure-Faber emitter (`emitters/wgsl` + Stage-2 `emitters-gen/wgsl`).
   - First-class kernel semantics in KIR: `Determinism::Bounded` vs.
     `Determinism::Deterministic`, precision tiers (`default`, `relaxed`,
     `unsafe`), explicit fold/scan order (`Defined` vs. `Target`), native
     register matrix-tile fragments, shared-input `f32`/`f16`/`bf16` GEMV
     fusion, steady-loop zero-allocation GPU dispatch (`SteadyProbe`), and
     multi-node `DeviceMesh` cluster execution.
   - Structural oracle independence: `radix-air-oracle`, `radix-air-nodes`,
     `radix-kir-oracle`, and `radix-lir-oracle` (depending on `radix-lir`
     alone) are prevented by the Cargo dependency graph from importing
     production lowering or bridge crates.

3. **Exact mathematical numerics**
   - **"Math in the ether" with destination-owned store policies:** host integer
     arithmetic widens across exact power-of-two static containers (`u64 + u64 →
     u128`, `u64 - u64 → i128`; `unsigned` encodes a non-negative domain
     invariant; `inf` lifts static bounds; device kernels stay within 64 bits).
     Host floats widen to `f64` via
     `crates/radix-semantic/src/passes/float_widen.rs` and round once at the
     store (literal trees fold exactly via `float_literal_fold`), while kernels
     round at declared lane width per operation. `trapping`, `saturating`,
     `wrapping`, and interval ranges govern stores and explicit conversions.
   - **Parameterized binary floats (`float[S, E, M]`):** uniform IEEE-754
     (`M ≥ 1`) and OCP exponent-only (`M = 0`, e.g. `UE8M0` as
     `float[0, 8, 0]`) formats with `f16`/`bf16`/`f32`/`f64` aliases, static
     `size` generics over `E` and `M`, and single-rounded `.ldexp(k)`.
   - **First-class `complex<T>` (`cf32`, `cf64`)**, strict separation of raw
     bits (`b8`–`b64`) from numeric integers (`uN`/`iN`) with explicit
     endianness (`via le | be`), arbitrary-precision `inf`, and fixed-point
     decimal `d64`.

4. **Compiler-tracked static facts (local proofs without SMT unpredictability)**
   - **Unified flow-sensitive range and null narrowing
     (`crates/radix-semantic/src/passes/typecheck/flow_range.rs`):** tracks
     bounded symbolic intervals over mutation-versioned `LiveLength`, immutable
     `Binding`, and tensor `Axis`, discharging failable `at`/`slice` handlers,
     lowering proven accesses to `ProvenIndex`, and feeding
     `MirValidationContext::proven_int_ranges` →
     `crates/radix-lir-lower/src/proven_range.rs` for LIR overflow, div/mod,
     shift, and narrowing-check elision.
   - **Static thread/lane independence
     (`crates/radix-semantic/src/passes/thread_independence.rs`):** tracks
     storage roots through aliases, slices, and transposes over affine
     coordinates to certify parallel lane ownership and deterministic
     lowest-failing-lane error delivery.
   - **Automatic kernel-helper eligibility inference
     (`crates/radix-semantic/src/passes/kernel_eligibility.rs`):** proves
     ordinary synchronous functions/methods device-eligible transitively without
     manual `__device__` boilerplate.
   - **KIR static lattices (`crates/radix-kir`):** interval analysis, alignment
     facts (`AlignFact`), and a three-point uniformity lattice (`uniform`,
     `subgroup-uniform`, `varying`) statically proving barrier deadlock-freedom.

5. **Boilerplate elimination and Tier-1 consistency**
   - **Compile-time policy generics (`<via V>`, scoped `<via P ∈ Domain>`):**
     dedicated `via` parameter slot monomorphizing policy forwarding.
   - **Direct mathematical and shaped-tensor vocabulary:** rank-dispatched
     inner product (`⋅`, zero implicit broadcasting), Hadamard (`⊙`/`⊘`), outer
     product (`⊗`), shaped casts (`↠`/`↞`), `.scaled()`, `.dot4()`, `.routed()`,
     extrema (`⊔`/`⊓`), transpose (`⊺`), fused shaped comparisons
     (`⊏ ⊑ ⊐ ⊒`), set/range inclusion (`⊂ ⊆ ⊃ ⊇`), shifted stencil views
     (`shift(...).edge<via wrap|clamp>()`), `.topk<size K>()`, `.argsort()`,
     `.logsumexp()`, `.cross_entropy()`, and DL ops (`.rope`, `.softmax`,
     `.attention`, `.rms_norm`, `.layer_norm`).
   - **Orthogonal surface:** `and` vs. `with` vs. `carry`; `_` vs. `?`; 5
     implicit-prelude fault unions; unified `for` loop surface.

## Standard document structure (about 20–26 pages)

Follow the standard programming-languages technical-report arc
(`\documentclass[acmsmall,screen,nonacm]{acmart}` single-column preprint):

1. **Title, Live Metadata Stamp & Abstract** — Stamp `\FaberGitSha`,
   `\GradusGitSha`, `\ProofGitSha`, and `\BuildDate`; ~180-word abstract.
2. **Introduction & Motivating Example (`01-introduction.tex`)** — Compact,
   verified Faber kernel + host driver + 5 crisp contributions.
3. **Design Philosophy & Surface Semantics (`02-philosophy.tex`)** — Directional
   glyphs, bindings/holes/ownership, absence/indexing/`⇥` errors, and sealed
   multi-locale syntax (including a side-by-side `en` / `faber convert --to la`
   figure).
4. **Formal Language Core (`03-formal-core.tex`)** — Auto-extracted EBNF from
   `grammar/sources/source.fg`, destination-policy numerics, and concise
   inference rules.
5. **Compiler Architecture & Static Facts (`04-architecture.tex`)** — Crate LOC
   table, five-IR + `norma:isa` diagram with Cargo-isolated oracles, static-fact
   passes, root/scoped arena and steady-loop GPU memory lifecycle, and live
   target capability matrix.
6. **Differentiable Programming & Boundary Law (`05-differentiable-ml.tex`)** —
   Ownership boundary (`gradus` device-neutral ML semantics vs. `faber`
   validation/AD/lowering vs. host physical residency with zero silent CPU
   fallback), compile-time VJP companions, and resident quantization.
7. **Evaluation (`06-evaluation.tex`, RQ1–RQ4)** — Empirical evidence driven
   strictly by reproducible receipts.
8. **Comparative Analysis & Related Work (`07-related-work.tex`)** —
   Architectural feature matrix against Mojo, Triton, Halide, Futhark, JAX,
   Dex, Rust, Zig, and Ada/SPARK using `\texttt{●}` / `\texttt{◐}` /
   `\texttt{○}`, explicitly noting where peer ecosystems outperform Faber.
9. **Limitations & Threats to Validity (`08-limitations.tex`)** — Separate
   **Hardware-Executed** vs. **Compile-Verified / Structural** claims; state
   current bottlenecks honestly with no roadmap or promises.

## Empirical evaluation and three-repo receipt sources

| Research Question | Primary Evidence Source | Concrete Metrics & Artifacts |
| --- | --- | --- |
| **RQ1: Completeness, multi-target parity & determinism** | `faber` (`corpus/reference/measurement/compat/*.json`, `faber targets`, `faber corpus --target clif-jit --device cpu\|metal\|cuda\|amd`, `docs/design/llvm-benchmark-report.md`) | Conformance lowerability across targets; subsystem LOC; cross-device numerical parity vs. `--deterministic` bit-identity; `ProvenIndex` & LIR `proven_range` speedups. |
| **RQ2: Abstraction tax of high-level math & compiler AD** | `proof/training/` & `proof/inference/` | Paired `-ad` vs. `-hand` and `-expr` vs. `-reduce` vs. `-lane` slope ratios; MLX/llama.cpp ceiling ratios and decode/prefill GB/s & GFLOP/s. |
| **RQ3: Head-to-head external competitiveness** | `proof/bench-gpu/` & `proof/bench/` | `faber perf --json` / `--report` vs. cached Numba, NumPy, SciPy: median, p10/p90, worker scaling, GPU `--stats-file` launch time, startup vs. compute split. |
| **RQ4: Real-world generality & ML library scale** | `proof/simulations/`, `proof/workloads/`, `gradus` | Cross-device simulation oracle checks, systems workloads, and `gradus` resident quantization baselines per `gradus/docs/benchmark-method.md`. |

### Measurement rigor rules

- Report **hardware, OS, compiler commit, power/load preflight (`--require-host`),
  warmups, repetitions, and dispersion** (median + p10/p90 or min–max). Never
  mix battery runs with AC baselines, and pass `--no-ir-cache` for cold compile
  timings.
- Clearly separate **hardware-executed** results from **compile-verified /
  structural** contracts, and report observed cliffs intact with root causes.

## Paper series layout (`proof/papers/`) and build invariants

The technical paper series lives in `proof/papers/`:

- **Published / active directories:** `00-introducing-faber/` through
  `05-four-purpose-built-irs/` and `07-destination-owned-numerics/` through
  `11-binary-is-the-documentation/` (`06` and `12`–`15` are reserved in
  `proof/papers/README.md`).
- **Governance & tooling:** governed by `proof/skills/papers/SKILL.md`. Each
  paper directory owns `main.tex`, `sections/`, `examples/`, `data/`,
  `reviews/`, and its reproducible build driver `papers/<paper-dir>/scripta/build`
  (shared GitHub Pages assembly lives in `proof/papers/scripta/assemble-pages.py`).
  Keeping papers in `proof/` keeps `faber/` strictly self-contained.

### Mandatory LaTeX, `.fab` verification, and hygiene invariants

1. **Use Tectonic, LuaLaTeX, or XeLaTeX with `fancyvrb` + `JuliaMono` (never `pdflatex` or `listings`):**
   - `listings` mangles UTF-8 Faber glyphs; use `fancyvrb` (`\VerbatimInput` /
     `\begin{Verbatim}`) with `fontspec` loading `JuliaMono`. Route every
     inline Faber glyph and `\texttt{●}`/`\texttt{◐}`/`\texttt{○}` through
     `\code{...}`.
   - Compile in a temp dir (`mktemp -d`) with `--keep-logs` and fail on
     `Missing character: There is no` or undefined citations/references.
2. **Single-column `acmart` typography discipline:**
   - Give `\code{...}` breakable underscores and keep `.fab` listings at natural
     width (~95 cols; ~48 cols per half in side-by-side `en`/`la` `figure*`).
   - Re-check cited listing line numbers after any edit. Wrap wide figures or
     tables in `\fitwidth{...}` (never `\resizebox`), and omit trailing periods
     inside `\paragraph{Title}`.
3. **Verify every `.fab` listing with the right compiler route:**
   - Never hand-copy `.fab` code into `.tex` prose. Keep every example in one
     sealed locale (generate non-`en` twins with
     `faber convert <en.fab> --to la --stdout`).
   - Verify AIR files with `faber check --target mir` and
     `faber run --device cpu`; kernel files with `faber check` and
     `faber run --device cpu`; host files with `faber check` and `faber run`.
4. **Enforce `proof/scripta/check-public-hygiene` on every build:**
   - `proof` is public: strip internal hostnames, local absolute paths, private
     repo details, and scratch artifacts; sanitize raw receipt `host` strings to
     hardware descriptions; run Python build helpers with `-B`.
5. **Macro-drive counts & respect repo boundaries:**
   - Use generated macros (`\CorpusCount{}`, `\FaberProdLoc{}`,
     `\GradusQuantFormatCount{}`) rather than hardcoded integers in
     `sections/*.tex`, and keep `faber/` strictly self-contained.

## Fast checklist before updating a paper

- Did every capability claim verify live code (`faber check` / `faber run` or a
  passing `corpus/` case) rather than stale READMEs or issue labels?
- Do all `examples/*.fab` files pass their check/run route in one sealed locale,
  with cited line numbers verified?
- Did `papers/<paper-dir>/scripta/build` pass with zero `Missing character`
  warnings, zero undefined refs, zero `Overfull \hbox`, and
  `check-public-hygiene: clean`?
- Are hardware-executed results separated from compile-verified/structural
  claims, with zero unimplemented features or roadmap promises?
- Is the prose written strictly for an outside reader: no rebuttals, no internal
  history or rulings, and no issue/PR numbers?
