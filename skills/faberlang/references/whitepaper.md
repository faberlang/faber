# Whitepaper Reference

Use this reference when authoring, updating, or auditing the living academic-oriented LaTeX whitepaper for Faber (hosted canonically at `paper/` in `faberlang/proof`). Do not treat the whitepaper as a LaTeX-formatted README, quickstart, or syntax manual: its job is to state a clear language-design thesis, present the formal and architectural model, and back every claim with reproducible empirical evidence from the live repositories.

## Write for an outside reader

The reader is a programming-languages or systems researcher who has never used Faber. Describe what Faber is and does now.

- **No rebuttals of positions the reader does not hold.** Don't write "Faber is not X" to correct a belief only an insider or an agent could have. State what it is.
- **No internal history.** Leave out earlier designs and prototypes, retired keywords and operators, renamed features, "legacy" forms, and diagnostic names that only announce a retirement (`*_retired`).
- **No internal process references.** Don't cite operator rulings ("Ruling 51", "Ruling 2026-11-21"), coordination handles, or internal discussions. State the rule itself.
- **Only implemented behavior.** Describe a feature only when the compiler at the pinned snapshot accepts and runs it (a `faber check` / `faber run` probe or a passing `corpus/` case). Ruled-but-unbuilt language changes, planned features, roadmaps, and "in progress" lists stay out entirely, however settled the design. Current limitations of implemented features belong in the limitations section, stated as facts, without promises of future work.
- **No issue or PR numbers.** Readers outside the project cannot open them. Describe the feature, fix, or limitation itself ("a later fix that preserves guarded loop counters during KIR legalization", not "#5581").
- **Contrast only with tools the reader knows** (PyTorch, JAX, Rust, CUDA, Triton, Halide), and only where the contrast explains a design choice.
- **No Faber version numbers.** Nightly builds bump the version every day, so any version in the text is stale within a day. Identify the snapshot by the `radix`, `gradus`, and `proof` commit SHAs plus the build date, and each measurement by its date and commit ("the 2026-11-29 release sweep, radix commit `1c13ad768e`"). Versions of third-party baselines (MLX, Numba, NumPy) stay, since the comparisons cannot be reproduced without them.
- **Dating evidence is fine.** "An earlier measurement" or "the 2026-11-29 sweep" says when a number was taken; that is evaluation hygiene, not history.

The traps in the next section are for you, the writer. They say what not to believe while researching. They are not material for the paper: never turn one into a sentence.

## Ground-truth rule & known doc-lag traps

Always verify language, compiler, library, and benchmark facts against the live code and issue state before writing or updating prose:

- **Language & compiler (`radix`):** `crates/faber/Cargo.toml` (default features and shipped targets), `grammar/EBNF.md`, `corpus/`, `corpus/reference/measurement/compat/*.json` (target compatibility JSONs), `docs/design/`, crate charters (notably `crates/radix-kir/src/lib.rs`, `crates/radix-air/src/lib.rs`, and `crates/radix-semantic/src/passes/`), and `faberlang/radix` `language:ruled` GitHub issues.
- **ML / autograd library (`gradus`):** live `src/` (especially `src/quant/` and `src/model/`), `exempla/`, `docs/benchmark-method.md`, and `bench/baselines/`.
- **Real-world workloads & benchmarks (`proof`):** live `simulations/`, `workloads/`, `training/`, `inference/`, `bench-gpu/`, `stencil/`, `bench/`, and structured receipt outputs (`faber perf --json`, `scripta/corpus-ramp --json`).

Watch out for four specific ground-truth traps discovered in v1:

1. **Stale prose in READMEs and CLI notes:** Top-level READMEs and the `rust` row note in `faber targets` still describe an older, Rust-first toolchain. Don't inherit that positioning, and don't mention it in the paper. Describe the default build as it ships, from `crates/faber/Cargo.toml` `[features]`: `default` ships native Cranelift + GPU/device execution (`mir-clif`, `mir-metal`, `kir-ptx`, `device`, `device-runtime`, `hir-faber`), `hir-rust` is optional (`full-targets`), and `interpreter` is opt-in outside both `default` and `full-targets`.
2. **`gradus/README.md` vs. live `gradus/src/`:** Older `gradus/README.md` sections describe a CPU/`NumericBlock`-only posture, whereas live `gradus/src/quant/` and `gradus/exempla/` (`quant-corpus-*`, `qwen36-resident`, `flint-resident`, `training-bench-metal`) ship **39+ resident device quantization formats** executing directly from bit-packed `u32`/`u8` tensors with zero `f32` weight-matrix expansion.
3. **Ruled is not implemented:** A `language:ruled` label means the design is decided, **not** that it has landed on `main`, and an open issue can cover a feature that already works in part. Decide from the compiler, not the label: probe with `faber check` / `faber run` and look for a passing `corpus/` case. What the compiler accepts and runs may be described; everything else stays out of the paper (for example `match P` policy dispatch, `<via V>` inside `reduce/scan/sort/↦ via` heads, `.rope`/`.softmax`/`.attention<via causal>`, and `for ... until`, until each works).
4. **Exact measurement & manifest paths:** Target compatibility JSONs in `radix` live under `corpus/reference/measurement/compat/*.json` (not `corpus/measurement/`); in `proof/bench-gpu/`, scenario timing manifests live in either `case.toml` (`[perf]`) or `perf.toml` (validated by `proof/scripta/check-bench-gpu-manifests`).

## Core thesis and five design pillars

Frame the whitepaper around Faber's actual point in the programming-language design space:

> *Faber is a mathematically regular, native-and-kernel-first language designed for an LLM-authored, human-reviewed workflow—combining exact destination-policy numerics, compiler-tracked static facts, scoped compile-time policy generics, and a four-IR compilation pipeline to eliminate hand-rolled host, GPU, and ML boilerplate without sacrificing mechanical legibility or fail-closed safety.*

Anchor the narrative in five interlocking pillars:

1. **LLM-authored, human-reviewed ergonomics**
   - Every surface decision optimizes for fast, local human code review while giving automated authors a mechanical, fail-closed grammar with structured `CODE:issue` diagnostics.
   - Type-first declarations (`int count`, `fn f(string name) → int`), one-sign-one-job directional glyphs (`=` compile-time/structural, `←` runtime store/rebind, `↤` conversion-directed store, `↞`/`↠` shaped elementwise casts, `⇇` in-place copy-into / sink delivery, `↢` await-bind, `→` return, `⇥` recoverable error exit, `⊥` inline fallback, `✓`…`✗` value conditional, `∴` compact closure/reduction body), ordering glyphs `≺`, `≻`, `≼`, `≽` (ASCII `<`/`>` are reserved for generic lists), explicit ownership/access markers (`let`, `mut`, `ref`, `own`, `copy`), distinct type hole `_` vs. positional name hole `?`, and canonical formatting (`faber format`).
   - **Sealed single-locale syntax packs** (`en`, `la`, `ar`, `hi`, `th-TH`, `vi`, `zh-Hans`, `zh-Hant`): one canonical Latin-keyed AST/IR, lossless translation via `faber convert --to <locale>`, and locale-independent diagnostic identity (`code` + `issue` + args) with zero cross-locale leakage inside a file (`PARSE040:wrong_locale_type`).

2. **Four-IR native, mathematical, and kernel-first architecture**
   - Shared frontend (lexer, parser, typecheck, semantic analyses, HIR) feeding **MIR** (native Cranelift host with an explicit root arena owned by `main`, portable FMIR images, plus optional HIR source emitters with injective `p_`/`l_` binding prefixes) and two opposite-direction side IRs:
     - **AIR** (*above* MIR): pure-functional value graph for compile-time reverse-mode automatic differentiation (generated VJP companion functions, no runtime tape) and fusion, including runtime-ID `gather`/`ScatterAdd` VJP with uniform fail-closed bounds faults.
     - **KIR** (*below* MIR): structured, typed Kernel IR (pure expressions, effectful statements) shared across 5 printers: Apple Metal (MSL), NVIDIA CUDA (direct PTX without LLVM, clang, or libdevice), AMD (AMDGCN LLVM), WGSL, and Cranelift CPU device (running the exact same KIR as GPUs).
   - First-class kernel semantics in KIR: explicit `Determinism::Bounded` vs. `Determinism::Deterministic` (bit-reproducible across partitions on one target), precision tiers (`default`, `relaxed`, `unsafe`), fold/scan order as explicit data (`Defined` 128-partial halving tree vs. `Target`), a single total-order combine law for ordered reductions across NaN and unseen states, native register matrix-tile fragments (`FragFill`/`FragLoad`/`FragStore`/`TileMma`) with explicit FMA fallback, and the `SessionKernelDispatcher` steady-loop zero-allocation promise (`R7`, enforced by `SteadyProbe`).
   - Structural oracle independence: oracle crates (`radix-kir-oracle`, `radix-air-oracle`, `radix-air-nodes`) are prevented by the Cargo dependency graph from importing lowering or bridge crates.

3. **Exact mathematical numerics**
   - **"Math in the ether" with destination-owned store policies:** integer arithmetic evaluates exact values inside `[-2^63, 2^64-1]` (and host floats widen to `f64` via `float_widen` and round once at the store, while kernels round at declared lane width per operation); `trapping`, `saturating`, `wrapping`, and interval ranges (`trapping<W, lo…hi>`, `saturating<W, lo‥hi>`, trapping on NaN) govern stores and explicit conversions only.
   - **Parameterized binary floats (`float[S, E, M]`):** uniform IEEE-754 (`M ≥ 1`) and OCP exponent-only (`M = 0`, e.g. `UE8M0` as `float[0, 8, 0]`) formats with `f16`/`bf16`/`f32`/`f64` as canonical aliases, static `size` generics over `E` and `M`, exact rational literal folding, and single-rounded `.ldexp(k)`.
   - **First-class `complex<T>` (`cf32`, `cf64`)** composing over signed binary float formats with Smith-scaled division, strict separation of raw bits (`b8`–`b64`) from numeric integers (`uN`/`iN`) with explicit endianness (`via le | be`), arbitrary-precision `inf`, and fixed-point decimal `d64`.

4. **Compiler-tracked static facts (local proofs without SMT unpredictability)**
   - **Unified flow-sensitive range and null narrowing (`flow_range.rs`):** tracks $O(1)$-join symbolic bounds over mutation-versioned `LiveLength`, immutable `Binding`, and tensor `Axis(AxisIdentity)`. Automatically discharges failable `at`/`slice` error handlers and lowers proven accesses to `ProvenIndex` so host and device bounds checks drop out without downstream passes re-proving facts.
   - **Static thread/lane independence (`thread_independence.rs`):** tracks storage roots through aliases, slices, and transposes over affine coordinates to certify parallel lane ownership and deterministic lowest-failing-lane atomic compare-exchange error delivery.
   - **Automatic kernel-helper eligibility inference (`kernel_eligibility.rs`):** proves ordinary synchronous functions and methods device-eligible transitively without manual `__device__` annotation boilerplate.
   - **KIR static lattices:** shared interval analysis, alignment facts (`AlignFact`) for wide vector loads, and a three-point uniformity lattice (`uniform`, `subgroup-uniform`, `varying`) statically proving barrier reachability and deadlock-freedom (rejecting barriers after non-uniform `Return` or `Fault` exits).

5. **Boilerplate elimination and Tier-1 consistency**
   - **Compile-time policy generics (`<via V>`, with scoped domains `<via P ∈ Domain>`, defaults, and subset checking):** dedicated `via` generic parameter slot after type and `size` parameters, monomorphizing policy forwarding and collapsing duplicate function families and copy-pasted kernel code.
   - **Direct mathematical and shaped-tensor vocabulary:** rank-dispatched inner product (`⋅` with zero implicit broadcasting), Hadamard ops (`⊙`/`⊘`), outer product (`⊗`), shaped conversions (`↠`/`↞`) with lazy MMA fusion, format-free lazy `.scaled()` contractions, `.dot4()`, MoE `.routed()` grouped contractions, lattice extrema (`⊔`/`⊓`), postfix rank-2 transpose (`⊺`), fused shaped-comparison reductions (`⊏ ⊑ ⊐ ⊒`), set/range inclusion (`⊂ ⊆ ⊃ ⊇`), shifted stencil views (`shift(...).edge<wrap|clamp>()`), `.topk<size K>()`, `.argsort()`, `.logsumexp()`, and integer-ID `.cross_entropy()`.
   - **Orthogonal surface:** distinct `and` (boolean), `with` (lockstep/multi-subject pairing), and `carry` (carried reduction); distinct type hole `_` vs. name hole `?`; implicit-prelude built-in fault unions with coded `ERRnnn` contracts; unified `for` loop surface.

## Standard document structure (about 20–26 pages)

Follow the standard programming-languages technical-report arc (`\documentclass[acmsmall,screen,nonacm]{acmart}` single-column preprint, the PACMPL format; currently 24 pages):

1. **Title, Live Metadata Stamp & Abstract** — Stamp `\RadixGitSha`, `\GradusGitSha`, `\ProofGitSha`, and `\BuildDate` in the subtitle (no Faber version); ~180-word abstract covering problem, core architecture, and headline empirical results.
2. **Introduction & Motivating Example (`01-introduction.tex`)** — The fragmentation problem across readable host code, native systems binaries, and differentiable GPU/ML kernels; one compact, verified Faber stencil kernel + host driver illustrating type-first clarity, stencil views, `ProvenIndex`, and multi-target lowering; 5 crisp bulleted contributions.
3. **Design Philosophy & Surface Semantics (`02-philosophy.tex`)** — "LLM writes, human reads", directional glyph table, orthogonal bindings/holes/acquisition, typed absence/three-tier indexing/`⇥` errors, and sealed multi-locale syntax (with a TikZ diagram and a full-width `figure*` pairing an `en` listing with its `faber convert --to la` twin).
4. **Formal Language Core (`03-formal-core.tex`)** — Auto-extracted canonical EBNF from `grammar/EBNF.md`, destination-policy numeric semantics, and concise inference-rule notation ($\Gamma; \Delta; \varepsilon \vdash e : \tau$) for failable calls/coalescing, versioned-length `ProvenIndex` discharge/invalidation, and policy-domain subset checking.
5. **Compiler Architecture & Static Facts (`04-architecture.tex`)** — Auto-generated codebase LOC table, four-IR TikZ diagram (`HIR` / `AIR` / `MIR` / `KIR` + Cargo-isolated oracles), static-fact passes, Cranelift root-arena and `SessionKernelDispatcher` steady-loop memory lifecycle, and live target capability matrix.
6. **Differentiable Programming & Boundary Law (`05-differentiable-ml.tex`)** — Three-way ownership boundary (`gradus` pure ML semantics vs. `radix` validation/AD/specialization vs. hosts physical residency/launch/readback with zero silent CPU fallback; `ENGINE001`/`ENGINE002`), compile-time VJP companion generation, policy/shaped-math boilerplate elimination, and `gradus` 39-format resident quantization.
7. **Evaluation (`06-evaluation.tex`, RQ1–RQ4)** — Empirical evidence driven strictly by reproducible receipts (see below).
8. **Comparative Analysis & Related Work (`07-related-work.tex`)** — Architectural feature matrix against peer languages plus narrative positioning.
9. **Limitations & Threats to Validity (`08-limitations.tex`)** — Two-tier verification table (**Hardware-Executed**, **Compile-Verified / Structural**), candid compiler/runtime bottlenecks stated as current facts, measurement threats to validity, and conclusion. No roadmap and no planned features.

## Comparative analysis guidelines

Position Faber against peer systems that overlap its real design axes—avoid generic syntax-checklist tables:

- **Kernel & GPU compilation:** Mojo, Triton, Halide, Futhark
- **Functional AD & shaped arrays:** JAX, Dex
- **Systems safety, memory lifecycle & explicit errors:** Rust, Zig
- **Ranged numerics & compile-time bounds proofs:** Ada / SPARK (contrasting Faber's predictable $O(1)$-join local-fact narrowing with external SMT verification)

Compare along architectural axes using `\texttt{●}` (full), `\texttt{◐}` (partial), `\texttt{○}` (none) with concise footnotes:
- Native host + GPU kernel compilation model (single-IR vs. four-IR, direct PTX/MSL/AMDGCN/CPU parity)
- Automatic differentiation mechanism (runtime tape vs. tracing JIT vs. compile-time IR companion)
- Numeric & precision model (destination-owned policies, parameterized `float[S, E, M]`, explicit determinism tiers)
- Static facts & bounds/uniformity verification (SMT vs. local flow facts + `ProvenIndex` + barrier uniformity)
- Compile-time policy specialization (`<via P>` vs. macros/comptime values/runtime flags)
- Device/host boundary discipline (implicit CPU fallback vs. fail-closed explicit boundary)
- Surface localization & structured diagnostics

Explicitly note where peer ecosystems currently outperform or out-mature Faber (e.g., overlapped GPU stream dispatch and FlashAttention kernel libraries in MLX/Triton/Mojo).

## Empirical evaluation and three-repo receipt sources

Organize the Evaluation section around explicit research questions, backed exclusively by reproducible, machine-generated receipts:

| Research Question | Primary Evidence Source | Concrete Metrics & Artifacts |
| --- | --- | --- |
| **RQ1: Completeness, multi-target parity & determinism** | `radix` (`corpus/reference/measurement/compat/*.json`, `faber targets`, `scripta/kernel-trace-compare`) | Conformance lowerability across targets; crate-level LOC across subsystems; cross-device numerical parity (`1e-6 * sum(\|x\|)` route agreement vs. `--deterministic` bit-identity across partitions); measured GPU speedup from `ProvenIndex` bounds-check discharge (`attention-forward-lane` $193\,\mu\text{s} \to 121\,\mu\text{s}$). |
| **RQ2: Abstraction tax of high-level math & compiler AD** | `proof/training/` (58+ paired rungs) & `proof/inference/` (17+ SmolLM2-360M rungs) | Paired **`-ad` vs. `-hand`** and **`-expr` vs. `-reduce` vs. `-lane`** marginal slope ratios via `scripta/corpus-ramp --json`; MLX ceiling ratios via `scripta/training-ceiling`; SmolLM2 decode/prefill GB/s and GFLOP/s against hardware bandwidth/compute floors and `llama.cpp` references. |
| **RQ3: Head-to-head external competitiveness** | `proof/bench-gpu/` (21 scoped scenarios) & `proof/bench/` (51+ fixed-work cases) | `faber perf --json` and `--report` outputs against cached Numba, NumPy, and SciPy: median, p10/p90, ratio to baseline, CPU worker scaling (`t4`..`t18`) and Metal GPU `--stats-file` launch time, parity bands (`≤1.25×`, `≤2×`, `≤5×`), and startup vs. compute decomposition. |
| **RQ4: Real-world generality & ML library scale** | `proof/simulations/` (10 physics/media sims), `proof/workloads/` (8 systems showcases), `gradus` | Cross-device (`cpu`/`metal`/`cuda`) simulation oracle checks (including Latin-locale `fusion-containment`, `d64` `swarm-decimal`, and CI-gated `h264-encoder` byte-identity); non-ML systems applications (`fuse-filesystem`, `cad-slicer`, `bio-align`, `bio-md`, `video-decode`, `db-hardening`); `gradus` 39+ resident quantization formats and Stage-4 (`full`: 3 warmups, 10 samples, AC-gated) baseline with 4 non-comparability exit gates (`3`–`6`) per `gradus/docs/benchmark-method.md`. |

### Measurement rigor rules

- Report **hardware, OS, compiler commit (not a version number), power/load preflight (`--require-host`), warmups, repetitions, and dispersion** (median with p10/p90 or min–max)—never cherry-pick single runs, and never mix Apple Silicon battery runs ($2\times$–$2.5\times$ slower) with AC (`powermode 2`) baselines.
- Clearly distinguish **hardware-executed measurements** from **compile-verified / structural contracts**.
- When an experiment exposes a real performance cliff (such as `prefill-layer` Form 0 materializing `.transpose()` views on the host at $1{,}156\,\text{ms}$ vs. $1.34\,\text{ms}$ in plain `[in, out]` layout, or unfused multi-launch GQA attention), report it intact with its root-cause decomposition rather than hiding or resizing the workload.

## Living LaTeX architecture (`proof/paper/`) and build invariants

The whitepaper lives in `proof/paper/` so `radix/` remains strictly self-contained while automated maintenance scripts read sibling checkouts (`radix`, `gradus`, and enclosing `proof`):

```text
proof/paper/
├── main.tex                  # acmart acmsmall,screen,nonacm root (XeLaTeX / LuaLaTeX)
├── references.bib            # Peer-reviewed citations (languages, compilers, AD, GPUs)
├── CLAIMS.md                 # Maps every prose and table claim to its repo source
├── faber-whitepaper.pdf      # Compiled PDF artifact
├── .gitignore                # Ignores .cache/fonts/ and LaTeX intermediates
├── sections/                 # Hand-authored prose (updated on rulings / design changes)
│   ├── 01-introduction.tex
│   ├── 02-philosophy.tex
│   ├── 03-formal-core.tex
│   ├── 04-architecture.tex
│   ├── 05-differentiable-ml.tex
│   ├── 06-evaluation.tex
│   ├── 07-related-work.tex
│   └── 08-limitations.tex
├── examples/                 # Standalone .fab programs included via \VerbatimInput
├── data/                     # Auto-generated macros, EBNF excerpts, and tables
│   ├── meta.tex              # \RadixGitSha, \GradusGitSha, \ProofGitSha, \BuildDate, counts
│   ├── codebase.tex          # Subsystem crate/module and prod/test LOC breakdown
│   ├── targets.tex           # Tiered native, KIR device, portable IR, and HIR target matrix
│   ├── corpus.tex            # Lowerability coverage from compat/*.json
│   ├── grammar.tex           # Wrapped canonical productions from grammar/EBNF.md
│   └── benchmarks.tex        # SmolLM2 Metal ceiling, external perf, and Gradus Stage-4 tables
└── scripta/
    ├── refresh-data          # Python 3.11+ (-B) deterministic generator (--perf-json, --ramp-json)
    └── build                 # Caches JuliaMono, verifies examples/*.fab, runs Tectonic & hygiene
```

### Mandatory LaTeX, `.fab` verification, and hygiene invariants

1. **Use Tectonic, LuaLaTeX, or XeLaTeX with `fancyvrb` + `JuliaMono` (never `pdflatex` or `listings`):**
   - Standard `listings` (`lstlisting`) is 8-bit and mangles multi-byte UTF-8 Faber glyphs (`←`, `→`, `↤`, `⇇`, `↢`, `⇥`, `∴`, `≡`, `∪`, `⊔`, `⊓`, `⊺`, `↠`, `↞`, `⊏`, `⊂`, `∑`, `∞`, `‥`, `…`) under XeTeX/Tectonic. Always use `fancyvrb` (`\VerbatimInput` for `.fab` files and `\begin{Verbatim}` for EBNF excerpts) with `fontspec` loading `JuliaMono` from gitignored `.cache/fonts/` (fetched automatically by `paper/scripta/build` so multi-MB `.ttf` blobs are not committed to Git).
   - Route **every** inline Faber glyph and comparison circle (`\texttt{●}`, `\texttt{◐}`, `\texttt{○}`) through `\code{...}` (`JuliaMono`), never bare serif/math fonts (`LinLibertine` and `newtxmath` lack `↤`, `⇇`, `↢`, `⇥`, `↞`, `↠`, `⊺`, `◐`, and `newtxmath` under XeTeX maps `\leadsto` to a brace glyph—use `\longrightarrow` or `\Rightarrow` in inference rules).
   - Always compile in a temporary directory (`mktemp -d`) with `--keep-logs` and fail the build if `main.log` matches `Missing character: There is no` or `LaTeX Warning: (Citation|Reference) .* undefined`.
2. **Single-column `acmart` typography discipline:**
   - Define `\code{...}` with breakable underscores (`\textunderscore\penalty\exhyphenpenalty`) and `\setlength{\emergencystretch}{2.2em}` so long `CODE:issue` diagnostics (`PARSE040:wrong_locale_type`) wrap cleanly without `Overfull \hbox`es.
   - Keep `.fab` listings at natural width: the single column fits about 95 columns at listing size, so don't hard-wrap lines for a narrow column (`faber format --write <file>` keeps canonical lines unwrapped unless `--width N` is given; note `faber format -` cannot combine with `--stdout`). The halves of the side-by-side `en`/`la` figure are about 48 columns each. `refresh-data` wraps `grammar.tex` EBNF rules at 96 columns.
   - When prose or a caption cites listing line numbers ("lines 3--4"), re-check them after any change to the listing.
   - Use `\begin{figure*}` with two `minipage`s for side-by-side `en`/`la` listing comparisons. Wrap TikZ figures and wide tables in `\fitwidth{...}` (adjustbox `max width`, defined in `main.tex`), which shrinks only what would overflow; never `\resizebox`, which also enlarges small tables. Avoid reserved pgfkeys names like `out/.style`. Stack multi-premise inference rules with `\begin{array}{c}...\end{array}`, not `\substack{...}` (which forces script size), and never put a trailing period inside `\paragraph{Title}` (`acmart` adds one automatically).
3. **Verify every `.fab` listing with the right compiler route:**
   - Never hand-copy `.fab` code into `.tex` prose. Every listing in `examples/` must be in one sealed locale (generate non-`en` twins via `faber convert <en.fab> --to la --stdout > <la.fab>`).
   - Route verification by construct class in `paper/scripta/build`:
     - **`@ radix { lane = "air" }` / `@ radix backward` files:** check with `faber check --target fmir <file>` and run with `faber run --device cpu <file>` (plain `faber check` reports `TARGETLANE001:lane_requires_mir_backed_target`, and AOT `--target clif` without a device declines shader companions).
     - **`kernel` files:** check with `faber check <file>` and run with `faber run --device cpu <file>` (plain `faber run` refuses compute kernels).
     - **Host files:** check with `faber check <file>` and run with `faber run <file>`.
     - Note that nested rectangular list-to-tensor conversions (`↤ [[...]]`) require scalar literal leaves (`SEM016:rectangular_lista_literal_leaf` rejects unary `-x` expressions).
4. **Enforce `proof/scripta/check-public-hygiene` on every build:**
   - Because `proof` is a public repository, `paper/` must never contain internal hostnames, internal orchestrator/runner names, local workstation absolute paths, internal subtree strings (`radix/` + `corpus`, `corpus/` + `acceptance`), forbidden planning words (`campaign`), or `.log`/`.pyc`/`__pycache__`/`receipts`/`results` artifacts.
   - Sanitize raw `host` strings from imported JSONL receipts to hardware descriptions (e.g., `Apple M5 Max (arm64)`), construct sibling paths programmatically in `refresh-data` (`radix_root / "corpus"`), run Python scripts with `-B`, and run `proof/scripta/check-public-hygiene` at the end of `paper/scripta/build`.
5. **Macro-drive counts & respect repo boundaries:**
   - Write `\CorpusCount{}`, `\RadixProdLoc{}`, `\GradusQuantFormatCount{}`, etc. in `sections/*.tex` rather than hardcoded integers, update `sections/*.tex` only when semantic/architectural shifts invalidate a row in `CLAIMS.md`, and keep `radix/` completely self-contained.

## Fast checklist before updating the whitepaper

- Did every capability claim check live code (a `faber check` / `faber run` probe or a passing `corpus/` case) rather than issue labels or stale README / `faber targets` prose?
- Do all `examples/*.fab` files pass their appropriate `faber check` (`--target fmir` for AIR files) and `faber run` (`--device cpu` for kernel/AIR files) in one sealed locale, with any cited line numbers still correct?
- Did `./paper/scripta/build --refresh` pass with zero `Missing character` warnings, zero undefined citations/references, zero `Overfull \hbox`es, and `check-public-hygiene: clean`?
- Are hardware-executed results clearly separated from compile-verified/structural claims, with no planned or unimplemented features anywhere?
- Does the prose describe Faber as it is now, for an outside reader: no rebuttals, no internal history or retired forms, no internal rulings, no issue or PR numbers, and no Faber version numbers?
