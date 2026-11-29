# Whitepaper Reference

Use this reference when authoring, updating, or auditing the living academic-oriented LaTeX whitepaper for Faber. Do not treat the whitepaper as a LaTeX-formatted README, quickstart, or syntax manual: its job is to state a clear language-design thesis, present the formal and architectural model, and back every claim with reproducible empirical evidence from the live repositories.

## Ground-truth rule

Always verify language, compiler, library, and benchmark facts against the live trees before writing or updating prose:

- **Language & compiler (`radix`):** `crates/faber/Cargo.toml` (default features and shipped targets), `grammar/EBNF.md`, `corpus/`, `docs/design/`, crate charters (notably `crates/radix-kir/src/lib.rs`, `crates/radix-air/src/lib.rs`, and `crates/radix-semantic/src/passes/`), `faber targets`, and settled `language:ruled` GitHub issues.
- **ML / autograd library (`gradus`):** live `src/`, `exempla/`, `docs/benchmark-method.md`, and `bench/baselines/`.
- **Real-world workloads & benchmarks (`proof`):** live `simulations/`, `workloads/`, `training/`, `inference/`, `bench-gpu/`, `stencil/`, `bench/`, and structured receipt outputs (`faber perf --json`, `scripta/corpus-ramp --json`).

Never inherit older positioning from top-level README prose without verifying it against live code. In particular, **Faber is not a Rust transpiler**: the default `faber` toolchain is a native Cranelift + GPU/device compiler (`mir-clif`, `mir-metal`, `kir-ptx`, `device`, `device-runtime`, `hir-faber`), while Rust and other HIR source emitters remain optional portability targets.

## Core thesis and five design pillars

Frame the whitepaper around Faber's actual point in the programming-language design space:

> *Faber is a mathematically regular, native-and-kernel-first language designed for an LLM-authored, human-reviewed workflow—combining exact destination-policy numerics, compiler-tracked static facts, scoped compile-time policy generics, and a four-IR compilation pipeline to eliminate hand-rolled host, GPU, and ML boilerplate without sacrificing mechanical legibility or fail-closed safety.*

Anchor the narrative in five interlocking pillars:

1. **LLM-authored, human-reviewed ergonomics**
   - Every surface decision optimizes for fast, local human code review while giving automated authors a mechanical, fail-closed grammar with structured `CODE:issue` diagnostics.
   - Type-first declarations (`int count`, `fn f(string name) → int`), one-sign-one-job directional glyphs (`=` compile-time/structural, `←` runtime store/rebind, `↤` conversion-directed store, `⇇` in-place copy-into, `↢` await-bind, `→` return, `⇥` recoverable error exit), explicit ownership/access markers (`let`, `mut`, `ref`, `own`, `copy`), and canonical formatting (`faber format`).
   - **Sealed single-locale syntax packs** (`en`, `la`, …): one canonical AST/IR and locale-independent diagnostic identity (`code` + `issue` + args), with zero cross-locale leakage inside a file.

2. **Four-IR native, mathematical, and kernel-first architecture**
   - Shared frontend (lexer, parser, typecheck, semantic analyses, HIR) feeding **MIR** (native Cranelift host with an explicit root arena owned by `main`, portable FMIR images, plus optional HIR source emitters) and two opposite-direction side IRs:
     - **AIR** (*above* MIR): pure-functional value graph for compile-time reverse-mode automatic differentiation (generated companion functions, no runtime tape) and fusion, including runtime-ID `gather`/`ScatterAdd` VJP.
     - **KIR** (*below* MIR): structured, typed Kernel IR shared across Apple Metal (MSL), NVIDIA CUDA (direct PTX without LLVM, clang, or libdevice), AMD (AMDGCN LLVM), WGSL, and Cranelift CPU device (running the exact same KIR as GPUs).
   - First-class kernel semantics in KIR: explicit `Determinism::Bounded` vs. `Determinism::Deterministic` (bit-reproducible across partitions on one target), precision tiers (`default`, `relaxed`, `unsafe`), fold/scan order as explicit data (`Defined` vs. `Target`), a single total-order combine law for ordered reductions across NaN and unseen states, and native register matrix-tile fragments (`FragFill`/`FragLoad`/`FragStore`/`TileMma`) with explicit FMA fallback.
   - Structural oracle independence: oracle crates (`radix-kir-oracle`, `radix-air-oracle`, `radix-air-nodes`) are prevented by the Cargo dependency graph from importing lowering or bridge crates.

3. **Exact mathematical numerics**
   - **"Math in the ether" with destination-owned store policies:** arithmetic evaluates exact values (and host floats evaluate in `f64` and round once at the store); `trapping`, `saturating`, `wrapping`, and interval ranges (`trapping<W, lo…hi>`, `saturating<W, lo‥hi>`) govern stores and explicit conversions only.
   - **Parameterized binary floats (`float[S, E, M]`):** uniform IEEE-754 (`M ≥ 1`) and OCP exponent-only (`M = 0`, e.g. `UE8M0` as `float[0, 8, 0]`) formats with `f16`/`bf16`/`f32`/`f64` as canonical aliases, static `size` generics over `E` and `M`, exact rational literal folding, and single-rounded `.ldexp(k)`.
   - **First-class `complex<T>` (`cf32`, `cf64`)** composing over signed binary float formats, strict separation of raw bits (`b8`–`b64`) from numeric integers (`uN`/`iN`) with explicit endianness (`via le | be`), arbitrary-precision `inf`, and fixed-point decimal `d64`.

4. **Compiler-tracked static facts (local proofs without SMT unpredictability)**
   - **Unified flow-sensitive range and null narrowing (`flow_range.rs`):** tracks symbolic bounds over mutation-versioned `LiveLength`, immutable `Binding`, and tensor `Axis(AxisIdentity)`. Automatically discharges failable `at`/`slice` error handlers and lowers proven accesses to `ProvenIndex` so host and device bounds checks drop out without downstream passes re-proving facts.
   - **Static thread/lane independence (`thread_independence.rs`):** tracks storage roots through aliases, slices, and transposes over affine coordinates to certify parallel lane ownership and deterministic lowest-failing-lane error delivery.
   - **Automatic kernel-helper eligibility inference (`kernel_eligibility.rs`):** proves ordinary functions and methods device-eligible transitively without manual `@device` annotation boilerplate.
   - **KIR static lattices:** shared interval analysis, alignment facts (`AlignFact`) for wide vector loads, and a three-point uniformity lattice (`uniform`, `subgroup-uniform`, `varying`) statically proving barrier reachability and deadlock-freedom (including faulting lanes before barriers).

5. **Boilerplate elimination and Tier-1 consistency**
   - **Scoped compile-time policy generics (`<via P ∈ Domain>`):** bounded policy parameters with optional defaults, definition-time subset checking (`domain(P) ⊆ domain(Q)`), and specialization-time dispatch (`match P`, `P ≡ a`). Consumed uniformly across `reduce via`, `scan via`, `sort via`, conversions, tensor intrinsics (`.rope<via half>`, `.softmax<via causal>`, `.attention<via causal>`), standard-library selectors, and ML kernels—collapsing duplicate function families and copy-pasted kernel code.
   - **Direct mathematical and shaped-tensor vocabulary:** shaped conversions (`↠`/`↞`) with lazy MMA fusion, format-free lazy `.scaled()` contractions, `.dot4()`, MoE `.routed()` grouped contractions, lattice extrema (`⊔`/`⊓`), transpose (`⊺`), fused shaped-comparison reductions (`⊏ ⊑ ⊐ ⊒`), set/range inclusion (`⊂ ⊆ ⊃ ⊇`), composable strided permutation views, `.topk<size K>()`, `.argsort()`, `.logsumexp()`, and integer-ID `.cross_entropy()`.
   - **Orthogonal, clean-break surface:** one unified loop construct (`for`, `for ... until`, `for exclusive ∞`) with no `while` split; distinct `and` (boolean), `with` (lockstep/multi-subject pairing), and `carry` (carried reduction); distinct type hole `_` vs. name hole `?`; implicit-prelude built-in fault unions with coded `ERRnnn` contracts.

## Standard document structure (14–20 pages)

Follow the standard programming-languages technical-report arc (two-column ACM `acmart` / arXiv preprint or clean single-column technical report):

1. **Title, Live Metadata Stamp & Abstract** — Stamp version, commit SHA, and build date in the header; ~180-word abstract covering problem, core architecture, and headline empirical results.
2. **Introduction & Motivating Example** — The fragmentation problem across readable host code, native systems binaries, and differentiable GPU/ML kernels; one compact, verified Faber example illustrating type-first clarity, static facts, and multi-target lowering; 4–5 crisp bulleted contributions.
3. **Design Philosophy & Surface Semantics** — "LLM writes, human reads", directional glyphs, Tier-1 consistency, typed absence/error channels, and sealed multi-locale syntax (with a compact diagram showing one canonical IR across locale packs).
4. **Formal Language Core** — Excerpted canonical EBNF from `grammar/EBNF.md`, destination-policy numeric semantics, and concise inference-rule notation ($\Gamma \vdash e : \tau$) for the distinctive parts (error/absence channels, unified range/null narrowing, and policy-domain subset checking).
5. **Compiler Architecture & Static Facts (`radix`)** — Four-IR pipeline diagram (`HIR` / `AIR` / `MIR` / `KIR`), static-fact passes (range narrowing → `ProvenIndex`, affine lane independence, helper eligibility, KIR interval/alignment/uniformity lattices), host root-arena and device-session memory lifecycle, and live target capability matrix.
6. **Differentiable Programming & Boundary Law (`radix-air` + `gradus`)** — Three-way ownership boundary (`gradus` pure ML semantics vs. `radix` validation/AD/specialization vs. hosts physical residency/launch/readback with no silent CPU fallback), pure JAX-shaped `(params, x) → y` contracts, and compile-time VJP companion generation.
7. **Evaluation (RQ1–RQ4)** — Empirical evidence driven strictly by reproducible receipts (see below).
8. **Comparative Analysis & Related Work** — Architectural feature matrix against peer languages plus narrative positioning.
9. **Current Boundaries, Threats to Validity & Roadmap** — Explicit pre-1.0 boundaries, structural vs. hardware-executed distinctions, and measurement caveats. Candor here strengthens academic credibility.

## Comparative analysis guidelines

Position Faber against 5–6 peers that overlap its real design axes—avoid generic syntax-checklist tables:

- **Kernel & GPU compilation:** Mojo, Triton, Halide, Futhark
- **Functional AD & shaped arrays:** JAX, Dex
- **Systems safety, memory lifecycle & explicit errors:** Rust, Zig
- **Ranged numerics & compile-time bounds proofs:** Ada / SPARK (contrasting Faber's predictable local-fact narrowing with SMT-based verification)

Compare along architectural axes using `●` (full), `◐` (partial), `○` (none) with concise footnotes:
- Native host + GPU kernel compilation model (single-IR vs. multi-IR, direct PTX/MSL/AMDGCN/CPU parity)
- Automatic differentiation mechanism (runtime tape vs. tracing JIT vs. compiler IR companion)
- Numeric & precision model (destination-owned policies, parameterized `float[S, E, M]`, explicit determinism tiers)
- Static facts & bounds/uniformity verification (SMT vs. local flow facts + `ProvenIndex` + barrier uniformity)
- Compile-time policy specialization (`<via P ∈ Domain>` vs. macros/templates/runtime flags)
- Device/host boundary discipline (implicit CPU fallback vs. fail-closed explicit boundary)
- Surface localization & structured diagnostics

Explicitly note where peer ecosystems currently outperform or out-mature Faber.

## Empirical evaluation and three-repo receipt sources

Organize the Evaluation section around explicit research questions, backed exclusively by reproducible, machine-generated receipts:

| Research Question | Primary Evidence Source | Concrete Metrics & Artifacts |
| --- | --- | --- |
| **RQ1: Completeness, multi-target parity & determinism** | `radix` (`corpus/`, `faber targets`, `scripta/kernel-trace-compare`) | Conformance pass rates across targets; crate-level LOC across the four IRs; compile latency; cross-device numerical parity (`1e-6 * sum(|x|)` route agreement vs. `--deterministic` bit-identity across partitions); `ProvenIndex` bounds-check discharge counts. |
| **RQ2: Abstraction tax of high-level math & compiler AD** | `proof/training/` (60 paired rungs) & `proof/inference/` (18 SmolLM2-360M rungs) | Paired **`-ad` vs. `-hand`** and **`-expr` vs. `-lane`** wall-time slope ratios via `scripta/corpus-ramp --json`; MLX ceiling ratios via `scripta/training-ceiling`; SmolLM2 decode/prefill GB/s and GFLOP/s against hardware bandwidth/compute floors and `llama.cpp` references. |
| **RQ3: Head-to-head external competitiveness** | `proof/bench-gpu/` (21 `perf.toml` scenarios) & `proof/bench/` (53 fixed-work cases) | `faber perf --json` and `--report` outputs against Numba, NumPy, SciPy, PyTorch MPS/CUDA, MLX, and Rust: median, p10/p90, ratio to baseline, parity bands (`≤1.25×`, `≤2×`, `≤5×`), and cold-excess / launch-bound / throughput decomposition. |
| **RQ4: Real-world generality & ML library scale** | `proof/simulations/` (10 physics/media sims), `proof/workloads/` (8 systems showcases), `gradus` | Cross-device (`cpu`/`metal`/`cuda`) simulation oracle checks (including Latin-locale `fusion-containment` and `d64` `swarm-decimal`); non-ML systems applications (`h264-encoder`, `fuse-filesystem`, `cad-slicer`, `bio-align`, `bio-md`, `video-decode`); `gradus` 39+ quantization format verification, resident Metal decode/training receipts, and full-ladder baselines per `gradus/docs/benchmark-method.md`. |

### Measurement rigor rules

- Report **hardware, OS, compiler version/commit, power/load preflight (`--require-host`), warmups, repetitions, and dispersion** (median with p10/p90 or IQR)—never cherry-pick single runs.
- Clearly distinguish **hardware-executed measurements**, **compile-verified / structural contracts**, and **planned/in-progress surfaces**.
- When an experiment exposes a real performance gap (such as materialized transposed views or launch-bound overhead), report it honestly with its decomposition rather than hiding or resizing the workload.

## Living LaTeX architecture and maintenance contract

Structure the whitepaper repository/directory so automated maintenance runs keep numbers, tables, and listings synchronized without churning hand-authored prose:

```text
paper/
├── main.tex              # Document class, packages, title metadata, \input{...}
├── references.bib        # Peer-reviewed citations (languages, compilers, AD, GPUs)
├── CLAIMS.md             # Maps every prose claim to its authoritative repo source
├── sections/             # Hand-authored prose (updated on rulings / design changes)
│   ├── 01-introduction.tex
│   ├── 02-philosophy.tex
│   ├── 03-formal-core.tex
│   ├── 04-architecture.tex
│   ├── 05-differentiable-ml.tex
│   ├── 06-evaluation.tex
│   ├── 07-related-work.tex
│   └── 08-limitations.tex
├── examples/             # Real .fab snippets verified by `faber check` / `faber test`
└── data/                 # Machine-generated .tex macros, tables, and plots from receipts
    ├── meta.tex          # \FaberVersion, \GitSha, \BuildDate
    ├── targets.tex       # Generated from `faber targets`
    ├── corpus.tex        # Generated from `faber corpus` JSONL logs
    ├── codebase.tex      # Crate-level LOC and pass counts
    ├── grammar.tex       # Excerpted rules from `grammar/EBNF.md`
    └── benchmarks.tex    # Generated from `faber perf --json` & `corpus-ramp --json`
```

### Mandatory LaTeX and sync invariants

1. **Use LuaLaTeX or XeLaTeX (never `pdflatex`):** Faber uses Unicode structural and mathematical glyphs (`←`, `→`, `↤`, `⇇`, `↢`, `⇥`, `∴`, `≡`, `∪`, `⊔`, `⊓`, `⊺`, `↠`, `↞`, `⊏`, `⊂`, `∑`, `∞`). Build with `lualatex` or `xelatex` (or `tectonic`) and a glyph-complete monospace font (such as **JuliaMono** or **DejaVu Sans Mono**) so raw UTF-8 `.fab` files typeset directly without fragile macro escapes.
2. **Never hand-copy `.fab` code into `.tex` prose:** Every code listing in the paper must be `\input`-ed or included from a real `.fab` file in `examples/`, `corpus/`, or `proof/` that passes `faber check` (and `faber test` / `faber run` where executed output is shown).
3. **Macro-drive every live count:** Write `\CorpusCount{}` and `\TargetCount{}` in prose instead of hardcoded integers so nightly receipt regeneration updates numbers automatically without touching `sections/*.tex`.
4. **Update prose only on semantic or architectural shifts:** Keep routine nightly runs scoped to `data/*.tex` regeneration and PDF compilation; update `sections/*.tex` when settled `language:ruled` changes, new IR/target capabilities, or graduated benchmarks invalidate an entry in `CLAIMS.md`.
5. **Respect repository boundaries:** Keep `radix/` self-contained (nothing inside `radix/` reads or writes sibling checkouts). If the whitepaper pulls live artifacts from `radix`, `gradus`, and `proof` together, host the paper in its own repository or assemble cross-repo `data/*.tex` inputs outside `radix/`.

## Fast checklist before updating the whitepaper

- Did every capability claim check live code (`crates/faber/Cargo.toml`, `grammar/EBNF.md`, `docs/design/`, `gradus`, `proof`) rather than stale README prose?
- Do all included `.fab` examples pass `faber check` in one sealed locale?
- Are all benchmark tables generated from structured receipts (`faber perf --json`, `corpus-ramp --json`, `gradus/bench/baselines/`) with hardware, commit, warmup, sample count, and dispersion stated?
- Are hardware-executed results clearly separated from compile-verified/structural claims and planned rulings?
- Does the document compile cleanly under LuaLaTeX/XeLaTeX with all Unicode glyphs intact and zero overfull boxes in code listings?
