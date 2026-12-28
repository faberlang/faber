//! KIR: a structured, typed kernel IR for Faber's device code.
//!
//! KIR sits between MIR and every device printer. Each kernel body is written
//! once against it; the printers print it, plus a few target lowerings each.
//!
//! ```text
//! HIR -> MIR ------------------> host emission (Rust, C, clif host, LLVM host, ...)
//!  |      ^
//!  +-> AIR +    MIR -> KIR ----> MSL, LLVM (NVPTX, AMDGCN), WGSL, Cranelift (CPU device)
//! ```
//!
//! The two side layers point in opposite directions. AIR is higher-level than
//! MIR and returns into it. KIR is lower-level than MIR: it states what MIR
//! cannot (thread and group ids, memory spaces, vector widths and alignment,
//! fold orders and combine laws, matrix fragments, staged launches and
//! scratch), so it flows forward into the printers and never re-lowers into
//! MIR. What it hands back to the host side is data: a program's stages,
//! launches and scratch, as artifact metadata the dispatcher reads.
//!
//! This crate is the canonical description of the design; the repository keeps
//! no separate design document. Section by section the modules carry the
//! details. [`carrier::proven_index_wrap_sites`] shares the checked-index
//! overflow rule with MIR-to-KIR lowering for checker-proven indexes.
//!
//! # Settled decisions
//!
//! * **Crates.** `radix-kir` (this crate) holds the IR types, `Size`, the
//!   target table, the validator, the stable text dump and the capability
//!   report. It depends on `radix-types` and on `radix-syntax` (for
//!   `KernelTier`, which is not duplicated), and **has no `radix-mir` edge**,
//!   direct or transitive. `radix-mir` never depends on a KIR crate. The MIR
//!   to KIR lowering, with the recipe builders, lives in a sibling crate that
//!   depends on both; a test-only reference executor lives in another that
//!   depends on this crate alone, so independence from the lowering is a
//!   compile error rather than a convention. Printers consume
//!   [`Program`]; runtimes never see KIR.
//! * **FMA** is allowed at every tier. A builder may place [`ir::Expr::Fma`]
//!   on purpose and printers emit a real fused operation for it. Separately,
//!   the backend may contract `a * b + c` (a permitted default-tier deviation)
//!   unless the program is [`Determinism::Deterministic`], where printers
//!   disable contraction so that only an explicit `Fma` fuses.
//! * **Order of work.** Recipes first, user lane kernels second; the IR serves
//!   both from the start.
//! * **Reductions.** Fold order is data, and a reduction's order is an
//!   algorithm choice (ruling 2026-11-05): a new order is accepted when greedy
//!   outputs are unchanged, the error against an f64 or exact oracle at real
//!   shapes is within `sqrt(n) * 2^-24 * sum(|x|)` (for `f32`), and the
//!   previous order is not treated as the reference. Route agreement (the same
//!   program on two devices) is about 1e-6 relative to `sum(|x|)`. `Defined`
//!   and `Target` orders are both allowed at every tier, except that a
//!   [`Determinism::Deterministic`] program needs `Defined` for float folds.
//!   Matrix-tile products and transcendentals are target-defined, within the
//!   kernel tolerance. Atomic float accumulation needs `relaxed` in a bounded
//!   program and is refused in a deterministic one.
//! * **Determinism is opt-in, per program** ([`Determinism`]). `Bounded` (the
//!   default) promises the tier's bounds. `Deterministic` promises
//!   bit-reproducible results on one target, including across N partitions of
//!   it: `Defined` float folds, no atomic float accumulation, no backend
//!   contraction. Mixed-vendor runs are never bit-identical.
//! * **Working first, fast second, architecturally correct from the start.**
//! * **The CPU device gets a Cranelift printer.** It runs the same kernel IR
//!   as the GPUs.
//! * **The default tier** (ruling 2026-10-28, in [`radix_syntax::KernelTier`])
//!   is IEEE-correct, with three permitted deviations: FMA contraction (the
//!   backend may contract `a * b + c`, and builders may also place an explicit
//!   `Fma`), reduction reordering, and transcendentals within a published
//!   bound. Explicit checks (`trapping<float>`, `is_finite`) always run, and
//!   no NaN or infinity assumption is made at any tier. Matrix-tile
//!   accumulation is target-defined.
//!
//! # Programs, stages and kernels ([`program`])
//!
//! One [`Program`] is the launched unit: stages that run in list order over
//! shared scratch. One stage is the common case; a grid reduce combines its
//! slots in one or two stages sharing a partials scratch and, when a computed
//! term cannot fuse, adds a separate terms stage ahead of them (up to three in all);
//! a scan is three. The tier is one per program;
//! no node carries its own. A program is built per target, and the artifact
//! keys programs by (name, target, shape class). Each stage's launch is the
//! workgroup shape and grid its body needs, as [`Size`] expressions over named
//! extents, and the dispatcher launches exactly that. Class selection for
//! run-time shapes is data: each class is its own program carrying a
//! [`ClassPredicate`] over extents.
//!
//! # Parameters and extents ([`param`])
//!
//! A parameter is a buffer, a *logical extent* that names its buffer and axis,
//! a scalar, or a range (the lane window of spanning and partitions). The
//! artifact carries an [`ExtentMap`] from each logical extent to the binding
//! the dispatcher fills, including resident-transpose bindings.
//!
//! # The body language ([`ir`])
//!
//! Structured, not SSA: MSL, WGSL and the oracle are structured, and builders
//! are imperative. **Every expression is pure; every effect is a statement.**
//! Builders unroll, so there is no unroll node. Private arrays have dynamic
//! indexing. Shared arrays state their padded length and, when the length is
//! not a literal, a proven bound. A wide load needs alignment proven by an
//! [`AlignFact`], derived from size divisibility. `Dot` is the home of a
//! native dot product with target-defined order. Statements and expressions
//! are listed on [`ir::Stmt`] and [`ir::Expr`].
//!
//! # Numbers and types ([`types`], [`semantics`])
//!
//! An integer intermediate follows the shared integer rule in [`semantics`];
//! [`crate::carrier`] decides when a target needs a wider carrier. Unsupported
//! kernels are refused rather than falsely trapping or wrapping.
//!
//! Ordinary arithmetic is exact "in the ether"; integer overflow faults according
//! to the envelope in [`semantics`]. Width rules apply only at a store or
//! conversion, which carry the destination's policy (plain, wrapping,
//! saturating, trapping). The reference meaning of every store, conversion,
//! rounding and raw-bits operation is [`semantics`]: pure functions the oracle
//! runs and printers are checked against. Raw-bit types are their own domain.
//! `bf16` is storage only. Records are KIR-owned
//! layouts. `Decimal128` carries `d64` accumulation (value, scale, sticky bad
//! flag). `Packed` buffer elements hold sub-byte quantized data. A printer
//! that cannot lower a type refuses the program by name.
//!
//! The tier sets precision: `default` is IEEE-correct except for the three
//! permitted deviations above and a target-named Metal denormal flush-to-zero
//! exception (operator ruling on prior work; MSL permits denormal flushing on `f32`
//! and `f16` arithmetic — Apple M5 Max flushes `f32` in hardware under every
//! `MTLCompileOptions` mode while preserving `f16` subnormals, and CUDA PTX /
//! LLVM NVPTX preserve IEEE denormals at `default`); `relaxed` adds approximate `/` and
//! `sqrt`, fast
//! transcendentals, flush-to-zero and float reassociation; `unsafe` also drops
//! the fatal index checks written by the KIR lowerer on GPU targets (tensor
//! buffer indexes, dynamic vector lanes and grid-reduction destinations).
//! Cranelift, term helpers and explicit checks the author wrote retain their
//! checks. In unsafe bounded PTX and Metal kernels, pointwise float extrema
//! may use native NaN and signed-zero behavior. Strict or deterministic
//! extrema retain NaN propagation and signed-zero ordering. Integer, raw-bits, `d64`, coordinate and `ArgMax`/`ArgMin` results
//! are bitwise exact at every tier. Bounded float `Max`/`Min` may differ in
//! signed-zero ties and NaN payloads; deterministic extrema retain the ordered
//! law. `Math` lowers per printer: Metal
//! `precise::` at Default Bounded (`kir_math_*` under `--deterministic`,
//! `fast::` under `relaxed`), NVPTX libdevice (the LLVM path) or
//! the `radix-kir-math` expansions (the PTX printer; bounds in
//! [`math_bounds`]), AMDGCN ocml,
//! Cranelift the host's exact math, WGSL built-ins.
//!
//! # Range facts ([`range`])
//!
//! One interval analysis over a kernel body is the shared source of what the
//! launch proves: thread and workgroup ids, extents inside the index domain,
//! the words of a lane window, narrow cells and scalars, and the forms the
//! lowering writes. It answers whether an integer fits binary64 exactly, whether
//! a divisor is nonzero, and whether an index is inside a bound; printers and
//! lowerings do not prove those facts separately.
//!
//! # Uniformity, barriers and faults ([`uniformity`], [`validate`](mod@validate))
//!
//! Uniformity is a computed fact in a small lattice (uniform, subgroup-uniform,
//! varying). Loads are varying except a load with a uniform index from a
//! buffer with `Read` access, or from scratch the stage's kernel never writes
//! (written only by earlier stages). A barrier must be reached by the whole workgroup: not under a
//! branch or loop whose condition is not workgroup-uniform, and not after a
//! `Return` or `Fault` reachable under a non-uniform condition. A uniform
//! early `Return` before the first barrier is allowed. Subgroup operations
//! require subgroup-uniform control flow. `Fault` is a thread exit, so a
//! faulting lane that a later barrier waits for is a deadlock, and the
//! validator treats a reachable `Fault` like a `Return`. On GPUs a fault
//! prints as a compare-exchange loop on the fault record where the lowest
//! faulting lane wins; on Cranelift it writes the CPU status record.
//!
//! # Reductions and scans ([`fold`], [`scan`])
//!
//! A fold's domain is data (`count` elements, each an expression over an index
//! variable), its [`fold::FoldScope`] is the widest cooperation allowed, and
//! its [`fold::FoldOrder`] is either `Defined` (element `i` goes to partial
//! `i mod P`, each partial folds ascending, a halving tree combines them,
//! with an optional grid stage) or `Target` (the hardware's order). Empty
//! partials hold the identity, or *unseen* for ordered operations. The
//! combine law for ordered operations is defined once, in
//! [`fold::combine_ordered`]: values descending then coordinates ascending, a
//! number beats NaN, NaN beats unseen; it is a total order, so tree shape
//! cannot change the result. Bounded non-Arg float extrema may instead use
//! native extrema with a NaN identity, leaving zero ties and NaN payloads
//! unspecified. Policy: both orders are
//! allowed at every tier, and `Target` is also what the hardware-ordered parts
//! of matrix tiles and `Dot` use; `d64` sums use `Defined`. `Defined` gives
//! launch-independent bits on one target, which is what a
//! [`Determinism::Deterministic`] program needs for its float folds (the
//! validator refuses a `Target` float `Sum`, `Product` or `Mean` there by
//! name). A `Bounded` program only promises the reduction bound, never
//! identical bits across devices: transcendentals, matrix tiles and hardware
//! reductions differ by vendor, and mixed-vendor runs are never bit-identical.
//!
//! Scans carry their order as data too ([`scan::ScanOrder::Blocked`]) and
//! start narrow. Non-associative serial updates (the streaming softmax's
//! running max and rescale) are not folds: they are written with `Var`, `For`
//! and `Math`, with their law named on the loop so the oracle can check it.
//!
//! # Matrix tiles ([`fragment`])
//!
//! Fragments are target-shaped register tiles (`FragFill` starts an
//! accumulator, `FragLoad` and `FragStore` move tiles, `TileMma` multiplies).
//! A builder asks the target for
//! its native fragment shape for (element type, tier) and tiles around it;
//! with none, it writes a plain `Fma` tile, visibly. Metal has `f32` 8x8x8 at
//! both tiers; AMD `gfx942` has MFMA `f32` 16x16x4 at the default tier and
//! `xf32` from `relaxed`; NVIDIA has `tf32` at `relaxed` only (its default
//! tier uses plain `Fma` tiles); WGSL and Cranelift have none.
//!
//! # Launch ownership ([`program`])
//!
//! A program publishes what the dispatcher needs without replaying planner
//! logic: launches as `Size` expressions, the extent map, the selection
//! predicate, zeroed scratch declarations. The CPU engine chunks
//! one-dimensional lane grids, which the Cranelift printer respects.
//!
//! # Targets ([`target`])
//!
//! A [`Target`] states subgroup width, workgroup and grid limits, shared
//! memory, vector rules, fragment table, math library, fill rules and the set
//! of named operations its printer lowers. Builders read it; the validator
//! enforces it. Runtime facts are matched in `faber`, never in the runtimes.
//!
//! # The escape-hatch rule ([`capability`])
//!
//! There is no `Intrinsic` or `TargetOp` node. Builders emit only named KIR
//! operations; target specifics live in a printer as the lowering of a name
//! (for example DPP or `ds_bpermute` for a subgroup fold on AMD, `mulhi` for
//! `MulHi`). A printer that cannot lower a name refuses the program by name,
//! and the validator prints a per-target capability report, so a missing body
//! is a printed refusal list, never a silent fallback. A new named operation
//! whose numerics are target-defined needs documented numeric semantics, an
//! oracle reference or stated tolerance, and validator support by name.
//!
//! # Validation ([`validate`](mod@validate))
//!
//! Every program is validated before printing, and a failing program is
//! refused by name. [`validate::validate`] checks types, lane-store ownership and the pinned parameter signature as
//! well as the structural, uniformity, target and capability rules. A check
//! that cannot run must be named in the report, never silently passed.
//!
//! # Writing programs ([`build`]) and printing them ([`printer`])
//!
//! [`build::ProgramBuilder`] and [`build::KernelBuilder`] are the one way
//! builders and tests write KIR: they hand out fresh variable and fragment ids,
//! give scope-aware nested blocks for `If`, `For` and `Loop`, and have helpers
//! for every statement ([`build::KernelBuilder`]) and expression
//! ([`build::expr`]). A device printer implements [`printer::Printer`]: it
//! validates first, refuses by name what it cannot lower, and returns the
//! printed artifact with each stage's entry symbol, launch and bindings.
//!
//! # Out of scope
//!
//! Device-side allocation stays host-owned (no KIR operation). Generic
//! optimization passes over KIR (CSE, a general vectorizer) are not planned:
//! builders and the proven-stride lowering own those jobs.
//!
//! # Dispatch records ([`record`])
//!
//! A printed class program reaches the dispatcher as a serializable
//! [`DispatchRecord`]: selection predicate, stages (entry, launch, bindings,
//! span), extent map and scratch. Classes are an ordered list whose last
//! member is `Always`; the first class whose predicate holds is launched.
//!
//! # The text dump ([`dump`])
//!
//! A stable, deterministic text format for golden tests and device-kernel
//! debugging.

pub mod build;
pub mod capability;
mod carrier;
pub mod constants_block;
pub mod decimal;
pub mod dump;
pub mod fold;
pub mod fragment;
pub mod ir;
pub mod lane_expr;
pub mod legalize;
pub mod math_bounds;
pub mod narrow;
mod ownership;
pub mod param;
pub mod printer;
pub mod program;
pub mod program_codec;
pub mod range;
pub mod read_window;
pub mod record;
pub mod scan;
pub mod semantics;
pub mod size;
pub mod target;
pub mod target_codec;
pub mod types;
mod typing;
pub mod uniformity;
pub mod validate;
mod walk;
pub mod word_uses;

pub use capability::{CapabilityReport, Feature, Requirement};
pub use carrier::proven_index_wrap_sites;
pub use constants_block::{ConstantEntry, ConstantValue, ConstantsBlock, LayoutError, PackError};
pub use fold::{Domain, Fold, FoldOp, FoldOrder, FoldScope};
pub use fragment::{FragId, FragShape, FragmentEntry, FragmentSpec};
pub use ir::{
    Block, Expr, FAULT_FATAL_ARITHMETIC, FAULT_FATAL_BOUNDS, FAULT_FATAL_CROSS_ENTROPY_ZERO_WEIGHT,
    FAULT_FATAL_GATHER_BOUNDS, FAULT_FATAL_GATHER_SIGNED_BOUNDS, FragEpilogue, Place, SerialLaw,
    Stmt, VarId, WordOp, fault_record_layout,
};
pub use legalize::{Legal, LegalizeError, check_legal, legalize};
pub use narrow::narrow_proven;
pub use ownership::lane_stripes;
pub use param::{Access, AlignFact, BoundParam, ExtentMap, Param};
pub use printer::{Artifact, Binding, BindingSource, PrintError, Printed, PrintedStage, Printer};
pub use program::{
    ClassPredicate, Determinism, FAULT_LANE_LIMIT, FaultLaneError, Kernel, KernelDomain, Launch,
    OwnedWrite, Program, RoutineCall, RoutineOp, RoutineOpKind, Scratch, ScratchInit, SlotLaunch,
    SlotPredicate, SpanReason, Stage, StageSpan, StageWork, UnitOrder, WriteTarget, WriteTile,
    check_fault_lanes, check_fault_lanes_with_limit, check_slot_index_domain,
};
pub use radix_syntax::KernelTier;
pub use read_window::{grid_read_windows, lane_read_windows};
pub use record::{
    DispatchRecord, RecordError, ResolvedOwnedWrite, ResolvedRecord, ResolvedStage, StageRecord,
    check_classes, select_resolved,
};
pub use semantics::{
    KERNEL_ATOL, KERNEL_RTOL, KERNEL_TOLERANCE, KernelTolerance, kernel_within_tolerance,
};
pub use size::{ExtentBindings, NamedExtents, Size, SizeError, SlotSize};
pub use target::{Target, TargetId, TargetKind};
pub use types::{ElemType, Record, ScalarType, Type};
pub use validate::{ValidationError, ValidationReport, validate};
pub use walk::{for_each_expr, for_each_expr_in_block};
