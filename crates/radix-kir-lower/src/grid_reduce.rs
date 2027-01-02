//! Whole-grid reduction through KIR: one fold over a tensor's elements, many
//! workgroups, one or two combine stages sharing a partials scratch, plus a
//! separate terms stage ahead of them when a computed term cannot fuse.
//!
//! # The order
//!
//! The reduction is one `Defined` fold with a grid stage
//! ([`radix_kir::fold::defined_grid_fold`] is its reference): element `i`
//! goes to slot `(i / 256) mod W` and partial `i mod 256`; `W =
//! max(1, min(ceil(n / 256), cap))` where `cap` is the target's
//! `grid_partial_cap`. Each slot folds like a plain 256-partial fold (ascending
//! per partial, then the halving tree); the `W` slot values then fold the same
//! way. The ordered operations (`Max`, `Min`) follow the combine law: value
//! descending, coordinates ascending, a number beats NaN, NaN beats unseen,
//! never `fmax`/`simd_max`. The coordinates are domain indices of each stage,
//! so two equal values of different bits (`+0.0` and `-0.0`) resolve by that
//! order, not by the first element of the source.
//!
//! The CPU (Cranelift) float `Sum` and `Product`, unless explicitly
//! ordered, use the reference runner's canonical order: fixed 1,024-element blocks folded left
//! to right and then the block partials left to right. That order needs one
//! slot per block, so `W = max(1, ceil(n / 1024))` and is not capped: a cap
//! would fold several blocks into one accumulator, which is a different order.
//! Every other grid reduction keeps the 256-partial order above.
//!
//! # The stages
//!
//! * **Phase 1** (`<name>.partials`): `W` workgroups of 256 lanes. Workgroup
//!   `s` is slot `s`; its workgroup fold carries the grid-stage data and runs
//!   over its own elements (`j` is element `(j / 256) * 256 * W + s * 256 +
//!   j mod 256`; the domain is padded to a whole number of blocks, so every
//!   slot has the same count). A padded position reads element 0 (so a
//!   maximum or minimum sees a duplicate of an existing element, never an
//!   invented value) or, for `Sum` and `Product`, contributes the identity.
//!   Lane 0 writes the slot's value to `partials[s]`.
//! * **Phase 2** (`<name>.combine`): one workgroup of 256 lanes folds the `W`
//!   partials with the plain 256-partial order and lane 0 stores the result.
//!
//! Both stages keep the whole grid's values for `W`, so a split or retried
//! launch computes the same bits. The stages run on the first partition
//! ([`SpanReason::Staged`]).
//!
//! # The single-pass form
//!
//! [`GridCombine::LastWorkgroup`] folds the same slots in one launch: every
//! workgroup writes its slot, fences, and takes a ticket from a zeroed
//! counter; the workgroup that takes the last ticket (every other slot is
//! visible by then) runs the stage-2 fold and stores. A workgroup broadcast
//! publishes the last-workgroup flag from lane 0 through shared memory, so the
//! branch containing the stage-2 fold is uniform. The bits equal the two-stage
//! form's. The single pass needs
//! a bounded, ungrouped, non-`d64`-sum reduction on Metal, NVPTX or AMDGCN; a
//! deterministic program, a grouped reduction, a `d64` sum,
//! Cranelift and any target without last-workgroup support keep the two stages.
//!
//! # A computed term
//!
//! A term that computes (a helper with arithmetic, branches and calls) takes
//! one of three forms for an ungrouped, non-arg reduction; only the first,
//! the expression form, reaches Cranelift (the other two need a fault record
//! over element-indexed lanes). A term whose value is a proven non-faulting
//! expression per element — no captures, bounded safe branches and mutable
//! bindings, and supported expression forms (a float fold takes float
//! arithmetic; an integer fold, including a `d64` sum's `i64` mantissa term,
//! wrapping and bitwise forms, and checked arithmetic whose operands the
//! interval proof bounds — typed constants of any integer width, element lanes, bindings
//! and branch merges — with every intermediate inside ruling 17's envelope
//! and the value inside the fold type's range) — inlines into the fold's
//! element
//! ([`crate::lane::term_value_expr`]): no `terms` scratch and no stage ahead
//! of the fold. Any other term whose statements cannot
//! fault (no `Fault` at any nesting depth) and that captures
//! no tensor fuses into phase 1 itself when every expression is proven safe,
//! including integer intermediates of float terms. Plain integer conversions
//! of record fields fuse only when the source range fits the destination.
//! Wrapping left shifts are
//! admitted when their literal count is in `0..=63`; unknown or negative
//! counts remain staged. Counted and uncounted loops may fuse when their
//! bounds and bodies pass the same safety proof; unsupported effects and
//! unproved expression or statement forms retain the separate stage. In the
//! fused form:
//! the lanes evaluate the term over their fold partial's own positions — the
//! fold's index formula — and write the values to a `terms` scratch; lane 0
//! evaluates the term at element 0 into a one-cell shared array, because a
//! padded position of a maximum or minimum folds a duplicate of element 0,
//! which another workgroup owns; a barrier and a device-acquire fence then
//! hand the written cells to the fold, whose element reads `terms` (a padded
//! position selects the shared element-0 value, or the identity of a sum or
//! product). Scalar and record captures bind to phase 1 as they bound to the
//! terms stage. One launch fewer, and the fold's order and bits are
//! unchanged. Every other computed term runs in a stage ahead of the fold:
//! lane `i` evaluates the term helper over its coordinates and element,
//! inlined ([`crate::lane::lower_term`]), and writes it to a `terms` scratch;
//! the fold then reads `terms` instead of the source. Either way the fold's
//! order is unchanged. The source may be any numeric cell the term lowering
//! takes; the term is any numeric type whose fold the proof covers. An `all` or
//! `any` instead folds a boolean source or boolean predicate term in its own
//! type, with padded positions taking that quantifier's identity (`true` for
//! `all`, `false` for `any`).
//!
//! The staged term may capture tensors and scalars of the kernel
//! ([`TermStage::captures`]) in an ungrouped reduction. It may then fault, as
//! a lane kernel does (an unproven index into a captured tensor outside its
//! cells, a zero divisor): the terms stage binds the fault record and the
//! lowest faulting element wins. A fold's element is one expression with no
//! statement position, and phase 1's lanes are slots, not elements — a fault
//! there would name a lane, not the lowest faulting element — which is why a
//! term that can fault, or reads a captured tensor it may index outside its
//! cells, never fuses.
//!
//! # Grouped reductions
//!
//! A grouped sum, product or extremum folds each bucket in a blocked order of its own:
//! see [`build_grouped`] (private; the form is [`GridReduceSpec::group`]).
//!
//! # Argmax and argmin
//!
//! `ArgMax` and `ArgMin` return the source index of the winning element: the
//! greatest (or least) value, the lowest index on a tie, a number over a NaN
//! and, in an all-NaN source, index zero (the language's rule for
//! arg-extrema, which the ordered combine law of [`radix_kir::fold`] states).
//! Integer elements widen to the fold type ([`fold_type`]: `i64` or `u64`)
//! before they fold, so a tie is still the lowest source index.
//!
//! The fold's coordinates are domain indices, so the slots of an arg
//! reduction are contiguous ranges, not the interleaved blocks of a sum:
//! slot `s` owns elements `s * B .. (s + 1) * B`, `B = ceil(n / W)`. A slot's
//! workgroup fold returns the domain index of its winner (the lowest on a
//! tie, which is the lowest source index inside the slot); lane 0 writes the
//! winner's value to `partials[s]` and its source index to `winners[s]`. The
//! second stage folds `partials` with the same fold and the slot it returns is
//! the lowest slot holding the best value, which, the slots being contiguous
//! and ascending, holds the lowest source index among the ties. The result is
//! `winners[slot]`. A padded position reads element 0 and an index past the
//! source stores index 0: a duplicate of the real element 0, which slot 0
//! always outranks or ties, so the answer never depends on the padding. A term
//! may compute.
//!
//! The winner's index reaches the destination as one cell, or, for
//! [`ArgCoords::RowMajor`] (an arg op, a rank of two or more and a constant
//! index), as `rank` cells from the destination index: the flat index is split
//! last axis first, each coordinate at `out[base + axis]`. Any other use of a
//! coordinate tuple is refused by name.
//!
//! # Integer elements
//!
//! Integer arithmetic is exact in the ether, so an integer fold needs no
//! order: a sum, product, maximum or minimum of integers is the same value
//! whatever the slots, partials and tree that meet it, and the oracle folds it
//! with one ascending accumulator ([`radix_kir_oracle`]'s integer fold). The
//! recipe is the float one with the elements widened exactly to the fold type
//! ([`fold_type`]: `i64` for a signed element, `u64` for an unsigned one), the
//! padded positions of a sum or product holding the integer identity, and the
//! partials kept in that type. The result lands in the destination cell by the
//! cell's own policy ([`GridReduceSpec::output_policy`]): the fold's value is
//! exact, and the store traps, wraps or saturates it as the cell says. A
//! running value that leaves ruling 17's envelope is a fault of the fold.
//!
//! A `d64` sum cannot fold the mantissa in one word: the total of several
//! `i64` mantissas leaves the `i64` range even when it fits the `d64` cell.
//! It folds the mantissa split in two, an `i64` sum of `m >> 32` (the high
//! word, arithmetic) and a `u64` sum of `m & 0xFFFF_FFFF` (the low word), into
//! `<name>.partials` and `<name>.partials_lo`. The lane-0 epilogue of the
//! combine carries the low sum's 32-bit overflow into the high sum
//! (`carry = lo >> 32`, `H = hi + carry`, `low = lo & 0xFFFF_FFFF`) and stores
//! `H * 2^32 + low`, which is the exact total of the mantissas. `H` is the
//! total of the high words, so the total fits the `d64` cell exactly when `H`
//! fits `i32`; outside that range, and for a source of more than `2^32`
//! elements (which the low word's `u64` sum could not hold), the epilogue
//! faults ([`radix_kir::FAULT_FATAL_ARITHMETIC`]) instead of storing, and the
//! reconstruction runs only when it cannot leave the `i64` range.
//!
//! # Not admitted (refused by name)
//!
//! A zero-element source (the dispatcher answers it before launch), grouped
//! arg reductions, a grouped reduction
//! whose term captures, and every `d64` form
//! other than an ungrouped exact sum, maximum or minimum (a product, an arg
//! extremum, a grouped reduction, and a single-pass sum or extremum).

use crate::LowerError;
use radix_kir::build::expr::{
    add, and, bit_and, bit_or, buffer_at, convert, div, eq, ge, group_x, index, le, lit_f32,
    lit_f64, lit_int, lit_u32, lit_u64, load, lt, mul, ne, not, or, rem, select, shr, sub,
    thread_x, workgroup_broadcast,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::fold::{GridStage, HalvingTree, SlotOrder};
use radix_kir::ir::{ArithOp, AtomicOp, MemoryOrder, Scope, StorePolicy};
use radix_kir::{
    Access, Block, Determinism, Expr, FoldOp, FoldOrder, FoldScope, KernelTier, Launch, Program,
    ScalarType, ScratchInit, Size, SpanReason, StageSpan, Stmt, Target, TargetKind, Type, VarId,
};
use std::collections::HashMap;

#[path = "grid_reduce_arg_rows.rs"]
pub(crate) mod arg_rows;
pub(crate) use arg_rows::build_arg_rows;
#[path = "grid_reduce_rows.rs"]
mod rows;
pub(crate) use rows::build_rows;
#[path = "grid_ordered_group.rs"]
mod ordered_group;
#[path = "grid_virtual_grouped.rs"]
mod virtual_grouped;
use virtual_grouped::{build_virtual_grouped_arg, build_virtual_grouped_sum};
#[path = "grid_virtual_reads.rs"]
mod virtual_reads;

/// Lanes of every workgroup of both stages.
pub const GRID_LANES: u32 = 256;

/// The partial count of both stages' fold order.
pub const GRID_FOLD_PARTIALS: u32 = radix_mir::abi::kernel_vocabulary::GRID_REDUCE_WORKGROUP;

/// The canonical block size of an unordered CPU or Metal float sum or product.
///
/// The reference runner folds 1,024 row-major terms left to right, then folds
/// the block partials left to right.
pub const FLOAT_GRID_BLOCK: u64 = 1_024;

/// The lanes of a workgroup of a reduction's stages and the scope its folds are realized in.
///
/// A GPU workgroup is [`GRID_LANES`] lanes that fold cooperatively. A CPU lane is a workgroup of
/// one that folds alone: its fold is serial, in the same defined order, so the slots and the
/// partials are the same and every slot is a lane that runs in parallel with the others.
fn stage_shape(target: &Target) -> (u32, FoldScope) {
    if target.kind == TargetKind::Cranelift {
        (1, FoldScope::Serial)
    } else {
        (GRID_LANES, FoldScope::Workgroup)
    }
}

/// How the slots of a grid reduction combine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridCombine {
    /// A second stage: one workgroup folds the partials.
    TwoStage,
    /// One launch: the last workgroup to finish folds the partials. Bounded
    /// programs only.
    LastWorkgroup,
}

/// Everything a grid-reduce program is built from.
#[derive(Debug, Clone, PartialEq)]
pub struct GridReduceSpec {
    /// Pin the halving tree even on targets with a legacy canonical float order.
    pub ordered: bool,
    pub name: String,
    pub op: FoldOp,
    /// The element type of the source buffer: `F32` or `F64` when the term is
    /// the element itself (and then the type of the fold), any numeric cell
    /// type when [`Self::term`] computes.
    pub elem: ScalarType,
    /// The family of the folded value: a plain number or the stored decimal
    /// `d64`, whose fold runs over its `i64` mantissa at one scale.
    pub value: crate::lane::ReduceValue,
    /// A term that computes on its element: a stage before the fold writes
    /// every element's term to a scratch, and the fold reads that.
    pub term: Option<TermStage>,
    /// Source-free, constant-shape domain; coordinates bind the term and mask.
    pub virtual_domain: Option<VirtualDomain>,
    /// Bucket keys: the reduction is grouped, `output` is the tensor of
    /// buckets (row-major over the key axes) and `out_index` is unused. Sum
    /// product and float or integer extrema; see [`build_grouped`].
    pub group: Option<crate::scan::ScanGroup>,
    /// What the group keys capture from the kernel (read-only), bound to every
    /// stage that computes a bucket. Shared by all axes: the group expression
    /// captures once and repeats per key.
    pub group_captures: Vec<TermCapture>,
    /// Constant for empty extremum buckets, or the native infinity identity.
    /// An integer extremum's constant is exact in this `f64` carrier (the
    /// operand analysis refuses one that rounds).
    pub group_empty: Option<f64>,
    /// The source buffer parameter's name.
    pub input: String,
    /// The destination buffer parameter's name.
    pub output: String,
    pub output_elem: ScalarType,
    /// How the destination cell takes an integer result that does not fit it:
    /// the cell's own policy (a sized integer traps, a modular word wraps, a
    /// saturating word clamps). Float results are cast, and an arg
    /// reduction's index converts plainly, whatever this says.
    pub output_policy: StorePolicy,
    /// The destination index the result is stored at.
    pub out_index: OutIndex,
    /// How an arg reduction's winning index reaches the destination: as the
    /// flat source index, or as the winner's row-major coordinates over the
    /// source's axes.
    pub arg_coords: ArgCoords,
    /// The element count `n` (at least one at run time): a product of
    /// literals and extents.
    pub count: Size,
    pub determinism: Determinism,
    pub combine: GridCombine,
}

/// A computed element over a constant row-major domain, without an input buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct VirtualDomain {
    pub extents: Vec<u64>,
    pub term: TermStage,
    pub membership: Option<VirtualPredicate>,
    /// Optional result-presence destination: one writable u32 cell, 0 or 1.
    /// Required for extrema so an all-excluded domain remains `none`.
    pub result_presence: Option<String>,
    /// Explicit typed literal used by an authored extremum coalesce.
    pub fallback: Option<radix_kir::ir::Constant>,
}

/// Membership shares the term's coordinate variables and guards its evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct VirtualPredicate {
    pub block: Block,
    pub value: Expr,
    pub captures: Vec<TermCapture>,
}

/// How an arg reduction's winning source index is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgCoords {
    /// The winner's flat source index, as one cell.
    Flat,
    /// The winner's row-major coordinates over a `rank`-axis source, as `rank`
    /// consecutive cells from the destination index: axis `a`'s coordinate at
    /// `out[base + a]`.
    RowMajor { rank: u8 },
}

/// Where a reduction stores its result.
#[derive(Debug, Clone, PartialEq)]
pub enum OutIndex {
    /// A constant index, in range.
    Const(u64),
    /// A program-owned one-cell scratch destination, holding the fold's compute type.
    Scratch,
    /// An index the call passes in a scalar parameter of the program, named
    /// `name` and typed `ty`. Unless `proven`, it is checked against `count`
    /// (the destination's cell count) before the store: an index outside it is
    /// a fatal bounds fault whose detail is the index, and nothing is stored.
    Param {
        name: String,
        ty: ScalarType,
        count: Size,
        proven: bool,
    },
}

struct Destination {
    place: radix_kir::Place,
    guard: Option<(Expr, Expr)>,
}

/// The destination of the result, declared in `kernel`: the store place, and
/// the bounds guard of an index no proof covers.
fn destination(
    kernel: &mut KernelBuilder,
    out: Option<&radix_kir::build::BufferRef>,
    out_index: &OutIndex,
    unchecked_indexing: bool,
) -> Result<Destination, LowerError> {
    match out_index {
        OutIndex::Scratch => Ok(Destination {
            place: radix_kir::build::expr::scratch_at("grid_reduced", lit_u32(0)),
            guard: None,
        }),
        OutIndex::Const(index) => {
            let index = u32::try_from(*index).map_err(|_| LowerError::Shape {
                reason: "a destination index above 2^32 - 1",
                class: crate::RefusalClass::Impossible,
            })?;
            let out = out.ok_or(LowerError::Shape {
                reason: "a reduction destination buffer is missing",
                class: crate::RefusalClass::Internal,
            })?;
            Ok(Destination {
                place: out.at(lit_u32(index)),
                guard: None,
            })
        }
        OutIndex::Param {
            name,
            ty,
            count,
            proven,
        } => {
            let index = kernel.scalar(name, *ty);
            let signed = convert(index.clone(), ScalarType::I64);
            let guard = if *proven || unchecked_indexing {
                None
            } else {
                let count = size_expr(kernel, count)?;
                let outside = radix_kir::build::expr::or(
                    lt(
                        signed.clone(),
                        radix_kir::build::expr::lit_int(ScalarType::I64, 0),
                    ),
                    radix_kir::build::expr::ge(signed.clone(), convert(count, ScalarType::I64)),
                );
                Some((outside, signed))
            };
            let out = out.ok_or(LowerError::Shape {
                reason: "a reduction destination buffer is missing",
                class: crate::RefusalClass::Internal,
            })?;
            Ok(Destination {
                place: out.at(convert(index, ScalarType::U32)),
                guard,
            })
        }
    }
}

/// Store `total` at the destination from lane 0, after the bounds guard, by
/// `policy`.
fn store_result(
    kernel: &mut KernelBuilder,
    destination: &Destination,
    total: Expr,
    policy: StorePolicy,
) {
    if let Some((outside, detail)) = &destination.guard {
        kernel.if_then(outside.clone(), |k| {
            k.fault(radix_kir::FAULT_FATAL_BOUNDS, Some(detail.clone()));
        });
    }
    kernel.store_with(
        destination.place.clone(),
        total,
        radix_kir::types::AccessWidth::W1,
        policy,
    );
}

/// The row-major coordinate store of an arg reduction: the destination buffer,
/// its constant base index, and each source axis's extent, last to first.
struct ArgStore<'a> {
    out: &'a radix_kir::build::BufferRef,
    base: u32,
    axes: Vec<(u8, Expr)>,
}

/// The coordinate store of `spec`, or `None` for a flat winner index. `check`
/// admits the row-major form only for an arg reduction of rank two or more
/// stored at a constant index.
fn arg_store<'a>(
    spec: &GridReduceSpec,
    kernel: &mut KernelBuilder,
    out: Option<&'a radix_kir::build::BufferRef>,
) -> Result<Option<ArgStore<'a>>, LowerError> {
    let ArgCoords::RowMajor { rank } = spec.arg_coords else {
        return Ok(None);
    };
    let out = out.ok_or(LowerError::Shape {
        reason: "a reduction destination buffer is missing",
        class: crate::RefusalClass::Internal,
    })?;
    let OutIndex::Const(base) = spec.out_index else {
        return Err(LowerError::Shape {
            reason: "an arg coordinate tuple not stored at a constant index",
            class: crate::RefusalClass::Impossible,
        });
    };
    let base = u32::try_from(base).map_err(|_| LowerError::Shape {
        reason: "a destination index above 2^32 - 1",
        class: crate::RefusalClass::Impossible,
    })?;
    let axes = (0..rank)
        .rev()
        .map(|axis| Ok((axis, size_expr(kernel, &Size::extent(&spec.input, axis))?)))
        .collect::<Result<Vec<_>, LowerError>>()?;
    Ok(Some(ArgStore { out, base, axes }))
}

/// A reduction term that computes: the statements and the value of the term
/// helper over the element's coordinates and the element itself. The ids are
/// the term's own, fixed (see [`crate::scan::KEY_VAR_BASE`]).
#[derive(Debug, Clone, PartialEq)]
pub struct TermStage {
    /// One `u64` variable per source axis, bound to the element's coordinates.
    pub coords: Vec<VarId>,
    /// The element, bound to its source cell widened to `element_scalar`. A
    /// vector element is `element_lanes` consecutive variables from this one,
    /// one per lane, each bound to its cell of the source (`lanes` cells per
    /// element).
    pub element: VarId,
    pub element_scalar: ScalarType,
    /// The lane count of a vector element; one for a scalar element.
    pub element_lanes: u8,
    pub block: Block,
    pub value: Expr,
    /// The term's type, and so the fold's.
    pub value_scalar: ScalarType,
    /// What the term captures from the kernel, bound to the terms stage in
    /// this order. A term that captures can fault (an index into a captured
    /// tensor that no proof covers), which the stage reports in its fault
    /// record: the lowest faulting element wins.
    pub captures: Vec<TermCapture>,
}

/// A kernel operand a reduction term captures: read-only, bound to the terms
/// stage under its binding's name.
#[derive(Debug, Clone, PartialEq)]
pub enum TermCapture {
    /// A tensor of `elem` cells; `axes` are the axes whose run-time extents
    /// the term reads (a tensor of run-time shape).
    Tensor {
        name: String,
        elem: ScalarType,
        axes: Vec<u8>,
        /// The element count of a tensor of static shape; `None` for a tensor
        /// of run-time shape, which no literal can bound.
        static_count: Option<u64>,
        /// The extent of every axis of a tensor whose type fixes them all, in
        /// axis order; `None` otherwise. A literal the term multiplies a
        /// coordinate by is that axis's extent only when it equals the one
        /// here.
        static_extents: Option<Vec<u64>>,
    },
    /// A by-value scalar.
    Scalar { name: String, ty: ScalarType },
    /// A record, bound as one packed parameter and read by field.
    Record {
        name: String,
        record: radix_kir::Record,
    },
}

/// The first variable id of a reduction's term.
pub const TERM_VAR_BASE: u32 = crate::scan::KEY_VAR_BASE + 5 * crate::scan::KEY_VAR_SPAN;

/// The slot count `W` of an `n`-element reduction on `target`.
pub fn slots(count: &Size, target: &Target) -> Size {
    slots_of_blocks(count, target, u64::from(GRID_FOLD_PARTIALS))
}

/// The slot count of a reduction cut into `block`-element slots, capped by the
/// target's partial cap and never zero.
fn slots_of_blocks(count: &Size, target: &Target, block: u64) -> Size {
    Size::Max(
        Box::new(Size::Min(
            Box::new(Size::DivCeil(
                Box::new(count.clone()),
                Box::new(Size::lit(block)),
            )),
            Box::new(Size::lit(u64::from(target.fill.grid_partial_cap))),
        )),
        Box::new(Size::lit(1)),
    )
}

/// A `Size` as a `u64` expression, declaring the extents it reads. Products
/// of extents are element counts, so they are computed in 64 bits.
pub(crate) fn size_expr(kernel: &mut KernelBuilder, size: &Size) -> Result<Expr, LowerError> {
    IndexWord::U64.size_expr(kernel, size)
}

/// Index word width used by ungrouped grid-reduction stage-1 indexing.
/// Targets without `Feature::Int64` (such as WGSL) stay in 32-bit unsigned
/// arithmetic whenever the target's partial cap guarantees `at <= u32::MAX`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum IndexWord {
    U32,
    U64,
}

impl IndexWord {
    fn lit(self, value: u32) -> Expr {
        match self {
            Self::U32 => lit_u32(value),
            Self::U64 => lit_u64(u64::from(value)),
        }
    }

    fn widen(self, value: Expr) -> Expr {
        match self {
            Self::U32 => value,
            Self::U64 => convert(value, ScalarType::U64),
        }
    }

    fn size_expr(self, kernel: &mut KernelBuilder, size: &Size) -> Result<Expr, LowerError> {
        let two =
            |kernel: &mut KernelBuilder, a: &Size, b: &Size| -> Result<(Expr, Expr), LowerError> {
                Ok((self.size_expr(kernel, a)?, self.size_expr(kernel, b)?))
            };
        Ok(match (self, size) {
            (Self::U32, Size::Literal(value)) => {
                let value = u32::try_from(*value).map_err(|_| LowerError::Shape {
                    reason: "a reduction extent that does not fit 32 bits",
                    class: crate::RefusalClass::Internal,
                })?;
                lit_u32(value)
            }
            (Self::U64, Size::Literal(value)) => lit_u64(*value),
            (Self::U32, Size::Extent { buffer, axis }) => kernel.extent(buffer, *axis),
            (Self::U64, Size::Extent { buffer, axis }) => {
                convert(kernel.extent(buffer, *axis), ScalarType::U64)
            }
            (_, Size::Add(a, b)) => {
                let (a, b) = two(kernel, a, b)?;
                add(a, b)
            }
            (_, Size::Sub(a, b)) => {
                let (a, b) = two(kernel, a, b)?;
                sub(a, b)
            }
            (_, Size::Mul(a, b)) => {
                let (a, b) = two(kernel, a, b)?;
                mul(a, b)
            }
            (Self::U32, Size::DivCeil(a, b)) => {
                let (a, b) = two(kernel, a, b)?;
                // Guard zero divisors and avoid `a + (b - 1)` / `a - 1` so every
                // intermediate fits `u32` even under eager `select` evaluation.
                let b = select(eq(b.clone(), lit_u32(0)), lit_u32(1), b);
                add(
                    div(a.clone(), b.clone()),
                    select(eq(rem(a, b), lit_u32(0)), lit_u32(0), lit_u32(1)),
                )
            }
            (Self::U64, Size::DivCeil(a, b)) => {
                let (a, b) = two(kernel, a, b)?;
                // A divisor that cannot be zero: the builder only divides by
                // literals and by `W`, which is at least one.
                let b = select(eq(b.clone(), lit_u64(0)), lit_u64(1), b);
                div(add(a, sub(b.clone(), lit_u64(1))), b)
            }
            (_, Size::Min(a, b)) => {
                let (a, b) = two(kernel, a, b)?;
                select(lt(a.clone(), b.clone()), a, b)
            }
            (_, Size::Max(a, b)) => {
                let (a, b) = two(kernel, a, b)?;
                select(lt(a.clone(), b.clone()), b, a)
            }
            (_, Size::RoundDown { .. }) => {
                return Err(LowerError::Shape {
                    reason: "a reduction extent that rounds down",
                    class: crate::RefusalClass::Impossible,
                });
            }
        })
    }
}

fn size_supports_u32(size: &Size) -> bool {
    match size {
        Size::Literal(value) => u32::try_from(*value).is_ok(),
        Size::Extent { .. } => true,
        Size::Mul(a, b) => match (a.as_ref(), b.as_ref()) {
            (Size::Literal(x), Size::Literal(y)) => u32::try_from(*x)
                .ok()
                .zip(u32::try_from(*y).ok())
                .is_some_and(|(x, y)| x.checked_mul(y).is_some()),
            _ => size_supports_u32(a) && size_supports_u32(b),
        },
        Size::DivCeil(a, b) | Size::Min(a, b) | Size::Max(a, b) => {
            size_supports_u32(a) && size_supports_u32(b)
        }
        Size::Add(_, _) | Size::Sub(_, _) | Size::RoundDown { .. } => false,
    }
}

fn expr_mentions_any_var(expr: &Expr, vars: &[VarId]) -> bool {
    if vars.is_empty() {
        return false;
    }
    if let Expr::Var(var) = expr
        && vars.contains(var)
    {
        return true;
    }
    expr.children()
        .into_iter()
        .any(|child| expr_mentions_any_var(child, vars))
}

fn grid_index_word(
    spec: &GridReduceSpec,
    layout: &GridLayout,
    plan: &TermPlan,
    target: &Target,
) -> IndexWord {
    if target.supports(radix_kir::capability::Feature::Int64)
        || layout.decimal_sum
        || matches!(layout.compute, ScalarType::I64 | ScalarType::U64)
        || is_arg(spec.op)
        || spec.group.is_some()
        || spec.virtual_domain.is_some()
        || plan.terms.is_some()
        || layout.block != u64::from(GRID_FOLD_PARTIALS)
    {
        return IndexWord::U64;
    }
    if let Some(term) = &spec.term {
        let fused_ok = term.element_lanes == 1
            && term.coords.len() <= 1
            && plan
                .fused
                .as_ref()
                .is_some_and(|fused| !expr_mentions_any_var(&fused.value, &term.coords));
        if !fused_ok {
            return IndexWord::U64;
        }
    }
    let cap = u64::from(target.fill.grid_partial_cap);
    let block = u64::from(GRID_FOLD_PARTIALS);
    let max_span_fits_u32 = cap > 0
        && radix_kir::program::INDEX_LIMIT
            .div_ceil(block)
            .div_ceil(cap)
            .checked_mul(cap)
            .and_then(|v| v.checked_mul(block))
            .is_some_and(|v| v <= u64::from(u32::MAX) + 1);
    if max_span_fits_u32
        && size_supports_u32(&spec.count)
        && size_supports_u32(&layout.slot_count)
        && size_supports_u32(&layout.domain)
    {
        IndexWord::U32
    } else {
        IndexWord::U64
    }
}

/// The type a fold of `elem` values folds in: a float or bool in its own type, an
/// integer widened exactly to `i64` (signed) or `u64` (unsigned), the carriers
/// that hold every value of ruling 17's envelope a device word can. `None`
/// for any other type.
fn fold_type(elem: ScalarType) -> Option<ScalarType> {
    match elem {
        ScalarType::F32 | ScalarType::F64 | ScalarType::Bool => Some(elem),
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => {
            Some(ScalarType::I64)
        }
        ScalarType::U8 | ScalarType::U16 | ScalarType::U32 | ScalarType::U64 => {
            Some(ScalarType::U64)
        }
        // Storage-only and raw-bits types do not fold.
        ScalarType::F16
        | ScalarType::Bf16
        | ScalarType::B8
        | ScalarType::B16
        | ScalarType::B32
        | ScalarType::B64 => None,
    }
}

/// `value` of type `from`, as the fold type `to` (an exact widening for an
/// integer).
fn widened(value: Expr, from: ScalarType, to: ScalarType) -> Expr {
    if from == to {
        value
    } else {
        convert(value, to)
    }
}

/// `value` of type `compute`, as the type of the cell it is stored to.
fn stored(value: Expr, compute: ScalarType, cell: ScalarType) -> Expr {
    if compute == cell {
        value
    } else {
        convert(value, cell)
    }
}

fn identity(op: FoldOp, ty: ScalarType) -> Option<Expr> {
    if ty == ScalarType::Bool {
        return match op {
            FoldOp::All => Some(radix_kir::build::expr::lit_bool(true)),
            FoldOp::Any => Some(radix_kir::build::expr::lit_bool(false)),
            FoldOp::Sum
            | FoldOp::Product
            | FoldOp::Max
            | FoldOp::Min
            | FoldOp::ArgMax
            | FoldOp::ArgMin
            | FoldOp::Count
            | FoldOp::Mean => None,
        };
    }
    let value = match op {
        FoldOp::Sum => 0,
        FoldOp::Product => 1,
        FoldOp::Max
        | FoldOp::Min
        | FoldOp::ArgMax
        | FoldOp::ArgMin
        | FoldOp::All
        | FoldOp::Any
        | FoldOp::Count
        | FoldOp::Mean => return None,
    };
    Some(match ty {
        ScalarType::F64 => lit_f64(f64::from(u8::try_from(value).ok()?)),
        ScalarType::F32 => lit_f32(f32::from(u8::try_from(value).ok()?)),
        ScalarType::I8
        | ScalarType::I16
        | ScalarType::I32
        | ScalarType::I64
        | ScalarType::U8
        | ScalarType::U16
        | ScalarType::U32
        | ScalarType::U64
        | ScalarType::F16
        | ScalarType::Bf16
        | ScalarType::Bool
        | ScalarType::B8
        | ScalarType::B16
        | ScalarType::B32
        | ScalarType::B64 => lit_int(ty, value),
    })
}

/// Whether `op` returns the index of its winner instead of a value.
fn is_arg(op: FoldOp) -> bool {
    matches!(op, FoldOp::ArgMax | FoldOp::ArgMin)
}

pub(crate) fn check(spec: &GridReduceSpec) -> Result<(), LowerError> {
    if spec.virtual_domain.is_some() {
        return Err(LowerError::NotYet {
            recipe: "virtual-domain grid reduction",
        });
    }
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Impossible,
    };
    if spec.ordered && spec.combine != GridCombine::TwoStage {
        return Err(shape(
            "an ordered grid reduction without the two-stage combine",
        ));
    }
    let value_ty = spec
        .term
        .as_ref()
        .map_or(spec.elem, |term| term.value_scalar);
    let Some(compute) = fold_type(value_ty) else {
        return Err(shape(
            "a grid reduction over elements that are not floats or integers",
        ));
    };
    if !matches!(
        spec.op,
        FoldOp::Sum
            | FoldOp::Product
            | FoldOp::Max
            | FoldOp::Min
            | FoldOp::ArgMax
            | FoldOp::ArgMin
            | FoldOp::All
            | FoldOp::Any
    ) {
        return Err(shape(
            "a grid reduction other than sum, product, max, min, argmax or argmin",
        ));
    }
    if (compute == ScalarType::Bool) != matches!(spec.op, FoldOp::All | FoldOp::Any) {
        return Err(shape(
            "a grid boolean fold with a non-boolean value or numeric fold with a boolean value",
        ));
    }
    if matches!(spec.op, FoldOp::All | FoldOp::Any) && spec.group.is_some() {
        return Err(shape("a grouped grid all or any"));
    }
    if matches!(spec.op, FoldOp::All | FoldOp::Any) && spec.combine == GridCombine::LastWorkgroup {
        return Err(shape("a single-pass grid all or any"));
    }
    if !matches!(spec.arg_coords, ArgCoords::Flat)
        && !(is_arg(spec.op)
            && matches!(spec.arg_coords, ArgCoords::RowMajor { rank: 2.. })
            && matches!(spec.out_index, OutIndex::Const(_)))
    {
        return Err(LowerError::NotYet {
            recipe: "an arg reduction coordinate tuple stored at a computed index",
        });
    }
    if is_arg(spec.op) {
        if spec.group.is_some() && !arg_rows::is_valid_grouped_arg_spec(spec) {
            return Err(shape(
                "a grouped arg reduction (its result is a coordinate)",
            ));
        }
        if !matches!(
            spec.output_elem,
            ScalarType::I32 | ScalarType::U32 | ScalarType::I64 | ScalarType::U64
        ) {
            return Err(shape("an arg reduction stored to a non-integer cell"));
        }
    } else if compute == ScalarType::Bool {
        if spec.output_elem != ScalarType::Bool {
            return Err(shape(
                "a boolean grid reduction stored to a non-boolean cell",
            ));
        }
    } else if compute.is_float() {
        if !spec.output_elem.is_float() {
            return Err(shape("a float grid reduction stored to a non-float cell"));
        }
    } else if !matches!(
        fold_type(spec.output_elem),
        Some(ScalarType::I64 | ScalarType::U64)
    ) {
        return Err(shape(
            "an integer grid reduction stored to a non-integer cell",
        ));
    }
    if spec.group.is_some()
        && spec.term.as_ref().is_some_and(|term| {
            !term.captures.is_empty()
                && !(spec.op == FoldOp::Sum
                    && !spec.ordered
                    && term.captures.iter().all(|capture| {
                        matches!(
                            capture,
                            TermCapture::Scalar { .. } | TermCapture::Tensor { .. }
                        )
                    }))
        })
    {
        return Err(shape("a grouped grid reduction whose term captures"));
    }
    if spec.value == crate::lane::ReduceValue::D64 {
        if spec.group.is_some() {
            return Err(shape("a grouped grid reduction over d64 elements"));
        }
        match spec.op {
            // The exact sum folds the mantissa in two words; a term is the
            // `i64` mantissa the split reads.
            FoldOp::Sum => {
                if value_ty != ScalarType::I64 {
                    return Err(shape(
                        "a grid sum over d64 elements whose value is not an i64 mantissa",
                    ));
                }
                if spec.combine != GridCombine::TwoStage {
                    return Err(shape("a single-pass grid sum over d64 elements"));
                }
            }
            // A maximum or minimum of mantissas is exact: every operand has
            // the same scale.
            FoldOp::Max | FoldOp::Min => {}
            FoldOp::Product => return Err(shape("a grid product over d64 elements")),
            FoldOp::ArgMax | FoldOp::ArgMin => {
                return Err(shape("an arg reduction over d64 elements"));
            }
            FoldOp::All | FoldOp::Any | FoldOp::Count | FoldOp::Mean => {
                return Err(shape("a grid reduction over d64 elements"));
            }
        }
    }
    if spec.combine == GridCombine::LastWorkgroup && spec.determinism == Determinism::Deterministic
    {
        return Err(shape(
            "the single-pass grid reduction in a deterministic program (it keeps the two stages)",
        ));
    }
    Ok(())
}

/// Whether any nested statement can explicitly report a fault. Such terms
/// need element-indexed lanes in the separate terms stage.
fn contains_fault(block: &[Stmt]) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Fault(_) => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => contains_fault(then_block) || contains_fault(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => contains_fault(body),
        Stmt::Let { .. }
        | Stmt::Var { .. }
        | Stmt::Assign { .. }
        | Stmt::Store { .. }
        | Stmt::Break
        | Stmt::Return
        | Stmt::Barrier
        | Stmt::Atomic { .. }
        | Stmt::Fence { .. }
        | Stmt::Fold(_)
        | Stmt::Scan(_)
        | Stmt::FragFill { .. }
        | Stmt::FragLoad { .. }
        | Stmt::FragStore { .. }
        | Stmt::TileMma { .. }
        | Stmt::Matmul2d { .. } => false,
    })
}

#[path = "grid_reduce_aligned.rs"]
mod aligned;

#[cfg(test)]
#[path = "grid_reduce_aligned_test.rs"]
mod aligned_tests;

#[cfg(test)]
#[path = "grid_reduce_fault_test.rs"]
mod fault_walk_tests;

#[cfg(test)]
#[path = "grid_reduce_arg_rows_test.rs"]
mod grouped_arg_tests;

#[cfg(test)]
#[path = "grid_reduce_test.rs"]
mod plan_tests;

#[cfg(test)]
#[path = "grid_virtual_test.rs"]
mod virtual_tests;

/// The explicit fault and capture prerequisite for statement fusion. This
/// alone does not prove that arbitrary expression evaluation is non-faulting.
pub(crate) fn no_fault_or_tensor_capture(term: &TermStage) -> bool {
    !contains_fault(&term.block)
        && !term
            .captures
            .iter()
            .any(|capture| matches!(capture, TermCapture::Tensor { .. }))
}

// Prove every expression safe independently of the term's result type: a
// float result can still evaluate a faulting integer intermediate. Unknown
// expressions and statement forms stay in the element-indexed stage.
pub(crate) fn safe_statement_term(term: &TermStage) -> bool {
    let mut vars: HashMap<_, _> = term.coords.iter().map(|v| (*v, false)).collect();
    for lane in 0..term.element_lanes {
        vars.insert(
            VarId(term.element.0 + u32::from(lane)),
            term.element_scalar.is_float(),
        );
    }
    safe_block(&term.block, &mut vars, term) && safe_expr(&term.value, &vars, term).is_some()
}

/// The scalar type of a captured record field, when the term captures that
/// record. A non-scalar field has no scalar proof.
fn record_field_type(term: &TermStage, param: &str, field: &str) -> Option<ScalarType> {
    term.captures.iter().find_map(|capture| match capture {
        TermCapture::Record { name, record } if name == param => {
            record.fields.iter().find_map(|f| {
                if f.name != field {
                    return None;
                }
                match &f.ty {
                    Type::Scalar(ty) => Some(*ty),
                    Type::Vector { .. } | Type::Record(_) | Type::Decimal128 => None,
                }
            })
        }
        TermCapture::Tensor { .. } | TermCapture::Scalar { .. } | TermCapture::Record { .. } => {
            None
        }
    })
}

/// Whether a captured scalar binds as a float.
fn scalar_capture_is_float(term: &TermStage, name: &str) -> Option<bool> {
    term.captures.iter().find_map(|capture| match capture {
        TermCapture::Scalar { name: n, ty } if n == name => Some(ty.is_float()),
        TermCapture::Tensor { .. } | TermCapture::Record { .. } | TermCapture::Scalar { .. } => {
            None
        }
    })
}

/// The proof of an integer conversion of a captured record field: exact only
/// when the field's range fits the destination's.
fn converted_field(term: &TermStage, value: &Expr, to: ScalarType) -> Option<bool> {
    let Expr::FieldOf { param, field } = value else {
        return None;
    };
    let source = record_field_type(term, param, field)?;
    let (lo, hi) = radix_kir::semantics::integer_range(source)?;
    let (target_lo, target_hi) = radix_kir::semantics::integer_range(to)?;
    (lo >= target_lo && hi <= target_hi).then_some(false)
}

/// The arithmetic proof of an operator over already-proven operands.
fn safe_arithmetic(op: ArithOp, a: bool, b: bool, wrap_shift_safe: bool) -> Option<bool> {
    match op {
        // A wrapping shift whose count is a proven literal in `0..=63`.
        ArithOp::WrapShl if !a && !b && wrap_shift_safe => Some(false),
        // A checked word operation over two floats.
        ArithOp::Add | ArithOp::Sub | ArithOp::Mul | ArithOp::Div | ArithOp::Rem if a && b => {
            Some(true)
        }
        // Boolean, bitwise or wrapping word operations over non-floats.
        ArithOp::And
        | ArithOp::Or
        | ArithOp::BitAnd
        | ArithOp::BitOr
        | ArithOp::BitXor
        | ArithOp::WrapAdd
        | ArithOp::WrapSub
        | ArithOp::WrapMul
            if !a && !b =>
        {
            Some(false)
        }
        // An unproven operand shape or shift count stays staged.
        ArithOp::Add
        | ArithOp::Sub
        | ArithOp::Mul
        | ArithOp::Div
        | ArithOp::Rem
        | ArithOp::And
        | ArithOp::Or
        | ArithOp::BitAnd
        | ArithOp::BitOr
        | ArithOp::BitXor
        | ArithOp::Shl
        | ArithOp::Shr
        | ArithOp::WrapAdd
        | ArithOp::WrapSub
        | ArithOp::WrapMul
        | ArithOp::WrapShl => None,
    }
}

/// Prove one expression safe. `Some(float)` reports the expression's type
/// family, not its value; the KIR validator checks full types separately.
fn safe_expr(e: &Expr, vars: &HashMap<VarId, bool>, term: &TermStage) -> Option<bool> {
    use radix_kir::ir::{Constant, UnaryOp};

    match e {
        Expr::Const(Constant::Float { .. }) => Some(true),
        Expr::Const(_) => Some(false),
        Expr::Var(v) => vars.get(v).copied(),
        Expr::ScalarOf(name) => scalar_capture_is_float(term, name),
        Expr::FieldOf { param, field } => {
            record_field_type(term, param, field).map(|ty| ty.is_float())
        }
        Expr::Unary(op, value) => {
            let float = safe_expr(value, vars, term)?;
            match op {
                UnaryOp::Neg if float => Some(true),
                UnaryOp::Not | UnaryOp::BitNot if !float => Some(false),
                _ => None,
            }
        }
        Expr::Arith(op, a, b) => {
            let wrap_shift_safe = *op == ArithOp::WrapShl
                && matches!(b.as_ref(), Expr::Const(Constant::Int { value: 0..=63, .. }));
            let a = safe_expr(a, vars, term)?;
            let b = safe_expr(b, vars, term)?;
            safe_arithmetic(*op, a, b, wrap_shift_safe)
        }
        Expr::Compare(_, a, b) => {
            safe_expr(a, vars, term)?;
            safe_expr(b, vars, term)?;
            Some(false)
        }
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            safe_expr(cond, vars, term)?;
            let a = safe_expr(then, vars, term)?;
            (a == safe_expr(otherwise, vars, term)?).then_some(a)
        }
        Expr::Convert {
            value,
            to,
            policy: StorePolicy::Plain,
            ..
        } => {
            safe_expr(value, vars, term)?;
            if to.is_float() {
                Some(true)
            } else {
                converted_field(term, value, *to)
            }
        }
        Expr::Bitcast { value, to } => {
            safe_expr(value, vars, term)?;
            Some(to.is_float())
        }
        Expr::FloatFromBits { bits, .. } => {
            safe_expr(bits, vars, term)?;
            Some(true)
        }
        Expr::FloatToBits { value, .. } => {
            safe_expr(value, vars, term)?;
            Some(false)
        }
        Expr::Math { args, .. } if args.iter().all(|a| safe_expr(a, vars, term) == Some(true)) => {
            Some(true)
        }
        Expr::Fma(a, b, c)
            if [a, b, c]
                .iter()
                .all(|e| safe_expr(e, vars, term) == Some(true)) =>
        {
            Some(true)
        }
        // Every remaining form (loads, places, subgroup and group operations,
        // vector extracts, decimals, extents) has no proof here, so the term
        // stays in the element-indexed stage.
        Expr::Convert { .. }
        | Expr::Math { .. }
        | Expr::Fma(..)
        | Expr::Load { .. }
        | Expr::PackedLoad { .. }
        | Expr::IntDot { .. }
        | Expr::Extract { .. }
        | Expr::Pack { .. }
        | Expr::Dot { .. }
        | Expr::MulHi(..)
        | Expr::Word { .. }
        | Expr::Overflows { .. }
        | Expr::Decimal { .. }
        | Expr::SubgroupBroadcast { .. }
        | Expr::WorkgroupBroadcast { .. }
        | Expr::SubgroupShuffle { .. }
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::SubgroupLane
        | Expr::SubgroupWidth
        | Expr::ExtentOf { .. }
        | Expr::RangeOf(_)
        | Expr::SlabOriginOf(_) => None,
    }
}

/// Prove every statement of a block safe; each branch gets its own copy of
/// the bindings it may extend.
fn safe_block(stmts: &[Stmt], vars: &mut HashMap<VarId, bool>, term: &TermStage) -> bool {
    stmts.iter().all(|stmt| safe_statement(stmt, vars, term))
}

fn safe_statement(stmt: &Stmt, vars: &mut HashMap<VarId, bool>, term: &TermStage) -> bool {
    match stmt {
        Stmt::Var {
            var,
            ty: Type::Scalar(ty),
        } => vars.insert(*var, ty.is_float()).is_none(),
        Stmt::Let { var, value } => {
            safe_expr(value, vars, term).is_some_and(|float| vars.insert(*var, float).is_none())
        }
        Stmt::Assign { var, value } => {
            safe_expr(value, vars, term).is_some_and(|float| vars.get(var) == Some(&float))
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => {
            if safe_expr(cond, vars, term).is_none() {
                return false;
            }
            safe_block(then_block, &mut vars.clone(), term)
                && safe_block(else_block, &mut vars.clone(), term)
        }
        Stmt::For {
            var,
            from,
            to,
            body,
            ..
        } => {
            if safe_expr(from, vars, term) != Some(false)
                || safe_expr(to, vars, term) != Some(false)
            {
                return false;
            }
            let mut inner = vars.clone();
            inner.insert(*var, false).is_none() && safe_block(body, &mut inner, term)
        }
        Stmt::Loop { body } => safe_block(body, &mut vars.clone(), term),
        Stmt::Break => true,
        // Every other statement form (a store, a return, a barrier, an atomic,
        // a nested fold or scan, a fragment or record operation) is unproven.
        Stmt::Var { .. }
        | Stmt::Store { .. }
        | Stmt::Return
        | Stmt::Barrier
        | Stmt::Atomic { .. }
        | Stmt::Fence { .. }
        | Stmt::Fold(_)
        | Stmt::Scan(_)
        | Stmt::FragFill { .. }
        | Stmt::FragLoad { .. }
        | Stmt::FragStore { .. }
        | Stmt::TileMma { .. }
        | Stmt::Matmul2d { .. }
        | Stmt::Fault(_) => false,
    }
}

/// Whether a term's per-element value is one pure expression over a fold
/// element's index: no captures but aligned reads of captured tensors (if in
/// doubt, none: a captured tensor read with an unproven index or a zero
/// divisor faults) and bounded statements with expressions proven
/// non-faulting. A float fold takes float arithmetic; an
/// integer fold also admits checked arithmetic on integer operands the
/// interval proof bounds — typed constants of any width, element lanes,
/// bindings and branch merges — with every intermediate inside ruling 17's
/// envelope and the value inside the fold type's range; wrapping and bitwise
/// forms reduce to the signed word, which an `i64` fold always holds while a
/// `u64` fold takes only range-proven values. Possible overflow or a zero
/// divisor keeps the stage.
fn fusable(term: &TermStage, spec: &GridReduceSpec) -> Option<FusedValue> {
    let elem = spec.elem;
    // A read of the source at the element's own coordinates becomes a
    // placeholder the fold element reads at its own index.
    let static_count = match spec.count {
        Size::Literal(n) => Some(n),
        _ => None,
    };
    let (block, reads) = aligned::aligned_block(term, &spec.input, static_count)?;
    if contains_fault(&block) {
        return None;
    }
    // A read of a float scalar field of a captured record is a pure
    // by-value leaf: it takes a placeholder (numbered past the aligned reads)
    // for the proof, which gives it back.
    let mut block = block;
    let mut next = reads.len();
    let mut leaves = Vec::new();
    for stmt in &mut block {
        if let Stmt::Let { value, .. } | Stmt::Assign { value, .. } = stmt {
            *value = capture_leaves(value, term, &mut next, &mut leaves);
        }
    }
    let term_value = capture_leaves(&term.value, term, &mut next, &mut leaves);
    let lanes = (0..term.element_lanes).map(|lane| VarId(term.element.0 + u32::from(lane)));
    let free: Vec<VarId> = term
        .coords
        .iter()
        .copied()
        .chain(lanes.clone())
        .chain(reads.iter().map(|(var, _)| *var))
        .chain(leaves.iter().map(|(var, _)| *var))
        .collect();
    let mut float_vars: Vec<VarId> = if term.element_scalar.is_float() {
        lanes.clone().collect()
    } else {
        Vec::new()
    };
    float_vars.extend(
        reads
            .iter()
            .filter(|(_, buffer)| tensor_capture(term, buffer).is_some_and(|elem| elem.is_float()))
            .map(|(var, _)| *var),
    );
    float_vars.extend(leaves.iter().map(|(var, _)| *var));
    // The element lanes load cells of `elem` and convert to the term's element
    // type. Only a conversion that cannot fault (an exact widening, or a float
    // destination under a plain policy) lets the lanes carry their type's
    // range into the proof: a narrowing or float-to-integer conversion can
    // fault, and a fault in the fold names a lane, not the lowest faulting
    // element, so such a term stays staged however pure its value is.
    let elem_range = radix_kir::semantics::integer_range(elem);
    let element_range = radix_kir::semantics::integer_range(term.element_scalar);
    let convert_safe = if elem == term.element_scalar {
        true
    } else if term.element_scalar.is_float() {
        true
    } else {
        match (elem_range, element_range) {
            (Some((elo, ehi)), Some((tlo, thi))) => elo >= tlo && ehi <= thi,
            _ => false,
        }
    };
    let ranges: HashMap<VarId, (i128, i128)> = element_range
        .filter(|_| convert_safe)
        .map(|range| {
            (0..term.element_lanes)
                .map(|lane| (VarId(term.element.0 + u32::from(lane)), range))
                .collect()
        })
        .unwrap_or_default();
    if !convert_safe {
        return None;
    }
    // An aligned read loads a cell of its capture, so it carries that type's
    // range into the proof.
    let ranges: HashMap<VarId, (i128, i128)> = ranges
        .into_iter()
        .chain(reads.iter().filter_map(|(var, buffer)| {
            tensor_capture(term, buffer)
                .and_then(radix_kir::semantics::integer_range)
                .map(|range| (*var, range))
        }))
        .collect();
    let value = crate::lane::term_value_expr(
        &block,
        &term_value,
        &HashMap::new(),
        &free,
        &float_vars,
        &ranges,
    )?;
    let leaves_of: HashMap<VarId, Expr> = leaves.iter().cloned().collect();
    let value = crate::lane::term_value_over(&value, &leaves_of);
    // The fused element widens to the fold's compute type and stores there: a
    // value outside that type's range faults in the fold, at a lane instead of
    // the lowest faulting element. A proven interval must fit; word forms
    // (wrapping, bitwise) always fit an `i64` fold but may be negative, so a
    // `u64` fold takes only interval-proven values, and an expression with
    // neither proof keeps the stage.
    if let Some(compute) = fold_type(term.value_scalar)
        && let Some((lo, hi)) = radix_kir::semantics::integer_range(compute)
    {
        match (compute, crate::lane::term_int_range(&value, &ranges)) {
            (_, Some((a, b))) if a >= lo && b <= hi => {}
            (_, Some(_)) | (ScalarType::U64, None) => return None,
            (ScalarType::I64, None) => {
                if !crate::lane::term_word_result(&value, &ranges) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    Some(FusedValue {
        value,
        reads,
        leaves,
    })
}

/// A read of a float scalar field of a captured record: a pure by-value
/// leaf the fold's stage binds. A scalar capture keeps its stage: the
/// statement fusion already proves it inside phase 1.
fn float_capture_leaf(expr: &Expr, term: &TermStage) -> bool {
    match expr {
        Expr::FieldOf { param, field } => {
            record_field_type(term, param, field).is_some_and(|ty| ty.is_float())
        }
        _ => false,
    }
}

/// `expr` with every float capture leaf replaced by a fresh placeholder
/// ([`aligned::placeholder`], numbered from `next`), each recorded with the
/// leaf it replaces in `leaves`.
fn capture_leaves(
    expr: &Expr,
    term: &TermStage,
    next: &mut usize,
    leaves: &mut Vec<(VarId, Expr)>,
) -> Expr {
    if float_capture_leaf(expr, term) {
        let var = aligned::placeholder(*next);
        *next += 1;
        leaves.push((var, expr.clone()));
        return Expr::Var(var);
    }
    let mut rewritten = expr.clone();
    crate::lane::replace_expr_children(&mut rewritten, |child| {
        *child = capture_leaves(child, term, next, leaves)
    });
    rewritten
}

/// A term's value as one expression over its fold element, with the
/// placeholders of its aligned captured-tensor reads ([`aligned::placeholder`])
/// and of its float capture leaves.
struct FusedValue {
    value: Expr,
    reads: Vec<(VarId, String)>,
    leaves: Vec<(VarId, Expr)>,
}

/// The cell type of the captured tensor a term reads under `buffer`.
fn tensor_capture(term: &TermStage, buffer: &str) -> Option<ScalarType> {
    term.captures.iter().find_map(|capture| match capture {
        TermCapture::Tensor { name, elem, .. } if name == buffer => Some(*elem),
        TermCapture::Tensor { .. } | TermCapture::Scalar { .. } | TermCapture::Record { .. } => {
            None
        }
    })
}

/// A fusable term over a fold element: the term's statements inlined into one
/// expression over the element's index ([`FusedTerm::at`]), its coordinates
/// and element bound to expressions over that index. [`fusable`] proved the
/// shape and produced the expression, which `at` substitutes once.
struct FusedTerm {
    coords: Vec<VarId>,
    element: VarId,
    elem: ScalarType,
    element_scalar: ScalarType,
    element_lanes: u8,
    value: Expr,
    value_scalar: ScalarType,
    input: String,
    extents: Vec<Expr>,
    /// The aligned captured-tensor reads: each placeholder reads its tensor's
    /// cell at the fold element's own index.
    reads: Vec<(VarId, String)>,
    /// The float capture leaves: each placeholder is the leaf it replaced, a
    /// read of a float scalar field of a captured record the fold's stage
    /// binds.
    leaves: Vec<(VarId, Expr)>,
    compute: ScalarType,
}

/// The source rank a term's coordinates name.
fn rank_of(term: &TermStage) -> u8 {
    u8::try_from(term.coords.len()).unwrap_or(u8::MAX)
}

impl FusedTerm {
    /// The fused term over the fold element at `index`, widened to the fold's
    /// type.
    fn at(&self, index: &Expr) -> Expr {
        let mut outer = HashMap::new();
        for (var, buffer) in &self.reads {
            outer.insert(*var, load(buffer_at(buffer, index.clone())));
        }
        for (var, leaf) in &self.leaves {
            outer.insert(*var, leaf.clone());
        }
        for (var, coord) in self
            .coords
            .iter()
            .zip(crate::scan::coordinates_over(&self.extents, index))
        {
            outer.insert(*var, coord);
        }
        for lane in 0..u32::from(self.element_lanes) {
            let cell = if self.element_lanes == 1 {
                index.clone()
            } else {
                add(
                    mul(index.clone(), lit_u64(u64::from(self.element_lanes))),
                    lit_u64(u64::from(lane)),
                )
            };
            let loaded = load(buffer_at(&self.input, cell));
            outer.insert(
                VarId(self.element.0 + lane),
                if self.elem == self.element_scalar {
                    loaded
                } else {
                    convert(loaded, self.element_scalar)
                },
            );
        }
        widened(
            crate::lane::term_value_over(&self.value, &outer),
            self.value_scalar,
            self.compute,
        )
    }
}

/// The statement-fused term inside phase 1: every lane evaluates the term over
/// the positions its fold partial owns — the fold's own index formula, so the
/// lane that folds a position is the lane that computed its term — and writes
/// each valid position's value to `terms`; lane 0 evaluates the term at
/// element 0 into a one-cell shared array for the padded positions of a
/// maximum or minimum (element 0 belongs to another workgroup, which phase 1
/// cannot wait for); a barrier and a device-acquire fence then hand the
/// written cells to the fold. Returns the shared element-0 cell when the
/// operation needs one (`Max` and `Min`), else `None`.
fn lower_fused_term(
    kernel: &mut KernelBuilder,
    spec: &GridReduceSpec,
    term: &TermStage,
    terms: &radix_kir::build::ScratchRef,
    input: &radix_kir::build::BufferRef,
    n: &Expr,
    stride: &Expr,
    offset: &Expr,
    block_u32: u32,
    domain: &Size,
    compute: ScalarType,
) -> Result<Option<radix_kir::build::ArrayRef>, LowerError> {
    // The term's scalar and record captures bind to phase 1 as they bound to
    // the terms stage; a tensor capture keeps the separate stage (the fusion
    // gate refuses it), so it never reaches here.
    for capture in &term.captures {
        match capture {
            TermCapture::Scalar { name, ty } => {
                kernel.scalar(name, *ty);
            }
            TermCapture::Record { name, record } => {
                kernel.scalar(name, radix_kir::Type::Record(record.clone()));
            }
            TermCapture::Tensor { .. } => {}
        }
    }
    let rank = u8::try_from(term.coords.len()).map_err(|_| LowerError::Shape {
        reason: "a reduction source of too many axes",
        class: crate::RefusalClass::Impossible,
    })?;
    let wide = |value: Expr| convert(value, ScalarType::U64);
    let wrap_add = |a: Expr, b: Expr| Expr::arith(ArithOp::WrapAdd, a, b);
    let wrap_mul = |a: Expr, b: Expr| Expr::arith(ArithOp::WrapMul, a, b);
    // The slot's own domain, in the 32-bit index word the loop strides in
    // (the domain sits inside the index domain by construction).
    let dom = size_expr(kernel, domain)?;
    let dom = kernel.bind(convert(dom, ScalarType::U32));
    // The fold's element index over position `j`, in the fold's `u64` word.
    let at = |j: Expr| {
        wrap_add(
            wrap_add(
                wrap_mul(wide(div(j.clone(), lit_u32(block_u32))), stride.clone()),
                offset.clone(),
            ),
            wide(rem(j, lit_u32(block_u32))),
        )
    };
    kernel.for_range(
        thread_x(),
        dom.clone(),
        Size::lit(u64::from(GRID_LANES)),
        |kernel, j| {
            let position = at(j);
            kernel.if_then(lt(position.clone(), n.clone()), |kernel| {
                let coords = crate::scan::coordinates(kernel, &spec.input, rank, &position);
                for (var, coord) in term.coords.iter().zip(coords) {
                    kernel.push(Stmt::Let {
                        var: *var,
                        value: coord,
                    });
                }
                for lane in 0..term.element_lanes {
                    let cell = if term.element_lanes == 1 {
                        position.clone()
                    } else {
                        add(
                            mul(position.clone(), lit_u64(u64::from(term.element_lanes))),
                            lit_u64(u64::from(lane)),
                        )
                    };
                    let loaded = input.load(cell);
                    kernel.push(Stmt::Let {
                        var: VarId(term.element.0 + u32::from(lane)),
                        value: if spec.elem == term.element_scalar {
                            loaded
                        } else {
                            convert(loaded, term.element_scalar)
                        },
                    });
                }
                for stmt in &term.block {
                    kernel.push(stmt.clone());
                }
                kernel.store(
                    terms.at(position),
                    widened(term.value.clone(), term.value_scalar, compute),
                );
            });
        },
    );
    // A padded position of a maximum or minimum folds a duplicate of element
    // 0's term, and element 0 belongs to another workgroup: lane 0 computes it
    // here, once, into shared memory. A sum or product folds its identity
    // instead and needs no element 0.
    let shared = identity(spec.op, compute)
        .is_none()
        .then(|| kernel.shared("term0", compute, Size::lit(1)));
    if let Some(shared) = &shared {
        kernel.if_then(eq(thread_x(), lit_u32(0)), |kernel| {
            let coords = crate::scan::coordinates(kernel, &spec.input, rank, &lit_u64(0));
            for (var, coord) in term.coords.iter().zip(coords) {
                kernel.push(Stmt::Let {
                    var: *var,
                    value: coord,
                });
            }
            for lane in 0..term.element_lanes {
                let loaded = input.load(lit_u64(u64::from(lane)));
                kernel.push(Stmt::Let {
                    var: VarId(term.element.0 + u32::from(lane)),
                    value: if spec.elem == term.element_scalar {
                        loaded
                    } else {
                        convert(loaded, term.element_scalar)
                    },
                });
            }
            for stmt in &term.block {
                kernel.push(stmt.clone());
            }
            kernel.store(
                shared.at(lit_u32(0)),
                widened(term.value.clone(), term.value_scalar, compute),
            );
        });
    }
    // The fold reads cells every lane of this workgroup wrote: a barrier for
    // the shared cell, and a device-acquire fence for the `terms` scratch
    // (MSL's barrier orders threadgroup memory only).
    kernel.barrier();
    kernel.fence(Scope::Device, MemoryOrder::Acquire);
    Ok(shared)
}

/// Direct bucket traversal plan for an exact CPU `f32` grouped sum.
///
/// Proven positional identity axis sums visit only their own bucket's elements
/// in strictly ascending source order (`O(N)` total loads, zero coordinate
/// reconstruction, and zero bucket membership checks). Unproven keys keep
/// [`ExactBucketPlan::FullScan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ExactBucketPlan {
    /// Contiguous trailing suffix: bucket `b` visits `b * width .. (b + 1) * width`
    /// with stride `1`.
    Contiguous { rows: u64, width: u64 },
    /// General proven single-axis positional reduction over row-major source dims.
    /// Output axis `g` reads source coordinate `kept_coords[g]`, and the unique
    /// reduced axis walks `count` elements with spacing `stride`.
    Strided {
        kept_dims: Vec<u64>,
        kept_src_strides: Vec<u64>,
        out_strides: Vec<u64>,
        stride: u64,
        count: u64,
    },
    /// Generic fallback for unproven keys: scan `0..n`, reconstruct coordinates,
    /// and accumulate elements where `group_bucket(coords) == bucket`.
    FullScan,
}

/// An exact CPU bucket sum for a declared, identity-term f32 axis reduction.
/// Each lane owns one bucket and visits its source in row-major order.
pub(crate) fn build_exact_grouped_sum(
    spec: &GridReduceSpec,
    rank: u8,
    target: &Target,
    tier: KernelTier,
    copy_output: bool,
    traversal: &ExactBucketPlan,
) -> Result<Program, LowerError> {
    use crate::scan::{coordinates, group_bucket};
    let group = spec.group.as_ref().ok_or(LowerError::NotYet {
        recipe: "an exact axis sum without grouping",
    })?;
    if rank == 0
        || group
            .axes
            .iter()
            .any(|axis| axis.coords.len() != usize::from(rank))
    {
        return Err(LowerError::NotYet {
            recipe: "an exact axis sum with mismatched key rank",
        });
    }
    let groups = group
        .axes
        .iter()
        .try_fold(1u64, |n, axis| n.checked_mul(axis.extent))
        .filter(|n| *n > 0)
        .ok_or(LowerError::NotYet {
            recipe: "an exact axis sum with an empty or oversized key domain",
        })?;
    match traversal {
        ExactBucketPlan::Contiguous { rows, width } => {
            if *rows != groups || *width == 0 || rows.checked_mul(*width).is_none() {
                return Err(LowerError::NotYet {
                    recipe: "an exact axis sum with mismatched contiguous bucket layout",
                });
            }
        }
        ExactBucketPlan::Strided {
            kept_dims,
            kept_src_strides,
            out_strides,
            stride,
            count,
        } => {
            let kept_product = kept_dims.iter().try_fold(1u64, |n, &d| n.checked_mul(d));
            if kept_product != Some(groups)
                || kept_dims.is_empty()
                || kept_dims.len() != kept_src_strides.len()
                || kept_dims.len() != out_strides.len()
                || *stride == 0
                || *count == 0
                || groups.checked_mul(*count).is_none()
            {
                return Err(LowerError::NotYet {
                    recipe: "an exact axis sum with mismatched strided bucket layout",
                });
            }
        }
        ExactBucketPlan::FullScan => {}
    }
    let mut program = ProgramBuilder::new(&spec.name, target, tier);
    program.determinism(spec.determinism);
    // A copy-into output may alias the input. Complete every bucket before
    // publishing any output, just as the source's temporary tensor does.
    let pending = copy_output.then(|| {
        program.scratch(
            "exact_buckets",
            spec.output_elem,
            Size::lit(groups),
            ScratchInit::Undefined,
        )
    });
    let mut kernel = KernelBuilder::new(&format!("{}.exact", spec.name));
    let input = kernel.buffer(&spec.input, spec.elem, Access::Read);
    let scan_count = if matches!(traversal, ExactBucketPlan::FullScan) {
        bind_group_captures(&mut kernel, spec);
        let n = size_expr(&mut kernel, &spec.count)?;
        Some(kernel.bind(n))
    } else {
        None
    };
    let output =
        (!copy_output).then(|| kernel.buffer(&spec.output, spec.output_elem, Access::Write));
    let bucket = kernel.bind(add(
        mul(
            convert(group_x(), ScalarType::U64),
            lit_u64(u64::from(GRID_LANES)),
        ),
        convert(thread_x(), ScalarType::U64),
    ));
    let destination = match (&pending, &output) {
        (Some(pending), _) => pending.at(bucket.clone()),
        (None, Some(output)) => output.at(bucket.clone()),
        (None, None) => {
            return Err(LowerError::NotYet {
                recipe: "an exact axis sum without an output",
            });
        }
    };
    kernel.if_then(lt(bucket.clone(), lit_u64(groups)), |kernel| {
        let accumulator = crate::exact_f32_sum::ExactF32Sum::new(kernel);
        match traversal {
            ExactBucketPlan::Contiguous { width, .. } => {
                let start = kernel.bind(mul(bucket.clone(), lit_u64(*width)));
                kernel.for_range(lit_u64(0), lit_u64(*width), Size::lit(1), |kernel, step| {
                    accumulator.add(kernel, input.load(add(start.clone(), step)));
                });
            }
            ExactBucketPlan::Strided {
                kept_dims,
                kept_src_strides,
                out_strides,
                stride,
                count,
            } => {
                let start = if kept_src_strides == out_strides {
                    bucket.clone()
                } else {
                    let mut offset: Option<Expr> = None;
                    for g in 0..kept_dims.len() {
                        let quotient = if out_strides[g] == 1 {
                            bucket.clone()
                        } else {
                            div(bucket.clone(), lit_u64(out_strides[g]))
                        };
                        let coord = if g == 0 {
                            quotient
                        } else {
                            rem(quotient, lit_u64(kept_dims[g]))
                        };
                        let term = if kept_src_strides[g] == 1 {
                            coord
                        } else {
                            mul(coord, lit_u64(kept_src_strides[g]))
                        };
                        offset = Some(match offset {
                            None => term,
                            Some(prev) => add(prev, term),
                        });
                    }
                    kernel.bind(offset.unwrap_or_else(|| lit_u64(0)))
                };
                kernel.for_range(lit_u64(0), lit_u64(*count), Size::lit(1), |kernel, step| {
                    let position = if *stride == 1 {
                        add(start.clone(), step)
                    } else {
                        add(start.clone(), mul(step, lit_u64(*stride)))
                    };
                    accumulator.add(kernel, input.load(position));
                });
            }
            ExactBucketPlan::FullScan => {
                let n = scan_count.clone().unwrap_or_else(|| lit_u64(0));
                kernel.for_range(lit_u64(0), n, Size::lit(1), |kernel, step| {
                    let position = step;
                    let coords = coordinates(kernel, &spec.input, rank, &position);
                    let current = group_bucket(kernel, group, &coords);
                    kernel.if_then(eq(current, bucket.clone()), |kernel| {
                        accumulator.add(kernel, input.load(position));
                    });
                });
            }
        }
        let total = accumulator.total(kernel);
        kernel.store_with(
            destination,
            convert(total, spec.output_elem),
            radix_kir::types::AccessWidth::W1,
            spec.output_policy,
        );
    });
    program.stage(
        kernel.finish(),
        Launch::linear(
            Size::lit(u64::from(GRID_LANES)),
            Size::lit(groups.div_ceil(u64::from(GRID_LANES))),
        ),
    );
    program.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    if let Some(pending) = pending {
        let mut kernel = KernelBuilder::new(&format!("{}.publish", spec.name));
        let output = kernel.buffer(&spec.output, spec.output_elem, Access::Write);
        let bucket = kernel.bind(add(
            mul(
                convert(group_x(), ScalarType::U64),
                lit_u64(u64::from(GRID_LANES)),
            ),
            convert(thread_x(), ScalarType::U64),
        ));
        kernel.if_then(lt(bucket.clone(), lit_u64(groups)), |kernel| {
            kernel.store(output.at(bucket.clone()), pending.load(bucket));
        });
        program.stage(
            kernel.finish(),
            Launch::linear(
                Size::lit(u64::from(GRID_LANES)),
                Size::lit(groups.div_ceil(u64::from(GRID_LANES))),
            ),
        );
        program.span(StageSpan::First {
            reason: SpanReason::Staged,
        });
    }
    Ok(program.build())
}

/// Build the grid reduction of `spec` for `target` at `tier`.
///
/// # Errors
///
/// [`LowerError::Shape`] for a form the builder does not take (see the module
/// documentation) and for extents the body cannot express.
pub fn build(
    spec: &GridReduceSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    if spec.virtual_domain.is_some() {
        let mut program = ProgramBuilder::new(&spec.name, target, tier);
        program.determinism(spec.determinism);
        build_virtual_into(spec, &mut program, target, tier)?;
        return Ok(program.build());
    }
    check(spec)?;
    if let Some(group) = &spec.group {
        if is_arg(spec.op) {
            return arg_rows::build_from_spec(spec, target, tier);
        }
        return if spec.ordered {
            ordered_group::build(spec, group, target, tier)
        } else {
            build_grouped(spec, target, tier)
        };
    }
    let mut program = ProgramBuilder::new(&spec.name, target, tier);
    program.determinism(spec.determinism);
    build_into_with_tier(spec, &mut program, target, tier)?;
    Ok(program.build())
}

/// Append an ungrouped grid reduction to a program being composed.
///
/// A scratch destination is one cell of the fold's compute type and is written
/// without applying the authored output cell's narrowing policy.
///
/// # Errors
///
/// [`LowerError::Shape`] for grouped reductions and extents the body cannot
/// express; [`LowerError::NotYet`] for an arg reduction with a scratch
/// destination.
pub fn build_into(
    spec: &GridReduceSpec,
    program: &mut ProgramBuilder,
    target: &Target,
) -> Result<(), LowerError> {
    build_into_with_tier(spec, program, target, KernelTier::Default)
}

/// Append an ungrouped grid reduction to a program using the selected kernel tier.
///
/// # Errors
///
/// [`LowerError::Shape`] for grouped reductions and extents the body cannot
/// express; [`LowerError::NotYet`] for an arg reduction with a scratch destination.
pub(crate) fn build_into_with_tier(
    spec: &GridReduceSpec,
    program: &mut ProgramBuilder,
    target: &Target,
    tier: KernelTier,
) -> Result<(), LowerError> {
    if spec.virtual_domain.is_some() {
        return build_virtual_into(spec, program, target, tier);
    }
    check(spec)?;
    program.determinism(spec.determinism);
    if spec.group.is_some() {
        return Err(LowerError::Shape {
            reason: "a grouped reduction appended to a composed program",
            class: crate::RefusalClass::NotYet,
        });
    }
    if matches!(spec.out_index, OutIndex::Scratch) && is_arg(spec.op) {
        return Err(LowerError::NotYet {
            recipe: "an arg grid reduction with a scratch destination",
        });
    }
    let (group_lanes, scope) = stage_shape(target);
    if spec.combine == GridCombine::LastWorkgroup && target.kind == TargetKind::Cranelift {
        return Err(LowerError::Shape {
            reason: "the single-pass grid reduction on the CPU (it keeps the two stages)",
            class: crate::RefusalClass::Impossible,
        });
    }
    let layout = grid_layout(spec, target)?;
    if layout.canonical_float && spec.combine == GridCombine::LastWorkgroup {
        return Err(LowerError::Shape {
            reason: "a canonical float grid reduction with a single-pass combine",
            class: crate::RefusalClass::Impossible,
        });
    }
    let scratches = declare_scratches(spec, program, &layout);
    let plan = plan_terms(spec, program, target, layout.compute);
    if !plan.stmt_fused
        && let (Some(term), Some(terms)) = (spec.term.as_ref(), &plan.terms)
    {
        emit_terms_stage(spec, term, terms, program, group_lanes, layout.compute)?;
    }
    let build = GridBuild {
        spec,
        layout: &layout,
        scratches: &scratches,
        plan: &plan,
    };
    emit_reduction_stage(build, program, target, tier, group_lanes, scope)?;
    if scratches.tickets.is_none() {
        emit_combine_stage(build, program, target, tier, group_lanes, scope)?;
    }
    Ok(())
}

/// The fold types and extents of one ungrouped grid reduction, computed before
/// any stage is written. Pure over the spec and target.
struct GridLayout {
    /// The type the fold runs in.
    compute: ScalarType,
    /// A `d64` sum folds the `i64` mantissa split in two words.
    decimal_sum: bool,
    /// Whether the float sum or product uses the reference runner's canonical order.
    canonical_float: bool,
    slot_count: Size,
    block: u64,
    block_u32: u32,
    /// The stage-1 domain: whole blocks, the same count for every slot.
    domain: Size,
}

fn grid_layout(spec: &GridReduceSpec, target: &Target) -> Result<GridLayout, LowerError> {
    // The type of the source element or term, and the type the fold runs in.
    let value_ty = spec
        .term
        .as_ref()
        .map_or(spec.elem, |term| term.value_scalar);
    let compute = fold_type(value_ty).ok_or(LowerError::Shape {
        reason: "a grid reduction over elements that are not floats or integers",
        class: crate::RefusalClass::Impossible,
    })?;
    // A `d64` sum folds the `i64` mantissa split in two words: an `i64` sum of
    // the high word and a `u64` sum of the low word, recombined by lane 0.
    let decimal_sum = spec.value == crate::lane::ReduceValue::D64 && spec.op == FoldOp::Sum;
    // Unordered CPU float sum and product use the reference runner's order: fixed
    // 1,024-element blocks folded left to right, then the block partials left to right.
    // WHY: GPU targets (including Metal) fold across all 256 workgroup partials in
    // parallel instead of serializing each 1,024-element block onto lane 0.
    let canonical_float = !spec.ordered
        && target.kind == TargetKind::Cranelift
        && matches!(spec.op, FoldOp::Sum | FoldOp::Product)
        && compute.is_float();
    let slot_count = if canonical_float {
        // One slot per 1,024-element block. Capping the slots would make a slot
        // fold several blocks into one accumulator, which is not the canonical
        // order: each block's partial must be folded into the next in order.
        Size::Max(
            Box::new(Size::DivCeil(
                Box::new(spec.count.clone()),
                Box::new(Size::lit(FLOAT_GRID_BLOCK)),
            )),
            Box::new(Size::lit(1)),
        )
    } else {
        slots(&spec.count, target)
    };
    let block = if canonical_float {
        FLOAT_GRID_BLOCK
    } else {
        u64::from(GRID_FOLD_PARTIALS)
    };
    let block_u32 = u32::try_from(block).map_err(|_| LowerError::Shape {
        reason: "a grid reduction block that does not fit 32 bits",
        class: crate::RefusalClass::Internal,
    })?;
    // The stage-1 domain: whole blocks, the same count for every slot. Every
    // printer evaluates a fold's domain in 32 bits; the count of a tensor
    // inside the index domain (`radix_kir::program::INDEX_LIMIT`, which a
    // launch is refused outside) rounds up to whole blocks without wrapping.
    let domain = Size::Mul(
        Box::new(Size::DivCeil(
            Box::new(Size::DivCeil(
                Box::new(spec.count.clone()),
                Box::new(Size::lit(block)),
            )),
            Box::new(slot_count.clone()),
        )),
        Box::new(Size::lit(block)),
    );
    Ok(GridLayout {
        compute,
        decimal_sum,
        canonical_float,
        slot_count,
        block,
        block_u32,
        domain,
    })
}

/// The fold order of a grid reduction's stages: a canonical float block order
/// folds left to right, every other order halves a 256-partial tree.
fn grid_order(canonical_float: bool, grid: Option<GridStage>) -> FoldOrder {
    FoldOrder::Defined {
        partials: if canonical_float {
            1
        } else {
            GRID_FOLD_PARTIALS
        },
        tree: HalvingTree,
        grid,
    }
}

/// The scratches both stages share, declared in the program's order.
struct GridScratches {
    partials: radix_kir::build::ScratchRef,
    /// The low words of a `d64` sum's mantissas, summed in `u64` beside the
    /// high words' `i64` sum in `partials`.
    partials_lo: Option<radix_kir::build::ScratchRef>,
    /// An arg reduction's winning source index per slot.
    winners: Option<radix_kir::build::ScratchRef>,
    /// The single-pass ticket counter.
    tickets: Option<radix_kir::build::ScratchRef>,
}

fn declare_scratches(
    spec: &GridReduceSpec,
    program: &mut ProgramBuilder,
    layout: &GridLayout,
) -> GridScratches {
    if matches!(spec.out_index, OutIndex::Scratch) {
        program.scratch(
            "grid_reduced",
            layout.compute,
            Size::lit(1),
            ScratchInit::Undefined,
        );
    }
    let partials = program.scratch(
        "partials",
        layout.compute,
        layout.slot_count.clone(),
        ScratchInit::Undefined,
    );
    let arg = is_arg(spec.op);
    let partials_lo = layout.decimal_sum.then(|| {
        program.scratch(
            "partials_lo",
            ScalarType::U64,
            layout.slot_count.clone(),
            ScratchInit::Undefined,
        )
    });
    let winners = arg.then(|| {
        program.scratch(
            "winners",
            ScalarType::U32,
            layout.slot_count.clone(),
            ScratchInit::Undefined,
        )
    });
    let tickets = (spec.combine == GridCombine::LastWorkgroup)
        .then(|| program.scratch("tickets", ScalarType::U32, Size::lit(1), ScratchInit::Zero));
    GridScratches {
        partials,
        partials_lo,
        winners,
        tickets,
    }
}

/// How a computed term reaches the fold: fused into the fold's element, fused
/// into phase 1's lanes, or written once per element to a `terms` scratch.
struct TermPlan {
    fused: Option<FusedValue>,
    stmt_fused: bool,
    terms: Option<radix_kir::build::ScratchRef>,
}

fn plan_terms(
    spec: &GridReduceSpec,
    program: &mut ProgramBuilder,
    target: &Target,
    compute: ScalarType,
) -> TermPlan {
    let arg = is_arg(spec.op);
    // A term that computes either fuses into the fold's element (no capture
    // but the source read at the element's own coordinates, one pure
    // non-faulting expression per element: no `terms` scratch and no stage)
    // or, when its statements cannot fault
    // and it captures no tensor, runs inside phase 1 over its fold partial's
    // own positions, or is written out once per element, ahead of the fold.
    // The expression form needs no element-indexed lane (nothing in it can
    // fault), so the CPU folds it the same way: no `terms` scratch or stage.
    let fused = if !arg {
        spec.term.as_ref().and_then(|term| fusable(term, spec))
    } else {
        None
    };
    // The statement-fused form: the same gate as the expression form minus
    // what only an expression can prove, plus the fault and tensor-capture
    // exclusions that need element-indexed lanes (the fault record would name
    // a lane, not the lowest faulting element).
    let stmt_fused = fused.is_none()
        && target.kind != TargetKind::Cranelift
        && !arg
        && spec
            .term
            .as_ref()
            .is_some_and(|term| no_fault_or_tensor_capture(term) && safe_statement_term(term));
    let terms = if fused.is_some() {
        None
    } else {
        spec.term
            .as_ref()
            .map(|_| program.scratch("terms", compute, spec.count.clone(), ScratchInit::Undefined))
    };
    TermPlan {
        fused,
        stmt_fused,
        terms,
    }
}

/// A stage that evaluates a computed term once per element into `terms`.
fn emit_terms_stage(
    spec: &GridReduceSpec,
    term: &TermStage,
    terms: &radix_kir::build::ScratchRef,
    program: &mut ProgramBuilder,
    group_lanes: u32,
    compute: ScalarType,
) -> Result<(), LowerError> {
    emit_terms_stage_inner(spec, term, terms, program, group_lanes, compute, false)
}

fn emit_terms_stage_inner(
    spec: &GridReduceSpec,
    term: &TermStage,
    terms: &radix_kir::build::ScratchRef,
    program: &mut ProgramBuilder,
    group_lanes: u32,
    compute: ScalarType,
    input_packed: bool,
) -> Result<(), LowerError> {
    let lanes = u64::from(group_lanes);
    let mut kernel = KernelBuilder::new(&format!("{}.terms", spec.name));
    let input_elem = if input_packed {
        radix_kir::types::ElemType::Packed(radix_kir::types::Packed { bits: 8, block: 1 })
    } else {
        radix_kir::types::ElemType::Value(Type::Scalar(spec.elem))
    };
    let input = kernel.buffer(&spec.input, input_elem, Access::Read);
    let mut bound = std::collections::BTreeSet::new();
    bind_unique_captures(&mut kernel, &spec.input, &term.captures, &mut bound);
    let n = size_expr(&mut kernel, &spec.count)?;
    let n = kernel.bind(n);
    let lane = kernel.bind(add(
        mul(convert(group_x(), ScalarType::U64), lit_u64(lanes)),
        convert(thread_x(), ScalarType::U64),
    ));
    let rank = u8::try_from(term.coords.len()).map_err(|_| LowerError::Shape {
        reason: "a reduction source of too many axes",
        class: crate::RefusalClass::Impossible,
    })?;
    kernel.if_then(lt(lane.clone(), n), |kernel| {
        let coords = crate::scan::coordinates(kernel, &spec.input, rank, &lane);
        for (var, coord) in term.coords.iter().zip(coords) {
            kernel.push(Stmt::Let {
                var: *var,
                value: coord,
            });
        }
        if input_packed {
            kernel.push(Stmt::Let {
                var: term.element,
                value: convert(lane.clone(), term.element_scalar),
            });
        } else {
            for k in 0..term.element_lanes {
                let cell = if term.element_lanes == 1 {
                    lane.clone()
                } else {
                    add(
                        mul(lane.clone(), lit_u64(u64::from(term.element_lanes))),
                        lit_u64(u64::from(k)),
                    )
                };
                let loaded = input.load(cell);
                kernel.push(Stmt::Let {
                    var: VarId(term.element.0 + u32::from(k)),
                    value: if spec.elem == term.element_scalar {
                        loaded
                    } else {
                        convert(loaded, term.element_scalar)
                    },
                });
            }
        }
        for stmt in &term.block {
            kernel.push(stmt.clone());
        }
        kernel.store(
            terms.at(lane.clone()),
            widened(term.value.clone(), term.value_scalar, compute),
        );
    });
    program.stage(
        kernel.finish(),
        Launch::linear(
            Size::lit(lanes),
            Size::DivCeil(Box::new(spec.count.clone()), Box::new(Size::lit(lanes))),
        ),
    );
    program.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    Ok(())
}

/// Everything the two reduction stages read after the prelude.
#[derive(Clone, Copy)]
struct GridBuild<'a> {
    spec: &'a GridReduceSpec,
    layout: &'a GridLayout,
    scratches: &'a GridScratches,
    plan: &'a TermPlan,
}

/// The value phase 1 writes to `partials`, plus an arg reduction's winner and
/// a `d64` sum's low word.
struct SlotValue {
    value: Expr,
    winner: Option<Expr>,
    low: Option<Expr>,
}

/// Phase 1: every slot folds its own positions and lane 0 writes the slot's
/// value to `partials`. The single-pass form also carries the ticket and its
/// stage-2 fold here.
fn emit_reduction_stage(
    build: GridBuild<'_>,
    program: &mut ProgramBuilder,
    target: &Target,
    tier: KernelTier,
    group_lanes: u32,
    scope: FoldScope,
) -> Result<(), LowerError> {
    let GridBuild {
        spec,
        layout,
        scratches,
        plan,
    } = build;
    let mut kernel = KernelBuilder::new(&format!(
        "{}.{}",
        spec.name,
        if scratches.tickets.is_some() {
            "reduce"
        } else {
            "partials"
        }
    ));
    let input = kernel.buffer(&spec.input, spec.elem, Access::Read);
    let word = grid_index_word(spec, layout, plan, target);
    // The count and the slot count bind as statements before the fold reads
    // them: a fold element is one expression and cannot host the checked
    // product of extents, so those trees land here, where an overflow keeps
    // its fault.
    let n = word.size_expr(&mut kernel, &spec.count)?;
    let n = kernel.bind(n);
    // A capped slot count fits 32 bits; a canonical block slot count does too,
    // because the source lies inside the 32-bit index domain.
    let slot_count_tree = word.size_expr(&mut kernel, &layout.slot_count)?;
    let w = if word == IndexWord::U32 {
        kernel.bind(slot_count_tree)
    } else {
        kernel.bind(convert(slot_count_tree, ScalarType::U32))
    };
    let slot = radix_kir::build::expr::group_x();
    // The fused term over a fold element's index: the term inlines into the
    // one-expression element, and the `terms` scratch and stage disappear.
    // Its coordinate expressions name the source's axes, declared here.
    let fused = match (spec.term.as_ref(), plan.fused.as_ref()) {
        (Some(term), Some(fused)) => {
            let mut extents = Vec::with_capacity(usize::from(rank_of(term)));
            for axis in 0..rank_of(term) {
                extents.push(word.widen(kernel.extent(&spec.input, axis)));
            }
            // Each aligned read binds its capture to the fold's stage. A
            // capture other than the source folds at the source's element
            // index, so the fold proves first that it shares the source's
            // shape, axis by axis, and a mismatch keeps its bounds fault.
            for capture in &term.captures {
                if let TermCapture::Tensor { name, elem, .. } = capture
                    && name != &spec.input
                    && fused.reads.iter().any(|(_, buffer)| buffer == name)
                {
                    kernel.buffer(name, *elem, Access::Read);
                    for axis in 0..rank_of(term) {
                        let same = eq(kernel.extent(&spec.input, axis), kernel.extent(name, axis));
                        kernel.if_then(not(same), |k| {
                            k.fault(radix_kir::FAULT_FATAL_BOUNDS, None);
                        });
                    }
                }
            }
            // A captured record a float leaf reads binds to the fold's
            // stage, as it bound to the terms stage.
            for capture in &term.captures {
                match capture {
                    TermCapture::Record { name, record }
                        if fused.leaves.iter().any(|(_, leaf)| {
                            matches!(leaf, Expr::FieldOf { param, .. } if param == name)
                        }) =>
                    {
                        kernel.scalar(name, radix_kir::Type::Record(record.clone()));
                    }
                    _ => {}
                }
            }
            Some(FusedTerm {
                coords: term.coords.clone(),
                element: term.element,
                elem: spec.elem,
                element_scalar: term.element_scalar,
                element_lanes: term.element_lanes,
                value: fused.value.clone(),
                value_scalar: term.value_scalar,
                input: spec.input.clone(),
                extents,
                reads: fused.reads.clone(),
                leaves: fused.leaves.clone(),
                compute: layout.compute,
            })
        }
        _ => None,
    };
    let folded = bind_slot_value(
        build,
        &mut kernel,
        &input,
        &n,
        &slot,
        &w,
        fused,
        scope,
        word,
    )?;
    kernel.if_then(eq(thread_x(), lit_u32(0)), |k| {
        k.store(scratches.partials.at(slot.clone()), folded.value.clone());
        if let (Some(partials_lo), Some(low)) = (&scratches.partials_lo, &folded.low) {
            k.store(partials_lo.at(slot.clone()), low.clone());
        }
        if let (Some(winners), Some(winner)) = (&scratches.winners, &folded.winner) {
            k.store(winners.at(slot.clone()), winner.clone());
        }
    });
    if let Some(tickets) = &scratches.tickets {
        emit_single_pass(build, &mut kernel, target, tier, scope, tickets, &w)?;
    }
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(u64::from(group_lanes)), layout.slot_count.clone()),
    );
    program.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    Ok(())
}

/// The slot fold itself: an arg reduction's contiguous ranges, a `d64` sum's
/// two words, or the plain fold (which carries the statement-fused term).
fn bind_slot_value(
    build: GridBuild<'_>,
    kernel: &mut KernelBuilder,
    input: &radix_kir::build::BufferRef,
    n: &Expr,
    slot: &Expr,
    w: &Expr,
    fused: Option<FusedTerm>,
    scope: FoldScope,
    word: IndexWord,
) -> Result<SlotValue, LowerError> {
    let GridBuild {
        spec, layout, plan, ..
    } = build;
    let compute = layout.compute;
    let block = layout.block;
    let block_u32 = layout.block_u32;
    let canonical_float = layout.canonical_float;
    let domain = &layout.domain;
    let slot_count = &layout.slot_count;
    let terms = &plan.terms;
    let fused_stmts = plan.stmt_fused;
    let fold_op = spec.op;
    let wide = |value: Expr| word.widen(value);
    // A fold element's index arithmetic cannot fault (no statement position
    // inside the element), so it runs in the ring word (`WrapAdd`, `WrapMul`).
    // Every operand below is a 32-bit index or extent word or a literal block,
    // and the products name indices inside the 32-bit index domain, so each
    // product and sum stays below 2^63 and the ring word is exact.
    let wrap_add = |a: Expr, b: Expr| Expr::arith(ArithOp::WrapAdd, a, b);
    let wrap_mul = |a: Expr, b: Expr| Expr::arith(ArithOp::WrapMul, a, b);
    let (value, winner, low) = if is_arg(fold_op) {
        // Slot `s` owns the contiguous elements `s * B .. (s + 1) * B`: the
        // fold's coordinates are then ascending source indices, so a tie
        // resolves to the lowest.
        let per_slot = Size::DivCeil(Box::new(spec.count.clone()), Box::new(slot_count.clone()));
        let b = size_expr(kernel, &per_slot)?;
        let b = kernel.bind(b);
        let first = kernel.bind(mul(wide(slot.clone()), b));
        // The fold, the partials and its second stage are in the compute
        // type, so an integer source's element widens before it folds (a
        // term's value already is in that type).
        let load = |at: Expr| match (&fused, terms) {
            (Some(fused), _) => fused.at(&at),
            (None, Some(terms)) => terms.load(at),
            (None, None) => widened(input.load(at), spec.elem, compute),
        };
        let found = kernel.fold(
            fold_op,
            ScalarType::U32,
            scope,
            grid_order(canonical_float, None),
            per_slot,
            |j| {
                let at = wrap_add(first.clone(), wide(j));
                // A padded position reads element 0, a duplicate of a real one.
                load(select(lt(at.clone(), n.clone()), at, lit_u64(0)))
            },
        );
        let at = add(first, wide(found));
        let index = kernel.bind(select(lt(at.clone(), n.clone()), at, lit_u64(0)));
        let value = kernel.bind(load(index.clone()));
        (value, Some(convert(index, ScalarType::U32)), None)
    } else if layout.decimal_sum {
        // The source element's `i64` mantissa, and whether the position is real
        // (a padded one contributes the sum's identity to each word).
        // The strides the element rederives per index are loop-invariant: one
        // bind ahead of the fold, not one per element.
        let stride = kernel.bind(wrap_mul(lit_u64(block), wide(w.clone())));
        let offset = kernel.bind(wrap_mul(wide(slot.clone()), lit_u64(block)));
        // The statement-fused term: the lanes compute it here, over this
        // slot's own positions, and the folds below read what they wrote.
        if fused_stmts {
            let (term, terms) = (spec.term.as_ref(), terms.as_ref());
            if let (Some(term), Some(terms)) = (term, terms) {
                lower_fused_term(
                    kernel, spec, term, terms, input, n, &stride, &offset, block_u32, domain,
                    compute,
                )?;
            }
        }
        // A padded position contributes each word's identity, so its load
        // only needs an in-bounds cell this workgroup wrote: the slot's own
        // first position in the fused form, element 0 from the terms stage
        // otherwise.
        let clamp = if fused_stmts {
            offset.clone()
        } else {
            lit_u64(0)
        };
        let element = |j: Expr| {
            let at = wrap_add(
                wrap_add(
                    wrap_mul(wide(div(j.clone(), lit_u32(block_u32))), stride.clone()),
                    offset.clone(),
                ),
                wide(rem(j, lit_u32(block_u32))),
            );
            let valid = lt(at.clone(), n.clone());
            let index = select(valid.clone(), at, clamp.clone());
            let loaded = match (&fused, terms) {
                (Some(fused), _) => fused.at(&index),
                (None, Some(terms)) => terms.load(index),
                (None, None) => widened(input.load(index), spec.elem, ScalarType::I64),
            };
            (valid, loaded)
        };
        let stage = || {
            grid_order(
                canonical_float,
                Some(GridStage {
                    partials: slot_count.clone(),
                    combine: SlotOrder::Halving,
                }),
            )
        };
        let hi = kernel.fold(
            FoldOp::Sum,
            ScalarType::I64,
            scope,
            stage(),
            domain.clone(),
            |j| {
                let (valid, value) = element(j);
                select(
                    valid,
                    shr(value, lit_int(ScalarType::I64, 32)),
                    lit_int(ScalarType::I64, 0),
                )
            },
        );
        let lo = kernel.fold(
            FoldOp::Sum,
            ScalarType::U64,
            scope,
            stage(),
            domain.clone(),
            |j| {
                let (valid, value) = element(j);
                select(
                    valid,
                    convert(
                        bit_and(value, lit_int(ScalarType::I64, 0xFFFF_FFFF)),
                        ScalarType::U64,
                    ),
                    lit_u64(0),
                )
            },
        );
        (hi, None, Some(lo))
    } else {
        // The strides the element rederives per index are loop-invariant: the
        // block stride and this slot's offset bind once, ahead of the fold.
        let stride = kernel.bind(wrap_mul(word.lit(block_u32), wide(w.clone())));
        let offset = kernel.bind(wrap_mul(wide(slot.clone()), word.lit(block_u32)));
        // The statement-fused term: the lanes compute it here, over this
        // slot's own positions, and the fold below reads what they wrote.
        // Lane 0's element-0 value (shared, behind the barrier) replaces the
        // element 0 a padded position would read, which another workgroup
        // owns in this form.
        let shared0 = match (spec.term.as_ref(), terms.as_ref()) {
            (Some(term), Some(terms)) if fused_stmts => lower_fused_term(
                kernel, spec, term, terms, input, n, &stride, &offset, block_u32, domain, compute,
            )?,
            _ => None,
        };
        let value = kernel.fold(
            fold_op,
            compute,
            scope,
            // A canonical block fold is the slot's own defined fold; the next
            // stage left-folds the slot values, so no grid stage data is needed.
            if canonical_float {
                grid_order(canonical_float, None)
            } else {
                grid_order(
                    canonical_float,
                    Some(GridStage {
                        partials: slot_count.clone(),
                        combine: SlotOrder::Halving,
                    }),
                )
            },
            domain.clone(),
            |j| {
                let at = wrap_add(
                    wrap_add(
                        wrap_mul(wide(div(j.clone(), lit_u32(block_u32))), stride.clone()),
                        offset.clone(),
                    ),
                    wide(rem(j, lit_u32(block_u32))),
                );
                let valid = lt(at.clone(), n.clone());
                // A padded position reads element 0.
                let index = select(valid.clone(), at.clone(), word.lit(0));
                let loaded = match &fused {
                    Some(fused) => fused.at(&index),
                    None => match (terms, &shared0) {
                        // Statement fusion: a padded position selects lane 0's
                        // element-0 term, and its (discarded) load clamps to
                        // this slot's own first position, an in-bounds cell
                        // this workgroup wrote.
                        (Some(terms), Some(shared0)) => select(
                            valid.clone(),
                            terms.load(select(valid.clone(), at, offset.clone())),
                            shared0.load(lit_u32(0)),
                        ),
                        (Some(terms), None) if fused_stmts => {
                            terms.load(select(valid.clone(), at, offset.clone()))
                        }
                        (Some(terms), None) => terms.load(index),
                        (None, _) => widened(input.load(index), spec.elem, compute),
                    },
                };
                match identity(fold_op, compute) {
                    Some(identity) => select(valid, loaded, identity),
                    None => loaded,
                }
            },
        );
        (value, None, None)
    };
    Ok(SlotValue { value, winner, low })
}

/// The single pass: after every lane's partial is out, lane 0 takes the next
/// ticket; the workgroup that takes the last one stores the result.
fn emit_single_pass(
    build: GridBuild<'_>,
    kernel: &mut KernelBuilder,
    target: &Target,
    tier: KernelTier,
    scope: FoldScope,
    tickets: &radix_kir::build::ScratchRef,
    w: &Expr,
) -> Result<(), LowerError> {
    let GridBuild {
        spec,
        layout,
        scratches,
        plan: _,
    } = build;
    // The release fence orders this workgroup's partial before its ticket.
    // Lane 0 acquires right after its ticket read, before the barrier that
    // hands the partials to the other lanes. Only the last workgroup reads
    // `partials` (the others would race stores still in flight), and a
    // uniform branch needs a uniform flag: a workgroup broadcast publishes
    // lane 0's flag through shared memory.
    kernel.fence(Scope::Device, MemoryOrder::Release);
    let flag = kernel.shared("last", ScalarType::U32, Size::lit(1));
    kernel.if_then(eq(thread_x(), lit_u32(0)), |k| {
        let ticket = k.atomic_fetch(
            AtomicOp::Add,
            tickets.at(lit_u32(0)),
            lit_u32(1),
            Scope::Device,
            // Relaxed: the fences before and after carry the ordering
            // (MSL has no other atomic order).
            MemoryOrder::Relaxed,
        );
        k.fence(Scope::Device, MemoryOrder::Acquire);
        let last = eq(index(add(ticket, lit_u32(1))), w.clone());
        k.store(flag.at(lit_u32(0)), select(last, lit_u32(1), lit_u32(0)));
    });
    kernel.barrier();
    // Every lane fences too: MSL's barrier orders threadgroup memory only,
    // so each lane's own fence is what covers the device memory it reads.
    kernel.fence(Scope::Device, MemoryOrder::Acquire);
    let last = workgroup_broadcast(flag.load(lit_u32(0)));
    let out = if matches!(spec.out_index, OutIndex::Scratch) {
        None
    } else {
        Some(kernel.buffer(&spec.output, spec.output_elem, Access::Write))
    };
    let destination = destination(
        kernel,
        out.as_ref(),
        &spec.out_index,
        tier.allows_unchecked_indexing() && target.kind != TargetKind::Cranelift,
    )?;
    let arg_store = arg_store(spec, kernel, out.as_ref())?;
    kernel.if_then(eq(last, lit_u32(1)), |k| {
        let (total, total_ty) = combine_slots(spec, layout, scratches, k, scope);
        store_final(spec, k, &destination, arg_store.as_ref(), total, total_ty);
    });
    Ok(())
}

/// Phase 2: one workgroup folds the `W` partials.
fn emit_combine_stage(
    build: GridBuild<'_>,
    program: &mut ProgramBuilder,
    target: &Target,
    tier: KernelTier,
    group_lanes: u32,
    scope: FoldScope,
) -> Result<(), LowerError> {
    let GridBuild {
        spec,
        layout,
        scratches,
        plan: _,
    } = build;
    let mut kernel = KernelBuilder::new(&format!("{}.combine", spec.name));
    // The source is bound for its extents, which name it.
    kernel.buffer(&spec.input, spec.elem, Access::Read);
    let out = if matches!(spec.out_index, OutIndex::Scratch) {
        None
    } else {
        Some(kernel.buffer(&spec.output, spec.output_elem, Access::Write))
    };
    // Declares the extents the fold's count reads.
    let count = size_expr(&mut kernel, &spec.count)?;
    let destination = destination(
        &mut kernel,
        out.as_ref(),
        &spec.out_index,
        tier.allows_unchecked_indexing() && target.kind != TargetKind::Cranelift,
    )?;
    let arg_store = arg_store(spec, &mut kernel, out.as_ref())?;
    if let Some(partials_lo) = &scratches.partials_lo {
        // The two word sums, then lane 0 carries the low word's overflow
        // into the high sum and stores the exact mantissa total. The high
        // sum is the total of the high words, so the total fits the `d64`
        // cell exactly when it fits `i32`; a source of more than `2^32`
        // elements could overflow the low word's `u64` sum first. Both
        // conditions fault rather than store, and the reconstruction runs
        // only where the product and sum cannot leave the `i64` range.
        let hi = kernel.fold(
            FoldOp::Sum,
            ScalarType::I64,
            scope,
            grid_order(layout.canonical_float, None),
            layout.slot_count.clone(),
            |j| scratches.partials.load(j),
        );
        let lo = kernel.fold(
            FoldOp::Sum,
            ScalarType::U64,
            scope,
            grid_order(layout.canonical_float, None),
            layout.slot_count.clone(),
            |j| partials_lo.load(j),
        );
        let n = kernel.bind(count);
        kernel.if_then(eq(thread_x(), lit_u32(0)), |k| {
            k.if_else(
                le(n.clone(), lit_u64(0x1_0000_0000)),
                |k| {
                    // The carry is below `2^32`, so it converts exactly;
                    // a wrapping add keeps the two's-complement high word
                    // even when the mathematical sum leaves `i64`.
                    let carry = shr(lo.clone(), lit_u64(32));
                    let high = k.bind(Expr::arith(
                        ArithOp::WrapAdd,
                        hi,
                        convert(carry, ScalarType::I64),
                    ));
                    let low = convert(bit_and(lo, lit_u64(0xFFFF_FFFF)), ScalarType::I64);
                    let fits = and(
                        ge(high.clone(), lit_int(ScalarType::I64, -0x8000_0000)),
                        le(high.clone(), lit_int(ScalarType::I64, 0x7FFF_FFFF)),
                    );
                    k.if_else(
                        fits,
                        |k| {
                            // The high word's bits shifted into place, with
                            // the low word in the bottom 32: the exact
                            // mantissa total, only where `high` fits `i32`.
                            let total = bit_or(
                                Expr::arith(ArithOp::WrapShl, high, lit_int(ScalarType::I64, 32)),
                                low,
                            );
                            store_result(k, &destination, total, StorePolicy::Plain);
                        },
                        |k| k.fault(radix_kir::FAULT_FATAL_ARITHMETIC, None),
                    );
                },
                |k| k.fault(radix_kir::FAULT_FATAL_ARITHMETIC, None),
            );
        });
    } else {
        let (total, total_ty) = combine_slots(spec, layout, scratches, &mut kernel, scope);
        store_final(
            spec,
            &mut kernel,
            &destination,
            arg_store.as_ref(),
            total,
            total_ty,
        );
    }
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(u64::from(group_lanes)), Size::lit(1)),
    );
    program.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    Ok(())
}

/// The result of folding the `W` slot values: the value, or for an arg
/// reduction the winning slot's source index, and its type.
fn combine_slots(
    spec: &GridReduceSpec,
    layout: &GridLayout,
    scratches: &GridScratches,
    kernel: &mut KernelBuilder,
    scope: FoldScope,
) -> (Expr, ScalarType) {
    if let Some(winners) = &scratches.winners {
        let slot = kernel.fold(
            spec.op,
            ScalarType::U32,
            scope,
            grid_order(layout.canonical_float, None),
            layout.slot_count.clone(),
            |j| scratches.partials.load(j),
        );
        (winners.load(slot), ScalarType::U32)
    } else {
        let total = kernel.fold(
            spec.op,
            layout.compute,
            scope,
            grid_order(layout.canonical_float, None),
            layout.slot_count.clone(),
            |j| scratches.partials.load(j),
        );
        (total, layout.compute)
    }
}

/// The value the destination cell takes and the policy it takes it by: a
/// float result is cast and an arg reduction's index converts plainly; an
/// integer result is stored as it is, exact, and the cell's policy decides
/// what a value outside its width becomes.
fn landing(spec: &GridReduceSpec, total: Expr, total_ty: ScalarType) -> (Expr, StorePolicy) {
    if matches!(&spec.out_index, OutIndex::Scratch) {
        (total, StorePolicy::Plain)
    } else if total_ty.is_float() || is_arg(spec.op) {
        (
            stored(total, total_ty, spec.output_elem),
            StorePolicy::Plain,
        )
    } else {
        (total, spec.output_policy)
    }
}

/// The final lane-0 store: the fold's result, or an arg reduction's winning
/// index, or that winner's row-major coordinates from the destination index.
fn store_final(
    spec: &GridReduceSpec,
    kernel: &mut KernelBuilder,
    destination: &Destination,
    store: Option<&ArgStore<'_>>,
    total: Expr,
    total_ty: ScalarType,
) {
    kernel.if_then(eq(thread_x(), lit_u32(0)), |k| {
        match store {
            None => {
                let (value, policy) = landing(spec, total.clone(), total_ty);
                store_result(k, destination, value, policy);
            }
            Some(store) => {
                // The winner is the flat source index; the axes are peeled
                // off from the last to the first, each the remainder of the
                // remaining row-major index over that axis's extent.
                let mut w = convert(total.clone(), ScalarType::U64);
                for (axis, extent) in &store.axes {
                    let coord = rem(w.clone(), extent.clone());
                    w = div(w, extent.clone());
                    let place = store
                        .out
                        .at(add(lit_u32(store.base), lit_u32(u32::from(*axis))));
                    store_result(
                        k,
                        &Destination { place, guard: None },
                        stored(coord, ScalarType::U64, spec.output_elem),
                        StorePolicy::Plain,
                    );
                }
            }
        }
    });
}

/// Bind read-only captures to `kernel` once per unique parameter name: a tensor
/// is a read-only buffer with its extents, and a scalar or record is one
/// by-value parameter.
fn bind_unique_captures<'a>(
    kernel: &mut KernelBuilder,
    input: &'a str,
    captures: &'a [TermCapture],
    bound: &mut std::collections::BTreeSet<&'a str>,
) {
    for capture in captures {
        match capture {
            TermCapture::Tensor {
                name, elem, axes, ..
            } => {
                if name != input && bound.insert(name.as_str()) {
                    kernel.buffer(name, *elem, Access::Read);
                }
                for axis in axes {
                    kernel.extent(name, *axis);
                }
            }
            TermCapture::Scalar { name, ty } => {
                if bound.insert(name.as_str()) {
                    kernel.scalar(name, *ty);
                }
            }
            TermCapture::Record { name, record } => {
                if bound.insert(name.as_str()) {
                    kernel.scalar(name, radix_kir::Type::Record(record.clone()));
                }
            }
        }
    }
}

/// Bind the group keys' captures to `kernel` (read-only), as the terms stage
/// binds a term's: a tensor is a buffer with its extents, a scalar or record
/// one parameter.
fn bind_group_captures(kernel: &mut KernelBuilder, spec: &GridReduceSpec) {
    let mut bound = std::collections::BTreeSet::new();
    bind_unique_captures(kernel, &spec.input, &spec.group_captures, &mut bound);
}

/// Bind both group-key captures and term captures to `kernel` without duplicate
/// parameter declarations.
fn bind_grouped_term_captures(kernel: &mut KernelBuilder, spec: &GridReduceSpec) {
    let mut bound = std::collections::BTreeSet::new();
    bind_unique_captures(kernel, &spec.input, &spec.group_captures, &mut bound);
    if let Some(term) = &spec.term {
        bind_unique_captures(kernel, &spec.input, &term.captures, &mut bound);
    }
}

/// Shared chunk size for staged and contiguous-row grouped sums.
fn grouped_block(count: Size, groups: u64) -> Size {
    Size::Max(
        Box::new(Size::lit(crate::scan::BLOCK)),
        Box::new(Size::DivCeil(
            Box::new(Size::Mul(Box::new(count), Box::new(Size::lit(groups)))),
            Box::new(Size::lit(crate::scan::SUMMARY_SLOTS)),
        )),
    )
}

/// A grouped grid reduction (sum, product or float extremum): every bucket folds its own
/// elements.
///
/// The element order is cut into `C` chunks of `B` elements, `B` the larger of
/// [`crate::scan::BLOCK`] and what keeps the `G * C` partials within
/// [`crate::scan::SUMMARY_SLOTS`]. Bucket `g` is the fold, ascending over the
/// chunks, of its chunk totals; a chunk total is the fold, ascending over the
/// chunk's elements, of the terms of the elements whose key is `g`, from the
/// operation's identity. The order is data, as for a scan; it is not the
/// ungrouped reduction's 256-partial tree.
///
/// Empty extrema return their fallback; separate seen flags retain the first
/// NaN and signed-zero winner instead of folding the identity into nonempty buckets.
///
/// 1. **Init.** Every partial `c * G + g` takes the identity.
/// 2. **Chunks.** Lane `c` walks its chunk once; each element's key picks the
///    partial it joins, and its term (the element, or a computed term) is
///    folded in.
/// 3. **Combine.** Lane `g` folds its chunk totals ascending and stores the
///    bucket.
///
/// No stage is split across partitions. An element whose key lies outside its
/// bucket extent faults: the proven key forms cannot leave it, and a captured
/// key's value is checked against its extent at run time.
#[allow(
    clippy::too_many_lines,
    reason = "three stages of one reduction, written once"
)]
fn build_grouped(
    spec: &GridReduceSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    build_grouped_inner(spec, target, tier, false)
}

/// Lower a grouped sum whose source buffer is a packed byte view of a record
/// tensor (`ElemType::Packed { bits: 8, block: 1 }`). The lowered term helper
/// receives the flat row index in `term.element` and decodes its projected
/// scalar `i64` field through `PackedLoad`, preserving the source buffer and
/// struct stride including padding.
pub(crate) fn build_grouped_record(
    spec: &GridReduceSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    if spec.op != FoldOp::Sum || spec.elem != ScalarType::I64 || spec.term.is_none() {
        return Err(LowerError::Shape {
            reason: "a packed record grouped reduction that is not an i64 sum term",
            class: crate::RefusalClass::Impossible,
        });
    }
    if spec.ordered || spec.group.is_none() {
        return Err(LowerError::Shape {
            reason: "a packed record grouped reduction that is not an unordered grouped sum",
            class: crate::RefusalClass::Impossible,
        });
    }
    build_grouped_inner(spec, target, tier, true)
}

#[allow(
    clippy::too_many_lines,
    reason = "three stages of one reduction, written once"
)]
fn build_grouped_inner(
    spec: &GridReduceSpec,
    target: &Target,
    tier: KernelTier,
    input_packed: bool,
) -> Result<Program, LowerError> {
    use crate::scan::{coordinates, group_bucket};
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Impossible,
    };
    let input_elem = if input_packed {
        radix_kir::types::ElemType::Packed(radix_kir::types::Packed { bits: 8, block: 1 })
    } else {
        radix_kir::types::ElemType::Value(Type::Scalar(spec.elem))
    };
    let Some(group) = &spec.group else {
        return Err(shape("a grouped reduction with no group"));
    };
    #[derive(Clone, Copy)]
    enum GroupedOp {
        Sum,
        Product,
        Max,
        Min,
    }
    let op = match spec.op {
        FoldOp::Sum => GroupedOp::Sum,
        FoldOp::Product => GroupedOp::Product,
        FoldOp::Max => GroupedOp::Max,
        FoldOp::Min => GroupedOp::Min,
        FoldOp::ArgMax
        | FoldOp::ArgMin
        | FoldOp::All
        | FoldOp::Any
        | FoldOp::Count
        | FoldOp::Mean => {
            return Err(shape(
                "a grouped grid reduction other than sum, product or extrema",
            ));
        }
    };
    if spec.combine != GridCombine::TwoStage {
        return Err(shape("a single-pass grouped grid reduction"));
    }
    let value_ty = spec
        .term
        .as_ref()
        .map_or(spec.elem, |term| term.value_scalar);
    let compute = fold_type(value_ty).ok_or(shape(
        "a grid reduction over elements that are not floats or integers",
    ))?;
    let extremum = matches!(spec.op, FoldOp::Max | FoldOp::Min);
    if extremum && spec.term.is_some() {
        return Err(shape("a grouped grid extremum with a computed term"));
    }
    // An extremum folds any number family: a float follows the NaN law and an
    // integer compares directly. A GPU target never reaches here with an
    // integer extremum; `grid_spec` refuses its non-identity fallback first.
    let Some(rank) = group.axes.first().map(|axis| axis.coords.len()) else {
        return Err(shape("a grouped reduction with no key"));
    };
    let rank = u8::try_from(rank).map_err(|_| shape("a reduction source of too many axes"))?;
    if rank == 0
        || group
            .axes
            .iter()
            .any(|axis| axis.coords.len() != usize::from(rank))
        || spec
            .term
            .as_ref()
            .is_some_and(|term| term.coords.len() != usize::from(rank))
    {
        return Err(shape("a key or term that does not read every coordinate"));
    }
    let groups = group
        .axes
        .iter()
        .try_fold(1u64, |count, axis| count.checked_mul(axis.extent))
        .filter(|count| *count > 0)
        .ok_or(shape("a group domain with no buckets or too many"))?;
    let lanes = u64::from(GRID_LANES);
    let combine = |a: Expr, b: Expr| match op {
        GroupedOp::Sum => add(a, b),
        GroupedOp::Product => mul(a, b),
        GroupedOp::Max | GroupedOp::Min => {
            let better = if matches!(op, GroupedOp::Max) {
                lt(a.clone(), b.clone())
            } else {
                lt(b.clone(), a.clone())
            };
            if compute.is_float() {
                let b_nan = ne(b.clone(), b.clone());
                let a_nan = ne(a.clone(), a.clone());
                select(and(not(b_nan), or(a_nan, better)), b, a)
            } else {
                select(better, b, a)
            }
        }
    };
    let initial = if extremum {
        // A grouped extremum always carries its `coalesce` constant (the
        // operand analysis requires one), so an integer compute seeds from
        // that constant, exactly, in its own fold type.
        let value = spec.group_empty.unwrap_or(if matches!(op, GroupedOp::Max) {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
        if compute == ScalarType::F32 {
            lit_f32(value as f32)
        } else if compute == ScalarType::F64 {
            lit_f64(value)
        } else {
            lit_int(compute, value as i128)
        }
    } else {
        identity(spec.op, compute).ok_or(shape("a grouped grid reduction without an identity"))?
    };
    let identity = || initial.clone();
    let count = spec.count.clone();
    let block = grouped_block(count.clone(), groups);
    let chunks = Size::DivCeil(Box::new(count.clone()), Box::new(block.clone()));
    let slots = Size::Mul(Box::new(chunks.clone()), Box::new(Size::lit(groups)));
    let staged = StageSpan::First {
        reason: SpanReason::Staged,
    };
    let lane_id = |kernel: &mut KernelBuilder| {
        kernel.bind(add(
            mul(convert(group_x(), ScalarType::U64), lit_u64(lanes)),
            convert(thread_x(), ScalarType::U64),
        ))
    };
    let mut program = ProgramBuilder::new(&spec.name, target, tier);
    program.determinism(spec.determinism);
    // Only terms that can fault need element-indexed lanes (preserving the
    // lowest-faulting-element rule). Proven direct reads evaluate inline in
    // `.chunks` with no input-sized temporary.
    let staged_terms = match &spec.term {
        Some(term) if contains_fault(&term.block) => {
            let values = program.scratch("terms", compute, count.clone(), ScratchInit::Undefined);
            emit_terms_stage_inner(
                spec,
                term,
                &values,
                &mut program,
                GRID_LANES,
                compute,
                input_packed,
            )?;
            Some(values)
        }
        _ => None,
    };
    let partials = program.scratch("partials", compute, slots.clone(), ScratchInit::Undefined);
    // An empty partial must not replace a NaN or a signed-zero winner.
    let seen = extremum.then(|| {
        program.scratch(
            "seen",
            ScalarType::U32,
            slots.clone(),
            ScratchInit::Undefined,
        )
    });

    // Phase 1: every partial takes the identity.
    let mut kernel = KernelBuilder::new(&format!("{}.init", spec.name));
    kernel.buffer(&spec.input, input_elem.clone(), Access::Read);
    let slot_count = size_expr(&mut kernel, &slots)?;
    let slot_count = kernel.bind(slot_count);
    let lane = lane_id(&mut kernel);
    kernel.if_then(lt(lane.clone(), slot_count), |kernel| {
        kernel.store(partials.at(lane.clone()), identity());
        if let Some(seen) = &seen {
            kernel.store(seen.at(lane.clone()), lit_u32(0));
        }
    });
    program.stage(
        kernel.finish(),
        Launch::linear(
            Size::lit(lanes),
            Size::DivCeil(Box::new(slots.clone()), Box::new(Size::lit(lanes))),
        ),
    );
    program.span(staged.clone());

    // Phase 2: lane `c` walks chunk `c`.
    let mut kernel = KernelBuilder::new(&format!("{}.chunks", spec.name));
    let input = kernel.buffer(&spec.input, input_elem.clone(), Access::Read);
    if staged_terms.is_some() {
        bind_group_captures(&mut kernel, spec);
    } else {
        bind_grouped_term_captures(&mut kernel, spec);
    }
    let n = size_expr(&mut kernel, &count)?;
    let n = kernel.bind(n);
    let b = size_expr(&mut kernel, &block)?;
    let b = kernel.bind(b);
    let chunk_count = size_expr(&mut kernel, &chunks)?;
    let chunk_count = kernel.bind(chunk_count);
    let lane = lane_id(&mut kernel);
    kernel.if_then(lt(lane.clone(), chunk_count), |kernel| {
        let base = kernel.bind(mul(lane.clone(), b.clone()));
        // The slot stride is loop-invariant: one bind, not one per element.
        let lane_base = kernel.bind(mul(lane.clone(), lit_u64(groups)));
        let left = sub(n.clone(), base.clone());
        let len = convert(
            select(lt(b.clone(), left.clone()), b.clone(), left),
            ScalarType::U32,
        );
        kernel.for_range(lit_u32(0), len, Size::lit(1), |kernel, step| {
            let position = kernel.bind(add(base.clone(), convert(step, ScalarType::U64)));
            // The coordinates bind once: the keys pick the bucket and a
            // computed term reads them, so no stage recomputes them.
            let keys = coordinates(kernel, &spec.input, rank, &position);
            let bucket = group_bucket(kernel, group, &keys);
            let value = if let Some(terms) = &staged_terms {
                terms.load(position.clone())
            } else {
                match &spec.term {
                    None => widened(input.load(position.clone()), spec.elem, compute),
                    Some(term) => {
                        for (var, coord) in term.coords.iter().zip(keys) {
                            kernel.push(Stmt::Let {
                                var: *var,
                                value: coord,
                            });
                        }
                        if input_packed {
                            kernel.push(Stmt::Let {
                                var: term.element,
                                value: convert(position.clone(), term.element_scalar),
                            });
                        } else {
                            let loaded = input.load(position.clone());
                            kernel.push(Stmt::Let {
                                var: term.element,
                                value: if spec.elem == term.element_scalar {
                                    loaded
                                } else {
                                    convert(loaded, term.element_scalar)
                                },
                            });
                        }
                        for stmt in &term.block {
                            kernel.push(stmt.clone());
                        }
                        widened(term.value.clone(), term.value_scalar, compute)
                    }
                }
            };
            let slot = kernel.bind(add(lane_base.clone(), bucket));
            let total = if let Some(seen) = &seen {
                let was_seen = ne(seen.load(slot.clone()), lit_u32(0));
                let total = kernel.bind(select(
                    was_seen,
                    combine(partials.load(slot.clone()), value.clone()),
                    value,
                ));
                kernel.store(seen.at(slot.clone()), lit_u32(1));
                total
            } else {
                combine(partials.load(slot.clone()), value)
            };
            kernel.store(partials.at(slot), total);
        });
    });
    program.stage(
        kernel.finish(),
        Launch::linear(
            Size::lit(lanes),
            Size::DivCeil(Box::new(chunks.clone()), Box::new(Size::lit(lanes))),
        ),
    );
    program.span(staged.clone());

    // Phase 3: lane `g` folds the chunk totals of bucket `g`.
    let mut kernel = KernelBuilder::new(&format!("{}.combine", spec.name));
    kernel.buffer(&spec.input, input_elem, Access::Read);
    let out = kernel.buffer(&spec.output, spec.output_elem, Access::Write);
    let chunk_count = size_expr(&mut kernel, &chunks)?;
    let chunk_count = convert(kernel.bind(chunk_count), ScalarType::U32);
    let lane = lane_id(&mut kernel);
    kernel.if_then(lt(lane.clone(), lit_u64(groups)), |kernel| {
        let acc = kernel.var(compute, identity());
        let has_value = seen
            .as_ref()
            .map(|_| kernel.var(ScalarType::U32, lit_u32(0)));
        kernel.for_range(lit_u32(0), chunk_count, Size::lit(1), |kernel, c| {
            let slot = kernel.bind(add(
                mul(convert(c, ScalarType::U64), lit_u64(groups)),
                lane.clone(),
            ));
            if let (Some(seen), Some(has_value)) = (&seen, has_value) {
                kernel.if_then(ne(seen.load(slot.clone()), lit_u32(0)), |kernel| {
                    let value = partials.load(slot);
                    kernel.assign(
                        acc,
                        select(
                            ne(has_value.get(), lit_u32(0)),
                            combine(acc.get(), value.clone()),
                            value,
                        ),
                    );
                    kernel.assign(has_value, lit_u32(1));
                });
            } else {
                kernel.assign(acc, combine(acc.get(), partials.load(slot)));
            }
        });
        if compute.is_float() {
            kernel.store(
                out.at(lane.clone()),
                stored(acc.get(), compute, spec.output_elem),
            );
        } else {
            kernel.store_with(
                out.at(lane.clone()),
                acc.get(),
                radix_kir::types::AccessWidth::W1,
                spec.output_policy,
            );
        }
    });
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(lanes), Size::lit(groups.div_ceil(lanes))),
    );
    program.span(staged);
    Ok(program.build())
}

// Virtual domains are first lowered to one value and one membership cell per
// ordinal. A masked term is never evaluated in the excluded branch.
fn build_virtual_into(
    spec: &GridReduceSpec,
    program: &mut ProgramBuilder,
    target: &Target,
    tier: KernelTier,
) -> Result<(), LowerError> {
    let Some(domain) = spec.virtual_domain.as_ref() else {
        return Err(LowerError::NotYet {
            recipe: "virtual grid reduction missing domain",
        });
    };
    let refuse = |recipe| LowerError::NotYet { recipe };
    let arg = is_arg(spec.op);
    let grouped = spec.group.is_some();
    if grouped && !arg && spec.op != FoldOp::Sum {
        return Err(refuse("virtual grouped non-arg grid reduction"));
    }
    if arg && !matches!(spec.arg_coords, ArgCoords::Flat) {
        return Err(refuse("virtual arg reduction with a non-flat result"));
    }
    if arg && spec.combine != GridCombine::TwoStage {
        return Err(refuse("virtual arg reduction with single-pass combine"));
    }
    if spec.combine == GridCombine::LastWorkgroup
        && (spec.ordered
            || spec.determinism == Determinism::Deterministic
            || target.kind == TargetKind::Cranelift
            || matches!(spec.op, FoldOp::All | FoldOp::Any))
    {
        return Err(refuse(
            "virtual single-pass grid reduction for this target or order",
        ));
    }
    if domain.extents.len() != domain.term.coords.len() || domain.extents.is_empty() {
        return Err(refuse(
            "virtual grid reduction with inconsistent coordinates",
        ));
    }
    if spec.term.is_some() {
        return Err(refuse("virtual grid reduction with a second source term"));
    }
    if domain.result_presence.as_ref() == Some(&spec.output) {
        return Err(refuse("virtual result and presence share a buffer"));
    }
    let count = if domain.extents.contains(&0) {
        Some(0)
    } else {
        domain
            .extents
            .iter()
            .try_fold(1u64, |n, x| n.checked_mul(*x))
    }
    .filter(|n| *n <= radix_kir::program::INDEX_LIMIT)
    .ok_or_else(|| refuse("oversized virtual grid domain"))?;
    if spec.count.eval(&radix_kir::NamedExtents::new()).ok() != Some(count) {
        return Err(refuse(
            "virtual grid count inconsistent with constant extents",
        ));
    }
    if spec.value != crate::lane::ReduceValue::Number {
        return Err(refuse("virtual grid decimal reduction"));
    }
    let extreme = matches!(spec.op, FoldOp::Min | FoldOp::Max) || arg;
    if extreme && domain.result_presence.is_none() && domain.fallback.is_none() {
        return Err(refuse("virtual extremum without result presence"));
    }
    if !extreme && domain.fallback.is_some() {
        return Err(refuse("virtual coalesce on a non-extremum"));
    }
    let op = match spec.op {
        FoldOp::Count => FoldOp::Sum,
        FoldOp::ArgMax => FoldOp::Max,
        FoldOp::ArgMin => FoldOp::Min,
        op => op,
    };
    let compute = if spec.op == FoldOp::Count {
        if domain.term.value_scalar != ScalarType::Bool {
            return Err(refuse("virtual count with non-boolean term"));
        }
        ScalarType::U64
    } else {
        fold_type(domain.term.value_scalar).ok_or_else(|| refuse("virtual fold type"))?
    };
    if !matches!(
        op,
        FoldOp::Sum | FoldOp::Product | FoldOp::All | FoldOp::Any | FoldOp::Min | FoldOp::Max
    ) || (compute == ScalarType::Bool) != matches!(op, FoldOp::All | FoldOp::Any)
    {
        return Err(refuse("virtual grid fold operation"));
    }
    if arg
        && !matches!(
            spec.output_elem,
            ScalarType::I32 | ScalarType::U32 | ScalarType::I64 | ScalarType::U64
        )
    {
        return Err(refuse("virtual arg reduction stored to a non-integer cell"));
    }
    if !arg
        && ((compute == ScalarType::Bool && spec.output_elem != ScalarType::Bool)
            || (compute.is_float() && !spec.output_elem.is_float())
            || (matches!(compute, ScalarType::I64 | ScalarType::U64)
                && !matches!(
                    fold_type(spec.output_elem),
                    Some(ScalarType::I64 | ScalarType::U64)
                )))
    {
        return Err(refuse("virtual grid fold output type"));
    }
    let fallback = if let Some(constant) = &domain.fallback {
        use radix_kir::ir::Constant;
        Some(
            match constant {
                Constant::Int { ty, value }
                    if fold_type(*ty) == Some(compute)
                        && radix_kir::semantics::integer_range(*ty)
                            .is_some_and(|(lo, hi)| *value >= lo && *value <= hi) =>
                {
                    Some(widened(Expr::Const(constant.clone()), *ty, compute))
                }
                Constant::Float { ty, .. } if *ty == compute => Some(Expr::Const(constant.clone())),
                _ => None,
            }
            .ok_or_else(|| refuse("virtual extremum fallback type"))?,
        )
    } else {
        None
    };
    program.determinism(spec.determinism);
    if count == 0 && grouped {
        return if spec.op == FoldOp::Sum {
            build_virtual_grouped_sum(spec, program, None, None, None, compute, count)
        } else {
            build_virtual_grouped_arg(spec, program, None, None, compute, count)
        };
    }
    if count == 0 {
        let mut kernel = KernelBuilder::new(&format!("{}.virtual_empty", spec.name));
        let output = if matches!(spec.out_index, OutIndex::Scratch) {
            None
        } else {
            Some(kernel.buffer(&spec.output, spec.output_elem, Access::Write))
        };
        let dest = destination(
            &mut kernel,
            output.as_ref(),
            &spec.out_index,
            tier.allows_unchecked_indexing() && target.kind != TargetKind::Cranelift,
        )?;
        let presence = domain
            .result_presence
            .as_ref()
            .map(|name| kernel.buffer(name, ScalarType::U32, Access::Write));
        kernel.if_then(eq(thread_x(), lit_u32(0)), |k| {
            if let Some(presence) = &presence {
                k.store(
                    presence.at(lit_u32(0)),
                    lit_u32(u32::from(!extreme || fallback.is_some())),
                );
            }
            if let Some(neutral) = identity(op, compute) {
                let (value, policy) = landing(spec, neutral, compute);
                store_result(k, &dest, value, policy);
            } else if let Some(fallback) = &fallback {
                let (value, policy) = landing(spec, fallback.clone(), compute);
                store_result(k, &dest, value, policy);
            }
        });
        program.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        program.span(StageSpan::First {
            reason: SpanReason::Staged,
        });
        return Ok(());
    }
    let mut normalized = spec.clone();
    normalized.virtual_domain = None;
    normalized.term = None;
    normalized.elem = compute;
    normalized.op = op;
    normalized.count = Size::lit(count);
    let layout = grid_layout(&normalized, target)?;
    let (lanes, scope) = stage_shape(target);
    let fused = if grouped && arg {
        None
    } else {
        virtual_fusable(domain, compute, spec.op)
    };
    let terms = fused.is_none().then(|| {
        program.scratch(
            "virtual_terms",
            compute,
            Size::lit(count),
            ScratchInit::Undefined,
        )
    });
    let membership = fused.is_none().then(|| {
        program.scratch(
            "virtual_membership",
            ScalarType::U32,
            Size::lit(count),
            ScratchInit::Undefined,
        )
    });
    if let (Some(terms), Some(membership)) = (&terms, &membership) {
        let mut kernel = KernelBuilder::new(&format!("{}.virtual_terms", spec.name));
        let mut bound = HashMap::<String, TermCapture>::new();
        for capture in domain
            .term
            .captures
            .iter()
            .chain(domain.membership.iter().flat_map(|m| &m.captures))
        {
            let name = match capture {
                TermCapture::Tensor { name, .. }
                | TermCapture::Scalar { name, .. }
                | TermCapture::Record { name, .. } => name,
            };
            if let Some(previous) = bound.get(name) {
                if previous != capture {
                    return Err(refuse("conflicting virtual term captures"));
                }
                continue;
            }
            bound.insert(name.clone(), capture.clone());
            match capture {
                TermCapture::Tensor {
                    name, elem, axes, ..
                } => {
                    kernel.buffer(name, *elem, Access::Read);
                    for axis in axes {
                        kernel.extent(name, *axis);
                    }
                }
                TermCapture::Scalar { name, ty } => {
                    kernel.scalar(name, *ty);
                }
                TermCapture::Record { name, record } => {
                    kernel.scalar(name, Type::Record(record.clone()));
                }
            }
        }
        let at = kernel.bind(add(
            mul(
                convert(group_x(), ScalarType::U64),
                lit_u64(u64::from(lanes)),
            ),
            convert(thread_x(), ScalarType::U64),
        ));
        kernel.if_then(lt(at.clone(), lit_u64(count)), |k| {
            let extents: Vec<_> = domain.extents.iter().copied().map(lit_u64).collect();
            for (var, coord) in domain
                .term
                .coords
                .iter()
                .zip(crate::scan::coordinates_over(&extents, &at))
            {
                k.push(Stmt::Let {
                    var: *var,
                    value: coord,
                });
            }
            if let Some(mask) = &domain.membership {
                for stmt in &mask.block {
                    k.push(stmt.clone());
                }
            }
            let admitted = domain.membership.as_ref().map_or_else(
                || radix_kir::build::expr::lit_bool(true),
                |m| m.value.clone(),
            );
            k.if_else(
                admitted,
                |k| {
                    for stmt in &domain.term.block {
                        k.push(stmt.clone());
                    }
                    let value = if spec.op == FoldOp::Count {
                        select(domain.term.value.clone(), lit_u64(1), lit_u64(0))
                    } else {
                        widened(domain.term.value.clone(), domain.term.value_scalar, compute)
                    };
                    k.store(terms.at(at.clone()), value);
                    k.store(membership.at(at.clone()), lit_u32(1));
                },
                |k| {
                    let zero = if compute == ScalarType::Bool {
                        radix_kir::build::expr::lit_bool(false)
                    } else if let Some(zero) = identity(FoldOp::Sum, compute) {
                        zero
                    } else {
                        lit_u32(0)
                    };
                    k.store(terms.at(at.clone()), zero);
                    k.store(membership.at(at.clone()), lit_u32(0));
                },
            );
        });
        program.stage(
            kernel.finish(),
            Launch::linear(
                Size::lit(u64::from(lanes)),
                Size::DivCeil(
                    Box::new(Size::lit(count)),
                    Box::new(Size::lit(u64::from(lanes))),
                ),
            ),
        );
        program.span(StageSpan::First {
            reason: SpanReason::Staged,
        });
    }

    if grouped {
        return if spec.op == FoldOp::Sum {
            build_virtual_grouped_sum(
                spec,
                program,
                fused.as_ref(),
                terms.as_ref(),
                membership.as_ref(),
                compute,
                count,
            )
        } else {
            build_virtual_grouped_arg(
                spec,
                program,
                terms.as_ref(),
                membership.as_ref(),
                compute,
                count,
            )
        };
    }
    let partials = program.scratch(
        "virtual_partials",
        compute,
        layout.slot_count.clone(),
        ScratchInit::Undefined,
    );
    let seen = extreme.then(|| {
        program.scratch(
            "virtual_seen",
            ScalarType::U32,
            layout.slot_count.clone(),
            ScratchInit::Undefined,
        )
    });
    let winners = arg.then(|| {
        program.scratch(
            "virtual_winners",
            ScalarType::U64,
            layout.slot_count.clone(),
            ScratchInit::Undefined,
        )
    });
    let tickets = (spec.combine == GridCombine::LastWorkgroup).then(|| {
        program.scratch(
            "virtual_tickets",
            ScalarType::U32,
            Size::lit(1),
            ScratchInit::Zero,
        )
    });

    let mut kernel = KernelBuilder::new(&format!("{}.virtual_partials", spec.name));
    if fused.is_some() {
        for capture in &domain.term.captures {
            if let TermCapture::Tensor {
                name, elem, axes, ..
            } = capture
            {
                kernel.buffer(name, *elem, Access::Read);
                for axis in axes {
                    kernel.extent(name, *axis);
                }
            }
        }
    }
    let slot_count = layout
        .slot_count
        .eval(&radix_kir::NamedExtents::new())
        .map_err(|_| refuse("virtual grid slot count"))?;
    let slots = kernel.bind(lit_u64(slot_count));
    let slot = kernel.bind(convert(group_x(), ScalarType::U64));
    let wrap_add = |a, b| Expr::arith(ArithOp::WrapAdd, a, b);
    let wrap_mul = |a, b| Expr::arith(ArithOp::WrapMul, a, b);
    let stride = kernel.bind(wrap_mul(lit_u64(layout.block), slots.clone()));
    let offset = kernel.bind(wrap_mul(slot.clone(), lit_u64(layout.block)));
    let ordinal = |j: Expr| {
        wrap_add(
            wrap_add(
                wrap_mul(
                    convert(div(j.clone(), lit_u32(layout.block_u32)), ScalarType::U64),
                    stride.clone(),
                ),
                offset.clone(),
            ),
            convert(rem(j, lit_u32(layout.block_u32)), ScalarType::U64),
        )
    };
    let valid = |j: Expr| {
        let at = ordinal(j);
        let in_bounds = lt(at.clone(), lit_u64(count));
        let safe = select(in_bounds.clone(), at, lit_u64(0));
        let member = match (&fused, &membership) {
            (Some(fused), _) => fused.at(&safe).1,
            (None, Some(membership)) => ne(membership.load(safe), lit_u32(0)),
            (None, None) => return radix_kir::build::expr::lit_bool(false),
        };
        and(in_bounds, member)
    };
    let value = |j: Expr| {
        let at = ordinal(j);
        let safe = select(lt(at.clone(), lit_u64(count)), at, lit_u64(0));
        match (&fused, &terms) {
            (Some(fused), _) => fused.at(&safe).0,
            (None, Some(terms)) => terms.load(safe),
            (None, None) => lit_u32(0),
        }
    };
    let partial_order = if layout.canonical_float {
        grid_order(true, None)
    } else {
        grid_order(
            false,
            Some(GridStage {
                partials: layout.slot_count.clone(),
                combine: SlotOrder::Halving,
            }),
        )
    };
    let (partial, observed) = virtual_fold(
        &mut kernel,
        op,
        compute,
        scope,
        partial_order.clone(),
        layout.domain.clone(),
        &valid,
        &value,
    );
    let partial = kernel.bind(partial);
    let winner = winners.as_ref().map(|_| {
        virtual_arg_winner(
            &mut kernel,
            compute,
            scope,
            partial_order,
            layout.domain.clone(),
            &valid,
            &value,
            &ordinal,
            partial.clone(),
        )
    });
    kernel.if_then(eq(thread_x(), lit_u32(0)), |k| {
        k.store(partials.at(slot.clone()), partial);
        if let (Some(winners), Some(winner)) = (&winners, winner) {
            k.store(winners.at(slot.clone()), winner);
        }
        if let Some(seen) = &seen {
            k.store(
                seen.at(slot.clone()),
                select(observed, lit_u32(1), lit_u32(0)),
            );
        }
    });
    if let Some(tickets) = &tickets {
        kernel.fence(Scope::Device, MemoryOrder::Release);
        let flag = kernel.shared("virtual_last", ScalarType::U32, Size::lit(1));
        kernel.if_then(eq(thread_x(), lit_u32(0)), |k| {
            let ticket = k.atomic_fetch(
                AtomicOp::Add,
                tickets.at(lit_u32(0)),
                lit_u32(1),
                Scope::Device,
                MemoryOrder::Relaxed,
            );
            k.fence(Scope::Device, MemoryOrder::Acquire);
            let last = eq(
                index(add(ticket, lit_u32(1))),
                convert(slots.clone(), ScalarType::U32),
            );
            k.store(flag.at(lit_u32(0)), select(last, lit_u32(1), lit_u32(0)));
        });
        kernel.barrier();
        kernel.fence(Scope::Device, MemoryOrder::Acquire);
        let last = workgroup_broadcast(flag.load(lit_u32(0)));
        let output = if matches!(spec.out_index, OutIndex::Scratch) {
            None
        } else {
            Some(kernel.buffer(&spec.output, spec.output_elem, Access::Write))
        };
        let dest = destination(
            &mut kernel,
            output.as_ref(),
            &spec.out_index,
            tier.allows_unchecked_indexing() && target.kind != TargetKind::Cranelift,
        )?;
        let presence = domain
            .result_presence
            .as_ref()
            .map(|name| kernel.buffer(name, ScalarType::U32, Access::Write));
        kernel.if_then(eq(last, lit_u32(1)), |k| {
            let (total, observed) = virtual_fold(
                k,
                op,
                compute,
                scope,
                grid_order(layout.canonical_float, None),
                layout.slot_count.clone(),
                |j| {
                    seen.as_ref().map_or_else(
                        || radix_kir::build::expr::lit_bool(true),
                        |seen| ne(seen.load(j), lit_u32(0)),
                    )
                },
                |j| partials.load(j),
            );
            let winner = winners.as_ref().map(|winners| {
                virtual_arg_winner(
                    k,
                    compute,
                    scope,
                    grid_order(layout.canonical_float, None),
                    layout.slot_count.clone(),
                    |j| {
                        seen.as_ref().map_or_else(
                            || radix_kir::build::expr::lit_bool(false),
                            |seen| ne(seen.load(j), lit_u32(0)),
                        )
                    },
                    |j| partials.load(j),
                    |j| winners.load(j),
                    total.clone(),
                )
            });
            k.if_then(eq(thread_x(), lit_u32(0)), |k| {
                store_virtual_final(
                    k,
                    spec,
                    &dest,
                    presence.as_ref(),
                    total.clone(),
                    winner.as_ref(),
                    observed.clone(),
                    compute,
                    extreme,
                    fallback.as_ref(),
                );
            });
        });
    }
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(u64::from(lanes)), layout.slot_count.clone()),
    );
    program.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    if tickets.is_some() {
        return Ok(());
    }

    let mut kernel = KernelBuilder::new(&format!("{}.virtual_combine", spec.name));
    let output = if matches!(spec.out_index, OutIndex::Scratch) {
        None
    } else {
        Some(kernel.buffer(&spec.output, spec.output_elem, Access::Write))
    };
    let dest = destination(
        &mut kernel,
        output.as_ref(),
        &spec.out_index,
        tier.allows_unchecked_indexing() && target.kind != TargetKind::Cranelift,
    )?;
    let presence = domain
        .result_presence
        .as_ref()
        .map(|name| kernel.buffer(name, ScalarType::U32, Access::Write));
    let (total, observed) = virtual_fold(
        &mut kernel,
        op,
        compute,
        scope,
        grid_order(layout.canonical_float, None),
        layout.slot_count.clone(),
        |j| {
            seen.as_ref().map_or_else(
                || radix_kir::build::expr::lit_bool(true),
                |seen| ne(seen.load(j), lit_u32(0)),
            )
        },
        |j| partials.load(j),
    );
    let total = kernel.bind(total);
    let winner = winners.as_ref().map(|winners| {
        virtual_arg_winner(
            &mut kernel,
            compute,
            scope,
            grid_order(layout.canonical_float, None),
            layout.slot_count.clone(),
            |j| {
                seen.as_ref().map_or_else(
                    || radix_kir::build::expr::lit_bool(false),
                    |seen| ne(seen.load(j), lit_u32(0)),
                )
            },
            |j| partials.load(j),
            |j| winners.load(j),
            total.clone(),
        )
    });
    kernel.if_then(eq(thread_x(), lit_u32(0)), |k| {
        store_virtual_final(
            k,
            spec,
            &dest,
            presence.as_ref(),
            total.clone(),
            winner.as_ref(),
            observed.clone(),
            compute,
            extreme,
            fallback.as_ref(),
        );
    });
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(u64::from(lanes)), Size::lit(1)),
    );
    program.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "one final scalar store carries its declared policy and presence"
)]
fn store_virtual_final(
    kernel: &mut KernelBuilder,
    spec: &GridReduceSpec,
    dest: &Destination,
    presence: Option<&radix_kir::build::BufferRef>,
    total: Expr,
    winner: Option<&Expr>,
    observed: Expr,
    compute: ScalarType,
    extreme: bool,
    fallback: Option<&Expr>,
) {
    if let Some(presence) = presence {
        let present = if fallback.is_some() {
            lit_u32(1)
        } else {
            select(observed.clone(), lit_u32(1), lit_u32(0))
        };
        kernel.store(presence.at(lit_u32(0)), present);
    }
    if extreme {
        if let Some(fallback) = fallback {
            kernel.if_else(
                observed,
                |k| {
                    let (value, policy) = if let Some(winner) = winner {
                        landing(spec, winner.clone(), ScalarType::U64)
                    } else {
                        landing(spec, total, compute)
                    };
                    store_result(k, dest, value, policy);
                },
                |k| {
                    let (value, policy) = landing(spec, fallback.clone(), compute);
                    store_result(k, dest, value, policy);
                },
            );
        } else {
            kernel.if_then(observed, |k| {
                let (value, policy) = if let Some(winner) = winner {
                    landing(spec, winner.clone(), ScalarType::U64)
                } else {
                    landing(spec, total, compute)
                };
                store_result(k, dest, value, policy);
            });
        }
    } else {
        let (value, policy) = landing(spec, total, compute);
        store_result(kernel, dest, value, policy);
    }
}

/// Find the earliest real source ordinal whose score ties the chosen extremum.
/// Invalid lanes and empty partials never participate, even when their fill score ties.
fn virtual_arg_winner(
    kernel: &mut KernelBuilder,
    ty: ScalarType,
    scope: FoldScope,
    order: FoldOrder,
    domain: Size,
    present: impl Fn(Expr) -> Expr,
    value: impl Fn(Expr) -> Expr,
    ordinal: impl Fn(Expr) -> Expr,
    score: Expr,
) -> Expr {
    kernel.fold(FoldOp::Min, ScalarType::U64, scope, order, domain, |j| {
        let candidate = value(j.clone());
        let equal = eq(candidate.clone(), score.clone());
        let equal = if ty.is_float() {
            or(
                equal,
                and(
                    ne(candidate.clone(), candidate),
                    ne(score.clone(), score.clone()),
                ),
            )
        } else {
            equal
        };
        select(
            and(present(j.clone()), equal),
            ordinal(j),
            lit_u64(u64::MAX),
        )
    })
}

fn virtual_fold(
    kernel: &mut KernelBuilder,
    op: FoldOp,
    ty: ScalarType,
    scope: FoldScope,
    order: FoldOrder,
    domain: Size,
    present: impl Fn(Expr) -> Expr,
    value: impl Fn(Expr) -> Expr,
) -> (Expr, Expr) {
    let (fill, observed) = if let Some(neutral) = identity(op, ty) {
        (neutral, radix_kir::build::expr::lit_bool(true))
    } else {
        let missing = lit_u64(u64::MAX);
        let first = kernel.fold(
            FoldOp::Min,
            ScalarType::U64,
            scope,
            order.clone(),
            domain.clone(),
            |j| {
                select(
                    present(j.clone()),
                    convert(j, ScalarType::U64),
                    missing.clone(),
                )
            },
        );
        // Land the fold result in its declared unsigned type before joining it
        // with a u64 literal; this also makes its carrier explicit to CLIF.
        let first = convert(first, ScalarType::U64);
        let observed = kernel.bind(ne(first.clone(), missing));
        let first = kernel.bind(convert(
            select(observed.clone(), first, lit_u64(0)),
            ScalarType::U32,
        ));
        (value(first), observed)
    };
    let result = kernel.fold(op, ty, scope, order, domain, |j| {
        select(present(j.clone()), value(j), fill)
    });
    (result, observed)
}

pub(super) struct FusedVirtual {
    coords: Vec<VarId>,
    extents: Vec<Expr>,
    value: Expr,
    member: Expr,
    value_scalar: ScalarType,
    compute: ScalarType,
    count: bool,
}

impl FusedVirtual {
    pub(super) fn at(&self, ordinal: &Expr) -> (Expr, Expr) {
        let replacements: HashMap<_, _> = self
            .coords
            .iter()
            .copied()
            .zip(crate::scan::coordinates_over(&self.extents, ordinal))
            .collect();
        let value = crate::lane::term_value_over(&self.value, &replacements);
        let value = if self.count {
            select(value, lit_u64(1), lit_u64(0))
        } else {
            widened(value, self.value_scalar, self.compute)
        };
        (
            value,
            crate::lane::term_value_over(&self.member, &replacements),
        )
    }
}

// Only fully proven expressions can run as fold elements: a fault there
// could otherwise report a workgroup lane instead of the ordinal.
fn virtual_fusable(
    domain: &VirtualDomain,
    compute: ScalarType,
    op: FoldOp,
) -> Option<FusedVirtual> {
    if domain
        .term
        .captures
        .iter()
        .any(|c| !matches!(c, TermCapture::Tensor { .. }))
        || domain
            .membership
            .as_ref()
            .is_some_and(|m| !m.captures.is_empty())
    {
        return None;
    }
    let mut ranges: HashMap<_, _> = domain
        .term
        .coords
        .iter()
        .copied()
        .zip(domain.extents.iter().map(|n| (0, i128::from(*n - 1))))
        .collect();
    let membership_ranges = ranges.clone();
    let empty = HashMap::new();
    let (value, reads) = if domain.term.captures.is_empty() {
        (
            crate::lane::term_value_expr(
                &domain.term.block,
                &domain.term.value,
                &empty,
                &domain.term.coords,
                &[],
                &ranges,
            )?,
            HashMap::new(),
        )
    } else {
        let mut prepared = virtual_reads::prepare(&domain.term, &mut ranges)?;
        let value = crate::lane::term_value_expr_budget(
            &prepared.block,
            &prepared.value,
            &empty,
            &prepared.free,
            &prepared.floats,
            &ranges,
            &mut prepared.budget,
        )?;
        (value, prepared.reads)
    };
    if let Some((lo, hi)) = radix_kir::semantics::integer_range(compute) {
        match (compute, crate::lane::term_int_range(&value, &ranges)) {
            (_, Some((a, b))) if a >= lo && b <= hi => {}
            (ScalarType::I64, None) if crate::lane::term_word_result(&value, &ranges) => {}
            _ if op == FoldOp::Count => {}
            _ => return None,
        }
    }
    let member = match &domain.membership {
        Some(mask) => crate::lane::term_value_expr(
            &mask.block,
            &mask.value,
            &empty,
            &domain.term.coords,
            &[],
            &membership_ranges,
        )?,
        None => radix_kir::build::expr::lit_bool(true),
    };
    Some(FusedVirtual {
        coords: domain.term.coords.clone(),
        extents: domain.extents.iter().copied().map(lit_u64).collect(),
        value: crate::lane::term_value_over(&value, &reads),
        member,
        value_scalar: domain.term.value_scalar,
        compute,
        count: op == FoldOp::Count,
    })
}
