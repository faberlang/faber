//! Scans through KIR: `f32` sum and product, inclusive and exclusive, as a
//! three-stage program (design unit 8).
//!
//! # The order is data
//!
//! A scan's order is [`ScanOrder::Blocked`], a block size and the order in
//! which the block carries combine ([`SlotOrder`]), or
//! [`ScanOrder::TwoLevel`], which folds the block carries within groups
//! before folding the group totals. [`ScanSpec::order`] is that value and the
//! builder reads it, so a program's bits are a function of its spec and never
//! of the launch. Element `i` of block `b` is
//!
//! ```text
//! carry(b) op prefix(i)
//! ```
//!
//! where `prefix(i)` is the running total inside the block, ascending from
//! the operation's identity (`0` for a sum, `1` for a product; an exclusive
//! scan stores the total before the element), and `carry(b)` is the fold of
//! the totals of blocks `0..b` from the identity in `carry_order` for the
//! blocked order. For the two-level order, block `b` carries the fold of the
//! whole group totals before its group, then the fold of the block totals
//! before it in its own group, both in `carry_order`. This is the association
//! `radix-kir-oracle` gives the `Scan` statement, which is the specification
//! the staged program is checked against bit for bit.
//!
//! Only [`SlotOrder::Ascending`] carries are built. A halving carry is
//! refused by name: it needs a tree over a run-time block count, which a
//! stage with no private array of that length cannot fold in place.
//!
//! # The three stages
//!
//! Each stage launches workgroups of [`GROUP_LANES`] lanes. A workgroup is
//! one split unit, as in a row program: the runtime's `units` window
//! (`[first, end)` workgroup units) decides which units a partition runs, so
//! a split run writes the bits of a whole run.
//!
//! 1. **Blocks.** Lanes cooperatively load consecutive traversal positions into
//!    shared memory, then each lane scans its consecutive block in order and
//!    writes its prefixes and total. A tile is split into lane subsets when a
//!    full tile exceeds the target's shared-memory limit (a 256 x 64 f64 tile
//!    needs 128 KiB). Reverse traversal mirrors the global positions. Targets
//!    without barriers, and blocks too large for shared memory, use direct loads.
//! 2. **Carries.** For the blocked order, one lane walks `summary` ascending
//!    and replaces each total with its exclusive carry for sum and product.
//!    Max and min instead scan tiles of block totals in parallel, carrying
//!    each tile into the next. For the two-level
//!    order, one lane per group folds that group's block totals into the
//!    `groups` scratch, then each lane folds the group totals before its group
//!    and the block totals before its blocks into the exclusive carries in
//!    `summary`. Both paths replicate on every partition.
//! 3. **Apply.** Lane `i` combines the carry into the existing output cell:
//!    `output[i] = carry(i / block) op output[i]`.
//!
//! Only the block summaries (and, for a two-level order, group totals) are
//! scratch. They are [`ScratchInit::Undefined`]: every cell a stage reads was
//! written by an earlier stage of the same launch.
//!
//! # Scope
//!
//! Sum, product, max, min, count, all and any scans, forward or reverse,
//! ungrouped or grouped, whose term is the source element, a total i32-to-f32
//! conversion, or a proven non-faulting f32 computation with scalar captures
//! (computed sums require an explicitly ordered site); an extremum scan
//! is inclusive only. A reverse scan
//! visits positions from last to first: traversal index `t` reads and writes
//! position `count - 1 - t`, and the order above holds over `t`. A grouped
//! scan keeps one running total per group (see [`build`]'s grouped
//! form: four stages, its chunk and carry order are data too); its keys are
//! term helpers lowered inline, over the element's coordinates. The
//! scalar of the scan is its carrier: the source element for sum, product,
//! max and min (or the conversion target); the output integer for count (the sum of the flags); a `u32`
//! flag for all (min) and any (max). An extremum follows the reduction law the
//! CPU device and the reference share: a number beats a NaN, an equal value
//! keeps the earlier element, and a float extremum starts from NaN, the
//! identity of that law. `build` keeps the explicitly ordered KIR scan contract,
//! including its refusals. The MIR entry point `lower_scan_kernel` instead uses an exact
//! binary64 expansion for CPU binary32 sums (including scalar-captured and
//! grouped terms); it rounds each prefix once to binary64 before storing.
//! Integer product scans,
//! terms that may fault or capture tensors, and exclusive extrema remain
//! refused by name. A `d64`
//! extremum scans its `i64` mantissa (exact: every operand has the same
//! scale), while a `d64` sum or product scan has no exact decimal fold yet
//! and is refused by name.
//!
//! Positions and counts are `u64`; the dispatcher binds every extent as a
//! `u32` word, so the element count is their product.

use crate::CollectionKernelPlan;
use crate::KernelEmission;
use crate::LowerError;
use crate::exact_f32_sum::ExactF32Sum;
use crate::grid_reduce::{
    TermCapture, TermStage, no_fault_or_tensor_capture, safe_statement_term, size_expr,
};
use crate::lane::ReduceValue;
use crate::recipes::{buffer_name, recipe_name};
use radix_kir::build::expr::{
    add, and, convert, div, eq, group_x, gt, lit_f32, lit_f64, lit_int, lit_u32, lit_u64, lt, mul,
    ne, not, or, rem, select, shr, sub, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::capability::Feature;
use radix_kir::fold::SlotOrder;
use radix_kir::scan::{ScanOp, ScanOrder, ScanTotal};
use radix_kir::{
    Access, Block, Determinism, Expr, KernelTier, Launch, OwnedWrite, Program, ScalarType,
    ScratchInit, Size, SpanReason, StageSpan, Stmt, Target, VarId, WriteTarget,
};
use radix_mir::{
    MirConstant, MirConversionFlavor, MirFunction, MirIntrinsic, MirKernelResource,
    MirKernelResourceKind, MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirReduceOp,
    MirScanGroupOp, MirScanTotal, MirStatement, MirStatementKind, MirTerminatorKind,
    MirValidationContext,
};
use std::collections::BTreeMap;

/// Lanes of a workgroup in every stage.
pub const GROUP_LANES: u32 = 256;

/// The elements one lane scans in the first stage. Provisional: set by
/// measurement when the product's scans move to these programs.
pub const BLOCK: u64 = radix_mir::abi::kernel_vocabulary::SCAN_BLOCK_ELEMENTS;

/// The blocks whose totals one group folds in the two-level carry order.
/// Chosen as one workgroup of [`GROUP_LANES`] blocks (16,384 elements): one
/// lane carries one group, so a source of up to that many groups (about 4.2
/// million elements) folds its group carries in one launch, and the in-group
/// carry is no deeper than a workgroup, while the group carry is one entry per
/// group instead of one per block. It is order data, not a launch decision,
/// so the bits do not depend on the device.
pub const GROUP_BLOCKS: u64 = radix_mir::abi::kernel_vocabulary::SCAN_GROUP_BLOCKS;

/// The window parameter every stage reads: the runtime's `[first, end)`
/// workgroup units.
pub const WINDOW: &str = "units";

const SUMMARY: &str = "summary";
const GROUPS: &str = "groups";

/// Everything a scan program is built from.
#[derive(Debug, Clone, PartialEq)]
pub struct ScanSpec {
    pub name: String,
    pub op: ScanOp,
    pub total: ScanTotal,
    /// The block size and the order block carries combine in.
    pub order: ScanOrder,
    /// Whether the traversal visits flattened source positions from last to
    /// first. The output keeps the source positions: traversal index `t`
    /// reads and writes position `count - 1 - t`.
    pub reverse: bool,
    /// The group keys of a grouped scan: each group keeps its own running
    /// total. `None` is one total over the whole source.
    pub group: Option<ScanGroup>,
    /// The type the running totals, prefixes and carries are held in. It is
    /// the element type for a sum, product or extremum of numbers; an integer
    /// for the count of a boolean source and for the `0`/`1` of an all or any
    /// scan, which are a sum, a minimum and a maximum of those flags. Prefixes
    /// are converted to the output cell and read back into this carrier when
    /// the block carry is applied.
    pub carrier: ScalarType,
    /// An optional, non-failing conversion from the source to the carrier.
    pub term_conversion: Option<(ScalarType, ScalarType)>,
    /// A proven non-faulting floating-point term, evaluated once per element.
    pub term: Option<TermStage>,
    /// The family of the scanned value: a plain number or the stored decimal
    /// `d64`, from the MIR term's type.
    pub value: ReduceValue,
    /// The source buffer, its element type and its rank (one extent per
    /// axis; the element count is their product).
    pub source: (String, ScalarType, u8),
    /// The source-shaped output buffer and its element type.
    pub output: (String, ScalarType),
    pub determinism: Determinism,
}

/// The group keys of a grouped scan, one per key axis, in group-domain order.
/// An element belongs to the group whose bucket is the row-major index of its
/// per-axis buckets `key - min`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScanGroup {
    pub axes: Vec<KeyAxis>,
}

/// One key axis of a grouped scan: the key of an element as statements over
/// its coordinates, and the finite domain `min .. min + extent` the key lies in
/// (proven by the compiler; the key is not checked at run time).
///
/// The statements and the value read `coords` (one `u64` variable per source
/// axis, bound by the stage) and declare their own variables; the ids are the
/// axis's own, fixed, so a key can be written into a stage twice.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyAxis {
    pub min: i128,
    pub extent: u64,
    pub coords: Vec<VarId>,
    pub block: Block,
    /// The key, an integer of any width.
    pub value: Expr,
}

/// The first variable id of the first key axis; axis `a` numbers its variables
/// from `KEY_VAR_BASE + a * KEY_VAR_SPAN`. A stage's own variables count up from
/// zero, far below.
pub const KEY_VAR_BASE: u32 = 1_000_000;
/// The variable ids one key axis may use.
pub const KEY_VAR_SPAN: u32 = 10_000;

/// The most summary slots (`groups * chunks`) a grouped scan keeps: its chunk
/// is the larger of [`BLOCK`] and what keeps the table within this.
pub const SUMMARY_SLOTS: u64 = radix_mir::abi::kernel_vocabulary::SCAN_SUMMARY_SLOTS;

fn refuse(recipe: &'static str) -> LowerError {
    LowerError::NotYet { recipe }
}

fn shape(reason: &'static str) -> LowerError {
    LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    }
}

fn impossible_shape(reason: &'static str) -> LowerError {
    LowerError::Shape {
        reason,
        class: crate::RefusalClass::Impossible,
    }
}

fn not_yet_shape(reason: &'static str) -> LowerError {
    LowerError::Shape {
        reason,
        class: crate::RefusalClass::NotYet,
    }
}

/// The element count as a `Size`: the product of the source's extents.
fn count_size(source: &str, rank: u8) -> Size {
    (0..rank)
        .map(|axis| Size::extent(source, axis))
        .reduce(|a, b| Size::Mul(Box::new(a), Box::new(b)))
        .unwrap_or_else(|| Size::lit(1))
}

/// The element count as a `u64` expression over the kernel's extents.
fn count_expr(kernel: &mut KernelBuilder, source: &str, rank: u8) -> Expr {
    (0..rank)
        .map(|axis| convert(kernel.extent(source, axis), ScalarType::U64))
        .reduce(mul)
        .unwrap_or_else(|| lit_u64(1))
}

fn min(a: Expr, b: Expr) -> Expr {
    select(lt(a.clone(), b.clone()), a, b)
}

/// `ceil(a / b)` for a literal `b`.
fn div_ceil(a: Expr, b: u64) -> Expr {
    div(add(a, lit_u64(b - 1)), lit_u64(b))
}

fn div_ceil_size(a: Size, b: u64) -> Size {
    Size::DivCeil(Box::new(a), Box::new(Size::lit(b)))
}

fn scaled(a: Size, bytes: u64) -> Size {
    Size::Mul(Box::new(a), Box::new(Size::lit(bytes)))
}

/// The scan's operation over `(accumulator, element)`, in the order the
/// oracle applies it.
///
/// An extremum is the one the reductions use: a number beats a NaN, and the
/// accumulator keeps a tie (so the first of two equal values, `-0.0` or
/// `0.0`, stays), which makes the operation associative and the blocked order
/// the sequential one.
fn combine(spec: &ScanSpec, a: Expr, b: Expr) -> Expr {
    let float = matches!(spec.carrier, ScalarType::F32 | ScalarType::F64);
    match spec.op {
        // A running count fits its 32-bit carrier: it is bounded by the element
        // count, which the index domain keeps below 2^32. Integer arithmetic is
        // exact, so the narrowing to the carrier is stated, not assumed.
        ScanOp::Sum if matches!(spec.carrier, ScalarType::I32 | ScalarType::U32) => {
            convert(add(a, b), spec.carrier)
        }
        ScanOp::Sum => add(a, b),
        ScanOp::Product => mul(a, b),
        ScanOp::Max | ScanOp::Min => {
            let beats = |b: Expr, a: Expr| {
                if spec.op == ScanOp::Max {
                    gt(b, a)
                } else {
                    lt(b, a)
                }
            };
            if float {
                // The next element, when it is a number and the accumulator
                // is a NaN or it is strictly better.
                let nan = |x: &Expr| ne(x.clone(), x.clone());
                let takes = and(not(nan(&b)), or(nan(&a), beats(b.clone(), a.clone())));
                select(takes, b, a)
            } else {
                select(beats(b.clone(), a.clone()), b, a)
            }
        }
    }
}

/// The value a scan starts a block and a carry from: the operation's identity
/// at the carrier's type. A float extremum starts from a NaN, which every
/// number beats and which stays a NaN over an all-NaN source.
fn identity(spec: &ScanSpec) -> Expr {
    let carrier = spec.carrier;
    match (spec.op, carrier) {
        (ScanOp::Sum, ScalarType::F32) => lit_f32(0.0),
        (ScanOp::Product, ScalarType::F32) => lit_f32(1.0),
        (ScanOp::Max | ScanOp::Min, ScalarType::F32) => lit_f32(f32::NAN),
        (ScanOp::Max | ScanOp::Min, ScalarType::F64) => lit_f64(f64::NAN),
        (ScanOp::Sum, _) => lit_int(carrier, 0),
        (ScanOp::Product, _) => lit_int(carrier, 1),
        (ScanOp::Max, _) => lit_int(carrier, carrier_min(carrier)),
        (ScanOp::Min, _) => lit_int(carrier, carrier_max(carrier)),
    }
}

fn carrier_min(ty: ScalarType) -> i128 {
    match ty {
        ScalarType::I32 => i128::from(i32::MIN),
        ScalarType::I64 => i128::from(i64::MIN),
        _ => 0,
    }
}

fn carrier_max(ty: ScalarType) -> i128 {
    match ty {
        ScalarType::I32 => i128::from(i32::MAX),
        ScalarType::I64 => i128::from(i64::MAX),
        ScalarType::U32 => i128::from(u32::MAX),
        _ => i128::from(u64::MAX),
    }
}

/// A source element as the carrier: convert first, or map a boolean to `0` or `1`.
fn term_in(spec: &ScanSpec, kernel: &mut KernelBuilder, position: Expr, loaded: Expr) -> Expr {
    if let Some(term) = &spec.term {
        let coords = coordinates(kernel, &spec.source.0, spec.source.2, &position);
        for (var, value) in term.coords.iter().zip(coords) {
            kernel.push(Stmt::Let { var: *var, value });
        }
        kernel.push(Stmt::Let {
            var: term.element,
            value: loaded,
        });
        for statement in &term.block {
            kernel.push(statement.clone());
        }
        term.value.clone()
    } else if spec.term_conversion.is_some() {
        convert(loaded, spec.carrier)
    } else if spec.source.1 == spec.carrier {
        loaded
    } else {
        select(loaded, lit_int(spec.carrier, 1), lit_int(spec.carrier, 0))
    }
}

// Only the non-faulting scalar-capture path is admitted; scans have no
// element-indexed fault record for tensor reads or failing arithmetic.
fn bind_term(kernel: &mut KernelBuilder, spec: &ScanSpec) {
    if let Some(term) = &spec.term {
        for capture in &term.captures {
            if let TermCapture::Scalar { name, ty } = capture {
                kernel.scalar(name, *ty);
            }
        }
    }
}

/// A carrier value as the output's cell: a boolean is its flag set, a count is
/// widened to the cell.
fn value_out(spec: &ScanSpec, value: Expr) -> Expr {
    let cell = spec.output.1;
    if cell == spec.carrier {
        value
    } else if cell == ScalarType::Bool {
        ne(value, lit_int(spec.carrier, 0))
    } else {
        convert(value, cell)
    }
}

/// Read a prefix cell back into the carrier for the in-place carry combine.
/// Boolean cells map exactly to their `0`/`1` carrier flags. Integer
/// conversions preserve the value exactly when it fits the destination; a
/// conversion that does not fit faults, as it did when the completed prefix
/// was previously stored.
fn value_in(spec: &ScanSpec, value: Expr) -> Expr {
    let cell = spec.output.1;
    if cell == spec.carrier {
        value
    } else if cell == ScalarType::Bool {
        select(value, lit_int(spec.carrier, 1), lit_int(spec.carrier, 0))
    } else {
        convert(value, spec.carrier)
    }
}

/// Whether the spec is a form the builders take, refusing the others by name.
fn check(spec: &ScanSpec) -> Result<(), LowerError> {
    let (source, carrier, output) = (spec.source.1, spec.carrier, spec.output.1);
    if let Some(term) = &spec.term {
        if spec.term_conversion.is_some()
            || source != ScalarType::F32
            || carrier != ScalarType::F32
            || term.element_scalar != source
            || term.value_scalar != carrier
            || term.element_lanes != 1
            || term.coords.len() != usize::from(spec.source.2)
            || term
                .captures
                .iter()
                .any(|c| !matches!(c, TermCapture::Scalar { .. }))
            || !no_fault_or_tensor_capture(term)
            || !safe_statement_term(term)
        {
            return Err(refuse(
                "a scan term that may fault or has unsupported captures",
            ));
        }
    }
    // Only a total conversion can run here: scan stages have no fault record.
    if let Some((from, to)) = spec.term_conversion
        && (from != source || to != carrier || (from, to) != (ScalarType::I32, ScalarType::F32))
    {
        return Err(refuse("a scan term that computes on its element"));
    }
    let term_matches = source == carrier || spec.term_conversion == Some((source, carrier));
    let flags = source == ScalarType::Bool;
    let integer = matches!(
        carrier,
        ScalarType::I32 | ScalarType::U32 | ScalarType::I64 | ScalarType::U64
    );
    let float = matches!(carrier, ScalarType::F32 | ScalarType::F64);
    if spec.source.2 == 0 {
        return Err(impossible_shape("a scan source of rank zero"));
    }
    match spec.op {
        ScanOp::Sum | ScanOp::Product if carrier == ScalarType::F32 => {
            if !term_matches || output != carrier {
                return Err(refuse("a scan over elements other than f32"));
            }
        }
        // The count of a boolean source: a sum of its flags.
        ScanOp::Sum if integer && flags => {
            if !matches!(
                output,
                ScalarType::I32 | ScalarType::U32 | ScalarType::I64 | ScalarType::U64
            ) {
                return Err(impossible_shape(
                    "a count scan stored to a cell that is not an integer",
                ));
            }
        }
        // A `d64` sum or product has no exact decimal fold yet and is
        // refused by name; the extremum below scans the `i64` mantissa.
        ScanOp::Sum | ScanOp::Product if spec.value == ReduceValue::D64 => {
            return Err(refuse("a sum or product scan over d64 elements"));
        }
        ScanOp::Sum if integer && term_matches && output == carrier && spec.term.is_none() => {}
        ScanOp::Sum | ScanOp::Product => {
            return Err(refuse(if integer {
                "an integer sum or product scan"
            } else {
                "a scan over elements other than f32"
            }));
        }
        // An extremum of numbers, or the all and any of flags (a minimum and
        // a maximum of `0`/`1`).
        ScanOp::Max | ScanOp::Min => {
            let numbers = (float || integer) && term_matches && output == carrier;
            let all_any = flags && carrier == ScalarType::U32 && matches!(output, ScalarType::Bool);
            if !(numbers || all_any) {
                return Err(refuse("a scan over elements other than f32"));
            }
            // An exclusive extremum has no value for its first element.
            if spec.total == ScanTotal::Exclusive && !flags {
                return Err(refuse("an exclusive extremum scan"));
            }
        }
    }
    Ok(())
}

/// CPU binary32 sums: one lane per bucket walks source positions in order.
fn build_exact_sum(
    spec: &ScanSpec,
    target: &Target,
    tier: KernelTier,
    output_policy: radix_kir::ir::StorePolicy,
) -> Result<Program, LowerError> {
    let (source, source_elem, rank) = (&spec.source.0, spec.source.1, spec.source.2);
    let (output, output_elem) = (&spec.output.0, spec.output.1);
    let groups = if let Some(group) = &spec.group {
        if group
            .axes
            .iter()
            .any(|axis| axis.coords.len() != usize::from(rank))
        {
            return Err(impossible_shape(
                "a group key that does not read every coordinate",
            ));
        }
        group
            .axes
            .iter()
            .try_fold(1u64, |n, axis| n.checked_mul(axis.extent))
            .filter(|n| *n > 0)
            .ok_or(impossible_shape(
                "a group domain with no groups or too many",
            ))?
    } else {
        1
    };
    let mut program = ProgramBuilder::new(&spec.name, target, tier);
    program.determinism(spec.determinism);
    let mut kernel = KernelBuilder::new(&format!("{}.exact", spec.name));
    let input = kernel.buffer(source, source_elem, Access::Read);
    bind_term(&mut kernel, spec);
    let result = kernel.buffer(output, output_elem, Access::Write);
    let count = count_expr(&mut kernel, source, rank);
    let count = kernel.bind(count);
    let bucket = kernel.bind(add(
        mul(
            convert(group_x(), ScalarType::U64),
            lit_u64(u64::from(GROUP_LANES)),
        ),
        convert(thread_x(), ScalarType::U64),
    ));
    kernel.if_then(lt(bucket.clone(), lit_u64(groups)), |kernel| {
        let accumulator = ExactF32Sum::new(kernel);
        kernel.for_range(
            lit_u32(0),
            convert(count.clone(), ScalarType::U32),
            Size::lit(1),
            |kernel, step| {
                let position = kernel.bind(traversal_position(
                    spec.reverse,
                    convert(step, ScalarType::U64),
                    &count,
                ));
                let matches = if let Some(group) = &spec.group {
                    let coords = coordinates(kernel, source, rank, &position);
                    let current = group_bucket(kernel, group, &coords);
                    eq(current, bucket.clone())
                } else {
                    radix_kir::build::expr::lit_bool(true)
                };
                kernel.if_then(matches, |kernel| {
                    if spec.total == ScanTotal::Exclusive {
                        let total = accumulator.total(kernel);
                        kernel.store_with(
                            result.at(position.clone()),
                            convert(total, output_elem),
                            radix_kir::types::AccessWidth::W1,
                            output_policy,
                        );
                    }
                    let loaded = input.load(position.clone());
                    let term = term_in(spec, kernel, position.clone(), loaded);
                    accumulator.add(kernel, term);
                    if spec.total == ScanTotal::Inclusive {
                        let total = accumulator.total(kernel);
                        kernel.store_with(
                            result.at(position),
                            convert(total, output_elem),
                            radix_kir::types::AccessWidth::W1,
                            output_policy,
                        );
                    }
                });
            },
        );
    });
    program.stage(
        kernel.finish(),
        Launch::linear(
            Size::lit(u64::from(GROUP_LANES)),
            Size::lit(groups.div_ceil(u64::from(GROUP_LANES))),
        ),
    );
    program.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    Ok(program.build())
}

/// One traversal per bucket preserves checked, ordered integer prefix semantics.
fn build_integer_sum(
    spec: &ScanSpec,
    target: &Target,
    tier: KernelTier,
    policy: radix_kir::ir::StorePolicy,
) -> Result<Program, LowerError> {
    let (source, elem, rank) = (&spec.source.0, spec.source.1, spec.source.2);
    let groups = match &spec.group {
        Some(group) => group
            .axes
            .iter()
            .try_fold(1u64, |n, axis| n.checked_mul(axis.extent))
            .filter(|n| *n > 0)
            .ok_or(impossible_shape(
                "a group domain with no groups or too many",
            ))?,
        None => 1,
    };
    let mut program = ProgramBuilder::new(&spec.name, target, tier);
    program.determinism(spec.determinism);
    let mut kernel = KernelBuilder::new(&format!("{}.integer", spec.name));
    let input = kernel.buffer(source, elem, Access::Read);
    let output = kernel.buffer(&spec.output.0, spec.output.1, Access::Write);
    let count_expr = count_expr(&mut kernel, source, rank);
    let count = kernel.bind(count_expr);
    let bucket = kernel.bind(add(
        mul(
            convert(group_x(), ScalarType::U64),
            lit_u64(u64::from(GROUP_LANES)),
        ),
        convert(thread_x(), ScalarType::U64),
    ));
    kernel.if_then(lt(bucket.clone(), lit_u64(groups)), |kernel| {
        let acc = kernel.var(elem, lit_int(elem, 0));
        kernel.for_range(lit_u64(0), count.clone(), Size::lit(1), |kernel, step| {
            let pos = kernel.bind(traversal_position(spec.reverse, step, &count));
            let matches = if let Some(group) = &spec.group {
                let coords = coordinates(kernel, source, rank, &pos);
                eq(group_bucket(kernel, group, &coords), bucket.clone())
            } else {
                radix_kir::build::expr::lit_bool(true)
            };
            kernel.if_then(matches, |kernel| {
                if spec.total == ScanTotal::Exclusive {
                    kernel.store_with(
                        output.at(pos.clone()),
                        acc.get(),
                        radix_kir::types::AccessWidth::W1,
                        policy,
                    );
                }
                let term = kernel.bind(input.load(pos.clone()));
                let previous = kernel.bind(acc.get());
                let zero = lit_int(elem, 0);
                match elem {
                    ScalarType::I32 | ScalarType::I64 => {
                        let (low, high) = if elem == ScalarType::I32 {
                            (i64::from(i32::MIN), i64::from(i32::MAX))
                        } else {
                            (i64::MIN, i64::MAX)
                        };
                        kernel.if_then(gt(term.clone(), zero.clone()), |kernel| {
                            let overflow = gt(
                                previous.clone(),
                                sub(lit_int(elem, high.into()), term.clone()),
                            );
                            kernel.if_then(overflow, |kernel| {
                                kernel.fault(radix_kir::FAULT_FATAL_ARITHMETIC, None)
                            });
                        });
                        kernel.if_then(lt(term.clone(), zero), |kernel| {
                            let overflow = lt(
                                previous.clone(),
                                sub(lit_int(elem, low.into()), term.clone()),
                            );
                            kernel.if_then(overflow, |kernel| {
                                kernel.fault(radix_kir::FAULT_FATAL_ARITHMETIC, None)
                            });
                        });
                    }
                    _ => {
                        let max = if elem == ScalarType::U32 {
                            lit_int(elem, i128::from(u32::MAX))
                        } else {
                            lit_u64(u64::MAX)
                        };
                        kernel.if_then(gt(previous.clone(), sub(max, term.clone())), |kernel| {
                            kernel.fault(radix_kir::FAULT_FATAL_ARITHMETIC, None)
                        });
                    }
                }
                kernel.assign(acc, add(previous, term));
                if spec.total == ScanTotal::Inclusive {
                    kernel.store_with(
                        output.at(pos),
                        acc.get(),
                        radix_kir::types::AccessWidth::W1,
                        policy,
                    );
                }
            });
        });
    });
    program.stage(
        kernel.finish(),
        Launch::linear(
            Size::lit(u64::from(GROUP_LANES)),
            Size::lit(groups.div_ceil(u64::from(GROUP_LANES))),
        ),
    );
    program.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    Ok(program.build())
}

/// The source position of traversal index `at` of a scan over `elements`
/// positions: `at` itself, or `elements - 1 - at` for a reverse scan. The
/// mirror is an involution, so the same function maps a position back to its
/// traversal index.
fn traversal_position(reverse: bool, at: Expr, elements: &Expr) -> Expr {
    if reverse {
        sub(sub(elements.clone(), lit_u64(1)), at)
    } else {
        at
    }
}

/// The workgroup unit of this launch and whether it is live: `first + group`
/// below `min(end, units)`.
fn unit(kernel: &mut KernelBuilder, units: Expr) -> (Expr, Expr) {
    let window = kernel.range(WINDOW);
    let lane = |lane| Expr::Extract {
        vector: Box::new(window.clone()),
        lane,
    };
    let unit = kernel.bind(add(
        convert(lane(0), ScalarType::U64),
        convert(group_x(), ScalarType::U64),
    ));
    let end = kernel.bind(min(convert(lane(1), ScalarType::U64), units));
    (unit.clone(), kernel.bind(lt(unit, end)))
}

/// Build the three-stage program of `spec` for `target` at `tier`.
///
/// # Errors
///
/// [`LowerError::NotYet`] for an operation or order outside the first scope
/// (named); [`LowerError::Shape`] for a spec that does not fit the builder.
#[allow(
    clippy::too_many_lines,
    reason = "three stages of one scan, written once"
)]
pub fn build(spec: &ScanSpec, target: &Target, tier: KernelTier) -> Result<Program, LowerError> {
    if spec.op == ScanOp::Sum
        && spec.source.1 == spec.carrier
        && matches!(
            spec.carrier,
            ScalarType::I32 | ScalarType::U32 | ScalarType::I64 | ScalarType::U64
        )
        && spec.value != ReduceValue::D64
    {
        check(spec)?;
        return build_integer_sum(spec, target, tier, radix_kir::ir::StorePolicy::Plain);
    }
    build_with_schedule(spec, target, tier, false)
}

fn build_with_schedule(
    spec: &ScanSpec,
    target: &Target,
    tier: KernelTier,
    ordered: bool,
) -> Result<Program, LowerError> {
    if spec.source.0 == spec.output.0 {
        return Err(impossible_shape("a scan whose output is its source"));
    }
    if !ordered && spec.term.is_some() && spec.op == ScanOp::Sum {
        return Err(refuse(
            "a computed floating-point scan sum without an exact accumulator",
        ));
    }
    if spec.group.is_some() {
        return build_grouped(spec, target, tier);
    }
    check(spec)?;
    // The serial carry makes this route newly available on targets without a
    // barrier. A blocked f32 sum is not the language's exact prefix sum.
    if !ordered
        && spec.op == ScanOp::Sum
        && spec.carrier == ScalarType::F32
        && matches!(spec.order, ScanOrder::TwoLevel { .. })
        && !target.supports(Feature::WorkgroupBarrier)
    {
        return Err(refuse(
            "a CPU floating-point scan sum without an exact accumulator",
        ));
    }
    let (block, group_blocks, carry_order) = match &spec.order {
        ScanOrder::Blocked { block, carry_order } => (block, None, *carry_order),
        ScanOrder::TwoLevel {
            block,
            group,
            carry_order,
        } => (block, Some(group), *carry_order),
    };
    if carry_order != SlotOrder::Ascending {
        return Err(refuse(
            "a scan whose block carries combine in a halving tree",
        ));
    }
    let block = match block {
        Size::Literal(block) if *block > 0 && u32::try_from(*block).is_ok() => *block,
        _ => {
            return Err(impossible_shape(
                "a scan block that is not a positive literal",
            ));
        }
    };
    let group_blocks = match group_blocks {
        Some(Size::Literal(group)) if *group > 0 && u32::try_from(*group).is_ok() => Some(*group),
        Some(_) => {
            return Err(impossible_shape(
                "a scan group that is not a positive literal",
            ));
        }
        None => None,
    };
    let (source, source_elem, rank) = (&spec.source.0, spec.source.1, spec.source.2);
    let (output, output_elem) = (&spec.output.0, spec.output.1);
    let carrier = spec.carrier;
    let group = u64::from(GROUP_LANES);
    let count = count_size(source, rank);
    let blocks = div_ceil_size(count.clone(), block);
    let elem_bytes = u64::from(carrier.size_bytes());
    let output_bytes = u64::from(output_elem.size_bytes());
    let name = &spec.name;

    let mut program = ProgramBuilder::new(name, target, tier);
    program.determinism(spec.determinism);
    let summary = program.scratch(SUMMARY, carrier, blocks.clone(), ScratchInit::Undefined);
    let groups = group_blocks.map(|group| {
        program.scratch(
            GROUPS,
            carrier,
            div_ceil_size(blocks.clone(), group),
            ScratchInit::Undefined,
        )
    });

    // Phase 1: lane `l` scans block `l`.
    let mut kernel = KernelBuilder::new(&format!("{name}.blocks"));
    let input = kernel.buffer(source, source_elem, Access::Read);
    bind_term(&mut kernel, spec);
    let result = kernel.buffer(output, output_elem, Access::Write);
    let total = count_expr(&mut kernel, source, rank);
    let elements = kernel.bind(total);
    let block_count = kernel.bind(div_ceil(elements.clone(), block));
    let (unit1, live) = unit(&mut kernel, div_ceil(block_count.clone(), group));
    // A full 256 x 64 f64 tile needs 128 KiB, beyond the smallest
    // target's 16 KiB. Process consecutive subsets of lanes instead. Targets
    // without barriers, or blocks larger than shared memory, retain the
    // scalar path.
    let capacity = (target.shared_bytes / elem_bytes / block).min(group);
    // A power of two divides the workgroup, so no tile reads another unit.
    let tile_lanes = if capacity == 0 {
        0
    } else {
        1_u64 << (63 - capacity.leading_zeros())
    };
    if target.supports(Feature::WorkgroupBarrier) && tile_lanes > 0 {
        let tile = kernel.shared("scan_tile", carrier, Size::lit(tile_lanes * block));
        kernel.if_then(live, |kernel| {
            let rounds = group.div_ceil(tile_lanes);
            kernel.for_range(
                lit_u32(0),
                lit_u32(rounds as u32),
                Size::lit(1),
                |kernel, round| {
                    let first_lane = mul(convert(round, ScalarType::U64), lit_u64(tile_lanes));
                    let tile_elements = tile_lanes * block;
                    let loads = tile_elements.div_ceil(group);
                    kernel.for_range(
                        lit_u32(0),
                        lit_u32(loads as u32),
                        Size::lit(1),
                        |kernel, j| {
                            let offset = kernel.bind(add(
                                mul(convert(j, ScalarType::U64), lit_u64(group)),
                                convert(thread_x(), ScalarType::U64),
                            ));
                            let at = kernel.bind(add(
                                mul(
                                    add(mul(unit1.clone(), lit_u64(group)), first_lane.clone()),
                                    lit_u64(block),
                                ),
                                offset.clone(),
                            ));
                            kernel.if_then(
                                and(
                                    lt(offset.clone(), lit_u64(tile_elements)),
                                    lt(at.clone(), elements.clone()),
                                ),
                                |kernel| {
                                    let position = traversal_position(spec.reverse, at, &elements);
                                    let loaded = input.load(position.clone());
                                    let term = term_in(spec, kernel, position, loaded);
                                    kernel.store(tile.at(convert(offset, ScalarType::U32)), term);
                                },
                            );
                        },
                    );
                    kernel.barrier();
                    let local = convert(thread_x(), ScalarType::U64);
                    let lane = kernel.bind(add(mul(unit1.clone(), lit_u64(group)), local.clone()));
                    kernel.if_then(
                        and(
                            and(
                                lt(local.clone(), add(first_lane.clone(), lit_u64(tile_lanes))),
                                not(lt(local.clone(), first_lane.clone())),
                            ),
                            lt(lane.clone(), block_count.clone()),
                        ),
                        |kernel| {
                            let base = kernel.bind(mul(lane.clone(), lit_u64(block)));
                            let len = convert(
                                min(lit_u64(block), sub(elements.clone(), base.clone())),
                                ScalarType::U32,
                            );
                            let acc = kernel.var(carrier, identity(spec));
                            kernel.for_range(lit_u32(0), len, Size::lit(1), |kernel, step| {
                                let at = add(base.clone(), convert(step.clone(), ScalarType::U64));
                                let position = traversal_position(spec.reverse, at, &elements);
                                if spec.total == ScanTotal::Exclusive {
                                    kernel.store(
                                        result.at(position.clone()),
                                        value_out(spec, acc.get()),
                                    );
                                }
                                let index = add(
                                    mul(sub(local.clone(), first_lane.clone()), lit_u64(block)),
                                    convert(step, ScalarType::U64),
                                );
                                let term = kernel.bind(tile.load(convert(index, ScalarType::U32)));
                                kernel.assign(acc, combine(spec, acc.get(), term));
                                if spec.total == ScanTotal::Inclusive {
                                    kernel.store(result.at(position), value_out(spec, acc.get()));
                                }
                            });
                            kernel.store(summary.at(lane), acc.get());
                        },
                    );
                    kernel.barrier();
                },
            );
        });
    } else {
        kernel.if_then(live, |kernel| {
            let lane = kernel.bind(add(
                mul(unit1.clone(), lit_u64(group)),
                convert(thread_x(), ScalarType::U64),
            ));
            kernel.if_then(lt(lane.clone(), block_count.clone()), |kernel| {
                let base = kernel.bind(mul(lane.clone(), lit_u64(block)));
                // The block holds at most `block` (a u32) elements.
                let len = convert(
                    min(lit_u64(block), sub(elements.clone(), base.clone())),
                    ScalarType::U32,
                );
                let acc = kernel.var(carrier, identity(spec));
                kernel.for_range(lit_u32(0), len, Size::lit(1), |kernel, step| {
                    // `at` is the traversal index; the element sits at its source
                    // position.
                    let at = add(base.clone(), convert(step, ScalarType::U64));
                    let position = traversal_position(spec.reverse, at.clone(), &elements);
                    if spec.total == ScanTotal::Exclusive {
                        kernel.store(result.at(position.clone()), value_out(spec, acc.get()));
                    }
                    let loaded = input.load(position.clone());
                    let value = term_in(spec, kernel, position.clone(), loaded);
                    let term = kernel.bind(value);
                    kernel.assign(acc, combine(spec, acc.get(), term));
                    if spec.total == ScanTotal::Inclusive {
                        kernel.store(result.at(position), value_out(spec, acc.get()));
                    }
                });
                kernel.store(summary.at(lane), acc.get());
            });
        });
    }
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(group), div_ceil_size(blocks.clone(), group)),
    );
    program.span(StageSpan::SplitWorkgroups {
        range: WINDOW.to_owned(),
        workgroups_per_unit: 1,
        owned: vec![
            OwnedWrite {
                target: WriteTarget::Buffer(output.clone()),
                order: if spec.reverse {
                    radix_kir::UnitOrder::Mirrored
                } else {
                    radix_kir::UnitOrder::Ascending
                },
                bytes_per_unit: Size::lit(group * block * output_bytes),
                total_bytes: scaled(count.clone(), output_bytes),
            },
            OwnedWrite {
                target: WriteTarget::Scratch(SUMMARY.to_owned()),
                order: radix_kir::UnitOrder::Ascending,
                bytes_per_unit: Size::lit(group * elem_bytes),
                total_bytes: scaled(blocks.clone(), elem_bytes),
            },
        ],
        reads: Vec::new(),
    });

    let parallel_carries = matches!(spec.op, ScanOp::Max | ScanOp::Min)
        && target.supports(Feature::WorkgroupBarrier)
        && target.shared_bytes >= group * elem_bytes;

    // Phase 2: replace each block total with its exclusive carry. Every
    // partition computes the same bytes.
    let mut kernel = KernelBuilder::new(&format!("{name}.carries"));
    kernel.buffer(source, source_elem, Access::Read);
    let elements = count_expr(&mut kernel, source, rank);
    let block_count = kernel.bind(div_ceil(elements, block));
    if let Some(group_blocks) = group_blocks {
        let Some(groups) = groups.as_ref() else {
            return Err(shape("a two-level scan without group scratch"));
        };
        let group_count = kernel.bind(div_ceil(block_count.clone(), group_blocks));
        // Without a workgroup barrier, one lane writes every group total
        // before reading any of them, preserving the two-level order.
        let lanes = if target.supports(Feature::WorkgroupBarrier) {
            u64::from(GROUP_LANES)
        } else {
            1
        };
        let lane = convert(thread_x(), ScalarType::U64);
        let rounds = convert(
            kernel.bind(div_ceil(group_count.clone(), lanes)),
            ScalarType::U32,
        );
        // First level: one lane per group folds its block totals and writes
        // the group total. The barrier publishes every group total before the
        // second level reads them.
        kernel.for_range(lit_u32(0), rounds.clone(), Size::lit(1), |kernel, round| {
            let group_index = kernel.bind(add(
                mul(convert(round, ScalarType::U64), lit_u64(lanes)),
                lane.clone(),
            ));
            kernel.if_then(lt(group_index.clone(), group_count.clone()), |kernel| {
                let start = kernel.bind(mul(group_index.clone(), lit_u64(group_blocks)));
                let end = kernel.bind(min(
                    add(start.clone(), lit_u64(group_blocks)),
                    block_count.clone(),
                ));
                let total = kernel.var(carrier, identity(spec));
                let len = convert(sub(end, start.clone()), ScalarType::U32);
                kernel.for_range(lit_u32(0), len, Size::lit(1), |kernel, within| {
                    let slot = add(start.clone(), convert(within, ScalarType::U64));
                    let value = kernel.bind(summary.load(slot));
                    kernel.assign(total, combine(spec, total.get(), value));
                });
                kernel.store(groups.at(group_index), total.get());
            });
        });
        if lanes > 1 {
            kernel.barrier();
        }
        // Second level: each lane folds the group totals before its group,
        // then the block totals before each block in its group. The in-group
        // carry excludes the block itself; the first block of a group carries
        // the group carry alone, and the first group's carry is the in-group
        // carry alone.
        kernel.for_range(lit_u32(0), rounds, Size::lit(1), |kernel, round| {
            let group_index = kernel.bind(add(
                mul(convert(round, ScalarType::U64), lit_u64(lanes)),
                lane.clone(),
            ));
            kernel.if_then(lt(group_index.clone(), group_count.clone()), |kernel| {
                let start = kernel.bind(mul(group_index.clone(), lit_u64(group_blocks)));
                let end = kernel.bind(min(
                    add(start.clone(), lit_u64(group_blocks)),
                    block_count.clone(),
                ));
                let group_carry = kernel.var(carrier, identity(spec));
                let group_len = convert(group_index.clone(), ScalarType::U32);
                kernel.for_range(lit_u32(0), group_len, Size::lit(1), |kernel, before| {
                    let total = kernel.bind(groups.load(convert(before, ScalarType::U64)));
                    kernel.assign(group_carry, combine(spec, group_carry.get(), total));
                });
                let in_group = kernel.var(carrier, identity(spec));
                let len = convert(sub(end, start.clone()), ScalarType::U32);
                kernel.for_range(lit_u32(0), len, Size::lit(1), |kernel, within| {
                    let slot = add(start.clone(), convert(within.clone(), ScalarType::U64));
                    let total = kernel.bind(summary.load(slot.clone()));
                    let missing_group = eq(group_index.clone(), lit_u64(0));
                    let missing_in_group = eq(convert(within, ScalarType::U64), lit_u64(0));
                    let carry = select(
                        missing_in_group,
                        group_carry.get(),
                        select(
                            missing_group,
                            in_group.get(),
                            combine(spec, group_carry.get(), in_group.get()),
                        ),
                    );
                    kernel.store(summary.at(slot), carry);
                    kernel.assign(in_group, combine(spec, in_group.get(), total));
                });
            });
        });
    } else if parallel_carries {
        // Scan one workgroup of block totals at a time. Every lane keeps the
        // same carry from earlier tiles; left operands always precede right
        // operands, including ties and NaNs.
        let tile = kernel.shared("carry_tile", carrier, Size::lit(group));
        let lane = convert(thread_x(), ScalarType::U64);
        let rounds = convert(div_ceil(block_count.clone(), group), ScalarType::U32);
        let carry = kernel.var(carrier, identity(spec));
        kernel.for_range(lit_u32(0), rounds, Size::lit(1), |kernel, round| {
            let slot = kernel.bind(add(
                mul(convert(round, ScalarType::U64), lit_u64(group)),
                lane.clone(),
            ));
            let value = kernel.var(carrier, identity(spec));
            kernel.if_then(lt(slot.clone(), block_count.clone()), |kernel| {
                kernel.assign(value, summary.load(slot.clone()));
            });
            kernel.store(tile.at(convert(lane.clone(), ScalarType::U32)), value.get());
            kernel.barrier();
            for offset in [1_u64, 2, 4, 8, 16, 32, 64, 128] {
                let next = kernel.var(carrier, tile.load(convert(lane.clone(), ScalarType::U32)));
                kernel.if_then(not(lt(lane.clone(), lit_u64(offset))), |kernel| {
                    let left =
                        tile.load(convert(sub(lane.clone(), lit_u64(offset)), ScalarType::U32));
                    kernel.assign(next, combine(spec, left, next.get()));
                });
                kernel.barrier();
                kernel.store(tile.at(convert(lane.clone(), ScalarType::U32)), next.get());
                kernel.barrier();
            }
            let previous = kernel.var(carrier, identity(spec));
            kernel.if_then(not(eq(lane.clone(), lit_u64(0))), |kernel| {
                kernel.assign(
                    previous,
                    tile.load(convert(sub(lane.clone(), lit_u64(1)), ScalarType::U32)),
                );
            });
            let next_carry = kernel.bind(combine(
                spec,
                carry.get(),
                tile.load(lit_u32((group - 1) as u32)),
            ));
            kernel.if_then(lt(slot.clone(), block_count.clone()), |kernel| {
                kernel.store(summary.at(slot), combine(spec, carry.get(), previous.get()));
            });
            kernel.assign(carry, next_carry);
            kernel.barrier();
        });
    } else {
        let carry = kernel.var(carrier, identity(spec));
        // A counted loop is a 32-bit loop on every printer. The count of a
        // rank-two or higher source is a product of u32 extents, so its block
        // count fits 32 bits only inside the index domain
        // (`radix_kir::program::INDEX_LIMIT`), which a launch is refused outside.
        let block_count = convert(block_count, ScalarType::U32);
        kernel.for_range(lit_u32(0), block_count, Size::lit(1), |kernel, slot| {
            let total = kernel.bind(summary.load(slot.clone()));
            kernel.store(summary.at(slot), carry.get());
            kernel.assign(carry, combine(spec, carry.get(), total));
        });
    }
    let carry_lanes = if (group_blocks.is_some() && target.supports(Feature::WorkgroupBarrier))
        || parallel_carries
    {
        u64::from(GROUP_LANES)
    } else {
        1
    };
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(carry_lanes), Size::lit(1)),
    );
    program.span(StageSpan::Replicate);

    // Phase 3: lane `i` applies its block's carry in place.
    let mut kernel = KernelBuilder::new(&format!("{name}.apply"));
    let result = kernel.buffer(output, output_elem, Access::ReadWrite);
    kernel.buffer(source, source_elem, Access::Read);
    let total = count_expr(&mut kernel, source, rank);
    let elements = kernel.bind(total);
    let (unit3, live) = unit(&mut kernel, div_ceil(elements.clone(), group));
    kernel.if_then(live, |kernel| {
        let position = kernel.bind(add(
            mul(unit3.clone(), lit_u64(group)),
            convert(thread_x(), ScalarType::U64),
        ));
        kernel.if_then(lt(position.clone(), elements.clone()), |kernel| {
            // The lane owns output position `position`; its traversal index
            // is the position itself, or the mirror of it for a reverse scan.
            let traversal = kernel.bind(traversal_position(
                spec.reverse,
                position.clone(),
                &elements,
            ));
            // A power-of-two block divides by a shift: the stage-3 bucket is
            // `traversal >> log2(block)`, and no printer can prove a Div
            // exact, so the shift is what the element carries.
            let bucket = if block.is_power_of_two() {
                shr(
                    traversal.clone(),
                    lit_u64(u64::from(block.trailing_zeros())),
                )
            } else {
                div(traversal.clone(), lit_u64(block))
            };
            let carry = kernel.bind(summary.load(bucket));
            let term = kernel.bind(value_in(spec, result.load(position.clone())));
            kernel.store(
                result.at(position),
                value_out(spec, combine(spec, carry, term)),
            );
        });
    });
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(group), div_ceil_size(count.clone(), group)),
    );
    program.span(StageSpan::SplitWorkgroups {
        range: WINDOW.to_owned(),
        workgroups_per_unit: 1,
        owned: vec![OwnedWrite {
            target: WriteTarget::Buffer(output.clone()),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(group * u64::from(output_elem.size_bytes())),
            total_bytes: scaled(count, u64::from(output_elem.size_bytes())),
        }],
        reads: Vec::new(),
    });
    Ok(program.build())
}

pub(crate) use radix_kir_builders::helpers::guarded;

/// The coordinates of flat source position `position`, one `u64` per axis of
/// a row-major source whose extents are those of buffer `source`.
pub(crate) fn coordinates(
    kernel: &mut KernelBuilder,
    source: &str,
    rank: u8,
    position: &Expr,
) -> Vec<Expr> {
    let extents: Vec<Expr> = (0..rank)
        .map(|axis| convert(kernel.extent(source, axis), ScalarType::U64))
        .collect();
    coordinates_over(&extents, position)
}

/// The coordinates of flat `position` over row-major `extents`, one `u64`
/// expression per axis: [`coordinates`] without the builder, so a fold's
/// element (one expression, no statement position) can name them too.
pub(crate) fn coordinates_over(extents: &[Expr], position: &Expr) -> Vec<Expr> {
    if extents.len() == 1 {
        return vec![position.clone()];
    }
    (0..extents.len())
        .map(|axis| {
            let stride = extents[axis + 1..].iter().cloned().reduce(mul);
            let quotient = match stride {
                Some(stride) => div(position.clone(), guarded(stride)),
                None => position.clone(),
            };
            if axis == 0 {
                quotient
            } else {
                rem(quotient, guarded(extents[axis].clone()))
            }
        })
        .collect()
}

/// The group bucket (a `u64`) of the element at `coords`: the key statements
/// are written into the current block and the buckets of the axes combine
/// row-major.
pub(crate) fn group_bucket(kernel: &mut KernelBuilder, group: &ScanGroup, coords: &[Expr]) -> Expr {
    let mut index: Option<Expr> = None;
    for axis in &group.axes {
        for (var, coord) in axis.coords.iter().zip(coords) {
            kernel.push(Stmt::Let {
                var: *var,
                value: coord.clone(),
            });
        }
        for stmt in &axis.block {
            kernel.push(stmt.clone());
        }
        let key = convert(axis.value.clone(), ScalarType::I64);
        let shifted = if axis.min == 0 {
            key
        } else {
            sub(key, lit_int(ScalarType::I64, axis.min))
        };
        let bucket = convert(shifted, ScalarType::U64);
        index = Some(match index {
            None => bucket,
            Some(prev) => add(mul(prev, lit_u64(axis.extent)), bucket),
        });
    }
    kernel.bind(index.unwrap_or_else(|| lit_u64(0)))
}

/// A grouped scan: four stages, every group keeping its own running total.
/// Prefixes are written to the output in phase 2, and the last stage applies
/// the carry in place; only the summary table is scratch.
///
/// The traversal is cut into `C` chunks of `B` elements, `B` the larger of
/// [`BLOCK`] and what keeps the `G * C` summary slots within
/// [`SUMMARY_SLOTS`]. Element `t` of group `g` in chunk `c` is
///
/// ```text
/// carry(g, c) op prefix(t)
/// ```
///
/// where `prefix(t)` is the running total of group `g` inside chunk `c`,
/// ascending in traversal order from the identity, and `carry(g, c)` folds the
/// chunk totals of group `g` for chunks `0..c`, ascending: the blocked order of
/// an ungrouped scan, per group.
///
/// 1. **Init.** Every slot `c * G + g` of the summary takes the identity.
/// 2. **Chunks.** Lane `c` walks its chunk once. Each element's key picks its
///    slot; the slot holds the group's running total, which the lane writes to
///    the output as the element's prefix before or after the element, then
///    updates.
/// 3. **Carries.** Lane `g` replaces each chunk total of group `g` with its
///    exclusive carry, ascending.
/// 4. **Apply.** Lane `p` combines its group's carry into the existing output
///    cell in place.
///
/// No stage is split across partitions: the keys are arbitrary, so no stage
/// owns a contiguous range of its writes.
#[allow(
    clippy::too_many_lines,
    reason = "four stages of one scan, written once"
)]
fn build_grouped(
    spec: &ScanSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    check(spec)?;
    let ScanOrder::Blocked { carry_order, .. } = &spec.order else {
        return Err(refuse("a scan whose block carries fold in two levels"));
    };
    let Some(group) = &spec.group else {
        return Err(shape("a grouped scan with no group"));
    };
    if *carry_order != SlotOrder::Ascending {
        return Err(refuse(
            "a scan whose block carries combine in a halving tree",
        ));
    }
    let (source, source_elem, rank) = (&spec.source.0, spec.source.1, spec.source.2);
    let (output, output_elem) = (&spec.output.0, spec.output.1);
    let carrier = spec.carrier;
    let groups = group
        .axes
        .iter()
        .try_fold(1u64, |count, axis| count.checked_mul(axis.extent))
        .filter(|count| *count > 0)
        .ok_or(impossible_shape(
            "a group domain with no groups or too many",
        ))?;
    if group
        .axes
        .iter()
        .any(|axis| axis.coords.len() != usize::from(rank))
    {
        return Err(impossible_shape(
            "a group key that does not read every coordinate",
        ));
    }
    let lanes = u64::from(GROUP_LANES);
    let count = count_size(source, rank);
    let block = Size::Max(
        Box::new(Size::lit(BLOCK)),
        Box::new(Size::DivCeil(
            Box::new(Size::Mul(
                Box::new(count.clone()),
                Box::new(Size::lit(groups)),
            )),
            Box::new(Size::lit(SUMMARY_SLOTS)),
        )),
    );
    let chunks = Size::DivCeil(Box::new(count.clone()), Box::new(block.clone()));
    let slots = Size::Mul(Box::new(chunks.clone()), Box::new(Size::lit(groups)));
    let name = &spec.name;
    let staged = StageSpan::First {
        reason: SpanReason::Staged,
    };

    let mut program = ProgramBuilder::new(name, target, tier);
    program.determinism(spec.determinism);
    let summary = program.scratch(SUMMARY, carrier, slots.clone(), ScratchInit::Undefined);

    // The global lane of a launch of workgroups of `lanes`.
    let lane_id = |kernel: &mut KernelBuilder| {
        kernel.bind(add(
            mul(convert(group_x(), ScalarType::U64), lit_u64(lanes)),
            convert(thread_x(), ScalarType::U64),
        ))
    };

    // Phase 1: every slot takes the identity.
    let mut kernel = KernelBuilder::new(&format!("{name}.init"));
    kernel.buffer(source, source_elem, Access::Read);
    let slot_count = size_expr(&mut kernel, &slots)?;
    let slot_count = kernel.bind(slot_count);
    let lane = lane_id(&mut kernel);
    kernel.if_then(lt(lane.clone(), slot_count), |kernel| {
        kernel.store(summary.at(lane.clone()), identity(spec));
    });
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(lanes), div_ceil_size(slots.clone(), lanes)),
    );
    program.span(staged.clone());

    // Phase 2: lane `c` walks chunk `c`.
    let mut kernel = KernelBuilder::new(&format!("{name}.chunks"));
    let input = kernel.buffer(source, source_elem, Access::Read);
    bind_term(&mut kernel, spec);
    let result = kernel.buffer(output, output_elem, Access::Write);
    let n = size_expr(&mut kernel, &count)?;
    let n = kernel.bind(n);
    let b = size_expr(&mut kernel, &block)?;
    let b = kernel.bind(b);
    let chunk_count = size_expr(&mut kernel, &chunks)?;
    let chunk_count = kernel.bind(chunk_count);
    let lane = lane_id(&mut kernel);
    kernel.if_then(lt(lane.clone(), chunk_count), |kernel| {
        let base = kernel.bind(mul(lane.clone(), b.clone()));
        // A chunk holds at most `B` elements, and the source fits 32 bits.
        let len = convert(
            min(b.clone(), sub(n.clone(), base.clone())),
            ScalarType::U32,
        );
        kernel.for_range(lit_u32(0), len, Size::lit(1), |kernel, step| {
            let t = kernel.bind(add(base.clone(), convert(step, ScalarType::U64)));
            let position = kernel.bind(traversal_position(spec.reverse, t.clone(), &n));
            let coords = coordinates(kernel, source, rank, &position);
            let bucket = group_bucket(kernel, group, &coords);
            let slot = kernel.bind(add(mul(lane.clone(), lit_u64(groups)), bucket));
            let acc = kernel.bind(summary.load(slot.clone()));
            if spec.total == ScanTotal::Exclusive {
                kernel.store(result.at(position.clone()), value_out(spec, acc.clone()));
            }
            let loaded = input.load(position.clone());
            let value = term_in(spec, kernel, position.clone(), loaded);
            let term = kernel.bind(value);
            let total = kernel.bind(combine(spec, acc, term));
            kernel.store(summary.at(slot), total.clone());
            if spec.total == ScanTotal::Inclusive {
                kernel.store(result.at(position), value_out(spec, total));
            }
        });
    });
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(lanes), div_ceil_size(chunks.clone(), lanes)),
    );
    program.span(staged.clone());

    // Phase 3: lane `g` turns the chunk totals of group `g` into carries.
    let mut kernel = KernelBuilder::new(&format!("{name}.carries"));
    kernel.buffer(source, source_elem, Access::Read);
    let chunk_count = size_expr(&mut kernel, &chunks)?;
    // A counted loop is a 32-bit loop on every printer: the chunk count fits
    // inside the index domain (`radix_kir::program::INDEX_LIMIT`).
    let chunk_count = convert(kernel.bind(chunk_count), ScalarType::U32);
    let lane = lane_id(&mut kernel);
    kernel.if_then(lt(lane.clone(), lit_u64(groups)), |kernel| {
        let carry = kernel.var(carrier, identity(spec));
        kernel.for_range(lit_u32(0), chunk_count, Size::lit(1), |kernel, c| {
            let slot = kernel.bind(add(
                mul(convert(c, ScalarType::U64), lit_u64(groups)),
                lane.clone(),
            ));
            let total = kernel.bind(summary.load(slot.clone()));
            kernel.store(summary.at(slot), carry.get());
            kernel.assign(carry, combine(spec, carry.get(), total));
        });
    });
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(lanes), Size::lit(groups.div_ceil(lanes))),
    );
    program.span(staged.clone());

    // Phase 4: lane `p` applies its group's carry.
    let mut kernel = KernelBuilder::new(&format!("{name}.apply"));
    let result = kernel.buffer(output, output_elem, Access::ReadWrite);
    kernel.buffer(source, source_elem, Access::Read);
    let n = size_expr(&mut kernel, &count)?;
    let n = kernel.bind(n);
    let b = size_expr(&mut kernel, &block)?;
    let b = kernel.bind(b);
    let lane = lane_id(&mut kernel);
    kernel.if_then(lt(lane.clone(), n.clone()), |kernel| {
        let t = kernel.bind(traversal_position(spec.reverse, lane.clone(), &n));
        let coords = coordinates(kernel, source, rank, &lane);
        let bucket = group_bucket(kernel, group, &coords);
        let chunk = div(t.clone(), guarded(b.clone()));
        let slot = kernel.bind(add(mul(chunk, lit_u64(groups)), bucket));
        let carry = kernel.bind(summary.load(slot));
        let term = kernel.bind(value_in(spec, result.load(lane.clone())));
        kernel.store(result.at(lane), value_out(spec, combine(spec, carry, term)));
    });
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(lanes), div_ceil_size(count, lanes)),
    );
    program.span(staged);
    Ok(program.build())
}

// ---------------------------------------------------------------------------
// Plan and operand bindings to a spec
// ---------------------------------------------------------------------------

/// The resources a scan kernel binds, by MIR binding number, with its
/// operation and the source's rank. Every buffer parameter of the KIR
/// program is named [`buffer_name`]`(binding)`, and a run-time extent is an
/// axis of the source, so the dispatcher resolves every name from the call's
/// own resources and shapes.
#[derive(Debug, Clone, PartialEq)]
pub struct ScanOperands {
    /// Require the fixed KIR schedule rather than a target shortcut.
    pub ordered: bool,
    pub source: u32,
    pub output: u32,
    /// The destination cell's numeric store policy.
    pub output_policy: radix_kir::ir::StorePolicy,
    pub op: MirReduceOp,
    pub total: MirScanTotal,
    pub rank: u8,
    pub reverse: bool,
    /// The group keys, lowered, when the scan is grouped.
    pub group: Option<ScanGroup>,
    /// The family of the scanned value: a plain number or the stored decimal
    /// `d64`, from the MIR term's type.
    pub value: ReduceValue,
    /// A total per-element conversion before folding.
    pub term_conversion: Option<(ScalarType, ScalarType)>,
    /// A proven non-faulting floating-point term, evaluated once per element.
    pub term: Option<TermStage>,
}

/// The unprojected local an operand reads, if it reads one.
fn operand_local(operand: &MirOperand) -> Option<MirLocalId> {
    match operand {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(local),
            projections,
        }) if projections.is_empty() => Some(*local),
        _ => None,
    }
}

/// Read only identity and a single ordinary, total conversion of the element.
fn term_conversion(
    function: &MirFunction,
    rank: u8,
    context: &MirValidationContext<'_>,
) -> Option<Option<(ScalarType, ScalarType)>> {
    let [block] = function.blocks.as_slice() else {
        return None;
    };
    let element = function.params.last()?;
    if function.params.len() != usize::from(rank) + 1 {
        return None;
    }
    let MirTerminatorKind::Return(Some(returned)) = &block.terminator.kind else {
        return None;
    };
    if block.statements.is_empty() {
        return (operand_local(returned) == Some(element.local)).then_some(None);
    }
    let statement = match block.statements.as_slice() {
        [statement] => statement,
        [statement, copy] => {
            // MIR lowering materializes a conversion temporary before storing the local.
            let MirStatementKind::RuntimeCall {
                destination: Some(destination),
                ..
            } = &statement.kind
            else {
                return None;
            };
            let MirStatementKind::Assign { place, value } = &copy.kind else {
                return None;
            };
            let radix_mir::MirValueKind::Operand(operand) = &value.kind else {
                return None;
            };
            if !matches!((operand, &destination.base), (MirOperand::Temp(temp), MirPlaceBase::Temp(dest)) if temp == dest && destination.projections.is_empty())
                || !matches!(returned, MirOperand::Place(result) if result == place && place.projections.is_empty())
            {
                return None;
            }
            statement
        }
        _ => return None,
    };
    let MirStatementKind::RuntimeCall {
        destination: Some(destination),
        call,
    } = &statement.kind
    else {
        return None;
    };
    let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
        return None;
    };
    let returned_destination = match (returned, &destination.base) {
        (MirOperand::Place(place), _) => place == destination,
        (MirOperand::Temp(temp), MirPlaceBase::Temp(dest)) => {
            temp == dest && destination.projections.is_empty()
        }
        _ => false,
    };
    if !(returned_destination || block.statements.len() == 2)
        || !matches!(call.args.as_slice(), [arg] if operand_local(arg) == Some(element.local))
        || !matches!(
            conversion.flavor,
            MirConversionFlavor::Cast | MirConversionFlavor::Runtime
        )
        || conversion.store.is_some()
        || conversion.recovery.is_some()
        || conversion.recovery_block.is_some()
        || !conversion.params.is_empty()
        || !conversion.struct_defaults.is_empty()
        || conversion.target_ty != call.return_ty
        || conversion.source_ty != element.ty
    {
        return None;
    }
    let scalar = |ty| match context.layouts.layout_for_type(ty).ok()?.kind {
        radix_mir::MirLayoutKind::Scalar(radix_mir::MirScalarLayout::I32) => Some(ScalarType::I32),
        radix_mir::MirLayoutKind::Scalar(radix_mir::MirScalarLayout::F32) => Some(ScalarType::F32),
        _ => None,
    };
    let (from, to) = (scalar(conversion.source_ty)?, scalar(conversion.target_ty)?);
    if conversion.source_ty == conversion.target_ty {
        Some(None)
    } else if (from, to) == (ScalarType::I32, ScalarType::F32) {
        Some(Some((from, to)))
    } else {
        None
    }
}

/// The operand bindings of a scan kernel from the body and signature it was
/// emitted from. `functions` are the program's, to read the term helper.
///
/// The body must be exactly the scan and its return. Terms may be identity,
/// a supported conversion, or a non-faulting f32 computation with scalar
/// captures. A computed sum uses the fixed schedule only at an ordered site;
/// an ordinary CPU sum may instead use the exact accumulator.
///
/// # Errors
///
/// [`LowerError::NotYet`] for a form outside the first scope;
/// [`LowerError::Shape`] when the body or signature does not match the plan.
pub fn scan_operands(
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
    functions: &[MirFunction],
    context: &MirValidationContext<'_>,
) -> Result<ScanOperands, LowerError> {
    if !matches!(plan, CollectionKernelPlan::Scan { .. }) {
        return Err(refuse(recipe_name(plan)));
    }
    let fused = || refuse("a scan inside a larger kernel body");
    let [block] = emission.function.blocks.as_slice() else {
        return Err(fused());
    };
    let [statement] = block.statements.as_slice() else {
        return Err(fused());
    };
    let MirStatementKind::RuntimeCall {
        destination: Some(destination),
        call,
    } = &statement.kind
    else {
        return Err(fused());
    };
    let MirIntrinsic::Scan(scan) = &call.intrinsic else {
        return Err(fused());
    };
    let returned = matches!(
        &block.terminator.kind,
        MirTerminatorKind::Return(Some(operand))
            if match (operand, destination) {
                (MirOperand::Place(returned), destination) => returned == destination,
                (
                    MirOperand::Temp(returned),
                    MirPlace { base: MirPlaceBase::Temp(destination), projections },
                ) => returned == destination && projections.is_empty(),
                _ => false,
            }
    );
    if !returned {
        return Err(fused());
    }
    // The source is followed by the term captures and helper, then the keys.
    let [source, rest @ ..] = call.args.as_slice() else {
        return Err(shape("a scan call with another operand list"));
    };
    let count = usize::try_from(scan.term_captures).map_err(|_| shape("too many scan captures"))?;
    let Some((captured, suffix)) = rest.split_at_checked(count) else {
        return Err(shape("a scan call with another operand list"));
    };
    let [MirOperand::Constant(MirConstant::Function(term)), keys @ ..] = suffix else {
        return Err(shape("a scan call with another operand list"));
    };
    let helper = functions
        .iter()
        .find(|function| function.id == *term)
        .ok_or(shape("the scan's term helper is not in the program"))?;
    let (term_conversion, term) = if captured.is_empty()
        && let Some(conversion) = term_conversion(helper, scan.rank, context)
    {
        (conversion, None)
    } else {
        let term = crate::grid_recipe::lower_term_helper(
            helper, scan.rank, captured, emission, functions, context, scan.op,
        )?
        .stage;
        if term.element_lanes != 1
            || term.element_scalar != ScalarType::F32
            || term.value_scalar != ScalarType::F32
            || term
                .captures
                .iter()
                .any(|c| !matches!(c, TermCapture::Scalar { .. }))
            || !no_fault_or_tensor_capture(&term)
            || !safe_statement_term(&term)
        {
            return Err(refuse(
                "a scan term that may fault or has unsupported captures",
            ));
        }
        (None, Some(term))
    };
    let signature = &emission.signature;
    let resources: Vec<&MirKernelResource> = std::iter::once(&signature.input)
        .chain(&signature.extra_inputs)
        .collect();
    let local = operand_local(source).ok_or_else(fused)?;
    let source = resources
        .iter()
        .find(|r| r.kind == MirKernelResourceKind::StorageBuffer && r.source_local == Some(local))
        .map(|r| r.binding)
        .ok_or_else(fused)?;
    let group = match &scan.group {
        Some(group) => Some(scan_group(
            group, keys, scan.rank, emission, functions, context,
        )?),
        None if keys.is_empty() => None,
        None => return Err(shape("a scan call with another operand list")),
    };
    Ok(ScanOperands {
        ordered: scan.ordered,
        source,
        group,
        output: signature.output.binding,
        output_policy: crate::lane::tensor_cell_policy(
            &emission.function,
            context,
            signature.output.source_local,
        )?,
        op: scan.op,
        total: scan.total,
        rank: scan.rank,
        reverse: scan.reverse,
        value: ReduceValue::of(context.types.as_table(), scan.term_ty),
        term_conversion,
        term,
    })
}

/// A key helper of the form `coordinate % modulus` or `coordinate % modulus
/// +/- offset`, read from its MIR: the coordinate's axis, the modulus (a
/// positive literal) and the signed offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RemainderKey {
    pub axis: usize,
    pub modulus: u64,
    pub offset: i64,
}

impl RemainderKey {
    /// The key as KIR over the coordinate variables of the axis (`u64`): a
    /// coordinate is never negative, so the remainder is the unsigned one,
    /// which every printer takes (a signed remainder needs a fault lowering a
    /// printer may lack).
    pub(crate) fn value(self, coords: &[VarId]) -> Expr {
        let rest = convert(
            rem(Expr::Var(coords[self.axis]), lit_u64(self.modulus)),
            ScalarType::I64,
        );
        if self.offset == 0 {
            rest
        } else {
            add(rest, lit_int(ScalarType::I64, i128::from(self.offset)))
        }
    }
}

/// Resolve a coordinate operand in a key helper, optionally following one
/// leading same-typed identity copy of a coordinate parameter into a temporary
/// (emitted for refined integer reads).
pub(crate) fn coordinate_axis_operand(
    function: &MirFunction,
    rank: u8,
    copy: Option<&MirStatement>,
    lhs: &MirOperand,
) -> Option<usize> {
    use radix_mir::MirValueKind;
    let Some(statement) = copy else {
        let local = operand_local(lhs)?;
        return function
            .params
            .iter()
            .take(usize::from(rank))
            .position(|param| param.local == local);
    };
    let MirStatementKind::Assign { place, value } = &statement.kind else {
        return None;
    };
    let MirValueKind::Operand(source) = &value.kind else {
        return None;
    };
    let MirOperand::Temp(temp) = lhs else {
        return None;
    };
    let slot = function.temps.iter().find(|slot| slot.id == *temp)?;
    if !place.projections.is_empty()
        || place.base != MirPlaceBase::Temp(*temp)
        || slot.ty != value.ty
    {
        return None;
    }
    let local = operand_local(source)?;
    function
        .params
        .iter()
        .take(usize::from(rank))
        .position(|param| param.local == local && param.ty == value.ty)
}

/// Recognize a [`RemainderKey`] in `function` (rank coordinates, no captures).
pub(crate) fn remainder_key(function: &MirFunction, rank: u8) -> Option<RemainderKey> {
    use radix_mir::{MirBinOp, MirValueKind};
    let [block] = function.blocks.as_slice() else {
        return None;
    };
    let reads = |operand: &MirOperand, place: &MirPlace, id| match operand {
        MirOperand::Value(value) => *value == id,
        MirOperand::Temp(temp) => {
            matches!(place, MirPlace { base: MirPlaceBase::Temp(t), projections } if t == temp && projections.is_empty())
        }
        MirOperand::Place(read) => read == place,
        MirOperand::Constant(_) => false,
    };
    let (copy, first, second) = match block.statements.as_slice() {
        [first] => (None, first, None),
        [first, second]
            if matches!(
                &first.kind,
                MirStatementKind::Assign { value, .. }
                    if matches!(&value.kind, MirValueKind::Binary { op: MirBinOp::Mod, .. })
            ) =>
        {
            (None, first, Some(second))
        }
        [copy, first] => (Some(copy), first, None),
        [copy, first, second] => (Some(copy), first, Some(second)),
        _ => return None,
    };
    let MirStatementKind::Assign { place, value } = &first.kind else {
        return None;
    };
    let MirValueKind::Binary {
        op: MirBinOp::Mod,
        lhs,
        rhs: MirOperand::Constant(MirConstant::Int(modulus)),
    } = &value.kind
    else {
        return None;
    };
    let axis = coordinate_axis_operand(function, rank, copy, lhs)?;
    let modulus = u64::try_from(*modulus).ok().filter(|m| *m > 0)?;
    let (offset, last) = match second {
        None => (0, (place, value.id)),
        Some(second) => {
            let MirStatementKind::Assign {
                place: second_place,
                value: second_value,
            } = &second.kind
            else {
                return None;
            };
            let MirValueKind::Binary {
                op: op @ (MirBinOp::Add | MirBinOp::Sub),
                lhs,
                rhs: MirOperand::Constant(MirConstant::Int(constant)),
            } = &second_value.kind
            else {
                return None;
            };
            if !reads(lhs, place, value.id) {
                return None;
            }
            let offset = if *op == MirBinOp::Add {
                *constant
            } else {
                constant.checked_neg()?
            };
            (offset, (second_place, second_value.id))
        }
    };
    let MirTerminatorKind::Return(Some(returned)) = &block.terminator.kind else {
        return None;
    };
    reads(returned, last.0, last.1).then_some(RemainderKey {
        axis,
        modulus,
        offset,
    })
}

/// The group keys of a grouped scan: each key axis's helper, lowered inline
/// over the element's coordinates. `keys` are the call's operands after the
/// term: per axis, its captures and then its helper.
fn scan_group(
    group: &MirScanGroupOp,
    mut keys: &[MirOperand],
    rank: u8,
    emission: &KernelEmission,
    functions: &[MirFunction],
    context: &MirValidationContext<'_>,
) -> Result<ScanGroup, LowerError> {
    let mut axes = Vec::with_capacity(group.axes.len());
    for (index, axis) in group.axes.iter().enumerate() {
        if axis.captures != 0 {
            return Err(refuse("a grouped scan whose key has captures"));
        }
        let [
            MirOperand::Constant(MirConstant::Function(helper)),
            rest @ ..,
        ] = keys
        else {
            return Err(shape("a grouped scan call with another operand list"));
        };
        keys = rest;
        let function = functions
            .iter()
            .find(|function| function.id == *helper)
            .ok_or(shape("the scan's key helper is not in the program"))?;
        if function.params.len() != usize::from(rank) {
            return Err(shape(
                "a key helper that does not take one coordinate per axis",
            ));
        }
        let axis_index = u32::try_from(index).map_err(|_| impossible_shape("too many key axes"))?;
        let base = KEY_VAR_BASE + axis_index * KEY_VAR_SPAN;
        let coords: Vec<VarId> = (0..u32::from(rank)).map(|k| VarId(base + k)).collect();
        let args = coords
            .iter()
            .map(|var| crate::lane::TermParam::Scalar {
                expr: Expr::Var(*var),
                scalar: Some(ScalarType::U64),
            })
            .collect();
        if let Some(key) = remainder_key(function, rank) {
            axes.push(KeyAxis {
                min: axis.min,
                extent: axis.extent,
                value: key.value(&coords),
                coords,
                block: Vec::new(),
            });
            continue;
        }
        let term = crate::lane::lower_term(
            function,
            functions,
            &emission.signature,
            context,
            args,
            false,
            base + u32::from(rank),
        )
        .map_err(|_| refuse("a grouped scan whose key the term lowering does not take"))?;
        if term.vars >= KEY_VAR_SPAN - u32::from(rank) {
            return Err(refuse("a grouped scan whose key is too large"));
        }
        if !matches!(term.scalar, ScalarType::I64 | ScalarType::U64) {
            return Err(refuse("a grouped scan whose key is not an integer"));
        }
        axes.push(KeyAxis {
            min: axis.min,
            extent: axis.extent,
            coords,
            block: term.block,
            value: term.value,
        });
    }
    if !keys.is_empty() {
        return Err(shape("a grouped scan call with another operand list"));
    }
    Ok(ScanGroup { axes })
}

/// The scan spec of a scan plan over its operands, each typed by `elems` (MIR
/// binding to element type) and computed under `determinism`.
///
/// # Errors
///
/// [`LowerError::NotYet`] for an operation outside the scope (such as an integer
/// product); [`LowerError::Shape`] when the operands do not fit the plan.
pub fn scan_spec(
    name: &str,
    plan: &CollectionKernelPlan,
    operands: &ScanOperands,
    elems: &BTreeMap<u32, ScalarType>,
    determinism: Determinism,
) -> Result<ScanSpec, LowerError> {
    let CollectionKernelPlan::Scan {
        rank,
        reverse,
        group_count,
        ..
    } = plan
    else {
        return Err(refuse(recipe_name(plan)));
    };
    if *rank != operands.rank {
        return Err(shape("the plan's rank disagrees with the scan's"));
    }
    if *reverse != operands.reverse {
        return Err(shape("the plan's direction disagrees with the scan's"));
    }
    // The plan's finite group count: one for an ungrouped scan, otherwise the
    // size of the group domain.
    let groups = operands.group.as_ref().map_or(Some(1), |group| {
        group
            .axes
            .iter()
            .try_fold(1u64, |count, axis| count.checked_mul(axis.extent))
    });
    if groups != Some(u64::from(*group_count)) {
        return Err(shape("the plan's group count disagrees with the scan's"));
    }
    let elem = |binding: u32| {
        elems
            .get(&binding)
            .copied()
            .ok_or(shape("a scan operand whose element type is not known"))
    };
    let (source_elem, output_elem) = (elem(operands.source)?, elem(operands.output)?);
    // A count is the sum of a boolean source's flags, held in the output's own
    // integer; all and any are the minimum and maximum of the flags, held as
    // `0`/`1` words. The others hold their element.
    let term_elem = operands.term_conversion.map_or(source_elem, |(_, to)| to);
    let (op, carrier) = match operands.op {
        MirReduceOp::Sum => (ScanOp::Sum, term_elem),
        MirReduceOp::Product => (ScanOp::Product, term_elem),
        MirReduceOp::Max => (ScanOp::Max, term_elem),
        MirReduceOp::Min => (ScanOp::Min, term_elem),
        MirReduceOp::Count => (ScanOp::Sum, output_elem),
        MirReduceOp::All => (ScanOp::Min, ScalarType::U32),
        MirReduceOp::Any => (ScanOp::Max, ScalarType::U32),
        MirReduceOp::ArgMax | MirReduceOp::ArgMin => {
            return Err(not_yet_shape("an arg scan, which the compiler refuses"));
        }
    };
    let total = match operands.total {
        MirScanTotal::Inclusive => ScanTotal::Inclusive,
        MirScanTotal::Exclusive => ScanTotal::Exclusive,
    };
    let order = match (op, operands.group.is_some()) {
        (ScanOp::Sum | ScanOp::Product, false) => ScanOrder::TwoLevel {
            block: Size::lit(BLOCK),
            group: Size::lit(GROUP_BLOCKS),
            carry_order: SlotOrder::Ascending,
        },
        _ => ScanOrder::Blocked {
            block: Size::lit(BLOCK),
            carry_order: SlotOrder::Ascending,
        },
    };
    Ok(ScanSpec {
        name: name.to_owned(),
        op,
        carrier,
        term_conversion: operands.term_conversion,
        term: operands.term.clone(),
        value: operands.value,
        total,
        order,
        reverse: operands.reverse,
        group: operands.group.clone(),
        source: (buffer_name(operands.source), source_elem, operands.rank),
        output: (buffer_name(operands.output), output_elem),
        determinism,
    })
}

/// Lower a scan kernel to its KIR class list (one class), its operands typed
/// by `elems`.
///
/// # Errors
///
/// As [`scan_spec`] and [`build`].
pub fn lower_scan_kernel(
    name: &str,
    plan: &CollectionKernelPlan,
    operands: &ScanOperands,
    elems: &BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Vec<Program>, LowerError> {
    let spec = scan_spec(name, plan, operands, elems, determinism)?;
    if !operands.ordered
        && target.kind == radix_kir::TargetKind::Cranelift
        && spec.op == ScanOp::Sum
        && spec.carrier == ScalarType::F32
    {
        if spec.source.0 == spec.output.0 {
            return Err(impossible_shape("a scan whose output is its source"));
        }
        check(&spec)?;
        return Ok(vec![build_exact_sum(
            &spec,
            target,
            tier,
            operands.output_policy,
        )?]);
    }
    if spec.op == ScanOp::Sum
        && spec.source.1 == spec.carrier
        && matches!(
            spec.carrier,
            ScalarType::I32 | ScalarType::U32 | ScalarType::I64 | ScalarType::U64
        )
        && spec.value != ReduceValue::D64
    {
        check(&spec)?;
        return Ok(vec![build_integer_sum(
            &spec,
            target,
            tier,
            operands.output_policy,
        )?]);
    }
    Ok(vec![build_with_schedule(
        &spec,
        target,
        tier,
        operands.ordered,
    )?])
}

#[cfg(test)]
#[path = "scan_term_test.rs"]
mod term_tests;
