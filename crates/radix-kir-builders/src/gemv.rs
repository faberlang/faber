//! Direct GEMV and shared-input GEMV through KIR: `y[r] = sum_k w[r, k] * x[k]`
//! for every row of one or several weight matrices over one shared vector.
//!
//! # Body
//!
//! One program, one class, one launch. A workgroup is [`GROUP_LANES`] lanes
//! and every subgroup folds one row (`128 / subgroup width` rows per
//! workgroup), so a row's partial sums combine inside a subgroup with no
//! threadgroup memory and no barrier. A subgroup with no row folds row 0 and
//! writes nothing, so the fold is reached under subgroup-uniform control.
//!
//! The elements of a row's fold are four-wide blocks. For read operands the
//! target prints as wide loads (`f32`; `bf16`, which is storage only and
//! loads as `f32`), block `i` is `Dot(load4(w, row * K + 4i), load4(x, 4i))`,
//! the native dot of a four-wide load of each (target-ordered), over `K / 4`
//! blocks; the remaining `K % 4` elements are added one by one in ascending
//! order after the fold, by every lane (at most three products). With any
//! other element types, or in a [`Determinism::Deterministic`] program (a
//! `Dot` is target-ordered), the elements are the single products and the
//! fold covers all of `K`.
//!
//! # Cross-lane fold
//!
//! The fold's order is the builder's choice ([`CrossLaneFold`]), as data:
//!
//! * `CrossLaneFold::Defined`: `FoldOrder::defined(GEMV_FOLD_PARTIALS)`,
//!   launch- and printer-independent bits;
//! * `CrossLaneFold::Target`: the hardware order (`simd_sum` on Metal,
//!   the shuffle tree on NVPTX and AMDGCN).
//!
//! [`DEFAULT_CROSS_LANE_FOLD`] is the order the recipes build with. Both are
//! measured on the gemv rungs and the faster one is kept; a program that asks
//! for [`Determinism::Deterministic`] needs `Defined` for its float fold, and
//! the validator refuses a `Target` one by name.
//!
//! # Launch and split
//!
//! `ceil(rows / R)` workgroups per product, `R` rows per workgroup; a
//! shared-input program lays its products' workgroups end to end and each
//! workgroup tests its position against its product's range, uniformly. The
//! rows window (the `Range` parameter [`ROW_WINDOW`], the runtime's
//! `[first, end)` words) splits whole workgroups across partitions exactly as
//! the row statistics do; a shared-input program writes several outputs at
//! different workgroup ranges, so it states no split and runs on the first
//! partition.

use crate::LowerError;
use crate::row_stats::{GROUP_LANES, ROW_FOLD_PARTIALS, ROW_WINDOW, min, size_expr};
use radix_kir::build::expr::{
    add, convert, div, dot, ge, group_x, index, lit_u32, lit_u64, load_wide, lt, mul, rem, select,
    thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{ArithOp, CompareOp};
use radix_kir::program::{ReadWindow, RelativeRead};
use radix_kir::types::AccessWidth;
use radix_kir::{
    Access, AlignFact, ClassPredicate, Determinism, Expr, Feature, FoldOp, FoldOrder, FoldScope,
    KernelTier, Launch, OwnedWrite, Program, ScalarType, Size, StageSpan, Target, WriteTarget,
};
use std::collections::BTreeSet;

/// The partial count of the defined cross-lane fold. One partial per
/// workgroup lane keeps every subgroup width a divisor.
pub const GEMV_FOLD_PARTIALS: u32 = ROW_FOLD_PARTIALS;

/// How the lanes of a row's subgroup combine their partial sums.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrossLaneFold {
    /// [`FoldOrder::defined`]`(`[`GEMV_FOLD_PARTIALS`]`)`.
    Defined,
    /// The hardware's order ([`FoldOrder::Target`]).
    Target,
}

/// The order the recipes build with. Picked by the 2026-11-20 paired timing on
/// Metal (three passes, three binaries, interleaved): `Target` was 10 to 12
/// percent slower on `gemv-layer` in every pass and equal within noise on
/// `gemv-token` and `gemv-output-head`; `Defined` is also the order a
/// deterministic program needs.
pub const DEFAULT_CROSS_LANE_FOLD: CrossLaneFold = CrossLaneFold::Defined;

impl CrossLaneFold {
    const fn order(self) -> FoldOrder {
        match self {
            Self::Defined => FoldOrder::defined(GEMV_FOLD_PARTIALS),
            Self::Target => FoldOrder::Target,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Defined => "defined",
            Self::Target => "target",
        }
    }
}

/// One weight matrix against the shared vector.
#[derive(Debug, Clone, PartialEq)]
pub struct GemvProduct {
    /// The `[rows, K]` weight buffer and its element type.
    pub weight: (String, ScalarType),
    /// The `[rows]` output buffer and its element type.
    pub output: (String, ScalarType),
    pub rows: Size,
}

/// Block-scaled weight parameters for [`GemvSpec`], fused into the weight
/// load without a dequantized buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct ScaledGemv {
    pub orientation: radix_types::scaled_contraction::ScaledOrientation,
    /// The `[N, G]` scale buffer and its element type (`f32`, `f16`, or `bf16`).
    pub scales: (String, ScalarType),
    /// The optional `[N, G]` bias buffer and its element type (same as `scales`).
    pub biases: Option<(String, ScalarType)>,
    /// Literal group count `G > 0`.
    pub groups: u64,
    /// Literal group width `K_phys / G`, or `None` to divide `K_phys / G` at
    /// runtime from the proven quotient contract.
    pub group_width: Option<u64>,
}

/// Everything a GEMV program is built from. One product is the direct GEMV;
/// several are the shared-input GEMV.
#[derive(Debug, Clone, PartialEq)]
pub struct GemvSpec {
    pub name: String,
    /// The `[K]` vector buffer and its element type.
    pub input: (String, ScalarType),
    /// The contracted extent `K`.
    pub width: Size,
    pub products: Vec<GemvProduct>,
    pub cross_lane: CrossLaneFold,
    pub determinism: Determinism,
    /// Optional block-scaled contraction parameters fused into element loads.
    pub scaled: Option<ScaledGemv>,
}

/// Whether the program can use the four-wide `Dot` body: read operands the
/// target prints as wide loads — `f32` everywhere, `f16` or `bf16` where the
/// printer widens one ([`crate::product::prints_wide_half`]) — in a bounded program
/// (a `Dot` accumulates in the target's order, which a deterministic program
/// cannot have: it folds the single products instead).
fn dot_body(spec: &GemvSpec, target: &Target) -> bool {
    if spec.scaled.is_some() {
        return false;
    }
    let wide_elem = |elem: ScalarType| match elem {
        ScalarType::F32 => true,
        ScalarType::F16 | ScalarType::Bf16 => crate::product::prints_wide_half(target),
        _ => false,
    };
    spec.determinism == Determinism::Bounded
        && wide_elem(spec.input.1)
        && spec
            .products
            .iter()
            .all(|product| wide_elem(product.weight.1))
}

/// Default WebGPU `maxStorageBuffersPerShaderStage` limit (WebGPU spec
/// `Limits` table, `Default` column — the same portable floor `Target::wgsl`
/// uses for `max_workgroup`, `max_grid`, and `shared_bytes`).
pub const WGSL_MAX_STORAGE_BUFFERS: usize = 8;

/// Non-data Metal buffer slots a GEMV kernel can bind alongside its tensor
/// buffers: one for the mandatory `ROW_WINDOW` constants block (`k_stage`) and
/// one for the fault record (`kir_fault`) when the body contains a fault site.
const METAL_RESERVED_BUFFER_SLOTS: usize = 2;

/// Maximum data storage-buffer bindings one GEMV launch may carry on `target`.
///
/// Metal's 31 buffer slots (`0..=30`) hold data buffers, the folded constants
/// block (`k_stage`), and any required fault record (`kir_fault`), so Metal
/// reserves [`METAL_RESERVED_BUFFER_SLOTS`] slots from
/// [`radix_mir_abi::abi::METAL_STORAGE_BUFFER_LIMIT`].
#[must_use]
pub const fn max_storage_buffers(target: &Target) -> usize {
    match target.kind {
        radix_kir::TargetKind::Wgsl => WGSL_MAX_STORAGE_BUFFERS,
        radix_kir::TargetKind::Metal => {
            radix_mir_abi::abi::METAL_STORAGE_BUFFER_LIMIT.max_storage_buffers
                - METAL_RESERVED_BUFFER_SLOTS
        }
        radix_kir::TargetKind::Nvptx
        | radix_kir::TargetKind::Amdgcn(_)
        | radix_kir::TargetKind::Cranelift => {
            radix_mir_abi::abi::DEFAULT_STORAGE_BUFFER_LIMIT.max_storage_buffers
        }
    }
}

/// Maximum total literal output rows for which workgroup-per-row GEMV
/// (`FoldScope::Workgroup`, [`GROUP_LANES`] lanes/row) replaces subgroup-per-row
/// (`FoldScope::Subgroup`) on wide GPU contractions (`K >= WORKGROUP_GEMV_MIN_WIDTH`).
///
/// PERF: Small-`M` wide-`K` matrices such as `[256, 8192]` launch only 64–65
/// workgroups at 4 rows/workgroup, starving wide GPUs.
/// Giving each row a full 128-lane workgroup raises grid occupancy 4× while
/// keeping `FoldOrder::defined(GEMV_FOLD_PARTIALS)` bit-for-bit identical.
pub const WORKGROUP_GEMV_MAX_ROWS: u64 = 512;

/// Minimum literal contracted width `K` for workgroup-per-row GEMV.
pub const WORKGROUP_GEMV_MIN_WIDTH: u64 = 1024;

/// Rows folded per workgroup for `target`, or `None` when `target` cannot host
/// a GEMV workgroup (`subgroup_width` does not divide [`GROUP_LANES`] or
/// [`GROUP_LANES`] exceeds `target.max_workgroup`).
#[must_use]
pub const fn rows_per_group(target: &Target) -> Option<u32> {
    let lanes = target.subgroup_width;
    if lanes == 0 || !GROUP_LANES.is_multiple_of(lanes) || GROUP_LANES > target.max_workgroup {
        return None;
    }
    Some(GROUP_LANES / lanes)
}

/// Whether `spec` on `target` should assign one full [`GROUP_LANES`]-lane
/// workgroup to each output row instead of one subgroup per row.
fn use_workgroup_per_row(spec: &GemvSpec, target: &Target) -> bool {
    if target.subgroup_width <= 1
        || spec.scaled.is_some()
        || !target.supports(Feature::WorkgroupBarrier)
        || !target.supports(Feature::SharedMemory)
    {
        return false;
    }
    let Some(width) = spec.width.literal().ok().flatten() else {
        return false;
    };
    if width < WORKGROUP_GEMV_MIN_WIDTH {
        return false;
    }
    let Some(total_rows) = spec.products.iter().try_fold(0u64, |acc, product| {
        product
            .rows
            .literal()
            .ok()
            .flatten()
            .and_then(|rows| acc.checked_add(rows))
    }) else {
        return false;
    };
    total_rows > 0 && total_rows <= WORKGROUP_GEMV_MAX_ROWS && total_rows <= target.max_grid[0]
}

/// Build the GEMV program for `target` at `tier`.
///
/// # Errors
///
/// [`LowerError::Shape`] for a spec that has no product, repeats a buffer,
/// has a read operand that is not `f32`, `f16` or `bf16` (or an output that is
/// not `f32` or `bf16`), has an extent the body cannot express, or a target whose subgroup
/// width does not divide a workgroup.
pub fn build(spec: &GemvSpec, target: &Target, tier: KernelTier) -> Result<Program, LowerError> {
    build_with_alignment(spec, target, tier, false)
}

/// Build the GEMV class programs for `target` at `tier`, in selection order;
/// the last is always selected.
///
/// When `spec.width` is run-time and the body uses four-wide `Dot` loads, an
/// aligned class leads with the predicate `round_down(K, 4) == K`: it proves
/// natural vector alignment on every row's loads and skips the `K % 4` tail
/// loop. Every other case builds one unconditional program.
///
/// # Errors
///
/// As [`build`].
pub fn build_classes(
    spec: &GemvSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Vec<Program>, LowerError> {
    if dot_body(spec, target) && spec.width.literal().ok().flatten().is_none() {
        let mut aligned_spec = spec.clone();
        aligned_spec.name = format!("{}_aligned", spec.name);
        let mut aligned = build_with_alignment(&aligned_spec, target, tier, true)?;
        aligned.selection = Some(ClassPredicate::Compare {
            lhs: Size::RoundDown {
                value: Box::new(spec.width.clone()),
                multiple: Box::new(Size::lit(4)),
            },
            op: CompareOp::Eq,
            rhs: spec.width.clone(),
        });
        let fallback = build_with_alignment(spec, target, tier, false)?;
        return Ok(vec![aligned, fallback]);
    }
    Ok(vec![build_with_alignment(spec, target, tier, false)?])
}

#[allow(clippy::too_many_lines, reason = "one body per recipe, written once")]
fn build_with_alignment(
    spec: &GemvSpec,
    target: &Target,
    tier: KernelTier,
    width_aligned: bool,
) -> Result<Program, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Impossible,
    };
    if spec.products.is_empty() {
        return Err(shape("a gemv with no product"));
    }
    let mut names = BTreeSet::new();
    names.insert(spec.input.0.as_str());
    for product in &spec.products {
        if !names.insert(product.weight.0.as_str()) || !names.insert(product.output.0.as_str()) {
            return Err(shape("a gemv whose operands share a buffer"));
        }
    }
    let Some(subgroup_rows) = rows_per_group(target) else {
        return Err(shape("a subgroup width that does not divide the workgroup"));
    };
    let workgroup_per_row = use_workgroup_per_row(spec, target);
    let rows_per_group = if workgroup_per_row { 1 } else { subgroup_rows };
    let row_lanes = if workgroup_per_row {
        GROUP_LANES
    } else {
        target.subgroup_width
    };
    let fold_scope = if workgroup_per_row {
        FoldScope::Workgroup
    } else {
        FoldScope::Subgroup
    };
    // `f16` and `bf16` are storage only: a load widens either to `f32`
    // exactly, so every operand is computed as `f32`.
    let supported =
        |elem: ScalarType| matches!(elem, ScalarType::F32 | ScalarType::F16 | ScalarType::Bf16);
    let supported_float =
        |elem: ScalarType| matches!(elem, ScalarType::F32 | ScalarType::F16 | ScalarType::Bf16);
    let supported_scaled_weight = |elem: ScalarType| {
        matches!(
            elem,
            ScalarType::I8
                | ScalarType::U8
                | ScalarType::I16
                | ScalarType::U16
                | ScalarType::I32
                | ScalarType::U32
                | ScalarType::I64
                | ScalarType::U64
                | ScalarType::F16
                | ScalarType::Bf16
                | ScalarType::F32
        )
    };
    if let Some(scaled) = &spec.scaled {
        if spec.products.len() != 1 {
            return Err(shape("a scaled gemv with multiple products"));
        }
        if scaled.groups == 0 {
            return Err(shape("a scaled gemv with zero groups"));
        }
        if !names.insert(scaled.scales.0.as_str())
            || scaled
                .biases
                .as_ref()
                .is_some_and(|b| !names.insert(b.0.as_str()))
        {
            return Err(shape("a scaled gemv whose operands share a buffer"));
        }
        if !supported_float(scaled.scales.1)
            || scaled
                .biases
                .as_ref()
                .is_some_and(|b| b.1 != scaled.scales.1)
        {
            return Err(shape("a scaled gemv scale or bias with unsupported type"));
        }
        let product = &spec.products[0];
        let (weight_elem, peer_elem) = match scaled.orientation {
            radix_types::scaled_contraction::ScaledOrientation::Left
            | radix_types::scaled_contraction::ScaledOrientation::TransposedLeft => {
                (product.weight.1, spec.input.1)
            }
            radix_types::scaled_contraction::ScaledOrientation::TransposedRight
            | radix_types::scaled_contraction::ScaledOrientation::UntransposedRight => {
                (spec.input.1, product.weight.1)
            }
        };
        if !supported_scaled_weight(weight_elem)
            || !supported_float(peer_elem)
            || !supported_float(product.output.1)
        {
            return Err(shape("a scaled gemv operand with unsupported type"));
        }
    } else if !supported(spec.input.1)
        || spec
            .products
            .iter()
            .any(|p| !supported(p.weight.1) || !supported(p.output.1))
    {
        return Err(shape("a gemv operand that is not f32, f16 or bf16"));
    }

    if names.len() > max_storage_buffers(target) {
        return Err(shape(
            "a gemv binding count that exceeds the target storage-buffer limit",
        ));
    }

    let name = spec.name.clone();
    let mut kernel = KernelBuilder::new(&name);
    let input = kernel.buffer(&spec.input.0, spec.input.1, Access::Read);
    let scaled_buffers = if let Some(scaled) = &spec.scaled {
        let scales = kernel.buffer(&scaled.scales.0, scaled.scales.1, Access::Read);
        let biases = scaled
            .biases
            .as_ref()
            .map(|b| kernel.buffer(&b.0, b.1, Access::Read));
        Some((scaled.clone(), scales, biases))
    } else {
        None
    };
    let mut buffers = Vec::with_capacity(spec.products.len());
    for product in &spec.products {
        let weight = kernel.buffer(&product.weight.0, product.weight.1, Access::Read);
        let output = kernel.buffer(&product.output.0, product.output.1, Access::Write);
        buffers.push((weight, output));
    }
    let window = kernel.range(ROW_WINDOW);
    let width = size_expr(&mut kernel, &spec.width)?;
    // Each product's row count, and its workgroups laid end to end.
    let mut units_start = Vec::with_capacity(spec.products.len());
    let mut units_len = Vec::with_capacity(spec.products.len());
    let mut rows_of = Vec::with_capacity(spec.products.len());
    let mut total = lit_u32(0);
    let mut total_size = Size::lit(0);
    let ceil_rows = |rows: Expr| {
        if rows_per_group == 1 {
            rows
        } else {
            div(
                index(add(rows, lit_u32(rows_per_group - 1))),
                lit_u32(rows_per_group),
            )
        }
    };
    for product in &spec.products {
        let rows = size_expr(&mut kernel, &product.rows)?;
        let rows = kernel.bind(rows);
        let units = kernel.bind(ceil_rows(rows.clone()));
        units_start.push(kernel.bind(total.clone()));
        total = kernel.bind(index(add(total, units.clone())));
        units_len.push(units);
        rows_of.push(rows);
        let product_units = if rows_per_group == 1 {
            product.rows.clone()
        } else {
            Size::DivCeil(
                Box::new(product.rows.clone()),
                Box::new(Size::lit(u64::from(rows_per_group))),
            )
        };
        total_size = Size::Add(Box::new(total_size), Box::new(product_units));
    }
    match total_size.literal() {
        Ok(Some(grid)) if grid > target.max_grid[0] => {
            return Err(shape("a gemv launch grid that exceeds the target limit"));
        }
        Err(_) => {
            return Err(shape("a gemv launch grid that overflows"));
        }
        Ok(_) => {}
    }
    let window_lane = |lane| Expr::Extract {
        vector: Box::new(window.clone()),
        lane,
    };
    let unit = kernel.bind(index(add(window_lane(0), group_x())));
    let end = kernel.bind(min(window_lane(1), total));
    let row_of_group = if rows_per_group == 1 {
        lit_u32(0)
    } else {
        kernel.bind(div(thread_x(), lit_u32(row_lanes)))
    };
    // The single-product form splits whole workgroups over its output rows
    // (`span_of`): its weight and output address partition-local slabs through
    // the runtime's per-partition `[origin, stride]` words. The replica origin
    // `[0, 0]` reproduces the unsplit bits. A shared-input program writes
    // several outputs at workgroup ranges and runs on the first partition, so
    // it keeps every buffer globally addressed.
    let slab_origins = (spec.products.len() == 1 && spec.scaled.is_none()).then(|| {
        let product = &spec.products[0];
        (
            kernel.slab_origin(&product.weight.0),
            kernel.slab_origin(&product.output.0),
        )
    });
    // The first word of a slab-origin parameter: the partition's first element.
    let origin_of = |param: &Expr| Expr::Extract {
        vector: Box::new(param.clone()),
        lane: 0,
    };

    let dot_path = dot_body(spec, target);
    let literal_width = spec.width.literal().ok().flatten();
    let aligned = width_aligned || literal_width.is_some_and(|k| k.is_multiple_of(4));
    // A whole block's alignment is per element size: 16 bytes of `f32`, 8 of
    // `bf16` (the runtime binds every buffer 16-byte aligned); any block at
    // element alignment only states nothing.
    let block_align = |elem: ScalarType| {
        if aligned {
            crate::product::group_align(elem)
        } else {
            AlignFact::Element
        }
    };
    let input_align = block_align(spec.input.1);
    // The whole four-wide blocks of a row, and the first element after them.
    let blocks = Size::DivCeil(
        Box::new(Size::RoundDown {
            value: Box::new(spec.width.clone()),
            multiple: Box::new(Size::lit(4)),
        }),
        Box::new(Size::lit(4)),
    );
    // The fold's first block byte and the tail's first element, stated at 64
    // bits and narrowed: a `u32` product is an exact-arithmetic fault site,
    // and a kernel with one binds a fault record, which a workgroup split
    // cannot carry (a fault's lane is numbered by the launch's own
    // workgroups). Both products are below the row's `K`, a `u32` extent.
    let tail_start = kernel.bind(index(mul(
        convert(div(width.clone(), lit_u32(4)), ScalarType::U64),
        lit_u64(4),
    )));
    let cross_lane = spec.cross_lane;
    let first_lane = radix_kir::build::expr::eq(rem(thread_x(), lit_u32(row_lanes)), lit_u32(0));

    for product in 0..spec.products.len() {
        let (weight, output) = (&buffers[product].0, &buffers[product].1);
        let (start, len) = (units_start[product].clone(), units_len[product].clone());
        let rows = rows_of[product].clone();
        let in_product = radix_kir::build::expr::and(
            radix_kir::build::expr::and(
                ge(unit.clone(), start.clone()),
                lt(unit.clone(), end.clone()),
            ),
            lt(unit.clone(), index(add(start.clone(), len))),
        );
        let (unit, width, row_of_group, input, tail_start) = (
            unit.clone(),
            width.clone(),
            row_of_group.clone(),
            &input,
            tail_start.clone(),
        );
        let (blocks, weight, output) = (blocks.clone(), weight.clone(), output.clone());
        let weight_align = block_align(spec.products[product].weight.1);
        kernel.if_then(in_product, |k| {
            // The product's first row of its block of rows, computed at 64
            // bits and narrowed: a `u32` product is an exact-arithmetic fault
            // site (see `tail_start`), and the product is below the row count.
            // The product binds alone, and multiplies in the ring word:
            // `unit` is below the slab's units, so the product names a row of
            // the partition, inside the index domain, where the ring word is
            // exact — and the capability gate asks no wide carrier for it.
            let scaled = k.bind(Expr::arith(
                ArithOp::WrapMul,
                convert(Expr::arith(ArithOp::WrapSub, unit, start), ScalarType::U64),
                lit_u64(u64::from(rows_per_group)),
            ));
            let row = k.bind(index(add(scaled, convert(row_of_group, ScalarType::U64))));
            let live = k.bind(lt(row.clone(), rows.clone()));
            // A subgroup with no row folds row 0 and writes nothing.
            let row = k.bind(select(live.clone(), row, lit_u32(0)));
            // `row < rows` and `rows * width` stays inside the weight's index
            // domain, so the 64-bit row base is exact in the ring word.
            let base = Expr::arith(
                ArithOp::WrapMul,
                convert(row.clone(), ScalarType::U64),
                convert(width.clone(), ScalarType::U64),
            );
            // Inactive subgroups still participate in the fold. Their weight
            // address must be in the local slab, not global row zero, which
            // can precede the partition's origin. When `live`, `base >= origin`
            // by partition slab coverage; when inactive, `origin - origin == 0`.
            let base = match &slab_origins {
                Some((weight_origin, _)) => {
                    let origin = origin_of(weight_origin);
                    Expr::arith(
                        ArithOp::WrapSub,
                        select(live.clone(), base, origin.clone()),
                        origin,
                    )
                }
                None => base,
            };
            let base = k.bind(base);
            let total = if dot_path {
                let element = |i: Expr| {
                    // `4i` is below the row's `K`, a `u32` extent. A fold
                    // element is one expression and cannot host a fault, so
                    // the address arithmetic runs in the ring word: `4i` and
                    // `base + 4i` name word addresses inside the weight's
                    // index domain, so each stays below 2^63 and the ring
                    // word is exact.
                    let at = Expr::arith(ArithOp::WrapMul, convert(i, ScalarType::U64), lit_u64(4));
                    dot(
                        load_wide(
                            weight.at(Expr::arith(ArithOp::WrapAdd, base.clone(), at.clone())),
                            AccessWidth::W4,
                            weight_align,
                        ),
                        load_wide(input.at(at), AccessWidth::W4, input_align),
                        AccessWidth::W4,
                    )
                };
                let blocks_sum = k.fold(
                    FoldOp::Sum,
                    ScalarType::F32,
                    fold_scope,
                    cross_lane.order(),
                    blocks,
                    element,
                );
                if aligned {
                    blocks_sum
                } else {
                    // The `K % 4` tail, ascending, accumulated by the first lane only.
                    let total = k.var(ScalarType::F32, blocks_sum);
                    k.if_then(first_lane.clone(), |k| {
                        k.for_range(tail_start, width.clone(), Size::lit(1), |k, j| {
                            let at = convert(j.clone(), ScalarType::U64);
                            let product = mul(
                                weight.load(Expr::arith(
                                    ArithOp::WrapAdd,
                                    base.clone(),
                                    at.clone(),
                                )),
                                input.load(at),
                            );
                            k.assign(total, add(total.get(), product));
                        });
                    });
                    total.get()
                }
            } else if let Some((scaled, scales_buf, biases_buf)) = &scaled_buffers {
                use radix_types::scaled_contraction::ScaledOrientation;
                let gw = match scaled.group_width {
                    Some(w) => lit_u32(u32::try_from(w).unwrap_or(u32::MAX)),
                    None => {
                        let physical_k = match scaled.orientation {
                            ScaledOrientation::Left | ScaledOrientation::TransposedRight => {
                                width.clone()
                            }
                            ScaledOrientation::TransposedLeft => rows.clone(),
                            ScaledOrientation::UntransposedRight => lit_u32(1),
                        };
                        div(
                            physical_k,
                            lit_u32(u32::try_from(scaled.groups).unwrap_or(u32::MAX)),
                        )
                    }
                };
                let gw = k.bind(gw);
                let weight_elem = match scaled.orientation {
                    ScaledOrientation::Left | ScaledOrientation::TransposedLeft => {
                        spec.products[product].weight.1
                    }
                    ScaledOrientation::TransposedRight | ScaledOrientation::UntransposedRight => {
                        spec.input.1
                    }
                };
                let to_f32 = |expr: Expr| {
                    if matches!(
                        weight_elem,
                        ScalarType::F32 | ScalarType::F16 | ScalarType::Bf16
                    ) {
                        expr
                    } else {
                        convert(expr, ScalarType::F32)
                    }
                };
                let element = |i: Expr| {
                    let (raw_w, s_addr, peer_val) = match scaled.orientation {
                        ScaledOrientation::Left => {
                            let w_addr = Expr::arith(
                                ArithOp::WrapAdd,
                                base.clone(),
                                convert(i.clone(), ScalarType::U64),
                            );
                            let g = div(i.clone(), gw.clone());
                            let s_addr = Expr::arith(
                                ArithOp::WrapAdd,
                                Expr::arith(
                                    ArithOp::WrapMul,
                                    convert(row.clone(), ScalarType::U64),
                                    lit_u64(scaled.groups),
                                ),
                                convert(g, ScalarType::U64),
                            );
                            (
                                weight.load(w_addr),
                                s_addr,
                                input.load(convert(i, ScalarType::U64)),
                            )
                        }
                        ScaledOrientation::TransposedLeft => {
                            let w_addr = Expr::arith(
                                ArithOp::WrapAdd,
                                Expr::arith(
                                    ArithOp::WrapMul,
                                    convert(i.clone(), ScalarType::U64),
                                    convert(rows.clone(), ScalarType::U64),
                                ),
                                convert(row.clone(), ScalarType::U64),
                            );
                            let g = div(row.clone(), gw.clone());
                            let s_addr = Expr::arith(
                                ArithOp::WrapAdd,
                                Expr::arith(
                                    ArithOp::WrapMul,
                                    convert(i.clone(), ScalarType::U64),
                                    lit_u64(scaled.groups),
                                ),
                                convert(g, ScalarType::U64),
                            );
                            (
                                weight.load(w_addr),
                                s_addr,
                                input.load(convert(i, ScalarType::U64)),
                            )
                        }
                        ScaledOrientation::TransposedRight => {
                            let w_addr = Expr::arith(
                                ArithOp::WrapAdd,
                                base.clone(),
                                convert(i.clone(), ScalarType::U64),
                            );
                            let g = div(i.clone(), gw.clone());
                            let s_addr = convert(g, ScalarType::U64);
                            (
                                input.load(convert(i, ScalarType::U64)),
                                s_addr,
                                weight.load(w_addr),
                            )
                        }
                        ScaledOrientation::UntransposedRight => {
                            let w_addr = Expr::arith(
                                ArithOp::WrapAdd,
                                base.clone(),
                                convert(i.clone(), ScalarType::U64),
                            );
                            let s_addr = Expr::arith(
                                ArithOp::WrapMul,
                                convert(i.clone(), ScalarType::U64),
                                lit_u64(scaled.groups),
                            );
                            (
                                input.load(convert(i, ScalarType::U64)),
                                s_addr,
                                weight.load(w_addr),
                            )
                        }
                    };
                    let scaled_w = mul(to_f32(raw_w), scales_buf.load(s_addr.clone()));
                    let dequant_w = match biases_buf {
                        Some(biases) => add(scaled_w, biases.load(s_addr)),
                        None => scaled_w,
                    };
                    match scaled.orientation {
                        ScaledOrientation::Left | ScaledOrientation::TransposedLeft => {
                            mul(dequant_w, peer_val)
                        }
                        ScaledOrientation::TransposedRight
                        | ScaledOrientation::UntransposedRight => mul(peer_val, dequant_w),
                    }
                };
                k.fold(
                    FoldOp::Sum,
                    ScalarType::F32,
                    fold_scope,
                    cross_lane.order(),
                    spec.width.clone(),
                    element,
                )
            } else {
                let element = |i: Expr| {
                    // A fold element cannot host a fault: the address names a
                    // word of the row, inside the index domain, so the ring
                    // word is exact.
                    let at = convert(i, ScalarType::U64);
                    mul(
                        weight.load(Expr::arith(ArithOp::WrapAdd, base.clone(), at.clone())),
                        input.load(at),
                    )
                };
                k.fold(
                    FoldOp::Sum,
                    ScalarType::F32,
                    fold_scope,
                    cross_lane.order(),
                    spec.width.clone(),
                    element,
                )
            };
            let writes = radix_kir::build::expr::and(live, first_lane.clone());
            k.if_then(writes, |k| {
                // The output's type applies at the store; its index is the
                // partition-local row.
                let at = match &slab_origins {
                    Some((_, output_origin)) => Expr::arith(
                        ArithOp::WrapSub,
                        convert(row, ScalarType::U64),
                        origin_of(output_origin),
                    ),
                    None => convert(row, ScalarType::U64),
                };
                k.store(output.at(at), total);
            });
        });
    }

    let built = kernel.finish();
    if matches!(target.kind, radix_kir::TargetKind::Metal) {
        // Metal shares its 31 buffer slots across data buffers, the mandatory
        // ROW_WINDOW constants block (`k_stage`), and any required fault slot.
        let total_slots = names.len() + 1 + usize::from(built.faults_with_scratch(&[]));
        if total_slots > radix_mir_abi::abi::METAL_STORAGE_BUFFER_LIMIT.max_storage_buffers {
            return Err(shape(
                "a gemv binding count that exceeds the target storage-buffer limit",
            ));
        }
    }

    let mut program = ProgramBuilder::new(&name, target, tier);
    program.determinism(spec.determinism);
    program.stage(
        built,
        Launch::linear(Size::lit(u64::from(GROUP_LANES)), total_size),
    );
    if spec.scaled.is_none()
        && let [product] = spec.products.as_slice()
    {
        // The weight address is row*K + column in a 64-bit carrier. Rows,
        // columns and workgroup windows themselves still fit in u32.
        program.wide_buffer(&product.weight.0);
    }
    program.span(span_of(spec, rows_per_group));
    Ok(program.build())
}

/// A direct GEMV splits whole workgroups across partitions; a shared-input
/// program writes several outputs at different workgroup ranges and runs on
/// the first partition.
fn span_of(spec: &GemvSpec, rows_per_group: u32) -> StageSpan {
    if spec.scaled.is_some() {
        return StageSpan::First {
            reason: radix_kir::SpanReason::WritesNotLaneLocal,
        };
    }
    let [product] = spec.products.as_slice() else {
        return StageSpan::First {
            reason: radix_kir::SpanReason::WritesNotLaneLocal,
        };
    };
    let bytes = u64::from(product.output.1.size_bytes());
    // One unit reads its `rows_per_group` whole weight rows: the weight's
    // own `rows_per_group × K × weight element bytes`, which the owned
    // output's unit (the rows per workgroup × output element bytes) does
    // not describe. The stated window is what the split's per-binding slab
    // proof uses, so a later partition fetches its own rows and a window
    // borrowed from the output would refuse or under-cover.
    let weight_unit_bytes = Size::lit(u64::from(rows_per_group))
        .times(Size::lit(u64::from(product.weight.1.size_bytes())))
        .times(spec.width.clone());
    StageSpan::SplitWorkgroups {
        range: ROW_WINDOW.to_owned(),
        workgroups_per_unit: 1,
        owned: vec![OwnedWrite {
            target: WriteTarget::Buffer(product.output.0.clone()),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(u64::from(rows_per_group) * bytes),
            total_bytes: Size::Mul(Box::new(Size::lit(bytes)), Box::new(product.rows.clone())),
        }],
        reads: vec![ReadWindow {
            target: WriteTarget::Buffer(product.weight.0.clone()),
            relative: Some(RelativeRead {
                bytes_per_unit: weight_unit_bytes,
                before_bytes: Size::lit(0),
                after_bytes: Size::lit(0),
                align_rows: 1,
            }),
            absolute: None,
        }],
    }
}
