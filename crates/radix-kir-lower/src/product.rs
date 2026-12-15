//! Matrix products through KIR: `out[b, i, j] = sum_k left[b, i, k] * right[b / share, k, j]`.
//!
//! # Classes
//!
//! A product is one program per shape class, chosen by the data in each
//! program's [`ClassPredicate`](radix_kir::ClassPredicate):
//!
//! * **Direct GEMV** (`n == 1`, unbatched, [`RightLayout::RowMajor`], distinct
//!   read buffers, `m` not literally one): lowered by
//!   [`crate::gemv::build_classes`], emitting an aligned four-wide `Dot` class
//!   for `K % 4 == 0` ahead of the general tail-handling fallback when `K` is
//!   run-time.
//! * **One row** (`m == 1`): the product is a vector times a matrix for every
//!   batch, and the body is a GEMV-class body. A right operand stored `[N, K]`
//!   (a resident transposed view, [`RightLayout::OutIn`]) is exactly the direct
//!   GEMV, built by [`crate::gemv::build`], when there is one batch. A right
//!   operand stored `[K, N]` has columns of the product contiguous across
//!   lanes, so a workgroup of [`COLUMN_LANES`] columns is split along K over
//!   [`COLUMN_SLICES`] slices that combine through threadgroup memory; the
//!   batch is the outer grid axis, so one launch covers every batch.
//! * **Rank-one outer update** (`k == 1`): one lane owns one output element,
//!   multiplying its left row value by the corresponding right column value.
//! * **Tile** (everything else, the GQA share included): one workgroup owns a
//!   [`TileGeometry`] output tile of one batch and walks K in slices of the
//!   geometry's `k`. Each slice is staged through threadgroup memory by
//!   guarded scalar loads that zero-fill every tail, so any `M`, `K` and `N`
//!   is admitted with no alignment law. Rows and columns outside the matrix
//!   are never stored.
//! * **Aligned tile** (the same bodies, one class ahead of the scalar tile):
//!   when `K` and `N` are tile multiples — literal, or checked by the class
//!   predicate at launch — each staging step moves four contiguous elements
//!   with one wide load at a group-aligned address (16 bytes of `f32`, 8 of
//!   `bf16`); the group writes into the stage rows with one whole-group
//!   store (the `OutIn` right layout transposes, so its stores stay
//!   scalar). `M` states no multiple: a tile wholly inside the matrix guards
//!   no step, and a literal `M` that is not a tile multiple — or a run-time
//!   one, which no predicate term checks — guards the left tile's rows, a
//!   group whose row is at or past `m` storing zeros instead of loading. A
//!   product whose read operands the target prints as wide loads (`f32`;
//!   `bf16` where the printer widens one) and whose workgroup divides both
//!   staged tiles' four-element groups admits the class (a wide load of any
//!   other element is refused, and a workgroup wider than the right tile's
//!   groups leaves half its lanes no step); everything else keeps the
//!   guarded scalar tile as the `Always` fallback.
//!
//! The Cranelift target (the CPU device) has no workgroup to share a tile
//! with, so it takes one of two classes instead:
//!
//! * **CPU row** ([`build_cpu_row`], a product of more than one row with a
//!   fixed column count and a right operand stored `[K, N]`): one lane owns
//!   one output row and walks K ascending, adding four columns of the right
//!   operand per step with one four-lane `Fma`. Same reduction order as the
//!   element class, so the same bits.
//! * **CPU element** ([`build_cpu_element`], everything else): one lane owns
//!   one output element and walks K ascending with one `Fma` per step.
//!
//! # The tile and the target's fragment table
//!
//! The tile body asks the target for its `f32` fragment at the program's tier
//! ([`radix_kir::Target::fragment`]):
//!
//! * with an entry, the geometry's subgroups stack along M. Each subgroup
//!   multiplies its share of the tile with `TileMma` over the native shape:
//!   Metal `8x8x8`, AMD MFMA `16x16x4` (`xf32` `16x16x8` from `relaxed`),
//!   NVIDIA `tf32` `16x8x8` (`relaxed` only);
//! * with none (NVIDIA at the default tier, WGSL, Cranelift), the body is a
//!   plain `Fma` tile, visibly in the IR: the geometry's `fma_lanes`, each
//!   holding a bounded block of accumulators, ascending over K. No tensor core
//!   is used. This is what a default-tier `f32` product is on NVIDIA, because
//!   tensor cores take `tf32`.
//!
//! [`tile_geometry`] picks the largest candidate that fits the target's
//! `shared_bytes`, `max_workgroup` and `subgroup_width`: `64 x 64 x 16` with
//! four subgroups on Metal, NVIDIA and AMD, and the smaller `32 x 32 x 16`
//! on WGSL's 16 KiB. The target's native fragment shape must divide the
//! subgroup share.
//!
//! # Staging
//!
//! One shared arena holds two ping-pong left buffers and two right buffers.
//! The body stages slice 0 behind one workgroup barrier — only when `K > 0`,
//! because zero is a tile multiple whose aligned class has no slice to stage
//! and whose wide loads would read an empty operand. Each slice then stages
//! slice `k + 1` into the other buffers *before* computing slice `k`, so the
//! global loads overlap the multiplies; one barrier per slice publishes the
//! prefetch and ends the reads it overwrites. The fragment epilogue reuses
//! the arena after the last barrier; there is no separate output staging
//! array.
//!
//! # Numbers
//!
//! Inputs are `f32`, `f16`, or `bf16` (narrow loads widen exactly); outputs are `f32` or `bf16`.
//! Index arithmetic is 32-bit within one operand matrix (as the bodies this
//! replaces); a batch and a matrix base are 64-bit. Width limits apply only at
//! the store. The grid is one workgroup per tile of every batch, laid out
//! linearly with the column tile fastest.
//!
//! # Split
//!
//! A product's tile classes state no split: they run on the first partition,
//! as every non-lane-local stage does. A one-row product over a
//! resident-transposed right operand is the direct GEMV
//! ([`crate::gemv::build`]), and that class splits whole workgroups over the
//! output columns. Each partition owns a row slab (axis 0) of the physical
//! `[N, K]` weight, whose rows are the output columns, and reads it through
//! the runtime's slab origin; every output element is still one full K-fold,
//! so its bits are one partition's.
//!
//! The split is restricted to `M = 1`. At a larger `M` the output columns a
//! unit owns are strided blocks of the `[M, N]` output (one block per row),
//! which the owned-write range model cannot state without a strided gather
//! that the sync audit would have to name. The tile classes therefore bind no
//! slab origin and keep `First { Recipe }`, every buffer whole, rather than
//! claiming an ownership they cannot write.

use crate::LowerError;
use crate::gemv::{CrossLaneFold, DEFAULT_CROSS_LANE_FOLD, GemvProduct, GemvSpec, ScaledGemv};
use crate::row_stats::{nonzero, size_expr};
use radix_kir::build::expr::{
    add, and, convert, div, eq, extract, fma, group_x, gt, index, le, lit_f32, lit_u32, lit_u64,
    load_wide, lt, mul, rem, select, sub, thread_x,
};
use radix_kir::build::{BufferRef, KernelBuilder, ProgramBuilder};
use radix_kir::ir::{CompareOp, StorePolicy};
use radix_kir::types::AccessWidth;
use radix_kir::{
    Access, AlignFact, ClassPredicate, Determinism, ElemType, Expr, FragId, FragShape,
    FragmentSpec, KernelTier, Launch, Param, Program, RoutineCall, RoutineOp, RoutineOpKind,
    ScalarType, Size, SpanReason, StageSpan, Target, TargetKind, Type,
};

/// Elements of padding per staged row, which spreads banks and keeps rows
/// 16-byte aligned.
pub const TILE_PAD: u32 = 4;
/// Columns of the one-row column body one workgroup owns.
pub const COLUMN_LANES: u32 = 32;
/// K slices of the one-row column body.
pub const COLUMN_SLICES: u32 = 4;
/// Lanes the rank-one outer update uses per workgroup.
const OUTER_UPDATE_LANES: u32 = 64;

/// The output tile one workgroup owns and how many lanes share it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileGeometry {
    /// Output rows of one tile.
    pub m: u32,
    /// Output columns of one tile.
    pub n: u32,
    /// K elements of one staged slice.
    pub k: u32,
    /// Subgroups stacked along M by the fragment body.
    pub subgroups: u32,
    /// Lanes of the plain `Fma` tile.
    pub fma_lanes: u32,
}

impl TileGeometry {
    /// Elements per staged left row.
    pub const fn a_pitch(self) -> u32 {
        self.k + TILE_PAD
    }

    /// Elements per staged right row.
    pub const fn b_pitch(self) -> u32 {
        self.n + TILE_PAD
    }

    /// Elements of one ping-pong left buffer.
    pub const fn a_len(self) -> u32 {
        self.m * self.a_pitch()
    }

    /// Elements of one ping-pong right buffer.
    pub const fn b_len(self) -> u32 {
        self.k * self.b_pitch()
    }

    /// Elements of the one arena: two left buffers then two right buffers.
    pub const fn arena_len(self) -> u32 {
        2 * (self.a_len() + self.b_len())
    }

    /// Bytes of the one arena.
    pub const fn shared_bytes(self) -> u64 {
        self.arena_len() as u64 * 4
    }

    /// The workgroup's lanes for `core`: stacked subgroups for fragments,
    /// the candidate's lane count for the plain `Fma` tile.
    pub fn lanes(self, core: TileCore, target: &Target) -> u32 {
        match core {
            TileCore::Fragment(_) => self.subgroups * target.subgroup_width,
            TileCore::Fma => self.fma_lanes,
        }
    }
}

/// Ordered tile candidates: (m, n, k, subgroups, fma lanes).
const TILE_CANDIDATES: [(u32, u32, u32, u32, u32); 3] = [
    (64, 64, 16, 4, 128),
    (32, 32, 16, 2, 64),
    (32, 16, 16, 2, 64),
];

/// How the right operand is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RightLayout {
    /// `[K, N]` row-major, the declared layout of a plain product.
    RowMajor,
    /// The physical `[N, K]` buffer of a resident transposed view, read
    /// out-major.
    OutIn,
    /// A static permutation of a dense source (possibly after a leading projection).
    Strided {
        stride_batch: u64,
        stride_k: u64,
        stride_n: u64,
        offset: u64,
    },
}

pub(crate) const STRIDED_ADDRESS_REFUSAL: &str =
    "a strided right operand whose address leaves the index domain";

impl RightLayout {
    fn batch_base(self, batch: Expr, k: Expr, n: Expr) -> Expr {
        let wide = |value| convert(value, ScalarType::U64);
        let stride = match self {
            Self::Strided { stride_batch, .. } => wide(lit_u32(stride_batch as u32)),
            Self::RowMajor | Self::OutIn => mul(wide(k), wide(n)),
        };
        mul(wide(batch), stride)
    }

    fn in_batch(self, kk: Expr, col: Expr, k: Expr, n: Expr) -> Expr {
        match self {
            Self::RowMajor => index(add(index_product(kk, n), col)),
            Self::OutIn => index(add(index_product(col, k), kk)),
            Self::Strided {
                stride_k,
                stride_n,
                offset,
                ..
            } => index(add(
                lit_u32(offset as u32),
                add(
                    index_product(kk, lit_u32(stride_k as u32)),
                    index_product(col, lit_u32(stride_n as u32)),
                ),
            )),
        }
    }
}

/// Block-scaled weight parameters for [`ProductSpec`], fused into the weight
/// load without a dequantized buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct ScaledProduct {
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

/// Everything a product program is built from.
#[derive(Debug, Clone, PartialEq)]
pub struct ProductSpec {
    pub name: String,
    /// The `[batch, M, K]` left buffer and its element type.
    pub left: (String, ScalarType),
    /// The right buffer (`[right_batch, K, N]`, or `[N, K]` for
    /// [`RightLayout::OutIn`]) and its element type.
    pub right: (String, ScalarType),
    /// The `[batch, M, N]` output buffer and its element type.
    pub output: (String, ScalarType),
    pub m: Size,
    pub k: Size,
    pub n: Size,
    /// Output batches: the product of the longer batch prefix.
    pub batch: Size,
    /// Physical left operand batches.
    pub left_batch: Size,
    /// Right batches: a divisor of `batch`; `batch / right_batch` left
    /// batches share one right batch (grouped-query sharing).
    pub right_batch: Size,
    pub layout: RightLayout,
    pub determinism: Determinism,
    /// The operand axes the host-routine ABI binds as `m`, `k` and `n`: the
    /// left buffer's last two axes and the right buffer's last (a run-time
    /// spec's own sizes are exactly those extents). `None` when the operand
    /// ranks are unknown or the family is not a row-major matrix product, so
    /// no routine class can state its contract.
    pub gemm_extents: Option<((String, u8), (String, u8), (String, u8))>,
    /// Optional block-scaled contraction parameters fused into tile/element loads.
    pub scaled: Option<ScaledProduct>,
}

/// The core a tile body multiplies with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileCore {
    /// Native fragments of this shape and precision.
    Fragment(FragShape),
    /// A plain `Fma` tile.
    Fma,
}

/// The core the target gives an `f32` product at `tier`: its fragment table's
/// entry, or a plain `Fma` tile when it has none.
///
/// # Errors
///
/// [`LowerError::Shape`] when the target's native shape does not divide the
/// `geometry`'s subgroup share.
pub fn tile_core(
    target: &Target,
    tier: KernelTier,
    geometry: &TileGeometry,
) -> Result<TileCore, LowerError> {
    match target.fragment(ScalarType::F32, tier) {
        None => Ok(TileCore::Fma),
        Some(entry) => {
            let FragShape { m, n, k } = entry.shape;
            let rows = geometry.m / geometry.subgroups;
            let divides = |extent: u32, by: u8| by != 0 && extent.is_multiple_of(u32::from(by));
            if divides(rows, m) && divides(geometry.n, n) && divides(geometry.k, k) {
                Ok(TileCore::Fragment(entry.shape))
            } else {
                Err(LowerError::Shape {
                    reason: "a fragment shape that does not tile the subgroup share",
                    class: crate::RefusalClass::Impossible,
                })
            }
        }
    }
}

/// The first tile geometry that fits `target` and divides by its workgroup,
/// with the core it multiplies with.
///
/// # Errors
///
/// [`LowerError::Shape`] when no candidate fits the target's shared memory,
/// workgroup or fragment table.
pub fn tile_geometry(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<(TileCore, TileGeometry, u32), LowerError> {
    // A fragment multiply accumulates in an order the target picks, which a
    // deterministic program cannot have: it takes the explicit `Fma` tile.
    let deterministic = spec.determinism == Determinism::Deterministic;
    // Narrow inputs that must fall back may not be routed through a reduced
    // f32 fragment in place of their exact mixed-input operation.
    let narrow_fallback = matches!(spec.left.1, ScalarType::Bf16 | ScalarType::F16)
        && spec.left.1 == spec.right.1
        && target
            .fragment(ScalarType::F32, tier)
            .is_some_and(|entry| entry.precision != radix_kir::fragment::FragPrecision::Exact);
    let mut tile_error = None;
    for (m, n, k, subgroups, fma_lanes) in TILE_CANDIDATES {
        let geometry = TileGeometry {
            m,
            n,
            k,
            subgroups,
            fma_lanes,
        };
        if geometry.shared_bytes() > target.shared_bytes {
            continue;
        }
        let core = if deterministic || narrow_fallback {
            TileCore::Fma
        } else {
            match tile_core(target, tier, &geometry) {
                Ok(core) => core,
                Err(error) => {
                    tile_error = Some(error);
                    continue;
                }
            }
        };
        let lanes = geometry.lanes(core, target);
        if lanes == 0
            || lanes > target.max_workgroup
            || !(m * k).is_multiple_of(lanes)
            || !(k * n).is_multiple_of(lanes)
        {
            continue;
        }
        if core == TileCore::Fma && fma_arrangement(&geometry, lanes).is_none() {
            continue;
        }
        return Ok((core, geometry, lanes));
    }
    Err(tile_error.unwrap_or(LowerError::Shape {
        reason: "a tile geometry the target cannot fit",
        class: crate::RefusalClass::Impossible,
    }))
}

/// The `Fma` tile's lane arrangement: (arrangement rows, row stride,
/// columns per lane, column stride).
fn fma_arrangement(geometry: &TileGeometry, lanes: u32) -> Option<(u32, u32, u32, u32)> {
    for columns in [8u32, 4, 2, 1] {
        if !geometry.n.is_multiple_of(columns) || !lanes.is_multiple_of(columns) {
            continue;
        }
        let rows = lanes / columns;
        if !geometry.m.is_multiple_of(rows) {
            continue;
        }
        return Some((rows, geometry.m / rows, geometry.n / columns, columns));
    }
    None
}

/// Which class programs a spec takes, in selection order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Classes {
    /// The one-row body only.
    OneRow,
    /// The one-row body when `m == 1`, then the tile.
    OneRowThenTile,
    /// The tile only.
    Tile,
}

fn classes_of(spec: &ProductSpec) -> Classes {
    match spec.m.literal().ok().flatten() {
        Some(1) => Classes::OneRow,
        // A run-time row may be one; the one-row body states that predicate.
        None => Classes::OneRowThenTile,
        _ => Classes::Tile,
    }
}

/// Whether `spec` is an unbatched matrix-vector product (`[M, K] * [K] -> [M]`)
/// whose direct GEMV body replaces both tiled and CPU product classes.
fn is_direct_gemv(spec: &ProductSpec) -> bool {
    spec.layout == RightLayout::RowMajor
        && spec.left.0 != spec.right.0
        && spec.n.literal().ok().flatten() == Some(1)
        && spec.batch.literal().ok().flatten() == Some(1)
        && spec.right_batch.literal().ok().flatten() == Some(1)
        && spec.m.literal().ok().flatten() != Some(1)
}

fn direct_gemv_classes(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Vec<Program>, LowerError> {
    crate::gemv::build_classes(
        &GemvSpec {
            name: format!("{}.gemv", spec.name),
            input: spec.right.clone(),
            width: spec.k.clone(),
            products: vec![GemvProduct {
                weight: spec.left.clone(),
                output: spec.output.clone(),
                rows: spec.m.clone(),
            }],
            cross_lane: if spec.determinism == Determinism::Deterministic {
                CrossLaneFold::Defined
            } else {
                DEFAULT_CROSS_LANE_FOLD
            },
            determinism: spec.determinism,
            scaled: spec.scaled.as_ref().map(|scaled| ScaledGemv {
                orientation: scaled.orientation,
                scales: scaled.scales.clone(),
                biases: scaled.biases.clone(),
                groups: scaled.groups,
                group_width: scaled.group_width,
            }),
        },
        target,
        tier,
    )
}

/// The class programs of `spec` for `target` at `tier`, in selection order;
/// the last is always selected.
///
/// # Errors
///
/// [`LowerError::Shape`] for a spec the bodies cannot express (an operand that
/// is not `f32` or `bf16`, a repeated buffer, an extent above 2^32 - 1).
pub fn build_classes(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Vec<Program>, LowerError> {
    check(spec)?;
    if spec.k.literal().ok().flatten() == Some(1) {
        return Ok(vec![build_outer_update(spec, target, tier)?]);
    }
    if is_direct_gemv(spec) {
        return direct_gemv_classes(spec, target, tier);
    }
    // A CPU lane owns either a row or an element, and has no workgroup to share
    // a tile of either with, so the CPU classes are the row body and the
    // element body.
    if target.kind == TargetKind::Cranelift {
        return cpu_classes(spec, target, tier);
    }
    let one_row = |spec: &ProductSpec| build_one_row(spec, target, tier);
    Ok(match classes_of(spec) {
        Classes::OneRow => vec![one_row(spec)?],
        Classes::OneRowThenTile => {
            let mut first = one_row(spec)?;
            first.selection = Some(ClassPredicate::Compare {
                lhs: spec.m.clone(),
                op: CompareOp::Eq,
                rhs: Size::lit(1),
            });
            let mut programs = vec![first];
            programs.extend(tile_classes(spec, target, tier)?);
            programs
        }
        Classes::Tile => tile_classes(spec, target, tier)?,
    })
}

pub mod matmul2d;

/// Build classes for a backend that prints the target's narrow fragments.
/// The generic builder remains usable by printers that do not implement them.
///
/// # Errors
/// As [`build_classes`].
pub fn build_mixed_classes(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Vec<Program>, LowerError> {
    check(spec)?;
    if let Some(programs) = matmul2d::try_build_classes(spec, target, tier)? {
        return Ok(programs);
    }
    if let Some(program) = exact_narrow_product(spec, target, tier)? {
        return Ok(vec![program]);
    }
    build_classes(spec, target, tier)
}

/// A whole-tile narrow product can read its operands directly into the native
/// mixed-input registers. Other shapes keep the existing guarded classes.
fn exact_narrow_product(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Option<Program>, LowerError> {
    if spec.scaled.is_some() {
        return Ok(None);
    }
    let shape = match (target.kind, spec.left.1, spec.right.1) {
        (TargetKind::Nvptx, ScalarType::Bf16, ScalarType::Bf16)
        | (TargetKind::Nvptx, ScalarType::F16, ScalarType::F16) => FragShape { m: 16, n: 8, k: 16 },
        (TargetKind::Metal, ScalarType::F16, ScalarType::F16) => FragShape { m: 8, n: 8, k: 8 },
        _ => return Ok(None),
    };
    let (fm, fn_, fk) = (u64::from(shape.m), u64::from(shape.n), u64::from(shape.k));
    let literal = |size: &Size| size.literal().ok().flatten();
    let (Some(m), Some(k), Some(n)) = (literal(&spec.m), literal(&spec.k), literal(&spec.n)) else {
        return Ok(None);
    };
    if spec.determinism == Determinism::Deterministic
        || spec.output.1 != ScalarType::F32
        || literal(&spec.batch) != Some(1)
        || literal(&spec.right_batch) != Some(1)
        || !matches!(spec.layout, RightLayout::RowMajor | RightLayout::OutIn)
        || m == 0
        || n == 0
        || k == 0
        || m % fm != 0
        || n % fn_ != 0
        || k % fk != 0
        || (m / fm)
            .checked_mul(n / fn_)
            .is_none_or(|grid| grid > target.max_grid[0])
        || [m, n, k].into_iter().any(|x| x > u64::from(u32::MAX))
        || [m.checked_mul(k), k.checked_mul(n), m.checked_mul(n)]
            .into_iter()
            .any(|x| !x.is_some_and(|v| v <= u64::from(u32::MAX)))
        || !target.fragments.iter().any(|entry| {
            entry.elem == spec.left.1
                && entry.acc == ScalarType::F32
                && entry.shape == shape
                && entry.precision == radix_kir::fragment::FragPrecision::Exact
                && entry.tier <= tier
        })
        || target.subgroup_width != 32
        || target.max_workgroup < 32
    {
        return Ok(None);
    }
    let (m, k, n) = (m as u32, k as u32, n as u32);
    let mut kernel = KernelBuilder::new(&format!("{}.narrow_mma", spec.name));
    let (left, right) = read_buffers(&mut kernel, spec);
    let output = kernel.buffer(&spec.output.0, ScalarType::F32, Access::Write);
    let tile = group_x();
    let row = kernel.bind(mul(
        div(tile.clone(), lit_u32(n / u32::from(shape.n))),
        lit_u32(u32::from(shape.m)),
    ));
    let col = kernel.bind(mul(
        rem(tile, lit_u32(n / u32::from(shape.n))),
        lit_u32(u32::from(shape.n)),
    ));
    let frag = FragmentSpec {
        elem: spec.left.1,
        shape,
    };
    let acc = kernel.frag_fill(frag, lit_f32(0.0));
    kernel.for_range(lit_u32(0), lit_u32(k), Size::lit(fk), |kb, kk| {
        let a = kb.frag_load(
            frag,
            left.at(index(add(mul(row.clone(), lit_u32(k)), kk.clone()))),
            lit_u32(k),
            false,
        );
        let (offset, pitch, transpose) = if spec.layout == RightLayout::OutIn {
            (add(mul(col.clone(), lit_u32(k)), kk), k, true)
        } else {
            (add(mul(kk, lit_u32(n)), col.clone()), n, false)
        };
        let b = kb.frag_load(frag, right.at(index(offset)), lit_u32(pitch), transpose);
        kb.tile_mma(frag, a, b, acc);
    });
    kernel.frag_store(
        acc,
        output.at(index(add(mul(row, lit_u32(n)), col))),
        lit_u32(n),
    );
    let mut program = ProgramBuilder::new(&spec.name, target, tier);
    program.determinism(spec.determinism);
    program.stage(
        kernel.finish(),
        Launch::linear(
            Size::lit(32),
            Size::lit(u64::from(m) / fm * (u64::from(n) / fn_)),
        ),
    );
    program.span(StageSpan::First {
        reason: SpanReason::Recipe,
    });
    Ok(Some(program.build()))
}

/// The tile classes of `spec` for `target` at `tier`, in selection order; the
/// last is always selected.
///
/// The aligned class leads when the build admits it and no literal extent
/// refuses it: its predicate covers only `K` and `N`, so a literal one of
/// those must divide its tile (else the class would be dead) and a run-time
/// one states a round-down comparison the dispatcher checks at launch. `M`
/// is no term: a literal `M` that is not a tile multiple keeps the aligned
/// class, whose staging guards the left tile's rows. Everything else keeps
/// the guarded scalar tile alone.
fn tile_classes(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Vec<Program>, LowerError> {
    let (_, geometry, lanes) = tile_geometry(spec, target, tier)?;
    let literal_divides = |size: &Size, tile: u32| {
        size.literal()
            .ok()
            .flatten()
            .map(|value| value.is_multiple_of(u64::from(tile)))
    };
    let (m, k, n) = (
        literal_divides(&spec.m, geometry.m),
        literal_divides(&spec.k, geometry.k),
        literal_divides(&spec.n, geometry.n),
    );
    let wide = wide_staging_admits(spec, lanes, target, &geometry);
    if wide && k == Some(true) && n == Some(true) {
        // `K` and `N` are literal tile multiples: the aligned class is the
        // only one, so it needs no predicate — its predicate has no `M`
        // term. A literal `M` that is a tile multiple keeps every tile
        // wholly inside the matrix; any other literal `M` keeps the class
        // with its left rows guarded.
        return Ok(vec![if m == Some(true) {
            build_tile_wide(spec, target, tier)?
        } else {
            build_tile_wide_rows(spec, target, tier)?
        }]);
    }
    let scalar = build_tile(spec, target, tier)?;
    if !wide || k == Some(false) || n == Some(false) {
        return Ok(vec![scalar]);
    }
    // A run-time extent selects the class when it is a tile multiple:
    // `round_down(extent, tile) == extent`. `M` is no term: any run-time
    // row count keeps the class, whose staging guards the left rows.
    let divides = |extent: &Size, tile: u32| ClassPredicate::Compare {
        lhs: Size::RoundDown {
            value: Box::new(extent.clone()),
            multiple: Box::new(Size::lit(u64::from(tile))),
        },
        op: CompareOp::Eq,
        rhs: extent.clone(),
    };
    let mut aligned = build_tile_wide_rows(spec, target, tier)?;
    aligned.selection = Some(ClassPredicate::All(vec![
        divides(&spec.k, geometry.k),
        divides(&spec.n, geometry.n),
    ]));
    Ok(vec![aligned, scalar])
}

/// Whether the target's printer widens a wide `f16` or `bf16` load: MSL
/// prints one `packed_halfN` or `packed_bfloatN` read and the CPU printer
/// loads lane by lane, while the LLVM, PTX and WGSL printers refuse the
/// construct by name.
pub(crate) fn prints_wide_half(target: &Target) -> bool {
    matches!(target.kind, TargetKind::Metal | TargetKind::Cranelift)
}

/// Whether the tile staging may take the aligned class: both read operands
/// are elements the target prints as a wide load — `f32` everywhere, `f16` or
/// `bf16` where the printer widens one ([`prints_wide_half`]) — and the workgroup
/// divides both staged tiles' four-element groups, so every lane has whole
/// groups and none idles.
fn wide_staging_admits(
    spec: &ProductSpec,
    lanes: u32,
    target: &Target,
    geometry: &TileGeometry,
) -> bool {
    if spec.scaled.is_some() {
        return false;
    }
    let wide_elem = |elem: ScalarType| match elem {
        ScalarType::F32 => true,
        ScalarType::F16 | ScalarType::Bf16 => prints_wide_half(target),
        _ => false,
    };
    !matches!(spec.layout, RightLayout::Strided { .. })
        && wide_elem(spec.left.1)
        && wide_elem(spec.right.1)
        && (geometry.m * geometry.k / 4).is_multiple_of(lanes)
        && (geometry.k * geometry.n / 4).is_multiple_of(lanes)
}

/// The alignment fact of one whole four-element group of `elem`: 16 bytes of
/// a 4-byte element, 8 bytes of a 2-byte one. The staging's element offsets
/// are multiples of four (the predicate proves the extents tile multiples),
/// and the runtime binds every buffer 16-byte aligned, so the fact holds.
pub(crate) fn group_align(elem: ScalarType) -> AlignFact {
    match elem.size_bytes() {
        2 => AlignFact::Bytes(8),
        _ => AlignFact::Bytes(16),
    }
}

/// The alignment fact of one whole-group store into the shared arena.
///
/// The arena holds `f32`, and every offset the wide staging writes is a
/// multiple of four elements: `c` steps by four, `a_pitch` is `k + TILE_PAD`
/// and `b_pitch` is `n + TILE_PAD`, so each pitch is a multiple of four when
/// its `k` or `n` is, which also makes the ping-pong buffer offsets
/// (`a_len`, `2 * a_len`, `b_len`) whole groups. The base is the shared array
/// declaration, which the printers that act on a store's alignment fact
/// declare aligned to the widest vector access; the printers that do not act
/// on it write packed vectors that need element alignment only. A geometry
/// that proves only some of that states element alignment.
fn arena_store_align(geometry: &TileGeometry) -> AlignFact {
    let groups = geometry.a_pitch() % 4 == 0 && geometry.b_pitch() % 4 == 0;
    if groups {
        AlignFact::Bytes(16)
    } else {
        AlignFact::Element
    }
}

fn check(spec: &ProductSpec) -> Result<(), LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Impossible,
    };
    let supported =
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
        use radix_types::scaled_contraction::ScaledOrientation;
        if scaled.groups == 0 {
            return Err(shape("a scaled product with zero groups"));
        }
        if !supported(scaled.scales.1)
            || scaled
                .biases
                .as_ref()
                .is_some_and(|b| b.1 != scaled.scales.1)
        {
            return Err(shape(
                "a scaled product scale or bias with unsupported type",
            ));
        }
        let (weight_elem, peer_elem) = match scaled.orientation {
            ScaledOrientation::Left | ScaledOrientation::TransposedLeft => {
                (spec.left.1, spec.right.1)
            }
            ScaledOrientation::TransposedRight | ScaledOrientation::UntransposedRight => {
                (spec.right.1, spec.left.1)
            }
        };
        if !supported_scaled_weight(weight_elem)
            || !supported(peer_elem)
            || !matches!(spec.output.1, ScalarType::F32 | ScalarType::Bf16)
        {
            return Err(shape("a scaled product operand with unsupported type"));
        }
        let mut names = std::collections::BTreeSet::new();
        names.insert(spec.left.0.as_str());
        names.insert(spec.right.0.as_str());
        if !names.insert(spec.output.0.as_str())
            || !names.insert(scaled.scales.0.as_str())
            || scaled
                .biases
                .as_ref()
                .is_some_and(|b| !names.insert(b.0.as_str()))
        {
            return Err(shape("a scaled product whose operands share a buffer"));
        }
    } else if !supported(spec.left.1)
        || !supported(spec.right.1)
        || !matches!(
            spec.output.1,
            ScalarType::F32 | ScalarType::F16 | ScalarType::Bf16
        )
    {
        return Err(shape("a product operand that is not f32, f16 or bf16"));
    }
    if spec.left.0 == spec.right.0 && spec.left.1 != spec.right.1 {
        return Err(shape(
            "shared product operands with different element types",
        ));
    }
    if spec.left.0 == spec.output.0 || spec.right.0 == spec.output.0 {
        return Err(shape("a product whose operands share a buffer"));
    }
    // Each physical batch count must divide the output batch count.
    let literal = |size: &Size| size.literal().ok().flatten();
    let (batch, right_batch) = (literal(&spec.batch), literal(&spec.right_batch));
    if let RightLayout::Strided {
        stride_batch,
        stride_k,
        stride_n,
        offset,
    } = spec.layout
    {
        let refuses = || LowerError::NotYet {
            recipe: STRIDED_ADDRESS_REFUSAL,
        };
        let limit = u64::from(u32::MAX);
        if [stride_batch, stride_k, stride_n, offset]
            .into_iter()
            .any(|v| v > limit)
        {
            return Err(refuses());
        }
        let (Some(m), Some(k), Some(n), Some(_), Some(_)) = (
            literal(&spec.m),
            literal(&spec.k),
            literal(&spec.n),
            batch,
            right_batch,
        ) else {
            return Err(refuses());
        };
        // No in-batch walk is reachable when an extent is empty. The batch
        // base is separate and remains wide, even for a nonempty walk.
        if m != 0 && k != 0 && n != 0 {
            let last = (k - 1)
                .checked_mul(stride_k)
                .and_then(|row| row.checked_add((n - 1).checked_mul(stride_n)?))
                .and_then(|within| within.checked_add(offset));
            if !last.is_some_and(|last| last <= limit) {
                return Err(refuses());
            }
        }
    }
    let left_batch = literal(&spec.left_batch);
    if left_batch == Some(0) {
        return Err(shape("a product with no left batch"));
    }
    if let (Some(batch), Some(left_batch)) = (batch, left_batch)
        && (left_batch > batch || !batch.is_multiple_of(left_batch))
    {
        return Err(shape("a product with incompatible left batches"));
    }
    if right_batch == Some(0) {
        return Err(shape("a product with no right batch"));
    }
    if let (Some(batch), Some(right_batch)) = (batch, right_batch) {
        if right_batch > batch {
            return Err(shape("a product with more right batches than left batches"));
        }
        if !batch.is_multiple_of(right_batch) {
            return Err(shape("a product with incompatible right batches"));
        }
    }
    Ok(())
}

/// Bound scale/bias buffers and group width for a scaled product.
#[derive(Clone)]
struct ScaledBuffers {
    orientation: radix_types::scaled_contraction::ScaledOrientation,
    weight_elem: ScalarType,
    scales: BufferRef,
    biases: Option<BufferRef>,
    groups: u64,
    group_width: Expr,
}

impl ScaledBuffers {
    fn new(
        kernel: &mut KernelBuilder,
        spec: &ProductSpec,
        m: &Expr,
        k: &Expr,
        n: &Expr,
    ) -> Result<Option<Self>, LowerError> {
        use radix_types::scaled_contraction::ScaledOrientation;
        let Some(scaled) = &spec.scaled else {
            return Ok(None);
        };
        let weight_elem = match scaled.orientation {
            ScaledOrientation::Left | ScaledOrientation::TransposedLeft => spec.left.1,
            ScaledOrientation::TransposedRight | ScaledOrientation::UntransposedRight => {
                spec.right.1
            }
        };
        let scales = kernel.buffer(&scaled.scales.0, scaled.scales.1, Access::Read);
        let biases = scaled
            .biases
            .as_ref()
            .map(|b| kernel.buffer(&b.0, b.1, Access::Read));
        let gw = match scaled.group_width {
            Some(w) => lit_u32(u32::try_from(w).unwrap_or(u32::MAX)),
            None => {
                let physical_k = match scaled.orientation {
                    ScaledOrientation::Left | ScaledOrientation::TransposedRight => k.clone(),
                    ScaledOrientation::TransposedLeft => m.clone(),
                    ScaledOrientation::UntransposedRight => n.clone(),
                };
                div(
                    physical_k,
                    lit_u32(u32::try_from(scaled.groups).unwrap_or(u32::MAX)),
                )
            }
        };
        let group_width = kernel.bind(gw);
        Ok(Some(Self {
            orientation: scaled.orientation,
            weight_elem,
            scales,
            biases,
            groups: scaled.groups,
            group_width,
        }))
    }

    fn dequant(&self, raw_w: Expr, n_phys: Expr, k_phys: Expr) -> Expr {
        let w_f32 = if matches!(
            self.weight_elem,
            ScalarType::F32 | ScalarType::F16 | ScalarType::Bf16
        ) {
            raw_w
        } else {
            convert(raw_w, ScalarType::F32)
        };
        let g = div(k_phys, self.group_width.clone());
        let s_addr = add(
            mul(convert(n_phys, ScalarType::U64), lit_u64(self.groups)),
            convert(g, ScalarType::U64),
        );
        let scaled = mul(w_f32, self.scales.load(s_addr.clone()));
        match &self.biases {
            Some(biases) => add(scaled, biases.load(s_addr)),
            None => scaled,
        }
    }

    fn load_left(
        &self,
        left: &BufferRef,
        a_base: &Expr,
        row: Expr,
        kk: Expr,
        m: Expr,
        k: Expr,
    ) -> Expr {
        use radix_types::scaled_contraction::ScaledOrientation;
        match self.orientation {
            ScaledOrientation::Left => {
                let raw_w = left.load(at(
                    a_base,
                    index(add(index_product(row.clone(), k), kk.clone())),
                ));
                self.dequant(raw_w, row, kk)
            }
            ScaledOrientation::TransposedLeft => {
                let raw_w = left.load(at(
                    a_base,
                    index(add(index_product(kk.clone(), m), row.clone())),
                ));
                self.dequant(raw_w, kk, row)
            }
            ScaledOrientation::TransposedRight | ScaledOrientation::UntransposedRight => {
                left.load(at(a_base, index(add(index_product(row, k), kk))))
            }
        }
    }

    fn load_right(
        &self,
        right: &BufferRef,
        b_base: &Expr,
        layout: RightLayout,
        kk: Expr,
        col: Expr,
        k: Expr,
        n: Expr,
    ) -> Expr {
        use radix_types::scaled_contraction::ScaledOrientation;
        let source = layout.in_batch(kk.clone(), col.clone(), k, n);
        let raw_b = right.load(at(b_base, source));
        match self.orientation {
            ScaledOrientation::TransposedRight => self.dequant(raw_b, col, kk),
            ScaledOrientation::UntransposedRight => self.dequant(raw_b, kk, col),
            ScaledOrientation::Left | ScaledOrientation::TransposedLeft => raw_b,
        }
    }
}

/// Bind each physical read resource exactly once. The logical right layout is
/// carried by the product spec and indexing, not by a second buffer parameter.
fn read_buffers(kernel: &mut KernelBuilder, spec: &ProductSpec) -> (BufferRef, BufferRef) {
    let left = kernel.buffer(&spec.left.0, spec.left.1, Access::Read);
    let right = if spec.left.0 == spec.right.0 {
        left.clone()
    } else {
        kernel.buffer(&spec.right.0, spec.right.1, Access::Read)
    };
    (left, right)
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------

/// The longest column count a row-lane CPU product accumulates, in `f32`
/// elements. The accumulator is the printer's per-lane private array, which is
/// a stack frame slot: 8 192 columns is 32 KiB per lane. Provisional, and set
/// by measurement; a wider product keeps the element class.
pub const CPU_ROW_MAX_COLUMNS: u64 = 8_192;

/// The column count of the row-lane CPU class for `spec`, when it takes one: a
/// right operand stored `[K, N]` (the walk reads four contiguous columns), a
/// column count fixed at build time (the accumulator's length), and at least
/// one column. A resident transposed right operand or a run-time width has no
/// four-column walk, and keeps the element class.
fn cpu_row_columns(spec: &ProductSpec) -> Option<u64> {
    if spec.scaled.is_some() || spec.layout != RightLayout::RowMajor {
        return None;
    }
    let n = spec.n.literal().ok().flatten()?;
    (1..=CPU_ROW_MAX_COLUMNS).contains(&n).then_some(n)
}

/// The CPU class list of `spec`: the row-lane body when the shape takes it,
/// otherwise the element body. A product whose row count is one keeps the
/// element body (a row lane would be one lane); a run-time row count states
/// that predicate, as the GPU classes do.
fn cpu_classes(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Vec<Program>, LowerError> {
    let mut classes = match (cpu_row_columns(spec), spec.m.literal().ok().flatten()) {
        (None, _) | (_, Some(1)) => vec![build_cpu_element(spec, target, tier)?],
        (Some(_), Some(_)) => vec![build_cpu_row(spec, target, tier)?],
        (Some(_), None) => {
            let mut one_row = build_cpu_element(spec, target, tier)?;
            one_row.selection = Some(ClassPredicate::Compare {
                lhs: spec.m.clone(),
                op: CompareOp::Eq,
                rhs: Size::lit(1),
            });
            vec![one_row, build_cpu_row(spec, target, tier)?]
        }
    };

    prepend_cpu_routine(spec, target, tier, &mut classes);
    Ok(classes)
}

fn prepend_cpu_routine(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
    classes: &mut Vec<Program>,
) {
    if spec.scaled.is_some() {
        return;
    }
    if let Some(routine) = target.routine(RoutineOpKind::Gemm, ScalarType::F32)
        && spec.left.1 == ScalarType::F32
        && spec.right.1 == ScalarType::F32
        && spec.output.1 == ScalarType::F32
        && spec.layout == RightLayout::RowMajor
        && spec.left.0 != spec.right.0
        && spec.determinism == Determinism::Bounded
        && let Some(extents) = &spec.gemm_extents
        && classes.iter().all(|class| {
            class.stages.iter().all(|stage| {
                stage
                    .kernel()
                    .is_some_and(|kernel| !kernel.faults() && !kernel.reports_site())
            })
        })
        && !routine_predicate_is_literally_false(spec, routine.min_work)
    {
        classes.insert(
            0,
            build_cpu_routine(spec, target, tier, routine.min_work, extents.clone()),
        );
    }
}

/// A literal extent that disproves any routine guard makes the class dead,
/// so do not put it in the record list.
fn routine_predicate_is_literally_false(spec: &ProductSpec, min_work: u64) -> bool {
    let literal = |size: &Size| size.literal().ok().flatten();
    if literal(&spec.batch).is_some_and(|value| value != 1)
        || literal(&spec.right_batch).is_some_and(|value| value != 1)
        || [(&spec.m), (&spec.k), (&spec.n)]
            .into_iter()
            .any(|size| literal(size).is_some_and(|value| value > i32::MAX as u64))
    {
        return true;
    }
    if let (Some(m), Some(k), Some(n)) = (literal(&spec.m), literal(&spec.k), literal(&spec.n)) {
        return m
            .checked_mul(k)
            .and_then(|work| work.checked_mul(n))
            .is_some_and(|work| work < min_work);
    }
    false
}

/// The host-routine class is always first; the existing KIR class list stays
/// intact as its guarded fallback.
fn build_cpu_routine(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
    min_work: u64,
    ((m_buffer, m_axis), (k_buffer, k_axis), (n_buffer, n_axis)): (
        (String, u8),
        (String, u8),
        (String, u8),
    ),
) -> Program {
    let name = format!("{}.routine_gemm", spec.name);
    let (m, k, n) = (
        Size::extent(&m_buffer, m_axis),
        Size::extent(&k_buffer, k_axis),
        Size::extent(&n_buffer, n_axis),
    );
    let mut params = vec![
        Param::buffer(
            &spec.left.0,
            ElemType::Value(Type::Scalar(ScalarType::F32)),
            Access::Read,
        ),
        Param::buffer(
            &spec.right.0,
            ElemType::Value(Type::Scalar(ScalarType::F32)),
            Access::Read,
        ),
        Param::buffer(
            &spec.output.0,
            ElemType::Value(Type::Scalar(ScalarType::F32)),
            Access::Write,
        ),
        Param::extent(&m_buffer, m_axis),
        Param::extent(&k_buffer, k_axis),
        Param::extent(&n_buffer, n_axis),
    ];
    for size in [
        &spec.m,
        &spec.k,
        &spec.n,
        &spec.batch,
        &spec.left_batch,
        &spec.right_batch,
    ] {
        for (buffer, axis) in size.extents() {
            let param = Param::extent(buffer, axis);
            if !params.contains(&param) {
                params.push(param);
            }
        }
    }
    // Compare the work without multiplying extents: even three valid i32
    // dimensions can overflow u64 before the fallback is selected.
    let mut predicates = vec![
        ClassPredicate::Compare {
            lhs: spec.batch.clone(),
            op: CompareOp::Eq,
            rhs: Size::lit(1),
        },
        ClassPredicate::Compare {
            lhs: spec.right_batch.clone(),
            op: CompareOp::Eq,
            rhs: Size::lit(1),
        },
    ];
    predicates.extend([&spec.m, &spec.k, &spec.n].into_iter().map(|size| {
        ClassPredicate::Compare {
            lhs: size.clone(),
            op: CompareOp::Le,
            rhs: Size::lit(i32::MAX as u64),
        }
    }));
    if min_work != 0 {
        for size in [&spec.m, &spec.k] {
            predicates.push(ClassPredicate::Compare {
                lhs: size.clone(),
                op: CompareOp::Gt,
                rhs: Size::lit(0),
            });
        }
        predicates.push(ClassPredicate::Compare {
            lhs: spec.n.clone(),
            op: CompareOp::Ge,
            rhs: Size::DivCeil(
                Box::new(Size::DivCeil(
                    Box::new(Size::lit(min_work)),
                    Box::new(spec.m.clone()),
                )),
                Box::new(spec.k.clone()),
            ),
        });
    }
    let mut program = ProgramBuilder::new(&name, target, tier);
    program
        .determinism(spec.determinism)
        .select(ClassPredicate::All(predicates));
    program.routine(
        RoutineCall {
            name,
            params,
            op: RoutineOp::Gemm {
                left: spec.left.0.clone(),
                right: spec.right.0.clone(),
                out: spec.output.0.clone(),
                m,
                k,
                n,
            },
        },
        Launch::linear(Size::lit(1), Size::lit(1)),
    );
    program.span(StageSpan::First {
        reason: SpanReason::Recipe,
    });
    program.build()
}

/// The CPU row class: one lane owns one output row and walks `k` ascending,
/// adding a whole row of the right operand four columns at a time. Each group
/// loads four columns of `b` with one `W4` load, loads their four accumulators
/// from the lane's private array, fuses `a[i, k]` across the four with one
/// four-lane `Fma`, and stores the four back with one `W4` store; a column tail
/// below the last whole group walks one column at a time with the same `Fma`.
///
/// The reduction order is the element class's: every element accumulates
/// ascending in `k`, one `Fma` per step, from its zero.
/// The bits are therefore the element class's, and a four-wide `Fma` is its
/// four scalar ones lane for lane; the oracle broadcasts the scalar
/// multiplicand across those lanes for the same reason. The grid is one lane
/// per row of every batch.
///
/// # Errors
///
/// [`LowerError::Shape`] for a spec the body cannot express; the class list
/// admits exactly the specs with a fixed column count of at most
/// [`CPU_ROW_MAX_COLUMNS`].
#[allow(clippy::too_many_lines, reason = "one body per class, written once")]
pub fn build_cpu_row(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    check(spec)?;
    let columns = cpu_row_columns(spec).ok_or(LowerError::Shape {
        reason: "a row-lane CPU product with no fixed column count in range",
        class: crate::RefusalClass::Impossible,
    })?;
    let name = format!("{}.cpu_row", spec.name);
    let mut kernel = KernelBuilder::new(&name);
    let (left, right) = read_buffers(&mut kernel, spec);
    let output = kernel.buffer(&spec.output.0, spec.output.1, Access::Write);
    // The row's accumulators, zeroed below before the walk adds to them.
    let acc = kernel.private("acc", ScalarType::F32, Size::lit(columns));
    let bound = |kernel: &mut KernelBuilder, size: &Size| -> Result<Expr, LowerError> {
        let value = size_expr(kernel, size)?;
        Ok(kernel.bind(value))
    };
    let m = bound(&mut kernel, &spec.m)?;
    let k = bound(&mut kernel, &spec.k)?;
    let n = bound(&mut kernel, &spec.n)?;
    let right_batch = bound(&mut kernel, &spec.right_batch)?;
    let batch = bound(&mut kernel, &spec.batch)?;
    let left_batch = bound(&mut kernel, &spec.left_batch)?;
    let left_share = kernel.bind(div(batch.clone(), nonzero(left_batch)));
    let share = kernel.bind(div(batch, nonzero(right_batch)));

    // The row this lane owns: batch, then row.
    let element = kernel.bind(group_x());
    let b = kernel.bind(div(element.clone(), nonzero(m.clone())));
    let row = kernel.bind(index(sub(element, index_product(b.clone(), m.clone()))));
    let u64_of = |value: &Expr| convert(value.clone(), ScalarType::U64);
    let right_b = kernel.bind(div(b.clone(), nonzero(share)));
    let left_b = kernel.bind(div(b.clone(), nonzero(left_share)));
    let a_base = kernel.bind(mul(u64_of(&left_b), mul(u64_of(&m), u64_of(&k))));
    let b_base = kernel.bind(mul(u64_of(&right_b), mul(u64_of(&k), u64_of(&n))));
    let o_base = kernel.bind(mul(u64_of(&b), mul(u64_of(&m), u64_of(&n))));
    let a_row = kernel.bind(index_product(row.clone(), k.clone()));
    let o_row = kernel.bind(index_product(row, n.clone()));
    // The whole four-column groups of the row, and the first column after them.
    let blocks = kernel.bind(div(n.clone(), lit_u32(4)));
    let tail = kernel.bind(mul(blocks.clone(), lit_u32(4)));

    // The row starts at zero, so the first `k` adds to nothing.
    {
        let acc = acc.clone();
        kernel.for_range(lit_u32(0), n.clone(), Size::lit(1), |kb, j| {
            kb.store(acc.at(j), lit_f32(0.0));
        });
    }

    {
        let (left, right, acc) = (left.clone(), right.clone(), acc.clone());
        let (a_base, a_row) = (a_base.clone(), a_row.clone());
        let (b_base, n) = (b_base.clone(), n.clone());
        kernel.for_range(lit_u32(0), k.clone(), Size::lit(1), |kb, kk| {
            let a = kb.bind(left.load(at(&a_base, index(add(a_row.clone(), kk.clone())))));
            // This `k`'s row of the right operand, within its batch.
            let b_row = kb.bind(index_product(kk, n.clone()));
            {
                let (right, acc) = (right.clone(), acc.clone());
                let b_row = b_row.clone();
                let a = a.clone();
                kb.for_range(lit_u32(0), blocks.clone(), Size::lit(1), |kb, group| {
                    let column = index(mul(group, lit_u32(4)));
                    let source = at(&b_base, index(add(b_row.clone(), column.clone())));
                    let products = load_wide(right.at(source), AccessWidth::W4, AlignFact::Element);
                    let total =
                        load_wide(acc.at(column.clone()), AccessWidth::W4, AlignFact::Element);
                    kb.store_with(
                        acc.at(column),
                        fma(a.clone(), products, total),
                        AccessWidth::W4,
                        StorePolicy::Plain,
                    );
                });
            }
            {
                let (right, acc) = (right.clone(), acc.clone());
                let (a, b_row) = (a.clone(), b_row.clone());
                kb.for_range(tail.clone(), n.clone(), Size::lit(1), |kb, j| {
                    let products = right.load(at(&b_base, index(add(b_row.clone(), j.clone()))));
                    let total = acc.load(j.clone());
                    kb.store(acc.at(j), fma(a.clone(), products, total));
                });
            }
        });
    }

    // The finished row: four accumulators to four output columns at a time.
    {
        let (output, acc) = (output.clone(), acc.clone());
        kernel.for_range(lit_u32(0), blocks.clone(), Size::lit(1), |kb, group| {
            let column = index(mul(group, lit_u32(4)));
            let total = load_wide(acc.at(column.clone()), AccessWidth::W4, AlignFact::Element);
            let place = output.at(at(&o_base, index(add(o_row.clone(), column))));
            kb.store_with(place, total, AccessWidth::W4, StorePolicy::Plain);
        });
        kernel.for_range(tail.clone(), n, Size::lit(1), |kb, j| {
            let place = output.at(at(&o_base, index(add(o_row.clone(), j.clone()))));
            kb.store(place, acc.load(j));
        });
    }

    let mut program = ProgramBuilder::new(&name, target, tier);
    program.determinism(spec.determinism);
    program.stage(
        kernel.finish(),
        Launch::linear(
            Size::lit(1),
            Size::Mul(Box::new(spec.batch.clone()), Box::new(spec.m.clone())),
        ),
    );
    program.span(StageSpan::First {
        reason: SpanReason::Recipe,
    });
    Ok(program.build())
}

/// The CPU element class: one lane owns one output element and walks K ascending with one
/// `Fma` per step from zero, the order of the plain `Fma` tile's accumulators, so a
/// product's bits are the bits that tile gives. A lane is a workgroup of one, so lanes run in
/// parallel across the cores and share nothing: no staging, no barrier. The grid is one lane
/// per element of every batch, batch slowest and column fastest.
///
/// This is the class of a product the four-column walk cannot take (a run-time
/// width, a resident transposed right operand, more columns than
/// [`CPU_ROW_MAX_COLUMNS`]) and of a one-row product, and it is the reference
/// the row class's bits are held to ([`build_cpu_row`]).
///
/// # Errors
///
/// As [`build_classes`].
pub fn build_cpu_element(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    check(spec)?;
    let name = format!("{}.cpu", spec.name);
    let mut kernel = KernelBuilder::new(&name);
    let (left, right) = read_buffers(&mut kernel, spec);
    let output = kernel.buffer(&spec.output.0, spec.output.1, Access::Write);
    let bound = |kernel: &mut KernelBuilder, size: &Size| -> Result<Expr, LowerError> {
        let value = size_expr(kernel, size)?;
        Ok(kernel.bind(value))
    };
    let m = bound(&mut kernel, &spec.m)?;
    let k = bound(&mut kernel, &spec.k)?;
    let n = bound(&mut kernel, &spec.n)?;
    let scaled_bufs = ScaledBuffers::new(&mut kernel, spec, &m, &k, &n)?;
    let right_batch = bound(&mut kernel, &spec.right_batch)?;
    let batch = bound(&mut kernel, &spec.batch)?;
    let left_batch = bound(&mut kernel, &spec.left_batch)?;
    let left_share = kernel.bind(div(batch.clone(), nonzero(left_batch)));
    let share = kernel.bind(div(batch, nonzero(right_batch)));

    // The element this lane owns: batch, then row, then column.
    let element = kernel.bind(group_x());
    let per_batch = kernel.bind(index_product(m.clone(), n.clone()));
    let b = kernel.bind(div(element.clone(), nonzero(per_batch.clone())));
    let within = kernel.bind(index(sub(element, index_product(b.clone(), per_batch))));
    let row = kernel.bind(div(within.clone(), nonzero(n.clone())));
    let col = kernel.bind(index(sub(within, index_product(row.clone(), n.clone()))));
    let u64_of = |value: &Expr| convert(value.clone(), ScalarType::U64);
    let right_b = kernel.bind(div(b.clone(), nonzero(share)));
    let left_b = kernel.bind(div(b.clone(), nonzero(left_share)));
    let a_base = kernel.bind(mul(u64_of(&left_b), mul(u64_of(&m), u64_of(&k))));
    let b_base = kernel.bind(spec.layout.batch_base(right_b, k.clone(), n.clone()));
    let o_base = kernel.bind(mul(u64_of(&b), mul(u64_of(&m), u64_of(&n))));

    let total = kernel.var(ScalarType::F32, lit_f32(0.0));
    {
        let (left, right) = (left.clone(), right.clone());
        let (row, col, m, k, n) = (row.clone(), col.clone(), m.clone(), k.clone(), n.clone());
        let layout = spec.layout;
        let scaled_bufs = scaled_bufs.clone();
        kernel.for_range(lit_u32(0), k.clone(), Size::lit(1), |kb, kk| {
            let (a, b) = if let Some(scaled) = &scaled_bufs {
                (
                    scaled.load_left(&left, &a_base, row.clone(), kk.clone(), m, k.clone()),
                    scaled.load_right(&right, &b_base, layout, kk, col, k, n),
                )
            } else {
                let a = left.load(at(
                    &a_base,
                    index(add(index_product(row, k.clone()), kk.clone())),
                ));
                let source = layout.in_batch(kk, col, k, n);
                let b = right.load(at(&b_base, source));
                (a, b)
            };
            kb.assign(total, fma(a, b, total.get()));
        });
    }
    let place = output.at(at(&o_base, index(add(index_product(row, n), col))));
    kernel.store(place, total.get());

    let elements = Size::Mul(
        Box::new(spec.batch.clone()),
        Box::new(Size::Mul(
            Box::new(spec.m.clone()),
            Box::new(spec.n.clone()),
        )),
    );
    let mut program = ProgramBuilder::new(&name, target, tier);
    program.determinism(spec.determinism);
    program.stage(kernel.finish(), Launch::linear(Size::lit(1), elements));
    program.span(StageSpan::First {
        reason: SpanReason::Recipe,
    });
    Ok(program.build())
}

/// The rank-one outer-update class has one lane per output element and no
/// reduction: `out[b, i, j] = left[b, i, 0] * right[b / share, 0, j]`.
/// Literal `k == 1` is selected before the general tile and CPU classes.
///
/// # Errors
///
/// As [`build_classes`].
fn build_outer_update(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    check(spec)?;
    if spec.k.literal().ok().flatten() != Some(1) {
        return Err(LowerError::Shape {
            reason: "an outer-update product whose K is not one",
            class: crate::RefusalClass::Impossible,
        });
    }
    let name = format!("{}.outer_update", spec.name);
    let mut kernel = KernelBuilder::new(&name);
    let (left, right) = read_buffers(&mut kernel, spec);
    let output = kernel.buffer(&spec.output.0, spec.output.1, Access::Write);
    let bound = |kernel: &mut KernelBuilder, size: &Size| -> Result<Expr, LowerError> {
        let value = size_expr(kernel, size)?;
        Ok(kernel.bind(value))
    };
    let m = bound(&mut kernel, &spec.m)?;
    let n = bound(&mut kernel, &spec.n)?;
    let scaled_bufs = ScaledBuffers::new(&mut kernel, spec, &m, &lit_u32(1), &n)?;
    let batch = bound(&mut kernel, &spec.batch)?;
    let right_batch = bound(&mut kernel, &spec.right_batch)?;
    let left_batch = bound(&mut kernel, &spec.left_batch)?;
    let left_share = kernel.bind(div(batch.clone(), nonzero(left_batch)));
    let share = kernel.bind(div(batch, nonzero(right_batch)));
    let lanes = if target.kind == TargetKind::Cranelift {
        1
    } else {
        OUTER_UPDATE_LANES
    };
    let element = if lanes == 1 {
        kernel.bind(group_x())
    } else {
        kernel.bind(add(mul(group_x(), lit_u32(lanes)), thread_x()))
    };
    let elements = Size::Mul(
        Box::new(spec.batch.clone()),
        Box::new(Size::Mul(
            Box::new(spec.m.clone()),
            Box::new(spec.n.clone()),
        )),
    );
    let total = bound(&mut kernel, &elements)?;
    let live = kernel.bind(lt(element.clone(), total));
    kernel.if_then(live, |kb| {
        let per_batch = kb.bind(index_product(m.clone(), n.clone()));
        let b = kb.bind(div(element.clone(), nonzero(per_batch.clone())));
        let within = kb.bind(index(sub(
            element.clone(),
            index_product(b.clone(), per_batch),
        )));
        let row = kb.bind(div(within.clone(), nonzero(n.clone())));
        let col = kb.bind(index(sub(within, index_product(row.clone(), n.clone()))));
        let right_b = kb.bind(div(b.clone(), nonzero(share.clone())));
        let u64_of = |value: &Expr| convert(value.clone(), ScalarType::U64);
        let left_b = kb.bind(div(b.clone(), nonzero(left_share.clone())));
        let a_base = kb.bind(mul(u64_of(&left_b), u64_of(&m)));
        let b_base = kb.bind(spec.layout.batch_base(right_b, lit_u32(1), n.clone()));
        let o_base = kb.bind(mul(u64_of(&b), mul(u64_of(&m), u64_of(&n))));
        let (a, b) = if let Some(scaled) = &scaled_bufs {
            (
                scaled.load_left(
                    &left,
                    &a_base,
                    row.clone(),
                    lit_u32(0),
                    m.clone(),
                    lit_u32(1),
                ),
                scaled.load_right(
                    &right,
                    &b_base,
                    spec.layout,
                    lit_u32(0),
                    col.clone(),
                    lit_u32(1),
                    n.clone(),
                ),
            )
        } else {
            let a = left.load(at(&a_base, index(row.clone())));
            let source = spec
                .layout
                .in_batch(lit_u32(0), col.clone(), lit_u32(1), n.clone());
            let b = right.load(at(&b_base, source));
            (a, b)
        };
        let out_index = index(add(mul(row, n.clone()), col));
        kb.store(output.at(at(&o_base, out_index)), fma(a, b, lit_f32(0.0)));
    });
    let groups = if lanes == 1 {
        elements
    } else {
        Size::DivCeil(Box::new(elements), Box::new(Size::lit(u64::from(lanes))))
    };
    let mut program = ProgramBuilder::new(&name, target, tier);
    program.determinism(spec.determinism);
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(u64::from(lanes)), groups),
    );
    program.span(StageSpan::First {
        reason: SpanReason::Recipe,
    });
    Ok(program.build())
}

// ---------------------------------------------------------------------------
// One row
// ---------------------------------------------------------------------------

/// The one-row class: a GEMV-class body.
///
/// # Errors
///
/// As [`build_classes`].
pub fn build_one_row(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    check(spec)?;
    let name = format!("{}.one_row", spec.name);
    match (spec.layout, spec.batch.literal().ok().flatten()) {
        (RightLayout::OutIn, Some(1)) if spec.left.0 != spec.right.0 && spec.scaled.is_none() => {
            crate::gemv::build(
                &GemvSpec {
                    name,
                    input: spec.left.clone(),
                    width: spec.k.clone(),
                    products: vec![GemvProduct {
                        weight: spec.right.clone(),
                        output: spec.output.clone(),
                        rows: spec.n.clone(),
                    }],
                    cross_lane: DEFAULT_CROSS_LANE_FOLD,
                    determinism: spec.determinism,
                    scaled: None,
                },
                target,
                tier,
            )
        }
        // A batch or scaled contraction makes the direct GEMV inapplicable, so
        // the column body carries it.
        _ => build_column(spec, &name, target, tier),
    }
}

/// `out[b, 0, j] = sum_k left[b, 0, k] * right[b / share, k, j]`: a workgroup
/// of [`COLUMN_LANES`] x [`COLUMN_SLICES`] lanes owns [`COLUMN_LANES`] columns;
/// lane `(s, c)` adds `left[k] * right[k, c]` for `k = s, s + S, ...` ascending,
/// and slice 0 adds the slices' partials in slice order. The grid is one
/// workgroup per column tile of every batch, the batch outermost, so one
/// launch covers every batch.
fn build_column(
    spec: &ProductSpec,
    name: &str,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    let lanes = COLUMN_LANES * COLUMN_SLICES;
    let mut kernel = KernelBuilder::new(name);
    let (left, right) = read_buffers(&mut kernel, spec);
    let output = kernel.buffer(&spec.output.0, spec.output.1, Access::Write);
    let k = size_expr(&mut kernel, &spec.k)?;
    let k = kernel.bind(k);
    let n = size_expr(&mut kernel, &spec.n)?;
    let n = kernel.bind(n);
    let m = size_expr(&mut kernel, &spec.m)?;
    let m = kernel.bind(m);
    let scaled_bufs = ScaledBuffers::new(&mut kernel, spec, &m, &k, &n)?;
    let batch = size_expr(&mut kernel, &spec.batch)?;
    let batch = kernel.bind(batch);
    let right_batch = size_expr(&mut kernel, &spec.right_batch)?;
    let right_batch = kernel.bind(right_batch);
    let left_batch = size_expr(&mut kernel, &spec.left_batch)?;
    let left_batch = kernel.bind(left_batch);
    let left_share = kernel.bind(div(batch.clone(), nonzero(left_batch)));
    let share = kernel.bind(div(batch, nonzero(right_batch)));
    let partial = kernel.shared("partial", ScalarType::F32, Size::lit(u64::from(lanes)));
    let lane = kernel.bind(thread_x());
    let column_in_group = kernel.bind(rem(lane.clone(), lit_u32(COLUMN_LANES)));
    let slice = kernel.bind(div(lane.clone(), lit_u32(COLUMN_LANES)));
    // Column tiles within a batch, then the batch as the outer grid axis.
    let tiles = kernel.bind(div(
        index(add(n.clone(), lit_u32(COLUMN_LANES - 1))),
        lit_u32(COLUMN_LANES),
    ));
    let group = group_x();
    let b = kernel.bind(div(group.clone(), nonzero(tiles.clone())));
    let within = kernel.bind(index(sub(group, index_product(b.clone(), tiles))));
    let column = kernel.bind(index(add(
        mul(within, lit_u32(COLUMN_LANES)),
        column_in_group.clone(),
    )));
    let live = kernel.bind(lt(column.clone(), n.clone()));
    // A column past N reads column 0 and writes nothing.
    let read_column = kernel.bind(select(live.clone(), column.clone(), lit_u32(0)));
    let u64_of = |value: &Expr| convert(value.clone(), ScalarType::U64);
    let right_b = kernel.bind(div(b.clone(), nonzero(share)));
    let left_b = kernel.bind(div(b.clone(), nonzero(left_share)));
    let a_base = kernel.bind(mul(u64_of(&left_b), mul(u64_of(&m), u64_of(&k))));
    let b_base = kernel.bind(spec.layout.batch_base(right_b, k.clone(), n.clone()));
    let o_base = kernel.bind(mul(u64_of(&b), mul(u64_of(&m), u64_of(&n))));
    let total = kernel.var(ScalarType::F32, lit_f32(0.0));
    let layout = spec.layout;
    {
        let (left, right) = (left.clone(), right.clone());
        let (m, n, k, read_column) = (m.clone(), n.clone(), k.clone(), read_column.clone());
        let (a_base, b_base) = (a_base.clone(), b_base.clone());
        let scaled_bufs = scaled_bufs.clone();
        kernel.for_range(
            slice.clone(),
            k.clone(),
            Size::lit(u64::from(COLUMN_SLICES)),
            |kb, kk| {
                let (x, y) = if let Some(scaled) = &scaled_bufs {
                    (
                        scaled.load_left(&left, &a_base, lit_u32(0), kk.clone(), m, k.clone()),
                        scaled.load_right(&right, &b_base, layout, kk, read_column, k, n),
                    )
                } else {
                    let x = left.load(at(&a_base, index(kk.clone())));
                    let source = layout.in_batch(kk, read_column, k, n);
                    (x, right.load(at(&b_base, source)))
                };
                kb.assign(total, fma(x, y, total.get()));
            },
        );
    }
    kernel.store(partial.at(lane), total.get());
    kernel.barrier();
    {
        let first = eq(slice, lit_u32(0));
        let writes = and(first, live);
        let (column, o_base) = (column.clone(), o_base.clone());
        kernel.if_then(writes, |kb| {
            let sum = kb.var(ScalarType::F32, lit_f32(0.0));
            for s in 0..COLUMN_SLICES {
                let at = index(add(lit_u32(s * COLUMN_LANES), column_in_group.clone()));
                kb.assign(sum, add(sum.get(), partial.load(at)));
            }
            kb.store(output.at(at(&o_base, index(column))), sum.get());
        });
    }
    let groups = Size::Mul(
        Box::new(spec.batch.clone()),
        Box::new(Size::DivCeil(
            Box::new(spec.n.clone()),
            Box::new(Size::lit(u64::from(COLUMN_LANES))),
        )),
    );
    let mut program = ProgramBuilder::new(name, target, tier);
    program.determinism(spec.determinism);
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(u64::from(lanes)), groups),
    );
    program.span(StageSpan::First {
        reason: SpanReason::Recipe,
    });
    Ok(program.build())
}

// ---------------------------------------------------------------------------
// Tile
// ---------------------------------------------------------------------------

/// The facts the tile body's pieces share, as values of the kernel.
struct Tile {
    left: BufferRef,
    right: BufferRef,
    output: BufferRef,
    output_elem: ScalarType,
    /// The wide-load alignment fact of each read operand's four-element
    /// groups: 16 bytes of `f32`, 8 of `bf16`.
    left_align: AlignFact,
    right_align: AlignFact,
    /// The alignment fact of one whole-group store into the arena
    /// ([`arena_store_align`]).
    arena_align: AlignFact,
    layout: RightLayout,
    geometry: TileGeometry,
    lanes: u32,
    lane: Expr,
    m: Expr,
    k: Expr,
    n: Expr,
    row0: Expr,
    col0: Expr,
    a_base: Expr,
    b_base: Expr,
    o_base: Expr,
    /// The one shared arena: two ping-pong left buffers then two right
    /// buffers, which the epilogue overlays.
    arena: radix_kir::build::ArrayRef,
    staging: Staging,
    scaled: Option<ScaledBuffers>,
}

/// How the tile stages a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Staging {
    /// One scalar per lane, guarded, zero-filling every tail: any extents.
    Guarded,
    /// Whole tiles: one wide load per lane step, no guard. The class
    /// predicate proves every tile wholly inside its matrix.
    Wide,
    /// Whole tiles with the left tile's rows guarded: the predicate proves
    /// `K` and `N`, and a group whose row is at or past `m` stores zeros
    /// instead of loading.
    WideRows,
}

// Multiply in u64 before narrowing to the index domain.
fn index_product(left: Expr, right: Expr) -> Expr {
    index(mul(
        convert(left, ScalarType::U64),
        convert(right, ScalarType::U64),
    ))
}

/// `base + (offset as u64)` for a 32-bit matrix offset.
fn at(base: &Expr, offset: Expr) -> Expr {
    add(base.clone(), convert(offset, ScalarType::U64))
}

impl Tile {
    /// The arena element at `base + offset`.
    fn arena_at(&self, base: &Expr, offset: Expr) -> radix_kir::ir::Place {
        self.arena.at(index(add(base.clone(), offset)))
    }

    /// Stage the slice at `k0` the class's way, into the ping-pong buffers
    /// whose arena offsets are `a_off` and `b_off`.
    fn stage(&self, kernel: &mut KernelBuilder, k0: &Expr, a_off: &Expr, b_off: &Expr) {
        match self.staging {
            Staging::Guarded => self.stage_guarded(kernel, k0, a_off, b_off),
            Staging::Wide => self.stage_wide(kernel, k0, a_off, b_off, false),
            Staging::WideRows => self.stage_wide(kernel, k0, a_off, b_off, true),
        }
    }

    /// Stage the slice at `k0`: the `geometry.m x geometry.k` left tile and
    /// the `geometry.k x geometry.n` right tile, zero-filled outside the
    /// matrix. Every lane steps over the elements; the unrolled steps are the
    /// builder's.
    fn stage_guarded(&self, kernel: &mut KernelBuilder, k0: &Expr, a_off: &Expr, b_off: &Expr) {
        let lanes = self.lanes;
        let geometry = self.geometry;
        for step in 0..geometry.m * geometry.k / lanes {
            let f = kernel.bind(index(add(self.lane.clone(), lit_u32(step * lanes))));
            let r = kernel.bind(div(f.clone(), lit_u32(geometry.k)));
            let c = kernel.bind(rem(f, lit_u32(geometry.k)));
            let row = kernel.bind(index(add(self.row0.clone(), r.clone())));
            let kk = kernel.bind(index(add(k0.clone(), c.clone())));
            let inside = and(
                lt(row.clone(), self.m.clone()),
                lt(kk.clone(), self.k.clone()),
            );
            let slot = self.arena_at(a_off, index(add(mul(r, lit_u32(geometry.a_pitch())), c)));
            let zero_slot = slot.clone();
            if let Some(scaled) = &self.scaled {
                kernel.if_else(
                    inside,
                    |kb| {
                        let value = scaled.load_left(
                            &self.left,
                            &self.a_base,
                            row,
                            kk,
                            self.m.clone(),
                            self.k.clone(),
                        );
                        kb.store(slot, value);
                    },
                    |kb| kb.store(zero_slot, lit_f32(0.0)),
                );
            } else {
                let value = self
                    .left
                    .load(at(&self.a_base, index(add(mul(row, self.k.clone()), kk))));
                kernel.if_else(
                    inside,
                    |kb| kb.store(slot, value),
                    |kb| kb.store(zero_slot, lit_f32(0.0)),
                );
            }
        }
        for step in 0..geometry.k * geometry.n / lanes {
            let f = kernel.bind(index(add(self.lane.clone(), lit_u32(step * lanes))));
            // Row-major `[K, N]`: lanes run along N. Out-major `[N, K]`:
            // lanes run along K, so the global reads are contiguous.
            let (kk_in_tile, col_in_tile) = match self.layout {
                RightLayout::RowMajor | RightLayout::Strided { .. } => (
                    kernel.bind(div(f.clone(), lit_u32(geometry.n))),
                    kernel.bind(rem(f, lit_u32(geometry.n))),
                ),
                RightLayout::OutIn => (
                    kernel.bind(rem(f.clone(), lit_u32(geometry.k))),
                    kernel.bind(div(f, lit_u32(geometry.k))),
                ),
            };
            let kk = kernel.bind(index(add(k0.clone(), kk_in_tile.clone())));
            let col = kernel.bind(index(add(self.col0.clone(), col_in_tile.clone())));
            let inside = and(
                lt(kk.clone(), self.k.clone()),
                lt(col.clone(), self.n.clone()),
            );
            let slot = self.arena_at(
                b_off,
                index(add(
                    mul(kk_in_tile, lit_u32(geometry.b_pitch())),
                    col_in_tile,
                )),
            );
            let zero_slot = slot.clone();
            if let Some(scaled) = &self.scaled {
                kernel.if_else(
                    inside,
                    |kb| {
                        let value = scaled.load_right(
                            &self.right,
                            &self.b_base,
                            self.layout,
                            kk,
                            col,
                            self.k.clone(),
                            self.n.clone(),
                        );
                        kb.store(slot, value);
                    },
                    |kb| kb.store(zero_slot, lit_f32(0.0)),
                );
            } else {
                let source = self
                    .layout
                    .in_batch(kk, col, self.k.clone(), self.n.clone());
                let value = self.right.load(at(&self.b_base, source));
                kernel.if_else(
                    inside,
                    |kb| kb.store(slot, value),
                    |kb| kb.store(zero_slot, lit_f32(0.0)),
                );
            }
        }
    }

    /// Stage the slice at `k0` with wide loads. The class predicate selects
    /// this body only when `k` is a geometry-`k` multiple and `n` a
    /// geometry-`n` one, so each step moves four contiguous elements with
    /// one wide load and writes the group into the stage rows with one
    /// whole-group store ([`RightLayout::OutIn`] transposes, so its stores
    /// stay scalar). Every address is a multiple of four elements — `row0`,
    /// `k0` and `col0` are tile multiples, and the predicate makes `k` a
    /// tile-`k` multiple and `n` a tile-`n` one — so each load states its
    /// operand's group alignment (16 bytes of `f32`, 8 of `bf16`). When
    /// `rows_guarded`, a left group whose row is at or past `m` stores four
    /// zeros instead of loading: `M` need not be a tile multiple. The right
    /// tile is unguarded, and the output stores stay guarded as in every
    /// class.
    fn stage_wide(
        &self,
        kernel: &mut KernelBuilder,
        k0: &Expr,
        a_off: &Expr,
        b_off: &Expr,
        rows_guarded: bool,
    ) {
        let lanes = self.lanes;
        let geometry = self.geometry;
        // The left tile: one group spans four columns of one row.
        for step in 0..geometry.m * geometry.k / 4 / lanes {
            let g = kernel.bind(index(add(self.lane.clone(), lit_u32(step * lanes))));
            let r = kernel.bind(div(g.clone(), lit_u32(geometry.k / 4)));
            let c = kernel.bind(mul(rem(g, lit_u32(geometry.k / 4)), lit_u32(4)));
            let row = kernel.bind(index(add(self.row0.clone(), r.clone())));
            let kk = kernel.bind(index(add(k0.clone(), c.clone())));
            // The group's four slots are contiguous: one whole-group write.
            let slot = index(add(mul(r.clone(), lit_u32(geometry.a_pitch())), c.clone()));
            if !rows_guarded {
                let source = at(&self.a_base, index(add(mul(row, self.k.clone()), kk)));
                let vector = kernel.bind(load_wide(
                    self.left.at(source),
                    AccessWidth::W4,
                    self.left_align,
                ));
                kernel.store_aligned(
                    self.arena_at(a_off, slot),
                    vector,
                    AccessWidth::W4,
                    StorePolicy::Plain,
                    self.arena_align,
                );
                continue;
            }
            // A row at or past `m` stores zeros instead of loading past the
            // matrix: the load sits inside the guard. The four zeros go in
            // one element each, because a wide store's value must itself be
            // a wide load and no zero vector is storable.
            kernel.if_else(
                lt(row.clone(), self.m.clone()),
                |kb| {
                    let source = at(
                        &self.a_base,
                        index(add(mul(row.clone(), self.k.clone()), kk)),
                    );
                    let vector = kb.bind(load_wide(
                        self.left.at(source),
                        AccessWidth::W4,
                        self.left_align,
                    ));
                    kb.store_aligned(
                        self.arena_at(a_off, slot.clone()),
                        vector,
                        AccessWidth::W4,
                        StorePolicy::Plain,
                        self.arena_align,
                    );
                },
                |kb| {
                    for lane in 0..4u32 {
                        kb.store(
                            self.arena_at(a_off, index(add(slot.clone(), lit_u32(lane)))),
                            lit_f32(0.0),
                        );
                    }
                },
            );
        }
        // The right tile in the operand's physical layout, so each group
        // spans four physically consecutive elements.
        // build_tile_of admits only the two dense layouts for wide staging.
        let out_in = self.layout == RightLayout::OutIn;
        let per_row = if out_in { geometry.k } else { geometry.n } / 4;
        for step in 0..geometry.k * geometry.n / 4 / lanes {
            let g = kernel.bind(index(add(self.lane.clone(), lit_u32(step * lanes))));
            let r = kernel.bind(div(g.clone(), lit_u32(per_row)));
            let c = kernel.bind(mul(rem(g, lit_u32(per_row)), lit_u32(4)));
            // Row-major `[K, N]`: `r` walks K and the group runs along N.
            // Out-major `[N, K]`: `r` walks N and the group runs along K, so
            // the staged slot row is `c` (the tile is `[K, N]`) and the
            // lanes land `b_pitch` apart.
            let (kk, col, slot) = if out_in {
                (
                    index(add(k0.clone(), c.clone())),
                    index(add(self.col0.clone(), r.clone())),
                    add(mul(c.clone(), lit_u32(geometry.b_pitch())), r.clone()),
                )
            } else {
                (
                    index(add(k0.clone(), r.clone())),
                    index(add(self.col0.clone(), c.clone())),
                    add(mul(r.clone(), lit_u32(geometry.b_pitch())), c.clone()),
                )
            };
            let source = if out_in {
                index(add(mul(col, self.k.clone()), kk))
            } else {
                index(add(mul(kk, self.n.clone()), col))
            };
            let vector = kernel.bind(load_wide(
                self.right.at(at(&self.b_base, source)),
                AccessWidth::W4,
                self.right_align,
            ));
            if out_in {
                // The transpose lands lanes `b_pitch` apart: store lane by lane.
                for lane in 0..4u8 {
                    let at = index(add(
                        slot.clone(),
                        lit_u32(u32::from(lane) * geometry.b_pitch()),
                    ));
                    kernel.store(self.arena_at(b_off, at), extract(vector.clone(), lane));
                }
            } else {
                // The group's four slots are contiguous: one whole-group write.
                kernel.store_aligned(
                    self.arena_at(b_off, index(slot)),
                    vector,
                    AccessWidth::W4,
                    StorePolicy::Plain,
                    self.arena_align,
                );
            }
        }
    }

    /// The guarded store of one output element.
    fn store_output(&self, kernel: &mut KernelBuilder, row: Expr, col: Expr, value: Expr) {
        let inside = and(
            lt(row.clone(), self.m.clone()),
            lt(col.clone(), self.n.clone()),
        );
        let place = self
            .output
            .at(at(&self.o_base, index(add(mul(row, self.n.clone()), col))));
        kernel.if_then(inside, |kb| kb.store(place, value));
    }
}

/// Build the tile class for `target` at `tier`.
///
/// # Errors
///
/// As [`build_classes`].
pub fn build_tile(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    build_tile_of(spec, target, tier, Staging::Guarded)
}

/// Build the aligned tile class: whole tiles staged with wide loads.
///
/// # Errors
///
/// As [`build_classes`].
fn build_tile_wide(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    build_tile_of(spec, target, tier, Staging::Wide)
}

/// Build the aligned tile class whose left tile's rows are guarded: `M`
/// need not be a tile multiple, and a group at or past `m` stages zeros.
///
/// # Errors
///
/// As [`build_classes`].
fn build_tile_wide_rows(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    build_tile_of(spec, target, tier, Staging::WideRows)
}

/// Build the tile class for `target` at `tier`, staging the way `staging`
/// states.
///
/// # Errors
///
/// As [`build_classes`].
#[allow(clippy::too_many_lines, reason = "one body per class, written once")]
fn build_tile_of(
    spec: &ProductSpec,
    target: &Target,
    tier: KernelTier,
    staging: Staging,
) -> Result<Program, LowerError> {
    check(spec)?;
    if staging != Staging::Guarded && matches!(spec.layout, RightLayout::Strided { .. }) {
        return Err(LowerError::NotYet {
            recipe: "wide staging of a strided right operand",
        });
    }
    let (core, geometry, lanes) = tile_geometry(spec, target, tier)?;
    let name = match staging {
        Staging::Guarded => format!("{}.tile", spec.name),
        Staging::Wide | Staging::WideRows => format!("{}.tile_aligned", spec.name),
    };
    let mut kernel = KernelBuilder::new(&name);
    let (left, right) = read_buffers(&mut kernel, spec);
    let output = kernel.buffer(&spec.output.0, spec.output.1, Access::Write);
    let bound = |kernel: &mut KernelBuilder, size: &Size| -> Result<Expr, LowerError> {
        let value = size_expr(kernel, size)?;
        Ok(kernel.bind(value))
    };
    let m = bound(&mut kernel, &spec.m)?;
    let k = bound(&mut kernel, &spec.k)?;
    let n = bound(&mut kernel, &spec.n)?;
    let scaled_bufs = ScaledBuffers::new(&mut kernel, spec, &m, &k, &n)?;
    let right_batch = bound(&mut kernel, &spec.right_batch)?;
    let batch = bound(&mut kernel, &spec.batch)?;
    let left_batch = bound(&mut kernel, &spec.left_batch)?;
    let left_share = kernel.bind(div(batch.clone(), nonzero(left_batch)));
    let share = kernel.bind(div(batch, nonzero(right_batch)));
    let arena = kernel.shared(
        "arena",
        ScalarType::F32,
        Size::lit(u64::from(geometry.arena_len())),
    );

    // The workgroup's tile: column tile fastest, then row tile, then batch.
    let tiles_n = kernel.bind(div(
        index(add(n.clone(), lit_u32(geometry.n - 1))),
        lit_u32(geometry.n),
    ));
    let tiles_m = kernel.bind(div(
        index(add(m.clone(), lit_u32(geometry.m - 1))),
        lit_u32(geometry.m),
    ));
    let per_batch = kernel.bind(index_product(tiles_m, tiles_n.clone()));
    let tile = group_x();
    let b = kernel.bind(div(tile.clone(), nonzero(per_batch.clone())));
    let within = kernel.bind(index(sub(tile, index_product(b.clone(), per_batch))));
    let tile_row = kernel.bind(div(within.clone(), nonzero(tiles_n.clone())));
    let tile_col = kernel.bind(index(sub(within, index_product(tile_row.clone(), tiles_n))));
    let row0 = kernel.bind(index(mul(tile_row, lit_u32(geometry.m))));
    let col0 = kernel.bind(index(mul(tile_col, lit_u32(geometry.n))));
    let u64_of = |value: &Expr| convert(value.clone(), ScalarType::U64);
    let right_b = kernel.bind(div(b.clone(), nonzero(share)));
    let left_b = kernel.bind(div(b.clone(), nonzero(left_share)));
    let a_base = kernel.bind(mul(u64_of(&left_b), mul(u64_of(&m), u64_of(&k))));
    let b_base = kernel.bind(spec.layout.batch_base(right_b, k.clone(), n.clone()));
    let o_base = kernel.bind(mul(u64_of(&b), mul(u64_of(&m), u64_of(&n))));
    let lane = kernel.bind(thread_x());

    let ctx = Tile {
        left,
        right,
        output,
        output_elem: spec.output.1,
        left_align: group_align(spec.left.1),
        right_align: group_align(spec.right.1),
        arena_align: arena_store_align(&geometry),
        layout: spec.layout,
        geometry,
        lanes,
        lane: lane.clone(),
        m: m.clone(),
        k: k.clone(),
        n: n.clone(),
        row0: row0.clone(),
        col0: col0.clone(),
        a_base,
        b_base,
        o_base,
        arena,
        staging,
        scaled: scaled_bufs,
    };

    match core {
        TileCore::Fragment(shape) => {
            fragment_body(&mut kernel, &ctx, shape, target.subgroup_width);
        }
        TileCore::Fma => fma_body(&mut kernel, &ctx),
    }

    let tiles = Size::Mul(
        Box::new(spec.batch.clone()),
        Box::new(Size::Mul(
            Box::new(Size::DivCeil(
                Box::new(spec.m.clone()),
                Box::new(Size::lit(u64::from(geometry.m))),
            )),
            Box::new(Size::DivCeil(
                Box::new(spec.n.clone()),
                Box::new(Size::lit(u64::from(geometry.n))),
            )),
        )),
    );
    let mut program = ProgramBuilder::new(&name, target, tier);
    program.determinism(spec.determinism);
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(u64::from(lanes)), tiles),
    );
    program.span(StageSpan::First {
        reason: SpanReason::Recipe,
    });
    Ok(program.build())
}

/// The slice loop and the epilogue of the fragment core.
fn fragment_body(kernel: &mut KernelBuilder, ctx: &Tile, shape: FragShape, width: u32) {
    let spec = FragmentSpec {
        elem: ScalarType::F32,
        shape,
    };
    let geometry = ctx.geometry;
    let (fm, fn_, fk) = (u32::from(shape.m), u32::from(shape.n), u32::from(shape.k));
    let rows_per_subgroup = geometry.m / geometry.subgroups;
    let (frags_m, frags_n, steps) = (rows_per_subgroup / fm, geometry.n / fn_, geometry.k / fk);
    // Subgroup `s` owns rows `s * rows_per_subgroup ..` of the tile.
    let subgroup_row = kernel.bind(index(mul(
        div(ctx.lane.clone(), lit_u32(width)),
        lit_u32(rows_per_subgroup),
    )));
    let mut acc: Vec<FragId> = Vec::new();
    for _ in 0..frags_m * frags_n {
        acc.push(kernel.frag_fill(spec, lit_f32(0.0)));
    }
    let buffer_offsets = |kernel: &mut KernelBuilder, k0: &Expr| {
        let slice = kernel.bind(div(k0.clone(), lit_u32(geometry.k)));
        let buf = kernel.bind(rem(slice, lit_u32(2)));
        let a_off = kernel.bind(mul(buf.clone(), lit_u32(geometry.a_len())));
        let b_off = kernel.bind(add(
            lit_u32(2 * geometry.a_len()),
            mul(buf, lit_u32(geometry.b_len())),
        ));
        (a_off, b_off)
    };
    let (first_a, first_b) = buffer_offsets(kernel, &lit_u32(0));
    // Zero is a tile multiple, so an empty `K` selects this class, but it has
    // no slice to stage: the wide loads would read an operand of no
    // elements. The prologue stages slice zero only when there is one.
    kernel.if_then(gt(ctx.k.clone(), lit_u32(0)), |kb| {
        ctx.stage(kb, &lit_u32(0), &first_a, &first_b);
    });
    kernel.barrier();
    let slices = ctx.k.clone();
    kernel.for_range(
        lit_u32(0),
        slices,
        Size::lit(u64::from(geometry.k)),
        |kb, k0| {
            // Stage the next slice into the other ping-pong buffer ahead of
            // this slice's multiplies, so its global loads overlap them.
            let next_k0 = index(add(k0.clone(), lit_u32(geometry.k)));
            kb.if_then(lt(next_k0.clone(), ctx.k.clone()), |kb| {
                let (next_a, next_b) = buffer_offsets(kb, &next_k0);
                ctx.stage(kb, &next_k0, &next_a, &next_b);
            });
            let (a_off, b_off) = buffer_offsets(kb, &k0);
            for step in 0..steps {
                let a: Vec<FragId> = (0..frags_m)
                    .map(|i| {
                        let row = index(add(subgroup_row.clone(), lit_u32(i * fm)));
                        let offset = index(add(
                            a_off.clone(),
                            add(mul(row, lit_u32(geometry.a_pitch())), lit_u32(step * fk)),
                        ));
                        kb.frag_load(
                            spec,
                            ctx.arena.at(offset),
                            lit_u32(geometry.a_pitch()),
                            false,
                        )
                    })
                    .collect();
                let b: Vec<FragId> = (0..frags_n)
                    .map(|j| {
                        let index = index(add(
                            b_off.clone(),
                            lit_u32(step * fk * geometry.b_pitch() + j * fn_),
                        ));
                        kb.frag_load(
                            spec,
                            ctx.arena.at(index),
                            lit_u32(geometry.b_pitch()),
                            false,
                        )
                    })
                    .collect();
                for i in 0..frags_m {
                    for j in 0..frags_n {
                        let slot = (i * frags_n + j) as usize;
                        kb.tile_mma(spec, a[i as usize], b[j as usize], acc[slot]);
                    }
                }
            }
            // One barrier per slice: it publishes the slice just staged and
            // ends this slice's reads of the buffer the next prefetch
            // overwrites.
            kb.barrier();
        },
    );

    // Epilogue. A tile wholly inside the matrix stores its fragments straight
    // to an `f32` output; every other tile stages them through the arena and
    // stores the elements inside the matrix.
    let out_pitch = geometry.n + TILE_PAD;
    let interior = and(
        le(add(ctx.row0.clone(), lit_u32(geometry.m)), ctx.m.clone()),
        le(add(ctx.col0.clone(), lit_u32(geometry.n)), ctx.n.clone()),
    );
    let staged = |kb: &mut KernelBuilder| {
        for i in 0..frags_m {
            for j in 0..frags_n {
                let row = index(add(subgroup_row.clone(), lit_u32(i * fm)));
                let offset = index(add(mul(row, lit_u32(out_pitch)), lit_u32(j * fn_)));
                kb.frag_store(
                    acc[(i * frags_n + j) as usize],
                    ctx.arena.at(offset),
                    lit_u32(out_pitch),
                );
            }
        }
        kb.barrier();
        for step in 0..geometry.m * geometry.n / ctx.lanes {
            let f = kb.bind(index(add(ctx.lane.clone(), lit_u32(step * ctx.lanes))));
            let r = kb.bind(div(f.clone(), lit_u32(geometry.n)));
            let c = kb.bind(rem(f, lit_u32(geometry.n)));
            let value = ctx
                .arena
                .load(index(add(mul(r.clone(), lit_u32(out_pitch)), c.clone())));
            ctx.store_output(
                kb,
                index(add(ctx.row0.clone(), r)),
                index(add(ctx.col0.clone(), c)),
                value,
            );
        }
    };
    if ctx.output_elem == ScalarType::F32 {
        let direct = |kb: &mut KernelBuilder| {
            for i in 0..frags_m {
                for j in 0..frags_n {
                    let row = index(add(
                        add(ctx.row0.clone(), subgroup_row.clone()),
                        lit_u32(i * fm),
                    ));
                    let col = index(add(ctx.col0.clone(), lit_u32(j * fn_)));
                    let place = ctx
                        .output
                        .at(at(&ctx.o_base, index(add(mul(row, ctx.n.clone()), col))));
                    kb.frag_store(acc[(i * frags_n + j) as usize], place, ctx.n.clone());
                }
            }
        };
        kernel.if_else(interior, direct, staged);
    } else {
        staged(kernel);
    }
}

/// The plain `Fma` core: lane `(r, c)` of the arrangement holds rows
/// `r, r + rows, ...` and columns `c, c + columns, ...` of the tile.
fn fma_body(kernel: &mut KernelBuilder, ctx: &Tile) {
    let geometry = ctx.geometry;
    let Some((rows, rows_per_lane, cols_per_lane, columns)) = fma_arrangement(&geometry, ctx.lanes)
    else {
        return;
    };
    let tr = kernel.bind(div(ctx.lane.clone(), lit_u32(columns)));
    let tc = kernel.bind(rem(ctx.lane.clone(), lit_u32(columns)));
    let mut acc = Vec::new();
    for _ in 0..rows_per_lane * cols_per_lane {
        acc.push(kernel.var(ScalarType::F32, lit_f32(0.0)));
    }
    let buffer_offsets = |kernel: &mut KernelBuilder, k0: &Expr| {
        let slice = kernel.bind(div(k0.clone(), lit_u32(geometry.k)));
        let buf = kernel.bind(rem(slice, lit_u32(2)));
        let a_off = kernel.bind(mul(buf.clone(), lit_u32(geometry.a_len())));
        let b_off = kernel.bind(add(
            lit_u32(2 * geometry.a_len()),
            mul(buf, lit_u32(geometry.b_len())),
        ));
        (a_off, b_off)
    };
    let (first_a, first_b) = buffer_offsets(kernel, &lit_u32(0));
    // Zero is a tile multiple, so an empty `K` selects this class, but it has
    // no slice to stage: the wide loads would read an operand of no
    // elements. The prologue stages slice zero only when there is one.
    kernel.if_then(gt(ctx.k.clone(), lit_u32(0)), |kb| {
        ctx.stage(kb, &lit_u32(0), &first_a, &first_b);
    });
    kernel.barrier();
    let slices = ctx.k.clone();
    let accumulators = acc.clone();
    kernel.for_range(
        lit_u32(0),
        slices,
        Size::lit(u64::from(geometry.k)),
        |kb, k0| {
            // Stage the next slice into the other ping-pong buffer ahead of
            // this slice's multiplies, so its global loads overlap them.
            let next_k0 = index(add(k0.clone(), lit_u32(geometry.k)));
            kb.if_then(lt(next_k0.clone(), ctx.k.clone()), |kb| {
                let (next_a, next_b) = buffer_offsets(kb, &next_k0);
                ctx.stage(kb, &next_k0, &next_a, &next_b);
            });
            let (a_off, b_off) = buffer_offsets(kb, &k0);
            for kk in 0..geometry.k {
                let a: Vec<Expr> = (0..rows_per_lane)
                    .map(|i| {
                        let row = index(add(tr.clone(), lit_u32(i * rows)));
                        kb.bind(ctx.arena.load(index(add(
                            a_off.clone(),
                            add(mul(row, lit_u32(geometry.a_pitch())), lit_u32(kk)),
                        ))))
                    })
                    .collect();
                let b: Vec<Expr> = (0..cols_per_lane)
                    .map(|j| {
                        let col = index(add(tc.clone(), lit_u32(j * columns)));
                        kb.bind(ctx.arena.load(index(add(
                            b_off.clone(),
                            add(lit_u32(kk * geometry.b_pitch()), col),
                        ))))
                    })
                    .collect();
                for i in 0..rows_per_lane {
                    for j in 0..cols_per_lane {
                        let cell = accumulators[(i * cols_per_lane + j) as usize];
                        kb.assign(
                            cell,
                            fma(a[i as usize].clone(), b[j as usize].clone(), cell.get()),
                        );
                    }
                }
            }
            // One barrier per slice: it publishes the slice just staged and
            // ends this slice's reads of the buffer the next prefetch
            // overwrites.
            kb.barrier();
        },
    );
    for i in 0..rows_per_lane {
        for j in 0..cols_per_lane {
            let row = index(add(ctx.row0.clone(), add(tr.clone(), lit_u32(i * rows))));
            let col = index(add(ctx.col0.clone(), add(tc.clone(), lit_u32(j * columns))));
            ctx.store_output(
                kernel,
                row,
                col,
                acc[(i * cols_per_lane + j) as usize].get(),
            );
        }
    }
}

#[cfg(test)]
mod outer_update_test;
#[cfg(test)]
mod routine_test;
