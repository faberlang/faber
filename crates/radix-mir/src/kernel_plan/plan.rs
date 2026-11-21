//! Backend-neutral recipe data, extent classes, and collective scratch layouts for MIR kernels.
//!
//! The ABI contract owns resource counts and launch geometry; these plans add exact operand
//! extents, shared-memory layouts, barrier phases, and operation-specific facts. `build.rs`
//! constructs them from coherent MIR functions, kernel signatures, and validation metadata.
//! `packed.rs` owns packed layout admission; `device_program/constructor.rs` also constructs lane
//! and grid-reduction plans, and `device_program_plans/subchain_resolution.rs` constructs
//! prefix-scan plans. Target syntax, actual scratch allocation, resource binding, and execution
//! deliberately live elsewhere.
//!
//! Public fields are data, not proof tokens: constructing or cloning a plan does not validate it.
//! Call [`CollectionKernelPlan::validate`] before consumption, and retain the matching kernel
//! signature and MIR context for facts not carried here. Its checks in `validate.rs` and
//! `build.rs` establish selected structural obligations, not arbitrary MIR validity or target
//! limits. Resource indices are ordinals among storage buffers in signature binding order, not
//! binding numbers or persistent IDs. Captured term-body identities retain their originating MIR
//! context. Runtime dimensions require call-site shapes, not a numeric-zero default.
//!
//! These helpers only construct/read in-memory data: no I/O, diagnostics, or process/device
//! launches occur. Admission returns `None` when an optimization is inapplicable; checked size
//! helpers also use `None` for overflow. Arithmetic that is not checked has a caller bound
//! documented on its API. Continue at `device_program_plans/launch.rs` for downstream launch
//! facts and `device_program/launch_geometry.rs` for call-site shape binding. A represented
//! recipe or fast-path class is not evidence that a backend implements it.

use crate::MirScalarLayout;
#[allow(unused_imports)] // intra-doc links only; the plan pass lives in build.rs
use crate::abi::CollectionOpContract;

/// Conservative 32 KiB ceiling used by static shared-memory checks.
///
/// This is not a queried device capability. The current validator applies the ceiling to each
/// buffer separately, not to the combined allocation of all buffers in a workgroup.
pub const WORKGROUP_SHARED_MEMORY_LIMIT_BYTES: u64 = 32 * 1024;

/// Bytes in one f32 shared-memory slot used by the canonical tree and matmul constructors.
pub const F32_ELEMENT_BYTE_WIDTH: usize = 4;

/// Canonical square matmul tile edge, in elements and lanes per axis.
///
/// The ABI matmul contract and default plan constructors use the same 8-by-8 geometry.
pub const MATMUL_TILE: u32 = 8;

/// Default x-axis lane count for the one-thread-per-output transpose contract.
///
/// Transpose needs no shared memory or barriers; its validator accepts any positive lane count,
/// while construction cross-checks the signature against the resolved ABI contract.
pub const TRANSPOSE_WORKGROUP_X: u32 = 64;

/// Logical shared-memory identity for a tree reduction's per-lane partials.
///
/// `wg_shared` avoids the reserved identifier `shared` in shader languages. Emitters translate the
/// logical name into their own declaration syntax.
pub const REDUCTION_SHARED_BUFFER_NAME: &str = "wg_shared";

/// Logical identity for the left operand tile, distinct from the right tile and target syntax.
pub const MATMUL_SHARED_A_BUFFER_NAME: &str = "shared_a";

/// Logical identity for the right operand tile, distinct from the left tile and target syntax.
pub const MATMUL_SHARED_B_BUFFER_NAME: &str = "shared_b";

/// Closed set of algorithm recipes accompanying a compute kernel's ABI signature.
///
/// A recipe describes how a body computes, not a backend selection or an execution capability.
/// Emitters may replace an entire body with a fast path only while preserving the accompanying
/// resource and dispatch contract. Constructors live in `build.rs`; direct construction requires
/// the same signature, dimension, and resource coherence, followed by [`Self::validate`].
///
/// Variant payloads are owned. An explicit [`Self::Elementwise`] is a no-recipe value; the
/// constructors may instead return `None` for no applicable recipe or inconsistent input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CollectionKernelPlan {
    /// No specialized collection recipe; retain the generic elementwise launch contract.
    Elementwise,
    /// Dense matrix contraction with cooperative operand tiles; see [`MatMulPlan`].
    TiledMatMul(MatMulPlan),
    /// Independent dense products sharing a rank-one input, in one row-tile launch.
    SharedInputGemv(crate::shared_gemv::SharedInputGemvPlan),
    /// Grid-stride partial fold followed by a workgroup tree; see [`ReductionPlan`].
    TreeReduction(ReductionPlan),
    /// Copy with a rank-2 index remap, optionally repeated across batches; see [`TransposePlan`].
    Transpose(TransposePlan),
    /// Sum over one resolved tensor axis; see [`AxisReductionPlan`].
    AxisReduction(AxisReductionPlan),
    /// Numerically stable last-axis softmax, optionally batched and masked; see [`RowSoftmaxPlan`].
    RowSoftmax(RowSoftmaxPlan),
    /// Row mean/variance normalization with epsilon and optional affine operands; see
    /// [`LayerNormalizationPlan`].
    LayerNormalization(LayerNormalizationPlan),
    /// Select table rows by an id vector, producing `[id_count, table_cols]`; see [`GatherPlan`].
    Gather(GatherPlan),
    /// Normalize by root mean square and multiply by gamma; see [`RmsNormalizationPlan`].
    RmsNormalization(RmsNormalizationPlan),
    /// Rotary position embedding with an explicit angle-table operand; see [`RopePlan`].
    Rope(RopePlan),
    /// Stable row softmax with zero probability above the diagonal; see
    /// [`CausalMaskedSoftmaxPlan`].
    CausalMaskedSoftmax(CausalMaskedSoftmaxPlan),
    /// Matrix contraction with block-local packed-weight dequantization and f32 accumulation. The
    /// admission path maps F32 weights to [`Self::TiledMatMul`] instead; see
    /// [`QuantizedMatMulPlan`].
    QuantizedMatMul(QuantizedMatMulPlan),
    /// Packed matrix products over rank-3 expert slices; see [`GroupedMatMulPlan`].
    GroupedMatMul(GroupedMatMulPlan),
    /// Attention with explicit head/group axes and sequence-major context output. This is distinct
    /// from expert grouping; see [`BatchedAttentionPlan`].
    BatchedAttention(BatchedAttentionPlan),
    /// State-space-model one-dimensional convolution; see [`SsmConv1dPlan`].
    SsmConv1d(SsmConv1dPlan),
    /// State-space-model recurrence and state update; see [`SsmScanPlan`].
    SsmScan(SsmScanPlan),
    /// Declared distributed sum with captured term-body MIR and coordinate binders. Its
    /// shared-memory tree is the portable fallback; see [`DistributedSumPlan`].
    DistributedSum(DistributedSumPlan),
    /// One thread per element of an explicit source resource's call-site shape, unless a nested
    /// cooperative reduction replaces that launch (see `nested_workgroup`).
    ///
    /// The generic 1D launch covers the product of the source's bound extents; the body carries a
    /// `Lane` builtin parameter. Construction requires a positive rank and a written tensor;
    /// static plan validation does not recheck either fact. A nested reduction assigns one
    /// workgroup to each outer coordinate and strides its inner extent across the workgroup.
    ///
    /// - `source_resource`: source ordinal among storage buffers in signature binding order,
    ///   not the first read buffer by convention and not the numeric binding itself.
    /// - `rank`: number of axes in that source's shape, checked against the call-site shape
    ///   during launch binding.
    /// - `nested_workgroup`: lane width of a `thread` reduce nested in the lane region's body.
    ///   `Some` replaces the one-thread-per-element launch with the nested contract: one
    ///   workgroup per outer-coordinate element of that same source shape, whose lanes stride
    ///   the reduction's inner extent in chunks of the width. The nested node owns no second
    ///   stage, launch split, or `Lane` parameter of its own, so the recipe stays in the
    ///   `LaneGrid` family until a backend emits the cooperative body.
    LaneGrid {
        source_resource: usize,
        rank: u8,
        nested_workgroup: Option<u32>,
    },
    /// Sequential kernel with exactly one thread and no `Lane` builtin or over-launch guard. A
    /// tensor written by the body may also be read by that same sequential body.
    SingleLane,
    /// Whole-grid reduction using two launches and dispatcher-owned partial scratch.
    ///
    /// Stage one folds the source into one partial per workgroup and output bucket. Stage two
    /// combines those partials and performs the destination store. The source is the tensor named
    /// by the MIR reduction node, not an inferred first read buffer. Static validation checks
    /// workgroup width, capacity, and group/slot products; source identity/rank, group extent
    /// positivity, and summary-layout coherence remain construction/launch obligations.
    GridReduce {
        /// Reduced source tensor index among signature storage buffers in binding order.
        source_resource: usize,
        /// Source tensor axis count, interpreted with that same resource binding.
        rank: u8,
        /// Literal output bucket extents; `None` means one scalar bucket. `Some` must be nonempty
        /// under validation; the product is checked for overflow, but zero extents are not refused
        /// by the static plan check.
        group_shape: Option<Vec<u64>>,
        /// Power-of-two lane count shared by both reduction stages.
        workgroup: u32,
        /// Positive maximum source-workgroup rows retained per bucket in scratch.
        partials_cap: u32,
        /// Logical fields of one workgroup-by-bucket summary record.
        partial_layout: GridReducePartialLayout,
    },
    /// Ordered prefix scan using three launches and a fresh source-shaped result tensor.
    ///
    /// Stage one writes chunk-local prefixes and summaries, stage two scans summaries into carries,
    /// and stage three applies carries. The source-resource index belongs to the matching
    /// signature. `scan_layout_for_call` in `device_program/launch_geometry.rs` binds the source
    /// shape, requires each written tensor to match it, and computes scratch bytes. Active block
    /// rows may shrink below `blocks_cap`; summary scratch still reserves full capacity.
    Scan {
        /// Scanned source tensor index among signature storage buffers in binding order.
        source_resource: usize,
        /// Source tensor axis count, retained for source-shaped output and coordinate summaries.
        rank: u8,
        /// Positive power-of-two lane count for the workgroup scan.
        workgroup: u32,
        /// Positive maximum source-block rows represented in summary scratch.
        blocks_cap: u32,
        /// Positive finite group count; ungrouped scans use one.
        group_count: u32,
        /// Logical summary-record layout used when scanning block carries. Its byte width can
        /// differ from `element_bytes`, for example when an extrema summary carries a `seen` flag.
        partial_layout: GridReducePartialLayout,
        /// Positive byte width of each output prefix value in prefix scratch.
        element_bytes: u32,
        /// Whether prefixes follow reverse rather than forward source order.
        reverse: bool,
    },
}

impl CollectionKernelPlan {
    /// Return the output-bucket count for a grid reduction or the finite group count for a scan.
    ///
    /// An ungrouped grid reduction returns `Some(1)`; a grouped reduction uses the checked product
    /// of its extents. `None` means either another recipe or multiplication overflow. This is not
    /// validation: an empty shape yields `Some(1)`, and zero extents can yield `Some(0)`.
    #[must_use]
    pub fn group_count(&self) -> Option<u64> {
        match self {
            CollectionKernelPlan::GridReduce { group_shape, .. } => match group_shape {
                None => Some(1),
                Some(shape) => shape
                    .iter()
                    .try_fold(1_u64, |count, extent| count.checked_mul(*extent)),
            },
            CollectionKernelPlan::Scan { group_count, .. } => Some(u64::from(*group_count)),
            _ => None,
        }
    }

    /// Return the checked workgroup-by-bucket partial-record capacity of a grid reduction.
    ///
    /// This is reserved capacity, not the active launch's record count. It is `partials_cap`
    /// multiplied by [`Self::group_count`]; scan summary capacity is not handled by this helper.
    /// `None` means another recipe, an overflowing bucket product, or an overflowing multiplication
    /// by `partials_cap`. The value counts records, not bytes, and may be zero even on a statically
    /// accepted plan with a zero group extent.
    #[must_use]
    pub fn grid_reduce_partial_slots(&self) -> Option<u64> {
        let CollectionKernelPlan::GridReduce { partials_cap, .. } = self else {
            return None;
        };
        u64::from(*partials_cap).checked_mul(self.group_count()?)
    }
}

/// Default power-of-two lane count used by both stages of a whole-grid reduction.
pub const GRID_REDUCE_WORKGROUP: u32 = 256;

/// Default maximum source-workgroup rows in whole-grid-reduction scratch, per output bucket.
pub const GRID_REDUCE_PARTIALS_CAP: u32 = 1024;

/// Choose source-workgroup rows subject to a cap and a 32-bit flattened lane budget.
///
/// One row uses `workgroup * buckets` lanes. A zero cap, workgroup, or bucket count is treated as
/// one for this calculation; the result is always in `1..=cap.max(1)`. Products saturate. When even
/// a single row exceeds `u32::MAX` lanes the result is still one, so callers must not treat this
/// helper alone as proof that arbitrarily large bucket domains fit a launch. Scratch capacity
/// remains `cap * buckets` records; only the chosen rows need be launched.
#[must_use]
pub fn grouped_partial_rows(cap: u32, workgroup: u32, buckets: u64) -> u32 {
    let per_row = u64::from(workgroup.max(1)).saturating_mul(buckets.max(1));
    let rows = u64::from(u32::MAX) / per_row;
    u32::try_from(rows).unwrap_or(u32::MAX).clamp(1, cap.max(1))
}

/// Logical byte fields of a grid-reduction or scan summary record.
///
/// Algebraic operators carry only a value. Ordered extrema also carry a `seen` flag; argument
/// extrema carry source coordinates to break equal-value ties by ascending coordinate. A number
/// outranks NaN, and NaN outranks an unseen record. [`Self::for_op`] constructs the conventional
/// layout; public fields still permit other, unvalidated layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridReducePartialLayout {
    /// Value byte width; `for_op` widens it to at least four for u32 counts/flags. Direct
    /// construction must preserve the size and overflow requirements of `element_bytes`.
    pub value_bytes: u32,
    /// `u32` coordinates carried after the value (the source rank for argmax/argmin, otherwise
    /// zero).
    pub coordinates: u8,
    /// Whether a `u32` `seen` flag follows.
    pub seen: bool,
}

impl GridReducePartialLayout {
    /// Construct summary fields for `op`, a `rank`-axis source, and a value byte width.
    ///
    /// The value width is widened to at least four bytes. Only argmax/argmin retain `rank` u32
    /// coordinates; max/min and both argument extrema retain a u32 `seen` flag. This does not check
    /// source rank, target alignment, or whether the resulting record size fits u32.
    #[must_use]
    pub fn for_op(op: crate::MirReduceOp, value_bytes: u32, rank: u8) -> Self {
        use crate::MirReduceOp as Op;
        let ordered = matches!(op, Op::Max | Op::Min | Op::ArgMax | Op::ArgMin);
        Self {
            value_bytes: value_bytes.max(4),
            coordinates: if matches!(op, Op::ArgMax | Op::ArgMin) {
                rank
            } else {
                0
            },
            seen: ordered,
        }
    }

    /// Return the record size in bytes: value rounded to a multiple of four, coordinates, then
    /// `seen`.
    ///
    /// No stronger target alignment is added. Direct construction with `value_bytes == 0` adds no
    /// value bytes; this accessor does not impose the four-byte minimum of [`Self::for_op`].
    /// Callers must ensure the rounded value width plus metadata fits u32 before calling, including
    /// when static scan validation uses this accessor to compute scratch requirements.
    ///
    /// # Panics
    ///
    /// Panics on u32 arithmetic overflow when overflow checks are enabled. Without those checks,
    /// overflow can wrap, so this is not an overflow-detecting allocation helper.
    #[must_use]
    pub fn element_bytes(self) -> u32 {
        self.value_bytes.div_ceil(4) * 4
            + u32::from(self.coordinates) * 4
            + if self.seen { 4 } else { 0 }
    }
}

/// Sum-reduction facts for one tensor axis resolved from a constant MIR operand.
///
/// The constructor checks operand/output counts and the axis range. Static validation admits only
/// [`ReduceOp::Sum`] and positive projection components; it cannot recheck the source type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AxisReductionPlan {
    /// Combination operator; static axis-reduction validation currently admits only sum.
    pub op: ReduceOp,
    /// Zero-based axis reduced over, resolved from the constant MIR operand.
    pub axis: u64,
    /// Producer-defined reduced-buffer mapping: source axis extent and product of following axes.
    /// Equal output counts do not identify this mapping (reducing either axis of `[4, 4]` yields
    /// four outputs). Consumers carry it with the reduced resource instead of reconstructing it.
    pub projection: crate::abi::ReducedProjection,
}

/// Stable softmax over the last tensor axis, with literal or launch-bound row extents.
///
/// The constructor checks shapes against the signature. Static validation only adds checks for
/// explicit batch/mask facts; `batched: None` does not itself certify rank, axis, or dimensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowSoftmaxPlan {
    /// Whether the extents are compile-time literals or bound at run time.
    pub dims: RowOpDims,
    /// Zero-based row axis; construction requires the last tensor axis.
    pub axis: u64,
    /// Explicit literal batch/mask facts for head-batched softmax. `None` is the ordinary rank-1/2
    /// or runtime plan; it does not mean analysis failed.
    pub batched: Option<RowSoftmaxBatch>,
}

/// Literal head/query axes flattened into independent softmax rows.
///
/// The last two logical axes may be rectangular query-by-key extents; square attention is not
/// required. `batch` counts rows, not just heads, and `width` is the final key axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowSoftmaxBatch {
    /// Product of the leading head/query axes — the row count the body's row-wise law runs over.
    pub batch: u64,
    /// Last-axis (row) width — the key extent each row softmaxes over.
    pub width: u64,
    /// Additive mask operand facts; `None` means no separate mask operand. Mask values remain data,
    /// not compile-time constraints. A conventional causal mask uses zero for admitted positions
    /// and negative values elsewhere; those values are not checked here.
    pub mask: Option<RowSoftmaxMask>,
}

/// Element-count fact for an additive mask retained as an explicit operand.
///
/// Construction requires a right-aligned trailing-block broadcast of score dimensions; the body
/// addresses the mask with `flat % count`. Static validation checks only positive count and
/// divisibility, not the original broadcast geometry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowSoftmaxMask {
    /// The mask buffer's element count; positive and divides `batch * width`.
    pub count: u64,
}

/// Last-axis mean/variance normalization with epsilon and optional affine operands in the MIR call.
///
/// Construction resolves row extents, axis, epsilon, and affine shape agreement. The plan stores no
/// affine data or resource identity; consumers need the accompanying MIR and signature. Static plan
/// validation adds no layer-normalization checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerNormalizationPlan {
    /// Whether the extents are compile-time literals or bound at run time.
    pub dims: RowOpDims,
    /// Zero-based normalization axis; construction requires the last tensor axis.
    pub axis: u64,
    /// The epsilon: a literal rounded once to the program's precision, or the dynamic scalar MIR
    /// operand. A literal zero is a literal, distinct from a dynamic epsilon.
    pub epsilon: PlanEpsilon,
}

/// Row selection from a rank-2 `[table_rows, table_cols]` table by `id_count` ids.
///
/// The result has shape `[id_count, table_cols]`. Construction cross-checks each resource's literal
/// count or runtime-shape marker independently. Static validation rejects literal zero extents
/// only; runtime id values still require a bounds check in the consuming body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatherPlan {
    /// Table row extent `V`; runtime values are bound through the corresponding shape resource.
    pub table_rows: PlanDim,
    /// Table columns `D` (the row width; also the output row width).
    pub table_cols: PlanDim,
    /// Id-vector length `T` (the output row count).
    pub id_count: PlanDim,
}

/// Last-axis RMS normalization: `x / sqrt(mean(x*x) + epsilon) * gamma`.
///
/// There is no mean subtraction. Construction checks gamma's one-dimensional shape and its
/// read-only resource binding. Runtime extents come from the signature; static validation checks
/// positive `width` only on literal plans, not on runtime plans.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RmsNormalizationPlan {
    /// Whether the extents are compile-time literals or bound at run time.
    pub dims: RowOpDims,
    /// Zero-based normalization axis; construction requires the last tensor axis.
    pub axis: u64,
    /// The epsilon: a literal rounded once to the program's precision, or the dynamic scalar MIR
    /// operand. Construction accepts only positive finite literals.
    pub epsilon: PlanEpsilon,
    /// Literal gamma/normalization width when known. For runtime plans, zero denotes an unavailable
    /// width; a known literal may remain nonzero.
    pub width: u64,
}

/// Rotary position embedding using an explicit caller-provided angle table.
///
/// Only the first `dim` elements of each row rotate; later elements remain unchanged.
/// Consecutive-pair mode rotates `(x[2*k], x[2*k+1])`; rotate-half mode pairs corresponding
/// positions in the two halves. The constructor currently accepts a per-row interleaved table of
/// shape `[rows, dim/2, 3]`, not separate implicit cosine/sine buffers. The caller's table encodes
/// the frequency base; the plan supplies no model-specific default.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RopePlan {
    /// Non-negative position constant retained from the MIR call. Per-row construction takes angles
    /// from the explicit rank-3 table; consumer use of this constant in that mode is not verified
    /// here.
    pub pos: u64,
    /// Rotated width (from the const operand; positive and even).
    pub dim: u64,
    /// Row width (the last-axis extent; elements beyond `dim` preserved).
    pub width: u64,
    /// Whether each row uses its own position from the explicit angle table. The current
    /// constructor always sets this to `true` and accepts `[rows, dim/2, 3]` tables. `false` is
    /// representable, but construction of single-position mode is not implemented.
    pub per_row: bool,
    /// Per-row table row count; zero denotes no per-row count in the representable single-position
    /// mode.
    pub rows: u64,
    /// Pairing selected by the MIR operation: `true` for `TensorRopeHalf`, `false` for `TensorRope`
    /// consecutive pairs. It is not inferred from model or resource names.
    pub rotate_half: bool,
}

/// Lane count of a row-reduction workgroup; one row is reduced by 32 cooperating lanes.
pub const ROW_REDUCTION_WORKGROUP_X: u32 = 32;

/// Shape and launch facts for one-workgroup-per-row reduction admission.
///
/// The ABI contract resolver uses these values to select geometry. They do not include shared
/// storage, a validated kernel body, or proof of target execution support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowReductionFacts {
    /// Row count (the dispatch extent — one workgroup per row).
    pub rows: u64,
    /// Row width (the reduction extent each lane strides over).
    pub width: u64,
    /// Lanes per row workgroup (`ROW_REDUCTION_WORKGROUP_X`).
    pub workgroup_x: u32,
}

/// Admit a layer-normalization row shape for the 32-lane reduction contract.
///
/// Returns `Some` exactly when `rows > 0`, `width >= 32`, and `width` is a multiple of four.
/// Single-row inputs are allowed. `None` keeps the generic flat launch; this is a geometry choice,
/// not a diagnostic or a complete normalization-plan validator.
#[must_use]
pub fn layernorm_row_reduction_admission(rows: u64, width: u64) -> Option<RowReductionFacts> {
    row_reduction_admission(rows, width)
}

/// Admit an RMS-normalization row shape for the 32-lane reduction contract.
///
/// Returns `Some` exactly when `rows > 0`, `width >= 32`, and `width` is a multiple of four.
/// Single-row inputs are allowed. `None` keeps the generic per-element contract; this is a geometry
/// choice, not a diagnostic or a complete normalization-plan validator.
#[must_use]
pub fn rmsnorm_row_reduction_admission(rows: u64, width: u64) -> Option<RowReductionFacts> {
    row_reduction_admission(rows, width)
}

/// Admit a causal-softmax shape for the 32-lane reduction contract.
///
/// Returns `Some` exactly when `rows > 1`, `cols >= 32`, and `cols` is a multiple of four. A single
/// row deliberately retains generic per-element geometry. `None` means this optimization is
/// inapplicable, not that the softmax operation is invalid.
#[must_use]
pub fn causal_softmax_row_reduction_admission(rows: u64, cols: u64) -> Option<RowReductionFacts> {
    if rows <= 1 {
        return None;
    }
    row_reduction_admission(rows, cols)
}

/// Share the positive-row, minimum-width, and four-element alignment gates.
///
/// The width floor gives each lane useful strided work; four-element alignment permits a vectorized
/// scale pass without a partial vector tail. Causal softmax adds its own row floor.
fn row_reduction_admission(rows: u64, width: u64) -> Option<RowReductionFacts> {
    if rows == 0 || width < u64::from(ROW_REDUCTION_WORKGROUP_X) || !width.is_multiple_of(4) {
        return None;
    }
    Some(RowReductionFacts {
        rows,
        width,
        workgroup_x: ROW_REDUCTION_WORKGROUP_X,
    })
}

/// Stable softmax of causal score rows, excluding columns above each row's diagonal.
///
/// Row `i` admits `j <= i` and produces zero probability for `j > i`. `dims` determines whether the
/// duplicated row/column numbers are literal facts or only partial information retained from
/// runtime-shaped types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CausalMaskedSoftmaxPlan {
    /// Whether the extents are compile-time literals or bound at run time.
    pub dims: RowOpDims,
    /// Literal query-row extent if known; zero can mark an unavailable runtime extent. The
    /// [`RowShape`] in `dims` is the full per-axis statement.
    pub rows: u64,
    /// Literal key-column extent if known; zero can mark an unavailable runtime extent. The
    /// [`RowShape`] in `dims` is the full per-axis statement.
    pub cols: u64,
}

/// Packed-weight matrix contraction with per-block dequantization and f32 accumulation.
///
/// Construction obtains the closed storage layout from the GGML type-id constant, not a file name.
/// Positive M/K/N and tile/workgroup coupling are statically checked. F32 is rejected by this
/// recipe's validator and must use [`CollectionKernelPlan::TiledMatMul`] instead. The plan neither
/// owns weight bytes nor requests a whole-model f32 expansion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizedMatMulPlan {
    /// Left matrix rows `M`.
    pub m: u64,
    /// Contracted inner dimension `K`.
    pub k: u64,
    /// Right matrix columns `N`.
    pub n: u64,
    /// Stored weight layout (the packed operand).
    pub layout: crate::abi::PackedStorageLayout,
    /// Square tile edge; the contract dispatches one workgroup per `tile × tile` output tile (same
    /// grid as [`MatMulPlan`]).
    pub tile: u32,
    /// Workgroup lane count on `x`; must equal `tile`.
    pub workgroup_x: u32,
    /// Workgroup lane count on `y`; must equal `tile`.
    pub workgroup_y: u32,
}

impl QuantizedMatMulPlan {
    /// Derive block size and dequantization class from the stored [`Self::layout`].
    ///
    /// This is infallible for the closed layout enum and does not mutate the plan or prove that a
    /// decoder/emitter implements the layout. Even an unvalidated F32 plan returns passthrough
    /// facts; rejecting that plan remains the job of [`CollectionKernelPlan::validate`].
    #[must_use]
    pub fn dequant_resolution(&self) -> crate::kernel_plan::PackedDequantResolution {
        crate::kernel_plan::PackedDequantResolution::for_layout(self.layout)
    }
}

/// Packed matrix products over explicit rank-3 expert-weight slices.
///
/// `groups` is the leading expert-axis extent resolved from the operand type. The validator
/// requires positive extents and tile/workgroup coupling but does not impose the quantized matmul
/// recipe's F32 rejection. Resources and expert selection remain in the MIR/signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupedMatMulPlan {
    /// Left matrix rows `M` (the ungrouped activation rows).
    pub m: u64,
    /// Contracted inner dimension `K`.
    pub k: u64,
    /// Right matrix columns `N`.
    pub n: u64,
    /// Expert / group count (the leading rank-3 axis).
    pub groups: u64,
    /// Stored expert-weight layout.
    pub layout: crate::abi::PackedStorageLayout,
    /// Square tile edge (same grid as [`MatMulPlan`]).
    pub tile: u32,
    /// Workgroup lane count on `x`; must equal `tile`.
    pub workgroup_x: u32,
    /// Workgroup lane count on `y`; must equal `tile`.
    pub workgroup_y: u32,
}

/// Head-batched attention operation selecting the interpretation of [`BatchedAttentionPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchedAttentionKind {
    /// Project the sequence-major hidden state into query heads.
    ProjectionQ,
    /// Project the sequence-major hidden state into key heads.
    ProjectionK,
    /// Project the sequence-major hidden state into value heads.
    ProjectionV,
    /// Compute grouped query-key dot products and apply the carried score scale.
    Scores,
    /// Apply independent causal row softmax to every `(group, head)` row.
    Softmax,
    /// Multiply grouped probabilities by values directly into sequence-major hidden storage. The
    /// output layout is explicit; this recipe does not request a later scatter or permutation.
    ContextSequenceMajor,
}

/// Attention facts with explicit head sharing, output strides, and optional decode geometry.
///
/// The constructor copies axes/layout/scale from the resolved ABI contract and derives strides for
/// the operation kind. Static validation checks positive axes/strides, the context hidden width,
/// and the optional decode partition; it does not rederive all strides, layout, or scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchedAttentionPlan {
    /// Operation family being materialized.
    pub kind: BatchedAttentionKind,
    /// Number of KV groups.
    pub kv_heads: u64,
    /// Query heads sharing each KV head (GQA mapping).
    pub q_per_kv: u64,
    /// Sequence extent of this operation; projection input rows, with one row denoting decode.
    pub seq: u64,
    /// Per-head feature width.
    pub head_dim: u64,
    /// Hidden-state width (used by projections and sequence-major context).
    pub hidden: u64,
    /// Packed weight layout for projection operations; `None` otherwise.
    pub layout: Option<crate::abi::PackedStorageLayout>,
    /// Explicit `NeoX` rotate-half projection mapping, when fused into Q/K.
    pub rotate_half: bool,
    /// Physical output strides in elements for the operation's logical view. Unused trailing axes
    /// have stride one; sequence-major context uses `[hidden, 1, 1, 1]`.
    pub output_strides: [u64; 4],
    /// IEEE-754 bits of the scale applied by scores before softmax.
    pub scale_bits: u32,
    /// Logical projection outputs computed by one 64-thread workgroup in decode mode. `Some(n)`
    /// requires `1 <= n <= 64` and `n` dividing 64. The constructor uses the shared projection
    /// dispatch constant for single-row Q/K/V only; `None` retains generic geometry. The launch
    /// must use `ceil(logical_outputs / n)` workgroups, not divide by 64; the logical output span
    /// is unchanged. Validation checks the partition but not the operation-kind tie.
    pub decode_outputs_per_workgroup: Option<u64>,
}

/// State-space-model convolution extents resolved from operand tensor dimensions.
///
/// The plan retains storage layout, not state data. Validation checks positive length, channels,
/// and kernel width; storage support and convolution details belong to the consumer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsmConv1dPlan {
    /// Sequence length.
    pub length: u64,
    /// Channel extent.
    pub channels: u64,
    /// Convolution kernel width.
    pub kernel_width: u64,
    /// Stored kernel/state layout.
    pub layout: crate::abi::PackedStorageLayout,
}

/// State-space-model linear recurrence and state-update extents.
///
/// This is distinct from [`CollectionKernelPlan::Scan`], the general prefix collective. Validation
/// checks positive sequence/state extents, not recurrence algebra or layout support.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsmScanPlan {
    /// Sequence length.
    pub length: u64,
    /// Recurrence state dimension.
    pub state_dim: u64,
    /// Stored state/weight layout.
    pub layout: crate::abi::PackedStorageLayout,
}

/// Declared distributed sum with captured term-body MIR and a portable tree-reduction floor.
///
/// `thread` retains the declaration and coordinate binders from lowering, rather than a recognized
/// source pattern. The term body and its local identities must stay coherent with that metadata.
/// The constructor receives a caller-supplied source length; it does not inspect a signature.
/// The caller must derive that length from the corresponding source resource. Validation checks
/// the tree floor and lane-width equality, not the captured term's binders or arithmetic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistributedSumPlan {
    /// The thread declaration facts: thread metadata, term-body MIR, and coordinate binders (the
    /// module lowering's captured term body).
    pub thread: crate::MirFilumReduceOp,
    /// True flat source length `K` (the source buffer's element count).
    pub length: u64,
    /// Workgroup lane count on `x` — equals the thread lane width `W`.
    pub workgroup_x: u32,
    /// Total partial-record count, one per workgroup: `ceil(length / workgroup_x)`.
    pub partials: u64,
    /// Shared-memory buffer the tree floor reduces through.
    pub shared_memory: SharedMemoryLayout,
    /// Ordered barrier schedule of the tree floor: the post-load barrier first, then one barrier
    /// after every tree halving step.
    pub barriers: Vec<BarrierPoint>,
    /// Zero-fill policy for tail elements beyond `length`.
    pub oob_padding: OobPaddingPolicy,
}

/// Exact contraction extents and scalar layouts recovered from operand tensor types.
///
/// The ABI dispatch contains only a tile grid, which cannot recover K or distinguish different tail
/// sizes. Construction therefore requires these facts from the same MIR scan and type context. A
/// promoted rank-1 right operand has `n == 1`; batch counts are derived separately from signature
/// resources.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatMulShapes {
    /// Left matrix rows `M`.
    pub m: u64,
    /// Contracted inner dimension `K` (left columns / right rows).
    pub k: u64,
    /// Right matrix columns `N` (one for a promoted rank-1 RHS).
    pub n: u64,
    /// Element layout of the left operand; dense tiles widen into f32.
    pub left_layout: MirScalarLayout,
    /// Element layout of the right operand; dense tiles widen into f32.
    pub right_layout: MirScalarLayout,
}

/// Dense matrix contraction with a canonical cooperative-tile body and optional fast paths.
///
/// The tiled body loads two `tile * tile` operand tiles, zero-fills out-of-bounds loads, publishes
/// them with a barrier, and accumulates the K-tile inner product. A second barrier prevents the
/// next load from overwriting tiles still being read. Output stores are guarded by M and N.
///
/// Constructors keep literal dimensions duplicated in `dims` and `m/k/n`; runtime construction uses
/// zero placeholders in `m/k/n`. Launch binding selects a runtime class without replacing those
/// placeholders; concrete extents remain in the call-site shapes. Static validation does not check
/// equality of duplicated literal extents. The ordinary workgroup equals the square tile; a
/// nonbatched one-row plan may instead use `(w, 1)` with a tile-multiple x width up to 64.
/// Admission and full target capability checks remain separate from validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatMulPlan {
    /// Whether the extents are compile-time literals or bound at run time.
    pub dims: MatMulDims,
    /// Literal left-row extent; zero is a placeholder when `dims` is runtime-bound.
    pub m: u64,
    /// Literal contracted extent; zero is a placeholder when `dims` is runtime-bound.
    pub k: u64,
    /// Literal right-column extent; zero is a placeholder when `dims` is runtime-bound.
    pub n: u64,
    /// Stored left-element layout; the canonical dense shared tiles accumulate in f32.
    pub left_layout: MirScalarLayout,
    /// Stored right-element layout; the canonical dense shared tiles accumulate in f32.
    pub right_layout: MirScalarLayout,
    /// Square tile edge; the contract dispatches one workgroup per `tile × tile` output tile.
    pub tile: u32,
    /// X-axis lanes: ordinarily `tile`, or a tile multiple up to 64 for a nonbatched one-row body.
    /// Positive launch geometry remains a caller obligation beyond this field's type.
    pub workgroup_x: u32,
    /// Y-axis lanes: ordinarily `tile`, or one for the nonbatched one-row exception.
    pub workgroup_y: u32,
    /// The two shared-memory operand tiles (`shared_a`, `shared_b`), each `tile × tile`.
    pub shared_memory: MatMulSharedMemory,
    /// Per-K-tile barrier schedule: the post-cooperative-load barrier first, then the
    /// post-inner-product-step barrier.
    pub barriers: Vec<BarrierPoint>,
    /// Logical padding policy for operand loads in partial tiles; physical loads still need guards.
    pub oob_padding: OobPaddingPolicy,
    /// Product of leading left-operand batch axes; one for an ordinary rank-2 product. Launch
    /// geometry folds a padded row-block for each batch into dispatch y.
    pub batch: u64,
    /// Product of leading right-operand batch axes; positive and a divisor of `batch`. Construction
    /// derives counts from signature resources. The right axes form a prefix of the left axes for
    /// grouped-query sharing; static validation checks counts, not that axis prefix.
    pub right_batch: u64,
    /// The right operand is a resident transposed view (`crate::resident_transpose`): the
    /// kernel binds the source parameter's physical `[N, K]` buffer and reads it out-major, so
    /// the call-site shape of that resource is the logical `[K, N]` reversed. Only a rank-2,
    /// unbatched product carries it; an emitter without an out-major right read must refuse it.
    pub right_transposed: bool,
}

/// Extent source and body class of a [`MatMulPlan`].
///
/// `CollectionKernelPlan::from_contract` constructs both literal and runtime forms. Runtime
/// construction starts with [`MatMulClass::Tiled`] and leaves the plan's scalar extent fields zero;
/// call-site shape binding supplies real extents rather than treating zeros as dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatMulDims {
    /// Compile-time contraction extents: `m` left rows, `k` contracted elements, `n` right columns.
    /// Constructors copy the same values into the containing plan's `m`, `k`, and `n` fields.
    Literal { m: u64, k: u64, n: u64 },
    /// Launch-bound extents with `class` selecting the body family. The class is a specialization
    /// choice, not a proof that runtime shapes have been checked.
    Runtime { class: MatMulClass },
}

/// Tensor extent known as a literal or bound through a launch-time shape resource.
///
/// A runtime extent is not a numeric zero or a guessed default. Consumers must retain the matching
/// `TensorAxisExtent` resource binding from the kernel signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanDim {
    /// A compile-time extent. Zero is representable and returned unchanged by [`Self::literal`];
    /// whether it is admissible depends on the containing recipe's validator.
    Literal(u64),
    /// Bound at launch from a `TensorAxisExtent` resource.
    Runtime,
}

impl PlanDim {
    /// Return `Some(extent)` for a literal, including zero, or `None` for a launch-bound extent.
    ///
    /// This accessor does not enforce positive dimensions.
    #[must_use]
    pub const fn literal(self) -> Option<u64> {
        match self {
            Self::Literal(value) => Some(value),
            Self::Runtime => None,
        }
    }

    /// Whether this dimension needs call-site shape binding rather than a literal value.
    ///
    /// This only tests the tag; it does not look up or validate a shape resource.
    #[must_use]
    pub const fn is_runtime(self) -> bool {
        matches!(self, Self::Runtime)
    }
}

/// Body family selected by literal or call-site contraction extents.
///
/// [`matmul_class_for_extents`] applies extent-only precedence; a class is not sufficient proof of
/// scalar layout, operand binding, workgroup, or target-specific fast-path compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatMulClass {
    /// `M == 1` one-row matrix-vector body; the selector checks this before `N == 1`.
    OneRow,
    /// `N == 1` direct matrix-vector body; selected after the one-row case has been excluded.
    Gemv,
    /// Cooperative SIMD-group matrix body, subject to separate layout and target admission.
    Simdgroup,
    /// Scalar cooperative-tile fallback when no extent-specialized body is selected.
    Tiled,
}

/// Literal or launch-bound rows for softmax and normalization recipes.
///
/// Runtime construction selects [`RowOpClass::Generic1D`] or [`RowOpClass::RowMapped`] according to
/// the result's MIR use, not only its dimensions, and carries the input's [`RowShape`]: the rank
/// and, for every axis, whether it is a literal or bound at launch. A shape with some literal axes
/// (`[4, T, 64]`) is a runtime plan whose literal axes stay literal. Any separate scalar width/row
/// fields may retain known literals while representing unavailable extents as zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowOpDims {
    /// Compile-time extents: `rows` is the product of leading axes (one at rank one), and `width`
    /// is the final axis. These numbers do not validate the accompanying tensor type.
    Literal { rows: u64, width: u64 },
    /// Launch-bound extents; `class` records the selected row-body family and `shape` the input's
    /// per-axis extents. Zero scalar placeholders elsewhere in the plan are unavailable values,
    /// not empty rows.
    Runtime { class: RowOpClass, shape: RowShape },
}

impl RowOpDims {
    /// The runtime form over `shape`.
    #[must_use]
    pub const fn runtime(class: RowOpClass, shape: RowShape) -> Self {
        Self::Runtime { class, shape }
    }

    /// The input's per-axis extents when they are launch-bound, `None` for a literal plan.
    #[must_use]
    pub const fn shape(&self) -> Option<&RowShape> {
        match self {
            Self::Runtime { shape, .. } => Some(shape),
            Self::Literal { .. } => None,
        }
    }
}

/// The highest tensor rank a row operation takes.
pub const ROW_OP_MAX_RANK: usize = 4;

/// The per-axis extents of a runtime row operation's input tensor, in axis order.
///
/// Each axis is a literal or launch-bound ([`PlanDim`]); the last axis is the row. A launch-bound
/// axis `k` is bound by the `TensorAxisExtent { tensor_binding: <input>, axis: k }` resource of the
/// kernel signature, which carries a resource for each launch-bound axis and none for a literal
/// one, so the rank is the plan's to state: the signature's extents alone do not say it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowShape {
    rank: u8,
    axes: [PlanDim; ROW_OP_MAX_RANK],
}

impl RowShape {
    /// The shape of `axes`, or `None` for rank zero or above [`ROW_OP_MAX_RANK`].
    #[must_use]
    pub fn new(axes: &[PlanDim]) -> Option<Self> {
        if axes.is_empty() || axes.len() > ROW_OP_MAX_RANK {
            return None;
        }
        let mut stored = [PlanDim::Literal(0); ROW_OP_MAX_RANK];
        stored[..axes.len()].copy_from_slice(axes);
        Some(Self {
            rank: u8::try_from(axes.len()).ok()?,
            axes: stored,
        })
    }

    /// A shape of `rank` launch-bound axes, or `None` for rank zero or above [`ROW_OP_MAX_RANK`].
    #[must_use]
    pub fn all_runtime(rank: usize) -> Option<Self> {
        Self::new(&vec![PlanDim::Runtime; rank])
    }

    /// The axes, outermost first.
    #[must_use]
    pub fn axes(&self) -> &[PlanDim] {
        &self.axes[..usize::from(self.rank)]
    }

    /// The tensor rank.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank as usize
    }

    /// The last axis, the row width.
    #[must_use]
    pub fn width(&self) -> PlanDim {
        self.axes[usize::from(self.rank) - 1]
    }

    /// The launch-bound axes, in order.
    pub fn runtime_axes(&self) -> impl Iterator<Item = u32> + '_ {
        self.axes()
            .iter()
            .enumerate()
            .filter(|(_, dim)| dim.is_runtime())
            .filter_map(|(axis, _)| u32::try_from(axis).ok())
    }
}

/// The precision a row operation computes in: `f64` for an `f64` tensor, `f32` for every other
/// float element (a narrower element widens to `f32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputePrecision {
    F32,
    F64,
}

/// A normalization's epsilon as the plan holds it.
///
/// A literal is rounded once, to the program's [`ComputePrecision`]: an `f64` program keeps the
/// call's value, an `f32` program holds it rounded to `f32`. Every route reads this value, so
/// routes agree; none rounds it again to a narrower type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanEpsilon {
    /// A scalar MIR operand bound at launch.
    Dynamic,
    /// A literal in `f32`, as bits.
    F32(u32),
    /// A literal in `f64`, as bits.
    F64(u64),
}

impl PlanEpsilon {
    /// The literal `value` in `precision`, rounded once. No admission check: finite and positive
    /// are the recipe's.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "an f32 program computes with the epsilon rounded once to f32"
    )]
    pub fn literal(value: f64, precision: ComputePrecision) -> Self {
        match precision {
            ComputePrecision::F32 => Self::F32((value as f32).to_bits()),
            ComputePrecision::F64 => Self::F64(value.to_bits()),
        }
    }

    /// The literal widened exactly to `f64`, or `None` for a dynamic epsilon.
    #[must_use]
    pub fn value(self) -> Option<f64> {
        match self {
            Self::Dynamic => None,
            Self::F32(bits) => Some(f64::from(f32::from_bits(bits))),
            Self::F64(bits) => Some(f64::from_bits(bits)),
        }
    }

    /// Whether the epsilon is a scalar operand rather than a literal.
    #[must_use]
    pub const fn is_dynamic(self) -> bool {
        matches!(self, Self::Dynamic)
    }
}

/// Row-operation body families carried beside runtime extents.
///
/// Construction in `build.rs` distinguishes a direct, only-returned output from generic uses before
/// choosing row-mapped versus generic form. [`RowReductionFacts`] and its admission helpers
/// describe the separate width-dependent reduction geometry; these tags alone do not establish
/// which body a target implements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowOpClass {
    /// Flat one-thread-per-element body.
    Generic1D,
    /// One workgroup per row tree reduction.
    RowReduction,
    /// Row-mapped flat body (guards `if o < rows`).
    RowMapped,
}

/// The two shared-memory operand tiles of the tiled-matmul recipe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatMulSharedMemory {
    /// Left-matrix tile (`A[row][k_start + tx]`), `tile × tile` slots.
    pub shared_a: SharedMemoryLayout,
    /// Right-matrix tile (`B[k_start + ty][col]`), `tile × tile` slots.
    pub shared_b: SharedMemoryLayout,
}

/// Largest output-column extent admitted by the simdgroup matmul extent gate.
///
/// Wider contractions retain another body family; this policy cap is not a device hardware limit.
pub const SIMDGROUP_MATMUL_MAX_N: u64 = 8192;

/// Facts of a simdgroup override of the ordinary dense matmul recipe.
///
/// The override preserves the recipe and ABI; it is not another [`CollectionKernelPlan`] variant.
/// Its tiling and threadgroup-memory sizes belong to the target emitter. These facts do not
/// certify emitter-local operand windows or target feature support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimdgroupMatMulFacts {
    /// Exact `k / tile` slice count; admission excludes a partial final K tile.
    pub k_tiles: u64,
}

/// Return plan-level admission facts for a simdgroup dense-matmul override.
///
/// Requires canonical tile/workgroup geometry, `batch == 1`, f32 operands, `m > 1`, nonzero K that
/// is a tile multiple, and N at or below [`SIMDGROUP_MATMUL_MAX_N`]. `None` declines the override
/// without rejecting the base recipe. The caller must first validate the literal plan; this helper
/// reads `m/k/n`, not `dims`, and does not check `right_batch` or operand windows.
///
/// Unlike [`matmul_class_for_extents`], this gate does not require N to be a multiple of four. Any
/// additional vector-load alignment and binding restrictions are the consumer's responsibility;
/// complete target admission is not verified in this module.
#[must_use]
pub fn simdgroup_matmul_admission(plan: &MatMulPlan) -> Option<SimdgroupMatMulFacts> {
    if plan.tile != MATMUL_TILE
        || plan.workgroup_x != MATMUL_TILE
        || plan.workgroup_y != MATMUL_TILE
        || plan.batch != 1
        || plan.left_layout != MirScalarLayout::F32
        || plan.right_layout != MirScalarLayout::F32
        || !simdgroup_extents_admitted(plan.m, plan.k, plan.n)
    {
        return None;
    }
    Some(SimdgroupMatMulFacts {
        k_tiles: plan.k / u64::from(plan.tile),
    })
}

/// Share the multi-row, nonzero tile-multiple K, and capped-N tests.
///
/// This extent-only predicate intentionally says nothing about layout or workgroups. The class
/// selector additionally requires a four-column multiple, whereas plan-level admission does not.
fn simdgroup_extents_admitted(m: u64, k: u64, n: u64) -> bool {
    let tile = u64::from(MATMUL_TILE);
    m > 1 && k != 0 && k.is_multiple_of(tile) && n <= SIMDGROUP_MATMUL_MAX_N
}

/// Choose a body family from contraction extents without validating a plan.
///
/// Returns `None` for `k == 1`, whose outer-product specialization remains literal-only. Otherwise
/// precedence is `m == 1` (one-row), then `n == 1` (GEMV), then simdgroup extent admission plus
/// four-column alignment, then tiled. Zero extents are not rejected here; callers must establish
/// valid bound dimensions, layouts, and resource bindings separately.
#[must_use]
pub fn matmul_class_for_extents(m: u64, k: u64, n: u64) -> Option<MatMulClass> {
    if k == 1 {
        return None;
    }
    Some(if m == 1 {
        MatMulClass::OneRow
    } else if n == 1 {
        MatMulClass::Gemv
    } else if simdgroup_extents_admitted(m, k, n) && n.is_multiple_of(4) {
        MatMulClass::Simdgroup
    } else {
        MatMulClass::Tiled
    })
}

/// Flat-tensor reduction into one partial per workgroup.
///
/// Each lane folds a grid-stride sequence, then the workgroup combines its partials through a
/// power-of-two halving tree. The canonical constructor allocates one f32 shared slot per lane,
/// starts the barrier schedule with the cooperative-load phase, and adds one barrier per tree step.
/// Each workgroup writes its own partial slot; mean divides each partial by the true `length`, not
/// by the workgroup width, so summing partials yields the mean.
///
/// Validation requires positive length, power-of-two workgroup, the expected partial count, barrier
/// phase coverage, and a per-buffer memory ceiling. It does not enforce the constructor's
/// slot-count/element-width convention. Consumers must still guard real loads and use the
/// operator's identity for inactive lanes rather than assuming zero is correct for all operators.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReductionPlan {
    /// Combine operator; mean scales by the true tensor length, while extrema need their own
    /// identities.
    pub op: ReduceOp,
    /// Positive flat source-element count, independent of the number of workgroup lanes.
    pub length: u64,
    /// Power-of-two workgroup lane count, from `reduction_workgroup_x()` (the contract resolves it;
    /// the plan copies it).
    pub workgroup_x: u32,
    /// Output partial records, exactly `ceil(length / workgroup_x)` for the canonical grid.
    pub partials: u64,
    /// Shared-memory buffer the tree reduces through.
    pub shared_memory: SharedMemoryLayout,
    /// Ordered barrier schedule: the post-load barrier first, then one barrier after every tree
    /// halving step.
    pub barriers: Vec<BarrierPoint>,
    /// Logical padding policy for positions beyond the source; no physical out-of-bounds load is
    /// allowed.
    pub oob_padding: OobPaddingPolicy,
}

/// Reduction combination operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    /// Plain accumulation.
    Sum,
    /// Accumulation divided by the true tensor length.
    Mean,
    /// Maximum fold over the tensor elements.
    Max,
    /// Minimum fold over the tensor elements.
    Min,
}

/// Copy a rank-2 `[m, n]` matrix into `[n, m]`, optionally repeated across batches.
///
/// Within a batch, output flat index `k` reads input `(k % m) * n + k / m`. Each in-range output
/// thread owns one element; over-launched threads must be guarded. No shared memory or barriers are
/// needed. Validation checks positive dimensions/workgroup and the carried dispatch extent using
/// saturating products, not a checked proof that the full product is representable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransposePlan {
    /// Source rows `M` (output columns).
    pub m: u64,
    /// Source columns `N` (output rows).
    pub n: u64,
    /// Workgroup lane count on `x` (the elementwise-style 1D contract applied by
    /// [`CollectionOpContract::Transpose`]).
    pub workgroup_x: u32,
    /// Logical output-element count: `m * n`, or `batch * m * n` when `batched` is present.
    pub dispatch_x: u64,
    /// Leading-axis batch count, or `None` for an ordinary rank-2 transpose. `Some(batch)` must be
    /// positive and contributes to the carried dispatch extent.
    pub batched: Option<u64>,
}

/// Logical shared-memory buffer shape, independent of target declaration syntax.
///
/// The validator multiplies slot count by element width with saturation and compares each buffer
/// against [`WORKGROUP_SHARED_MEMORY_LIMIT_BYTES`]. Neither a nonempty/unique name nor a positive
/// width/count is established by that check alone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedMemoryLayout {
    /// Bytes per slot; canonical f32 constructors use four.
    pub element_byte_width: usize,
    /// Number of slots (workgroup lanes for the reduction recipe).
    pub slot_count: u32,
    /// Logical buffer name — backends map to target syntax.
    pub buffer_name: String,
}

/// Logical workgroup barrier following a recipe phase.
///
/// A load/reduction barrier publishes writes; an inner-product barrier instead prevents overwriting
/// tile storage until all lanes have finished their reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BarrierPoint {
    /// Phase whose writes or read completion the barrier orders before subsequent work.
    pub after: BarrierPhase,
}

/// Recipe phase after which a workgroup-wide barrier is required.
///
/// Emitters must place barriers in uniform control flow: a phase tag does not justify a barrier
/// inside a divergent per-element guard. These are logical program points, not target opcodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarrierPhase {
    /// After the cooperative load, before any shared-memory read.
    SharedMemoryLoad,
    /// After each tree halving step.
    ReductionStep,
    /// After the inner product over one K tile: every lane has finished reading
    /// `shared_a`/`shared_b`, so the next K tile's cooperative load may overwrite them.
    InnerProductStep,
}

/// Padding rule for logical out-of-bounds loads in collection recipes.
///
/// The body must guard physical accesses; this tag does not make an actual out-of-bounds read safe.
/// For reductions, padding and the combine operator's inactive-lane identity are distinct concerns.
/// A grid-stride loop may avoid padded reads altogether.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OobPaddingPolicy {
    /// Logically return zero for element indices at or beyond `length`, without a physical read.
    ZeroFill,
}

impl OobPaddingPolicy {
    /// Whether `index` lies in the logical padding range for a tensor of `length` elements.
    ///
    /// With [`Self::ZeroFill`], returns `index >= length`, including every index when length is
    /// zero. `false` denotes a real-element position, not proof that any particular buffer can be
    /// accessed; no buffer access or dispatch-coverage check occurs.
    #[must_use]
    pub fn covers(&self, index: u64, length: u64) -> bool {
        match self {
            Self::ZeroFill => index >= length,
        }
    }
}
