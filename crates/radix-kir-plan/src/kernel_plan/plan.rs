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

use radix_mir::MirScalarLayout;
#[allow(unused_imports)] // intra-doc links only; the plan pass lives in build.rs
use radix_mir::abi::CollectionOpContract;
use radix_mir::abi::recipe_shape::PlanEpsilon;

/// One factor of a whole-head lane grid, independent of any output shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneGridAxis {
    /// Statically known extent, including an empty zero-origin range.
    Literal(u32),
    /// An axis of a storage-buffer parameter, optionally extended by one for
    /// an inclusive zero-origin range over that size.
    Tensor {
        resource: usize,
        axis: u8,
        inclusive: bool,
    },
}

/// Kernel admission vocabulary owned by [`radix_mir::abi::kernel_vocabulary`], re-exported here and
/// through [`crate::kernel_plan`] for the plan builders and their consumers.
pub use radix_mir::abi::kernel_vocabulary::{
    BatchedAttentionKind, DECODE_GEMV_SELECTION_ENABLED, GRID_REDUCE_PARTIALS_CAP,
    GRID_REDUCE_WORKGROUP, GridReducePartialLayout, MATMUL_TILE, ROW_REDUCTION_WORKGROUP_X,
    RowReductionFacts, TRANSPOSE_WORKGROUP_X, causal_softmax_row_reduction_admission,
    layernorm_row_reduction_admission, rmsnorm_row_reduction_admission,
};

/// Conservative 32 KiB ceiling used by static shared-memory checks.
///
/// This is not a queried device capability. The current validator applies the ceiling to each
/// buffer separately, not to the combined allocation of all buffers in a workgroup.
pub const WORKGROUP_SHARED_MEMORY_LIMIT_BYTES: u64 = 32 * 1024;

/// Bytes in one f32 shared-memory slot used by the canonical tree and matmul constructors.
pub const F32_ELEMENT_BYTE_WIDTH: usize = 4;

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
    SharedInputGemv(radix_mir::shared_gemv::SharedInputGemvPlan),
    /// Grid-stride partial fold followed by a workgroup tree; see [`ReductionPlan`].
    TreeReduction(ReductionPlan),
    /// Copy with a rank-2 index remap, optionally repeated across batches; see [`TransposePlan`].
    Transpose(TransposePlan),
    /// Materialize a statically resolved axis permutation in logical output order.
    Permute(PermutePlan),
    /// Sum over one resolved tensor axis; see [`AxisReductionPlan`].
    AxisReduction(AxisReductionPlan),
    /// Numerically stable last-axis softmax, optionally batched and masked; see [`RowSoftmaxPlan`].
    RowSoftmax(RowSoftmaxPlan),
    /// Row mean/variance normalization with epsilon and optional affine operands; see
    /// [`LayerNormalizationPlan`].
    LayerNormalization(LayerNormalizationPlan),
    /// Select table rows by an id vector, producing `[id_count, table_cols]`; see [`GatherPlan`].
    Gather(GatherPlan),
    /// Accumulate update rows into a result by table-row id: IDs `[T]`, updates `[T, D]`, result
    /// `[V, D]`. The typed facts drive the two-stage scatter-add recipe; see [`ScatterAddPlan`].
    ScatterAdd(ScatterAddPlan),
    /// Gather or deterministic scatter along a static axis.
    Indexed(super::IndexedPlan),
    /// Normalize by root mean square and multiply by gamma; see [`RmsNormalizationPlan`].
    RmsNormalization(RmsNormalizationPlan),
    /// Rotary position embedding with an explicit angle-table operand; see [`RopePlan`].
    Rope(RopePlan),
    /// Stable row softmax with zero probability above the diagonal; see
    /// [`CausalMaskedSoftmaxPlan`].
    CausalMaskedSoftmax(CausalMaskedSoftmaxPlan),
    /// Categorical cross-entropy: stable per-row loss partials over equal-shaped rank-1/rank-2
    /// logits and targets, reduced across rows to one scalar; see [`CruxEntropiaPlan`].
    CruxEntropia(CruxEntropiaPlan),
    /// Fused integer-target loss or logits-only cotangent.
    IntegerCrossEntropy(IntegerCrossEntropyPlan),
    /// Strided log-sum-exp or its reverse rule over a single axis.
    LogSumExp(LogSumExpPlan),
    /// Per-slice top-k selection along one static axis producing values and `u32` indices.
    Topk(TopkPlan),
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
    /// One thread per source element, unless a nested reduction or authored group region
    /// selects a cooperative launch (see `nested_workgroup` and `group_outer_axes`).
    ///
    /// The generic 1D launch covers the product of the source's bound extents; the body carries a
    /// `Lane` builtin parameter. Construction requires a positive rank and a written tensor;
    /// static plan validation checks a group rank but not the written tensor. A nested reduction assigns one
    /// workgroup to each outer coordinate.
    ///
    /// - `source_resource`: source ordinal among storage buffers in signature binding order,
    ///   not the first read buffer by convention and not the numeric binding itself.
    /// - `rank`: number of axes in that source's shape, checked against the call-site shape
    ///   during launch binding.
    /// - `nested_workgroup`: lane width of a `thread` reduce nested in the lane region's body.
    ///   `Some` replaces the one-thread-per-element launch with one cooperative workgroup per
    ///   outer coordinate. `group_x()` selects the outer lane position, a uniform guard excludes
    ///   surplus workgroups, and buffer stores are guarded to thread zero. Each site emits one
    ///   whole-source `FoldOrder::defined(width)` fold: workgroup scope on GPU, serial on CPU
    ///   with the same defined order. Element-only terms use the source cell; pure function
    ///   helpers can inline. Other helpers run before the fold into per-outer-coordinate scratch,
    ///   with thread-zero scratch writes and a GPU barrier. Helpers can take captures, guarded
    ///   row-major coordinates over runtime extents, and `source[j]`; rank-zero sources use bound
    ///   source extents. Helper faults are reported, not refused merely because they can fault.
    ///   Empty/coalesce behavior, ordered combine (a number beats NaN and the earlier value wins
    ///   a tie), exact integer/count results, and current operation support are preserved. Grouped
    ///   sites, nonempty inline MIR term bodies, no-site plans, spanned launches, read/write
    ///   aliasing, and non-uniform cooperative control are refused; higher-rank tuple-coordinate
    ///   arg reductions are also refused.
    /// - `group_outer_axes`: authored `thread group` region marker; `Some(G)` records that
    ///   the launch is cooperative — one workgroup per outer coordinate of the source prefix
    ///   of length `G` at `GRID_REDUCE_WORKGROUP`, a workgroup-uniform body and thread-0 store guards —
    ///   instead of one thread per element. `None` is an ordinary lane (or nested-reduce) grid;
    ///   the value must be in `1..=rank` and never combine with `nested_workgroup`, both checked at
    ///   plan admission.
    LaneGrid {
        /// Source storage ordinal, or `None` when `head_axes` describe a source-free domain.
        source_resource: Option<usize>,
        rank: u8,
        nested_workgroup: Option<u32>,
        group_outer_axes: Option<u8>,
        /// For a whole head, one factor per axis in outer-to-inner order.
        /// Empty uses the original single-tensor domain described above.
        head_axes: Vec<LaneGridAxis>,
    },
    /// Sequential kernel with exactly one thread and no `Lane` builtin or over-launch guard. A
    /// tensor written by the body may also be read by that same sequential body.
    SingleLane,
    /// Whole-grid reduction with dispatcher-owned partial scratch.
    ///
    /// The two-stage form folds the source into partials, then combines them and stores the
    /// result. A single-pass form combines the partials in the last workgroup. The source is the
    /// tensor named by the MIR reduction node or an explicit source-free virtual domain. Static validation checks
    /// workgroup width, capacity, and group/slot products; source identity/rank, group extent
    /// positivity, and summary-layout coherence remain construction/launch obligations.
    GridReduce {
        /// Reduced tensor resource, absent for a virtual space domain.
        source_resource: Option<usize>,
        /// Concrete bounding extents of a source-free virtual space.
        virtual_extents: Option<Vec<u64>>,
        /// Name of the device-written presence cell for an optional result.
        result_presence: Option<String>,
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
    pub projection: radix_mir::abi::ReducedProjection,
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
    /// The literal scale of the additive-mask idiom's scores: the row kernel loads
    /// `scores[k] * scale + mask[k mod count]` in one launch. Recognized only from a
    /// `TensorMul` of one score buffer and one float literal producing the addition's
    /// scores in the same kernel body; `None` loads the scores buffer as-is. The literal
    /// is `F32` bits when the constant is exactly an `f32` (same value in either
    /// program precision) and `F64` bits otherwise; the body rounds it once to the
    /// compute type, matching the staged elementwise form's arithmetic.
    pub scale: Option<RowSoftmaxScale>,
}

/// A literal input scale of the additive-mask idiom, held as bits: the row kernel computes
/// `scores[k] * scale + mask[k mod count]` on its load instead of reading a buffer the
/// elementwise prefix wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowSoftmaxScale {
    /// The literal is exactly an `f32`; its `f32` bits (the same value an `f64` program reads).
    F32(u32),
    /// The literal needs `f64`; its `f64` bits, which the body rounds once to the compute type.
    F64(u64),
}

impl RowSoftmaxScale {
    /// The literal as `f64`, exact in both precisions' storage.
    #[must_use]
    pub fn value(self) -> f64 {
        match self {
            Self::F32(bits) => f64::from(f32::from_bits(bits)),
            Self::F64(bits) => f64::from_bits(bits),
        }
    }

    /// A scale literal that is exactly an `f32`, or `F64` bits of the value otherwise.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "an f32-exact literal keeps its value; the f32 narrowing is the check"
    )]
    pub fn of(value: f64) -> Self {
        let narrowed = value as f32;
        if narrowed as f64 == value {
            Self::F32(narrowed.to_bits())
        } else {
            Self::F64(value.to_bits())
        }
    }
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

/// Categorical cross-entropy over equal-shaped rank-1/rank-2 logits and targets:
/// per row, a numerically stable softmax of the logits followed by the
/// epsilon-aware row loss `-sum(target * ln(softmax + epsilon))`; the row
/// partials reduce across rows (mean over rows) to the one-element scalar
/// result. The epsilon is the recipe's own literal, rounded once to the
/// program's precision; there is no dynamic-epsilon form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CruxEntropiaPlan {
    /// Whether the extents are compile-time literals or bound at run time.
    pub dims: RowOpDims,
    /// The recipe's epsilon, a positive literal in the receiver's precision.
    pub epsilon: PlanEpsilon,
}

/// Static dimensions and operand layout for the fused integer-target recipe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegerCrossEntropyPlan {
    pub rows: u32,
    pub width: u32,
    pub ids: radix_kir::ScalarType,
    pub weighted: bool,
    pub vjp: bool,
}

/// Selection along an axis of a table flattened as `[outer, table_rows, table_cols]`.
///
/// The flattened result is `[outer, id_count, table_cols]`. Construction cross-checks
/// resource counts and shape facts. IDs are bounds-checked by the consuming body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatherPlan {
    /// Product of the dimensions before the selected axis.
    pub outer: u64,
    /// Selected source axis.
    pub axis: u8,
    /// Table row extent `V`; runtime values are bound through the corresponding shape resource.
    pub table_rows: PlanDim,
    /// Table columns `D` (the row width; also the output row width).
    pub table_cols: PlanDim,
    /// Id-vector length `T` (the output row count).
    pub id_count: PlanDim,
}

/// Typed shape and element-layout facts for scatter-add: IDs `[T]`, updates `[T, D]`,
/// and result `[V, D]`. Recipe admission re-derives it from the same typed facts the lowering reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScatterAddPlan {
    /// Number of IDs, paired with the update row count. A literal zero is a valid empty update.
    pub id_count: PlanDim,
    /// Number of update rows, paired with `id_count`.
    pub update_rows: PlanDim,
    /// Update width, paired with the result width.
    pub update_cols: PlanDim,
    /// Destination/result row count, including an empty destination.
    pub result_rows: PlanDim,
    /// Destination/result width, paired with the update width.
    pub result_cols: PlanDim,
    /// IDs use an i32 or u32 carrier; signed bounds must be checked by the eventual lowering.
    pub ids_layout: radix_mir::MirScalarLayout,
    /// Updates and result must share this supported floating-point carrier.
    pub element_layout: radix_mir::MirScalarLayout,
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
    /// Non-negative position constant retained from the MIR call, or a launch-bound scalar operand
    /// (Gradus decode passes the current token position). Per-row construction takes angles from
    /// the explicit rank-3 table; consumer use of this value in that mode is not verified here.
    pub pos: PlanDim,
    /// Rotated width: a literal const (positive and even) or a launch-bound scalar operand. A
    /// literal must not exceed `width`; the launch re-checks a bound value.
    pub dim: PlanDim,
    /// Row width (the last-axis extent; elements beyond `dim` preserved), literal or bound through
    /// the input's `TensorAxisExtent` resource.
    pub width: PlanDim,
    /// Whether each row uses its own position from the explicit angle table. The current
    /// constructor always sets this to `true` and accepts `[rows, dim/2, 3]` tables. `false` is
    /// representable, but construction of single-position mode is not implemented.
    pub per_row: bool,
    /// Per-row table row count, literal or bound at launch; zero denotes no per-row count in the
    /// representable single-position mode.
    pub rows: PlanDim,
    /// Pairing selected by the MIR operation: `true` for `TensorRopeHalf`, `false` for `TensorRope`
    /// consecutive pairs. It is not inferred from model or resource names.
    pub rotate_half: bool,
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
    pub layout: radix_mir::abi::PackedStorageLayout,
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
/// requires tile/workgroup coupling but does not impose the quantized matmul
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
    pub layout: radix_mir::abi::PackedStorageLayout,
    /// Square tile edge (same grid as [`MatMulPlan`]).
    pub tile: u32,
    /// Workgroup lane count on `x`; must equal `tile`.
    pub workgroup_x: u32,
    /// Workgroup lane count on `y`; must equal `tile`.
    pub workgroup_y: u32,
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
    pub layout: Option<radix_mir::abi::PackedStorageLayout>,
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
/// The plan retains storage layout, not state data. Validation requires a positive kernel width;
/// storage support and convolution details belong to the consumer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsmConv1dPlan {
    /// Sequence length.
    pub length: u64,
    /// Channel extent.
    pub channels: u64,
    /// Convolution kernel width.
    pub kernel_width: u64,
    /// Stored kernel/state layout.
    pub layout: radix_mir::abi::PackedStorageLayout,
}

/// State-space-model linear recurrence and state-update extents.
///
/// This is distinct from [`CollectionKernelPlan::Scan`], the general prefix collective. Validation
/// permits empty sequence/state extents; it does not check recurrence algebra or layout support.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsmScanPlan {
    /// Sequence length.
    pub length: u64,
    /// Recurrence state dimension.
    pub state_dim: u64,
    /// Stored state/weight layout.
    pub layout: radix_mir::abi::PackedStorageLayout,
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
    pub thread: radix_mir::MirFilumReduceOp,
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
/// placeholders; concrete extents remain in the call-site shapes. Static validation checks
/// equality of duplicated literal extents for empty outputs. The ordinary workgroup equals the square tile; a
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
    /// Product of the result's leading batch axes — the longer operand prefix's product
    /// (`max(left, right)`); one for an ordinary rank-2 product. Launch geometry folds a padded
    /// row-block for each batch into dispatch y.
    pub batch: u64,
    /// Product of leading right-operand batch axes; positive, and divides `batch` (since `batch`
    /// stores `max(left, right)`). Construction derives counts from signature resources and checks
    /// raw operand divisibility symmetrically. One operand's batch axes are a prefix of the
    /// other's for grouped-query sharing; static validation checks stored counts, not that axis
    /// prefix.
    pub right_batch: u64,
    /// The right operand is a resident transposed view (`radix_mir::resident_transpose`): the
    /// kernel binds the source parameter's physical `[N, K]` buffer and reads it out-major, so
    /// the call-site shape of that resource is the logical `[K, N]` reversed. Only a rank-2,
    /// unbatched product carries it; an emitter without an out-major right read must refuse it.
    pub right_transposed: bool,
    /// Static right operand view admitted from the MIR permutation chain.
    pub right_view: Option<MatMulRightView>,
}

/// The original dense backing and logical element layout of a strided product operand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatMulRightView {
    pub source: radix_mir::MirLocalId,
    pub backing_dims: Vec<u64>,
    pub view: radix_mir::MirStridedView,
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
/// Within a batch, output flat index `k` reads input `(k % m) * n + k / m`. The scalar contract
/// gives each in-range output thread one element, and over-launched threads must be guarded. A
/// target whose [`Feature::WorkgroupBarrier`] and [`Feature::SharedMemory`] lower a 32×33 f32 tile
/// reads a 32×32 tile coalesced into shared memory, barriers, and writes it coalesced transposed;
/// that launch is a literal 32×8 workgroup per tile — one workgroup per `[tile columns, tile rows,
/// batch heads]` grid slot, four tile rows per lane — and guards every load and store at the tile
/// edges. Validation permits empty extents, requires a positive workgroup, and checks the
/// carried dispatch extent with saturating arithmetic.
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
    /// Leading-axis batch count, or `None` for an ordinary rank-2 transpose. It contributes to
    /// the carried dispatch extent.
    pub batched: Option<u64>,
}

/// A linear copy from a contiguous source through a resolved axis map.
/// `map[j]` names the source axis corresponding to output axis `j`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PermutePlan {
    /// Source extents in physical row-major order.
    pub dims: Vec<u64>,
    /// Output-axis to source-axis mapping.
    pub map: Vec<u8>,
    /// Total number of source and output elements.
    pub elements: u64,
    /// Linear workgroup width.
    pub workgroup: u32,
}

impl ReductionPlan {
    /// The partial count the canonical grid produces for a launch-time `length`.
    ///
    /// A launch-bound plan cannot carry this count: the length is a launch-time extent, and the
    /// runtime-shaped marker is not a count. This is the same derivation the literal contract
    /// uses, `ceil(length / workgroup_x)`, so a launch-time count matches the literal plan at the
    /// same length precisely when `workgroup_x` does. The caller supplies the width; the
    /// launch-bound contract fixes it at the reduction maximum.
    #[must_use]
    pub fn partials_for_length(length: u64, workgroup_x: u32) -> u64 {
        radix_mir::abi::kernel_vocabulary::reduction_partials_for_length(length, workgroup_x)
    }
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

/// Row-major geometry for a static-axis f32 log-sum-exp.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogSumExpPlan {
    /// Full input axes in row-major order.
    pub dims: Vec<u64>,
    pub axis: u64,
    pub outer: u32,
    pub width: u32,
    pub inner: u32,
    pub vjp: bool,
}

impl LogSumExpPlan {
    pub(crate) fn for_shape(dims: Vec<u64>, axis: u64, vjp: bool) -> Option<Self> {
        let (outer, width, inner) = Self::geometry(&dims, axis)?;
        let plan = Self {
            dims,
            axis,
            outer,
            width,
            inner,
            vjp,
        };
        plan.counts()?;
        Some(plan)
    }

    fn geometry(dims: &[u64], axis: u64) -> Option<(u32, u32, u32)> {
        let k = usize::try_from(axis).ok()?;
        let width = *dims.get(k)?;
        let product = |dims: &[u64]| dims.iter().copied().try_fold(1_u64, u64::checked_mul);
        Some((
            u32::try_from(product(&dims[..k])?).ok()?,
            u32::try_from(width).ok()?,
            u32::try_from(product(&dims[k + 1..])?).ok()?,
        ))
    }

    /// Return the checked reduced and full element counts, respectively.
    #[doc(hidden)]
    pub fn counts(&self) -> Option<(u32, u64)> {
        if Self::geometry(&self.dims, self.axis)? != (self.outer, self.width, self.inner) {
            return None;
        }
        let rows = self.outer.checked_mul(self.inner)?;
        let total = u64::from(rows) * u64::from(self.width);
        (self.width != 0 && i64::try_from(total).is_ok()).then_some((rows, total))
    }
}

/// Per-slice tensor ordering along one axis.
///
/// Fixed positive counts require a static selected extent. Full-axis selection
/// returns indices only and can resolve its selected extent at runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopkPlan {
    /// Full input axes in row-major order.
    pub dims: Vec<PlanDim>,
    /// Zero-based selected axis index (`0 <= axis < dims.len()`).
    pub axis: u64,
    /// Fixed-count selection or the complete selected axis.
    pub selection: radix_mir::abi::recipe_shape::TopkSelection,
    /// Selection direction (`true` = descending, `false` = ascending).
    pub descending: bool,
    /// Return only the index permutation rather than the top-k pair.
    pub indices_only: bool,
}

impl TopkPlan {
    /// Validate retained structural invariants of this selection plan.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let Ok(axis) = usize::try_from(self.axis) else {
            return false;
        };
        let Some(&selected) = self.dims.get(axis) else {
            return false;
        };
        use radix_mir::abi::recipe_shape::TopkSelection;
        match self.selection {
            TopkSelection::FullAxis => {
                if !self.indices_only {
                    return false;
                }
                if let PlanDim::Literal(extent) = selected
                    && extent > 0
                    && extent - 1 > u64::from(u32::MAX)
                {
                    return false;
                }
            }
            TopkSelection::Fixed(k) => {
                if self.indices_only && selected != PlanDim::Literal(k) {
                    return false;
                }
                if k > 0 {
                    let PlanDim::Literal(extent) = selected else {
                        return false;
                    };
                    if k > extent || extent == 0 || extent - 1 > u64::from(u32::MAX) {
                        return false;
                    }
                }
            }
        }
        let mut literal_in = 1_u64;
        let mut literal_out = 1_u64;
        for (i, &dim) in self.dims.iter().enumerate() {
            if let PlanDim::Literal(v) = dim {
                let Some(next_in) = literal_in.checked_mul(v) else {
                    return false;
                };
                literal_in = next_in;
            }
            let out_dim = if i == axis {
                match self.selection {
                    TopkSelection::Fixed(k) => PlanDim::Literal(k),
                    TopkSelection::FullAxis => dim,
                }
            } else {
                dim
            };
            if let PlanDim::Literal(v) = out_dim {
                let Some(next_out) = literal_out.checked_mul(v) else {
                    return false;
                };
                literal_out = next_out;
            }
        }
        true
    }

    /// Whether the output volume is statically known to be zero (`k == 0` or any
    /// unselected dimension is literally zero).
    #[must_use]
    pub fn is_zero_volume(&self) -> bool {
        if matches!(
            self.selection,
            radix_mir::abi::recipe_shape::TopkSelection::Fixed(0)
        ) {
            return true;
        }
        let Ok(axis) = usize::try_from(self.axis) else {
            return false;
        };
        self.dims.iter().enumerate().any(|(i, dim)| {
            (i != axis
                || matches!(
                    self.selection,
                    radix_mir::abi::recipe_shape::TopkSelection::FullAxis
                ))
                && *dim == PlanDim::Literal(0)
        })
    }

    /// Checked literal `(outer, width, inner)` when every dimension is statically known.
    #[must_use]
    pub fn literal_geometry(&self) -> Option<(u64, u64, u64)> {
        let axis = usize::try_from(self.axis).ok()?;
        let PlanDim::Literal(width) = *self.dims.get(axis)? else {
            return None;
        };
        let mut outer = 1_u64;
        for dim in &self.dims[..axis] {
            let PlanDim::Literal(v) = *dim else {
                return None;
            };
            outer = outer.checked_mul(v)?;
        }
        let mut inner = 1_u64;
        for dim in &self.dims[axis + 1..] {
            let PlanDim::Literal(v) = *dim else {
                return None;
            };
            inner = inner.checked_mul(v)?;
        }
        Some((outer, width, inner))
    }

    /// Checked literal `(input_count, output_count)` when every dimension is statically known.
    #[must_use]
    pub fn literal_counts(&self) -> Option<(u64, u64)> {
        let (outer, width, inner) = self.literal_geometry()?;
        let input_count = outer.checked_mul(width)?.checked_mul(inner)?;
        let count = match self.selection {
            radix_mir::abi::recipe_shape::TopkSelection::Fixed(k) => k,
            radix_mir::abi::recipe_shape::TopkSelection::FullAxis => width,
        };
        let output_count = outer.checked_mul(count)?.checked_mul(inner)?;
        Some((input_count, output_count))
    }

    /// Whether any dimension is runtime-resolved.
    #[must_use]
    pub fn has_runtime_dim(&self) -> bool {
        self.dims.iter().any(|dim| dim.is_runtime())
    }
}
