//! Kernel admission constants and row/reduction geometry shared by the ABI and the planners.
//!
//! These are the values an ABI signature and contract are built from, so they stay with the ABI
//! when the GPU planners move to `radix-kir-lower`: tile and lane counts, the grid-reduction scratch
//! layout, the row-reduction facts and their admission helpers, the batched-attention operation
//! family, and the decode-GEMV selection flag. They are plain data and pure predicates with no I/O,
//! no MIR walk, and no validation context. A represented geometry is not proof of backend support.
//!
//! Consumers reach the same names through `crate::kernel_plan` and
//! `crate::device_program_plans`, which re-export this module. `contract.rs` and `signature.rs`
//! build ABI facts from them directly.

/// Canonical square matmul tile edge, in elements and lanes per axis.
///
/// The ABI matmul contract and default plan constructors use the same 8-by-8 geometry.
pub const MATMUL_TILE: u32 = 8;

/// Default x-axis lane count for the one-thread-per-output transpose contract.
///
/// Transpose needs no shared memory or barriers; its validator accepts any positive lane count,
/// while construction cross-checks the signature against the resolved ABI contract.
pub const TRANSPOSE_WORKGROUP_X: u32 = 64;

/// Default power-of-two lane count used by both stages of a whole-grid reduction.
pub const GRID_REDUCE_WORKGROUP: u32 = 256;

/// Default maximum source-workgroup rows in whole-grid-reduction scratch, per output bucket.
pub const GRID_REDUCE_PARTIALS_CAP: u32 = 1024;

/// Elements in each block of a defined scan.
pub const SCAN_BLOCK_ELEMENTS: u64 = 64;

/// Blocks in one carry group of a defined two-level scan.
pub const SCAN_GROUP_BLOCKS: u64 = 256;

/// Maximum target size of the grouped scan summary table, in cells.
pub const SCAN_SUMMARY_SLOTS: u64 = 1 << 22;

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

/// Head-batched attention operation selecting the interpretation of `crate::kernel_plan::BatchedAttentionPlan`.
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

/// Whether decode projections (row count `M = 1`) dispatch the GEMV body.
///
/// Batched GEMM is the numeric baseline for decode projections; the `M = 1`
/// GEMV path diverged from that baseline numerically, so selection stays
/// off until the divergence is root-caused and bitwise identity is proven.
/// The GEMV bodies remain in the tree; re-enabling is this one flag.
pub const DECODE_GEMV_SELECTION_ENABLED: bool = false;

/// Partial count produced by a canonical reduction grid for `length` elements and `workgroup_x`
/// lanes per workgroup: `ceil(length / workgroup_x)`.
#[must_use]
pub fn reduction_partials_for_length(length: u64, workgroup_x: u32) -> u64 {
    length.div_ceil(u64::from(workgroup_x))
}
