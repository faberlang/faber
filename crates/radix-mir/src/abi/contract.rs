//! Shared launch contracts and builtin dependencies for MIR kernel signatures.
//!
//! Reads a function together with its owning validation type/layout tables and, where source
//! parameter names are needed for reflection, its interner. Queries produce collection-operation
//! shape facts or ordered builtin lists; `apply_collection_op_contract` updates a caller-owned
//! signature's launch geometry and, for whole-tensor reductions, its primary output count. MIR and
//! the validation context remain read-only.
//!
//! The collection scan selects the first resolvable supported operation in stored statement order;
//! it is not whole-body validation or evidence of backend availability. Some unresolved operands
//! and non-admitted recipes are skipped, while explicit shape/layout refusals return `MirAbiError`.
//! Inputs must have coherent IDs, valid type graphs, and already-validated call arities. Type
//! lookups generally use a place's base slot, not its projections; they do not establish dominance
//! of value definitions. Direct arena/interner lookups can panic on invalid IDs. Dense matmul
//! retains zero extents, and some launch products saturate or use unchecked arithmetic; these
//! queries are not a uniform positivity or overflow gate. No diagnostics, files, processes, or
//! device work are produced here.
//!
//! `abi::signature` owns resource bindings and calls the launch adjustment after signature
//! construction. `kernel_plan` combines these contracts with recipe-specific shapes and scheduling;
//! `abi::reflection` interprets flat dispatch extents versus matmul workgroup grids. Target kernel
//! bodies and launch-time binding of runtime dimensions live outside this module.

use crate::{
    MirCollectionOp, MirConstant, MirFunction, MirIntrinsic, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirPlaceBase, MirRuntimeCall, MirStatementKind, MirTempId,
    MirValidationContext, MirValueKind,
};
use radix_lexer::Interner;
use radix_types::NumericWidth;

use crate::tensor_type::Dim;

use super::{
    ERR_KERNEL_BUILTIN_DUPLICATE_NAME, MirAbiError, MirKernelBufferBindingKind, MirKernelBuiltin,
    MirKernelBuiltinInput, MirKernelDispatchSize, MirKernelResourceAccess, MirKernelShaderAccess,
    MirKernelSignature, MirWorkgroupSize, device_view_element_count,
    device_view_element_count_or_runtime, require_u32_index,
};

/// Merge parameter and runtime-call builtin requirements in first-seen order.
///
/// Parameter requirements precede call requirements; repeated identities are removed without
/// sorting. Empty inputs produce an empty list. This does not inspect callees or validate usage.
pub(crate) fn combined_builtin_dependencies(
    input_builtins: impl IntoIterator<Item = MirKernelBuiltin>,
    called_builtins: &[MirKernelBuiltin],
) -> Vec<MirKernelBuiltin> {
    let mut builtins = Vec::new();
    for builtin in input_builtins {
        push_unique_builtin(&mut builtins, builtin);
    }
    for builtin in called_builtins {
        push_unique_builtin(&mut builtins, *builtin);
    }
    builtins
}

/// Collect distinct `GpuBuiltin` runtime calls in stored block/statement order.
///
/// Includes unreachable blocks but not callee bodies or terminators. An empty list means no such
/// statement was present, not that the function has no builtin parameters.
pub fn called_builtins_for_function(function: &MirFunction) -> Vec<MirKernelBuiltin> {
    let mut builtins = Vec::new();
    for block in &function.blocks {
        for statement in &block.statements {
            if let MirStatementKind::RuntimeCall {
                call:
                    MirRuntimeCall {
                        intrinsic: MirIntrinsic::GpuBuiltin(builtin),
                        ..
                    },
                ..
            } = &statement.kind
            {
                push_unique_builtin(&mut builtins, *builtin);
            }
        }
    }
    builtins
}

/// Preserve encounter order while keeping one entry per builtin identity.
fn push_unique_builtin(builtins: &mut Vec<MirKernelBuiltin>, builtin: MirKernelBuiltin) {
    if !builtins.contains(&builtin) {
        builtins.push(builtin);
    }
}

/// Matmul dispatch known as a literal workgroup grid or deferred to call-site shapes.
///
/// The resolver admits a rank-2 left operand with a rank-1/2 right, or a rank-3/4 left with a
/// right rank from 2 through the left rank. Right batch axes must match a prefix of left batch
/// axes when both extents are literal. This enum records launch facts, not backend support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatMulDispatch {
    /// Literal workgroup counts, not invocation counts.
    ///
    /// `dispatch_x` is `ceil(N / MATMUL_TILE)`; `dispatch_y` is `ceil(M / MATMUL_TILE)`
    /// multiplied by the left batch count. A rank-1 right operand uses `N = 1`.
    /// The current tile is 8; each workgroup covers one output tile. Zero counts can result from
    /// zero literal extents; construction does not require a nonempty launch.
    Literal { dispatch_x: u64, dispatch_y: u64 },
    /// At least one operand extent must be bound at launch, including batched forms.
    ///
    /// Known ranks and literal/literal axis equalities are checked by the resolver. Unknown
    /// extents and the grid are not guessed here. Applying this contract sets an 8x8 workgroup
    /// but leaves the signature's dispatch size unchanged for later launch-time resolution.
    /// Any nonliteral tuple entry is treated as runtime, without proving a launch binding exists;
    /// zero literal axes are not rejected. Packed quantized matmul is literal-only.
    Runtime,
}

/// Operation-specific launch and output-sizing facts derived from MIR operand types.
///
/// Flat-dispatch variants count logical invocations; matmul variants count workgroups. Keeping
/// that distinction prevents generic output-length dispatch from under-covering reductions or
/// matrix rows. Reductions also need one output partial per workgroup, not one final scalar cell.
///
/// `collection_op_contract` resolves these facts; `kernel_plan::CollectionKernelPlan` consumes
/// them together with operation/shape metadata. Row-reduction recipes use the transformer's
/// separate planning path. Public construction of a variant does not validate its fields. Except
/// for attention's explicit destination-shape check, the resolver does not prove that the result
/// buffer matches the computed operation dimensions. Resolving a contract does not prove that a
/// selected target can execute it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollectionOpContract {
    /// Whole-tensor Sum/Mean/Max/Min with one primary output partial per workgroup.
    ///
    /// A launch-bound source length carries `RUNTIME_SHAPED_ELEMENT_COUNT` in both `length`
    /// and `partials`; the marker is not a count and no arithmetic is done on it. Such a
    /// contract fixes the workgroup at the `reduction_workgroup_x` maximum and leaves the
    /// dispatch and partial count to the launch-time extent.
    Reduction {
        /// Flat input element count `n`, checked for `u64` product overflow, or the
        /// run-time-shaped marker for a launch-bound extent.
        length: u64,
        /// Power-of-two lanes per workgroup, capped at 256.
        workgroup_x: u32,
        /// Primary output element count: `ceil(length / workgroup_x)` partial results, or the
        /// run-time-shaped marker when `length` is launch-bound.
        partials: u64,
    },
    /// Dense matmul with tiled workgroups and literal or deferred grid dimensions.
    ///
    /// Rank and known-axis equalities are checked, but literal extents may be zero. The tile
    /// grid covers left batches independently, sharing right batches by their common prefix.
    MatMul {
        /// How the tile grid is obtained; runtime extents have no literal grid here.
        dispatch: MatMulDispatch,
    },
    /// Rank-2 transpose `[M, N] -> [N, M]`, one flat invocation per output element.
    Transpose {
        /// Source rows `M` of the rank-2 operand (output columns).
        m: u64,
        /// Source columns `N` of the rank-2 operand (output rows).
        n: u64,
    },
    /// Transpose with launch-bound axes; `rank` distinguishes rank-2 from batched rank-3/4.
    TransposeRuntime {
        /// Input tensor rank (2, 3, or 4).
        rank: u8,
        /// Per-axis literal extents; `None` is bound by a launch-time axis resource.
        axes: [Option<u64>; 4],
    },
    /// Rank-3/4 transpose with leading batch axes flattened and the trailing pair swapped.
    ///
    /// A distinct variant prevents a consumer from silently treating a batched remap as rank 2.
    BatchedTranspose {
        /// Checked positive product of the leading batch axes.
        batch: u64,
        /// Source rows `M` per batch (output columns).
        m: u64,
        /// Source columns `N` per batch (output rows).
        n: u64,
    },
    /// Rank-2 matmul with an explicit admitted GGML storage layout.
    ///
    /// Carries logical dimensions as well as the tile grid; selecting a layout does not validate
    /// packed byte lengths or promise target support for its dequantization.
    QuantizedMatMul {
        /// Workgroup count along output columns: `ceil(N / MATMUL_TILE)`.
        dispatch_x: u64,
        /// Workgroup count along output rows: `ceil(M / MATMUL_TILE)`.
        dispatch_y: u64,
        /// Left matrix rows `M`.
        m: u64,
        /// Contracted inner dimension `K`.
        k: u64,
        /// Right matrix columns `N`.
        n: u64,
        /// Stored weight layout.
        layout: PackedStorageLayout,
    },
    /// Packed matmul of a rank-2 left matrix with rank-3 `[groups, K, N]` weights.
    ///
    /// The grid describes each group's output tiles; `groups` remains a separate launch/plan fact.
    GroupedMatMul {
        /// Workgroup count along output columns: `ceil(N / MATMUL_TILE)`.
        dispatch_x: u64,
        /// Workgroup count along output rows: `ceil(M / MATMUL_TILE)`.
        dispatch_y: u64,
        /// Left matrix rows `M`.
        m: u64,
        /// Contracted inner dimension `K`.
        k: u64,
        /// Right matrix columns `N`.
        n: u64,
        /// Expert / group count (leading rank-3 axis).
        groups: u64,
        /// Stored expert-weight layout.
        layout: PackedStorageLayout,
    },
    /// Attention step with explicit key/value groups, query heads, and output shape.
    ///
    /// Projections keep head axes explicit: Q yields `[kv_heads, q_per_kv, seq, head_dim]`,
    /// K/V yield `[kv_heads, seq, head_dim]`, and scores/softmax yield
    /// `[kv_heads, q_per_kv, seq, seq]`. Context output is `[seq, hidden]`.
    /// Here `seq` is the resolved projection row count or the explicit sequence extent, as
    /// documented on the field. Dispatch is flat, with 64 lanes per workgroup when applied.
    BatchedAttention {
        /// Attention step decoded from the explicit kind constant.
        kind: crate::abi::kernel_vocabulary::BatchedAttentionKind,
        /// Number of KV groups.
        kv_heads: u64,
        /// Query heads per KV group.
        q_per_kv: u64,
        /// Projection input rows `M` for Q/K/V; sequence extent for other operations.
        ///
        /// For projections this comes from the input, not the explicit sequence constant,
        /// which can describe a longer conversation while the current step has one row.
        seq: u64,
        /// Per-head feature width.
        head_dim: u64,
        /// Hidden-state width.
        hidden: u64,
        /// `Some` for Q/K/V projections; `None` for scores, softmax, and context.
        layout: Option<PackedStorageLayout>,
        /// Rotate-half positional mapping, set only by projection-kind codes 6 and 7.
        ///
        /// Other kind codes carry `false`; consumers need not infer this mode from names.
        rotate_half: bool,
        /// IEEE-754 binary32 bits of the finite nonzero scores scale, including its sign.
        ///
        /// Zero is an unused sentinel for every other operation kind, not a scale of zero.
        scale_bits: u32,
        /// Flat dispatch extent, normally the checked product of logical output dimensions.
        ///
        /// Single-row projections multiply this by `PROJECTION_GEMV_DISPATCH_LANES` when
        /// decode GEMV selection is enabled; the logical buffer element count is unchanged.
        output_elements: u64,
    },
    /// Admitted rank-2 RMS normalization or causal/additive-mask softmax launch.
    ///
    /// Each row gets one workgroup of `ROW_REDUCTION_WORKGROUP_X` lanes. Applying this contract
    /// changes only geometry, and only when the signature has no extra outputs or accumulation
    /// buffers. Current admission requires width at least 32 and divisible by four, with positive
    /// rows for RMS normalization and at least two rows for softmax. Non-admitted shapes keep
    /// scanning and can retain the generic flat contract.
    RowReduction {
        /// Logical row count; flat invocation dispatch is `rows * ROW_REDUCTION_WORKGROUP_X`.
        rows: u64,
        /// Row width (the reduction extent the lanes stride over).
        width: u64,
    },
    /// State-space-model convolution with flat dispatch over `length * channels`.
    ///
    /// The resolver reads `[length, channels]` from the input and the first kernel axis as width;
    /// it does not check the kernel's other axes against the channel count.
    SsmConv1d {
        /// Sequence length.
        length: u64,
        /// Channel extent.
        channels: u64,
        /// Convolution kernel width.
        kernel_width: u64,
        /// Stored kernel/state layout.
        layout: PackedStorageLayout,
    },
    /// State-space-model recurrence with flat dispatch over `length * state_dim`.
    ///
    /// The input must have a literal nonzero rank-2 shape and an admitted layout constant.
    SsmScan {
        /// Sequence length.
        length: u64,
        /// Recurrence state dimension.
        state_dim: u64,
        /// Stored state/weight layout.
        layout: PackedStorageLayout,
    },
}

/// Closed set of GGML storage layouts representable in kernel planning.
///
/// Each variant binds a numeric type ID to logical elements and stored bytes per block.
/// These are storage facts, not a declaration that every target implements the corresponding
/// kernel. Callers must validate logical dimensions and actual buffer bounds separately.
///
/// This set is scheduled for removal with the packed quantized/grouped/SSM recipes (no
/// compression format stays in the compiler; each recipe leaves once a measured Gradus
/// replacement runs within the campaign bound). Until that removal the set is frozen:
/// no new layout variant and no new GGML type id is added.
#[allow(non_camel_case_types)] // GGUF type names are the layout authority.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedStorageLayout {
    /// Unpacked IEEE-754 binary32: one element per four-byte block.
    F32,
    /// Unpacked IEEE-754 binary16: one element per two-byte block.
    F16,
    /// Unpacked bfloat16: one element per two-byte block.
    Bf16,
    /// Binary16 scale and signed eight-bit values: 32 elements per 34-byte block.
    Q8_0,
    /// Packed four-bit values with scale/minimum metadata: 256 elements per 144-byte block.
    Q4_K,
    /// Packed five-bit values with scale/minimum metadata: 256 elements per 176-byte block.
    Q5_K,
    /// Packed six-bit values with scale metadata: 256 elements per 210-byte block.
    Q6_K,
    /// Binary16 scale and packed five-bit values: 32 elements per 22-byte block.
    Q5_0,
    /// One E8M0 group scale byte plus packed four-bit values: 32 elements per 17-byte block.
    ///
    /// Uses GGML type ID 39; the scale applies to the whole block.
    MXFP4,
}

impl PackedStorageLayout {
    /// Return the GGML numeric type ID for this storage layout.
    ///
    /// The inverse is `from_ggml_type_id`; this is an external format tag, not a Rust enum ordinal.
    /// The id set is frozen pending removal with the packed recipes; see the enum doc.
    #[must_use]
    pub const fn ggml_type_id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q5_0 => 6,
            Self::Q8_0 => 8,
            Self::Q4_K => 12,
            Self::Q5_K => 13,
            Self::Q6_K => 14,
            Self::Bf16 => 30,
            Self::MXFP4 => 39,
        }
    }

    /// Resolve an admitted GGML numeric type ID, returning `None` for every other ID.
    ///
    /// No default layout or guessed block geometry is substituted for an unknown tag. Every
    /// admitted ID round-trips through `ggml_type_id`; IDs are not assumed to be contiguous.
    #[must_use]
    pub const fn from_ggml_type_id(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            6 => Some(Self::Q5_0),
            8 => Some(Self::Q8_0),
            12 => Some(Self::Q4_K),
            13 => Some(Self::Q5_K),
            14 => Some(Self::Q6_K),
            30 => Some(Self::Bf16),
            39 => Some(Self::MXFP4),
            _ => None,
        }
    }

    /// Return the positive number of logical values represented by one stored block.
    #[must_use]
    pub const fn block_elements(self) -> u32 {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q8_0 | Self::Q5_0 | Self::MXFP4 => 32,
            Self::Q4_K | Self::Q5_K | Self::Q6_K => 256,
        }
    }

    /// Return stored bytes per block, including scales and other quantization metadata.
    #[must_use]
    pub const fn block_bytes(self) -> u32 {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q8_0 => 34,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::Q5_0 => 22,
            Self::MXFP4 => 17,
        }
    }

    /// Return the exact stored byte length of a whole-block logical element count.
    ///
    /// Returns `None` for a partial block or `u64` byte-length overflow. Zero elements yield
    /// `Some(0)`; this helper neither requires a nonempty tensor nor checks a buffer allocation.
    /// It never rounds up partial blocks or substitutes unpacked storage.
    #[must_use]
    pub const fn packed_bytes_for_elements(self, logical_elems: u64) -> Option<u64> {
        let block_elements = self.block_elements() as u64;
        let block_bytes = self.block_bytes() as u64;
        if block_elements == 0 || !logical_elems.is_multiple_of(block_elements) {
            return None;
        }
        (logical_elems / block_elements).checked_mul(block_bytes)
    }

    /// Return the scalar numeric width for unpacked F32, F16, or BF16 storage.
    ///
    /// Quantized layouts return `None`: their block representation is not one language scalar
    /// width. This is a representation mapping, not target capability admission.
    #[must_use]
    pub const fn numeric_width(self) -> Option<NumericWidth> {
        match self {
            Self::F32 => Some(NumericWidth::F32),
            Self::F16 => Some(NumericWidth::F16),
            Self::Bf16 => Some(NumericWidth::BF16),
            Self::Q8_0 | Self::Q5_0 | Self::Q4_K | Self::Q5_K | Self::Q6_K | Self::MXFP4 => None,
        }
    }

    /// Return the unpacked layout corresponding to F32, F16, or BF16.
    ///
    /// This reverses `numeric_width` on those three layouts. All integer, F64, D64, and unbounded
    /// numeric widths return `None`; no precision-changing fallback is selected.
    #[must_use]
    pub const fn from_numeric_width(width: NumericWidth) -> Option<Self> {
        match width {
            NumericWidth::F32 => Some(Self::F32),
            NumericWidth::F16 => Some(Self::F16),
            NumericWidth::BF16 => Some(Self::Bf16),
            NumericWidth::I8
            | NumericWidth::I16
            | NumericWidth::I32
            | NumericWidth::I64
            | NumericWidth::U8
            | NumericWidth::U16
            | NumericWidth::U32
            | NumericWidth::U64
            | NumericWidth::SignedBits(_)
            | NumericWidth::UnsignedBits(_)
            | NumericWidth::F64
            | NumericWidth::FloatBits(_)
            | NumericWidth::D64
            | NumericWidth::DecimalBits(_)
            // Unbounded numbers have no fixed-width native device storage layout.
            | NumericWidth::Inf => None,
        }
    }
}

/// Apply declared-reduction or collection-operation launch facts to an existing signature.
///
/// The function, signature, and validation tables must describe the same kernel. A resolvable
/// `FilumReduce` declaration takes precedence over collection calls. Otherwise the first resolved
/// collection contract supplies geometry; no contract leaves the signature untouched. Reduction
/// contracts resize only the primary output's element count, not bindings or element type.
///
/// # Errors
///
/// Returns the declaration/collection resolver's `MirAbiError`, including zero declared lane
/// width. Resolution completes before mutation, so a returned error leaves the signature unchanged.
pub(crate) fn apply_collection_op_contract(
    function: &MirFunction,
    signature: &mut MirKernelSignature,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    if apply_filum_declaration_launch(function, validation, signature)? {
        return Ok(());
    }
    let Some(contract) = collection_op_contract(function, validation)? else {
        return Ok(());
    };
    apply_launch_contract(contract, signature);
    Ok(())
}

/// Apply the first resolvable declared sum's lane width, source length, and partial count.
///
/// Returns `false` without mutation when no declaration is resolved. A zero lane width is an
/// error before mutation. A successful declaration is authoritative, so the caller skips the
/// collection scan rather than overwrite its launch with incidental body operations.
fn apply_filum_declaration_launch(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    signature: &mut MirKernelSignature,
) -> Result<bool, MirAbiError> {
    // Declared reductions are not collection ops. Resolve their source length from the same
    // declaration used by planning so launch geometry and partial-buffer sizing cannot diverge.
    let Some((lane_width, length)) = filum_declaration_launch_facts(function, validation)? else {
        return Ok(false);
    };
    if lane_width == 0 {
        return Err(MirAbiError::new("filum summa lane width must be non-zero"));
    }
    let partials = length.div_ceil(u64::from(lane_width));
    signature.workgroup = MirWorkgroupSize {
        x: lane_width,
        y: 1,
        z: 1,
    };
    signature.dispatch_size = MirKernelDispatchSize {
        x: length,
        y: 1,
        z: 1,
    };
    signature.output.element_count = partials;
    Ok(true)
}

/// Set flat invocation extents, with unit Y/Z workgroup and dispatch dimensions.
fn set_flat_launch(signature: &mut MirKernelSignature, workgroup_x: u32, dispatch: u64) {
    signature.workgroup = MirWorkgroupSize {
        x: workgroup_x,
        y: 1,
        z: 1,
    };
    signature.dispatch_size = MirKernelDispatchSize {
        x: dispatch,
        y: 1,
        z: 1,
    };
}

/// Set the fixed 8x8 workgroup and a grid already expressed in workgroup counts.
fn set_matmul_launch(signature: &mut MirKernelSignature, dispatch_x: u64, dispatch_y: u64) {
    signature.workgroup = MirWorkgroupSize { x: 8, y: 8, z: 1 };
    signature.dispatch_size = MirKernelDispatchSize {
        x: dispatch_x,
        y: dispatch_y,
        z: 1,
    };
}

/// Translate a resolved contract without changing resource bindings.
///
/// Only whole-tensor reductions change the primary output count. Runtime matmul leaves dispatch
/// extents unresolved; row reductions preserve generic geometry for multi-output/accumulating
/// signatures. Flat product calculations saturate rather than return errors here.
fn apply_launch_contract(contract: CollectionOpContract, signature: &mut MirKernelSignature) {
    match contract {
        CollectionOpContract::Reduction {
            length,
            workgroup_x,
            partials,
        } => {
            // A launch-bound length has no literal dispatch or partial count to set: the
            // workgroup is the fixed maximum and the counts stay launch-time facts.
            signature.workgroup = MirWorkgroupSize {
                x: workgroup_x,
                y: 1,
                z: 1,
            };
            if length != crate::abi::RUNTIME_SHAPED_ELEMENT_COUNT {
                signature.dispatch_size.x = length;
                signature.output.element_count = partials;
            }
        }
        CollectionOpContract::MatMul {
            dispatch:
                MatMulDispatch::Literal {
                    dispatch_x,
                    dispatch_y,
                },
        }
        | CollectionOpContract::QuantizedMatMul {
            dispatch_x,
            dispatch_y,
            ..
        }
        | CollectionOpContract::GroupedMatMul {
            dispatch_x,
            dispatch_y,
            ..
        } => {
            set_matmul_launch(signature, dispatch_x, dispatch_y);
        }
        CollectionOpContract::MatMul {
            dispatch: MatMulDispatch::Runtime,
        } => {
            // Same 8x8 workgroup; the grid comes from the call-site shapes
            // at launch, so `dispatch_size` is left untouched.
            signature.workgroup = MirWorkgroupSize { x: 8, y: 8, z: 1 };
        }
        CollectionOpContract::RowReduction { rows, .. } => {
            // A row grid would under-cover additional outputs or accumulation writes. Keep
            // generic geometry for those signatures; the specialized recipe owns only one output.
            if signature.extra_outputs.is_empty() && signature.accumulation_buffers.is_empty() {
                // The 1D dispatch law counts THREADS (the reduction
                // contract's law): rows workgroups × 32 lanes, so the
                // derived `ceil(dispatch / workgroup)` grid is exactly the
                // row count.
                set_flat_launch(
                    signature,
                    crate::abi::kernel_vocabulary::ROW_REDUCTION_WORKGROUP_X,
                    rows.saturating_mul(u64::from(
                        crate::abi::kernel_vocabulary::ROW_REDUCTION_WORKGROUP_X,
                    )),
                );
            }
        }
        CollectionOpContract::TransposeRuntime { .. } => {
            signature.workgroup = MirWorkgroupSize {
                x: crate::abi::kernel_vocabulary::TRANSPOSE_WORKGROUP_X,
                y: 1,
                z: 1,
            };
        }
        CollectionOpContract::Transpose { m, n } => {
            // A flat remap needs one invocation per output element, unlike a tiled matmul grid.
            set_flat_launch(
                signature,
                crate::abi::kernel_vocabulary::TRANSPOSE_WORKGROUP_X,
                m.saturating_mul(n),
            );
        }
        // Flatten batches into the invocation domain; each batch still swaps only its last axes.
        CollectionOpContract::BatchedTranspose { batch, m, n } => {
            set_flat_launch(
                signature,
                crate::abi::kernel_vocabulary::TRANSPOSE_WORKGROUP_X,
                batch.saturating_mul(m).saturating_mul(n),
            );
        }
        CollectionOpContract::BatchedAttention {
            output_elements, ..
        } => {
            set_flat_launch(signature, 64, output_elements);
        }
        CollectionOpContract::SsmConv1d {
            length, channels, ..
        } => {
            set_flat_launch(
                signature,
                crate::abi::kernel_vocabulary::TRANSPOSE_WORKGROUP_X,
                length.saturating_mul(channels),
            );
        }
        CollectionOpContract::SsmScan {
            length, state_dim, ..
        } => {
            set_flat_launch(
                signature,
                crate::abi::kernel_vocabulary::TRANSPOSE_WORKGROUP_X,
                length.saturating_mul(state_dim),
            );
        }
    }
}

/// Find `(lane width, source element count)` for the first resolvable declared reduction.
///
/// Only a first operand that is an unprojected local parameter qualifies. Grid-form declarations
/// and unresolved sources are skipped; `Ok(None)` means no qualifying declaration. Source count
/// resolution can return `MirAbiError`; lane-width nonzero checking belongs to the caller.
fn filum_declaration_launch_facts(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<Option<(u32, u64)>, MirAbiError> {
    for block in &function.blocks {
        for statement in &block.statements {
            let MirStatementKind::RuntimeCall {
                call:
                    MirRuntimeCall {
                        intrinsic: MirIntrinsic::ThreadReduce(thread),
                        args,
                        ..
                    },
                ..
            } = &statement.kind
            else {
                continue;
            };
            // The grid form has its own plan and launch split; it never
            // takes the declared sum's launch facts.
            if thread.form != crate::MirFilumForm::Declared {
                continue;
            }
            let Some(MirOperand::Place(place)) = args.first() else {
                continue;
            };
            if !place.projections.is_empty() {
                continue;
            }
            let MirPlaceBase::Local(source_local) = place.base else {
                continue;
            };
            let Some(param) = function.params.iter().find(|p| p.local == source_local) else {
                continue;
            };
            let length = device_view_element_count(param.ty, validation)?;
            return Ok(Some((thread.lane_width, length)));
        }
    }
    Ok(None)
}

/// Detect the first resolvable collection-operation launch contract in MIR statement order.
///
/// `validation` must contain the type/layout tables for `function`, and runtime-call arities must
/// already be valid. The scan includes unreachable blocks but does not follow control flow or
/// callees, compare multiple contracts, or mutate inputs. A later operation is not checked after
/// an earlier contract resolves. Typed local, temporary, and assigned-value operands are accepted
/// where the operation's resolver supports them; base-slot lookup ignores place projections.
/// Value lookup searches function-wide assignments, so valid value scoping is a precondition,
/// not something this query establishes.
///
/// `Ok(None)` means no contract resolved: this includes unsupported operation families, unresolved
/// operands in the dense matmul/transpose/reduction paths, dead Max/Min results, and non-admitted
/// row-reduction shapes. It is not a certificate that the body is valid or elementwise. Packed
/// operations and attention require their operands and report missing facts as errors instead.
/// Direct tensor shape readers do not follow type aliases; the reduction count reader does.
/// Row recipes obtain shapes from the first call of the same operation in the function, which
/// need not be the current statement if earlier calls were skipped.
///
/// Dense matmul accepts literal or runtime extents at ranks 2 through 4 on the left, with a
/// rank-1/2 right for rank 2 or a rank-2 through left-rank right for batched inputs. Whole-tensor
/// reductions accept a run-time length, carrying the run-time-shaped marker in their counts and
/// fixing the workgroup at the reduction maximum. Transpose
/// accepts literal rank-2/3/4 shapes. Quantized/grouped matmul and state-space operations require
/// literal shapes and admitted layout constants. Row reductions are gated by recipe admission;
/// additive-mask softmax matching is structural, not a proof of the mask's numeric contents.
///
/// # Errors
///
/// Returns [`MirAbiError`] for a recognized operation whose required tensor shape, rank, axis
/// relation, nonzero extent, packed-layout constant, attention kind/axes/output shape, or scale
/// cannot be admitted. Count/product overflow is checked on paths using checked count readers;
/// this function does not establish a universal overflow guarantee for all launch arithmetic.
///
/// # Panics
///
/// Panics if an examined type/index ID is outside the supplied arena. Reduction lengths above
/// `2^63` can panic in workgroup sizing or division by a resulting zero lane count. Literal
/// batched matmul multiplication can panic in overflow-checking builds. Row-recipe shape lookup
/// can index a missing first operand if arities were not validated. Callers must not rely on
/// this query to return a structured error for every oversized shape or malformed call.
pub fn collection_op_contract(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<Option<CollectionOpContract>, MirAbiError> {
    for block in &function.blocks {
        for statement in &block.statements {
            let Some(op) = crate::collection_ops::statement_collection_op(statement) else {
                continue;
            };
            let MirStatementKind::RuntimeCall {
                destination,
                call: MirRuntimeCall { args, .. },
                ..
            } = &statement.kind
            else {
                continue;
            };
            match op {
                MirCollectionOp::Sum
                | MirCollectionOp::TensorMean
                | MirCollectionOp::TensorMax
                | MirCollectionOp::TensorMin => {
                    if let Some(contract) =
                        reduction_contract(op, function, args, destination.as_ref(), validation)?
                    {
                        return Ok(Some(contract));
                    }
                }
                MirCollectionOp::TensorMatMul => {
                    if let Some(contract) = matmul_contract(function, args, validation)? {
                        return Ok(Some(contract));
                    }
                }
                MirCollectionOp::TensorTranspose => {
                    if transpose_is_resident_matmul_rhs(function, destination.as_ref(), validation)
                    {
                        // A transpose consumed as the resident RHS of a matmul
                        // is a view, not an independently dispatched transpose
                        // kernel. Let the later matmul contract own the launch
                        // geometry; the recipe reads the physical operand
                        // out-major, its axis extents in transposed order.
                        continue;
                    }
                    if let Some(contract) = transpose_contract(function, args, validation)? {
                        return Ok(Some(contract));
                    }
                }
                MirCollectionOp::TensorQuantizedMatMul => {
                    return Ok(Some(quantized_matmul_contract(function, args, validation)?));
                }
                MirCollectionOp::TensorGroupedMatMul => {
                    return Ok(Some(grouped_matmul_contract(function, args, validation)?));
                }
                MirCollectionOp::TensorBatchedAttention => {
                    return Ok(Some(batched_attention_contract(
                        function,
                        args,
                        destination.as_ref(),
                        validation,
                    )?));
                }
                MirCollectionOp::TensorSsmConv1d => {
                    return Ok(Some(ssm_conv1d_contract(function, args, validation)?));
                }
                MirCollectionOp::TensorSsmScan => {
                    return Ok(Some(ssm_scan_contract(function, args, validation)?));
                }
                // Specialized row kernels have bounded shape admission. A refusal here is
                // not a malformed-program error: keep scanning for another applicable contract.
                MirCollectionOp::TensorRmsNorm => {
                    if let Some(contract) = row_reduction_contract(
                        function,
                        validation,
                        op,
                        crate::abi::kernel_vocabulary::rmsnorm_row_reduction_admission,
                    ) {
                        return Ok(Some(contract));
                    }
                }
                // The additive-mask idiom can share the causal row recipe. This recognizes
                // only the binding shape; it does not inspect whether mask values encode a
                // causal triangle. A direct-input softmax does not match this path.
                MirCollectionOp::TensorSoftmax => {
                    if args.first().is_some_and(|operand| {
                        softmax_operand_is_additive_mask_temp(function, operand)
                    }) && let Some(contract) = row_reduction_contract(
                        function,
                        validation,
                        op,
                        crate::abi::kernel_vocabulary::causal_softmax_row_reduction_admission,
                    ) {
                        return Ok(Some(contract));
                    }
                }
                MirCollectionOp::TensorCausalMaskedSoftmax => {
                    if let Some(contract) = row_reduction_contract(
                        function,
                        validation,
                        op,
                        crate::abi::kernel_vocabulary::causal_softmax_row_reduction_admission,
                    ) {
                        return Ok(Some(contract));
                    }
                }
                _ => {}
            }
        }
    }
    Ok(None)
}

/// Whether a transpose result is a resident view (`crate::resident_transpose`): the whole right
/// operand of one matmul over a kernel parameter. Its dispatch belongs to the matmul rather than
/// a separately materialized transpose kernel, whether its extents are literal or run-time.
fn transpose_is_resident_matmul_rhs(
    function: &MirFunction,
    destination: Option<&MirPlace>,
    validation: &MirValidationContext<'_>,
) -> bool {
    let Some(destination) = destination else {
        return false;
    };
    destination.projections.is_empty()
        && crate::resident_transpose::resident_transposes(function, validation)
            .iter()
            .any(|resident| destination.base == MirPlaceBase::Temp(resident.temp))
}

/// Resolve a dense matmul grid or a runtime marker from the first two operand types.
///
/// Missing/untyped operands return `Ok(None)`. Known ranks, batch prefixes, and contraction axes
/// are checked before dispatch construction. Runtime axes defer equality to launch; literal
/// zeros are retained on both paths. This resolver does not check the call's destination or
/// return shape. The literal batched path folds left batch count into Y using ordinary,
/// unchecked `u64` multiplication.
fn matmul_contract(
    function: &MirFunction,
    args: &[MirOperand],
    validation: &MirValidationContext<'_>,
) -> Result<Option<CollectionOpContract>, MirAbiError> {
    let Some(left_ty) = args
        .first()
        .and_then(|arg| crate::local_ty::operand_ty(function, arg))
    else {
        return Ok(None);
    };
    let Some(right_ty) = args
        .get(1)
        .and_then(|arg| crate::local_ty::operand_ty(function, arg))
    else {
        return Ok(None);
    };
    let left_all =
        crate::tensor_type::tensor_dims(left_ty, validation).map_err(MirAbiError::new)?;
    let right_all =
        crate::tensor_type::tensor_dims(right_ty, validation).map_err(MirAbiError::new)?;
    let runtime = left_all
        .iter()
        .chain(&right_all)
        .any(|dim| matches!(dim, crate::tensor_type::Dim::Runtime));
    if runtime {
        // The batched dense run-time form takes the literal arm's shape law,
        // applied to `Dim` values instead of `u64`s: a rank-2..=4 left
        // tensor, a rank-1 right only with a rank-2 left, and for a rank-3/4
        // left a right rank of 2..=left rank whose leading batch dims are a
        // prefix of the left's (the GQA share). Flattening is row-major over
        // the left's leading axes; the contraction is the left's last axis
        // against the right's len-2 axis. An axis is compared only when BOTH
        // sides are literal — a run-time axis is bound by the call-site
        // shape at launch, never guessed here.
        let left_rank = left_all.len();
        let right_rank = right_all.len();
        let admitted_ranks = if left_rank == 2 {
            (1..=2).contains(&right_rank)
        } else {
            (2..=left_rank).contains(&right_rank)
        };
        if !(2..=4).contains(&left_rank) || !admitted_ranks {
            return Err(MirAbiError::new(
                "matmul with run-time extents requires a rank-2..4 left tensor and a rank-1 or rank-2 right tensor (rank 2 through the left rank for a batched left)",
            ));
        }
        let batch_axis_count = right_rank.saturating_sub(2);
        for axis in 0..batch_axis_count {
            if let (
                crate::tensor_type::Dim::Literal(left_batch),
                crate::tensor_type::Dim::Literal(right_batch),
            ) = (left_all[axis], right_all[axis])
                && left_batch != right_batch
            {
                return Err(MirAbiError::new(
                    "batched matmul requires the right operand's leading batch dims to be a prefix of the left operand's batch dims",
                ));
            }
        }
        let right_contraction = right_rank.saturating_sub(2);
        if let (crate::tensor_type::Dim::Literal(left_k), crate::tensor_type::Dim::Literal(right_k)) =
            (left_all[left_rank - 1], right_all[right_contraction])
            && left_k != right_k
        {
            return Err(MirAbiError::new("matmul inner dimensions must match"));
        }
        return Ok(Some(CollectionOpContract::MatMul {
            dispatch: MatMulDispatch::Runtime,
        }));
    }
    let left_dims =
        crate::tensor_type::tensor_literal_dims(left_ty, validation).map_err(MirAbiError::new)?;
    let right_dims =
        crate::tensor_type::tensor_literal_dims(right_ty, validation).map_err(MirAbiError::new)?;
    let tile = u64::from(crate::abi::kernel_vocabulary::MATMUL_TILE);
    // Prefix matching shares right-hand weights over any remaining left batch axes. Folding
    // batches into Y reserves a whole padded row-tile span per batch, preserving the 8x8 tile law.
    let batched_rank = left_dims.len() >= 3
        && left_dims.len() <= 4
        && right_dims.len() >= 2
        && right_dims.len() <= left_dims.len();
    if batched_rank {
        let batch_axis_count = right_dims.len() - 2;
        for axis in 0..batch_axis_count {
            if left_dims[axis] != right_dims[axis] {
                return Err(MirAbiError::new(
                    "batched matmul requires the right operand's leading batch dims to be a prefix of the left operand's batch dims",
                ));
            }
        }
        if left_dims[left_dims.len() - 1] != right_dims[right_dims.len() - 2] {
            return Err(MirAbiError::new("matmul inner dimensions must match"));
        }
        let m = left_dims[left_dims.len() - 2];
        let n = right_dims[right_dims.len() - 1];
        let batch = left_dims[..left_dims.len() - 2].iter().product::<u64>();
        return Ok(Some(CollectionOpContract::MatMul {
            dispatch: MatMulDispatch::Literal {
                dispatch_x: n.div_ceil(tile),
                dispatch_y: batch * m.div_ceil(tile),
            },
        }));
    }
    if left_dims.len() != 2 || !(1..=2).contains(&right_dims.len()) {
        return Err(MirAbiError::new(
            "matmul dispatch contract requires a rank-2 left tensor and rank-1 or rank-2 right tensor",
        ));
    }
    if left_dims[1] != right_dims[0] {
        return Err(MirAbiError::new("matmul inner dimensions must match"));
    }
    let right_columns = right_dims.get(1).copied().unwrap_or(1);
    Ok(Some(CollectionOpContract::MatMul {
        dispatch: MatMulDispatch::Literal {
            dispatch_x: right_columns.div_ceil(tile),
            dispatch_y: left_dims[0].div_ceil(tile),
        },
    }))
}

/// Resolve a literal rank-2 transpose or rank-3/4 batched transpose.
///
/// Missing/untyped operands return `Ok(None)`. Other ranks and zero trailing extents are refused;
/// batched leading extents are multiplied with overflow checking and must have a nonzero product.
fn transpose_contract(
    function: &MirFunction,
    args: &[MirOperand],
    validation: &MirValidationContext<'_>,
) -> Result<Option<CollectionOpContract>, MirAbiError> {
    let Some(operand_ty) = args
        .first()
        .and_then(|arg| crate::local_ty::operand_ty(function, arg))
    else {
        return Ok(None);
    };
    let dims = crate::tensor_type::tensor_dims(operand_ty, validation).map_err(MirAbiError::new)?;
    if !(2..=4).contains(&dims.len()) {
        return Err(MirAbiError::new(
            "transpose dispatch contract requires a rank-2 tensor operand, or rank-3/4 for the batched transpose (rank 5+ is closed)",
        ));
    }
    let output_ty = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. }
                if matches!(
                    call.intrinsic,
                    MirIntrinsic::Collection(MirCollectionOp::TensorTranspose)
                ) =>
            {
                Some(call.return_ty)
            }
            _ => None,
        });
    if let Some(output_ty) = output_ty {
        let output_dims =
            crate::tensor_type::tensor_dims(output_ty, validation).map_err(MirAbiError::new)?;
        if output_dims.len() != dims.len()
            || output_dims
                .iter()
                .any(|dim| matches!(dim, crate::tensor_type::Dim::Literal(0)))
        {
            return Err(MirAbiError::new(
                "transpose input and output ranks must match and literal dimensions must be non-zero",
            ));
        }
        for (axis, input_dim) in dims.iter().enumerate() {
            let output_axis = if axis == dims.len() - 2 {
                dims.len() - 1
            } else if axis == dims.len() - 1 {
                dims.len() - 2
            } else {
                axis
            };
            if let (
                crate::tensor_type::Dim::Literal(input),
                crate::tensor_type::Dim::Literal(output),
            ) = (*input_dim, output_dims[output_axis])
                && input != output
            {
                return Err(MirAbiError::new(
                    "transpose input and output dimensions do not match",
                ));
            }
        }
    }
    let has_runtime = dims
        .iter()
        .any(|dim| matches!(dim, crate::tensor_type::Dim::Runtime));
    if has_runtime {
        if dims
            .iter()
            .any(|dim| matches!(dim, crate::tensor_type::Dim::Literal(0)))
        {
            return Err(MirAbiError::new(
                "transpose dispatch contract requires non-zero dimensions",
            ));
        }
        let rank = dims.len();
        if rank >= 3
            && dims[..rank - 2]
                .iter()
                .all(|dim| matches!(dim, crate::tensor_type::Dim::Literal(_)))
            && dims[..rank - 2]
                .iter()
                .try_fold(1_u64, |product, dim| {
                    let crate::tensor_type::Dim::Literal(value) = dim else {
                        return None;
                    };
                    product.checked_mul(*value)
                })
                .is_none()
        {
            return Err(MirAbiError::new(
                "batched transpose batch count overflows u64",
            ));
        }
        let mut axes = [None; 4];
        for (axis, dim) in dims.iter().enumerate() {
            axes[axis] = match dim {
                crate::tensor_type::Dim::Literal(value) => Some(*value),
                crate::tensor_type::Dim::Runtime => None,
            };
        }
        return Ok(Some(CollectionOpContract::TransposeRuntime {
            rank: u8::try_from(rank).map_err(|_| MirAbiError::new("transpose rank overflow"))?,
            axes,
        }));
    }
    let dims = crate::tensor_type::tensor_literal_dims(operand_ty, validation)
        .map_err(MirAbiError::new)?;
    if dims.len() == 3 || dims.len() == 4 {
        // Only the trailing matrix axes swap. Keep the leading product explicit so consumers
        // cannot accidentally reinterpret a batched transpose as one larger rank-2 matrix.
        let m = dims[dims.len() - 2];
        let n = dims[dims.len() - 1];
        let batch = dims[..dims.len() - 2]
            .iter()
            .copied()
            .try_fold(1_u64, u64::checked_mul)
            .ok_or_else(|| MirAbiError::new("batched transpose batch count overflows u64"))?;
        if m == 0 || n == 0 || batch == 0 {
            return Err(MirAbiError::new(
                "transpose dispatch contract requires non-zero dimensions",
            ));
        }
        return Ok(Some(CollectionOpContract::BatchedTranspose { batch, m, n }));
    }
    if dims.len() != 2 {
        return Err(MirAbiError::new(
            "transpose dispatch contract requires a rank-2 tensor operand, or rank-3/4 for the batched transpose (rank 5+ is closed)",
        ));
    }
    if dims[0] == 0 || dims[1] == 0 {
        return Err(MirAbiError::new(
            "transpose dispatch contract requires non-zero dimensions",
        ));
    }
    Ok(Some(CollectionOpContract::Transpose {
        m: dims[0],
        n: dims[1],
    }))
}

/// Resolve the packed rank-2 matmul's literal tile grid and storage layout.
///
/// `packed_rank2_matmul_operands` enforces shape and layout-constant requirements. A single row
/// uses one Y workgroup; this grid alone does not select a target-specific GEMV kernel body.
fn quantized_matmul_contract(
    function: &MirFunction,
    args: &[MirOperand],
    validation: &MirValidationContext<'_>,
) -> Result<CollectionOpContract, MirAbiError> {
    let (left_dims, right_dims, layout) = packed_rank2_matmul_operands(function, args, validation)?;
    let tile = u64::from(crate::abi::kernel_vocabulary::MATMUL_TILE);
    let m = left_dims[0];
    let n = right_dims[1];
    // M=1 needs only one row of workgroups. Kernel-body selection and specialized thread
    // geometry remain recipe/backend decisions, not consequences of a packed layout tag.
    let (dispatch_x, dispatch_y) = if m == 1 {
        (n.div_ceil(tile), 1)
    } else {
        (n.div_ceil(tile), m.div_ceil(tile))
    };
    Ok(CollectionOpContract::QuantizedMatMul {
        dispatch_x,
        dispatch_y,
        m,
        k: left_dims[1],
        n,
        layout,
    })
}

/// Resolve a whole-tensor reduction's input length, lane count, and partial count.
///
/// Dead Max/Min destinations are skipped, as are unresolved operand types. The device-view count
/// reader refuses zero extents and overflowing products before workgroup sizing. A run-time length
/// takes the fixed maximum workgroup and carries the run-time-shaped marker in both counts; the
/// partial count is a launch-time fact, not arithmetic on the marker.
fn reduction_contract(
    op: MirCollectionOp,
    function: &MirFunction,
    args: &[MirOperand],
    destination: Option<&MirPlace>,
    validation: &MirValidationContext<'_>,
) -> Result<Option<CollectionOpContract>, MirAbiError> {
    // An unused stability extremum must not select the launch for a later live recipe.
    // Restrict this skip to Max/Min: Sum/Mean still require their own reduction contract.
    if matches!(op, MirCollectionOp::TensorMax | MirCollectionOp::TensorMin)
        && destination.is_some_and(|dest| reduction_destination_is_dead(function, dest))
    {
        return Ok(None);
    }
    let Some(operand_ty) = args
        .first()
        .and_then(|arg| crate::local_ty::operand_ty(function, arg))
    else {
        return Ok(None);
    };
    // The count reader refuses zero extents before workgroup sizing; no empty kernel buffer
    // can acquire a reduction launch contract through this path. A launch-bound length keeps
    // the marker in both counts: the workgroup width is the fixed maximum and the partial count
    // is derived from the bound extent at launch, never from arithmetic on the marker.
    match device_view_element_count_or_runtime(operand_ty, validation)? {
        crate::abi::RUNTIME_SHAPED_ELEMENT_COUNT => Ok(Some(CollectionOpContract::Reduction {
            length: crate::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
            workgroup_x: REDUCTION_MAX_WORKGROUP_X,
            partials: crate::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
        })),
        length => {
            let workgroup_x = reduction_workgroup_x(length);
            let partials =
                crate::abi::kernel_vocabulary::reduction_partials_for_length(length, workgroup_x);
            Ok(Some(CollectionOpContract::Reduction {
                length,
                workgroup_x,
                partials,
            }))
        }
    }
}

/// Resolve rank-2 row facts through the shared transformer shape scan and admission predicate.
///
/// `None` means shape resolution or operation-specific admission failed; the caller keeps
/// scanning rather than treating this optional specialized launch as a required representation.
/// The shape helper searches the first call of `op` function-wide, not the current statement;
/// this assumes the selected recipe and its launch refer to that same operation shape.
fn row_reduction_contract(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    op: MirCollectionOp,
    admission: fn(u64, u64) -> Option<crate::abi::kernel_vocabulary::RowReductionFacts>,
) -> Option<CollectionOpContract> {
    // `transformer_recipe_shape` resolves the additive-idiom softmax's elementwise temp
    // (`(x + mask)`) as well as a direct operand. The specialized recipes currently carry
    // rank-2 row facts.
    let (dims, _) = crate::abi::recipe_shape::transformer_recipe_shape(function, validation, op)?;
    if dims.len() != 2 {
        return None;
    }
    let (rows, width) = (dims[0], dims[1]);
    admission(rows, width)?;
    Some(CollectionOpContract::RowReduction { rows, width })
}

/// Conservatively classify an extremum destination using slot-level read analysis.
///
/// A local must not be a parameter or appear in the function's read-local set. A temporary must
/// have at least one reader, and every reader must be an operand assignment into such a dead
/// local; any terminator read keeps it live. Projection details are not separately analyzed here.
fn reduction_destination_is_dead(function: &MirFunction, destination: &MirPlace) -> bool {
    let read_locals = crate::read_analysis::function_read_locals(function);
    let local_is_dead = |local: &MirLocalId| {
        !function.params.iter().any(|param| param.local == *local) && !read_locals.contains(local)
    };
    match destination.base {
        MirPlaceBase::Local(local) => local_is_dead(&local),
        MirPlaceBase::Temp(temp) => {
            // Every reader of the temp — in any statement or terminator,
            // by the shared slot-level read analysis — must be a pure copy
            // into a dead local; any other reader keeps the reduction live.
            let reads_temp = |slots: Vec<MirPlaceBase>| {
                slots
                    .iter()
                    .any(|slot| matches!(slot, MirPlaceBase::Temp(read) if *read == temp))
            };
            let mut saw_reader = false;
            for block in &function.blocks {
                for statement in &block.statements {
                    if !reads_temp(crate::read_analysis::statement_read_slots(statement)) {
                        continue;
                    }
                    saw_reader = true;
                    // Only operand assignments into dead locals can be ignored; a computation
                    // or another destination keeps this reduction live.
                    let is_dead_copy = matches!(
                        &statement.kind,
                        MirStatementKind::Assign { place, value, .. }
                            if matches!(value.kind, MirValueKind::Operand(_))
                                && matches!(place.base, MirPlaceBase::Local(local) if local_is_dead(&local))
                    );
                    if !is_dead_copy {
                        return false;
                    }
                }
                if reads_temp(crate::read_analysis::terminator_read_slots(
                    &block.terminator.kind,
                )) {
                    return false;
                }
            }
            saw_reader
        }
    }
}

/// Return whether at least one Max/Min call exists and every such result is unused.
///
/// The ABI and planning scans share this predicate so an unused stability extremum does not
/// become a reduction recipe. A missing destination, a parameter/read local destination, or a
/// temporary with any non-dead-copy reader makes the result `false`. Temporaries with no readers
/// also return `false` under this conservative rule. No matching statements returns `false`.
///
/// This is slot-level structural analysis across all blocks, not reachability or numeric analysis;
/// Sum/Mean and other operation families do not affect the result. MIR is not modified.
#[must_use]
pub fn stability_max_is_dead(function: &MirFunction) -> bool {
    let mut saw_stability = false;
    for block in &function.blocks {
        for statement in &block.statements {
            if !matches!(
                crate::collection_ops::statement_collection_op(statement),
                Some(MirCollectionOp::TensorMax | MirCollectionOp::TensorMin)
            ) {
                continue;
            }
            let destination = match &statement.kind {
                MirStatementKind::RuntimeCall { destination, .. } => destination.as_ref(),
                _ => None,
            };
            let dead = destination
                .as_ref()
                .is_some_and(|dest| reduction_destination_is_dead(function, dest));
            if !dead {
                return false;
            }
            saw_stability = true;
        }
    }
    saw_stability
}

/// Recognize a local/temporary bound by a two-input `TensorAdd` runtime call.
///
/// Each addend must be an unprojected local place. `operand` may be a local place, temporary place,
/// or direct temporary; value IDs and constants return `false`. The scan compares destination
/// base identities across all stored blocks, ignoring projections on the queried operand and
/// call destination. It does not establish dominance, a unique assignment, or causal mask values.
///
/// The name describes the softmax idiom, but this helper does not require a softmax consumer or
/// recognize which addend is the mask. It only supplies a structural gate for recipe selection.
#[must_use]
pub fn softmax_operand_is_additive_mask_temp(function: &MirFunction, operand: &MirOperand) -> bool {
    /// The softmax operand's binding identity — a temp or a local.
    enum DestinationBase {
        Temp(MirTempId),
        Local(MirLocalId),
    }
    impl DestinationBase {
        /// Compare only slot identity; projection and use-order checks belong to other analyses.
        fn matches(&self, base: &MirPlaceBase) -> bool {
            matches!(
                (self, base),
                (Self::Temp(temp), MirPlaceBase::Temp(dest)) if temp == dest
            ) || matches!(
                (self, base),
                (Self::Local(local), MirPlaceBase::Local(dest)) if local == dest
            )
        }
    }
    let temp = match operand {
        MirOperand::Place(place) => match place.base {
            MirPlaceBase::Temp(temp) => DestinationBase::Temp(temp),
            MirPlaceBase::Local(local) => DestinationBase::Local(local),
        },
        MirOperand::Temp(temp) => DestinationBase::Temp(*temp),
        _ => return false,
    };
    let place_bases_are_locals = |operand: &MirOperand| {
        matches!(
            operand,
            MirOperand::Place(addend)
                if matches!(addend.base, MirPlaceBase::Local(_))
                    && addend.projections.is_empty()
        )
    };
    // Match the lowered operation and binding identity, not a variable/model spelling. The
    // mask's numeric meaning must come from the producer; this scan cannot recover it.
    function.blocks.iter().any(|block| {
        block
            .statements
            .iter()
            .any(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall {
                    destination: Some(destination),
                    call:
                        MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                            args,
                            ..
                        },
                } => {
                    temp.matches(&destination.base)
                        && args.len() == 2
                        && place_bases_are_locals(&args[0])
                        && place_bases_are_locals(&args[1])
                }
                _ => false,
            })
    })
}

/// Decode a literal signed/unsigned integer GGML layout tag.
///
/// Negative, out-of-`u32`, nonconstant, and unknown IDs all return the same layout-admission error;
/// no unpacked fallback or byte reinterpretation is attempted.
fn packed_layout_from_operand(operand: &MirOperand) -> Result<PackedStorageLayout, MirAbiError> {
    let id = match operand {
        MirOperand::Constant(MirConstant::Int(value)) => u32::try_from(*value).ok(),
        MirOperand::Constant(MirConstant::UInt(value)) => u32::try_from(*value).ok(),
        _ => None,
    };
    id.and_then(PackedStorageLayout::from_ggml_type_id)
        .ok_or_else(|| {
            MirAbiError::new(
                "packed kernel layout must be an admitted GGML type id \
                 (F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, Q5_0, MXFP4)",
            )
        })
}

/// Read the first two literal rank-2 shapes and the third operand's GGML tag.
///
/// Requires matching inner dimensions and positive M/K/N. Missing operands, unresolved types,
/// runtime dimensions, and unknown layouts return `MirAbiError`. This does not validate packed
/// block alignment, buffer byte lengths, extra operands, or destination shape.
fn packed_rank2_matmul_operands(
    function: &MirFunction,
    args: &[MirOperand],
    validation: &MirValidationContext<'_>,
) -> Result<([u64; 2], [u64; 2], PackedStorageLayout), MirAbiError> {
    let Some(left_ty) = args
        .first()
        .and_then(|arg| crate::local_ty::operand_ty(function, arg))
    else {
        return Err(MirAbiError::new(
            "quantized matmul requires a rank-2 left tensor operand",
        ));
    };
    let Some(right_ty) = args
        .get(1)
        .and_then(|arg| crate::local_ty::operand_ty(function, arg))
    else {
        return Err(MirAbiError::new(
            "quantized matmul requires a rank-2 right tensor operand",
        ));
    };
    let Some(layout_operand) = args.get(2) else {
        return Err(MirAbiError::new(
            "quantized matmul requires a trailing GGML type-id const",
        ));
    };
    let left_dims =
        crate::tensor_type::tensor_literal_dims(left_ty, validation).map_err(MirAbiError::new)?;
    let right_dims =
        crate::tensor_type::tensor_literal_dims(right_ty, validation).map_err(MirAbiError::new)?;
    if left_dims.len() != 2 || right_dims.len() != 2 {
        return Err(MirAbiError::new(
            "quantized matmul dispatch contract requires rank-2 tensor operands",
        ));
    }
    if left_dims[1] != right_dims[0] {
        return Err(MirAbiError::new(
            "quantized matmul inner dimensions must match",
        ));
    }
    if left_dims[0] == 0 || left_dims[1] == 0 || right_dims[1] == 0 {
        return Err(MirAbiError::new(
            "quantized matmul dispatch contract requires non-zero dimensions",
        ));
    }
    let layout = packed_layout_from_operand(layout_operand)?;
    Ok((
        [left_dims[0], left_dims[1]],
        [right_dims[0], right_dims[1]],
        layout,
    ))
}

/// Flat-dispatch expansion factor for an enabled single-row attention projection.
///
/// Multiplying logical outputs by 8 lets a 64-lane flat launch describe eight logical outputs per
/// workgroup. The buffer's logical span stays unpadded. `BatchedAttentionPlan` carries the matching
/// outputs-per-workgroup fact; actual kernel implementation remains a consumer responsibility.
pub const PROJECTION_GEMV_DISPATCH_LANES: u64 = 8;

/// Resolve an attention step from explicit trailing constants and a typed local destination.
///
/// Accepts total arity 7 through 16; the final five constants are positive group/head/sequence/
/// feature/hidden axes, preceded by the operation kind. Projection kinds also read a preceding
/// layout tag; scores read a preceding finite nonzero scale after narrowing it to `f32`.
/// Destination dimensions must exactly equal the kind's expected shape, and their product is
/// checked. Projection row count comes from `[M, hidden]` input, not the sequence constant.
///
/// These checks do not validate every input tensor or exact per-kind operand arity. Errors abort
/// before signature mutation; decode dispatch expansion is checked separately for overflow.
fn batched_attention_contract(
    function: &MirFunction,
    args: &[MirOperand],
    destination: Option<&crate::MirPlace>,
    validation: &MirValidationContext<'_>,
) -> Result<CollectionOpContract, MirAbiError> {
    if !(7..=16).contains(&args.len()) {
        return Err(MirAbiError::new(
            "batched attention has an unsupported operand/const arity",
        ));
    }
    // The final five operands are always the explicit axes. The operation
    // kind immediately precedes them; scores additionally carry the scale,
    // and projections carry their packed layout immediately before the kind.
    let axes_base = args.len() - 5;
    let kind_index = axes_base - 1;
    let kind_value = const_nonnegative_u64(args, kind_index, "attention kind")?;
    let (kind, rotate_half) = batched_attention_kind(kind_value)?;
    let kv_heads = const_u64(args, axes_base, "kv_heads")?;
    let q_per_kv = const_u64(args, axes_base + 1, "q_per_kv")?;
    let seq = const_u64(args, axes_base + 2, "sequence")?;
    let head_dim = const_u64(args, axes_base + 3, "head_dim")?;
    let hidden = const_u64(args, axes_base + 4, "hidden")?;
    if kv_heads == 0 || q_per_kv == 0 || seq == 0 || head_dim == 0 || hidden == 0 {
        return Err(MirAbiError::new("batched attention axes must be non-zero"));
    }
    let is_projection = matches!(
        kind,
        crate::abi::kernel_vocabulary::BatchedAttentionKind::ProjectionQ
            | crate::abi::kernel_vocabulary::BatchedAttentionKind::ProjectionK
            | crate::abi::kernel_vocabulary::BatchedAttentionKind::ProjectionV
    );
    // Projection GEMV is selected by THIS step's input row count (M), not
    // the seq const (which may be the N+1 conversation position on a
    // dense continuation while the step itself is a single decode row).
    let step_rows = if is_projection {
        Some(projection_step_rows(function, args, validation, hidden)?)
    } else {
        None
    };
    let output_ty = destination
        .and_then(crate::read_analysis::place_local_base)
        .and_then(|local| crate::local_ty::local_ty(function, local))
        .ok_or_else(|| MirAbiError::new("batched attention output has no typed local"))?;
    let seq_dim = if let Some(rows) = step_rows {
        rows
    } else if matches!(
        kind,
        crate::abi::kernel_vocabulary::BatchedAttentionKind::ContextSequenceMajor
    ) {
        attention_query_rows_dim(function, args, validation).unwrap_or(Dim::Literal(seq))
    } else {
        Dim::Literal(seq)
    };
    // Runtime row shapes are resolved from the call's TensorAxisExtent; the
    // plan retains a positive placeholder only for its static structural facts.
    let plan_seq = match seq_dim {
        Dim::Literal(rows) => rows,
        Dim::Runtime => 1,
    };
    let expected = match kind {
        crate::abi::kernel_vocabulary::BatchedAttentionKind::ProjectionQ => vec![
            Dim::Literal(kv_heads),
            Dim::Literal(q_per_kv),
            seq_dim,
            Dim::Literal(head_dim),
        ],
        crate::abi::kernel_vocabulary::BatchedAttentionKind::ProjectionK
        | crate::abi::kernel_vocabulary::BatchedAttentionKind::ProjectionV => {
            vec![Dim::Literal(kv_heads), seq_dim, Dim::Literal(head_dim)]
        }
        crate::abi::kernel_vocabulary::BatchedAttentionKind::Scores
        | crate::abi::kernel_vocabulary::BatchedAttentionKind::Softmax => vec![
            Dim::Literal(kv_heads),
            Dim::Literal(q_per_kv),
            Dim::Literal(seq),
            Dim::Literal(seq),
        ],
        crate::abi::kernel_vocabulary::BatchedAttentionKind::ContextSequenceMajor => {
            vec![seq_dim, Dim::Literal(hidden)]
        }
    };
    let output_dims =
        crate::tensor_type::tensor_dims(output_ty, validation).map_err(MirAbiError::new)?;
    if output_dims != expected {
        let detail = format!("{kind:?} output dims {output_dims:?}, expected {expected:?}");
        return Err(MirAbiError::with_detail(
            format!(
                "batched attention {kind:?} output dims {output_dims:?} do not match {expected:?}"
            ),
            "mir_batched_attention_output_dims_mismatch",
            detail,
        ));
    }
    let layout = if is_projection {
        Some(packed_layout_from_operand(
            args.get(kind_index - 1).ok_or_else(|| {
                MirAbiError::new("batched projection requires a GGML layout const")
            })?,
        )?)
    } else {
        None
    };
    let scale_bits = if matches!(
        kind,
        crate::abi::kernel_vocabulary::BatchedAttentionKind::Scores
    ) {
        #[allow(clippy::cast_possible_truncation)] // WGSL scale carrier is f32
        let value = const_f64(args, kind_index - 1, "attention scale")? as f32;
        if !value.is_finite() || value == 0.0 {
            return Err(MirAbiError::new(
                "attention scale must be finite and non-zero",
            ));
        }
        value.to_bits()
    } else {
        0
    };
    let runtime_shape = expected.iter().any(|dim| matches!(dim, Dim::Runtime));
    let output_elements = if runtime_shape {
        crate::abi::RUNTIME_SHAPED_ELEMENT_COUNT
    } else {
        expected.iter().try_fold(1u64, |product, dim| {
            let Dim::Literal(dim) = dim else {
                return Err(MirAbiError::new(
                    "batched attention output shape is not literal",
                ));
            };
            product
                .checked_mul(*dim)
                .ok_or_else(|| MirAbiError::new("batched attention output size overflow"))
        })?
    };
    // Expand only the enabled single-row launch domain. Runtime row counts
    // retain the ordinary tiled body; their call-time size is not assumed to
    // be one merely because the plan stores a structural placeholder.
    let output_elements = if is_projection
        && step_rows == Some(Dim::Literal(1))
        && crate::abi::kernel_vocabulary::DECODE_GEMV_SELECTION_ENABLED
    {
        output_elements
            .checked_mul(PROJECTION_GEMV_DISPATCH_LANES)
            .ok_or_else(|| MirAbiError::new("decode GEMV dispatch size overflow"))?
    } else {
        output_elements
    };
    Ok(CollectionOpContract::BatchedAttention {
        kind,
        kv_heads,
        q_per_kv,
        seq: plan_seq,
        head_dim,
        hidden,
        layout,
        rotate_half,
        scale_bits,
        output_elements,
    })
}

/// Decode kind codes 0..=5 and rotate-half projection codes 6/7.
///
/// Unknown codes return `MirAbiError`; only Q/K projections can set the rotate-half flag.
fn batched_attention_kind(
    kind_value: u64,
) -> Result<(crate::abi::kernel_vocabulary::BatchedAttentionKind, bool), MirAbiError> {
    Ok(match kind_value {
        0 => (
            crate::abi::kernel_vocabulary::BatchedAttentionKind::ProjectionQ,
            false,
        ),
        1 => (
            crate::abi::kernel_vocabulary::BatchedAttentionKind::ProjectionK,
            false,
        ),
        2 => (
            crate::abi::kernel_vocabulary::BatchedAttentionKind::ProjectionV,
            false,
        ),
        // 6/7 are the same Q/K projection contracts with the explicit
        // Qwen/NeoX rotate-half mapping carried as a plan fact.
        6 => (
            crate::abi::kernel_vocabulary::BatchedAttentionKind::ProjectionQ,
            true,
        ),
        7 => (
            crate::abi::kernel_vocabulary::BatchedAttentionKind::ProjectionK,
            true,
        ),
        3 => (
            crate::abi::kernel_vocabulary::BatchedAttentionKind::Scores,
            false,
        ),
        4 => (
            crate::abi::kernel_vocabulary::BatchedAttentionKind::Softmax,
            false,
        ),
        5 => (
            crate::abi::kernel_vocabulary::BatchedAttentionKind::ContextSequenceMajor,
            false,
        ),
        other => {
            return Err(MirAbiError::new(format!(
                "batched attention kind {other} is not admitted"
            )));
        }
    })
}

/// Read positive `M` from a literal `[M, hidden]` projection input.
///
/// Missing/untyped inputs, wrong rank/hidden width, and runtime dimensions are errors. This count
/// can be 1 even when the explicit sequence constant describes a longer context.
fn projection_step_rows(
    function: &MirFunction,
    args: &[MirOperand],
    validation: &MirValidationContext<'_>,
    hidden: u64,
) -> Result<Dim, MirAbiError> {
    let Some(input_ty) = args
        .first()
        .and_then(|arg| crate::local_ty::operand_ty(function, arg))
    else {
        return Err(MirAbiError::new(
            "batched projection requires a rank-2 input tensor",
        ));
    };
    let dims = crate::tensor_type::tensor_dims(input_ty, validation).map_err(MirAbiError::new)?;
    if dims.len() != 2 {
        return Err(MirAbiError::new(
            "batched projection input must be rank-2 [M, hidden]",
        ));
    }
    if dims[0] == Dim::Literal(0) {
        return Err(MirAbiError::new(
            "batched projection row count must be non-zero",
        ));
    }
    if dims[1] != Dim::Literal(hidden) {
        return Err(MirAbiError::new(format!(
            "batched projection input hidden {:?} does not match axis {hidden}",
            dims[1]
        )));
    }
    Ok(dims[0])
}

/// Recover the query-row dimension for fused context attention. The rank-4
/// query layout is `[kv_heads, q_per_kv, rows, head_dim]`; unknown/missing
/// operands leave the call's explicit sequence constant authoritative.
fn attention_query_rows_dim(
    function: &MirFunction,
    args: &[MirOperand],
    validation: &MirValidationContext<'_>,
) -> Option<Dim> {
    let ty = args
        .first()
        .and_then(|arg| crate::local_ty::operand_ty(function, arg))?;
    let dims = crate::tensor_type::tensor_dims(ty, validation).ok()?;
    (dims.len() == 4).then_some(dims[2])
}

/// Read a signed nonnegative or unsigned constant at `index`; missing/noninteger values error.
///
/// `what` supplies explanatory error context; operands are not evaluated or folded here.
fn const_nonnegative_u64(
    args: &[MirOperand],
    index: usize,
    what: &str,
) -> Result<u64, MirAbiError> {
    match args.get(index) {
        Some(MirOperand::Constant(MirConstant::Int(value))) if *value >= 0 => {
            u64::try_from(*value).map_err(|_| MirAbiError::new(format!("{what} is too large")))
        }
        Some(MirOperand::Constant(MirConstant::UInt(value))) => Ok(*value),
        _ => Err(MirAbiError::new(format!(
            "batched attention {what} must be a non-negative const"
        ))),
    }
}

/// Read a strictly positive integer constant, refusing zero, missing, or nonconstant operands.
fn const_u64(args: &[MirOperand], index: usize, what: &str) -> Result<u64, MirAbiError> {
    match args.get(index) {
        Some(MirOperand::Constant(MirConstant::Int(value))) if *value > 0 => {
            u64::try_from(*value).map_err(|_| MirAbiError::new(format!("{what} is too large")))
        }
        Some(MirOperand::Constant(MirConstant::UInt(value))) if *value > 0 => Ok(*value),
        _ => Err(MirAbiError::new(format!(
            "batched attention {what} must be a positive const"
        ))),
    }
}

/// Read a floating constant without range/finite checks.
///
/// The scores caller validates the value after casting it to `f32`.
fn const_f64(args: &[MirOperand], index: usize, what: &str) -> Result<f64, MirAbiError> {
    match args.get(index) {
        Some(MirOperand::Constant(MirConstant::Float(value))) => Ok(*value),
        _ => Err(MirAbiError::new(format!(
            "batched attention {what} must be a float const"
        ))),
    }
}

/// Resolve `[M, K]` times packed `[groups, K, N]` with positive literal axes.
///
/// The third operand must be an admitted layout tag. Missing/untyped operands, wrong ranks,
/// inner-dimension mismatch, and runtime/zero extents return `MirAbiError`. The tile grid is per
/// group; block alignment, buffer lengths, and the destination are not checked here.
fn grouped_matmul_contract(
    function: &MirFunction,
    args: &[MirOperand],
    validation: &MirValidationContext<'_>,
) -> Result<CollectionOpContract, MirAbiError> {
    let Some(left_ty) = args
        .first()
        .and_then(|arg| crate::local_ty::operand_ty(function, arg))
    else {
        return Err(MirAbiError::new(
            "grouped matmul requires a left tensor operand",
        ));
    };
    let Some(right_ty) = args
        .get(1)
        .and_then(|arg| crate::local_ty::operand_ty(function, arg))
    else {
        return Err(MirAbiError::new(
            "grouped matmul requires a rank-3 right tensor operand",
        ));
    };
    let Some(layout_operand) = args.get(2) else {
        return Err(MirAbiError::new(
            "grouped matmul requires a trailing GGML type-id const",
        ));
    };
    let left_dims =
        crate::tensor_type::tensor_literal_dims(left_ty, validation).map_err(MirAbiError::new)?;
    let right_dims =
        crate::tensor_type::tensor_literal_dims(right_ty, validation).map_err(MirAbiError::new)?;
    if right_dims.len() != 3 {
        return Err(MirAbiError::new(
            "grouped matmul dispatch contract requires a rank-3 right operand",
        ));
    }
    if left_dims.len() != 2 {
        return Err(MirAbiError::new(
            "grouped matmul dispatch contract requires a rank-2 left operand",
        ));
    }
    let groups = right_dims[0];
    let k = right_dims[1];
    let n = right_dims[2];
    if left_dims[1] != k {
        return Err(MirAbiError::new(
            "grouped matmul inner dimensions must match",
        ));
    }
    if groups == 0 || left_dims[0] == 0 || k == 0 || n == 0 {
        return Err(MirAbiError::new(
            "grouped matmul dispatch contract requires non-zero dimensions",
        ));
    }
    let tile = u64::from(crate::abi::kernel_vocabulary::MATMUL_TILE);
    Ok(CollectionOpContract::GroupedMatMul {
        dispatch_x: n.div_ceil(tile),
        dispatch_y: left_dims[0].div_ceil(tile),
        m: left_dims[0],
        k,
        n,
        groups,
        layout: packed_layout_from_operand(layout_operand)?,
    })
}

/// Resolve literal `[length, channels]` input, first kernel axis, and third-operand layout tag.
///
/// Missing inputs/layout, wrong input rank, empty kernel shape, runtime extents, and zero input
/// or width axes are errors. Other kernel axes and output compatibility are not checked here.
fn ssm_conv1d_contract(
    function: &MirFunction,
    args: &[MirOperand],
    validation: &MirValidationContext<'_>,
) -> Result<CollectionOpContract, MirAbiError> {
    let Some(input_ty) = args
        .first()
        .and_then(|arg| crate::local_ty::operand_ty(function, arg))
    else {
        return Err(MirAbiError::new("ssm conv1d requires an input tensor"));
    };
    let Some(kernel_ty) = args
        .get(1)
        .and_then(|arg| crate::local_ty::operand_ty(function, arg))
    else {
        return Err(MirAbiError::new("ssm conv1d requires a kernel tensor"));
    };
    let Some(layout_operand) = args.get(2) else {
        return Err(MirAbiError::new(
            "ssm conv1d requires a trailing GGML type-id const",
        ));
    };
    let input_dims =
        crate::tensor_type::tensor_literal_dims(input_ty, validation).map_err(MirAbiError::new)?;
    let kernel_dims =
        crate::tensor_type::tensor_literal_dims(kernel_ty, validation).map_err(MirAbiError::new)?;
    if input_dims.len() != 2 {
        return Err(MirAbiError::new(
            "ssm conv1d dispatch contract requires a rank-2 input",
        ));
    }
    if kernel_dims.is_empty() {
        return Err(MirAbiError::new(
            "ssm conv1d dispatch contract requires a kernel operand with a width axis",
        ));
    }
    if input_dims[0] == 0 || input_dims[1] == 0 || kernel_dims[0] == 0 {
        return Err(MirAbiError::new(
            "ssm conv1d dispatch contract requires non-zero dimensions",
        ));
    }
    Ok(CollectionOpContract::SsmConv1d {
        length: input_dims[0],
        channels: input_dims[1],
        kernel_width: kernel_dims[0],
        layout: packed_layout_from_operand(layout_operand)?,
    })
}

/// Resolve literal positive `[length, state_dim]` input and second-operand layout tag.
///
/// Missing/untyped input, runtime extents, wrong rank, zero axes, and unsupported tags are errors;
/// this does not inspect recurrence operands beyond these launch facts.
fn ssm_scan_contract(
    function: &MirFunction,
    args: &[MirOperand],
    validation: &MirValidationContext<'_>,
) -> Result<CollectionOpContract, MirAbiError> {
    let Some(input_ty) = args
        .first()
        .and_then(|arg| crate::local_ty::operand_ty(function, arg))
    else {
        return Err(MirAbiError::new("ssm scan requires an input tensor"));
    };
    let Some(layout_operand) = args.get(1) else {
        return Err(MirAbiError::new(
            "ssm scan requires a trailing GGML type-id const",
        ));
    };
    let input_dims =
        crate::tensor_type::tensor_literal_dims(input_ty, validation).map_err(MirAbiError::new)?;
    if input_dims.len() != 2 {
        return Err(MirAbiError::new(
            "ssm scan dispatch contract requires a rank-2 input",
        ));
    }
    if input_dims[0] == 0 || input_dims[1] == 0 {
        return Err(MirAbiError::new(
            "ssm scan dispatch contract requires non-zero dimensions",
        ));
    }
    Ok(CollectionOpContract::SsmScan {
        length: input_dims[0],
        state_dim: input_dims[1],
        layout: packed_layout_from_operand(layout_operand)?,
    })
}

/// Widest reduction workgroup: the cap `reduction_workgroup_x` applies to a literal length.
/// A launch-bound length has no next power of two to choose, so it takes this width.
const REDUCTION_MAX_WORKGROUP_X: u32 = 256;

/// Choose `min(256, next_power_of_two(length))`, with a single lane for lengths 0 or 1.
///
/// The next power is computed before the cap: lengths above `2^63` overflow in checked builds.
/// Without overflow checks the wrapped zero reaches the caller's partial-count division, so the
/// cap does not make large lengths safe. The positive device-view count reader has no such bound.
fn reduction_workgroup_x(length: u64) -> u32 {
    let next = if length <= 1 {
        1
    } else {
        length.next_power_of_two()
    };
    u32::try_from(next.min(256)).unwrap_or(256)
}

/// Describe the positional index parameter as a global invocation X input.
///
/// Its position in the declared indexed-view form selects the invocation coordinate; its spelling
/// is copied for reflection only and does not select a different builtin.
pub(crate) fn builtin_input_for_index_param(
    index: &MirParam,
    interner: Option<&Interner>,
) -> MirKernelBuiltinInput {
    MirKernelBuiltinInput {
        local: index.local,
        source_name: param_source_name(index, interner),
        builtin: MirKernelBuiltin::GlobalInvocationX,
        ty: index.ty,
    }
}

/// Resolve lane-mode parameters in declaration order as global invocation X inputs.
///
/// Non-lane parameters are not builtin parameters and are ignored. Lane parameters require scalar
/// `u32` layouts; duplicate builtin identities, including two lane parameters, are refused. Empty
/// input gives an empty vector. The interner must own the parameter symbols.
///
/// # Errors
///
/// Returns `MirAbiError` for missing/wrong lane layouts or duplicate builtin identities. No partial
/// list is returned.
///
/// # Panics
///
/// Panics if a resolved parameter symbol is outside `interner`; foreign in-range symbols are
/// not detected. Layout lookup failures are returned as errors instead.
pub(crate) fn builtin_inputs_for_lane_params(
    params: &[MirParam],
    validation: &MirValidationContext<'_>,
    interner: Option<&Interner>,
) -> Result<Vec<MirKernelBuiltinInput>, MirAbiError> {
    let mut inputs = Vec::new();
    for param in params {
        if param.mode != MirParamMode::Lane {
            continue;
        }
        require_u32_index(param.ty, validation)?;
        let builtin = MirKernelBuiltin::GlobalInvocationX;
        if inputs
            .iter()
            .any(|input: &MirKernelBuiltinInput| input.builtin == builtin)
        {
            return Err(MirAbiError::new(ERR_KERNEL_BUILTIN_DUPLICATE_NAME));
        }
        inputs.push(MirKernelBuiltinInput {
            local: param.local,
            source_name: param_source_name(param, interner),
            builtin,
            ty: param.ty,
        });
    }
    Ok(inputs)
}

/// Map semantic resource access to the shader's supported access modes.
///
/// Write-only resources widen to read/write because this shader-access vocabulary has no
/// write-only variant; this does not change the source-level permission contract.
pub(crate) fn shader_access_for_resource(access: MirKernelResourceAccess) -> MirKernelShaderAccess {
    match access {
        MirKernelResourceAccess::Read => MirKernelShaderAccess::Read,
        MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite => {
            MirKernelShaderAccess::ReadWrite
        }
    }
}

/// Choose a read-only storage binding for read access, otherwise a writable storage binding.
pub(crate) fn buffer_binding_type_for_shader_access(
    shader_access: MirKernelShaderAccess,
) -> MirKernelBufferBindingKind {
    match shader_access {
        MirKernelShaderAccess::Read => MirKernelBufferBindingKind::ReadOnlyStorage,
        MirKernelShaderAccess::ReadWrite => MirKernelBufferBindingKind::Storage,
    }
}

/// Copy a parameter spelling from its owning interner for reflection.
///
/// Returns `None` if the name or interner is absent; neither case invents a synthetic spelling.
/// An out-of-range symbol panics in `Interner::resolve`; the caller must supply coherent symbols.
pub(crate) fn param_source_name(param: &MirParam, interner: Option<&Interner>) -> Option<String> {
    let name = param.name?;
    let interner = interner?;
    Some(interner.resolve(name).to_owned())
}
