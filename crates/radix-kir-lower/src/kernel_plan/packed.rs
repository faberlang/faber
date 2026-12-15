//! Admit packed storage layouts and provide host-side reference arithmetic.
//!
//! [`PackedStorageLayout`] in the ABI owns GGML type IDs and block geometry. This file maps
//! direct integer layout operands to that closed set, chooses dense versus packed matmul/gather
//! records, and checks a decomposed function's layout against its carried recipe. Shape/type
//! resolution and launch-signature checks belong to `build.rs` and `device_program_plans`;
//! these admission constructors copy dimensions without validating them or block alignment.
//! Admission takes logical dimensions, while decoding takes exactly one stored byte block.
//! Neither path computes model-wide storage or performs automatic whole-tensor expansion.
//!
//! Layout admission is broader than reference decoding: [`dequant_packed_block`] implements
//! only `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K`, with the latter two formulas in `packed_dequant.rs`.
//! [`QuantizedGatherPlan`] is a separate admission record; the carried collection recipe is
//! still [`CollectionKernelPlan::Gather`] and contains no packed-layout discriminator.
//!
//! Unknown IDs and malformed direct const operands return [`PackedAdmissionError`]; reference
//! decoding returns [`PackedDequantError`] for wrong lengths or unavailable formulas. All byte
//! decoding is explicit and independent of host endianness. Decoders and the dense arithmetic
//! probe require no MIR arenas or side tables; only the admission cross-check reads a function.
//! Operations are in-memory only: no model files, diagnostic emission, device allocation/launches,
//! or external processes are owned here. Consumers must validate plans and establish backend
//! support separately. Continue at `packed_dequant.rs` for the remaining formulas or at
//! `device_program_plans` for recipe classification and downstream launch descriptors.

use super::build::matmul_barrier_schedule;
use super::plan::{
    CollectionKernelPlan, F32_ELEMENT_BYTE_WIDTH, GatherPlan, MATMUL_SHARED_A_BUFFER_NAME,
    MATMUL_SHARED_B_BUFFER_NAME, MATMUL_TILE, MatMulPlan, MatMulShapes, MatMulSharedMemory,
    OobPaddingPolicy, PlanDim, QuantizedMatMulPlan, SharedMemoryLayout,
};
use radix_mir::abi::PackedStorageLayout;
use radix_mir::{
    MirCollectionOp, MirConstant, MirFunction, MirOperand, MirRuntimeCall, MirStatementKind,
};
use std::fmt;

/// Algorithm class for expanding one admitted storage layout to logical f32 values.
///
/// This classification describes storage, not backend availability or coverage of the host
/// reference decoder. Resolve it from the typed layout rather than names or file suffixes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedDequantKind {
    /// Plain f32 storage; uses dense matmul/gather without dequantization.
    PassthroughF32,
    /// Native two-byte IEEE-754 binary16 storage, requiring conversion to f32 on load.
    NativeF16Convert,
    /// Native two-byte bfloat16 storage, requiring conversion to f32 on load.
    NativeBf16Convert,
    /// `Q8_0`/`Q5_0` blocks: an f16 scale and packed integers for 32 logical elements.
    Block,
    /// `Q4_K`/`Q5_K`/`Q6_K` superblocks: 256 logical elements with subgroup scale metadata.
    Superblock,
    /// MXFP4 groups: one E8M0 scale over 32 packed 4-bit values.
    ///
    /// Unlike native conversion or f16-scale integer blocks, these values
    /// require a nibble lookup and an E8M0-derived multiplier.
    ScaledE8M0Group,
}

/// Consistent layout, algorithm class, and per-block geometry for dequantization.
///
/// [`Self::for_layout`] establishes all fields from the ABI layout table, including native
/// single-element layouts. Callers constructing this public record directly must keep the
/// class and geometry consistent with `layout`; no validity token is carried.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedDequantResolution {
    /// ABI storage layout determining all other fields in a consistent record.
    pub layout: PackedStorageLayout,
    /// Algorithm class corresponding to `layout`, not a backend capability flag.
    pub class: PackedDequantKind,
    /// Logical f32 values per stored block; always positive, one for native scalar layouts.
    pub block_elements: u32,
    /// Stored bytes per block, including scales and other quantization metadata.
    ///
    /// Always positive in records built by `for_layout`. This is not a per-logical-value
    /// byte width: quantized formats share metadata across an entire block.
    pub block_bytes: u32,
}

/// A refused layout operand or a layout/recipe disagreement.
///
/// Admission errors do not carry a source span or emit diagnostics. The same
/// `UnrepresentableLayout` variant reports unknown IDs and known layouts inconsistent with
/// a carried recipe; inspect the calling operation to distinguish them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedAdmissionError {
    /// A GGML type ID is unknown, or its admitted layout disagrees with the recipe.
    ///
    /// `ggml_type_id` is the supplied ID, or the known layout's ID on recipe disagreement.
    UnrepresentableLayout { ggml_type_id: u32 },
    /// Layout is not a direct integer constant representable as `u32`.
    /// Includes negative/out-of-range integers, not just nonconstant operands.
    NonConstLayout,
}

/// Admission facts for row gathering from a non-F32 embedding table.
///
/// `table_rows`, `table_cols`, and `id_count` are logical element-axis extents, not byte counts.
/// The admission constructor copies them unchecked, so zero extents and non-block-aligned
/// widths are not refused here. `layout` must be non-F32 and `dequant` must agree with it;
/// "quantized" here includes native F16/BF16 conversion, not just integer block formats.
///
/// This record is not a [`CollectionKernelPlan`] variant and does not itself prove shape,
/// resource, id-range, or backend compatibility. The carried gather recipe has no layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizedGatherPlan {
    /// Logical table row count `V`, copied without a positive-extent check.
    pub table_rows: u64,
    /// Logical values per table row `D`, not packed bytes per row.
    ///
    /// The caller must separately establish that complete storage blocks represent each row.
    pub table_cols: u64,
    /// Id-vector length `T`, hence output row count; ids themselves are not carried.
    ///
    /// No check proves that any selected id is below `table_rows`.
    pub id_count: u64,
    /// Stored table layout; the admission constructor excludes F32 from this record.
    pub layout: PackedStorageLayout,
    /// Dequantization class/geometry matching `layout`; not a proof of decoding support.
    pub dequant: PackedDequantResolution,
}

/// Select a dense gather recipe or separate packed-gather admission facts.
///
/// Neither alternative has undergone shape or static plan validation here. The packed
/// alternative retains layout/dequantization facts absent from the dense recipe type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdmittedGather {
    /// Dense f32 table with literal shape facts in the existing [`GatherPlan`].
    ///
    /// The payload can be wrapped in `CollectionKernelPlan::Gather` for static validation.
    Dense(GatherPlan),
    /// Non-F32 table with layout and dequantization facts for a packed gather consumer.
    ///
    /// This payload has no collection-plan variant or validation method of its own.
    Quantized(QuantizedGatherPlan),
}

impl PackedDequantResolution {
    /// Resolve a consistent class and block geometry from an already-admitted ABI layout.
    ///
    /// Every enum variant is representable, so this cannot return an admission error. Geometry
    /// comes from [`PackedStorageLayout::block_elements`] and [`PackedStorageLayout::block_bytes`];
    /// class resolution alone does not establish that a decoder or backend body exists.
    #[must_use]
    pub fn for_layout(layout: PackedStorageLayout) -> Self {
        let class = match layout {
            PackedStorageLayout::F32 => PackedDequantKind::PassthroughF32,
            PackedStorageLayout::F16 => PackedDequantKind::NativeF16Convert,
            PackedStorageLayout::Bf16 => PackedDequantKind::NativeBf16Convert,
            PackedStorageLayout::Q8_0 | PackedStorageLayout::Q5_0 => PackedDequantKind::Block,
            PackedStorageLayout::Q4_K | PackedStorageLayout::Q5_K | PackedStorageLayout::Q6_K => {
                PackedDequantKind::Superblock
            }
            PackedStorageLayout::MXFP4 => PackedDequantKind::ScaledE8M0Group,
        };
        Self {
            layout,
            class,
            block_elements: layout.block_elements(),
            block_bytes: layout.block_bytes(),
        }
    }

    /// Resolve dequantization facts from a numeric GGML type ID using the ABI layout table.
    ///
    /// Native F32/F16/BF16 layouts are admitted as well as packed quantized layouts. This checks
    /// identity/geometry only, not whether a target implements the algorithm.
    ///
    /// # Errors
    /// Returns [`PackedAdmissionError::UnrepresentableLayout`] for an ID outside the closed set.
    pub fn from_ggml_type_id(id: u32) -> Result<Self, PackedAdmissionError> {
        let layout = packed_layout_from_ggml_type_id(id)?;
        Ok(Self::for_layout(layout))
    }
}

/// Map a GGML type ID to the closed layout set defined by the ABI.
///
/// Admits F32, F16, BF16, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q5_0`, and MXFP4. No file-name
/// inference or substitution occurs; [`PackedStorageLayout::from_ggml_type_id`] owns the mapping.
///
/// # Errors
/// Returns [`PackedAdmissionError::UnrepresentableLayout`] for every other ID.
pub fn packed_layout_from_ggml_type_id(
    id: u32,
) -> Result<PackedStorageLayout, PackedAdmissionError> {
    PackedStorageLayout::from_ggml_type_id(id)
        .ok_or(PackedAdmissionError::UnrepresentableLayout { ggml_type_id: id })
}

/// Read a direct signed/unsigned integer constant as a GGML type ID.
///
/// The integer must fit `u32`; negative/out-of-range integers, other constant kinds, temps,
/// and places are refused. This does not follow constant materializations through MIR, unlike
/// `literal_const_operand`; a temp with a unique integer assignment is still refused here.
///
/// # Errors
/// Returns [`PackedAdmissionError::NonConstLayout`] when the operand is not a direct integer
/// representable as `u32`, or [`PackedAdmissionError::UnrepresentableLayout`] when that ID
/// is outside the ABI's admitted layout set.
pub fn packed_layout_from_operand(
    operand: &MirOperand,
) -> Result<PackedStorageLayout, PackedAdmissionError> {
    let id = match operand {
        MirOperand::Constant(MirConstant::Int(value)) => u32::try_from(*value).ok(),
        MirOperand::Constant(MirConstant::UInt(value)) => u32::try_from(*value).ok(),
        _ => None,
    };
    let Some(id) = id else {
        return Err(PackedAdmissionError::NonConstLayout);
    };
    packed_layout_from_ggml_type_id(id)
}

/// Choose dense tiled matmul for F32, otherwise a quantized matmul recipe.
///
/// `shapes` provides logical `(M, K, N)` and dense operand scalar layouts. The F32 alternative
/// retains those layouts and initializes one batch with the shared-memory tile/barrier facts.
/// Other layouts carry dimensions and the layout enum with the canonical tile/workgroup;
/// their dense scalar-layout fields are not retained. F16 and BF16 use that non-F32 recipe
/// too, even though they require conversion rather than integer-block dequantization.
///
/// Dimensions, packed-block alignment, and signature resource counts are not checked here;
/// zero dimensions can be represented. The caller must supply compatible shapes, run
/// [`CollectionKernelPlan::validate`], and check backend support separately.
#[must_use]
pub fn admit_quantized_matmul(
    layout: PackedStorageLayout,
    shapes: MatMulShapes,
) -> CollectionKernelPlan {
    match layout {
        PackedStorageLayout::F32 => tiled_matmul_from_shapes(shapes),
        packed => CollectionKernelPlan::QuantizedMatMul(QuantizedMatMulPlan {
            m: shapes.m,
            k: shapes.k,
            n: shapes.n,
            layout: packed,
            tile: MATMUL_TILE,
            workgroup_x: MATMUL_TILE,
            workgroup_y: MATMUL_TILE,
        }),
    }
}

/// Resolve a GGML layout ID and select the corresponding matmul recipe.
///
/// Shape and validation obligations are identical to [`admit_quantized_matmul`]; success
/// establishes layout admission only, not a valid launch or implemented decoding body.
///
/// # Errors
/// Returns [`PackedAdmissionError::UnrepresentableLayout`] for an unknown layout ID.
pub fn admit_quantized_matmul_from_ggml_type_id(
    id: u32,
    shapes: MatMulShapes,
) -> Result<CollectionKernelPlan, PackedAdmissionError> {
    let layout = packed_layout_from_ggml_type_id(id)?;
    Ok(admit_quantized_matmul(layout, shapes))
}

/// Choose a dense F32 gather or retain non-F32 layout/dequantization admission facts.
///
/// Dimensions are logical table rows `V`, row width `D`, and id-vector length `T`; the output
/// would have shape `[T, D]`. F32 stores them as literal [`PlanDim`] values. Other layouts
/// produce [`QuantizedGatherPlan`] with consistent dequantization facts.
///
/// No positive-extent, block-alignment, id-range, signature, or backend check is performed.
/// Callers must establish these independently before execution; the packed record is not
/// converted into a carried collection-plan variant here. In particular, the returned layout
/// does not by itself prove that a gather emitter or the host reference decoder supports it.
#[must_use]
pub fn admit_quantized_gather(
    layout: PackedStorageLayout,
    table_rows: u64,
    table_cols: u64,
    id_count: u64,
) -> AdmittedGather {
    match layout {
        PackedStorageLayout::F32 => AdmittedGather::Dense(GatherPlan {
            outer: 1,
            axis: 0,
            table_rows: PlanDim::Literal(table_rows),
            table_cols: PlanDim::Literal(table_cols),
            id_count: PlanDim::Literal(id_count),
        }),
        packed => AdmittedGather::Quantized(QuantizedGatherPlan {
            table_rows,
            table_cols,
            id_count,
            layout: packed,
            dequant: PackedDequantResolution::for_layout(packed),
        }),
    }
}

/// Resolve a GGML layout ID and select dense or packed row-gather admission.
///
/// All dimension and consumer obligations are those of [`admit_quantized_gather`]; dimensions
/// are copied without validation.
///
/// # Errors
/// Returns [`PackedAdmissionError::UnrepresentableLayout`] for an unknown layout ID.
pub fn admit_quantized_gather_from_ggml_type_id(
    id: u32,
    table_rows: u64,
    table_cols: u64,
    id_count: u64,
) -> Result<AdmittedGather, PackedAdmissionError> {
    let layout = packed_layout_from_ggml_type_id(id)?;
    Ok(admit_quantized_gather(
        layout, table_rows, table_cols, id_count,
    ))
}

/// Check a subchain's first matching layout operands against its carried recipe.
///
/// Quantized matmul with F32 must already have become `TiledMatMul`; other admitted layouts
/// must match the layout of a `QuantizedMatMul` plan. This does not compare dense operand
/// scalar layouts or shapes. A gather layout, when present, must be admitted and the plan must
/// be `Gather`, which has no layout field to compare.
///
/// The scan is in stored block/statement order. Missing trailing operands or absent matching
/// calls are skipped, so success does not establish valid arity, unique recipe statements,
/// shape agreement, or dequantization support. With neither layout operand, any plan passes
/// this check. The caller must already have classified and resolved the function/subchain;
/// this check neither mutates nor validates the plan. If both operations are present, matmul
/// is checked first, regardless of their relative statement order.
///
/// # Errors
/// Returns [`PackedAdmissionError::NonConstLayout`] for a malformed direct layout operand.
/// Returns [`PackedAdmissionError::UnrepresentableLayout`] for unknown IDs or layout/recipe
/// disagreement, including disagreement involving an otherwise admitted ID.
pub fn confirm_packed_admission(
    function: &MirFunction,
    plan: &CollectionKernelPlan,
) -> Result<(), PackedAdmissionError> {
    if let Some(operand) = trailing_layout_operand(function, MirCollectionOp::TensorQuantizedMatMul)
    {
        let layout = packed_layout_from_operand(operand)?;
        match (layout, plan) {
            (PackedStorageLayout::F32, CollectionKernelPlan::TiledMatMul(_)) => {}
            (packed, CollectionKernelPlan::QuantizedMatMul(quantized))
                if packed != PackedStorageLayout::F32 && quantized.layout == packed => {}
            _ => {
                return Err(PackedAdmissionError::UnrepresentableLayout {
                    ggml_type_id: layout.ggml_type_id(),
                });
            }
        }
    }
    if let Some(operand) = trailing_layout_operand(function, MirCollectionOp::TensorGather) {
        let layout = packed_layout_from_operand(operand)?;
        // Gather retains no layout discriminator; only the recipe variant can be
        // compared after the trailing layout has passed closed-set admission.
        if !matches!(plan, CollectionKernelPlan::Gather(_)) {
            return Err(PackedAdmissionError::UnrepresentableLayout {
                ggml_type_id: layout.ggml_type_id(),
            });
        }
    }
    Ok(())
}

/// Borrow argument 2 of the first matching quantized-matmul or gather runtime call.
///
/// Both calls put the optional/required layout after their two data operands. `None` means
/// an unsupported op, no matching runtime call, or a first matching call missing that slot;
/// it does not distinguish absent optional layout from malformed required arity. The scan
/// uses stored block/statement order, without liveness or dominance analysis.
pub(crate) fn trailing_layout_operand(
    function: &MirFunction,
    op: MirCollectionOp,
) -> Option<&MirOperand> {
    for block in &function.blocks {
        for statement in &block.statements {
            if radix_mir::collection_ops::statement_collection_op(statement) != Some(op) {
                continue;
            }
            let MirStatementKind::RuntimeCall {
                call: MirRuntimeCall { args, .. },
                ..
            } = &statement.kind
            else {
                continue;
            };
            // Quantized matmul: [left, right, layout]. Gather: [table, ids, layout?].
            let index = match op {
                MirCollectionOp::TensorQuantizedMatMul | MirCollectionOp::TensorGather => 2,
                _ => return None,
            };
            return args.get(index);
        }
    }
    None
}

/// Build the dense one-batch fallback while preserving operand layouts from `shapes`.
///
/// Uses the canonical tile, two f32 shared tiles, per-K-tile barriers, and zero padding.
/// Dimensions are copied, not validated, and no ABI signature is consulted.
pub(super) fn tiled_matmul_from_shapes(shapes: MatMulShapes) -> CollectionKernelPlan {
    let tile = MATMUL_TILE;
    let tile_slots = tile * tile;
    CollectionKernelPlan::TiledMatMul(MatMulPlan {
        dims: crate::kernel_plan::MatMulDims::Literal {
            m: shapes.m,
            k: shapes.k,
            n: shapes.n,
        },
        m: shapes.m,
        k: shapes.k,
        n: shapes.n,
        left_layout: shapes.left_layout,
        right_layout: shapes.right_layout,
        tile,
        workgroup_x: tile,
        workgroup_y: tile,
        shared_memory: MatMulSharedMemory {
            shared_a: SharedMemoryLayout {
                element_byte_width: F32_ELEMENT_BYTE_WIDTH,
                slot_count: tile_slots,
                buffer_name: MATMUL_SHARED_A_BUFFER_NAME.to_owned(),
            },
            shared_b: SharedMemoryLayout {
                element_byte_width: F32_ELEMENT_BYTE_WIDTH,
                slot_count: tile_slots,
                buffer_name: MATMUL_SHARED_B_BUFFER_NAME.to_owned(),
            },
        },
        barriers: matmul_barrier_schedule(),
        oob_padding: OobPaddingPolicy::ZeroFill,
        batch: 1,
        right_batch: 1,
        right_transposed: false,
        right_view: None,
    })
}

impl fmt::Display for PackedAdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnrepresentableLayout { ggml_type_id } => write!(
                f,
                "packed kernel layout GGML type id {ggml_type_id} is unrepresentable \
                 (admitted: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, Q5_0, MXFP4)"
            ),
            Self::NonConstLayout => write!(
                f,
                "packed kernel layout must be a const GGML type id \
                 (F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, Q5_0, MXFP4)"
            ),
        }
    }
}

impl std::error::Error for PackedAdmissionError {}

/// A refused host-side reference dequantization request.
///
/// Length errors identify the expected bytes for one complete layout block; unsupported
/// layout errors are distinct from layout admission, since admitted layouts need not have a
/// formula in [`dequant_packed_block`]. Neither variant emits a diagnostic. For an unsupported
/// layout, dispatch returns `UnrepresentableLayout` without first testing the byte count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedDequantError {
    /// A supported decoder received the wrong number of bytes for one block.
    ///
    /// `expected` is the ABI layout's block byte count; `actual` is the supplied slice length.
    BlockBytesMismatch { expected: u32, actual: usize },
    /// The reference dispatch has no formula for this otherwise representable layout.
    ///
    /// `layout` is the requested ABI storage layout, not a guess derived from the bytes.
    UnrepresentableLayout { layout: PackedStorageLayout },
}

impl fmt::Display for PackedDequantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlockBytesMismatch { expected, actual } => write!(
                f,
                "packed dequant block is {actual} bytes; expected {expected}"
            ),
            Self::UnrepresentableLayout { layout } => write!(
                f,
                "packed dequant has no body for {layout:?} (admitted layouts land per R-PACK-02 unit)"
            ),
        }
    }
}

impl std::error::Error for PackedDequantError {}

/// Expand IEEE-754 binary16 bits to binary32 without rounding finite values.
///
/// Preserves signed zero, normalizes half subnormals, and maps infinities and NaNs by shifting
/// their sign/exponent/payload bits. No NaN canonicalization or explicit quieting is applied.
/// Every `u16` bit pattern is accepted; this function performs no byte-order conversion and
/// cannot report a malformed block. Byte-oriented decoders first read their half in little-endian
/// order. This is the same bit expansion used by `half_to_f32` in `packed_dequant.rs`.
#[must_use]
pub fn ggml_half_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) & 0x1;
    let exp = u32::from(bits >> 10) & 0x1f;
    let frac = u32::from(bits & 0x3ff);
    let bits32 = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Half subnormals have no hidden leading one. Move their highest set bit
            // into f32's implicit position and compensate in the exponent.
            let p = 32 - frac.leading_zeros();
            (sign << 31) | ((p + 102) << 23) | ((frac << (24 - p)) - (1 << 23))
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits32)
}

/// Decode one little-endian `Q8_0` block into 32 logical f32 values.
///
/// The first two bytes hold an f16 scale `d`; the remaining bytes are signed i8 quants.
/// Output `j` is `f32(qs[j]) * d` in logical element order. The scale is not required to be
/// finite, so IEEE special values propagate through multiplication. The slice must contain
/// only this block, not a longer buffer with a block prefix; trailing bytes are an error too.
///
/// # Errors
/// Returns [`PackedDequantError::BlockBytesMismatch`] unless `block` is exactly 34 bytes.
/// Length is checked before indexing; malformed lengths do not panic.
pub fn dequant_q8_0_block(block: &[u8]) -> Result<[f32; 32], PackedDequantError> {
    if block.len() != PackedStorageLayout::Q8_0.block_bytes() as usize {
        return Err(PackedDequantError::BlockBytesMismatch {
            expected: PackedStorageLayout::Q8_0.block_bytes(),
            actual: block.len(),
        });
    }
    let d = ggml_half_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut y = [0.0f32; 32];
    for (j, slot) in y.iter_mut().enumerate() {
        *slot = f32::from(block[2 + j].cast_signed()) * d;
    }
    Ok(y)
}

/// Unpack a `Q4_K` subgroup's 6-bit scale and minimum from the 12-byte scale table.
///
/// The first four groups use low six-bit fields; later groups combine the remaining high
/// bits with packed nibbles. Callers provide `index` in `0..8` and at least 12 bytes, ensured
/// by the enclosing full-superblock check. Violating those bounds can panic on indexing.
fn get_scale_min_k4(index: usize, scales: &[u8]) -> (u8, u8) {
    if index < 4 {
        (scales[index] & 63, scales[index + 4] & 63)
    } else {
        (
            (scales[index + 4] & 0x0f) | ((scales[index - 4] >> 6) << 4),
            (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4),
        )
    }
}

/// Decode one little-endian `Q4_K` superblock into 256 logical f32 values.
///
/// The 144-byte record contains f16 `d` and `dmin`, 12 packed scale/min bytes, then 128 quant
/// bytes. Each 64-value chunk uses two subgroup scale/min pairs: low nibbles produce its
/// first 32 values, high nibbles its next 32. Values are `d * scale * quant - dmin * min`;
/// IEEE nonfinite scales are not rejected.
///
/// # Errors
/// Returns [`PackedDequantError::BlockBytesMismatch`] unless `block` is exactly 144 bytes.
/// Length is checked before slices or indexing, including the 12-byte scale table.
pub fn dequant_q4_k_block(block: &[u8]) -> Result<[f32; 256], PackedDequantError> {
    if block.len() != PackedStorageLayout::Q4_K.block_bytes() as usize {
        return Err(PackedDequantError::BlockBytesMismatch {
            expected: PackedStorageLayout::Q4_K.block_bytes(),
            actual: block.len(),
        });
    }
    let d = ggml_half_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let min = ggml_half_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qs = &block[16..144];
    let mut y = [0.0f32; 256];
    let mut is = 0usize;
    let mut qoff = 0usize;
    // A quant byte couples positions 32 apart, not adjacent output elements;
    // scale/min selection must advance with the paired 32-value subgroups.
    for chunk in [0usize, 64, 128, 192] {
        let (sc, m) = get_scale_min_k4(is, scales);
        let d1 = d * f32::from(sc);
        let m1 = min * f32::from(m);
        let (sc, m) = get_scale_min_k4(is + 1, scales);
        let d2 = d * f32::from(sc);
        let m2 = min * f32::from(m);
        for l in 0..32usize {
            y[chunk + l] = d1 * f32::from(qs[qoff + l] & 0x0f) - m1;
            y[chunk + 32 + l] = d2 * f32::from(qs[qoff + l] >> 4) - m2;
        }
        qoff += 32;
        is += 2;
    }
    Ok(y)
}

/// Decode one complete `Q8_0`, `Q4_K`, `Q5_K`, or `Q6_K` block into owned logical f32 values.
///
/// The result has the layout's logical block length (32 or 256), in element order. `Q5_K` and
/// `Q6_K` delegate to `packed_dequant.rs`. The layout selects the formula; bytes are not
/// self-describing, so a same-sized block of another format cannot be detected here. Exactly
/// one block is expanded; streaming multiple blocks and assembling tensor rows are caller work.
///
/// # Errors
/// Returns [`PackedDequantError::BlockBytesMismatch`] for a wrong-sized supported block.
/// Returns [`PackedDequantError::UnrepresentableLayout`] for every other layout, including
/// admitted F32/F16/BF16, `Q5_0`, and MXFP4. Layout admission is not decoding support.
pub fn dequant_packed_block(
    layout: PackedStorageLayout,
    block: &[u8],
) -> Result<Vec<f32>, PackedDequantError> {
    match layout {
        PackedStorageLayout::Q8_0 => Ok(dequant_q8_0_block(block)?.to_vec()),
        PackedStorageLayout::Q4_K => Ok(dequant_q4_k_block(block)?.to_vec()),
        PackedStorageLayout::Q5_K => Ok(super::packed_dequant::dequant_q5_k(block)?.to_vec()),
        PackedStorageLayout::Q6_K => Ok(super::packed_dequant::dequant_q6_k(block)?.to_vec()),
        other => Err(PackedDequantError::UnrepresentableLayout { layout: other }),
    }
}

/// Compute reference `C[M, N] = A[M, K] * transpose(B[N, K])` in f32.
///
/// `left` and `right` must contain exactly `m * k` and `n * k` values respectively, with all
/// products fitting `usize`. Both are row-major: right row `col` contains that output column's
/// `k` weights. The owned result is row-major `[M, N]`, accumulated in increasing `k` order
/// without explicit fused multiply-add. This helper neither dequantizes nor constrains how
/// the caller materialized its weights.
///
/// Zero rows/columns produce an empty result; zero `k` yields zero-valued output elements.
/// No shape error is returned and nonfinite arithmetic follows ordinary f32 behavior. Builds
/// without debug assertions ignore excess input values, but callers must still provide the
/// exact lengths for consistent behavior across build profiles.
///
/// # Panics
/// Debug assertions reject nonexact input lengths. In any build, undersized buffers can
/// panic when indexed, and output allocation may panic for an unrepresentable size.
/// Dimension-product overflow can panic when overflow checks are enabled.
#[must_use]
pub fn gemm_f32(left: &[f32], m: usize, k: usize, right: &[f32], n: usize) -> Vec<f32> {
    debug_assert_eq!(left.len(), m * k);
    debug_assert_eq!(right.len(), k * n);
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for inner in 0..k {
                acc += left[row * k + inner] * right[col * k + inner];
            }
            out[row * n + col] = acc;
        }
    }
    out
}
