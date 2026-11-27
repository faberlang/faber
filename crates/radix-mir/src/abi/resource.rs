//! Kernel resource records, shape queries, and storage-buffer ABI admission.
//!
//! After HIR-to-MIR lowering, `abi/signature.rs` uses these helpers to assign resource rows to
//! MIR functions. This file owns the rows and their element/count/byte-layout interpretation,
//! not function validation, binding allocation, target capability checks, or execution.
//! `abi/reflection.rs` combines the rows with entry metadata; `abi/launch.rs` derives host
//! binding descriptors and launch geometry. Physical record fields are resolved separately by
//! `crate::resolve_struct_layout`.
//!
//! Callers supply the function's matching `MirValidationContext` type, index, layout, and
//! struct-field tables. Local IDs belong to the function; semantic and index IDs belong to
//! those arenas. Alias walks require acyclic types. Public records are unchecked, including
//! after deserialization: constructing one is not proof of ABI admission. Admission checks,
//! count readers, and reflection each establish only the subset their contracts describe.
//!
//! Literal shape queries preserve axis order and return `None` when dimensions are unavailable;
//! they do not infer shape from a flat count. Checked count readers refuse zero extents, overflow,
//! and sentinel collisions. Opt-in readers represent nonliteral extents with
//! `RUNTIME_SHAPED_ELEMENT_COUNT`; reflection uses zero bytes for their lack of a static minimum.
//! Unsupported layouts and checked-size failures return `MirAbiError`, not diagnostics. Optional
//! shape queries and the matrix predicate suppress some layout failures. Invalid type/index IDs
//! can panic through arena lookup; record packing also requires padded field arithmetic to fit
//! `u32`. These routines leave MIR and semantic/layout facts unchanged, though semantic equality
//! can populate the type table's comparison memo. They allocate metadata without emitting
//! diagnostics, accessing files, launching processes, or executing kernels.

use crate::tensor_type::{Dim, NON_LITERAL_DIM_MESSAGE, dims_product_checked};
use crate::{
    MirAggregateCarrier, MirAggregateFamily, MirCollectionOp, MirFunction, MirKernelAxis,
    MirKernelBuiltin, MirLayoutKind, MirLocalId, MirScalarLayout, MirType, MirValidationContext,
    shader_contract::ShaderStageIoRole,
};
use radix_lexer::Symbol;
use radix_types::{IndexExpr, IndexId, Primitive, Type};
use serde::{Deserialize, Serialize};

use super::{
    ERR_INDEXED_KERNEL_DEVICE_VIEW, ERR_KERNEL_AGGREGATE_LAYOUT, ERR_KERNEL_BUILTIN_SCALAR_INPUT,
    ERR_KERNEL_DEVICE_VIEW_ELEMENT, ERR_KERNEL_DEVICE_VIEW_ELEMENT_COUNT, ERR_KERNEL_INDEX_U32,
    ERR_KERNEL_IO_ELEMENT_MISMATCH, ERR_KERNEL_MATRIX_PARAM, ERR_KERNEL_NEVER_SCALAR,
    ERR_KERNEL_OPAQUE_LAYOUT, ERR_KERNEL_REFLECTION_BYTE_OVERFLOW,
    ERR_KERNEL_REFLECTION_SCALAR_ELEMENT, ERR_KERNEL_SPARSE_STORAGE,
    ERR_KERNEL_TENSOR_STORAGE_LOCUS, ERR_KERNEL_VECTOR_ELEMENT_COUNT, ERR_KERNEL_VECTOR_PARAM,
    ERR_KERNEL_VOID_SCALAR, ERR_KERNEL_WORKGROUP_NONZERO, MirAbiError,
    kernel_atomic_element_count_error, kernel_atomic_param_error, kernel_atomic_reflection_error,
};

/// Originating class-parameter field binding for a flattened kernel resource.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirClassResourceOrigin {
    /// One tensor field (`source_local.field`) bound as its own `StorageBuffer`.
    TensorField(Symbol),
    /// Live scalar/vector fields of `source_local` packed into a `GenusParam` uniform buffer.
    UniformFields(Vec<Symbol>),
}

/// Owned resource metadata for reflection and host binding-size descriptions.
///
/// Layout conversion fills the byte fields but does not validate binding uniqueness or role/access
/// consistency. Producers that know a declaring parameter may attach `shape` and a stage-I/O role
/// afterward; ordinary signature reflection leaves these as `None` and `Other`. Construction and
/// deserialization do not validate the record. Although the strings and shape vector are owned,
/// `element_ty` and `source_local` still require the originating context and function.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirKernelResourceReflection {
    /// Declared bind-group number, not a dense launch-plan vector index.
    pub group: u32,
    /// Declared binding number within `group`; producers must avoid duplicate slots.
    pub binding: u32,
    /// Payload interpretation, including synthetic extent, scratch, and fault channels.
    pub kind: MirKernelResourceKind,
    /// Input/output ABI role, independent of read/write access.
    pub role: MirKernelResourceRole,
    /// Operations the kernel performs on the resource.
    pub access: MirKernelResourceAccess,
    /// Cell type in the accompanying validation context; not necessarily scalar.
    pub element_ty: MirType,
    /// Scalar cell layout, vector lane layout, or `U8` placeholder for a struct cell.
    ///
    /// A `U8` row does not alone prove that `element_ty` is a byte scalar. Consumers requiring a
    /// scalar must also inspect the resource kind and semantic type.
    pub element_layout: MirScalarLayout,
    /// Bytes per reflected cell, including all packed vector lanes or the resolved struct size.
    ///
    /// Generic reflection derives this from `element_ty`, except for the carried `GenusParam`
    /// size. It does not read a scratch kind's `element_bytes`; retain that plan metadata when
    /// sizing multi-field reduction or scan summaries.
    pub element_byte_width: u16,
    /// Number of cells, or [`RUNTIME_SHAPED_ELEMENT_COUNT`] when determined at launch.
    ///
    /// Scan prefix scratch instead uses zero as a launch-sized capacity placeholder; zero is not
    /// the runtime-shaped sentinel and does not describe an empty scan result.
    pub element_count: u64,
    /// Declaration-order literal tensor dimensions, when a producer can recover them.
    ///
    /// `None` means no concrete declared shape was attached, including when a resource has no
    /// tensor parameter or has runtime dimensions. `Some(vec![])` is a literal rank-zero shape.
    /// The flattened count cannot distinguish `[4, 4]` from `[16]`; this data type does not check
    /// shape/count agreement.
    pub shape: Option<Vec<u64>>,
    /// Reflected byte length; zero for a runtime-shaped resource with no ABI minimum.
    ///
    /// The host must size runtime bindings from the actual argument rather than allocate zero
    /// bytes. For concrete counts, layout conversion checks the reflected cell-width/count
    /// multiplication, which can also yield zero for a zero count or width. This is not a complete
    /// scratch-allocation contract: scan prefix capacity and multi-field summary widths belong to
    /// the operation's plan.
    pub buffer_byte_len: u64,
    /// Originating local in the kernel function, or `None` for a resource without a carried local.
    pub source_local: Option<MirLocalId>,
    /// Owned source name when supplied by the producer; `None` is not a missing binding.
    pub source_name: Option<String>,
    /// Class-parameter flattening provenance, when this resource comes from a flattened class
    /// parameter's tensor field or packed live uniform fields.
    #[serde(default)]
    pub class_origin: Option<MirClassResourceOrigin>,
    /// Declared stage-I/O role, so consumers need not infer meaning from source-name spelling.
    ///
    /// [`ShaderStageIoRole::Other`] is the default when reflection has no role information.
    pub stage_io_role: ShaderStageIoRole,
}

/// A logical kernel ABI resource before layout and byte-size reflection.
///
/// Signature producers assign slots, roles, access, and cell types. Constructing this record does
/// not check them. `element_ty` refers to the same type/layout context as its kernel; cell counts
/// must not be treated as byte lengths. Synthetic launch channels need not have source provenance.
/// Resource-list order is independent of declared binding numbers; consumers must use the carried
/// `(group, binding)` pair rather than assume a vector index is an ABI slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirKernelResource {
    /// Declared bind-group number, normally zero for synthesized signatures.
    pub group: u32,
    /// Declared binding number within the group, not a position in role-ordered resource lists.
    pub binding: u32,
    /// Interpretation of the payload and who supplies it at launch.
    pub kind: MirKernelResourceKind,
    /// Input/output position in the ABI, not a mutability guarantee.
    pub role: MirKernelResourceRole,
    /// Kernel-side read/write requirements used to derive shader binding access.
    pub access: MirKernelResourceAccess,
    /// Type of one cell: scalar, packed vector, or admitted record in the kernel's context.
    pub element_ty: MirType,
    /// Cell count, or [`RUNTIME_SHAPED_ELEMENT_COUNT`]; test before doing size arithmetic.
    ///
    /// Zero is also used for scan prefix scratch whose capacity comes from the launch plan. For
    /// ordinary tensor buffers, literal count admission requires positive dimensions.
    pub element_count: u64,
    /// Originating function-local ID, when carried; `None` also covers synthetic buffers.
    pub source_local: Option<MirLocalId>,
    /// Source name when available; absence does not affect resource identity or binding.
    pub source_name: Option<String>,
    /// Projection for a reduced-count buffer produced by an axis reduction, otherwise `None`.
    ///
    /// Carried into `crate::device_program::BufferVersion` so consumers do not reconstruct an axis
    /// from element count: reducing either axis of `[4, 4]` yields four cells but different maps.
    pub reduced_projection: Option<ReducedProjection>,
    /// Class-parameter flattening provenance, when this resource comes from a flattened class
    /// parameter's tensor field or packed live uniform fields.
    pub class_origin: Option<MirClassResourceOrigin>,
}

impl MirKernelResourceReflection {
    /// Return the originating struct field symbol when this resource represents one flattened tensor field.
    #[must_use]
    pub fn source_field(&self) -> Option<Symbol> {
        match self.class_origin {
            Some(MirClassResourceOrigin::TensorField(field)) => Some(field),
            _ => None,
        }
    }

    /// Return the declaration-ordered live uniform fields packed into this `GenusParam`, when explicit.
    #[must_use]
    pub fn uniform_fields(&self) -> Option<&[Symbol]> {
        match &self.class_origin {
            Some(MirClassResourceOrigin::UniformFields(fields)) => Some(fields.as_slice()),
            _ => None,
        }
    }
}

impl MirKernelResource {
    /// Return the originating struct field symbol when this resource represents one flattened tensor field.
    #[must_use]
    pub fn source_field(&self) -> Option<Symbol> {
        match self.class_origin {
            Some(MirClassResourceOrigin::TensorField(field)) => Some(field),
            _ => None,
        }
    }

    /// Return the declaration-ordered live uniform fields packed into this `GenusParam`, when explicit.
    #[must_use]
    pub fn uniform_fields(&self) -> Option<&[Symbol]> {
        match &self.class_origin {
            Some(MirClassResourceOrigin::UniformFields(fields)) => Some(fields.as_slice()),
            _ => None,
        }
    }
}

/// Producer-defined map from a keep-dimensions flat index to a reduced buffer.
///
/// `axis_extent` is the removed axis's extent and `inner_stride` is the product of dimensions after
/// it. Both must be nonzero and their product must fit `u64` for an exact projection. For `[4, 4]`,
/// reducing axis zero uses `{axis_extent: 4, inner_stride: 4}`; reducing axis one uses
/// `{axis_extent: 4, inner_stride: 1}`. The reduced counts agree, but the index mappings do not.
/// Construction is unchecked; this record does not carry the source shape or an index bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReducedProjection {
    /// Removed-axis extent, `dims[axis]`; must be nonzero for index evaluation.
    pub axis_extent: u64,
    /// Product of dimensions after the axis; one for the last axis, never zero for valid input.
    pub inner_stride: u64,
}

impl ReducedProjection {
    /// Project a keep-dimensions flat index into the reduced buffer.
    ///
    /// The exact map is `(flat / (axis_extent * inner_stride)) * inner_stride +
    /// (flat % inner_stride)`. For the last axis it simplifies to `flat / axis_extent`.
    /// The caller must provide a valid source index and an exact, nonzero projection: this method
    /// checks no bounds and uses saturating multiplication, not an overflow error. The quotient
    /// selects the group before the removed axis, while the remainder preserves the position
    /// after it; saturating arithmetic does not make an overflowing projection exact.
    ///
    /// # Panics
    ///
    /// Panics if either `axis_extent` or `inner_stride` is zero, because the divisor is then zero.
    #[must_use]
    pub fn reduced_index(self, flat: u64) -> u64 {
        let width = self.axis_extent.saturating_mul(self.inner_stride);
        (flat / width).saturating_mul(self.inner_stride) + (flat % self.inner_stride)
    }
}

/// A kernel parameter supplied by an invocation builtin rather than a buffer binding.
///
/// Its local and type must belong to the kernel and its validation context. Signature synthesis
/// must check that the parameter type can receive the builtin's value; reflection checks only that
/// a scalar layout is available and does not perform a builtin-specific type conversion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirKernelBuiltinInput {
    /// Parameter's local ID in the kernel function.
    pub local: MirLocalId,
    /// Source parameter name when available; builtin identity does not depend on this string.
    pub source_name: Option<String>,
    /// Invocation value required by the parameter.
    pub builtin: MirKernelBuiltin,
    /// Parameter type in the matching validation context; reflection requires a scalar layout.
    pub ty: MirType,
}

/// A builtin parameter with its axis and resolved scalar layout for emission or reflection.
///
/// Conversion checks scalar layout only; builtin-specific type admission belongs to signature
/// synthesis. This record does not allocate a resource slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirKernelBuiltinInputReflection {
    /// Parameter's local ID in the reflected kernel function.
    pub source_local: MirLocalId,
    /// Owned source name when available, otherwise `None`.
    pub source_name: Option<String>,
    /// Invocation builtin providing this parameter.
    pub builtin: MirKernelBuiltin,
    /// Per-axis coordinate reported by `MirKernelBuiltin::axis`.
    ///
    /// Vector-valued builtins report `X` as a placeholder, not a claim that only x is consumed.
    pub axis: MirKernelAxis,
    /// Semantic parameter type in the accompanying validation context.
    pub ty: MirType,
    /// Scalar layout resolved from `ty`; not a buffer-cell byte encoding.
    pub layout: MirScalarLayout,
}

/// Payload category of a kernel resource, including non-argument launch infrastructure.
///
/// The category supplements role/access: an input slot may be an extent, a by-value parameter, or
/// a buffer. Host argument binders must distinguish these from dispatcher-owned scratch and faults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirKernelResourceKind {
    /// Ordinary scalar, tensor, vector, or record cells described by the resource's element type.
    StorageBuffer,
    /// Host-supplied `u32` count used by whole-dispatch guards instead of static thread coverage.
    ///
    /// Represented as an ordinary extra input resource so binding allocation and launch planning
    /// enumerate the channel alongside data buffers. Unlike [`Self::TensorAxisExtent`], it carries
    /// no identity for a particular tensor or axis.
    RuntimeExtent,
    /// One tensor parameter's axis extent supplied at launch.
    ///
    /// A count-one, read-only `u32` input; the host derives its value from the argument's shape.
    /// Signature synthesis adds it for explicit `MirValueKind::TensorExtent` reads and for
    /// collection recipes needing axis facts. Its presence does not imply that the declared
    /// dimension is nonliteral: scan signatures also carry literal axes.
    TensorAxisExtent {
        /// Declared binding of the tensor parameter's storage-buffer resource.
        tensor_binding: u32,
        /// Zero-based axis within that tensor's shape.
        axis: u32,
    },
    /// A count-one, read-only struct parameter passed by value rather than as a tensor element.
    ///
    /// `element_ty` is the struct type. Reflection uses a raw-byte layout placeholder and this
    /// size, so scalar-only consumers must refuse it. Field packing requires the separately
    /// resolved struct layout; this resource does not contain a field table.
    GenusParam {
        /// Resolved struct size in bytes; reflection requires it to fit a `u16` cell width.
        size_bytes: u32,
    },
    /// Dispatcher-owned partial results of a whole-grid reduction, or scan summary records.
    ///
    /// Read/write scratch written by an earlier pass and consumed by a later pass. It is not a
    /// host tensor argument; argument binders must skip it and bind dispatcher storage at this
    /// slot. The carried record width can include coordinates and flags beyond `element_ty`.
    PartialsScratch {
        /// Maximum number of partial-result records reserved across all groups.
        cap: u32,
        /// Plan-defined bytes per record, including any coordinate and `seen` fields.
        element_bytes: u32,
    },
    /// Dispatcher-owned scan prefixes, written in the first pass and read in the third.
    ///
    /// The launch source extent determines the padded chunk allocation, not a host argument.
    /// Signature synthesis records an element count of zero as a placeholder for that allocation.
    PrefixScratch {
        /// Bytes per prefix cell, including cells padding the final chunk.
        element_bytes: u32,
    },
    /// Count-one `u32` input supplying a tensor parameter's total element count for bounds checks.
    ///
    /// The host supplies the product of the actual argument dimensions.
    TensorElementCount {
        /// Declared binding of the corresponding tensor storage buffer.
        tensor_binding: u32,
    },
    /// Dispatcher-owned, read/write fault record with one `u32` slot per reflected fault site.
    ///
    /// Not a host tensor argument. Signature synthesis assigns its binding after other resources;
    /// host argument binders must skip it and bind fault-arena storage at its declared slot.
    FaultRecord {
        /// Number of slots, matching the kernel reflection's dense fault-site list.
        sites: u32,
    },
}

impl MirKernelResourceKind {
    /// Return the fixed lowercase, hyphenated resource-kind label used in descriptions.
    ///
    /// Embedded counts, bindings, and sizes do not affect this label.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::StorageBuffer => "storage-buffer",
            Self::RuntimeExtent => "runtime-extent",
            Self::TensorAxisExtent { .. } => "tensor-axis-extent",
            Self::GenusParam { .. } => "genus-param",
            Self::PartialsScratch { .. } => "partials-scratch",
            Self::PrefixScratch { .. } => "prefix-scratch",
            Self::TensorElementCount { .. } => "tensor-element-count",
            Self::FaultRecord { .. } => "fault-record",
        }
    }
}

/// Logical input/output role in the kernel ABI; access is recorded separately.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirKernelResourceRole {
    /// An input-side resource, which may still be writable state.
    Input,
    /// A result-side resource, including synthetic return buffers.
    Output,
}

/// Kernel-side operations required on a resource before shader binding-access conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirKernelResourceAccess {
    /// Kernel reads without writing.
    Read,
    /// Kernel writes without requiring reads; shader binding access is widened to read/write.
    Write,
    /// Kernel both reads and writes.
    ReadWrite,
}

/// Shader storage access derived from resource access; there is no write-only binding case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirKernelShaderAccess {
    /// Read-only shader access, derived from a read-only resource.
    Read,
    /// Writable shader access, derived from either write-only or read/write resource access.
    ReadWrite,
}

/// Host buffer-binding category corresponding to shader storage access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirKernelBufferBindingKind {
    /// Storage visible to the shader for reads only.
    ReadOnlyStorage,
    /// Storage visible for both reads and writes.
    Storage,
}

impl MirKernelShaderAccess {
    /// Return the shader access label, `read` or `read_write`.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::ReadWrite => "read_write",
        }
    }
}

impl MirKernelBufferBindingKind {
    /// Return the host descriptor label, `read-only-storage` or `storage`.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::ReadOnlyStorage => "read-only-storage",
            Self::Storage => "storage",
        }
    }
}

/// Bind group assigned by ordinary signature synthesis; binding numbers vary within this group.
pub(crate) const DEFAULT_KERNEL_RESOURCE_GROUP: u32 = 0;

/// Local invocation dimensions of one workgroup, in lanes per axis.
///
/// Fields are unchecked. Signature reflection rejects zero components; effective-workgroup count
/// calculation defensively treats them as one without changing the stored values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirWorkgroupSize {
    /// Lanes along the local x axis.
    pub x: u32,
    /// Lanes along the local y axis; one for a one-dimensional workgroup.
    pub y: u32,
    /// Lanes along the local z axis; one for a one-dimensional workgroup.
    pub z: u32,
}

/// Logical dispatch coverage before collection-operation-aware workgroup conversion.
///
/// Most kernels count invocations; matrix multiplication signatures count output tiles instead.
/// The function body determines the interpretation in [`collection_op_workgroup_count`]. Fields
/// are unchecked, and zero coverage is preserved as zero workgroups on that axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirKernelDispatchSize {
    /// Logical coverage along x, in invocations or tiles according to the kernel family.
    pub x: u64,
    /// Logical coverage along y; one for ordinary one-dimensional dispatch.
    pub y: u64,
    /// Logical coverage along z; one for ordinary one-dimensional dispatch.
    pub z: u64,
}

/// Host launch counts measured in workgroups, not local lanes or buffer elements.
///
/// This data type does not check target limits or require nonzero counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirKernelWorkgroupCount {
    /// Workgroups along the global x axis.
    pub x: u64,
    /// Workgroups along the global y axis.
    pub y: u64,
    /// Workgroups along the global z axis.
    pub z: u64,
}

/// Compute launch counts using the function body's dispatch-unit convention.
///
/// This is a syntactic classification of collection runtime-call statements in any block:
///
/// - Dense, quantized, and grouped matrix multiplication interpret `dispatch_size` as an output
///   tile grid, so the workgroup count is the grid unchanged. Dividing it by the local tile size
///   would under-launch: a `2 x 2` tile grid needs four workgroups, not one `8 x 8` workgroup.
/// - All other bodies use componentwise ceiling division of invocation coverage by `effective`.
///
/// The caller must supply the dispatch grid and effective emission workgroup for this function.
/// Zero effective components are treated as one for division; zero dispatch components stay zero.
/// A matching statement selects the tile convention without checking reachability, result liveness,
/// arguments, or callees. Producers must supply a body and grid with one dispatch convention.
/// This helper establishes neither kernel validity nor target launch limits.
/// `MirKernelReflection::apply_effective_workgroup` uses it to reconcile default signature
/// reflection with the emitted launch geometry.
#[must_use]
pub fn collection_op_workgroup_count(
    function: &MirFunction,
    dispatch_size: MirKernelDispatchSize,
    effective: MirWorkgroupSize,
) -> MirKernelWorkgroupCount {
    if kernel_has_collection_op(function, |op| {
        matches!(
            op,
            MirCollectionOp::TensorMatMul
                | MirCollectionOp::TensorQuantizedMatMul
                | MirCollectionOp::TensorGroupedMatMul
        )
    }) {
        return MirKernelWorkgroupCount {
            x: dispatch_size.x,
            y: dispatch_size.y,
            z: dispatch_size.z,
        };
    }
    MirKernelWorkgroupCount {
        x: effective_ceil_dimension(dispatch_size.x, effective.x),
        y: effective_ceil_dimension(dispatch_size.y, effective.y),
        z: effective_ceil_dimension(dispatch_size.z, effective.z),
    }
}

/// Test collection operations in block/statement order, stopping at the first predicate match.
///
/// Uses the shared statement classifier so dispatch counting and contract resolution recognize the
/// same operations. Does not inspect terminators or descend into callees.
pub(crate) fn kernel_has_collection_op(
    function: &MirFunction,
    mut predicate: impl FnMut(MirCollectionOp) -> bool,
) -> bool {
    for block in &function.blocks {
        for statement in &block.statements {
            let Some(op) = crate::collection_ops::statement_collection_op(statement) else {
                continue;
            };
            if predicate(op) {
                return true;
            }
        }
    }
    false
}

/// Ceiling division that treats a zero local lane count as one.
///
/// Effective-workgroup callers are infallible; strict signature reflection checks zero separately.
/// `div_ceil` avoids the overflow risk of adding `workgroup - 1` to a large dispatch count.
fn effective_ceil_dimension(dispatch: u64, workgroup: u32) -> u64 {
    dispatch.div_ceil(u64::from(workgroup.max(1)))
}

/// Strict signature-grid division, returning a workgroup-size error for a zero local dimension.
pub(crate) fn ceil_div_dimension(dispatch: u64, workgroup: u32) -> Result<u64, MirAbiError> {
    if workgroup == 0 {
        return Err(MirAbiError::new(ERR_KERNEL_WORKGROUP_NONZERO));
    }
    Ok(effective_ceil_dimension(dispatch, workgroup))
}

/// Resolve a resource's cell layout and static byte length without changing its ABI identity.
///
/// Struct parameters use their carried size; record elements use resolved field layout. Both use
/// `U8` as a raw-byte placeholder, whereas vectors retain the lane layout and widen the cell size.
/// Shapes and stage-I/O roles are not inferred; runtime-shaped tensors get zero byte length.
/// `GenusParam` instead always uses checked multiplication and rejects a runtime-shaped count.
/// Scratch `cap` and `element_bytes` are copied inside `kind` but do not affect this conversion's
/// width or length calculation; consumers needing their plan-defined allocation must retain them.
///
/// Returns layout refusals, unsupported-element errors, or checked byte-width/length overflow.
/// Callers must have admitted the resource already: this conversion is not a substitute for view
/// storage/locus, dimension, role/access, or binding-uniqueness checks. Source provenance and ABI
/// slots are preserved; reduced-index projection metadata is not part of the reflection record.
pub(crate) fn reflect_kernel_resource(
    resource: &MirKernelResource,
    validation: &MirValidationContext<'_>,
) -> Result<MirKernelResourceReflection, MirAbiError> {
    if let MirKernelResourceKind::GenusParam { size_bytes } = resource.kind {
        // The size comes from signature synthesis, not scalar layout. Keep a raw-byte placeholder
        // so record packing uses the separate field table rather than mistaking the cell for U8.
        let element_byte_width = u16::try_from(size_bytes)
            .map_err(|_| MirAbiError::new(ERR_KERNEL_REFLECTION_BYTE_OVERFLOW))?;
        return Ok(MirKernelResourceReflection {
            group: resource.group,
            binding: resource.binding,
            kind: resource.kind,
            role: resource.role,
            access: resource.access,
            element_ty: resource.element_ty,
            element_layout: MirScalarLayout::U8,
            element_byte_width,
            element_count: resource.element_count,
            shape: None,
            buffer_byte_len: kernel_buffer_byte_len(element_byte_width, resource.element_count)?,
            source_local: resource.source_local,
            source_name: resource.source_name.clone(),
            class_origin: resource.class_origin.clone(),
            stage_io_role: ShaderStageIoRole::Other,
        });
    }
    let layout = validation
        .layouts
        .layout_for_type(resource.element_ty)
        .map_err(|error| MirAbiError::new(error.message))?;
    // Only a genus parameter's carried size is handled specially above. Other kinds, including
    // scratch, retain their plan metadata in `kind` while this path sizes the semantic cell.
    // Packed vectors include every lane in the cell size; register alignment
    // is not a storage stride (f32×3 is 12 bytes, not 16).
    let mut lanes_per_cell = 1u16;
    // A record element's byte width is the resolved struct size, not a scalar
    // width; `element_layout` is the raw-byte placeholder (`U8`), as for a
    // genus parameter. A consumer that needs a scalar element must test
    // `element_ty` first and refuse.
    let mut record_byte_width = None;
    let element_layout = match layout.kind {
        MirLayoutKind::Scalar(element_layout) => element_layout,
        MirLayoutKind::DeviceVector(vector) if matches!(vector.width, 2..=4) => {
            lanes_per_cell = u16::from(vector.width);
            vector.element
        }
        MirLayoutKind::Aggregate(aggregate)
            if aggregate.family == MirAggregateFamily::Struct
                && aggregate.carrier == MirAggregateCarrier::PhysicalValue =>
        {
            let struct_layout = crate::resolve_struct_layout(resource.element_ty, validation)
                .map_err(|refusal| {
                    MirAbiError::with_detail(
                        format!("kernel device view element: {}", refusal.reason()),
                        "mir_kernel_record_element_layout_unsupported",
                        refusal.identifier(),
                    )
                })?;
            record_byte_width = Some(
                u16::try_from(struct_layout.size)
                    .map_err(|_| MirAbiError::new(ERR_KERNEL_REFLECTION_BYTE_OVERFLOW))?,
            );
            MirScalarLayout::U8
        }
        MirLayoutKind::Atomic(atomic) => {
            return Err(MirAbiError::new(kernel_atomic_reflection_error(
                atomic.element,
            )));
        }
        _ => return Err(MirAbiError::new(ERR_KERNEL_REFLECTION_SCALAR_ELEMENT)),
    };
    let element_byte_width = match record_byte_width {
        Some(width) => width,
        // A by-value vector resource can carry packed i8 register lanes even
        // though i8 is not an ordinary scalar storage-buffer element.
        None if lanes_per_cell > 1 && element_layout == MirScalarLayout::I8 => lanes_per_cell,
        None => kernel_element_byte_width(element_layout)? * lanes_per_cell,
    };
    // A runtime-shaped resource has no static byte length: reflection records 0
    // ("no ABI minimum"); the host sizes the binding from the argument.
    let buffer_byte_len = if resource.is_runtime_shaped() {
        0
    } else {
        kernel_buffer_byte_len(element_byte_width, resource.element_count)?
    };
    Ok(MirKernelResourceReflection {
        group: resource.group,
        binding: resource.binding,
        kind: resource.kind,
        role: resource.role,
        access: resource.access,
        element_ty: resource.element_ty,
        element_layout,
        element_byte_width,
        element_count: resource.element_count,
        shape: None,
        buffer_byte_len,
        source_local: resource.source_local,
        source_name: resource.source_name.clone(),
        class_origin: resource.class_origin.clone(),
        stage_io_role: ShaderStageIoRole::Other,
    })
}

/// Multiply a concrete cell count by byte width with checked `u64` arithmetic.
///
/// Rejects the runtime-shaped sentinel before multiplication: a launch-time extent is not an
/// allocation size. Zero concrete counts/widths are not rejected here; their admission is upstream.
pub(crate) fn kernel_buffer_byte_len(
    element_byte_width: u16,
    element_count: u64,
) -> Result<u64, MirAbiError> {
    if element_count == RUNTIME_SHAPED_ELEMENT_COUNT {
        return Err(MirAbiError::new(ERR_RUNTIME_SHAPED_BYTE_LEN));
    }
    u64::from(element_byte_width)
        .checked_mul(element_count)
        .ok_or_else(|| MirAbiError::new(ERR_KERNEL_REFLECTION_BYTE_OVERFLOW))
}

/// Read declaration-order literal tensor dimensions for a kernel parameter's local ID.
///
/// `source_local` must refer to `function`, and parameter types and shape indexes must belong to
/// `validation`. `None` input means no source parameter; otherwise a missing parameter, non-tensor
/// type, or any nonliteral dimension returns `None`. Only `function.params` is searched, not the
/// local or temporary declarations. Tensor type aliases are followed, but index expressions are
/// not evaluated and no shape is reconstructed from an element count. This is metadata extraction,
/// not dimension admission: zero literal dimensions are copied, and a literal empty shape tuple
/// yields `Some(vec![])`.
///
/// # Panics
///
/// Panics on out-of-range type or shape IDs through arena lookup.
#[must_use]
pub fn kernel_param_shape(
    source_local: Option<MirLocalId>,
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Option<Vec<u64>> {
    kernel_resource_shape(source_local, None, function, validation)
}

/// Read declaration-order literal tensor dimensions for a kernel parameter or flattened class field.
#[must_use]
pub fn kernel_resource_shape(
    source_local: Option<MirLocalId>,
    source_field: Option<Symbol>,
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Option<Vec<u64>> {
    let ty =
        crate::class_param::resource_tensor_type(source_local, source_field, function, validation)?;
    tensor_param_shape_dims(ty, validation)
}

/// Read a tensor shape from a zero-based tuple result slot, or from a non-tuple result.
///
/// For a direct tuple return, `None` means the slot is out of range, not a tensor, or has a
/// nonliteral dimension. Aliases around a slot's tensor type are followed. Scalar tuple slots
/// return `None`, not a rank-zero shape. A non-tuple return delegates to [`kernel_result_shape`]
/// regardless of `index`, including that helper's scalar `Some(vec![])` result; aliases of an
/// outer tuple are not unwrapped for slot selection.
///
/// No dimension positivity or product check is performed. Supply the function's own type/index
/// context; the returned vector is owned and preserves declaration order.
///
/// # Panics
///
/// Panics on out-of-range type or shape IDs through arena lookup.
pub fn kernel_result_slot_shape(
    function: &MirFunction,
    index: u32,
    validation: &MirValidationContext<'_>,
) -> Option<Vec<u64>> {
    match validation.types.get(function.return_ty.semantic_id()) {
        Type::Tuple(elements) => {
            let ty = *elements.get(index as usize)?;
            tensor_param_shape_dims(MirType::semantic(ty), validation)
        }
        _ => kernel_result_shape(function, validation),
    }
}

/// Read literal tensor dimensions from a function local, including a subchain intermediate.
///
/// Searches `function.locals` by ID, not vector position, without searching the separate parameter
/// or temporary lists. Returns `None` when the local is absent, not tensor-typed after alias
/// resolution, or has any nonliteral dimension. Dimensions retain declaration order without
/// positivity or product checks; an empty literal shape tuple yields `Some(vec![])`.
///
/// # Panics
///
/// Panics if the local's type or shape IDs are outside the supplied validation context's arenas.
pub fn kernel_local_shape(
    function: &MirFunction,
    local: MirLocalId,
    validation: &MirValidationContext<'_>,
) -> Option<Vec<u64>> {
    let local = function
        .locals
        .iter()
        .find(|candidate| candidate.id == local)?;
    tensor_param_shape_dims(local.ty, validation)
}

/// Read literal dimensions of a tensor return, or the empty shape of an admitted scalar return.
///
/// Tensor aliases are followed. `Some(vec![])` represents a rank-zero scalar with one element,
/// or a tensor whose literal shape tuple is empty. Scalars require an admitted kernel element
/// layout; the unsized `float` default is excluded even though its layout is `F64`. A nonliteral
/// tensor dimension, unsupported non-tensor result, or unavailable fallback layout yields `None`;
/// layout errors are suppressed. Literal tensor dimensions are copied without positivity or
/// product checks, and symbolic index expressions are not evaluated.
///
/// Use the same type/index/layout context as the function. This returns metadata, not proof that
/// the result has an admitted storage-buffer ABI.
///
/// # Panics
///
/// Panics on out-of-range type or shape IDs through arena lookup.
#[must_use]
pub fn kernel_result_shape(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Option<Vec<u64>> {
    tensor_param_shape_dims(function.return_ty, validation).or_else(|| {
        // A scalar result is a rank-0 value of one element: its shape is `[]`.
        let layout = validation
            .layouts
            .layout_for_type(function.return_ty)
            .ok()?;
        (!crate::tensor_type::is_default_float_type(function.return_ty, validation)
            && matches!(
                layout.kind,
                MirLayoutKind::Scalar(scalar)
                    if crate::tensor_type::is_kernel_element_layout(scalar)
            ))
        .then(Vec::new)
    })
}

/// Follow aliases to a tensor, then extract only literal shape dimensions.
/// Non-tensors return `None`; alias cycles are outside the valid-type contract.
fn tensor_param_shape_dims(ty: MirType, validation: &MirValidationContext<'_>) -> Option<Vec<u64>> {
    match validation.types.get(ty.semantic_id()) {
        Type::Tensor(_, shape) => tensor_shape_dims(*shape, validation),
        Type::Alias(_, target) => tensor_param_shape_dims(MirType::semantic(*target), validation),
        _ => None,
    }
}

/// Read a literal as rank one or a tuple as its ordered dimension list.
/// Nonliteral members make the whole result `None`; empty tuples and zero literals are preserved.
fn tensor_shape_dims(shape: IndexId, validation: &MirValidationContext<'_>) -> Option<Vec<u64>> {
    match validation.types.get_index(shape) {
        IndexExpr::Literal(count) => Some(vec![*count]),
        IndexExpr::Tuple(dims) => dims
            .iter()
            .map(|dim| match validation.types.get_index(*dim) {
                IndexExpr::Literal(count) => Some(*count),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

/// Reflect a builtin parameter's scalar layout and axis without allocating a buffer binding.
/// Layout lookup failures propagate as ABI errors; nonscalar layouts are refused. This does not
/// enforce the builtin's semantic input type, which signature construction must have checked.
pub(crate) fn reflect_kernel_builtin_input(
    input: &MirKernelBuiltinInput,
    validation: &MirValidationContext<'_>,
) -> Result<MirKernelBuiltinInputReflection, MirAbiError> {
    let layout = validation
        .layouts
        .layout_for_type(input.ty)
        .map_err(|error| MirAbiError::new(error.message))?;
    let MirLayoutKind::Scalar(scalar) = layout.kind else {
        return Err(MirAbiError::new(ERR_KERNEL_BUILTIN_SCALAR_INPUT));
    };
    Ok(MirKernelBuiltinInputReflection {
        source_local: input.local,
        source_name: input.source_name.clone(),
        builtin: input.builtin,
        axis: input.builtin.axis(),
        ty: input.ty,
        layout: scalar,
    })
}

/// Require semantic type equality in the supplied type table, ignoring physical layout IDs.
/// Returns the shared input/output mismatch error; element counts must be checked separately.
/// The type table may memoize the comparison, but no semantic types or layout facts are changed.
pub(crate) fn require_same_element_type(
    input: MirType,
    output: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    if validation
        .types
        .equals(input.semantic_id(), output.semantic_id())
    {
        Ok(())
    } else {
        Err(MirAbiError::new(ERR_KERNEL_IO_ELEMENT_MISMATCH))
    }
}

/// Recognize only a direct primitive void result; this test does not walk aliases.
pub(crate) fn is_vacuum(ty: MirType, validation: &MirValidationContext<'_>) -> bool {
    matches!(
        validation.types.get(ty.semantic_id()),
        Type::Primitive(Primitive::Vacuum)
    )
}

/// Count direct, nonempty tuple results for the multi-output resource ABI.
/// Returns `None` for other returns, including empty tuples and aliases of tuple types; element
/// admission is separate from recognizing this outer result shape.
pub(crate) fn result_tuple_count(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Option<usize> {
    match validation.types.get(function.return_ty.semantic_id()) {
        Type::Tuple(elements) if !elements.is_empty() => Some(elements.len()),
        _ => None,
    }
}

/// Require an exact scalar `U32` layout for an invocation index; no integer coercion is attempted.
/// Propagates missing layout facts or returns the kernel-index-type error for another layout.
pub(crate) fn require_u32_index(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    let layout = validation
        .layouts
        .layout_for_type(ty)
        .map_err(|error| MirAbiError::new(error.message))?;
    if layout.kind == MirLayoutKind::Scalar(MirScalarLayout::U32) {
        Ok(())
    } else {
        Err(MirAbiError::new(ERR_KERNEL_INDEX_U32))
    }
}

/// Resolve a direct struct parameter's field layout for by-value packing.
/// Returns `Ok(None)` for a non-struct semantic type, including an alias not already normalized.
/// Struct-layout refusal becomes an ABI error naming the resolver's reason; success carries the
/// resolved size, alignment, and fields rather than a scalar interpretation.
pub(crate) fn genus_param_layout(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<Option<crate::MirStructLayout>, MirAbiError> {
    if !matches!(
        validation.types.as_table().get(ty.semantic_id()),
        Type::Struct(_)
    ) {
        return Ok(None);
    }
    crate::resolve_struct_layout(ty, validation)
        .map(Some)
        .map_err(|refusal| {
            MirAbiError::new(format!("device genus parameter: {}", refusal.reason()))
        })
}

/// Resolve the packed uniform layout of a flattened class parameter's live uniform fields.
pub(crate) fn genus_uniform_layout(
    ty: MirType,
    uniform_fields: &[Symbol],
    validation: &MirValidationContext<'_>,
) -> Result<crate::MirStructLayout, MirAbiError> {
    crate::struct_layout::resolve_struct_uniform_layout(ty, validation, uniform_fields).map_err(
        |refusal| MirAbiError::new(format!("device genus parameter: {}", refusal.reason())),
    )
}

/// Recognize an admitted packed vector parameter after resolving its physical layout.
/// Returns `Ok(None)` for a non-vector layout. Only widths two and four with admitted kernel lanes
/// or signed byte lanes succeed. Signed bytes are allowed for packed registers even though they
/// are not ordinary scalar buffer elements. Missing layouts and unsupported vectors return errors;
/// matrices are left for the caller's matrix gate rather than rejected by this recognizer.
pub(crate) fn vector_param_layout(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<Option<crate::MirDeviceVectorLayout>, MirAbiError> {
    let layout = validation
        .layouts
        .layout_for_type(ty)
        .map_err(|error| MirAbiError::new(error.message))?;
    let MirLayoutKind::DeviceVector(vector) = layout.kind else {
        return Ok(None);
    };
    if matches!(vector.width, 2 | 4)
        && (crate::tensor_type::is_kernel_element_layout(vector.element)
            // Signed i8 is not an ordinary storage-buffer element today, but
            // it is a legal packed register-vector lane for by-value params.
            || vector.element == crate::MirScalarLayout::I8)
    {
        Ok(Some(vector))
    } else {
        Err(MirAbiError::new(ERR_KERNEL_VECTOR_PARAM))
    }
}

/// Select a scalar cell type or admit a tensor view and return its semantic element type.
///
/// Scalars must be kernel buffer elements; the unsized `float` default is refused despite its
/// inferred `F64` layout. Views must meet `require_kernel_device_view`, with host-owned host-locus
/// tensors admitted only when explicitly enabled for the entry boundary. This opt-in describes
/// admission, not an implicit host-to-device transfer.
///
/// Vector parameters use their separate recognizer, so standalone vector/matrix layouts and other
/// unsupported layout families are errors here. Alias traversal applies to tensor element lookup.
pub(crate) fn buffer_element_type(
    ty: MirType,
    validation: &MirValidationContext<'_>,
    allow_host_owned_tensor_entry: bool,
) -> Result<MirType, MirAbiError> {
    let layout = validation
        .layouts
        .layout_for_type(ty)
        .map_err(|error| MirAbiError::new(error.message))?;
    match layout.kind {
        MirLayoutKind::Scalar(scalar)
            if crate::tensor_type::is_kernel_element_layout(scalar)
                && !crate::tensor_type::is_default_float_type(ty, validation) =>
        {
            Ok(ty)
        }
        MirLayoutKind::Scalar(scalar) => Err(MirAbiError::with_detail(
            format!("kernel scalar layout {}", scalar.spelling()),
            "mir_kernel_scalar_layout_unsupported",
            scalar.spelling(),
        )),
        MirLayoutKind::DeviceView(view) => {
            require_kernel_device_view(view, validation, allow_host_owned_tensor_entry)?;
            tensor_element_type(ty, validation)
                .ok_or_else(|| MirAbiError::new(ERR_KERNEL_DEVICE_VIEW_ELEMENT))
        }
        MirLayoutKind::DeviceVector(_) => Err(MirAbiError::new(ERR_KERNEL_VECTOR_PARAM)),
        MirLayoutKind::DeviceMatrix(_) => Err(MirAbiError::new(ERR_KERNEL_MATRIX_PARAM)),
        MirLayoutKind::Atomic(atomic) => {
            Err(MirAbiError::new(kernel_atomic_param_error(atomic.element)))
        }
        MirLayoutKind::PackedNumeric(packed) => {
            Err(MirAbiError::new(packed.unsupported_execution_issue()))
        }
        MirLayoutKind::Aggregate(_) => Err(MirAbiError::new(ERR_KERNEL_AGGREGATE_LAYOUT)),
        MirLayoutKind::OpaqueHandle => Err(MirAbiError::new(ERR_KERNEL_OPAQUE_LAYOUT)),
        MirLayoutKind::Void => Err(MirAbiError::new(ERR_KERNEL_VOID_SCALAR)),
        MirLayoutKind::Never => Err(MirAbiError::new(ERR_KERNEL_NEVER_SCALAR)),
    }
}

/// Require an admitted tensor device view rather than the scalar-or-view buffer ABI.
/// Uses the same explicit host-owned-entry opt-in as `buffer_element_type`. Returns layout,
/// view-admission, or missing tensor-element errors instead of guessing a cell type.
pub(crate) fn device_view_element_type(
    ty: MirType,
    validation: &MirValidationContext<'_>,
    allow_host_owned_tensor_entry: bool,
) -> Result<MirType, MirAbiError> {
    let layout = validation
        .layouts
        .layout_for_type(ty)
        .map_err(|error| MirAbiError::new(error.message))?;
    match layout.kind {
        MirLayoutKind::DeviceView(view) => {
            require_kernel_device_view(view, validation, allow_host_owned_tensor_entry)?;
            tensor_element_type(ty, validation)
                .ok_or_else(|| MirAbiError::new(ERR_KERNEL_DEVICE_VIEW_ELEMENT))
        }
        _ => Err(MirAbiError::new(ERR_INDEXED_KERNEL_DEVICE_VIEW)),
    }
}

/// Check the contiguous tensor-view subset represented by the kernel buffer ABI.
///
/// Requires device-handle/device-locus storage, or host-owned/host-locus storage with explicit
/// entry opt-in; sparse storage is always refused first. Views must be row-major, contiguous,
/// zero-offset, and rank one through four. Scalar/vector lanes must use an admitted transport
/// layout; backend capability checks remain separate. Record cells require a resolvable, nonempty
/// struct layout with a byte size that fits `u16`.
///
/// Vector width legality is assumed from layout construction, not rechecked here. The view's
/// dimension product and target-specific support are separate obligations. Failures return named
/// sparse/element refusals or ABI errors for storage, rank, contiguity, and record size.
pub(crate) fn require_kernel_device_view(
    view: crate::MirDeviceViewLayout,
    validation: &MirValidationContext<'_>,
    allow_host_owned_tensor_entry: bool,
) -> Result<(), MirAbiError> {
    // A dedicated sparse refusal preserves the unsupported-storage reason rather than hiding it
    // behind the broader storage/locus mismatch.
    if view.storage == crate::MirTensorStorageLayout::Sparse {
        return Err(MirAbiError::with_detail(
            ERR_KERNEL_SPARSE_STORAGE,
            "mir_kernel_sparse_storage_unsupported",
            "sparsa",
        ));
    }
    let host_owned_entry = allow_host_owned_tensor_entry
        && view.storage == crate::MirTensorStorageLayout::HostOwned
        && view.locus == crate::MirTensorLocusLayout::Host;
    let device_entry = view.storage == crate::MirTensorStorageLayout::DeviceHandle
        && view.locus == crate::MirTensorLocusLayout::Device;
    if !host_owned_entry && !device_entry {
        return Err(MirAbiError::new(ERR_KERNEL_TENSOR_STORAGE_LOCUS));
    }
    if !view.row_major || !view.contiguous || view.offset_elements != 0 {
        return Err(MirAbiError::new("kernel device view layout"));
    }
    // Rank four covers batched/head-axis matrix operands; higher ranks have no admitted mapping
    // here even when they are physically contiguous.
    if view.rank < 1 || view.rank > 4 {
        return Err(MirAbiError::new(format!(
            "kernel device view rank {}",
            view.rank
        )));
    }
    // Vector width/alignment has already been admitted by layout construction. Record cells need
    // a field-layout check here because a raw-byte placeholder alone cannot prove packability.
    let element = match view.element {
        crate::MirDeviceViewElement::Scalar(scalar) => scalar,
        crate::MirDeviceViewElement::Vector(vector) => vector.element,
        crate::MirDeviceViewElement::Record(record_ty) => {
            let layout = crate::resolve_struct_layout(MirType::semantic(record_ty), validation)
                .map_err(|refusal| {
                    MirAbiError::with_detail(
                        format!("kernel device view element: {}", refusal.reason()),
                        "mir_kernel_record_element_layout_unsupported",
                        refusal.identifier(),
                    )
                })?;
            // A record cell widens to a u16 byte width in the reflection row;
            // an empty or oversized struct has no legal ABI width.
            if layout.size == 0 || u16::try_from(layout.size).is_err() {
                return Err(MirAbiError::new(ERR_KERNEL_REFLECTION_BYTE_OVERFLOW));
            }
            return Ok(());
        }
        // A bit-packed `tensor<uK|iK>` element has no kernel buffer carrier
        // yet (#2561: interpreter/CLIF/Metal/Rust admission are separate
        // waves); refuse by name rather than admitting the register carrier.
        crate::MirDeviceViewElement::PackedInt { bits, signed } => {
            let marker = format!("{}{bits}", if signed { 'i' } else { 'u' });
            return Err(MirAbiError::with_detail(
                format!("kernel device view element {marker} is bit-packed"),
                "mir_kernel_device_view_element_unsupported",
                marker,
            ));
        }
    };
    if !crate::tensor_type::is_kernel_device_view_element_layout(element) {
        return Err(MirAbiError::with_detail(
            format!("kernel device view element {}", element.spelling()),
            "mir_kernel_device_view_element_unsupported",
            element.spelling(),
        ));
    }
    Ok(())
}

/// Count one cell for an admitted scalar or the checked literal product for a tensor view.
/// Layout lookup and unsupported layout families return ABI errors. This is not view admission:
/// callers must check storage, locus, contiguity, and element type separately. In particular, this
/// scalar-layout test alone does not distinguish the unsized `float` default from explicit
/// `f64`; `buffer_element_type` must make that semantic check.
pub(crate) fn buffer_element_count(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<u64, MirAbiError> {
    let layout = validation
        .layouts
        .layout_for_type(ty)
        .map_err(|error| MirAbiError::new(error.message))?;
    match layout.kind {
        MirLayoutKind::Scalar(scalar) if crate::tensor_type::is_kernel_element_layout(scalar) => {
            Ok(1)
        }
        MirLayoutKind::Scalar(scalar) => Err(MirAbiError::new(format!(
            "kernel scalar layout {}",
            scalar.spelling()
        ))),
        MirLayoutKind::DeviceView(_) => device_view_element_count(ty, validation),
        MirLayoutKind::DeviceVector(_) => Err(MirAbiError::new(ERR_KERNEL_VECTOR_ELEMENT_COUNT)),
        MirLayoutKind::DeviceMatrix(_) => Err(MirAbiError::new(ERR_KERNEL_MATRIX_PARAM)),
        MirLayoutKind::Atomic(atomic) => Err(MirAbiError::new(kernel_atomic_element_count_error(
            atomic.element,
        ))),
        MirLayoutKind::PackedNumeric(packed) => {
            Err(MirAbiError::new(packed.unsupported_execution_issue()))
        }
        MirLayoutKind::Aggregate(_) => Err(MirAbiError::new(ERR_KERNEL_AGGREGATE_LAYOUT)),
        MirLayoutKind::OpaqueHandle => Err(MirAbiError::new(ERR_KERNEL_OPAQUE_LAYOUT)),
        MirLayoutKind::Void => Err(MirAbiError::new(ERR_KERNEL_VOID_SCALAR)),
        MirLayoutKind::Never => Err(MirAbiError::new(ERR_KERNEL_NEVER_SCALAR)),
    }
}

/// Reject direct matrix layouts in any kernel parameter or its return type.
///
/// The storage-buffer ABI has no mapping for register-class matrices. This guard consults layout
/// facts, not nested semantic types: matrices inside an aggregate are not recursively searched.
/// Supply the function's matching layout context; any explicit layout IDs on its types are
/// honored. Layout lookup failures are treated as non-matrices and must be diagnosed elsewhere.
/// Success is therefore only absence of a resolved direct matrix, not general ABI admission.
///
/// # Errors
///
/// Returns [`MirAbiError`] with the kernel matrix-parameter refusal when a direct parameter or
/// return layout is `DeviceMatrix`.
pub fn reject_kernel_matrix_abi(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    for param in &function.params {
        if layout_is_device_matrix(param.ty, validation) {
            return Err(MirAbiError::new(ERR_KERNEL_MATRIX_PARAM));
        }
    }
    if layout_is_device_matrix(function.return_ty, validation) {
        return Err(MirAbiError::new(ERR_KERNEL_MATRIX_PARAM));
    }
    Ok(())
}

/// Test for a resolved direct matrix layout; missing/invalid layout facts yield `false`.
/// Deliberately not a general layout-validity predicate or recursive aggregate walk.
pub(crate) fn layout_is_device_matrix(ty: MirType, validation: &MirValidationContext<'_>) -> bool {
    matches!(
        validation
            .layouts
            .layout_for_type(ty)
            .map(|layout| layout.kind),
        Ok(MirLayoutKind::DeviceMatrix(_))
    )
}

/// Resolve a tensor's literal cell count, following aliases but not performing view admission.
/// Returns errors for non-tensors, nonliteral dimensions, zero dimensions, product overflow, or
/// collision with the reserved runtime-shaped marker.
pub(crate) fn device_view_element_count(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<u64, MirAbiError> {
    match validation.types.get(ty.semantic_id()) {
        Type::Tensor(_, shape) => device_view_element_count_from_shape(*shape, validation),
        Type::Alias(_, target) => device_view_element_count(MirType::semantic(*target), validation),
        _ => Err(MirAbiError::new(ERR_KERNEL_DEVICE_VIEW_ELEMENT_COUNT)),
    }
}

// Count recognition distinguishes an unavailable launch-time extent from an invalid literal
// dimension. The exact nonliteral message is matched by the opt-in runtime count reader below.
const ERR_NON_LITERAL_DIMS: &str = "kernel device view element count must be literal dimensions";
const ERR_RUNTIME_SHAPED_BYTE_LEN: &str =
    "runtime-shaped kernel resource has no ABI byte length (the extent is a launch fact)";

/// Reserved cell-count marker for a tensor whose extent is known only at launch.
///
/// The marker records that the flattened buffer count is unavailable at compile time; it does not
/// encode an extent or allocate an associated launch resource.
/// [`MirKernelResourceKind::RuntimeExtent`], [`MirKernelResourceKind::TensorAxisExtent`], and
/// [`MirKernelResourceKind::TensorElementCount`] carry launch-time extent facts separately.
///
/// No literal shape product may equal this marker: checked product readers reject that collision
/// so the marker remains exclusive to launch-time extents. Public resource construction does not
/// enforce this rule. Test with [`MirKernelResource::is_runtime_shaped`] before arithmetic.
/// Byte-length multiplication refuses the marker; ordinary resource reflection instead reports
/// zero bytes as no static minimum, leaving the host to size the actual binding. By-value
/// `GenusParam` reflection rejects the marker rather than assigning zero bytes.
///
/// The value is reserved, not a literal allocation count. `u64::MAX` is not the marker and remains
/// subject to ordinary checked byte-length overflow.
pub const RUNTIME_SHAPED_ELEMENT_COUNT: u64 = u64::MAX - 1;

impl MirKernelResource {
    /// Test whether the count equals [`RUNTIME_SHAPED_ELEMENT_COUNT`].
    ///
    /// This is a sentinel comparison only: it does not inspect the resource kind or semantic type.
    /// A false result does not prove that a concrete count is valid or fits an allocation. In
    /// particular, zero-count scan prefix scratch returns false even though its capacity is also
    /// determined at launch.
    #[must_use]
    pub fn is_runtime_shaped(&self) -> bool {
        self.element_count == RUNTIME_SHAPED_ELEMENT_COUNT
    }
}

/// Opt into zero-cell literal tensor counts for read sources of whole-grid reductions only.
/// Nonliteral dimensions still use the runtime-shaped marker; all other count failures propagate.
pub(crate) fn device_view_element_count_allow_empty_or_runtime(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<u64, MirAbiError> {
    match device_view_element_count_allow_empty(ty, validation) {
        Err(error) if error.message == ERR_NON_LITERAL_DIMS => Ok(RUNTIME_SHAPED_ELEMENT_COUNT),
        other => other,
    }
}

fn device_view_element_count_allow_empty(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<u64, MirAbiError> {
    match validation.types.get(ty.semantic_id()) {
        Type::Tensor(_, shape) => {
            let dims = match validation.types.get_index(*shape) {
                IndexExpr::Literal(count) => vec![Dim::Literal(*count)],
                IndexExpr::Tuple(extents) => extents
                    .iter()
                    .map(|&extent| match validation.types.get_index(extent) {
                        IndexExpr::Literal(count) => Dim::Literal(*count),
                        _ => Dim::Runtime,
                    })
                    .collect(),
                _ => return Err(MirAbiError::new(ERR_NON_LITERAL_DIMS)),
            };
            crate::tensor_type::dims_product_allow_empty(&dims).map_err(|message| {
                if message == NON_LITERAL_DIM_MESSAGE {
                    MirAbiError::new(ERR_NON_LITERAL_DIMS)
                } else {
                    MirAbiError::new(message)
                }
            })
        }
        Type::Alias(_, target) => {
            device_view_element_count_allow_empty(MirType::semantic(*target), validation)
        }
        _ => Err(MirAbiError::new(ERR_KERNEL_DEVICE_VIEW_ELEMENT_COUNT)),
    }
}

/// Opt into the runtime-shaped marker only for the literal-count reader's nonliteral error.
/// Lane-form and runtime-extent signatures use this instead of requiring all extents at compile
/// time. Zero dimensions, overflow, marker collisions, and non-tensor errors still propagate;
/// they are not runtime shapes and must not become allocatable sentinel counts. Nonliteral
/// expressions are not evaluated: the caller must arrange valid launch-time shape facts.
pub(crate) fn device_view_element_count_or_runtime(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<u64, MirAbiError> {
    match device_view_element_count(ty, validation) {
        Err(error) if error.message == ERR_NON_LITERAL_DIMS => Ok(RUNTIME_SHAPED_ELEMENT_COUNT),
        other => other,
    }
}

/// Read a rank-one literal or ordered dimension tuple and multiply with shared checked rules.
/// An empty tuple has product one. Nonliteral dimensions, zero literals, `u64` product overflow,
/// and a complete literal product equal to the runtime-shaped marker are refusals. Known
/// zero/overflow failures take precedence even if another dimension is runtime. Other top-level
/// index expressions return the nonliteral refusal without attempting to determine rank.
pub(crate) fn device_view_element_count_from_shape(
    shape: IndexId,
    validation: &MirValidationContext<'_>,
) -> Result<u64, MirAbiError> {
    let dims = match validation.types.get_index(shape) {
        IndexExpr::Literal(count) => vec![Dim::Literal(*count)],
        IndexExpr::Tuple(extents) => extents
            .iter()
            .map(|&extent| match validation.types.get_index(extent) {
                IndexExpr::Literal(count) => Dim::Literal(*count),
                _ => Dim::Runtime,
            })
            .collect(),
        _ => return Err(MirAbiError::new(ERR_NON_LITERAL_DIMS)),
    };
    dims_product_checked(&dims).map_err(|message| {
        // The lane-form signature arms match on ERR_NON_LITERAL_DIMS to bind the
        // runtime-shaped marker, so the shared reader's message is mapped back.
        if message == NON_LITERAL_DIM_MESSAGE {
            MirAbiError::new(ERR_NON_LITERAL_DIMS)
        } else {
            MirAbiError::new(message)
        }
    })
}

/// Follow aliases to return a tensor's semantic element type, or `None` for other types.
/// The result carries no explicit layout ID; its layout must be resolved in the same context.
pub(crate) fn tensor_element_type(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Option<MirType> {
    match validation.types.get(ty.semantic_id()) {
        Type::Tensor(element, _) => Some(MirType::semantic(*element)),
        Type::Alias(_, target) => tensor_element_type(MirType::semantic(*target), validation),
        _ => None,
    }
}

/// Resolve bytes per admitted scalar buffer cell, with booleans encoded as one byte.
/// Unsupported kernel scalar layouts and non-byte-sized scalar widths return ABI errors; this
/// helper does not provide a general scalar layout size or struct/vector cell size.
pub(crate) fn kernel_element_byte_width(layout: MirScalarLayout) -> Result<u16, MirAbiError> {
    if !crate::tensor_type::is_kernel_element_layout(layout) {
        return Err(MirAbiError::new(format!(
            "kernel scalar layout {}",
            layout.spelling()
        )));
    }
    // Tensor booleans use one byte per cell in device buffers. `Bool` remains
    // a one-bit scalar in the language/layout algebra; the buffer codec stores
    // canonical zero/one byte values.
    if layout == MirScalarLayout::Bool {
        return Ok(1);
    }
    let size_bits = layout.size_bits();
    if !size_bits.is_multiple_of(8) {
        return Err(MirAbiError::new(format!(
            "kernel scalar layout {} is not byte-sized",
            layout.spelling()
        )));
    }
    Ok(size_bits / 8)
}
