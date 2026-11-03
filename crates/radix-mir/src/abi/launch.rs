//! Host-facing launch descriptions and graphics state derived from MIR ABI reflection.
//!
//! `reflection.rs` constructs launch plans from signature/resource facts; this file owns the data
//! model, its WebGPU-shaped descriptor projection, graphics builders, and stage-location checks.
//! Resource type/layout resolution lives in `resource.rs`, signature synthesis in `signature.rs`,
//! and collection-family dispatch classification remains in `collection_op_workgroup_count`.
//!
//! Plans produced by `MirKernelReflection::launch_plan` sort groups by ABI group number and entries
//! by ABI binding number. Compact vector positions are not those ABI numbers: resource indexes
//! point back into the originating reflection. Count fields mirror their named vectors, except
//! distinct-mode counts and the adapter's fixed three dispatch dimensions. Public fields permit
//! manual construction, so callers must preserve these relationships; the adapter does not repair
//! stale counts, validate byte ranges, or check device limits. Semantic type IDs and source-local
//! IDs retain their original arena/function scope, even though presentation names are owned.
//!
//! Runtime-shaped counts remain sentinel values, with zero reflected bytes meaning no static
//! minimum rather than an empty allocation. Hosts must resolve actual sizes from launch arguments
//! and translate sparse ABI group numbers to their native API's slots; descriptor-vector indexes
//! alone are not native binding identities. Graphics checks compare location/format/interpolation,
//! not the full shader body, render-target compatibility, or attachment capabilities.
//!
//! All operations are in-memory. Fallible checks return `MirAbiError` rather than emitting a
//! diagnostic; conversions simply copy/clone the supplied facts. No buffers, GPU objects, files, or
//! processes are created. Product hosts and emitters consume these descriptions separately; a
//! WebGPU-shaped descriptor is not proof of an available or supported device execution route.

use crate::{MirFunction, MirLocalId, MirScalarLayout, MirType};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use super::{
    ERR_FRAGMENT_OUTPUT_DUPLICATE_LOCATION, ERR_VARYING_DUPLICATE_LOCATION,
    ERR_VARYING_FRAGMENT_WITHOUT_VERTEX, ERR_VARYING_STAGE_MISMATCH,
    ERR_VERTEX_INPUT_DUPLICATE_LOCATION, MirAbiError, MirFragmentOutputReflection,
    MirInputStepMode, MirKernelBufferBindingKind, MirKernelBuiltin,
    MirKernelBuiltinInputReflection, MirKernelDispatchSize, MirKernelReflection,
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceReflection,
    MirKernelResourceRole, MirKernelShaderAccess, MirKernelWorkgroupCount, MirVaryingReflection,
    MirVertexInputReflection, MirWorkgroupSize, ceil_div_dimension, collection_op_workgroup_count,
};

/// An owned entry-point launch description assembled by [`MirKernelReflection::launch_plan`].
///
/// Groups are ordered by ABI group number, vertex inputs retain reflection order, and count fields
/// mirror their vectors. Workgroup size, dispatch coverage, and native workgroup count are distinct
/// facts copied from reflection, not recomputed by [`Self::webgpu_adapter`]. Graphics entries use
/// neutral all-one geometry; it does not describe a draw. No device handles are owned here.
/// Manually built plans must keep counts, indexes, and byte ranges coherent; retain the reflection
/// for fault descriptions, opaque stage resources, and partition metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirKernelLaunchPlan {
    /// Logical entry name copied from reflection; this is not a source-definition identity.
    pub entry_name: String,
    /// Entry stage; copied into resource visibility by the launch-plan producer.
    pub shader_stage: MirKernelShaderStage,
    /// Layout summaries in the same compact group order as `bind_groups`.
    pub pipeline_layout: MirKernelLaunchPipelineLayout,
    /// Number of entries in `bind_groups`.
    pub bind_group_count: usize,
    /// Groups sorted by ABI group number by the reflection producer; empty means no resources.
    pub bind_groups: Vec<MirKernelLaunchBindGroup>,
    /// Number of entries in `vertex_inputs`.
    pub vertex_input_count: usize,
    /// Vertex input descriptions in reflection order; normally empty for compute entries.
    pub vertex_inputs: Vec<MirVertexInputReflection>,
    /// Combined dependency list from declared builtin inputs and called builtins; empty if none.
    pub required_builtins: Vec<MirKernelBuiltin>,
    /// Reflected builtin parameters, not resource bindings; empty when none are declared.
    pub builtin_inputs: Vec<MirKernelBuiltinInputReflection>,
    /// Builtin operations used by the body, copied from reflection; empty when none are recorded.
    pub called_builtins: Vec<MirKernelBuiltin>,
    /// Effective threads per workgroup along each axis, as recorded by reflection.
    pub workgroup: MirWorkgroupSize,
    /// Family-dependent coverage: thread/element extents, or a matmul tile grid.
    pub dispatch_size: MirKernelDispatchSize,
    /// Native workgroup grid already derived by reflection, not a product of the count fields.
    pub workgroup_count: MirKernelWorkgroupCount,
}

/// Ordered bind-group layout summaries for a launch plan.
///
/// Compact indexes refer to the plan's `bind_groups` vector; sparse ABI group numbers are
/// preserved. For example, ABI groups 0 and 2 occupy compact positions 0 and 1. A native host must
/// still use the declared group numbers, supplying any API-required gaps itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirKernelLaunchPipelineLayout {
    /// Number of entries in `bind_group_layouts`.
    pub bind_group_layout_count: usize,
    /// One summary for each compact launch bind-group slot, in plan order.
    pub bind_group_layouts: Vec<MirKernelLaunchPipelineBindGroupLayout>,
}

/// One compact pipeline-layout slot paired with its original ABI group and entry count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirKernelLaunchPipelineBindGroupLayout {
    /// Zero-based position of this group in the launch plan, not its ABI group number.
    pub bind_group_index: usize,
    /// ABI group number; it may be sparse and differs from a compact vector index.
    pub group: u32,
    /// Number of layout entries in the corresponding launch bind group.
    pub layout_entry_count: usize,
}

/// One ABI group with binding records and redundant, descriptor-friendly summaries.
///
/// `MirKernelReflection::launch_plan` orders bindings by ABI binding number and assigns dense local
/// binding/layout-entry indexes. Per-binding vectors follow that order; dynamic/fixed subsets
/// retain it. `source_locals` and `source_names` omit missing values independently and are not
/// parallel per-binding vectors. Each count mirrors its named vector unless explicitly described
/// otherwise. The standard producer uses zero fixed offsets and no dynamic bindings; public
/// construction can represent other modes, but consumers do not validate or reconcile inconsistent
/// summaries.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct MirKernelLaunchBindGroup {
    /// Zero-based position of this group in the launch plan, not its ABI group number.
    pub bind_group_index: usize,
    /// ABI group number; it may be sparse and differs from a compact vector index.
    pub group: u32,
    /// Indexes into the originating reflection resource vector, in this group's binding order.
    pub resource_indexes: Vec<usize>,
    /// Number of entries in `resource_indexes`.
    pub resource_index_count: usize,
    /// Resource kind for each binding, in binding order.
    pub resource_kinds: Vec<MirKernelResourceKind>,
    /// Number of entries in `resource_kinds`.
    pub resource_kind_count: usize,
    /// Input/output role for each binding, in binding order.
    pub resource_roles: Vec<MirKernelResourceRole>,
    /// Number of entries in `resource_roles`.
    pub resource_role_count: usize,
    /// Device-visible access for each binding; source write-only resources become read-write.
    pub shader_accesses: Vec<MirKernelShaderAccess>,
    /// Number of entries in `shader_accesses`.
    pub shader_access_count: usize,
    /// Storage/read-only-storage descriptor kind for each binding.
    pub buffer_binding_types: Vec<MirKernelBufferBindingKind>,
    /// Number of entries in `buffer_binding_types`.
    pub buffer_binding_type_count: usize,
    /// Fixed byte offsets into backing buffers, in binding order; standard plans use zero.
    pub buffer_byte_offsets: Vec<u64>,
    /// Number of entries in `buffer_byte_offsets`.
    pub buffer_byte_offset_count: usize,
    /// Backing-buffer byte lengths from reflection, in binding order.
    pub buffer_byte_lens: Vec<u64>,
    /// Number of entries in `buffer_byte_lens`.
    pub buffer_byte_len_count: usize,
    /// Byte lengths of the bound buffer ranges, in binding order.
    pub binding_byte_lens: Vec<u64>,
    /// Number of entries in `binding_byte_lens`.
    pub binding_byte_len_count: usize,
    /// Minimum buffer byte sizes declared by layout entries, in binding order.
    pub min_binding_sizes: Vec<u64>,
    /// Number of entries in `min_binding_sizes`.
    pub min_binding_size_count: usize,
    /// Per-binding flags requesting dynamic offsets; standard plans contain only `false`.
    pub has_dynamic_offsets: Vec<bool>,
    /// Number of entries in `has_dynamic_offsets`.
    pub dynamic_offset_flag_count: usize,
    /// Per-binding fixed/dynamic classification corresponding to `has_dynamic_offsets`.
    pub offset_modes: Vec<MirKernelOffsetMode>,
    /// Number of entries in `offset_modes`.
    pub offset_mode_entry_count: usize,
    /// `true` when at least one binding has a dynamic offset.
    pub requires_dynamic_offsets: bool,
    /// `true` when at least one binding uses a fixed offset.
    pub has_non_dynamic_offsets: bool,
    /// `true` only when both fixed and dynamic bindings occur.
    pub has_mixed_offset_modes: bool,
    /// Number of distinct offset modes present: zero, one, or two, not a binding count.
    pub offset_mode_count: usize,
    /// `true` for a nonempty group with fixed bindings only.
    pub has_only_non_dynamic_offsets: bool,
    /// `true` for a nonempty group with dynamic bindings only.
    pub has_only_dynamic_offsets: bool,
    /// Number of fixed-offset bindings, not a number of bytes.
    pub non_dynamic_offset_count: usize,
    /// Reflection resource indexes of fixed-offset bindings, retaining binding order.
    pub non_dynamic_offset_resource_indexes: Vec<usize>,
    /// Number of entries in `non_dynamic_offset_resource_indexes`.
    pub non_dynamic_offset_resource_index_count: usize,
    /// ABI binding numbers of fixed-offset bindings, not compact binding positions.
    pub non_dynamic_offset_binding_indexes: Vec<u32>,
    /// Number of entries in `non_dynamic_offset_binding_indexes`.
    pub non_dynamic_offset_binding_index_count: usize,
    /// Compact layout-entry indexes of fixed-offset bindings within this group.
    pub non_dynamic_offset_layout_entry_indexes: Vec<usize>,
    /// Number of entries in `non_dynamic_offset_layout_entry_indexes`.
    pub non_dynamic_offset_layout_entry_index_count: usize,
    /// Number of dynamic-offset bindings; dynamic values themselves are not stored here.
    pub dynamic_offset_count: usize,
    /// Reflection resource indexes of dynamic-offset bindings, retaining binding order.
    pub dynamic_offset_resource_indexes: Vec<usize>,
    /// Number of entries in `dynamic_offset_resource_indexes`.
    pub dynamic_offset_resource_index_count: usize,
    /// ABI binding numbers of dynamic-offset bindings, not compact binding positions.
    pub dynamic_offset_binding_indexes: Vec<u32>,
    /// Number of entries in `dynamic_offset_binding_indexes`.
    pub dynamic_offset_binding_index_count: usize,
    /// Compact layout-entry indexes of dynamic-offset bindings within this group.
    pub dynamic_offset_layout_entry_indexes: Vec<usize>,
    /// Number of entries in `dynamic_offset_layout_entry_indexes`.
    pub dynamic_offset_layout_entry_index_count: usize,
    /// ABI binding numbers in binding order, despite the name; not compact vector positions.
    pub binding_indexes: Vec<u32>,
    /// Number of entries in `binding_indexes`.
    pub binding_index_count: usize,
    /// Compact layout-entry indexes within this group, in entry order.
    pub layout_entry_indexes: Vec<usize>,
    /// Number of entries in `layout_entry_indexes`.
    pub layout_entry_index_count: usize,
    /// Available source locals in binding order, omitting `None`; not parallel to all bindings.
    pub source_locals: Vec<MirLocalId>,
    /// Number of entries in `source_locals`.
    pub source_local_count: usize,
    /// Available source names in binding order, omitting `None` independently of `source_locals`.
    pub source_names: Vec<String>,
    /// Number of entries in `source_names`.
    pub source_name_count: usize,
    /// Number of entries in `bindings`.
    pub binding_count: usize,
    /// Number of entries in `layout_entries`.
    pub layout_entry_count: usize,
    /// Layout-facing entries corresponding to `bindings` in the same order.
    pub layout_entries: Vec<MirKernelLaunchBindGroupLayoutEntry>,
    /// Resource bindings sorted by ABI binding number by the reflection producer.
    pub bindings: Vec<MirKernelLaunchBinding>,
}

/// Layout-facing projection of one launch binding, with indexes retained for host correlation.
///
/// Byte offsets and lengths are descriptions, not checked buffer ranges. Optional source metadata
/// can be absent for synthesized resources; it does not control layout-entry identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirKernelLaunchBindGroupLayoutEntry {
    /// Zero-based entry position within this group's layout vector.
    pub layout_entry_index: usize,
    /// Zero-based position within this group's binding vector, not the ABI binding number.
    pub binding_index: usize,
    /// Zero-based index into the originating `MirKernelReflection::resources` vector.
    pub resource_index: usize,
    /// ABI binding number within the group; it may differ from the compact binding index.
    pub binding: u32,
    /// Static backing-buffer length in bytes; zero can mean no runtime-shaped ABI minimum.
    /// Concrete allocation and binding sizes must come from host arguments in that case.
    pub buffer_byte_len: u64,
    /// Fixed byte offset into the backing buffer; standard launch plans use zero.
    pub buffer_byte_offset: u64,
    /// Length in bytes of the bound range; standard plans use the full reflected byte length.
    pub binding_byte_len: u64,
    /// Single shader stage permitted to access this entry.
    pub shader_visibility: MirKernelShaderStage,
    /// Storage or read-only-storage descriptor kind derived from shader access.
    pub buffer_binding_type: MirKernelBufferBindingKind,
    /// Minimum bound byte length advertised in the layout; standard plans use the full length.
    /// Zero for runtime-shaped reflection means no static minimum, not an empty host buffer.
    pub min_binding_size: u64,
    /// Whether the layout requests a host-supplied dynamic offset; no value is stored here.
    pub has_dynamic_offset: bool,
    /// Originating function-local ID, or `None` when the resource carries no source local.
    pub source_local: Option<MirLocalId>,
    /// Owned source name if available; `None` when no name was supplied, even for a real parameter.
    pub source_name: Option<String>,
}

/// How a host supplies the byte offset of a buffer binding.
///
/// This classifies a descriptor; it does not supply a dynamic offset value or enforce alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirKernelOffsetMode {
    /// Use the descriptor's fixed buffer byte offset; no dynamic value is requested.
    Fixed,
    /// Request a host-supplied dynamic offset in addition to the descriptor's fixed offset.
    Dynamic,
}

impl MirKernelOffsetMode {
    /// Return the canonical lowercase descriptor spelling without allocation.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Dynamic => "dynamic",
        }
    }
}

/// Shader stage used for reflected entry identity and per-entry resource visibility.
///
/// Each value denotes one stage, not a bitmask combining several stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirKernelShaderStage {
    /// Compute entry executed through a workgroup dispatch.
    Compute,
    /// Vertex entry producing positions and optional varyings for a draw.
    Vertex,
    /// Fragment entry consuming varyings and producing render-target outputs.
    Fragment,
}

impl MirKernelShaderStage {
    /// Return the canonical lowercase descriptor spelling without allocation.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Vertex => "vertex",
            Self::Fragment => "fragment",
        }
    }
}

/// Supported reflected vertex attribute formats, each made of 32-bit floating-point components.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirVertexInputFormat {
    /// Two 32-bit floating-point components (8 bytes).
    Float32x2,
    /// Three 32-bit floating-point components (12 bytes).
    Float32x3,
    /// Four 32-bit floating-point components (16 bytes).
    Float32x4,
}

impl MirVertexInputFormat {
    /// Return the canonical lowercase descriptor spelling without allocation.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Float32x2 => "float32x2",
            Self::Float32x3 => "float32x3",
            Self::Float32x4 => "float32x4",
        }
    }
}

/// Color attachment texture format for a graphics pipeline target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirColorTargetFormat {
    /// Four normalized unsigned 8-bit channels in red/green/blue/alpha order.
    Rgba8Unorm,
    /// Four normalized unsigned 8-bit channels in blue/green/red/alpha order.
    Bgra8Unorm,
    /// BGRA 8-bit storage with sRGB color encoding and linear alpha.
    Bgra8UnormSrgb,
}

impl MirColorTargetFormat {
    /// Return the canonical lowercase descriptor spelling without allocation.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Rgba8Unorm => "rgba8unorm",
            Self::Bgra8Unorm => "bgra8unorm",
            Self::Bgra8UnormSrgb => "bgra8unorm-srgb",
        }
    }
}

/// Primitive topology for draw calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirPrimitiveTopology {
    /// Each group of three vertices describes an independent triangle.
    TriangleList,
    /// Each pair of vertices describes an independent line.
    LineList,
    /// Each vertex describes an independent point.
    PointList,
}

impl MirPrimitiveTopology {
    /// Return the canonical lowercase descriptor spelling without allocation.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::TriangleList => "triangle-list",
            Self::LineList => "line-list",
            Self::PointList => "point-list",
        }
    }
}

/// Comparison predicate shared by depth and stencil tests.
///
/// This is a requested host pipeline setting; no comparison is evaluated by this module. Depth
/// compares incoming fragment depth with stored depth; stencil uses the host's reference and masked
/// attachment values. Attachment format, reference values, and mask application belong to the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirDepthCompareFunction {
    /// The comparison always fails.
    Never,
    /// Pass when the incoming value is less than the stored value.
    Less,
    /// Pass when incoming and stored values are equal.
    Equal,
    /// Pass when the incoming value is less than or equal to the stored value.
    LessEqual,
    /// Pass when the incoming value is greater than the stored value.
    Greater,
    /// Pass when incoming and stored values differ.
    NotEqual,
    /// Pass when the incoming value is greater than or equal to the stored value.
    GreaterEqual,
    /// The comparison always passes.
    Always,
}

impl MirDepthCompareFunction {
    /// Return the canonical lowercase descriptor spelling without allocation.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Never => "never",
            Self::Less => "less",
            Self::Equal => "equal",
            Self::LessEqual => "less-equal",
            Self::Greater => "greater",
            Self::NotEqual => "not-equal",
            Self::GreaterEqual => "greater-equal",
            Self::Always => "always",
        }
    }
}

/// Stencil operation applied when the stencil test fails or passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirStencilOp {
    /// Leave the stored stencil value unchanged.
    Keep,
    /// Replace the stored value with zero.
    Zero,
    /// Replace the stored value with the host-supplied stencil reference.
    Replace,
    /// Increment the stored value, saturating at the format's maximum.
    IncrementClamp,
    /// Decrement the stored value, saturating at zero.
    DecrementClamp,
    /// Increment the stored value, wrapping at the format's maximum.
    IncrementWrap,
    /// Decrement the stored value, wrapping below zero to the format's maximum.
    DecrementWrap,
    /// Invert all bits of the stored stencil value.
    Invert,
}

impl MirStencilOp {
    /// Return the canonical lowercase descriptor spelling without allocation.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Keep => "keep",
            Self::Zero => "zero",
            Self::Replace => "replace",
            Self::IncrementClamp => "increment-clamp",
            Self::DecrementClamp => "decrement-clamp",
            Self::IncrementWrap => "increment-wrap",
            Self::DecrementWrap => "decrement-wrap",
            Self::Invert => "invert",
        }
    }
}

/// Stencil comparison and updates for one primitive face (front or back).
///
/// The host supplies the reference value and attachment; read/write masks live on
/// [`MirDepthStencilState`]. This record alone does not enable a stencil attachment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirStencilFaceState {
    /// Comparison used by this stencil face; reference and masks are supplied by the host.
    pub compare: MirDepthCompareFunction,
    /// Stencil update when the stencil test fails.
    pub fail_op: MirStencilOp,
    /// Stencil update when stencil passes but the depth test fails.
    pub depth_fail_op: MirStencilOp,
    /// Stencil update when both stencil and depth tests pass.
    pub pass_op: MirStencilOp,
}

impl MirStencilFaceState {
    /// Always-pass, keep-value stencil settings for either face.
    ///
    /// This does not remove a stencil attachment or choose masks; it only prevents these face
    /// operations from rejecting fragments or modifying stored stencil values.
    pub const DISABLED: Self = Self {
        compare: MirDepthCompareFunction::Always,
        fail_op: MirStencilOp::Keep,
        depth_fail_op: MirStencilOp::Keep,
        pass_op: MirStencilOp::Keep,
    };
}

/// Requested depth/stencil pipeline state, independent of attachment allocation.
///
/// Hosts must provide a compatible attachment and apply the masks and per-face operations.
/// [`MirGraphicsPipelineReflection::with_depth_stencil`] initializes this with stencil disabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirDepthStencilState {
    /// Whether passing fragments may update the depth attachment.
    pub depth_write_enabled: bool,
    /// Comparison between incoming and stored depth values.
    pub depth_compare: MirDepthCompareFunction,
    /// Bit mask applied to values participating in the stencil comparison.
    pub stencil_read_mask: u32,
    /// Bit mask selecting stencil bits that operations may modify.
    pub stencil_write_mask: u32,
    /// Stencil comparison and update operations for front-facing primitives.
    pub stencil_front: MirStencilFaceState,
    /// Stencil comparison and update operations for back-facing primitives.
    pub stencil_back: MirStencilFaceState,
}

/// Owned draw/pipeline facts for a compatible vertex and fragment reflection pair.
///
/// Produced by [`MirKernelReflection::graphics_pipeline_reflection`], which checks stage kinds,
/// nonempty vertex inputs/color targets, and varying agreement. It copies per-stage resources,
/// defaults to triangle-list topology and no depth/stencil state, and does not allocate a pipeline.
/// Counts must remain consistent with the copied vectors when public fields are changed. Input
/// layouts, varying records, output records, entry names, and provenance remain on the original
/// reflections; hosts must retain them when assembling the actual pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirGraphicsPipelineReflection {
    /// Color attachment formats in target order; the constructor requires a nonempty list.
    pub color_target_formats: Vec<MirColorTargetFormat>,
    /// How vertices form primitives; initially triangle lists, with no count validation here.
    pub primitive_topology: MirPrimitiveTopology,
    /// Requested vertex count per draw, copied from the constructor without nonzero validation.
    pub vertex_count: u32,
    /// Number of reflected vertex inputs in the originating vertex stage; records remain on that
    /// stage.
    pub vertex_input_count: usize,
    /// Number of vertex-stage varying records checked against the fragment stage.
    pub varying_count: usize,
    /// Cloned vertex-stage resource reflections, retaining their original order.
    pub vertex_resources: Vec<MirKernelResourceReflection>,
    /// Number of entries in `vertex_resources`.
    pub vertex_resource_count: usize,
    /// Cloned fragment-stage resource reflections, retaining their original order.
    pub fragment_resources: Vec<MirKernelResourceReflection>,
    /// Number of entries in `fragment_resources`.
    pub fragment_resource_count: usize,
    /// Optional depth/stencil configuration; `None` means no state requested, not pending analysis.
    pub depth_stencil: Option<MirDepthStencilState>,
}

impl MirGraphicsPipelineReflection {
    /// Replace depth/stencil state using the supplied depth comparison and write flag.
    ///
    /// Resets both stencil faces to always-pass/keep and both masks to `u32::MAX`, discarding any
    /// previous stencil configuration. Chain [`Self::with_stencil`] afterward to customize it. Only
    /// the returned description changes; the host must configure the actual attachment.
    #[must_use = "builder: chain with `.with_stencil()` or use the returned `MirGraphicsPipelineReflection`"]
    pub fn with_depth_stencil(
        mut self,
        depth_compare: MirDepthCompareFunction,
        depth_write_enabled: bool,
    ) -> Self {
        self.depth_stencil = Some(MirDepthStencilState {
            depth_write_enabled,
            depth_compare,
            stencil_read_mask: u32::MAX,
            stencil_write_mask: u32::MAX,
            stencil_front: MirStencilFaceState::DISABLED,
            stencil_back: MirStencilFaceState::DISABLED,
        });
        self
    }

    /// Replace stencil masks and per-face operations while preserving the existing depth fields.
    ///
    /// Does not validate attachment capabilities or create host state. The builder consumes the
    /// description; an error does not return that description to the caller.
    ///
    /// # Errors
    ///
    /// Returns [`MirAbiError`] with issue `mir_stencil_without_depth_stencil` if `depth_stencil` is
    /// `None`. Establish it first, for example with [`Self::with_depth_stencil`].
    pub fn with_stencil(
        mut self,
        read_mask: u32,
        write_mask: u32,
        front: MirStencilFaceState,
        back: MirStencilFaceState,
    ) -> Result<Self, MirAbiError> {
        let ds = self.depth_stencil.as_mut().ok_or_else(|| {
            MirAbiError::with_detail(
                "with_stencil requires with_depth_stencil to be called first",
                "mir_stencil_without_depth_stencil",
                "with_stencil was called on a pipeline reflection with no depth/stencil state",
            )
        })?;
        ds.stencil_read_mask = read_mask;
        ds.stencil_write_mask = write_mask;
        ds.stencil_front = front;
        ds.stencil_back = back;
        Ok(self)
    }

    /// Replace the draw topology in the returned description, leaving all other fields unchanged.
    ///
    /// The reflection constructor defaults to triangle lists. This builder does not check whether
    /// `vertex_count` forms complete primitives; the host consumes the requested topology.
    #[must_use = "builder: chain with other pipeline builder methods or use the returned `MirGraphicsPipelineReflection`"]
    pub fn with_topology(mut self, topology: MirPrimitiveTopology) -> Self {
        self.primitive_topology = topology;
        self
    }
}

/// One resource binding in a launch plan, retaining its originating reflection identity.
///
/// `binding_index` is compact within a group, `resource_index` addresses reflection resources, and
/// `binding` is the ABI number. Type IDs require the originating validation arena. Construction via
/// `MirKernelReflection::launch_plan` uses the reflected byte length for allocation/binding/minimum
/// sizes, sets offset zero, and disables dynamic offsets; no host buffer is allocated. A
/// runtime-shaped resource retains its count sentinel and zero static byte length: the host must
/// replace that size description with launch-time facts before binding a concrete buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirKernelLaunchBinding {
    /// Zero-based position within this group's binding vector, not the ABI binding number.
    pub binding_index: usize,
    /// Zero-based index into the originating `MirKernelReflection::resources` vector.
    pub resource_index: usize,
    /// ABI binding number within the group; it may differ from the compact binding index.
    pub binding: u32,
    /// Resource representation kind; inspect this before interpreting element layout placeholders.
    pub kind: MirKernelResourceKind,
    /// ABI input/output role, distinct from read/write access.
    pub role: MirKernelResourceRole,
    /// Source-level resource access posture, preserving write-only where declared.
    pub access: MirKernelResourceAccess,
    /// Device-visible access; source write-only resources use read-write storage access.
    pub shader_access: MirKernelShaderAccess,
    /// Single shader stage permitted to access this entry.
    pub shader_visibility: MirKernelShaderStage,
    /// Storage or read-only-storage descriptor kind derived from shader access.
    pub buffer_binding_type: MirKernelBufferBindingKind,
    /// Semantic element type handle in the originating validation arena, not a byte layout.
    pub element_ty: MirType,
    /// Reflected scalar layout; some non-scalar resource kinds use a raw-byte placeholder.
    pub element_layout: MirScalarLayout,
    /// ABI byte width per reflected element, including packed vector/record widths.
    pub element_byte_width: u16,
    /// Cell count, or `RUNTIME_SHAPED_ELEMENT_COUNT` for a launch-time extent.
    /// Test for the sentinel before arithmetic; this is not a byte length or thread count.
    pub element_count: u64,
    /// Static backing-buffer length in bytes; zero can mean no runtime-shaped ABI minimum.
    /// Concrete allocation and binding sizes must come from host arguments in that case.
    pub buffer_byte_len: u64,
    /// Fixed byte offset into the backing buffer; standard launch plans use zero.
    pub buffer_byte_offset: u64,
    /// Length in bytes of the bound range; standard plans use the full reflected byte length.
    pub binding_byte_len: u64,
    /// Minimum bound byte length advertised in the layout; standard plans use the full length.
    /// Zero for runtime-shaped reflection means no static minimum, not an empty host buffer.
    pub min_binding_size: u64,
    /// Whether the layout requests a host-supplied dynamic offset; no value is stored here.
    pub has_dynamic_offset: bool,
    /// Originating function-local ID, or `None` when the resource carries no source local.
    pub source_local: Option<MirLocalId>,
    /// Owned source name if available; `None` when no name was supplied, even for a real parameter.
    pub source_name: Option<String>,
}

/// WebGPU-shaped, handle-free descriptors projected from a launch plan.
///
/// Vectors follow plan group and vertex-input order. Index lists identify matching descriptors;
/// counts copied from the plan are not revalidated. Dispatch always retains three dimensions,
/// including unit or zero dimensions. This is an ordinary Rust data model with no serialization
/// implementation here; a consumer can encode or adapt it. It is not itself a WebGPU pipeline,
/// resource allocation, or device-support guarantee.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirWebGpuLaunchAdapter {
    /// Compact bind-group layout references projected from the plan's pipeline layout.
    pub pipeline_layout_descriptor: MirWebGpuPipelineLayoutDescriptor,
    /// Number of entries in `bind_group_layout_descriptors`.
    pub bind_group_layout_descriptor_count: usize,
    /// Compact group indexes corresponding to `bind_group_layout_descriptors`.
    pub bind_group_layout_descriptor_indexes: Vec<usize>,
    /// Number of entries in `bind_group_layout_descriptor_indexes`.
    pub bind_group_layout_descriptor_index_count: usize,
    /// Handle-free layout descriptions in plan group order.
    pub bind_group_layout_descriptors: Vec<MirWebGpuBindGroupLayoutDescriptor>,
    /// Number of entries in `bind_group_descriptors`.
    pub bind_group_descriptor_count: usize,
    /// Compact group indexes corresponding to `bind_group_descriptors`.
    pub bind_group_descriptor_indexes: Vec<usize>,
    /// Number of entries in `bind_group_descriptor_indexes`.
    pub bind_group_descriptor_index_count: usize,
    /// Handle-free resource binding descriptions in plan group order.
    pub bind_group_descriptors: Vec<MirWebGpuBindGroupDescriptor>,
    /// Number of entries in `vertex_buffer_layout_descriptors`.
    pub vertex_buffer_layout_descriptor_count: usize,
    /// Dense buffer indexes assigned in vertex-input order, starting at zero.
    pub vertex_buffer_layout_descriptor_indexes: Vec<usize>,
    /// Number of entries in `vertex_buffer_layout_descriptor_indexes`.
    pub vertex_buffer_layout_descriptor_index_count: usize,
    /// One buffer layout per reflected vertex input, each with one attribute.
    pub vertex_buffer_layout_descriptors: Vec<MirWebGpuVertexBufferLayoutDescriptor>,
    /// Always three in adapter output, including unit and zero grid dimensions.
    pub dispatch_workgroup_dimension_count: usize,
    /// Native workgroup grid copied directly from the plan's `workgroup_count`.
    pub dispatch_workgroups: MirWebGpuDispatchWorkgroups,
}

/// Compact bind-group layout references for a pipeline, preserving plan order and stored count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirWebGpuPipelineLayoutDescriptor {
    /// Stored pipeline layout count copied from the plan; must match
    /// `bind_group_layout_indexes.len()`.
    pub bind_group_layout_count: usize,
    /// Compact group indexes in pipeline-layout order, not ABI group numbers.
    pub bind_group_layout_indexes: Vec<usize>,
    /// Number of entries in `bind_group_layout_indexes`.
    pub bind_group_layout_index_count: usize,
}

/// One group's layout entries in launch-plan order, without any native layout handle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirWebGpuBindGroupLayoutDescriptor {
    /// Zero-based position of this group in the launch plan, not its ABI group number.
    pub bind_group_index: usize,
    /// ABI group number; it may be sparse and differs from a compact vector index.
    pub group: u32,
    /// Compact layout-entry indexes within this group, in entry order.
    pub layout_entry_indexes: Vec<usize>,
    /// Number of entries in `layout_entry_indexes`.
    pub layout_entry_index_count: usize,
    /// Stored source-group layout-entry count; must match `entries.len()`.
    pub entry_count: usize,
    /// Entries projected in their source vector order, with no range or device validation.
    pub entries: Vec<MirWebGpuBindGroupLayoutEntryDescriptor>,
}

/// One WebGPU-shaped buffer layout entry plus source/resource correlation metadata.
///
/// The adapter copies these facts without checking offsets, alignment, sizes, or device limits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirWebGpuBindGroupLayoutEntryDescriptor {
    /// ABI binding number within the group; it may differ from the compact binding index.
    pub binding: u32,
    /// Zero-based position within this group's binding vector, not the ABI binding number.
    pub binding_index: usize,
    /// Static backing-buffer length in bytes; zero can mean no runtime-shaped ABI minimum.
    /// Concrete allocation and binding sizes must come from host arguments in that case.
    pub buffer_byte_len: u64,
    /// Fixed byte offset into the backing buffer; standard launch plans use zero.
    pub buffer_byte_offset: u64,
    /// Length in bytes of the bound range; standard plans use the full reflected byte length.
    pub binding_byte_len: u64,
    /// Single shader stage that may access this layout entry.
    pub visibility: MirKernelShaderStage,
    /// Storage or read-only-storage kind copied from the launch binding/layout entry.
    pub buffer_type: MirKernelBufferBindingKind,
    /// Whether the layout requests a host-supplied dynamic offset; no value is stored here.
    pub has_dynamic_offset: bool,
    /// Minimum bound byte length advertised in the layout; standard plans use the full length.
    /// Zero for runtime-shaped reflection means no static minimum, not an empty host buffer.
    pub min_binding_size: u64,
    /// Zero-based index into the originating `MirKernelReflection::resources` vector.
    pub resource_index: usize,
    /// Zero-based entry position within this group's layout vector.
    pub layout_entry_index: usize,
    /// Originating function-local ID, or `None` when the resource carries no source local.
    pub source_local: Option<MirLocalId>,
    /// Owned source name if available; `None` when no name was supplied, even for a real parameter.
    pub source_name: Option<String>,
}

/// One group's binding entries in plan order; resource handles must be supplied by the host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirWebGpuBindGroupDescriptor {
    /// Zero-based position of this group in the launch plan, not its ABI group number.
    pub bind_group_index: usize,
    /// ABI group number; it may be sparse and differs from a compact vector index.
    pub group: u32,
    /// Compact binding-vector indexes corresponding to `entries`, not ABI binding numbers.
    pub entry_indexes: Vec<usize>,
    /// Number of entries in `entry_indexes`.
    pub entry_index_count: usize,
    /// Stored source-group binding count; must match `entries.len()`.
    pub entry_count: usize,
    /// Entries projected in their source vector order, with no range or device validation.
    pub entries: Vec<MirWebGpuBindGroupEntryDescriptor>,
}

/// One WebGPU-shaped buffer binding carrying reflected element and source metadata.
///
/// Unlike a native descriptor, this contains no buffer handle and does not validate byte ranges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirWebGpuBindGroupEntryDescriptor {
    /// ABI binding number within the group; it may differ from the compact binding index.
    pub binding: u32,
    /// Resource representation kind; inspect this before interpreting element layout placeholders.
    pub kind: MirKernelResourceKind,
    /// ABI input/output role, distinct from read/write access.
    pub role: MirKernelResourceRole,
    /// Source-level resource access posture, preserving write-only where declared.
    pub access: MirKernelResourceAccess,
    /// Device-visible access; source write-only resources use read-write storage access.
    pub shader_access: MirKernelShaderAccess,
    /// Single shader stage permitted to access this entry.
    pub shader_visibility: MirKernelShaderStage,
    /// Semantic element type handle in the originating validation arena, not a byte layout.
    pub element_ty: MirType,
    /// Reflected scalar layout; some non-scalar resource kinds use a raw-byte placeholder.
    pub element_layout: MirScalarLayout,
    /// ABI byte width per reflected element, including packed vector/record widths.
    pub element_byte_width: u16,
    /// Cell count, or `RUNTIME_SHAPED_ELEMENT_COUNT` for a launch-time extent.
    /// Test for the sentinel before arithmetic; this is not a byte length or thread count.
    pub element_count: u64,
    /// Zero-based index into the originating `MirKernelReflection::resources` vector.
    pub resource_index: usize,
    /// Zero-based position within this group's binding vector, not the ABI binding number.
    pub binding_index: usize,
    /// Storage or read-only-storage kind copied from the launch binding/layout entry.
    pub buffer_type: MirKernelBufferBindingKind,
    /// Static backing-buffer length in bytes; zero can mean no runtime-shaped ABI minimum.
    /// Concrete allocation and binding sizes must come from host arguments in that case.
    pub buffer_byte_len: u64,
    /// Fixed byte offset into the backing buffer; standard launch plans use zero.
    pub buffer_byte_offset: u64,
    /// Length in bytes of the bound range; standard plans use the full reflected byte length.
    pub binding_byte_len: u64,
    /// Minimum bound byte length advertised in the layout; standard plans use the full length.
    /// Zero for runtime-shaped reflection means no static minimum, not an empty host buffer.
    pub min_binding_size: u64,
    /// Whether the layout requests a host-supplied dynamic offset; no value is stored here.
    pub has_dynamic_offset: bool,
    /// Originating function-local ID, or `None` when the resource carries no source local.
    pub source_local: Option<MirLocalId>,
    /// Owned source name if available; `None` when no name was supplied, even for a real parameter.
    pub source_name: Option<String>,
}

/// Vertex-buffer layout for one reflected input, with compact attribute indexes.
///
/// The adapter currently emits one buffer layout and one attribute (index zero) per input; it does
/// not combine attributes into an interleaved buffer or validate stride/offset compatibility.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirWebGpuVertexBufferLayoutDescriptor {
    /// Dense vertex buffer slot assigned from reflected vertex-input order.
    pub buffer_index: usize,
    /// Byte distance between successive vertex or instance records, copied from reflection.
    pub array_stride: u64,
    /// Whether records advance per vertex or per instance.
    pub step_mode: MirWebGpuVertexStepMode,
    /// Compact attribute positions; the current adapter produces only index zero.
    pub attribute_indexes: Vec<usize>,
    /// Number of entries in `attribute_indexes`.
    pub attribute_index_count: usize,
    /// Number of entries in `attributes`.
    pub attribute_count: usize,
    /// Vertex attributes in this buffer; the current adapter emits exactly one per layout.
    pub attributes: Vec<MirWebGpuVertexAttributeDescriptor>,
    /// Owned vertex-input name if available; `None` when reflection supplied no name.
    pub source_name: Option<String>,
}

/// One vertex attribute within its buffer layout, retaining shader location and byte offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirWebGpuVertexAttributeDescriptor {
    /// Zero-based attribute position within its vertex buffer layout.
    pub attribute_index: usize,
    /// Shader input location, independent of buffer and attribute-vector indexes.
    pub shader_location: u32,
    /// Component format of this attribute as reflected by the vertex entry.
    pub format: MirVertexInputFormat,
    /// Byte offset of this attribute within each record, copied without stride validation.
    pub offset: u64,
    /// Owned vertex-input name if available; `None` when reflection supplied no name.
    pub source_name: Option<String>,
}

/// Rate at which a host advances through a vertex buffer while drawing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirWebGpuVertexStepMode {
    /// Advance to the next record for each vertex.
    Vertex,
    /// Advance to the next record for each draw instance.
    Instance,
}

impl MirWebGpuVertexStepMode {
    /// Return the canonical lowercase descriptor spelling without allocation.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Instance => "instance",
        }
    }
}

/// Native workgroup counts, not thread counts, copied from the launch plan.
///
/// All three dimensions are present; zero means zero workgroups on that axis, not an omitted axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirWebGpuDispatchWorkgroups {
    /// Workgroup count along the x axis; zero requests no groups on this axis.
    pub x: u64,
    /// Workgroup count along the y axis; one is the usual unused-axis value.
    pub y: u64,
    /// Workgroup count along the z axis; one is the usual unused-axis value.
    pub z: u64,
}

/// Require unique vertex-input shader locations.
///
/// Empty input succeeds. The first duplicate returns `mir_vertex_input_duplicate_location` with the
/// decimal location in the error detail; input order and contents are unchanged.
pub(crate) fn validate_vertex_input_locations(
    inputs: &[MirVertexInputReflection],
) -> Result<(), MirAbiError> {
    let mut seen = BTreeMap::<u32, &MirVertexInputReflection>::new();
    for input in inputs {
        if seen.insert(input.location, input).is_some() {
            return Err(MirAbiError::with_detail(
                ERR_VERTEX_INPUT_DUPLICATE_LOCATION,
                "mir_vertex_input_duplicate_location",
                input.location.to_string(),
            ));
        }
    }
    Ok(())
}

/// Require unique varying locations within one stage; empty input succeeds.
///
/// The first duplicate returns `mir_varying_duplicate_location` and its decimal location in detail.
pub(crate) fn validate_varying_locations(
    varyings: &[MirVaryingReflection],
) -> Result<(), MirAbiError> {
    let mut seen = BTreeMap::<u32, &MirVaryingReflection>::new();
    for varying in varyings {
        if seen.insert(varying.location, varying).is_some() {
            return Err(MirAbiError::with_detail(
                ERR_VARYING_DUPLICATE_LOCATION,
                "mir_varying_duplicate_location",
                varying.location.to_string(),
            ));
        }
    }
    Ok(())
}

/// Require unique fragment-output locations; empty input succeeds.
///
/// The first duplicate returns `mir_fragment_output_duplicate_location` with its decimal location.
pub(crate) fn validate_fragment_output_locations(
    outputs: &[MirFragmentOutputReflection],
) -> Result<(), MirAbiError> {
    let mut seen = BTreeMap::<u32, &MirFragmentOutputReflection>::new();
    for output in outputs {
        if seen.insert(output.location, output).is_some() {
            return Err(MirAbiError::with_detail(
                ERR_FRAGMENT_OUTPUT_DUPLICATE_LOCATION,
                "mir_fragment_output_duplicate_location",
                output.location.to_string(),
            ));
        }
    }
    Ok(())
}

/// Require both stages to expose the same varying locations, formats, and interpolation modes.
///
/// The caller must provide vertex/fragment reflections with unique varying locations; this function
/// checks neither stage tags nor duplicates. Two empty lists are consistent. Roles and source names
/// are not compared, and list order may differ between stages. No type resolution or resource
/// comparison is performed, and neither reflection is mutated.
///
/// # Errors
///
/// Returns [`MirAbiError`] with the decimal location in `detail`: issue
/// `mir_varying_fragment_without_vertex` for an unmatched fragment input,
/// `mir_varying_stage_mismatch` for a format/interpolation disagreement, or
/// `mir_varying_vertex_without_fragment` for an unused vertex output. The first mismatch wins.
pub fn validate_varying_consistency(
    vertex: &MirKernelReflection,
    fragment: &MirKernelReflection,
) -> Result<(), MirAbiError> {
    // A matching location alone cannot justify a connection: format and interpolation must agree
    // so the host does not link incompatible vertex outputs and fragment inputs.
    for fragment_varying in &fragment.varyings {
        let Some(vertex_varying) = vertex
            .varyings
            .iter()
            .find(|v| v.location == fragment_varying.location)
        else {
            return Err(MirAbiError::with_detail(
                ERR_VARYING_FRAGMENT_WITHOUT_VERTEX,
                "mir_varying_fragment_without_vertex",
                fragment_varying.location.to_string(),
            ));
        };
        if vertex_varying.format != fragment_varying.format
            || vertex_varying.interpolation != fragment_varying.interpolation
        {
            return Err(MirAbiError::with_detail(
                ERR_VARYING_STAGE_MISMATCH,
                "mir_varying_stage_mismatch",
                fragment_varying.location.to_string(),
            ));
        }
    }
    // Reject unused outputs too, so a successful check describes one matched stage interface.
    for vertex_varying in &vertex.varyings {
        if !fragment
            .varyings
            .iter()
            .any(|v| v.location == vertex_varying.location)
        {
            return Err(MirAbiError::with_detail(
                ERR_VARYING_STAGE_MISMATCH,
                "mir_varying_vertex_without_fragment",
                vertex_varying.location.to_string(),
            ));
        }
    }
    Ok(())
}

/// Summarize group layouts in slice order, assigning dense indexes by enumeration.
///
/// Uses actual layout-entry vector lengths, not the groups' stored counts. Group numbers are
/// preserved without sorting; the reflection producer supplies the ordering.
pub(crate) fn pipeline_layout_for_launch_bind_groups(
    bind_groups: &[MirKernelLaunchBindGroup],
) -> MirKernelLaunchPipelineLayout {
    let bind_group_layouts = bind_groups
        .iter()
        .enumerate()
        .map(
            |(bind_group_index, bind_group)| MirKernelLaunchPipelineBindGroupLayout {
                bind_group_index,
                group: bind_group.group,
                layout_entry_count: bind_group.layout_entries.len(),
            },
        )
        .collect::<Vec<_>>();
    MirKernelLaunchPipelineLayout {
        bind_group_layout_count: bind_group_layouts.len(),
        bind_group_layouts,
    }
}

impl MirKernelLaunchPlan {
    /// Project this plan into handle-free WebGPU-shaped descriptor records.
    ///
    /// Preserves group order, stored counts, ABI numbers, byte facts, and the existing workgroup
    /// grid; vertex layouts are enumerated from actual inputs. Index-list counts come from their
    /// vectors. The caller must keep the public plan internally consistent, since this conversion
    /// neither validates nor repairs mismatched counts/indexes or unsupported device features.
    /// Strings and vectors are cloned/allocated; no GPU objects, files, or processes are created.
    /// Empty plan vectors stay empty, and sparse group numbers do not cause placeholder layouts
    /// to be inserted. Entry name, top-level stage, effective workgroup size, and builtin
    /// dependencies are not included in the adapter; retain the plan for those facts. Zero
    /// runtime-shaped byte lengths are copied verbatim, not replaced with host argument sizes.
    pub fn webgpu_adapter(&self) -> MirWebGpuLaunchAdapter {
        let bind_group_indexes = self
            .bind_groups
            .iter()
            .map(|group| group.bind_group_index)
            .collect::<Vec<_>>();
        let bind_group_index_count = bind_group_indexes.len();
        let vertex_buffer_layout_descriptor_indexes = self
            .vertex_inputs
            .iter()
            .enumerate()
            .map(|(buffer_index, _)| buffer_index)
            .collect::<Vec<_>>();
        let vertex_buffer_layout_descriptor_index_count =
            vertex_buffer_layout_descriptor_indexes.len();

        MirWebGpuLaunchAdapter {
            pipeline_layout_descriptor: webgpu_pipeline_layout_descriptor(&self.pipeline_layout),
            bind_group_layout_descriptor_count: self.bind_group_count,
            bind_group_layout_descriptor_indexes: bind_group_indexes.clone(),
            bind_group_layout_descriptor_index_count: bind_group_index_count,
            bind_group_layout_descriptors: self
                .bind_groups
                .iter()
                .map(webgpu_bind_group_layout_descriptor)
                .collect(),
            bind_group_descriptor_count: self.bind_group_count,
            bind_group_descriptor_indexes: bind_group_indexes,
            bind_group_descriptor_index_count: bind_group_index_count,
            bind_group_descriptors: self
                .bind_groups
                .iter()
                .map(webgpu_bind_group_descriptor)
                .collect(),
            vertex_buffer_layout_descriptor_count: self.vertex_input_count,
            vertex_buffer_layout_descriptor_indexes,
            vertex_buffer_layout_descriptor_index_count,
            vertex_buffer_layout_descriptors: self
                .vertex_inputs
                .iter()
                .enumerate()
                .map(|(buffer_index, input)| {
                    webgpu_vertex_buffer_layout_descriptor(buffer_index, input)
                })
                .collect(),
            dispatch_workgroup_dimension_count: 3,
            dispatch_workgroups: MirWebGpuDispatchWorkgroups {
                x: self.workgroup_count.x,
                y: self.workgroup_count.y,
                z: self.workgroup_count.z,
            },
        }
    }
}

/// Preserve compact layout references and the source's stored count without revalidation.
fn webgpu_pipeline_layout_descriptor(
    layout: &MirKernelLaunchPipelineLayout,
) -> MirWebGpuPipelineLayoutDescriptor {
    let bind_group_layout_indexes = layout
        .bind_group_layouts
        .iter()
        .map(|bind_group_layout| bind_group_layout.bind_group_index)
        .collect::<Vec<_>>();
    let bind_group_layout_index_count = bind_group_layout_indexes.len();

    MirWebGpuPipelineLayoutDescriptor {
        bind_group_layout_count: layout.bind_group_layout_count,
        bind_group_layout_indexes,
        bind_group_layout_index_count,
    }
}

/// Project layout entries in group order; retain the stored entry count and correlation indexes.
fn webgpu_bind_group_layout_descriptor(
    group: &MirKernelLaunchBindGroup,
) -> MirWebGpuBindGroupLayoutDescriptor {
    let layout_entry_indexes = group
        .layout_entries
        .iter()
        .map(|entry| entry.layout_entry_index)
        .collect::<Vec<_>>();
    let layout_entry_index_count = layout_entry_indexes.len();

    MirWebGpuBindGroupLayoutDescriptor {
        bind_group_index: group.bind_group_index,
        group: group.group,
        layout_entry_indexes,
        layout_entry_index_count,
        entry_count: group.layout_entry_count,
        entries: group
            .layout_entries
            .iter()
            .map(webgpu_bind_group_layout_entry_descriptor)
            .collect(),
    }
}

/// Copy layout-facing facts without resolving a type, checking a byte range, or creating a handle.
fn webgpu_bind_group_layout_entry_descriptor(
    entry: &MirKernelLaunchBindGroupLayoutEntry,
) -> MirWebGpuBindGroupLayoutEntryDescriptor {
    MirWebGpuBindGroupLayoutEntryDescriptor {
        binding: entry.binding,
        binding_index: entry.binding_index,
        buffer_byte_len: entry.buffer_byte_len,
        buffer_byte_offset: entry.buffer_byte_offset,
        binding_byte_len: entry.binding_byte_len,
        visibility: entry.shader_visibility,
        buffer_type: entry.buffer_binding_type,
        has_dynamic_offset: entry.has_dynamic_offset,
        min_binding_size: entry.min_binding_size,
        resource_index: entry.resource_index,
        layout_entry_index: entry.layout_entry_index,
        source_local: entry.source_local,
        source_name: entry.source_name.clone(),
    }
}

/// Project bound resources in group order while retaining the stored binding count.
fn webgpu_bind_group_descriptor(group: &MirKernelLaunchBindGroup) -> MirWebGpuBindGroupDescriptor {
    let entry_indexes = group
        .bindings
        .iter()
        .map(|binding| binding.binding_index)
        .collect::<Vec<_>>();
    let entry_index_count = entry_indexes.len();

    MirWebGpuBindGroupDescriptor {
        bind_group_index: group.bind_group_index,
        group: group.group,
        entry_indexes,
        entry_index_count,
        entry_count: group.binding_count,
        entries: group
            .bindings
            .iter()
            .map(webgpu_bind_group_entry_descriptor)
            .collect(),
    }
}

/// Preserve binding/resource identity and element metadata for a host to attach a buffer later.
fn webgpu_bind_group_entry_descriptor(
    binding: &MirKernelLaunchBinding,
) -> MirWebGpuBindGroupEntryDescriptor {
    MirWebGpuBindGroupEntryDescriptor {
        binding: binding.binding,
        kind: binding.kind,
        role: binding.role,
        access: binding.access,
        shader_access: binding.shader_access,
        shader_visibility: binding.shader_visibility,
        element_ty: binding.element_ty,
        element_layout: binding.element_layout,
        element_byte_width: binding.element_byte_width,
        element_count: binding.element_count,
        resource_index: binding.resource_index,
        binding_index: binding.binding_index,
        buffer_type: binding.buffer_binding_type,
        buffer_byte_len: binding.buffer_byte_len,
        buffer_byte_offset: binding.buffer_byte_offset,
        binding_byte_len: binding.binding_byte_len,
        min_binding_size: binding.min_binding_size,
        has_dynamic_offset: binding.has_dynamic_offset,
        source_local: binding.source_local,
        source_name: binding.source_name.clone(),
    }
}

/// Give one reflected input its own buffer layout and single attribute at compact index zero.
///
/// Keeping shader location separate from buffer position preserves sparse locations. No attempt is
/// made to infer interleaving, adjust stride, or check whether the attribute fits a record.
fn webgpu_vertex_buffer_layout_descriptor(
    buffer_index: usize,
    input: &MirVertexInputReflection,
) -> MirWebGpuVertexBufferLayoutDescriptor {
    let attributes = vec![MirWebGpuVertexAttributeDescriptor {
        attribute_index: 0,
        shader_location: input.location,
        format: input.format,
        offset: input.offset_bytes,
        source_name: input.source_name.clone(),
    }];
    let attribute_indexes = attributes
        .iter()
        .map(|attribute| attribute.attribute_index)
        .collect::<Vec<_>>();
    let attribute_index_count = attribute_indexes.len();
    let step_mode = match input.step_mode {
        MirInputStepMode::Vertex => MirWebGpuVertexStepMode::Vertex,
        MirInputStepMode::Instance => MirWebGpuVertexStepMode::Instance,
    };
    MirWebGpuVertexBufferLayoutDescriptor {
        buffer_index,
        array_stride: input.stride_bytes,
        step_mode,
        attribute_indexes,
        attribute_index_count,
        attribute_count: attributes.len(),
        attributes,
        source_name: input.source_name.clone(),
    }
}

/// Project a binding into a layout entry with the caller's compact entry index.
///
/// All remaining identities and byte facts are copied unchanged; this does not validate them.
pub(crate) fn layout_entry_for_launch_binding(
    layout_entry_index: usize,
    binding: &MirKernelLaunchBinding,
) -> MirKernelLaunchBindGroupLayoutEntry {
    MirKernelLaunchBindGroupLayoutEntry {
        layout_entry_index,
        binding_index: binding.binding_index,
        resource_index: binding.resource_index,
        binding: binding.binding,
        buffer_byte_len: binding.buffer_byte_len,
        buffer_byte_offset: binding.buffer_byte_offset,
        binding_byte_len: binding.binding_byte_len,
        shader_visibility: binding.shader_visibility,
        buffer_binding_type: binding.buffer_binding_type,
        min_binding_size: binding.min_binding_size,
        has_dynamic_offset: binding.has_dynamic_offset,
        source_local: binding.source_local,
        source_name: binding.source_name.clone(),
    }
}

/// Derive native workgroup counts from the function's collection family and effective workgroup.
///
/// Delegates to [`collection_op_workgroup_count`]: a body containing dense, quantized, or grouped
/// matmul treats `dispatch_size` as a tile/workgroup grid and returns it unchanged. All other
/// bodies use componentwise `ceil(dispatch_size / effective)`, including reductions whose dispatch
/// stores element coverage. Classification scans stored statements, including unreachable blocks,
/// but not callee bodies; a matmul call only inside a callee does not select tile-grid semantics.
/// An elementwise launch with effective size one keeps its thread count as its workgroup count.
///
/// Callers must supply dispatch units consistent with the function family. Zero effective
/// dimensions are defensively treated as one by the delegate, not rejected; zero dispatch
/// dimensions yield zero counts. No device-limit validation or launch occurs here.
#[must_use]
pub fn launch_geometry(
    function: &MirFunction,
    dispatch_size: MirKernelDispatchSize,
    effective: MirWorkgroupSize,
) -> MirKernelWorkgroupCount {
    collection_op_workgroup_count(function, dispatch_size, effective)
}

/// Encode an element/thread coverage count on x, with unused y/z dimensions equal to one.
///
/// Zero elements remain zero; this is coverage, not a conversion to workgroup count.
pub(crate) fn dispatch_size_for_1d_elements(element_count: u64) -> MirKernelDispatchSize {
    MirKernelDispatchSize {
        x: element_count,
        y: 1,
        z: 1,
    }
}

/// Compute componentwise ceiling division for ordinary thread-coverage dispatch.
///
/// Returns `mir_kernel_workgroup_nonzero` if any workgroup dimension is zero; zero dispatch
/// dimensions otherwise yield zero groups. This helper does not apply matmul tile-grid semantics.
pub(crate) fn workgroup_count_for_dispatch(
    dispatch_size: MirKernelDispatchSize,
    workgroup: MirWorkgroupSize,
) -> Result<MirKernelWorkgroupCount, MirAbiError> {
    Ok(MirKernelWorkgroupCount {
        x: ceil_div_dimension(dispatch_size.x, workgroup.x)?,
        y: ceil_div_dimension(dispatch_size.y, workgroup.y)?,
        z: ceil_div_dimension(dispatch_size.z, workgroup.z)?,
    })
}
