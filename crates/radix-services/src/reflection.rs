//! Schema-versioned JSON projection of GPU reflection attached to compiler output.
//!
//! Accepts Metal/WGSL text output carrying `crate::mir::MirGpuReflection` and returns owned,
//! pretty-printed JSON, or no payload when that output has no supported reflection. The MIR ABI
//! types own reflection, launch-plan grouping, and WebGPU descriptor derivation. These private
//! serialization records deliberately expose selected fields rather than the full Rust model;
//! this is not an artifact codec from which MIR or complete reflection can be reconstructed.
//!
//! Producers must supply coherent resources, byte sizes, stage facts, and companion identity
//! domains. This layer preserves reflection list order and upstream launch-plan indexes/counts
//! without validating device limits or repairing metadata. Type/layout IDs refer to the originating
//! arenas, local IDs to their declaring function, and function IDs to the originating MIR program;
//! serialization does not resolve them. The JSON launch plan is newly derived from each entry's
//! reflected resource list, not captured from a live host launch. Empty lists remain empty JSON
//! arrays. Optional names are omitted; other absent IDs can be null as documented below.
//! Serialization errors propagate as `serde_json::Error`, not diagnostics.
//! No source is analyzed, files written, processes launched, or device resources allocated here.
//! Product emit adapters consume the returned string and own writing/reporting failures.

// Reflection wire structs and helpers below are only constructed when the Metal text backend is enabled.
#![allow(dead_code)]

use serde::Serialize;

/// Version of this selected JSON surface, independent of MIR/image schema versions.
const GPU_REFLECTION_SCHEMA_VERSION: u32 = 1;

/// Serialize the supported GPU reflection on a compiler output into owned, pretty-printed JSON.
///
/// With the corresponding features enabled, accepts `Output::MetalText` and `Output::WgslText`
/// and labels them `metal` and `wgsl-text`. Returns `Ok(None)` for other output variants or
/// a supported variant whose reflection is `None`; builds without either backend always return
/// `Ok(None)`. A present reflection with zero kernels still yields `Some` JSON, not absence.
///
/// The payload includes a schema version, selected entry/resource facts, derived launch plans
/// and WebGPU-shaped descriptors, and an optional graphics pipeline summary. IDs are numeric
/// references into the originating compiler state, not portable type definitions. No metadata
/// validation or GPU availability check is performed, and the borrowed output is not mutated.
/// The caller owns writing the string and deciding whether unavailable reflection is an error.
///
/// Launch bindings are derived by `MirKernelReflection::launch_plan`: groups and bindings sort by
/// ABI slot, ranges cover each reflected buffer from offset zero, and dynamic offsets are false.
/// Original resource order remains visible through `resource_index`. Opaque bound resources,
/// partition arguments, and fault-site details are not included, so this selected JSON view is not
/// sufficient to reconstruct every host launch. The WebGPU-shaped adapter is also included for
/// Metal output; its presence identifies a descriptor vocabulary, not the emitting backend.
///
/// # Errors
///
/// Propagates `serde_json::Error` if serialization fails; no partial JSON string is returned.
pub fn output_reflection_json(output: &crate::Output) -> Result<Option<String>, serde_json::Error> {
    #[cfg(not(feature = "mir-metal"))]
    {
        let _output = output;
        Ok(None)
    }
    #[cfg(feature = "mir-metal")]
    {
        // The output variant identifies the emitter; reflected provenance alone cannot select it.
        let (target, reflection) = match output {
            crate::Output::MetalText(out) => match out.reflection.as_ref() {
                Some(reflection) => ("metal", reflection),
                None => return Ok(None),
            },
            _ => return Ok(None),
        };
        serde_json::to_string_pretty(&GpuReflectionJson::from_reflection(target, reflection))
            .map(Some)
    }
}

/// Top-level selected schema, kept separate from MIR's own serialization contract.
/// `pipeline == None` omits the key; `kernels` retains producer order even when empty.
#[derive(Serialize)]
struct GpuReflectionJson {
    schema_version: u32,
    target: &'static str,
    kernels: Vec<KernelReflectionJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pipeline: Option<GraphicsPipelineReflectionJson>,
}

/// One entry's identity, selected interfaces, and host launch description.
/// `function` is omitted for source-only entries, not replaced by the MIR model's placeholder ID.
/// Stage-specific lists can be empty; full varyings, fragment outputs, bound resources, and fault
/// metadata are not projected here. `vertex_input_count` is derived from the projected input list.
#[derive(Serialize)]
struct KernelReflectionJson {
    #[serde(skip_serializing_if = "Option::is_none")]
    function: Option<u32>,
    provenance: KernelProvenanceJson,
    entry_name: String,
    shader_stage: &'static str,
    resources: Vec<KernelResourceReflectionJson>,
    vertex_input_count: usize,
    vertex_inputs: Vec<VertexInputReflectionJson>,
    builtin_inputs: Vec<KernelBuiltinInputReflectionJson>,
    called_builtins: Vec<&'static str>,
    launch: KernelLaunchPlanJson,
    workgroup: WorkgroupJson,
    dispatch_size: DispatchSizeJson,
    workgroup_count: WorkgroupCountJson,
}

/// Tagged identity domain: `mir-function` carries `function`, `source-function` carries
/// `source_def`. The unused key is omitted, so identical numeric IDs in different domains do not
/// imply the same identity. Neither value is a persistent cross-program lookup key.
#[derive(Serialize)]
struct KernelProvenanceJson {
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    function: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_def: Option<u32>,
}

/// Host-facing launch projection derived by the MIR reflection API, not recomputed from JSON.
/// Groups/layouts use the producer's sorted ABI order, while compact indexes and original ABI
/// numbers remain distinct. Workgroup, dispatch extent, and workgroup count are separate facts.
#[derive(Serialize)]
struct KernelLaunchPlanJson {
    entry_name: String,
    shader_stage: &'static str,
    pipeline_layout: KernelLaunchPipelineLayoutJson,
    bind_group_count: usize,
    bind_groups: Vec<KernelLaunchBindGroupJson>,
    webgpu_adapter: WebGpuLaunchAdapterJson,
    required_builtins: Vec<&'static str>,
    builtin_inputs: Vec<KernelBuiltinInputReflectionJson>,
    called_builtins: Vec<&'static str>,
    workgroup: WorkgroupJson,
    dispatch_size: DispatchSizeJson,
    workgroup_count: WorkgroupCountJson,
}

/// Ordered group-layout summaries; count and compact group slots come from the launch plan.
#[derive(Serialize)]
struct KernelLaunchPipelineLayoutJson {
    bind_group_layout_count: usize,
    bind_group_layouts: Vec<KernelLaunchPipelineBindGroupLayoutJson>,
}

/// A compact plan group slot paired with its possibly sparse ABI `group` number.
#[derive(Serialize)]
struct KernelLaunchPipelineBindGroupLayoutJson {
    bind_group_index: usize,
    group: u32,
    layout_entry_count: usize,
}

/// Offset-mode summary flags flattened into the containing group's JSON object.
/// Grouping these fields in Rust must not introduce a nested object into the selected schema.
#[derive(Serialize)]
struct KernelLaunchOffsetModeFlagsJson {
    requires_dynamic_offsets: bool,
    has_non_dynamic_offsets: bool,
    has_mixed_offset_modes: bool,
}

/// Bindings and redundant summaries for one ABI group, copied without reconciliation.
///
/// Per-binding vectors follow launch binding order. `resource_indexes` reference the original
/// reflection resource list; `binding_indexes` are ABI binding numbers despite their name, while
/// `layout_entry_indexes` are dense group-local positions. Filtered fixed/dynamic subsets retain
/// binding order. `source_locals` and `source_names` independently omit absent values and need not
/// be parallel to the complete binding list. Each named vector's count is copied;
/// `offset_mode_count` instead counts distinct fixed/dynamic modes. Offsets/sizes are bytes;
/// flags request dynamic offsets without supplying their runtime values.
#[derive(Serialize)]
struct KernelLaunchBindGroupJson {
    /// Dense position in this plan's group vector, not the shader's declared group number.
    bind_group_index: usize,
    /// Declared shader ABI group, which can be sparse.
    group: u32,
    // Indexes into the original reflection resource list, unlike group-local layout indexes.
    resource_indexes: Vec<usize>,
    resource_index_count: usize,
    resource_kinds: Vec<&'static str>,
    resource_kind_count: usize,
    resource_roles: Vec<&'static str>,
    resource_role_count: usize,
    shader_accesses: Vec<&'static str>,
    shader_access_count: usize,
    buffer_binding_types: Vec<&'static str>,
    buffer_binding_type_count: usize,
    buffer_byte_offsets: Vec<u64>,
    buffer_byte_offset_count: usize,
    buffer_byte_lens: Vec<u64>,
    buffer_byte_len_count: usize,
    binding_byte_lens: Vec<u64>,
    binding_byte_len_count: usize,
    min_binding_sizes: Vec<u64>,
    min_binding_size_count: usize,
    has_dynamic_offsets: Vec<bool>,
    dynamic_offset_flag_count: usize,
    offset_modes: Vec<&'static str>,
    offset_mode_entry_count: usize,
    #[serde(flatten)]
    offset_mode_flags: KernelLaunchOffsetModeFlagsJson,
    // Distinct modes present (zero, one, or two), not the number of bindings.
    offset_mode_count: usize,
    has_only_non_dynamic_offsets: bool,
    has_only_dynamic_offsets: bool,
    non_dynamic_offset_count: usize,
    non_dynamic_offset_resource_indexes: Vec<usize>,
    non_dynamic_offset_resource_index_count: usize,
    non_dynamic_offset_binding_indexes: Vec<u32>,
    non_dynamic_offset_binding_index_count: usize,
    non_dynamic_offset_layout_entry_indexes: Vec<usize>,
    non_dynamic_offset_layout_entry_index_count: usize,
    dynamic_offset_count: usize,
    dynamic_offset_resource_indexes: Vec<usize>,
    dynamic_offset_resource_index_count: usize,
    dynamic_offset_binding_indexes: Vec<u32>,
    dynamic_offset_binding_index_count: usize,
    dynamic_offset_layout_entry_indexes: Vec<usize>,
    dynamic_offset_layout_entry_index_count: usize,
    // ABI binding numbers despite the name; layout_entry_indexes are compact positions.
    binding_indexes: Vec<u32>,
    binding_index_count: usize,
    layout_entry_indexes: Vec<usize>,
    layout_entry_index_count: usize,
    // Missing locals/names are filtered independently by the plan producer, not padded with nulls.
    source_locals: Vec<u32>,
    source_local_count: usize,
    source_names: Vec<String>,
    source_name_count: usize,
    binding_count: usize,
    layout_entry_count: usize,
    layout_entries: Vec<KernelLaunchBindGroupLayoutEntryJson>,
    bindings: Vec<KernelLaunchBindingJson>,
}

/// Selected layout entry with resource/entry correlation and minimum binding size in bytes.
/// The fuller WebGPU layout descriptor below also exposes backing range and compact binding index.
/// Absent `source_local` becomes null; absent `source_name` is omitted.
#[derive(Serialize)]
struct KernelLaunchBindGroupLayoutEntryJson {
    layout_entry_index: usize,
    resource_index: usize,
    binding: u32,
    shader_visibility: &'static str,
    buffer_binding_type: &'static str,
    min_binding_size: u64,
    has_dynamic_offset: bool,
    // Null when no source parameter local was recorded; absence of a name is encoded separately.
    source_local: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_name: Option<String>,
}

/// One binding's ABI slot, source/shader access, cell layout, and byte-range description.
/// Cell width is bytes per whole element, not necessarily a scalar lane. Source access and shader
/// access are carried separately because a source write can require a read-write shader binding.
/// Absent source local is null; absent source name is omitted. Ranges are not checked here.
#[derive(Serialize)]
struct KernelLaunchBindingJson {
    /// Dense position among this group's sorted bindings.
    binding_index: usize,
    /// Position in the entry's original, unsorted reflection resource vector.
    resource_index: usize,
    /// Declared shader ABI binding number, not a vector position.
    binding: u32,
    kind: &'static str,
    role: &'static str,
    access: &'static str,
    shader_access: &'static str,
    shader_visibility: &'static str,
    buffer_binding_type: &'static str,
    element_type: TypeRefJson,
    element_layout: &'static str,
    element_byte_width: u16,
    // Preserves the MIR runtime-shaped count sentinel; this is not always a literal buffer length.
    element_count: u64,
    buffer_byte_len: u64,
    buffer_byte_offset: u64,
    binding_byte_len: u64,
    min_binding_size: u64,
    has_dynamic_offset: bool,
    // Null when no source parameter local was recorded; absence of a name is encoded separately.
    source_local: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_name: Option<String>,
}

/// WebGPU-shaped descriptor data derived by the MIR launch-plan adapter.
/// These are descriptions, not live GPU objects or a promise of WebGPU execution support. Stored
/// counts/index vectors are preserved; dispatch uses workgroup counts, not raw dispatch extents.
#[derive(Serialize)]
struct WebGpuLaunchAdapterJson {
    pipeline_layout_descriptor: WebGpuPipelineLayoutDescriptorJson,
    bind_group_layout_descriptor_count: usize,
    bind_group_layout_descriptor_indexes: Vec<usize>,
    bind_group_layout_descriptor_index_count: usize,
    bind_group_layout_descriptors: Vec<WebGpuBindGroupLayoutDescriptorJson>,
    bind_group_descriptor_count: usize,
    bind_group_descriptor_indexes: Vec<usize>,
    bind_group_descriptor_index_count: usize,
    bind_group_descriptors: Vec<WebGpuBindGroupDescriptorJson>,
    vertex_buffer_layout_descriptor_count: usize,
    vertex_buffer_layout_descriptor_indexes: Vec<usize>,
    vertex_buffer_layout_descriptor_index_count: usize,
    vertex_buffer_layout_descriptors: Vec<WebGpuVertexBufferLayoutDescriptorJson>,
    dispatch_workgroup_dimension_count: usize,
    dispatch_workgroups: WebGpuDispatchWorkgroupsJson,
}

/// Compact references to bind-group layouts. Serde renames keep the JSON's `bind_group_layout_*`
/// keys independent of the shorter private Rust field names.
#[derive(Serialize)]
struct WebGpuPipelineLayoutDescriptorJson {
    #[serde(rename = "bind_group_layout_count")]
    count: usize,
    #[serde(rename = "bind_group_layout_indexes")]
    indexes: Vec<usize>,
    #[serde(rename = "bind_group_layout_index_count")]
    index_count: usize,
}

/// One group's layout descriptors in plan order, retaining ABI group and compact entry indexes.
#[derive(Serialize)]
struct WebGpuBindGroupLayoutDescriptorJson {
    bind_group_index: usize,
    group: u32,
    layout_entry_indexes: Vec<usize>,
    layout_entry_index_count: usize,
    entry_count: usize,
    entries: Vec<WebGpuBindGroupLayoutEntryDescriptorJson>,
}

/// WebGPU-facing layout entry with visibility, buffer kind, and byte-size constraints.
/// Resource/entry/binding positions remain separate from the ABI binding number. Optional source
/// metadata follows the same null-local/omitted-name convention as launch bindings.
#[derive(Serialize)]
struct WebGpuBindGroupLayoutEntryDescriptorJson {
    binding: u32,
    binding_index: usize,
    buffer_byte_len: u64,
    buffer_byte_offset: u64,
    binding_byte_len: u64,
    visibility: &'static str,
    buffer_type: &'static str,
    has_dynamic_offset: bool,
    min_binding_size: u64,
    resource_index: usize,
    layout_entry_index: usize,
    // Null when no source parameter local was recorded; absence of a name is encoded separately.
    source_local: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_name: Option<String>,
}

/// One group's bound-resource descriptors, retaining compact entry references and stored counts.
#[derive(Serialize)]
struct WebGpuBindGroupDescriptorJson {
    bind_group_index: usize,
    group: u32,
    entry_indexes: Vec<usize>,
    entry_index_count: usize,
    entry_count: usize,
    entries: Vec<WebGpuBindGroupEntryDescriptorJson>,
}

/// A bound buffer range plus enough semantic and source correlation for host inspection.
/// No buffer handle is serialized. All offsets/lengths/minimum sizes are bytes; element counts
/// remain cell counts and can carry the runtime-shaped sentinel described on resource reflection.
#[derive(Serialize)]
struct WebGpuBindGroupEntryDescriptorJson {
    binding: u32,
    kind: &'static str,
    role: &'static str,
    access: &'static str,
    shader_access: &'static str,
    shader_visibility: &'static str,
    element_type: TypeRefJson,
    element_layout: &'static str,
    element_byte_width: u16,
    // Preserves the MIR runtime-shaped count sentinel; this is not always a literal buffer length.
    element_count: u64,
    resource_index: usize,
    binding_index: usize,
    buffer_type: &'static str,
    buffer_byte_len: u64,
    buffer_byte_offset: u64,
    binding_byte_len: u64,
    min_binding_size: u64,
    has_dynamic_offset: bool,
    // Null when no source parameter local was recorded; absence of a name is encoded separately.
    source_local: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_name: Option<String>,
}

/// One vertex-buffer layout with byte stride and attribute references in adapter order.
/// An absent source name is omitted; it is not required to identify the buffer's compact slot.
#[derive(Serialize)]
struct WebGpuVertexBufferLayoutDescriptorJson {
    buffer_index: usize,
    array_stride: u64,
    step_mode: &'static str,
    attribute_indexes: Vec<usize>,
    attribute_index_count: usize,
    attribute_count: usize,
    attributes: Vec<WebGpuVertexAttributeDescriptorJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_name: Option<String>,
}

/// Attribute format and byte offset paired with a shader location and compact attribute index.
#[derive(Serialize)]
struct WebGpuVertexAttributeDescriptorJson {
    attribute_index: usize,
    shader_location: u32,
    format: &'static str,
    offset: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_name: Option<String>,
}

/// Native dispatch grid in workgroups along all three axes, with no extra division or rounding.
#[derive(Serialize)]
struct WebGpuDispatchWorkgroupsJson {
    x: u64,
    y: u64,
    z: u64,
}

/// Declared builtin parameter: local ID in the originating function plus type/layout and axis.
/// A missing source name is omitted, but the required local ID is always serialized.
#[derive(Serialize)]
struct KernelBuiltinInputReflectionJson {
    source_local: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_name: Option<String>,
    builtin: &'static str,
    axis: &'static str,
    ty: TypeRefJson,
    layout: &'static str,
}

/// Selected typed-buffer ABI facts, preserving producer resource order and group/binding slots.
/// `element_count` counts cells; `u64::MAX - 1` is the MIR ABI's runtime-shaped sentinel, not an
/// allocatable cell count. `buffer_byte_len == 0` can describe a runtime-sized resource with no
/// static minimum. Shape dimensions and stage-I/O roles are not projected. A missing source local
/// is null; a missing source name is omitted, including for synthesized resources. Consumers must
/// recognize the count sentinel before doing size arithmetic. These `u64` facts remain JSON
/// numbers: consumers using floating-point numbers must account for loss of integer precision.
#[derive(Serialize)]
struct KernelResourceReflectionJson {
    group: u32,
    binding: u32,
    kind: &'static str,
    role: &'static str,
    access: &'static str,
    element_type: TypeRefJson,
    element_layout: &'static str,
    element_byte_width: u16,
    // Preserves the MIR runtime-shaped count sentinel; this is not always a literal buffer length.
    element_count: u64,
    buffer_byte_len: u64,
    // Null when no source parameter local was recorded; absence of a name is encoded separately.
    source_local: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_name: Option<String>,
}

/// Selected vertex attribute facts; offset and stride are bytes, location is a shader input slot.
/// No source name is required. The full MIR reflection's stage-I/O role is not projected.
#[derive(Serialize)]
struct VertexInputReflectionJson {
    #[serde(skip_serializing_if = "Option::is_none")]
    source_name: Option<String>,
    location: u32,
    format: &'static str,
    step_mode: &'static str,
    offset_bytes: u64,
    stride_bytes: u64,
}

/// Arena-scoped semantic type ID plus optional physical-layout ID, not a portable type schema.
/// `layout == None` serializes as null: no layout ID is carried, not a type-analysis failure.
#[derive(Serialize)]
struct TypeRefJson {
    semantic: u32,
    // Null means no carried physical layout; semantic identity remains present.
    layout: Option<u32>,
}

/// Effective threads per workgroup in each axis; graphics reflection can use unit dimensions.
#[derive(Serialize)]
struct WorkgroupJson {
    x: u32,
    y: u32,
    z: u32,
}

/// Operation-dependent dispatch coverage, which can be thread extents or a tile grid.
/// Consumers must not universally interpret these values as thread counts.
#[derive(Serialize)]
struct DispatchSizeJson {
    x: u64,
    y: u64,
    z: u64,
}

/// Already-derived workgroup grid, distinct from both workgroup size and dispatch coverage.
#[derive(Serialize)]
struct WorkgroupCountJson {
    x: u64,
    y: u64,
    z: u64,
}

/// Selected draw/pipeline summary and per-stage buffer resources in producer order.
/// Counts are copied from reflection rather than cross-checked against entry interfaces. Absent
/// depth/stencil state omits the key; this is not the full graphics pipeline reflection model.
#[derive(Serialize)]
struct GraphicsPipelineReflectionJson {
    color_target_formats: Vec<&'static str>,
    primitive_topology: &'static str,
    vertex_count: u32,
    vertex_input_count: usize,
    varying_count: usize,
    vertex_resources: Vec<KernelResourceReflectionJson>,
    vertex_resource_count: usize,
    fragment_resources: Vec<KernelResourceReflectionJson>,
    fragment_resource_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth_stencil: Option<DepthStencilStateJson>,
}

/// Depth comparison/write policy and stencil masks with independent front/back face operations.
#[derive(Serialize)]
struct DepthStencilStateJson {
    depth_write_enabled: bool,
    depth_compare: &'static str,
    stencil_read_mask: u32,
    stencil_write_mask: u32,
    stencil_front: StencilFaceStateJson,
    stencil_back: StencilFaceStateJson,
}

/// Canonical comparison and failure/pass operation spellings for one stencil face.
#[derive(Serialize)]
struct StencilFaceStateJson {
    compare: &'static str,
    fail_op: &'static str,
    depth_fail_op: &'static str,
    pass_op: &'static str,
}

#[cfg(feature = "mir-core")]
impl GpuReflectionJson {
    /// Attach the JSON schema/target labels without coupling the ABI model to this wire shape.
    fn from_reflection(target: &'static str, reflection: &crate::mir::MirGpuReflection) -> Self {
        Self {
            schema_version: GPU_REFLECTION_SCHEMA_VERSION,
            target,
            kernels: reflection
                .kernels
                .iter()
                .map(kernel_reflection_json)
                .collect(),
            pipeline: reflection.pipeline.as_ref().map(pipeline_reflection_json),
        }
    }
}

/// Project selected entry facts and derive the host launch view from the same reflection snapshot.
/// The legacy `function` field can be a placeholder for source-only graphics entries, so identity
/// comes from provenance. Launch construction may reorder resources; the top-level list must not
/// follow that sort because launch `resource_index` values refer back to its original positions.
#[cfg(feature = "mir-core")]
fn kernel_reflection_json(kernel: &crate::mir::MirKernelReflection) -> KernelReflectionJson {
    KernelReflectionJson {
        function: kernel.mir_function_provenance().map(|function| function.0),
        provenance: kernel_provenance_json(kernel.provenance),
        entry_name: kernel.entry_name.clone(),
        shader_stage: kernel.shader_stage.spelling(),
        resources: kernel
            .resources
            .iter()
            .map(resource_reflection_json)
            .collect(),
        vertex_input_count: kernel.vertex_inputs.len(),
        vertex_inputs: kernel
            .vertex_inputs
            .iter()
            .map(vertex_input_reflection_json)
            .collect(),
        builtin_inputs: kernel
            .builtin_inputs
            .iter()
            .map(builtin_input_reflection_json)
            .collect(),
        called_builtins: kernel
            .called_builtins
            .iter()
            .map(|builtin| builtin.spelling())
            .collect(),
        launch: launch_plan_json(&kernel.launch_plan()),
        workgroup: WorkgroupJson {
            x: kernel.workgroup.x,
            y: kernel.workgroup.y,
            z: kernel.workgroup.z,
        },
        dispatch_size: DispatchSizeJson {
            x: kernel.dispatch_size.x,
            y: kernel.dispatch_size.y,
            z: kernel.dispatch_size.z,
        },
        workgroup_count: WorkgroupCountJson {
            x: kernel.workgroup_count.x,
            y: kernel.workgroup_count.y,
            z: kernel.workgroup_count.z,
        },
    }
}

/// Keep source-definition IDs distinct from MIR IDs instead of leaking a placeholder function ID.
#[cfg(feature = "mir-core")]
fn kernel_provenance_json(provenance: crate::mir::MirKernelProvenance) -> KernelProvenanceJson {
    match provenance {
        crate::mir::MirKernelProvenance::MirFunction(function) => KernelProvenanceJson {
            kind: "mir-function",
            function: Some(function.0),
            source_def: None,
        },
        crate::mir::MirKernelProvenance::SourceFunction(def_id) => KernelProvenanceJson {
            kind: "source-function",
            function: None,
            source_def: Some(def_id.0),
        },
    }
}

/// Include both the target-neutral launch description and its derived WebGPU-shaped host view.
/// The adapter owns descriptor derivation; serialization must not duplicate that ABI logic.
/// Required builtins are the producer's deduplicated union of parameter and body dependencies;
/// keep the two original lists too so consumers can distinguish declaration from use.
fn launch_plan_json(plan: &crate::mir::MirKernelLaunchPlan) -> KernelLaunchPlanJson {
    let webgpu_adapter = plan.webgpu_adapter();
    KernelLaunchPlanJson {
        entry_name: plan.entry_name.clone(),
        shader_stage: plan.shader_stage.spelling(),
        pipeline_layout: launch_pipeline_layout_json(&plan.pipeline_layout),
        bind_group_count: plan.bind_group_count,
        bind_groups: plan
            .bind_groups
            .iter()
            .map(launch_bind_group_json)
            .collect(),
        webgpu_adapter: webgpu_launch_adapter_json(&webgpu_adapter),
        required_builtins: plan
            .required_builtins
            .iter()
            .map(|builtin| builtin.spelling())
            .collect(),
        builtin_inputs: plan
            .builtin_inputs
            .iter()
            .map(builtin_input_reflection_json)
            .collect(),
        called_builtins: plan
            .called_builtins
            .iter()
            .map(|builtin| builtin.spelling())
            .collect(),
        workgroup: WorkgroupJson {
            x: plan.workgroup.x,
            y: plan.workgroup.y,
            z: plan.workgroup.z,
        },
        dispatch_size: DispatchSizeJson {
            x: plan.dispatch_size.x,
            y: plan.dispatch_size.y,
            z: plan.dispatch_size.z,
        },
        workgroup_count: WorkgroupCountJson {
            x: plan.workgroup_count.x,
            y: plan.workgroup_count.y,
            z: plan.workgroup_count.z,
        },
    }
}

/// Preserve group-layout order and stored counts so compact references still name the same slots.
fn launch_pipeline_layout_json(
    pipeline_layout: &crate::mir::MirKernelLaunchPipelineLayout,
) -> KernelLaunchPipelineLayoutJson {
    KernelLaunchPipelineLayoutJson {
        bind_group_layout_count: pipeline_layout.bind_group_layout_count,
        bind_group_layouts: pipeline_layout
            .bind_group_layouts
            .iter()
            .map(launch_pipeline_bind_group_layout_json)
            .collect(),
    }
}

/// Retain both dense plan position and sparse ABI group identity in a layout summary.
fn launch_pipeline_bind_group_layout_json(
    bind_group_layout: &crate::mir::MirKernelLaunchPipelineBindGroupLayout,
) -> KernelLaunchPipelineBindGroupLayoutJson {
    KernelLaunchPipelineBindGroupLayoutJson {
        bind_group_index: bind_group_layout.bind_group_index,
        group: bind_group_layout.group,
        layout_entry_count: bind_group_layout.layout_entry_count,
    }
}

/// Project correlated binding summaries without sorting, filtering, or recomputing their counts.
/// The MIR launch-plan producer owns consistency; independently rebuilding these arrays could
/// change indexes relative to the detailed binding/layout records.
fn launch_bind_group_json(
    group: &crate::mir::MirKernelLaunchBindGroup,
) -> KernelLaunchBindGroupJson {
    KernelLaunchBindGroupJson {
        bind_group_index: group.bind_group_index,
        group: group.group,
        resource_indexes: group.resource_indexes.clone(),
        resource_index_count: group.resource_index_count,
        resource_kinds: group
            .resource_kinds
            .iter()
            .map(|kind| kind.spelling())
            .collect(),
        resource_kind_count: group.resource_kind_count,
        resource_roles: resource_role_names(&group.resource_roles),
        resource_role_count: group.resource_role_count,
        shader_accesses: shader_access_names(&group.shader_accesses),
        shader_access_count: group.shader_access_count,
        buffer_binding_types: group
            .buffer_binding_types
            .iter()
            .map(|binding_type| binding_type.spelling())
            .collect(),
        buffer_binding_type_count: group.buffer_binding_type_count,
        buffer_byte_offsets: group.buffer_byte_offsets.clone(),
        buffer_byte_offset_count: group.buffer_byte_offset_count,
        buffer_byte_lens: group.buffer_byte_lens.clone(),
        buffer_byte_len_count: group.buffer_byte_len_count,
        binding_byte_lens: group.binding_byte_lens.clone(),
        binding_byte_len_count: group.binding_byte_len_count,
        min_binding_sizes: group.min_binding_sizes.clone(),
        min_binding_size_count: group.min_binding_size_count,
        has_dynamic_offsets: group.has_dynamic_offsets.clone(),
        dynamic_offset_flag_count: group.dynamic_offset_flag_count,
        offset_modes: group
            .offset_modes
            .iter()
            .map(|mode| mode.spelling())
            .collect(),
        offset_mode_entry_count: group.offset_mode_entry_count,
        offset_mode_flags: KernelLaunchOffsetModeFlagsJson {
            requires_dynamic_offsets: group.requires_dynamic_offsets,
            has_non_dynamic_offsets: group.has_non_dynamic_offsets,
            has_mixed_offset_modes: group.has_mixed_offset_modes,
        },
        offset_mode_count: group.offset_mode_count,
        has_only_non_dynamic_offsets: group.has_only_non_dynamic_offsets,
        has_only_dynamic_offsets: group.has_only_dynamic_offsets,
        non_dynamic_offset_count: group.non_dynamic_offset_count,
        non_dynamic_offset_resource_indexes: group.non_dynamic_offset_resource_indexes.clone(),
        non_dynamic_offset_resource_index_count: group.non_dynamic_offset_resource_index_count,
        non_dynamic_offset_binding_indexes: group.non_dynamic_offset_binding_indexes.clone(),
        non_dynamic_offset_binding_index_count: group.non_dynamic_offset_binding_index_count,
        non_dynamic_offset_layout_entry_indexes: group
            .non_dynamic_offset_layout_entry_indexes
            .clone(),
        non_dynamic_offset_layout_entry_index_count: group
            .non_dynamic_offset_layout_entry_index_count,
        dynamic_offset_count: group.dynamic_offset_count,
        dynamic_offset_resource_indexes: group.dynamic_offset_resource_indexes.clone(),
        dynamic_offset_resource_index_count: group.dynamic_offset_resource_index_count,
        dynamic_offset_binding_indexes: group.dynamic_offset_binding_indexes.clone(),
        dynamic_offset_binding_index_count: group.dynamic_offset_binding_index_count,
        dynamic_offset_layout_entry_indexes: group.dynamic_offset_layout_entry_indexes.clone(),
        dynamic_offset_layout_entry_index_count: group.dynamic_offset_layout_entry_index_count,
        binding_indexes: group.binding_indexes.clone(),
        binding_index_count: group.binding_index_count,
        layout_entry_indexes: group.layout_entry_indexes.clone(),
        layout_entry_index_count: group.layout_entry_index_count,
        source_locals: local_ids(&group.source_locals),
        source_local_count: group.source_local_count,
        source_names: group.source_names.clone(),
        source_name_count: group.source_name_count,
        binding_count: group.binding_count,
        layout_entry_count: group.layout_entry_count,
        layout_entries: launch_bind_group_layout_entries_json(&group.layout_entries),
        bindings: launch_bindings_json(&group.bindings),
    }
}

/// Render roles in existing binding order so they stay aligned with per-binding summaries.
fn resource_role_names(roles: &[crate::mir::MirKernelResourceRole]) -> Vec<&'static str> {
    roles.iter().map(|role| resource_role_name(*role)).collect()
}

/// Use canonical shader-access spellings rather than localized source access names.
fn shader_access_names(accesses: &[crate::mir::MirKernelShaderAccess]) -> Vec<&'static str> {
    accesses.iter().map(|access| access.spelling()).collect()
}

/// Expose function-local numeric IDs without treating them as global source identities.
fn local_ids(locals: &[crate::mir::MirLocalId]) -> Vec<u32> {
    locals.iter().map(|local| local.0).collect()
}

/// Keep layout entry order because other launch fields refer to compact entry positions.
fn launch_bind_group_layout_entries_json(
    entries: &[crate::mir::MirKernelLaunchBindGroupLayoutEntry],
) -> Vec<KernelLaunchBindGroupLayoutEntryJson> {
    entries
        .iter()
        .map(launch_bind_group_layout_entry_json)
        .collect()
}

/// Keep launch binding order rather than original reflection resource order.
fn launch_bindings_json(
    bindings: &[crate::mir::MirKernelLaunchBinding],
) -> Vec<KernelLaunchBindingJson> {
    bindings.iter().map(launch_binding_json).collect()
}

/// Project minimum layout constraints and correlation, without inventing source provenance.
fn launch_bind_group_layout_entry_json(
    entry: &crate::mir::MirKernelLaunchBindGroupLayoutEntry,
) -> KernelLaunchBindGroupLayoutEntryJson {
    KernelLaunchBindGroupLayoutEntryJson {
        layout_entry_index: entry.layout_entry_index,
        resource_index: entry.resource_index,
        binding: entry.binding,
        shader_visibility: entry.shader_visibility.spelling(),
        buffer_binding_type: entry.buffer_binding_type.spelling(),
        min_binding_size: entry.min_binding_size,
        has_dynamic_offset: entry.has_dynamic_offset,
        source_local: entry.source_local.map(|local| local.0),
        source_name: entry.source_name.clone(),
    }
}

/// Preserve source and shader access separately with the supplied byte-range constraints.
fn launch_binding_json(binding: &crate::mir::MirKernelLaunchBinding) -> KernelLaunchBindingJson {
    KernelLaunchBindingJson {
        binding_index: binding.binding_index,
        resource_index: binding.resource_index,
        binding: binding.binding,
        kind: binding.kind.spelling(),
        role: resource_role_name(binding.role),
        access: resource_access_name(binding.access),
        shader_access: binding.shader_access.spelling(),
        shader_visibility: binding.shader_visibility.spelling(),
        buffer_binding_type: binding.buffer_binding_type.spelling(),
        element_type: type_ref_json(binding.element_ty),
        element_layout: binding.element_layout.spelling(),
        element_byte_width: binding.element_byte_width,
        element_count: binding.element_count,
        buffer_byte_len: binding.buffer_byte_len,
        buffer_byte_offset: binding.buffer_byte_offset,
        binding_byte_len: binding.binding_byte_len,
        min_binding_size: binding.min_binding_size,
        has_dynamic_offset: binding.has_dynamic_offset,
        source_local: binding.source_local.map(|local| local.0),
        source_name: binding.source_name.clone(),
    }
}

/// Copy the adapter's descriptor/index/count snapshot; this does not create host GPU objects.
fn webgpu_launch_adapter_json(
    adapter: &crate::mir::MirWebGpuLaunchAdapter,
) -> WebGpuLaunchAdapterJson {
    WebGpuLaunchAdapterJson {
        pipeline_layout_descriptor: webgpu_pipeline_layout_descriptor_json(
            &adapter.pipeline_layout_descriptor,
        ),
        bind_group_layout_descriptor_count: adapter.bind_group_layout_descriptor_count,
        bind_group_layout_descriptor_indexes: adapter.bind_group_layout_descriptor_indexes.clone(),
        bind_group_layout_descriptor_index_count: adapter.bind_group_layout_descriptor_index_count,
        bind_group_layout_descriptors: webgpu_bind_group_layout_descriptors_json(
            &adapter.bind_group_layout_descriptors,
        ),
        bind_group_descriptor_count: adapter.bind_group_descriptor_count,
        bind_group_descriptor_indexes: adapter.bind_group_descriptor_indexes.clone(),
        bind_group_descriptor_index_count: adapter.bind_group_descriptor_index_count,
        bind_group_descriptors: webgpu_bind_group_descriptors_json(&adapter.bind_group_descriptors),
        vertex_buffer_layout_descriptor_count: adapter.vertex_buffer_layout_descriptor_count,
        vertex_buffer_layout_descriptor_indexes: adapter
            .vertex_buffer_layout_descriptor_indexes
            .clone(),
        vertex_buffer_layout_descriptor_index_count: adapter
            .vertex_buffer_layout_descriptor_index_count,
        vertex_buffer_layout_descriptors: webgpu_vertex_buffer_layout_descriptors_json(
            &adapter.vertex_buffer_layout_descriptors,
        ),
        dispatch_workgroup_dimension_count: adapter.dispatch_workgroup_dimension_count,
        dispatch_workgroups: webgpu_dispatch_workgroups_json(&adapter.dispatch_workgroups),
    }
}

/// Preserve compact layout references; field renames on the JSON carrier define emitted keys.
fn webgpu_pipeline_layout_descriptor_json(
    layout: &crate::mir::MirWebGpuPipelineLayoutDescriptor,
) -> WebGpuPipelineLayoutDescriptorJson {
    WebGpuPipelineLayoutDescriptorJson {
        count: layout.bind_group_layout_count,
        indexes: layout.bind_group_layout_indexes.clone(),
        index_count: layout.bind_group_layout_index_count,
    }
}

/// Retain adapter group order for pipeline-layout descriptor references.
fn webgpu_bind_group_layout_descriptors_json(
    groups: &[crate::mir::MirWebGpuBindGroupLayoutDescriptor],
) -> Vec<WebGpuBindGroupLayoutDescriptorJson> {
    groups
        .iter()
        .map(webgpu_bind_group_layout_descriptor_json)
        .collect()
}

/// Keep the group's ABI identity alongside compact entry references and detailed layout rows.
fn webgpu_bind_group_layout_descriptor_json(
    group: &crate::mir::MirWebGpuBindGroupLayoutDescriptor,
) -> WebGpuBindGroupLayoutDescriptorJson {
    WebGpuBindGroupLayoutDescriptorJson {
        bind_group_index: group.bind_group_index,
        group: group.group,
        layout_entry_indexes: group.layout_entry_indexes.clone(),
        layout_entry_index_count: group.layout_entry_index_count,
        entry_count: group.entry_count,
        entries: webgpu_bind_group_layout_entry_descriptors_json(&group.entries),
    }
}

/// Retain layout-entry order so index vectors and detailed entries still correlate.
fn webgpu_bind_group_layout_entry_descriptors_json(
    entries: &[crate::mir::MirWebGpuBindGroupLayoutEntryDescriptor],
) -> Vec<WebGpuBindGroupLayoutEntryDescriptorJson> {
    entries
        .iter()
        .map(webgpu_bind_group_layout_entry_descriptor_json)
        .collect()
}

/// Expose descriptor access/size constraints without validating a physical buffer allocation.
fn webgpu_bind_group_layout_entry_descriptor_json(
    entry: &crate::mir::MirWebGpuBindGroupLayoutEntryDescriptor,
) -> WebGpuBindGroupLayoutEntryDescriptorJson {
    WebGpuBindGroupLayoutEntryDescriptorJson {
        binding: entry.binding,
        binding_index: entry.binding_index,
        buffer_byte_len: entry.buffer_byte_len,
        buffer_byte_offset: entry.buffer_byte_offset,
        binding_byte_len: entry.binding_byte_len,
        visibility: entry.visibility.spelling(),
        buffer_type: entry.buffer_type.spelling(),
        has_dynamic_offset: entry.has_dynamic_offset,
        min_binding_size: entry.min_binding_size,
        resource_index: entry.resource_index,
        layout_entry_index: entry.layout_entry_index,
        source_local: entry.source_local.map(|local| local.0),
        source_name: entry.source_name.clone(),
    }
}

/// Project binding descriptors with their existing compact entry references and counts.
fn webgpu_bind_group_descriptor_json(
    group: &crate::mir::MirWebGpuBindGroupDescriptor,
) -> WebGpuBindGroupDescriptorJson {
    WebGpuBindGroupDescriptorJson {
        bind_group_index: group.bind_group_index,
        group: group.group,
        entry_indexes: group.entry_indexes.clone(),
        entry_index_count: group.entry_index_count,
        entry_count: group.entry_count,
        entries: webgpu_bind_group_entry_descriptors_json(&group.entries),
    }
}

/// Retain group order shared with the adapter's pipeline and layout descriptors.
fn webgpu_bind_group_descriptors_json(
    groups: &[crate::mir::MirWebGpuBindGroupDescriptor],
) -> Vec<WebGpuBindGroupDescriptorJson> {
    groups
        .iter()
        .map(webgpu_bind_group_descriptor_json)
        .collect()
}

/// Retain bound-entry order and the resource indexes assigned by the launch-plan producer.
fn webgpu_bind_group_entry_descriptors_json(
    entries: &[crate::mir::MirWebGpuBindGroupEntryDescriptor],
) -> Vec<WebGpuBindGroupEntryDescriptorJson> {
    entries
        .iter()
        .map(webgpu_bind_group_entry_descriptor_json)
        .collect()
}

/// Carry semantic cell facts and byte-range facts together without converting IDs to type names.
fn webgpu_bind_group_entry_descriptor_json(
    binding: &crate::mir::MirWebGpuBindGroupEntryDescriptor,
) -> WebGpuBindGroupEntryDescriptorJson {
    WebGpuBindGroupEntryDescriptorJson {
        binding: binding.binding,
        kind: binding.kind.spelling(),
        role: resource_role_name(binding.role),
        access: resource_access_name(binding.access),
        shader_access: binding.shader_access.spelling(),
        shader_visibility: binding.shader_visibility.spelling(),
        element_type: type_ref_json(binding.element_ty),
        element_layout: binding.element_layout.spelling(),
        element_byte_width: binding.element_byte_width,
        element_count: binding.element_count,
        resource_index: binding.resource_index,
        binding_index: binding.binding_index,
        buffer_type: binding.buffer_type.spelling(),
        buffer_byte_len: binding.buffer_byte_len,
        buffer_byte_offset: binding.buffer_byte_offset,
        binding_byte_len: binding.binding_byte_len,
        min_binding_size: binding.min_binding_size,
        has_dynamic_offset: binding.has_dynamic_offset,
        source_local: binding.source_local.map(|local| local.0),
        source_name: binding.source_name.clone(),
    }
}

/// Retain adapter buffer order so descriptor-index vectors remain meaningful.
fn webgpu_vertex_buffer_layout_descriptors_json(
    descriptors: &[crate::mir::MirWebGpuVertexBufferLayoutDescriptor],
) -> Vec<WebGpuVertexBufferLayoutDescriptorJson> {
    descriptors
        .iter()
        .map(webgpu_vertex_buffer_layout_descriptor_json)
        .collect()
}

/// Preserve byte stride, step mode, and attribute references for one vertex-buffer slot.
fn webgpu_vertex_buffer_layout_descriptor_json(
    descriptor: &crate::mir::MirWebGpuVertexBufferLayoutDescriptor,
) -> WebGpuVertexBufferLayoutDescriptorJson {
    WebGpuVertexBufferLayoutDescriptorJson {
        buffer_index: descriptor.buffer_index,
        array_stride: descriptor.array_stride,
        step_mode: descriptor.step_mode.spelling(),
        attribute_indexes: descriptor.attribute_indexes.clone(),
        attribute_index_count: descriptor.attribute_index_count,
        attribute_count: descriptor.attribute_count,
        attributes: webgpu_vertex_attribute_descriptors_json(&descriptor.attributes),
        source_name: descriptor.source_name.clone(),
    }
}

/// Retain attribute order as well as explicit shader locations; the two identities differ.
fn webgpu_vertex_attribute_descriptors_json(
    attributes: &[crate::mir::MirWebGpuVertexAttributeDescriptor],
) -> Vec<WebGpuVertexAttributeDescriptorJson> {
    attributes
        .iter()
        .map(webgpu_vertex_attribute_descriptor_json)
        .collect()
}

/// Pair a compact attribute index with its shader location and canonical format spelling.
fn webgpu_vertex_attribute_descriptor_json(
    attribute: &crate::mir::MirWebGpuVertexAttributeDescriptor,
) -> WebGpuVertexAttributeDescriptorJson {
    WebGpuVertexAttributeDescriptorJson {
        attribute_index: attribute.attribute_index,
        shader_location: attribute.shader_location,
        format: attribute.format.spelling(),
        offset: attribute.offset,
        source_name: attribute.source_name.clone(),
    }
}

/// Copy the already-derived native workgroup grid; dispatch coverage is not recomputed here.
fn webgpu_dispatch_workgroups_json(
    dispatch: &crate::mir::MirWebGpuDispatchWorkgroups,
) -> WebGpuDispatchWorkgroupsJson {
    WebGpuDispatchWorkgroupsJson {
        x: dispatch.x,
        y: dispatch.y,
        z: dispatch.z,
    }
}

/// Expose buffer ABI facts without resolving type IDs or expanding runtime-sized counts.
fn resource_reflection_json(
    resource: &crate::mir::MirKernelResourceReflection,
) -> KernelResourceReflectionJson {
    KernelResourceReflectionJson {
        group: resource.group,
        binding: resource.binding,
        kind: resource.kind.spelling(),
        role: resource_role_name(resource.role),
        access: resource_access_name(resource.access),
        element_type: type_ref_json(resource.element_ty),
        element_layout: resource.element_layout.spelling(),
        element_byte_width: resource.element_byte_width,
        element_count: resource.element_count,
        buffer_byte_len: resource.buffer_byte_len,
        source_local: resource.source_local.map(|local| local.0),
        source_name: resource.source_name.clone(),
    }
}

/// Preserve shader location and authored buffer byte layout in the selected vertex-input view.
fn vertex_input_reflection_json(
    input: &crate::mir::MirVertexInputReflection,
) -> VertexInputReflectionJson {
    VertexInputReflectionJson {
        source_name: input.source_name.clone(),
        location: input.location,
        format: input.format.spelling(),
        step_mode: input.step_mode.spelling(),
        offset_bytes: input.offset_bytes,
        stride_bytes: input.stride_bytes,
    }
}

/// Keep builtin parameter provenance separate from resource bindings and body-called builtins.
fn builtin_input_reflection_json(
    input: &crate::mir::MirKernelBuiltinInputReflection,
) -> KernelBuiltinInputReflectionJson {
    KernelBuiltinInputReflectionJson {
        source_local: input.source_local.0,
        source_name: input.source_name.clone(),
        builtin: input.builtin.spelling(),
        axis: input.axis.spelling(),
        ty: type_ref_json(input.ty),
        layout: input.layout.spelling(),
    }
}

/// Expose both identity domains without requiring the originating arenas for serialization.
fn type_ref_json(ty: crate::mir::MirType) -> TypeRefJson {
    TypeRefJson {
        semantic: ty.semantic_id().0,
        layout: ty.layout_id().map(|layout| layout.0),
    }
}

/// Project selected pipeline facts, stage resource lists, and optional depth/stencil state.
/// The producer owns interface/count consistency; this projection is not a graphics validator.
fn pipeline_reflection_json(
    pipeline: &crate::mir::MirGraphicsPipelineReflection,
) -> GraphicsPipelineReflectionJson {
    GraphicsPipelineReflectionJson {
        color_target_formats: pipeline
            .color_target_formats
            .iter()
            .map(|format| format.spelling())
            .collect(),
        primitive_topology: pipeline.primitive_topology.spelling(),
        vertex_count: pipeline.vertex_count,
        vertex_input_count: pipeline.vertex_input_count,
        varying_count: pipeline.varying_count,
        vertex_resources: pipeline
            .vertex_resources
            .iter()
            .map(resource_reflection_json)
            .collect(),
        vertex_resource_count: pipeline.vertex_resource_count,
        fragment_resources: pipeline
            .fragment_resources
            .iter()
            .map(resource_reflection_json)
            .collect(),
        fragment_resource_count: pipeline.fragment_resource_count,
        depth_stencil: pipeline
            .depth_stencil
            .as_ref()
            .map(|ds| DepthStencilStateJson {
                depth_write_enabled: ds.depth_write_enabled,
                depth_compare: ds.depth_compare.spelling(),
                stencil_read_mask: ds.stencil_read_mask,
                stencil_write_mask: ds.stencil_write_mask,
                stencil_front: StencilFaceStateJson {
                    compare: ds.stencil_front.compare.spelling(),
                    fail_op: ds.stencil_front.fail_op.spelling(),
                    depth_fail_op: ds.stencil_front.depth_fail_op.spelling(),
                    pass_op: ds.stencil_front.pass_op.spelling(),
                },
                stencil_back: StencilFaceStateJson {
                    compare: ds.stencil_back.compare.spelling(),
                    fail_op: ds.stencil_back.fail_op.spelling(),
                    depth_fail_op: ds.stencil_back.depth_fail_op.spelling(),
                    pass_op: ds.stencil_back.pass_op.spelling(),
                },
            }),
    }
}

/// Fixed JSON role vocabulary, deliberately independent of localized source spellings.
fn resource_role_name(role: crate::mir::MirKernelResourceRole) -> &'static str {
    match role {
        crate::mir::MirKernelResourceRole::Input => "input",
        crate::mir::MirKernelResourceRole::Output => "output",
    }
}

/// Fixed JSON source-access vocabulary; keep `read-write` distinct from shader-access derivation.
fn resource_access_name(access: crate::mir::MirKernelResourceAccess) -> &'static str {
    match access {
        crate::mir::MirKernelResourceAccess::Read => "read",
        crate::mir::MirKernelResourceAccess::Write => "write",
        crate::mir::MirKernelResourceAccess::ReadWrite => "read-write",
    }
}
