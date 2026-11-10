//! Construct kernel reflection and host launch descriptions from MIR ABI facts.
//!
//! Signature synthesis lives in `abi/signature.rs`; resource layout conversion lives in
//! `abi/resource.rs`. This module combines those facts with entry names, stage interfaces, and
//! optional function-body information. Callers must keep function IDs, types, layouts, and interned
//! throw text in the same program/context. Constructors do not validate the MIR body or check that
//! a supplied function matches a signature. Entry names are stored verbatim; target spelling and
//! uniqueness are caller obligations.
//!
//! Compute reflection starts with signature-default geometry and generic fault messages. The
//! body-aware constructor enriches fault slots before applying collection-family launch geometry;
//! hosts must not interpret matmul tile coverage as an invocation count. Graphics constructors
//! instead accept resolved interfaces and use all-one compute geometry only as a placeholder.
//! Provenance distinguishes MIR-backed entries from source-only declarations whose legacy MIR
//! function field is a sentinel; neither identity nor type arenas are owned by a launch plan.
//!
//! Fallible constructors return `MirAbiError` for the layout, size, workgroup, or interface checks
//! they perform. Fault-site enrichment instead leaves existing metadata unchanged on a count
//! mismatch. Launch-plan construction trusts reflected resources and orders them without checking
//! binding uniqueness. These operations allocate metadata, but do not emit diagnostics, access
//! files, or launch work. Invalid arena IDs can panic and are caller errors. `abi/launch.rs` adapts
//! the resulting plan to host API descriptors; device emission and execution belong to consumers.

use crate::{MirFunction, MirFunctionId, MirValidationContext};
use radix_hir::DefId;
use std::collections::BTreeMap;

use super::{
    ERR_GRAPHICS_PIPELINE_REQUIRES_COLOR_TARGETS, ERR_GRAPHICS_PIPELINE_REQUIRES_FRAGMENT,
    ERR_GRAPHICS_PIPELINE_REQUIRES_VERTEX, ERR_GRAPHICS_PIPELINE_REQUIRES_VERTEX_INPUTS,
    ERR_GRAPHICS_PIPELINE_VARYING_MISMATCH, INDEX_FAULT_TEXT, MirAbiError, MirColorTargetFormat,
    MirFaultKind, MirFaultSite, MirFragmentOutputReflection, MirGraphicsPipelineReflection,
    MirKernelBuiltin, MirKernelDispatchSize, MirKernelLaunchBindGroup, MirKernelLaunchBinding,
    MirKernelLaunchPlan, MirKernelOffsetMode, MirKernelProvenance, MirKernelReflection,
    MirKernelResourceKind, MirKernelResourceReflection, MirKernelShaderStage, MirKernelSignature,
    MirKernelWorkgroupCount, MirPrimitiveTopology, MirVaryingReflection, MirVertexInputReflection,
    MirWorkgroupSize, buffer_binding_type_for_shader_access, collection_op_workgroup_count,
    combined_builtin_dependencies, layout_entry_for_launch_binding,
    pipeline_layout_for_launch_bind_groups, reflect_kernel_builtin_input, reflect_kernel_resource,
    shader_access_for_resource, validate_fragment_output_locations, validate_varying_consistency,
    validate_varying_locations, validate_vertex_input_locations, workgroup_count_for_dispatch,
};

impl MirKernelReflection {
    /// Reflect a compute signature using its default workgroup and caller-supplied entry name.
    ///
    /// Resources retain `signature.resources()` order: inputs, outputs, then accumulation buffers,
    /// with an aliased primary input/output emitted once by that iterator. This is not binding
    /// order. Types and layouts must belong to `validation`; builtin inputs must have scalar
    /// layouts. The result owns its names and resource metadata, starts with no graphics interface
    /// or partition bindings, and has MIR provenance from `signature.function`. Fault slots
    /// initially all describe fatal index errors; absence of a fault record yields an empty list.
    ///
    /// Workgroup counts use componentwise ceiling division even for collection operations.
    /// [`Self::for_device_unit`] uses a function body and effective launch workgroup to refine
    /// fault sites and collection-operation geometry. Resource shapes and stage-I/O roles are not
    /// inferred here; they begin as `None` and `Other`, respectively. Runtime-shaped resources
    /// preserve `RUNTIME_SHAPED_ELEMENT_COUNT` and report zero bytes as no static minimum, not as
    /// an actual buffer size. Reflection owns no copy of the type/layout arenas.
    ///
    /// # Errors
    ///
    /// Returns [`MirAbiError`] for missing or unsupported resource layouts, invalid builtin
    /// layouts, byte-size overflow, or a zero signature workgroup component. This is not full MIR
    /// or signature validation; no partial reflection is returned on error.
    ///
    /// # Panics
    ///
    /// Record elements inherit the arena-ID and packing-arithmetic preconditions of
    /// [`crate::struct_layout::resolve_struct_layout`]. Missing layout-table rows instead return
    /// errors.
    pub fn from_signature(
        entry_name: impl Into<String>,
        signature: &MirKernelSignature,
        validation: &MirValidationContext<'_>,
    ) -> Result<Self, MirAbiError> {
        Ok(Self {
            function: signature.function,
            provenance: MirKernelProvenance::MirFunction(signature.function),
            entry_name: entry_name.into(),
            shader_stage: MirKernelShaderStage::Compute,
            resources: signature
                .resources()
                .map(|resource| reflect_kernel_resource(resource, validation))
                .collect::<Result<_, _>>()?,
            bound_resources: Vec::new(),
            vertex_inputs: Vec::new(),
            varyings: Vec::new(),
            fragment_outputs: Vec::new(),
            builtin_inputs: signature
                .builtin_inputs
                .iter()
                .map(|input| reflect_kernel_builtin_input(input, validation))
                .collect::<Result<_, _>>()?,
            called_builtins: signature.called_builtins.clone(),
            workgroup: signature.workgroup,
            dispatch_size: signature.dispatch_size,
            workgroup_count: workgroup_count_for_dispatch(
                signature.dispatch_size,
                signature.workgroup,
            )?,
            fault_sites: fault_sites_for_signature(signature),
            lane_range_binding: None,
            slab_origin_bindings: Vec::new(),
        })
    }

    /// Enrich existing fault slots with constant throw messages, checked run-time site messages
    /// and kinds, and the decimal fault message.
    ///
    /// Call after [`Self::from_signature`] with the same function and context used for the
    /// signature. Recounts tensor and vector indexes, grid-reduction helper tensors and grouped-key
    /// axes, constant throws, and an optional `d64` arithmetic slot. Grouped scan axes are not
    /// included in this recount. Throw slots follow the counted fatal prefix and become
    /// recoverable; leading slots keep their classification and text. Constant throws are applied
    /// in block order. The final decimal slot keeps its kind and receives `D64_FAULT_TEXT`.
    ///
    /// An empty slot list or a total-count mismatch leaves `self` unchanged without an error.
    /// Unrecognized throw sites count as no throws. Without an interner, recognized throws receive
    /// empty text; with one, their symbols must belong to it. Slot IDs are never renumbered.
    /// This is positional enrichment, not a body/signature identity check: matching counts alone
    /// do not establish that the supplied function is the one that allocated these slots.
    ///
    /// # Panics
    ///
    /// Panics if an inspected type/index ID or resolved throw symbol is out of range in the
    /// supplied arenas. Use the function's own context and terminating type aliases.
    pub fn apply_fault_sites(
        &mut self,
        function: &MirFunction,
        validation: &crate::MirValidationContext<'_>,
    ) {
        if self.fault_sites.is_empty() {
            return;
        }
        let indexes = super::unproven_indexes(function, validation).len()
            + super::unproven_vector_indexes(function, validation).len()
            + super::grid_reduce_helper_tensors(function, validation).len()
            + super::grid_reduce_node(function)
                .and_then(|(thread, _)| thread.group.as_ref())
                .map_or(0, |group| group.keys.len());
        let throws = super::throw_sites(function, &validation.types).unwrap_or_default();
        let checked = super::checked_sites(function, &validation.types);
        let d64 = usize::from(super::d64_fault_site(function, validation));
        // Do not relabel slots unless the body agrees with the signature's record allocation.
        // A mismatch cannot identify the throw suffix safely; keep the existing descriptions
        // rather than attach a recoverable message to an unrelated fatal slot.
        if indexes + throws.len() + checked.len() + d64 != self.fault_sites.len() {
            return;
        }
        let interner = validation.interner.as_interner();
        for (site, throw) in self.fault_sites[indexes..].iter_mut().zip(&throws) {
            site.kind = MirFaultKind::Recoverable;
            site.text = interner.map_or_else(String::new, |interner| {
                interner.resolve(throw.text).to_owned()
            });
        }
        let first_checked = indexes + throws.len();
        for (site, check) in self.fault_sites[first_checked..].iter_mut().zip(&checked) {
            site.kind = check.fault_kind();
            site.text = super::checked_site_text(function, *check, &validation.types, interner);
        }
        if d64 == 1
            && let Some(site) = self.fault_sites.last_mut()
        {
            super::D64_FAULT_TEXT.clone_into(&mut site.text);
        }
    }

    /// Replace the workgroup and derive collection-operation-aware workgroup counts.
    ///
    /// [`Self::from_signature`] divides dispatch coverage by the signature's default workgroup.
    /// Before producing a launch plan, supply the effective workgroup used by emission and the
    /// matching function body so [`collection_op_workgroup_count`] can apply the correct units:
    ///
    /// - Dense, quantized, or grouped matmul statements select tile-grid semantics: one workgroup
    ///   per output tile, so `workgroup_count` is `dispatch_size` verbatim. Dividing a two-by-two
    ///   tile grid by an eight-by-eight workgroup would reduce four required groups to one.
    /// - All other bodies, including reduction and elementwise kernels, use componentwise
    ///   `ceil(dispatch_size / effective)` because their dispatch stores invocation coverage.
    ///
    /// Classification examines stored statements, not callee bodies or stage identity. The caller
    /// must supply coverage in the convention selected by that body; this method neither derives
    /// tile dimensions nor checks that the function matches this reflection.
    ///
    /// The stored `dispatch_size` is unchanged. Zero workgroup components are stored as supplied
    /// but treated as one for division; this infallible method does not validate launch legality.
    /// Repeating it with the same function and workgroup is idempotent. Already-produced launch
    /// plans and adapters are owned snapshots and must be rebuilt to observe this change.
    pub fn apply_effective_workgroup(
        &mut self,
        function: &MirFunction,
        effective: MirWorkgroupSize,
    ) {
        self.workgroup = effective;
        self.workgroup_count =
            collection_op_workgroup_count(function, self.dispatch_size, effective);
    }

    /// Build compute reflection with function-derived faults and effective launch geometry.
    ///
    /// Calls [`Self::from_signature`], [`Self::apply_fault_sites`], then
    /// [`Self::apply_effective_workgroup`]. Supply the emission signature, matching function and
    /// validation context, logical host entry name, and workgroup chosen for the device launch.
    /// Identity agreement is a caller obligation, not checked here.
    ///
    /// The initial signature workgroup must be nonzero even if `effective_workgroup` replaces it.
    /// Fault-count mismatches retain the signature's default fault descriptions as documented by
    /// `apply_fault_sites`; this constructor does not turn them into errors.
    ///
    /// # Errors
    ///
    /// Propagates resource-layout, builtin-layout, byte-size, and workgroup errors from
    /// [`Self::from_signature`]. No later stage adds an error result or validates target limits.
    ///
    /// # Panics
    ///
    /// Inherits the arena and layout preconditions of [`Self::from_signature`] and
    /// [`Self::apply_fault_sites`].
    pub fn for_device_unit(
        entry_name: impl Into<String>,
        function: &MirFunction,
        signature: &MirKernelSignature,
        validation: &MirValidationContext<'_>,
        effective_workgroup: MirWorkgroupSize,
    ) -> Result<Self, MirAbiError> {
        let mut reflection = Self::from_signature(entry_name, signature, validation)?;
        reflection.apply_fault_sites(function, validation);
        reflection.apply_effective_workgroup(function, effective_workgroup);
        Ok(reflection)
    }

    /// Build vertex-stage reflection from already resolved inputs and resources.
    ///
    /// `function` is the entry's MIR identity; `entry_name` is its host-visible name. Input and
    /// resource order is preserved. Empty inputs are accepted here, although
    /// [`Self::graphics_pipeline_reflection`] refuses them. Resources and vertex buffer layouts
    /// are not validated. Varyings, builtins, faults, and other interfaces start empty, and compute
    /// geometry fields are all ones as neutral placeholders, not a draw size. This constructor
    /// does not look up `function` or establish that its body is a vertex entry. Producers with
    /// resolved vertex outputs must attach them to `varyings` separately.
    ///
    /// # Errors
    ///
    /// Returns [`MirAbiError`] if vertex input locations repeat.
    pub fn vertex_entry(
        function: MirFunctionId,
        entry_name: impl Into<String>,
        vertex_inputs: Vec<MirVertexInputReflection>,
        resources: Vec<MirKernelResourceReflection>,
    ) -> Result<Self, MirAbiError> {
        validate_vertex_input_locations(&vertex_inputs)?;
        Ok(Self {
            function,
            provenance: MirKernelProvenance::MirFunction(function),
            entry_name: entry_name.into(),
            shader_stage: MirKernelShaderStage::Vertex,
            resources,
            fault_sites: Vec::new(),
            lane_range_binding: None,
            slab_origin_bindings: Vec::new(),
            bound_resources: Vec::new(),
            vertex_inputs,
            varyings: Vec::new(),
            fragment_outputs: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        })
    }

    /// Build MIR-backed fragment reflection from resolved interfaces and resources.
    ///
    /// `varyings` describe fragment inputs from the vertex stage; `fragment_outputs` describe
    /// render-target outputs. Each list retains caller order and may be empty. Resources are
    /// carried unchanged, without binding or type validation. Cross-stage compatibility is checked
    /// separately by [`Self::graphics_pipeline_reflection`]. Other interfaces start empty; compute
    /// geometry fields are neutral all-one placeholders. `function` is stored with MIR provenance
    /// without a program lookup; callers must already have established the entry's stage and
    /// identity.
    ///
    /// # Errors
    ///
    /// Returns [`MirAbiError`] for duplicate varying locations or duplicate fragment output
    /// locations. The two location namespaces are checked independently.
    pub fn fragment_entry(
        function: MirFunctionId,
        entry_name: impl Into<String>,
        varyings: Vec<MirVaryingReflection>,
        fragment_outputs: Vec<MirFragmentOutputReflection>,
        resources: Vec<MirKernelResourceReflection>,
    ) -> Result<Self, MirAbiError> {
        validate_varying_locations(&varyings)?;
        validate_fragment_output_locations(&fragment_outputs)?;
        Ok(Self {
            function,
            provenance: MirKernelProvenance::MirFunction(function),
            entry_name: entry_name.into(),
            shader_stage: MirKernelShaderStage::Fragment,
            resources,
            fault_sites: Vec::new(),
            lane_range_binding: None,
            slab_origin_bindings: Vec::new(),
            bound_resources: Vec::new(),
            vertex_inputs: Vec::new(),
            varyings,
            fragment_outputs,
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        })
    }

    /// Build fragment reflection for a source declaration without a corresponding MIR entry.
    ///
    /// The caller supplies resolved interfaces and resources; this method does not inspect a
    /// source annotation or function body. `source_def` belongs to the caller's source definition
    /// namespace. Its provenance is authoritative: the legacy `function` field is set to zero as
    /// a placeholder and must not be interpreted as a MIR function reference.
    ///
    /// List ordering, empty interfaces, resource trust, and all-one geometry follow
    /// [`Self::fragment_entry`]. Use the provenance accessors rather than the raw `function` field
    /// to distinguish source-only entries.
    ///
    /// # Errors
    ///
    /// Returns [`MirAbiError`] for duplicate varying locations or duplicate output locations.
    pub fn source_fragment_entry(
        source_def: DefId,
        entry_name: impl Into<String>,
        varyings: Vec<MirVaryingReflection>,
        fragment_outputs: Vec<MirFragmentOutputReflection>,
        resources: Vec<MirKernelResourceReflection>,
    ) -> Result<Self, MirAbiError> {
        validate_varying_locations(&varyings)?;
        validate_fragment_output_locations(&fragment_outputs)?;
        Ok(Self {
            function: MirFunctionId(0),
            provenance: MirKernelProvenance::SourceFunction(source_def),
            entry_name: entry_name.into(),
            shader_stage: MirKernelShaderStage::Fragment,
            resources,
            fault_sites: Vec::new(),
            lane_range_binding: None,
            slab_origin_bindings: Vec::new(),
            bound_resources: Vec::new(),
            vertex_inputs: Vec::new(),
            varyings,
            fragment_outputs,
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        })
    }

    /// Return the MIR function identity, or `None` for a source-only declaration.
    ///
    /// Consults provenance rather than the legacy `function` field, which can be a placeholder.
    /// A returned ID still belongs to the originating program; no function lookup is performed.
    #[must_use]
    pub fn mir_function_provenance(&self) -> Option<MirFunctionId> {
        match self.provenance {
            MirKernelProvenance::MirFunction(function) => Some(function),
            MirKernelProvenance::SourceFunction(_) => None,
        }
    }

    /// Return the source definition identity for a source-only entry, otherwise `None`.
    ///
    /// A MIR-backed entry does not expose its original source identity through this accessor.
    /// A returned ID belongs to the source definition namespace carried by provenance, not a MIR
    /// program, and is not resolved here.
    #[must_use]
    pub fn source_function_provenance(&self) -> Option<DefId> {
        match self.provenance {
            MirKernelProvenance::SourceFunction(def_id) => Some(def_id),
            MirKernelProvenance::MirFunction(_) => None,
        }
    }

    /// Combine a vertex/fragment pair into owned host render-pipeline metadata.
    ///
    /// The caller must supply stage interfaces with unique locations, including any vertex
    /// varyings attached after construction. [`validate_varying_consistency`] compares location,
    /// format, and interpolation, not roles or names. The result owns cloned resource lists and
    /// color formats plus interface counts; retain the original stages for actual interface
    /// records, entry names, and provenance. No native pipeline or resource handle is created.
    ///
    /// `color_target_formats` copies `color_targets` in order, permitting multiple render targets
    /// with no single-target default. This method does not match fragment output locations/formats
    /// to those targets, reconcile resources between stages, or require a positive `vertex_count`.
    ///
    /// | Field | Default | Builder |
    /// |---|---|---|
    /// | `primitive_topology` | `TriangleList` | `with_topology` |
    /// | `depth_stencil` | `None` | `with_depth_stencil` + `with_stencil` |
    ///
    /// # Errors
    ///
    /// Returns [`MirAbiError`] for wrong stages, missing vertex inputs, missing color targets, or
    /// incompatible varyings. Varying failures carry the pipeline-mismatch issue and the inner
    /// validation message as detail.
    pub fn graphics_pipeline_reflection(
        vertex: &MirKernelReflection,
        fragment: &MirKernelReflection,
        vertex_count: u32,
        color_targets: &[MirColorTargetFormat],
    ) -> Result<MirGraphicsPipelineReflection, MirAbiError> {
        if vertex.shader_stage != MirKernelShaderStage::Vertex {
            return Err(MirAbiError::new(ERR_GRAPHICS_PIPELINE_REQUIRES_VERTEX));
        }
        if fragment.shader_stage != MirKernelShaderStage::Fragment {
            return Err(MirAbiError::new(ERR_GRAPHICS_PIPELINE_REQUIRES_FRAGMENT));
        }
        if vertex.vertex_inputs.is_empty() {
            return Err(MirAbiError::new(
                ERR_GRAPHICS_PIPELINE_REQUIRES_VERTEX_INPUTS,
            ));
        }
        if color_targets.is_empty() {
            return Err(MirAbiError::new(
                ERR_GRAPHICS_PIPELINE_REQUIRES_COLOR_TARGETS,
            ));
        }
        if let Err(inner) = validate_varying_consistency(vertex, fragment) {
            return Err(MirAbiError::with_detail(
                ERR_GRAPHICS_PIPELINE_VARYING_MISMATCH,
                "mir_graphics_pipeline_varying_mismatch",
                inner.message,
            ));
        }
        Ok(MirGraphicsPipelineReflection {
            color_target_formats: color_targets.to_vec(),
            primitive_topology: MirPrimitiveTopology::TriangleList,
            vertex_count,
            vertex_input_count: vertex.vertex_inputs.len(),
            varying_count: vertex.varyings.len(),
            vertex_resources: vertex.resources.clone(),
            vertex_resource_count: vertex.resources.len(),
            fragment_resources: fragment.resources.clone(),
            fragment_resource_count: fragment.resources.len(),
            depth_stencil: None,
        })
    }

    /// Derive an owned, deterministically ordered host binding plan without launching work.
    ///
    /// Uses only `resources` for buffer bindings: groups sort by declared group number and bindings
    /// sort by declared binding number within each group. Dense group/binding indexes address plan
    /// vectors; `resource_index` still addresses the original reflection list. Duplicate slots are
    /// not rejected, so callers must supply a coherent resource list.
    ///
    /// Bindings cover the whole reflected buffer from byte offset zero, with no dynamic offsets.
    /// Reflected byte length also becomes the binding length and minimum size; zero therefore
    /// preserves the runtime-shaped resource's lack of a static minimum. The host must supply
    /// concrete argument sizes rather than bind zero-byte ranges for those resources. Shader
    /// access widens write-only resources to read/write storage because the binding vocabulary has
    /// no write-only case. Each binding is visible only to this reflection's stage.
    ///
    /// Empty resources produce no bind groups. Vertex inputs, builtins, entry name, and geometry
    /// are copied; required builtins merge explicit inputs and body calls. `bound_resources`, fault
    /// descriptions, lane-range bindings, and slab origins are not added as bindings by this
    /// method. A fault-record resource already present in `resources` is still included as an
    /// ordinary binding; only its per-site descriptions are omitted. Host consumers needing those
    /// facts must retain the reflection separately.
    ///
    /// The plan is a snapshot: later reflection edits do not update it. In particular, apply any
    /// effective-workgroup correction before calling this method; it does not recalculate geometry
    /// or resolve types, runtime extents, or device limits.
    #[must_use]
    pub fn launch_plan(&self) -> MirKernelLaunchPlan {
        // Declared slots may be sparse; keep their ABI numbers separate from dense plan indexes.
        let mut bind_groups = BTreeMap::<u32, Vec<MirKernelLaunchBinding>>::new();
        for (resource_index, resource) in self.resources.iter().enumerate() {
            let shader_access = shader_access_for_resource(resource.access);
            bind_groups
                .entry(resource.group)
                .or_default()
                .push(MirKernelLaunchBinding {
                    binding_index: 0,
                    resource_index,
                    binding: resource.binding,
                    kind: resource.kind,
                    role: resource.role,
                    access: resource.access,
                    shader_access,
                    shader_visibility: self.shader_stage,
                    buffer_binding_type: buffer_binding_type_for_shader_access(shader_access),
                    element_ty: resource.element_ty,
                    element_layout: resource.element_layout,
                    element_byte_width: resource.element_byte_width,
                    element_count: resource.element_count,
                    buffer_byte_len: resource.buffer_byte_len,
                    buffer_byte_offset: 0,
                    binding_byte_len: resource.buffer_byte_len,
                    min_binding_size: resource.buffer_byte_len,
                    has_dynamic_offset: false,
                    source_local: resource.source_local,
                    source_name: resource.source_name.clone(),
                });
        }
        let bind_groups = bind_groups
            .into_iter()
            .enumerate()
            .map(|(bind_group_index, (group, mut bindings))| {
                bindings.sort_by_key(|binding| binding.binding);
                for (binding_index, binding) in bindings.iter_mut().enumerate() {
                    binding.binding_index = binding_index;
                }
                // Parallel summaries follow binding order, not reflection order. Derive them from
                // the sorted rows so their counts and layout entries describe the same snapshot.
                let resource_indexes = bindings
                    .iter()
                    .map(|binding| binding.resource_index)
                    .collect::<Vec<_>>();
                let resource_index_count = resource_indexes.len();
                let resource_kinds = bindings
                    .iter()
                    .map(|binding| binding.kind)
                    .collect::<Vec<_>>();
                let resource_kind_count = resource_kinds.len();
                let resource_roles = bindings
                    .iter()
                    .map(|binding| binding.role)
                    .collect::<Vec<_>>();
                let resource_role_count = resource_roles.len();
                let shader_accesses = bindings
                    .iter()
                    .map(|binding| binding.shader_access)
                    .collect::<Vec<_>>();
                let shader_access_count = shader_accesses.len();
                let buffer_binding_types = bindings
                    .iter()
                    .map(|binding| binding.buffer_binding_type)
                    .collect::<Vec<_>>();
                let buffer_binding_type_count = buffer_binding_types.len();
                let buffer_byte_offsets = bindings
                    .iter()
                    .map(|binding| binding.buffer_byte_offset)
                    .collect::<Vec<_>>();
                let buffer_byte_offset_count = buffer_byte_offsets.len();
                let buffer_byte_lens = bindings
                    .iter()
                    .map(|binding| binding.buffer_byte_len)
                    .collect::<Vec<_>>();
                let buffer_byte_len_count = buffer_byte_lens.len();
                let binding_byte_lens = bindings
                    .iter()
                    .map(|binding| binding.binding_byte_len)
                    .collect::<Vec<_>>();
                let binding_byte_len_count = binding_byte_lens.len();
                let min_binding_sizes = bindings
                    .iter()
                    .map(|binding| binding.min_binding_size)
                    .collect::<Vec<_>>();
                let min_binding_size_count = min_binding_sizes.len();
                let has_dynamic_offsets = bindings
                    .iter()
                    .map(|binding| binding.has_dynamic_offset)
                    .collect::<Vec<_>>();
                let dynamic_offset_flag_count = has_dynamic_offsets.len();
                let offset_modes = has_dynamic_offsets
                    .iter()
                    .map(|has_offset| {
                        if *has_offset {
                            MirKernelOffsetMode::Dynamic
                        } else {
                            MirKernelOffsetMode::Fixed
                        }
                    })
                    .collect::<Vec<_>>();
                let offset_mode_entry_count = offset_modes.len();
                let dynamic_offset_count = has_dynamic_offsets
                    .iter()
                    .filter(|has_offset| **has_offset)
                    .count();
                let requires_dynamic_offsets = dynamic_offset_count > 0;
                let non_dynamic_offset_count = has_dynamic_offsets.len() - dynamic_offset_count;
                let has_non_dynamic_offsets = non_dynamic_offset_count > 0;
                let has_mixed_offset_modes = requires_dynamic_offsets && has_non_dynamic_offsets;
                let offset_mode_count =
                    usize::from(requires_dynamic_offsets) + usize::from(has_non_dynamic_offsets);
                let has_only_non_dynamic_offsets =
                    has_non_dynamic_offsets && !requires_dynamic_offsets;
                let has_only_dynamic_offsets = requires_dynamic_offsets && !has_non_dynamic_offsets;
                let non_dynamic_offset_resource_indexes = bindings
                    .iter()
                    .filter(|binding| !binding.has_dynamic_offset)
                    .map(|binding| binding.resource_index)
                    .collect::<Vec<_>>();
                let non_dynamic_offset_resource_index_count =
                    non_dynamic_offset_resource_indexes.len();
                let non_dynamic_offset_binding_indexes = bindings
                    .iter()
                    .filter(|binding| !binding.has_dynamic_offset)
                    .map(|binding| binding.binding)
                    .collect::<Vec<_>>();
                let non_dynamic_offset_binding_index_count =
                    non_dynamic_offset_binding_indexes.len();
                let dynamic_offset_resource_indexes = bindings
                    .iter()
                    .filter(|binding| binding.has_dynamic_offset)
                    .map(|binding| binding.resource_index)
                    .collect::<Vec<_>>();
                let dynamic_offset_resource_index_count = dynamic_offset_resource_indexes.len();
                let dynamic_offset_binding_indexes = bindings
                    .iter()
                    .filter(|binding| binding.has_dynamic_offset)
                    .map(|binding| binding.binding)
                    .collect::<Vec<_>>();
                let dynamic_offset_binding_index_count = dynamic_offset_binding_indexes.len();
                let binding_indexes = bindings
                    .iter()
                    .map(|binding| binding.binding)
                    .collect::<Vec<_>>();
                let binding_index_count = binding_indexes.len();
                let layout_entries = bindings
                    .iter()
                    .enumerate()
                    .map(|(layout_entry_index, binding)| {
                        layout_entry_for_launch_binding(layout_entry_index, binding)
                    })
                    .collect::<Vec<_>>();
                let non_dynamic_offset_layout_entry_indexes = layout_entries
                    .iter()
                    .filter(|entry| !entry.has_dynamic_offset)
                    .map(|entry| entry.layout_entry_index)
                    .collect::<Vec<_>>();
                let non_dynamic_offset_layout_entry_index_count =
                    non_dynamic_offset_layout_entry_indexes.len();
                let dynamic_offset_layout_entry_indexes = layout_entries
                    .iter()
                    .filter(|entry| entry.has_dynamic_offset)
                    .map(|entry| entry.layout_entry_index)
                    .collect::<Vec<_>>();
                let dynamic_offset_layout_entry_index_count =
                    dynamic_offset_layout_entry_indexes.len();
                let layout_entry_indexes = layout_entries
                    .iter()
                    .map(|entry| entry.layout_entry_index)
                    .collect::<Vec<_>>();
                let layout_entry_index_count = layout_entry_indexes.len();
                // Names and local IDs are optional provenance, so these filtered lists need not
                // be positional peers of the full binding list or even of each other.
                let source_locals = bindings
                    .iter()
                    .filter_map(|binding| binding.source_local)
                    .collect::<Vec<_>>();
                let source_local_count = source_locals.len();
                let source_names = bindings
                    .iter()
                    .filter_map(|binding| binding.source_name.clone())
                    .collect::<Vec<_>>();
                let source_name_count = source_names.len();
                MirKernelLaunchBindGroup {
                    bind_group_index,
                    group,
                    resource_indexes,
                    resource_index_count,
                    resource_kinds,
                    resource_kind_count,
                    resource_roles,
                    resource_role_count,
                    shader_accesses,
                    shader_access_count,
                    buffer_binding_types,
                    buffer_binding_type_count,
                    buffer_byte_offsets,
                    buffer_byte_offset_count,
                    buffer_byte_lens,
                    buffer_byte_len_count,
                    binding_byte_lens,
                    binding_byte_len_count,
                    min_binding_sizes,
                    min_binding_size_count,
                    has_dynamic_offsets,
                    dynamic_offset_flag_count,
                    offset_modes,
                    offset_mode_entry_count,
                    requires_dynamic_offsets,
                    has_non_dynamic_offsets,
                    has_mixed_offset_modes,
                    offset_mode_count,
                    has_only_non_dynamic_offsets,
                    has_only_dynamic_offsets,
                    non_dynamic_offset_count,
                    non_dynamic_offset_resource_indexes,
                    non_dynamic_offset_resource_index_count,
                    non_dynamic_offset_binding_indexes,
                    non_dynamic_offset_binding_index_count,
                    non_dynamic_offset_layout_entry_indexes,
                    non_dynamic_offset_layout_entry_index_count,
                    dynamic_offset_count,
                    dynamic_offset_resource_indexes,
                    dynamic_offset_resource_index_count,
                    dynamic_offset_binding_indexes,
                    dynamic_offset_binding_index_count,
                    dynamic_offset_layout_entry_indexes,
                    dynamic_offset_layout_entry_index_count,
                    binding_indexes,
                    binding_index_count,
                    layout_entry_indexes,
                    layout_entry_index_count,
                    source_locals,
                    source_local_count,
                    source_names,
                    source_name_count,
                    binding_count: bindings.len(),
                    layout_entry_count: layout_entries.len(),
                    layout_entries,
                    bindings,
                }
            })
            .collect::<Vec<_>>();
        let pipeline_layout = pipeline_layout_for_launch_bind_groups(&bind_groups);
        MirKernelLaunchPlan {
            entry_name: self.entry_name.clone(),
            shader_stage: self.shader_stage,
            pipeline_layout,
            bind_group_count: bind_groups.len(),
            bind_groups,
            vertex_input_count: self.vertex_inputs.len(),
            vertex_inputs: self.vertex_inputs.clone(),
            required_builtins: self.required_builtins(),
            builtin_inputs: self.builtin_inputs.clone(),
            called_builtins: self.called_builtins.clone(),
            workgroup: self.workgroup,
            dispatch_size: self.dispatch_size,
            workgroup_count: self.workgroup_count,
        }
    }

    /// Merge explicit builtin parameters and body calls with first-occurrence deduplication.
    ///
    /// Parameter order precedes call order; empty means neither list records a requirement. This
    /// does not inspect a function body or discover dependencies omitted by the signature.
    fn required_builtins(&self) -> Vec<MirKernelBuiltin> {
        combined_builtin_dependencies(
            self.builtin_inputs.iter().map(|input| input.builtin),
            &self.called_builtins,
        )
    }
}

/// Seed dense fatal index descriptions from the first fault-record resource in role order.
///
/// The signature supplies only a slot count, not throw text or decimal classification. No record
/// (or a zero-slot record) yields an empty list; body-aware enrichment happens separately.
fn fault_sites_for_signature(signature: &MirKernelSignature) -> Vec<MirFaultSite> {
    signature
        .resources()
        .find_map(|resource| match resource.kind {
            MirKernelResourceKind::FaultRecord { sites } => Some(sites),
            _ => None,
        })
        .map_or_else(Vec::new, |sites| {
            (0..sites)
                .map(|id| MirFaultSite {
                    id,
                    kind: MirFaultKind::Fatal,
                    text: INDEX_FAULT_TEXT.to_owned(),
                })
                .collect()
        })
}
