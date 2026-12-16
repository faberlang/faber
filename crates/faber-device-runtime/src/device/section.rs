//! Assemble portable FMIR device sections and project KV-cache descriptors.
//!
//! `program.rs` owns device-program construction and legality checks. This module joins
//! that program with its semantic sidecar, a static executor plan, KIR class records the
//! package caller supplies, and declared host inputs. `wire.rs` projects the backend-neutral
//! program; `radix_mir_fmir` owns the wire schema, codecs, and admission. Assembly returns
//! owned records, not encoded bytes or an admission token. Package assembly in
//! `package/mir/mod.rs` embeds the section.
//!
//! Callers must supply a constructor-validated `DeviceProgram` and matching `DeviceSemantics`
//! from the same lowered snapshot. Kernel order joins program kernels to executor selections;
//! function IDs and symbols retain that snapshot's namespaces. Input completeness is a caller
//! obligation, not a check added here.
//!
//! Reference and CPU selections are refused. Wire projection and fused-signature failures
//! return `E_DEVICE_DESCRIPTOR` diagnostics without a section. The section declares no backend
//! artifacts: every launch route goes through KIR, which prints its own kernels, and an FMIR
//! image runs only on the interpreter. Because an explicit backend selection requires a matching
//! artifact at admission, the artifact-free section records `auto`; the package caller fills
//! `device_program.kir` with the class records KIR owns, so no old-emitter output is embedded or
//! read. No package file is written, no external tool runs, and no kernel is launched here.
//!
//! The second half projects admitted v2 executor-plan allocation, view, and binding facts
//! into KV-cache descriptor records, cross-checking program resources and converting element
//! bases to bytes. It performs no host allocation or I/O. Only tests currently consume this
//! projection; compatibility with a host runtime is not verified. This projection does not
//! attach a session section.

// Keep packaging dependencies explicit: construction and wire projection are sibling modules,
// while shared MIR and FMIR types are imported through the device module's common vocabulary.
use radix::program::mir::DeviceSelection;
use radix_kir_lower::ExecutorPlanExtension;
use radix_kir_lower::device_program_plans::executor_plan_extension;
use radix_mir_fmir::FmirExecutorPlanSection;
use radix_mir_fmir::schema::{
    ExecutorPlanAdmissionError, WireDeviceProgram, WireDeviceResource, WireExecutorPlanSource,
    WireExecutorPlanV2, WireLaunchBinding, WireRuntimeSource, admit_executor_plan_v2,
};

use super::{
    BTreeMap, DEVICE_RUN_PLAN_VERSION, DeviceProgram, DeviceSemantics, Diagnostic,
    FmirDeviceArtifactsSection, FmirDeviceInput, FmirDeviceProgramSection, FmirDeviceSection,
    FmirDeviceSelection, WireBufferLifetime, WireInitializationPolicy, device_diag,
    wire_program_for_program,
};

// ---------------------------------------------------------------------------
// FMIR device-section assembly
// ---------------------------------------------------------------------------

/// Borrowed package policy and input values for assembling one device section.
///
/// These facts must describe the same constructed program passed to
/// `device_section_for_program`. Assembly copies the values it retains; it does not resolve
/// manifest paths, discover input buffers, or choose an architecture from a live device.
pub struct DeviceSectionBuild<'a> {
    /// Requested source-run selection. Reference and CPU are rejected; Metal, CUDA and AMD
    /// requests assemble a section that records `auto`, because the section declares no
    /// backend artifacts and admission requires one for an explicit selection.
    pub selection: DeviceSelection,
    /// Resolved host values keyed by logical buffer name, copied in map order.
    /// Empty declares no uploads. Buffer existence and value counts are not checked here.
    pub inputs: &'a BTreeMap<String, Vec<f32>>,
}

/// Check the two fused library signatures that section assembly recognizes.
///
/// `QkvProjection` and `ResidualRmsNorm` require exact, ordered input/output names; QKV
/// also requires a uniform named by `DECODE_GEMV_UNIFORM`. This gate checks its presence,
/// not its type or value. Missing library entries and other entries pass unchanged; this
/// is not general executor-plan admission and does not check binds or operation names.
///
/// # Errors
/// Returns the first incomplete signature or missing QKV uniform as a string.
fn validate_executor_plan_selections(plan: &ExecutorPlanExtension) -> Result<(), String> {
    for selection in &plan.selections {
        let Some(library_entry) = selection.library_entry.as_deref() else {
            continue;
        };
        let (expected_inputs, expected_outputs) = match library_entry {
            "QkvProjection" => (
                vec!["input", "q_weight", "k_weight", "v_weight"],
                vec!["q", "k", "v"],
            ),
            "ResidualRmsNorm" => (vec!["residual", "skip", "gamma"], vec!["output"]),
            _ => continue,
        };
        let expected_inputs = expected_inputs
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let expected_outputs = expected_outputs
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        if selection.logical_signature.inputs != expected_inputs
            || selection.logical_signature.outputs != expected_outputs
        {
            return Err(format!(
                "{library_entry} selection {} has an incomplete fused signature",
                selection.kernel_index
            ));
        }
        if library_entry == "QkvProjection"
            && selection
                .uniforms
                .iter()
                .all(|uniform| uniform.name != radix_kir_lower::DECODE_GEMV_UNIFORM)
        {
            return Err(format!(
                "QkvProjection selection {} has no decode/body uniform",
                selection.kernel_index
            ));
        }
    }
    Ok(())
}

/// Restore canonical fused-library names after dense assembly gives kernels unique symbols.
///
/// Requires selections in program-kernel order, as produced by `executor_plan_extension`.
/// For QKV and residual RMS kernels, recognizes either the bare library name or a
/// `prefill_blk_`-prefixed symbol with the corresponding suffix. Rewrites only the library
/// entry and logical signature, leaving bind, uniform, and provenance facts intact.
/// Other kernels are unchanged. Stored selection indices are not checked here.
///
/// # Errors
/// Rejects a selection-count mismatch before mutating the plan.
fn apply_dense_library_entries(
    program: &DeviceProgram,
    plan: &mut ExecutorPlanExtension,
) -> Result<(), String> {
    if plan.selections.len() != program.kernels.len() {
        return Err(format!(
            "dense executor-plan selection count {} disagrees with live kernel count {}",
            plan.selections.len(),
            program.kernels.len()
        ));
    }
    for (kernel_index, kernel) in program.kernels.iter().enumerate() {
        let selection = &mut plan.selections[kernel_index];
        // Dense assembly needs unique MSL symbols per transformer layer, but executor
        // dispatch still uses canonical library names. Limit suffix matching to the dense
        // prefix so unrelated symbols keep their original selections.
        let dense_symbol = kernel.entry.starts_with("prefill_blk_");
        let (library_entry, inputs, outputs) = if kernel.entry == "QkvProjection"
            || (dense_symbol && kernel.entry.ends_with("_QkvProjection"))
        {
            (
                "QkvProjection",
                vec!["input", "q_weight", "k_weight", "v_weight"],
                vec!["q", "k", "v"],
            )
        } else if kernel.entry == "ResidualRmsNorm"
            || (dense_symbol && kernel.entry.ends_with("_ResidualRmsNorm"))
        {
            (
                "ResidualRmsNorm",
                vec!["residual", "skip", "gamma"],
                vec!["output"],
            )
        } else {
            continue;
        };
        selection.library_entry = Some(library_entry.to_owned());
        library_entry.clone_into(&mut selection.logical_signature.operation);
        selection.logical_signature.inputs = inputs.into_iter().map(str::to_owned).collect();
        selection.logical_signature.outputs = outputs.into_iter().map(str::to_owned).collect();
    }
    Ok(())
}

/// Assemble owned FMIR device-section records from one constructed device program.
///
/// `program` and `semantics` must come from the constructor and describe the same lowered
/// snapshot; `build` records that snapshot's requested selection and host input values.
/// The package caller is responsible for legality, input completeness, and step admission.
///
/// Success always carries the backend-neutral wire program and static executor selections
/// stamped with the current section version, with no backend artifacts. Every launch route
/// goes through KIR, which prints its own kernels from `device_program.kir`; an FMIR image
/// runs only on the interpreter, so no old-emitter output is embedded or read here. The
/// package caller fills those KIR class records after assembly. The section records `auto`
/// rather than the requested device: an explicit selection requires a matching artifact at
/// admission, and this image carries none. Host input vectors are cloned into a separate
/// declared-input list, not folded into the canonical program. Distributed and session
/// sections are always absent. Success neither encodes the section nor runs portable
/// admission.
///
/// # Errors
/// Returns `E_DEVICE_DESCRIPTOR` diagnostics for reference/CPU selections, wire-projection
/// failure, or fused executor-signature rejection.
///
/// # Effects
/// Does not fold shapes for an emitter, run external tools, write the package, or launch
/// kernels.
pub fn device_section_for_program(
    program: &DeviceProgram,
    semantics: &DeviceSemantics,
    build: &DeviceSectionBuild<'_>,
) -> Result<FmirDeviceSection, Vec<Diagnostic>> {
    let DeviceSectionBuild {
        selection, inputs, ..
    } = build;
    // The reference and cpu selections run the program on the MIR runner and
    // build no device section; a caller that asks for one has the wrong
    // route. Any other request records `auto`: an explicit backend selection
    // must name a matching artifact at admission, and this section declares
    // none, so recording the requested backend would make its own image
    // unloadable.
    let selection = match selection {
        DeviceSelection::Interpreter | DeviceSelection::Cpu => {
            return Err(vec![device_diag(
                "section",
                "the reference and cpu selections build no device program section",
            )]);
        }
        DeviceSelection::Auto
        | DeviceSelection::Metal
        | DeviceSelection::Cuda
        | DeviceSelection::Amd => FmirDeviceSelection::Auto,
    };

    let wire = wire_program_for_program(program, semantics)?;
    let mut executor_plan = executor_plan_extension(program);
    apply_dense_library_entries(program, &mut executor_plan)
        .map_err(|error| vec![device_diag("executor plan", error)])?;
    validate_executor_plan_selections(&executor_plan)
        .map_err(|error| vec![device_diag("executor plan", error)])?;
    let declared_inputs = inputs
        .iter()
        .map(|(name, values)| FmirDeviceInput {
            name: name.clone(),
            values: values.clone(),
        })
        .collect();

    Ok(FmirDeviceSection {
        device_program: FmirDeviceProgramSection {
            v: DEVICE_RUN_PLAN_VERSION,
            program: wire,
            kir: Vec::new(),
        },
        executor_plan: Some(FmirExecutorPlanSection::from_executor_plan(&executor_plan)),
        selection,
        artifacts: FmirDeviceArtifactsSection::default(),
        declared_inputs,
        // This constructor describes only the device program and its static executor
        // choices. Absence here declares no distributed topology or host session; it
        // does not infer those sections from repeating steps or runtime-source tags.
        distributed: None,
        session: None,
    })
}

// ---------------------------------------------------------------------------
// Plan-to-host KV descriptor projection
// ---------------------------------------------------------------------------
//
// These are descriptor data records, not an executing host adapter. Tests exercise the
// projection; compatibility with a host runtime is not verified. Keep allocation capacity
// separate from view extent, and source tags separate from live invocation values. The
// projection preserves list order but does not retain every field of the source plan.

/// Supported element type for KV-cache descriptor allocations.
///
/// Projection recognizes only 32-bit floats; it never narrows another wire dtype to fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DescriptorDataType {
    /// IEEE-754 binary32, four bytes per element. The local spelling conversion accepts
    /// `F32` and `f32`; the preceding wire view-admission gate requires uppercase `F32`.
    F32,
}

impl DescriptorDataType {
    /// Byte width used for checked element-base and resource-size conversions.
    /// All projected allocations have this dtype, so no width is inferred from a view.
    const fn byte_width() -> u64 {
        4
    }
}

/// Allocation residency policy copied one-to-one from the wire lifetime.
///
/// These tags describe intended host storage management; projection itself allocates,
/// recycles, and reads back nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DescriptorLifetime {
    /// Allocated once for the whole program.
    PerProgram,
    /// Recycled at the step boundary.
    PerStep,
    /// Read back at a declared observation point.
    ObservationPoint,
}

/// Declared route to an allocation's first defined state, copied from the wire policy.
///
/// Projection records the policy but does not perform uploads or verify kernel write order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DescriptorInitialization {
    /// Storage is zero-filled at allocation.
    ZeroFill,
    /// Storage is uploaded from host-provided values.
    HostProvided,
    /// Storage is fully written by a device kernel before any read.
    KernelInitialized,
}

/// One allocation declaration projected from a v2 plan, not an allocated host buffer.
///
/// Successful projection establishes correspondence with a declared program resource
/// and sufficient byte capacity for the resource row selected by `program_resources_by_id`.
/// The lifetime may be per-program, per-step, or tied to an observation point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DescriptorAllocation {
    /// Nonzero program-local buffer ID, also used by views and launch-binding handles.
    /// It is not a physical device handle or an index into the allocation vector.
    pub buffer_id: u32,
    /// Element type of the backing store.
    pub dtype: DescriptorDataType,
    /// Positive fixed capacity in bytes, at least the resource element count times four.
    /// Distinct from any view's maximum span; excess capacity is retained.
    pub capacity_bytes: u64,
    /// How long this allocation lives.
    pub lifetime: DescriptorLifetime,
    /// How the allocation is brought to its first defined state.
    pub initialization: DescriptorInitialization,
}

/// Bounded strided view of a projected allocation.
///
/// Unlike the wire view, `static_base` is in bytes; dimensions and strides remain in
/// elements. Admission proves that the addressed shape fits `maximum_span` and that
/// base plus maximum span fits allocation capacity. Views may overlap or share an
/// allocation; they are not separate storage reservations.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DescriptorView {
    /// Program-local buffer ID of the backing allocation, not a vector index.
    pub allocation_id: u32,
    /// Nonempty positive logical element extents in outer-to-inner axis order.
    pub logical_dims: Vec<u64>,
    /// Positive element strides in the same axis order and rank as `logical_dims`.
    /// They need not describe contiguous storage.
    pub strides: Vec<u64>,
    /// Static byte offset from the allocation start; zero begins at its base.
    pub static_base: u64,
    /// Positive byte span measured from `static_base`, not the allocation's capacity.
    /// May exceed the shape's addressed span while remaining within the backing allocation.
    pub maximum_span: u64,
}

/// Live KV invocation fields, kept separate from static descriptor identity.
///
/// `Default` sets every field to zero. Projection always returns that default, not an
/// inferred cursor or a ready-to-launch invocation. An executing caller must provide
/// current values; their validity and update rules are not checked in this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DescriptorInvocationState {
    /// Write position in absolute cache rows; initialized to zero by projection.
    pub position: u32,
    /// Number of valid cache rows after this invocation; zero is the projection default.
    pub valid_len_after: u32,
    /// Number of query rows for this invocation; zero is not populated from plan constants.
    pub query_rows: u32,
    /// Logical sequence/reset epoch. Projection initializes it to zero and never advances it.
    pub sequence_epoch: u32,
}

/// Origin tag for a launch binding's dynamic offset or span.
///
/// Tags name invocation fields, not their current values or an evaluation formula.
/// Projection rejects unknown runtime tags; it never derives a cursor from constant bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DescriptorRuntimeSource {
    /// Static descriptor offset/span; the wire constant's scalar type and bits are not
    /// retained in this tag or used to initialize invocation state.
    Constant,
    /// Names invocation-state `position` as the dynamic source.
    Position,
    /// Names invocation-state `valid_len_after` as the dynamic source.
    ValidLenAfter,
    /// Names invocation-state `query_rows` as the dynamic source.
    QueryRows,
    /// Names invocation-state `sequence_epoch` as the dynamic source.
    SequenceEpoch,
}

/// One projected launch binding, retained in source declaration order.
///
/// The source kernel/group/slot is checked before projection, and the byte range must
/// match a bounded allocation view. This record retains neither the kernel index nor the
/// group. It is not a complete standalone launch identity; callers needing those
/// distinctions must retain source data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DescriptorLaunchBinding {
    /// Program-local allocation ID, not a physical host/device handle.
    pub handle: u32,
    /// Declared slot number within the source kernel/group, copied without renumbering.
    /// It need not be unique across this descriptor's flattened binding list.
    pub binding_index: u32,
    /// Static byte offset into the allocation; must equal a declared view's byte base.
    pub byte_offset: u64,
    /// Positive binding span in bytes, no greater than the matching view's maximum span.
    pub view_span: u64,
    /// Static or invocation-field origin tag; no live value or constant scalar payload
    /// is carried by this field.
    pub runtime_source: DescriptorRuntimeSource,
}

/// Owned KV storage and binding declarations projected from a v2 executor plan.
///
/// No resources are allocated. Each source allocation, view, and launch-binding row has
/// one output row in the same order. Plan selections and unrepresented per-binding fields
/// are not retained. Compatibility with an executing host adapter is not verified.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KvCacheDescriptor {
    /// Allocation declarations in plan order, including unreferenced allocations.
    /// Successful projection has at least one allocation; capacity is a storage fact.
    pub allocations: Vec<DescriptorAllocation>,
    /// Views in plan order. Successful projection cannot have an empty list because
    /// every launch binding must match a bounded view.
    pub views: Vec<DescriptorView>,
    /// All-zero default invocation state. The plan supplies source tags, not live cursor
    /// values, and constants are never reinterpreted as invocation fields.
    pub invocation_state: DescriptorInvocationState,
    /// Bindings in declaration order, not sorted by slot. Successful projection requires
    /// at least one runtime-tagged binding; an empty or purely constant list is rejected.
    pub launch_bindings: Vec<DescriptorLaunchBinding>,
}

/// Project v2 executor-plan storage facts into non-executing KV descriptor records.
///
/// `program` must be the matching, already-valid wire program; this function admits the
/// plan payload, not an enclosing section version or the full program. Structural admission
/// runs first, including ordered selections, unique allocations/slots, bounded spans, and
/// at least one known runtime source. Additional checks join allocations to resources and
/// each binding to its declared kernel/group/slot and a view with the same byte base.
///
/// Preserves allocation, view, and binding row order and count. View bases alone change
/// units from elements to bytes, using checked four-byte arithmetic. All invocation fields
/// remain zero. This does not retain selections, binding kernel/group IDs, or constant
/// scalar types/bits, so the result is not a lossless plan or a launch-ready host object.
/// It performs no I/O and leaves both inputs unchanged.
///
/// # Errors
/// Returns the first failure as `E_DEVICE_DESCRIPTOR` diagnostics: v2 structural-admission
/// failure, conflicting shared resource identities, missing or mismatched program resources,
/// a dtype outside the f32 surface, byte-size overflow or insufficient capacity, or a binding
/// without a compatible bounded view. No partial descriptor is returned.
#[allow(dead_code)] // B7/session launch is the live consumer; tests prove the seam now.
pub fn kv_cache_descriptor_from_v2_plan(
    program: &WireDeviceProgram,
    plan: &WireExecutorPlanV2,
) -> Result<KvCacheDescriptor, Vec<Diagnostic>> {
    // Establish structural bounds and known source tags before relating payload IDs to
    // program resources; structural admission alone cannot check those cross-record joins.
    admit_executor_plan_v2(plan, program.kernels.len()).map_err(|error| kv_plan_diag(&error))?;

    let resources = program_resources_by_id(program)?;
    let mut allocations = Vec::with_capacity(plan.allocations.len());
    for allocation in &plan.allocations {
        let Some(resource) = resources.get(&allocation.buffer.id) else {
            return Err(kv_mismatch(format!(
                "allocation {} is not a declared program resource",
                allocation.buffer.id
            )));
        };
        admit_allocation_matches_resource(allocation, resource)?;
        allocations.push(DescriptorAllocation {
            buffer_id: allocation.buffer.id,
            dtype: host_allocation_dtype(&allocation.dtype)?,
            capacity_bytes: allocation.capacity_bytes,
            lifetime: host_lifetime(allocation.lifetime),
            initialization: host_initialization(allocation.initialization),
        });
    }

    let mut views = Vec::with_capacity(plan.views.len());
    for view in &plan.views {
        let Some(_allocation) = allocations
            .iter()
            .find(|allocation| allocation.buffer_id == view.allocation)
        else {
            return Err(kv_mismatch(format!(
                "view names unknown allocation {}",
                view.allocation
            )));
        };
        // The wire fact carries the static base in elements; the host
        // descriptor addresses bytes.
        let Some(static_base) = view
            .static_base
            .checked_mul(DescriptorDataType::byte_width())
        else {
            return Err(kv_mismatch(format!(
                "view on allocation {} overflows converting static base to bytes",
                view.allocation
            )));
        };
        views.push(DescriptorView {
            allocation_id: view.allocation,
            logical_dims: view.logical_dims.clone(),
            strides: view.strides.clone(),
            static_base,
            maximum_span: view.maximum_span,
        });
    }

    let mut launch_bindings = Vec::with_capacity(plan.launch_bindings.len());
    for binding in &plan.launch_bindings {
        admit_binding_matches_resource(program, binding)?;
        admit_binding_matches_view(&views, binding)?;
        launch_bindings.push(DescriptorLaunchBinding {
            handle: binding.handle,
            binding_index: binding.binding.binding,
            byte_offset: binding.byte_offset,
            view_span: binding.view_span,
            runtime_source: host_runtime_source(&binding.runtime_source)?,
        });
    }

    Ok(KvCacheDescriptor {
        allocations,
        views,
        invocation_state: DescriptorInvocationState::default(),
        launch_bindings,
    })
}

/// Wrap a structural v2 admission error as one `E_DEVICE_DESCRIPTOR` diagnostic.
/// Preserves the admission error's display text, not its structured variant.
fn kv_plan_diag(error: &ExecutorPlanAdmissionError) -> Vec<Diagnostic> {
    vec![device_diag("kv cache descriptor", error.to_string())]
}

/// Wrap a local plan/program mismatch with the same issue and context as admission errors.
/// Returns a singleton diagnostic vector so callers can propagate it without partial output.
fn kv_mismatch(message: impl Into<String>) -> Vec<Diagnostic> {
    vec![device_diag("kv cache descriptor", message)]
}

/// Index borrowed program resources by program-local buffer ID.
///
/// Shared rows must agree on the full buffer identity, initialization policy, and exact
/// element-type spelling. The last matching row supplies the returned reference. Version
/// numbers, element counts, shapes, access modes, and binding slots are not compared here;
/// this is not full program admission or a maximum-extent calculation.
///
/// # Errors
/// Returns descriptor diagnostics for the first conflicting identity, policy, or dtype.
fn program_resources_by_id(
    program: &WireDeviceProgram,
) -> Result<BTreeMap<u32, &WireDeviceResource>, Vec<Diagnostic>> {
    let mut resources = BTreeMap::new();
    for kernel in &program.kernels {
        for resource in &kernel.resources {
            if let Some(first) = resources.insert(resource.buffer.id, resource)
                && (first.buffer != resource.buffer
                    || first.initialization != resource.initialization
                    || first.version.element_ty != resource.version.element_ty)
            {
                return Err(kv_mismatch(format!(
                    "program resource {} carries conflicting identity facts",
                    resource.buffer.id
                )));
            }
        }
    }
    Ok(resources)
}

/// Check one allocation against the resource already joined by buffer ID.
///
/// Requires equal names, roles, lifetimes, initialization policies, and locally supported
/// dtypes, plus capacity covering this resource row's element count times four. Excess
/// capacity is allowed. Storage-layout metadata is not compared, and this helper does not
/// find the largest extent across multiple resource versions.
///
/// # Errors
/// Returns descriptor diagnostics for a mismatch, unsupported dtype, byte-size overflow,
/// or insufficient capacity.
fn admit_allocation_matches_resource(
    allocation: &radix_mir_fmir::schema::WireAllocationFact,
    resource: &WireDeviceResource,
) -> Result<(), Vec<Diagnostic>> {
    if allocation.buffer.name != resource.buffer.name {
        return Err(kv_mismatch(format!(
            "allocation {} name `{}` disagrees with program resource `{}`",
            allocation.buffer.id, allocation.buffer.name, resource.buffer.name
        )));
    }
    if allocation.buffer.role != resource.buffer.role {
        return Err(kv_mismatch(format!(
            "allocation {} role {} disagrees with program resource {}",
            allocation.buffer.id,
            allocation.buffer.role.spelling(),
            resource.buffer.role.spelling()
        )));
    }
    if allocation.lifetime != resource.buffer.lifetime {
        return Err(kv_mismatch(format!(
            "allocation {} lifetime {} disagrees with program resource {}",
            allocation.buffer.id,
            allocation.lifetime.spelling(),
            resource.buffer.lifetime.spelling()
        )));
    }
    if allocation.initialization != resource.initialization {
        return Err(kv_mismatch(format!(
            "allocation {} initialization {} disagrees with program resource {}",
            allocation.buffer.id,
            allocation.initialization.spelling(),
            resource.initialization.spelling()
        )));
    }
    let dtype = host_allocation_dtype(&allocation.dtype)?;
    let resource_dtype = host_allocation_dtype(&resource.version.element_ty)?;
    if dtype != resource_dtype {
        return Err(kv_mismatch(format!(
            "allocation {} dtype `{}` disagrees with program resource `{}`",
            allocation.buffer.id, allocation.dtype, resource.version.element_ty
        )));
    }
    let Some(resource_bytes) = resource
        .version
        .element_count
        .checked_mul(DescriptorDataType::byte_width())
    else {
        return Err(kv_mismatch(format!(
            "program resource {} element count overflows byte arithmetic",
            resource.buffer.id
        )));
    };
    if resource_bytes > allocation.capacity_bytes {
        return Err(kv_mismatch(format!(
            "program resource {} needs {resource_bytes} bytes but allocation {} capacity is {}",
            resource.buffer.id, allocation.buffer.id, allocation.capacity_bytes
        )));
    }
    Ok(())
}

/// Check that a wire binding names an existing kernel/group/slot with the same buffer ID.
///
/// The kernel index addresses `program.kernels`, not a function ID. Group participates
/// in resource lookup even though it is not retained in `DescriptorLaunchBinding`.
///
/// # Errors
/// Returns descriptor diagnostics for an unrepresentable/out-of-range kernel index,
/// undeclared slot, or handle disagreement.
fn admit_binding_matches_resource(
    program: &WireDeviceProgram,
    binding: &WireLaunchBinding,
) -> Result<(), Vec<Diagnostic>> {
    let Some(kernel_index) = usize::try_from(binding.kernel_index).ok() else {
        return Err(kv_mismatch(format!(
            "launch binding kernel {} is not a program kernel index",
            binding.kernel_index
        )));
    };
    let Some(kernel) = program.kernels.get(kernel_index) else {
        return Err(kv_mismatch(format!(
            "launch binding kernel {kernel_index} is not a program kernel"
        )));
    };
    let Some(resource) = kernel
        .resources
        .iter()
        .find(|resource| resource.binding == binding.binding)
    else {
        return Err(kv_mismatch(format!(
            "launch binding index {} is not declared by kernel {kernel_index}",
            binding.binding.binding
        )));
    };
    if resource.buffer.id != binding.handle {
        return Err(kv_mismatch(format!(
            "launch binding index {} handle {} disagrees with program resource {}",
            binding.binding.binding, binding.handle, resource.buffer.id
        )));
    }
    Ok(())
}

/// Require a projected view on the binding's allocation with the exact same byte base
/// and at least the binding's byte span.
///
/// A range merely contained inside a view at a different base is rejected. This check
/// adds the view join that structural admission omits; it does not evaluate runtime
/// offsets or require the binding to expose every element of the view's logical shape.
///
/// # Errors
/// Returns descriptor diagnostics when no compatible view exists, including an empty list.
fn admit_binding_matches_view(
    views: &[DescriptorView],
    binding: &WireLaunchBinding,
) -> Result<(), Vec<Diagnostic>> {
    let matches = views.iter().any(|view| {
        view.allocation_id == binding.handle
            && view.static_base == binding.byte_offset
            && view.maximum_span >= binding.view_span
    });
    if !matches {
        return Err(kv_mismatch(format!(
            "launch binding index {} byte range {}+{} does not match a bounded view on allocation {}",
            binding.binding.binding, binding.byte_offset, binding.view_span, binding.handle
        )));
    }
    Ok(())
}

/// Map `F32` or `f32` to the only supported host descriptor dtype.
///
/// This local normalization is broader than wire view admission, whose dtype spellings
/// are case-sensitive. Passing this helper is not proof that a whole plan is admissible.
///
/// # Errors
/// Returns descriptor diagnostics for every other spelling, without coercion.
fn host_allocation_dtype(spelling: &str) -> Result<DescriptorDataType, Vec<Diagnostic>> {
    match spelling {
        "F32" | "f32" => Ok(DescriptorDataType::F32),
        other => Err(kv_mismatch(format!(
            "element type `{other}` is outside the host descriptor dtype surface"
        ))),
    }
}

/// Translate a wire buffer lifetime onto the host descriptor enum
/// (one-to-one).
fn host_lifetime(lifetime: WireBufferLifetime) -> DescriptorLifetime {
    match lifetime {
        WireBufferLifetime::PerProgram => DescriptorLifetime::PerProgram,
        WireBufferLifetime::PerStep => DescriptorLifetime::PerStep,
        WireBufferLifetime::ObservationPoint => DescriptorLifetime::ObservationPoint,
    }
}

/// Translate a wire initialization policy onto the host descriptor enum
/// (one-to-one).
fn host_initialization(initialization: WireInitializationPolicy) -> DescriptorInitialization {
    match initialization {
        WireInitializationPolicy::ZeroFill => DescriptorInitialization::ZeroFill,
        WireInitializationPolicy::HostProvided => DescriptorInitialization::HostProvided,
        WireInitializationPolicy::KernelInitialized => DescriptorInitialization::KernelInitialized,
    }
}

/// Retain only the origin tag of a wire source, without evaluating it.
///
/// All constants map to `Constant`; their type and bit payload are discarded rather than
/// treated as invocation-state values. Known runtime fields map one-to-one.
///
/// # Errors
/// Returns descriptor diagnostics for an unknown runtime source instead of guessing a cursor.
fn host_runtime_source(
    source: &WireExecutorPlanSource,
) -> Result<DescriptorRuntimeSource, Vec<Diagnostic>> {
    match source {
        WireExecutorPlanSource::Constant { .. } => Ok(DescriptorRuntimeSource::Constant),
        WireExecutorPlanSource::Runtime {
            source: WireRuntimeSource::Position,
        } => Ok(DescriptorRuntimeSource::Position),
        WireExecutorPlanSource::Runtime {
            source: WireRuntimeSource::ValidLenAfter,
        } => Ok(DescriptorRuntimeSource::ValidLenAfter),
        WireExecutorPlanSource::Runtime {
            source: WireRuntimeSource::QueryRows,
        } => Ok(DescriptorRuntimeSource::QueryRows),
        WireExecutorPlanSource::Runtime {
            source: WireRuntimeSource::SequenceEpoch,
        } => Ok(DescriptorRuntimeSource::SequenceEpoch),
        WireExecutorPlanSource::Runtime {
            source: WireRuntimeSource::Unknown(source),
        } => Err(kv_mismatch(format!(
            "unknown executor-plan runtime source `{source}`"
        ))),
    }
}

#[cfg(test)]
#[path = "kv_cache_descriptor_test.rs"]
mod kv_cache_descriptor_test;

#[cfg(test)]
#[path = "section_artifact_test.rs"]
mod section_artifact_test;

#[cfg(test)]
#[path = "library_operation_owner_test.rs"]
mod library_operation_owner_test;
