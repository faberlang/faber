//! The v1 physical execution and invocation packets.
//!
//! This module defines the two compact JSON packets that describe one
//! selected device artifact as physical facts: a static execution packet
//! (allocations, kernels, launches, dependencies, observation points) and a
//! dynamic invocation packet (the per-invocation byte windows and the
//! requested observations). The packets carry physical facts only — byte
//! capacities, alignments, binding locations, launch order — never semantic
//! facts such as shapes, dtypes, kernel plans, or cadence labels: those stay
//! in the FMIR device program, and the invocation packet binds to its
//! execution packet by digest, so a consumer holding both resolves between
//! them by identity, never by re-deriving one from the other.
//!
//! The shapes are one-directional on purpose. This module is the only
//! producer: [`encode_host_execution_v1`] and [`encode_host_invocation_v1`]
//! validate the complete packet (canonical ordering, referenced identities,
//! byte ranges, acyclicity) before serializing it, and a consumer decodes
//! the bytes through its own decode-only mirror of this schema rather than
//! depending on this crate. There is no decode path and no partial emission
//! here: an invalid packet is refused whole with a
//! [`HostExecutionWireError`] naming the offending field.

use std::{collections::BTreeMap, error::Error, fmt};

use serde::Serialize;

use super::sha256_digest;

/// Schema name of the static execution packet: the value the envelope's
/// `schema` field must carry, checked before any other field.
pub const HOST_EXECUTION_SCHEMA: &str = "faber.host-execution";

/// Wire version of the static execution packet: the value the envelope's
/// `version` field must carry. A bump is a clean break; a consumer that
/// does not recognize the version refuses the packet.
pub const HOST_EXECUTION_WIRE_VERSION: u32 = 1;

/// Schema name of the dynamic invocation packet: the value the envelope's
/// `schema` field must carry, checked before any other field. It is
/// distinct from [`HOST_EXECUTION_SCHEMA`] so the two packet kinds cannot
/// be confused at a decode boundary.
pub const HOST_INVOCATION_SCHEMA: &str = "faber.host-invocation";

/// Wire version of the dynamic invocation packet: the value the envelope's
/// `version` field must carry.
pub const HOST_INVOCATION_WIRE_VERSION: u32 = 1;

/// Version-one static physical execution packet.
///
/// The envelope carries the schema identity and version beside the program
/// so a consumer can refuse an unknown shape before interpreting any
/// payload field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WireHostExecutionEnvelopeV1 {
    /// Schema name; must be exactly [`HOST_EXECUTION_SCHEMA`]. Encoding
    /// refuses any other value.
    pub schema: String,
    /// Wire version; must be exactly [`HOST_EXECUTION_WIRE_VERSION`].
    /// Encoding refuses any other value.
    pub version: u32,
    /// The complete static program.
    pub program: WireHostExecutionProgramV1,
}

/// Static physical execution facts for one selected target artifact.
///
/// Row ids are canonical: resources, kernels, launches, and observations
/// are numbered from one in vector order, and encoding refuses any other
/// numbering, so two encodings of the same program produce identical bytes.
/// The launch vector is the admitted execution order; the dependencies are
/// the constraints that make that order sound.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WireHostExecutionProgramV1 {
    /// The physical target the artifact was selected for.
    pub target: WireHostTargetV1,
    /// The selected artifact's identity and byte shape.
    pub artifact: WireHostArtifactV1,
    /// Physical allocations, in id order.
    pub resources: Vec<WireHostResourceV1>,
    /// Backend entries with their binding slots, in id order.
    pub kernels: Vec<WireHostKernelV1>,
    /// Launches in admitted execution order, in id order.
    pub launches: Vec<WireHostLaunchV1>,
    /// Launch-order dependencies, in strict (before, after) order.
    pub dependencies: Vec<WireHostDependencyV1>,
    /// Declared physical readback opportunities, in canonical order.
    pub observations: Vec<WireHostObservationV1>,
}

/// The physical target selected for this execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WireHostTargetV1 {
    /// Backend id spelling (for example `metal`).
    pub backend: String,
    /// Feature ids this target requires, in strict lexicographic order;
    /// encoding refuses unsorted or duplicate entries.
    pub required_features: Vec<String>,
}

/// The selected physical artifact's identity and byte shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WireHostArtifactV1 {
    /// Artifact format id spelling (for example `msl`).
    pub format: String,
    /// Artifact ABI/schema version; nonzero.
    pub abi_version: u32,
    /// Length of the artifact payload in bytes; nonzero.
    pub byte_length: u64,
    /// Content digest of the artifact payload in the canonical
    /// `sha256:<64 lowercase hex>` spelling.
    pub sha256: String,
}

/// A physical allocation declaration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WireHostResourceV1 {
    /// Canonical resource id (vector position + 1).
    pub id: u32,
    /// Allocated size in bytes; nonzero.
    pub byte_capacity: u64,
    /// Required byte alignment; nonzero. Every window offset into this
    /// resource must satisfy it.
    pub byte_alignment: u32,
    /// How long the allocation lives.
    pub lifetime: WireHostResourceLifetimeV1,
    /// How the allocation reaches its first defined contents.
    pub initialization: WireHostInitializationV1,
}

/// Physical allocation lifetime, without product-session vocabulary: an
/// allocation lives for the whole prepared execution or is re-created for
/// each invocation. (`prepared_execution` / `invocation` on the wire.)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WireHostResourceLifetimeV1 {
    /// Live for the whole prepared execution packet.
    PreparedExecution,
    /// Re-created for each invocation.
    Invocation,
}

/// Physical first-definition requirement for an allocation, tagged `kind`
/// on the wire (`zeroed`, `supplied`, `device_written`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireHostInitializationV1 {
    /// Zero-filled before first use.
    Zeroed,
    /// Uploaded from host-provided bytes before first use. The host input
    /// slot supplying them is assigned in resource order starting at one;
    /// encoding refuses any other numbering.
    Supplied { input_slot: u32 },
    /// Fully written by a device kernel before any read.
    DeviceWritten,
}

/// A final backend entry and its physical binding slots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WireHostKernelV1 {
    /// Canonical kernel id (vector position + 1).
    pub id: u32,
    /// The final backend entry symbol the host launches. It is resolved
    /// from the selected artifact — its entrypoint symbol map or typed
    /// reflection — rather than assumed to equal the program's logical
    /// entry name.
    pub entry: String,
    /// Thread-block (workgroup) size per axis; every component nonzero and
    /// the product must fit in `u64`.
    pub block: [u32; 3],
    /// Binding locations, in canonical id order and strict
    /// (group, binding) order.
    pub slots: Vec<WireHostKernelSlotV1>,
}

/// One physical binding location in a final backend entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WireHostKernelSlotV1 {
    /// Canonical slot id (vector position + 1 within the kernel).
    pub id: u32,
    /// First-level binding index of this location.
    pub group: u32,
    /// Second-level binding index within the group.
    pub binding: u32,
    /// Access the bound resource is granted at this location.
    pub access: WireHostAccessV1,
}

/// Physical access granted to a bound resource (`read` / `write` /
/// `read_write` on the wire).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WireHostAccessV1 {
    /// Read-only.
    Read,
    /// Write-only.
    Write,
    /// Both read and write.
    ReadWrite,
}

/// One launch in admitted execution order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WireHostLaunchV1 {
    /// Canonical launch id (vector position + 1).
    pub id: u32,
    /// Id of the launched kernel; must reference a declared kernel.
    pub kernel: u32,
    /// Grid (workgroup-count) extent per axis; every component nonzero and
    /// the product must fit in `u64`.
    pub grid: [u32; 3],
    /// The complete binding set for this launch: one binding per kernel
    /// slot, in kernel slot order.
    pub bindings: Vec<WireHostLaunchBindingV1>,
}

/// The complete physical resource binding for one kernel slot at one
/// launch: which resource is bound and which byte window of it the slot
/// sees.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WireHostLaunchBindingV1 {
    /// The kernel slot this binding fills; must equal the referenced
    /// kernel's slot id at this position.
    pub slot: u32,
    /// The bound resource id; must reference a declared resource.
    pub resource: u32,
    /// The byte range of the resource visible through this binding.
    pub window: WireHostBindingWindowV1,
}

/// A static byte range or a bounded per-invocation byte-range choice,
/// tagged `kind` on the wire (`exact` / `invocation`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireHostBindingWindowV1 {
    /// A fixed range for every invocation. `byte_length` is nonzero, the
    /// range lies within the resource capacity, and `byte_offset` satisfies
    /// the resource alignment.
    Exact {
        /// First byte of the range.
        byte_offset: u64,
        /// Length of the range in bytes.
        byte_length: u64,
    },
    /// A range chosen per invocation and delivered by the invocation packet
    /// through `window_slot`. The declared values bound every choice:
    /// `maximum_byte_length` is nonzero, the maximum range lies within the
    /// resource capacity, and `maximum_byte_offset` satisfies
    /// `byte_alignment`. Window slots are assigned by first use in physical
    /// order starting at one, and a reused slot must repeat the exact same
    /// envelope — a slot may not be silently redefined at a new launch.
    Invocation {
        /// The dynamic window slot this declaration mints or repeats.
        window_slot: u32,
        /// Largest allowed first byte of a chosen range.
        maximum_byte_offset: u64,
        /// Largest allowed length of a chosen range.
        maximum_byte_length: u64,
        /// Alignment every chosen offset must satisfy; nonzero.
        byte_alignment: u32,
    },
}

/// A physical launch-order dependency: `after` must not begin before
/// `before` completes. Dependencies are in strict (before, after) order,
/// self-edges are refused, and the graph must be acyclic.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WireHostDependencyV1 {
    /// Id of the launch that must complete first.
    pub before: u32,
    /// Id of the launch that waits.
    pub after: u32,
}

/// A declared physical readback opportunity: after `after_launch`
/// completes, the `window` bytes of `resource` may be read back.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WireHostObservationV1 {
    /// Canonical observation id (vector position + 1).
    pub id: u32,
    /// The resource read back; must reference a declared resource.
    pub resource: u32,
    /// The launch whose completion makes the readback valid; must
    /// reference a declared launch.
    pub after_launch: u32,
    /// The byte window read back, validated by the same rules as a binding
    /// window.
    pub window: WireHostBindingWindowV1,
}

/// Version-one dynamic physical invocation packet: the envelope carries
/// the schema identity and version beside the invocation so a consumer can
/// refuse an unknown shape before interpreting any payload field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WireHostInvocationEnvelopeV1 {
    /// Schema name; must be exactly [`HOST_INVOCATION_SCHEMA`]. Encoding
    /// refuses any other value.
    pub schema: String,
    /// Wire version; must be exactly [`HOST_INVOCATION_WIRE_VERSION`].
    pub version: u32,
    /// The invocation values.
    pub invocation: WireHostInvocationV1,
}

/// Physical values selected for one invocation of an execution packet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WireHostInvocationV1 {
    /// Digest of the exact encoded execution-packet bytes this invocation
    /// drives ([`host_execution_sha256`]); it binds the two packets
    /// together.
    pub execution_sha256: String,
    /// Caller-chosen correlation label; carried verbatim, not validated
    /// here.
    pub correlation_id: String,
    /// Concrete byte ranges for the execution packet's declared dynamic
    /// windows, in strict window-slot order.
    pub windows: Vec<WireHostInvocationWindowV1>,
    /// Ids of the observations to read back after this invocation, in
    /// strict ascending order. Existence is checked by the consumer
    /// against the referenced execution packet, which this crate does not
    /// hold.
    pub requested_observations: Vec<u32>,
}

/// One exact physical byte range for a declared dynamic window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WireHostInvocationWindowV1 {
    /// The dynamic window slot this range fills; must be one the execution
    /// packet declared (checked by the consumer against that packet).
    pub window_slot: u32,
    /// First byte of the chosen range; nonzero slot and length are checked
    /// here, containment within the declared maxima by the consumer.
    pub byte_offset: u64,
    /// Length of the chosen range in bytes; nonzero.
    pub byte_length: u64,
}

/// A producer-side rejection of an invalid physical packet: the wire field
/// whose rule was broken and the rule itself. Encoding refuses the whole
/// packet — an error never accompanies emitted bytes — and there is no
/// partial or best-effort output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostExecutionWireError {
    /// The wire field whose rule was broken.
    field: &'static str,
    /// The broken rule, as a short phrase.
    detail: String,
}

impl HostExecutionWireError {
    // The only constructor: a rejection always names its field.
    fn invalid(field: &'static str, detail: impl Into<String>) -> Self {
        Self {
            field,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for HostExecutionWireError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "invalid host execution wire {}: {}",
            self.field, self.detail
        )
    }
}

impl Error for HostExecutionWireError {}

/// Validates and encodes an exact compact v1 static execution packet.
///
/// Validation is the encoding gate: the complete rule set — envelope
/// identity, canonical row ordering, referenced identities, window bounds
/// and alignment, dynamic-window slot assignment, dependency acyclicity —
/// runs before serialization, so the returned bytes are always a packet
/// that passed every check. Because every ordering is canonical, two
/// equal programs encode to equal bytes and therefore equal digests.
///
/// # Errors
/// Returns an error when the input packet violates a validation rule; the
/// error names the offending wire field.
pub fn encode_host_execution_v1(
    envelope: &WireHostExecutionEnvelopeV1,
) -> Result<Vec<u8>, HostExecutionWireError> {
    validate_execution(envelope)?;
    encode_compact(envelope)
}

/// Validates and encodes an exact compact v1 dynamic invocation packet.
///
/// The same gate discipline as [`encode_host_execution_v1`]: the envelope
/// identity, the execution digest spelling, the strict window-slot order,
/// and the strictly ascending observation requests are checked before any
/// bytes are produced. Bounds against the referenced execution packet are
/// the consumer's check, since the packet itself is not an input here.
///
/// # Errors
/// Returns an error when the input packet violates a validation rule; the
/// error names the offending wire field.
pub fn encode_host_invocation_v1(
    envelope: &WireHostInvocationEnvelopeV1,
) -> Result<Vec<u8>, HostExecutionWireError> {
    validate_invocation(envelope)?;
    encode_compact(envelope)
}

/// Serialize with `serde_json` into the compact wire form: no pretty
/// printing, deterministic field order, so equal packets yield equal bytes.
fn encode_compact<T: Serialize>(value: &T) -> Result<Vec<u8>, HostExecutionWireError> {
    serde_json::to_vec(value)
        .map_err(|error| HostExecutionWireError::invalid("packet", error.to_string()))
}

/// The complete static-packet rule set, in field order. Schema and version
/// come first so an unknown envelope is refused before any row is read.
fn validate_execution(
    envelope: &WireHostExecutionEnvelopeV1,
) -> Result<(), HostExecutionWireError> {
    if envelope.schema != HOST_EXECUTION_SCHEMA {
        return Err(HostExecutionWireError::invalid(
            "schema",
            "must be faber.host-execution",
        ));
    }
    if envelope.version != HOST_EXECUTION_WIRE_VERSION {
        return Err(HostExecutionWireError::invalid("version", "must be 1"));
    }

    let program = &envelope.program;
    require_nonempty("program.target.backend", &program.target.backend)?;
    require_strict_strings(
        "program.target.required_features",
        &program.target.required_features,
    )?;
    require_nonempty("program.artifact.format", &program.artifact.format)?;
    require_nonzero("program.artifact.abi_version", program.artifact.abi_version)?;
    require_nonzero("program.artifact.byte_length", program.artifact.byte_length)?;
    require_sha256("program.artifact.sha256", &program.artifact.sha256)?;

    validate_resources(&program.resources)?;
    validate_kernels(&program.kernels)?;
    let (mut dynamic_windows, mut next_dynamic_slot) = validate_launches(program)?;
    validate_dependencies(&program.launches, &program.dependencies)?;
    validate_observations(program, &mut dynamic_windows, &mut next_dynamic_slot)?;
    Ok(())
}

/// Resources in canonical id order with nonzero capacity and alignment.
/// Host input slots must be assigned in resource order starting at one —
/// the slot numbering is the packet's, not a host-side convention, so a
/// consumer can pair supplied values with allocations positionally.
fn validate_resources(resources: &[WireHostResourceV1]) -> Result<(), HostExecutionWireError> {
    let mut next_input_slot = 1;
    for (index, resource) in resources.iter().enumerate() {
        require_canonical_id("program.resources", resource.id, index)?;
        require_nonzero("program.resources.byte_capacity", resource.byte_capacity)?;
        require_nonzero("program.resources.byte_alignment", resource.byte_alignment)?;
        if let WireHostInitializationV1::Supplied { input_slot } = &resource.initialization {
            if *input_slot != next_input_slot {
                return Err(HostExecutionWireError::invalid(
                    "program.resources.initialization.input_slot",
                    "must be assigned in resource order starting at one",
                ));
            }
            next_input_slot = next_input_slot.checked_add(1).ok_or_else(|| {
                HostExecutionWireError::invalid(
                    "program.resources.initialization.input_slot",
                    "input-slot assignment overflows u32",
                )
            })?;
        }
    }
    Ok(())
}

/// Kernels in canonical id order; every slot list is in canonical id order
/// and strictly ascending (group, binding) locations, so a backend that
/// binds by location cannot see the same location twice.
fn validate_kernels(kernels: &[WireHostKernelV1]) -> Result<(), HostExecutionWireError> {
    for (index, kernel) in kernels.iter().enumerate() {
        require_canonical_id("program.kernels", kernel.id, index)?;
        require_nonempty("program.kernels.entry", &kernel.entry)?;
        validate_dimensions("program.kernels.block", kernel.block)?;

        let mut previous_location = None;
        for (slot_index, slot) in kernel.slots.iter().enumerate() {
            require_canonical_id("program.kernels.slots", slot.id, slot_index)?;
            let location = (slot.group, slot.binding);
            if previous_location.is_some_and(|previous| previous >= location) {
                return Err(HostExecutionWireError::invalid(
                    "program.kernels.slots",
                    "must be in strict (group, binding) order",
                ));
            }
            previous_location = Some(location);
        }
    }
    Ok(())
}

/// Launches in canonical id order: each references a declared kernel,
/// binds every kernel slot exactly once in slot order, and validates each
/// window against the bound resource. Returns the dynamic-window map and
/// the next unassigned window slot so observation validation continues the
/// same first-use assignment in physical order.
fn validate_launches(
    program: &WireHostExecutionProgramV1,
) -> Result<(BTreeMap<u32, DynamicWindow>, u32), HostExecutionWireError> {
    let mut dynamic_windows = BTreeMap::new();
    let mut next_dynamic_slot = 1;

    for (index, launch) in program.launches.iter().enumerate() {
        require_canonical_id("program.launches", launch.id, index)?;
        validate_dimensions("program.launches.grid", launch.grid)?;
        let kernel = resource_by_id(&program.kernels, launch.kernel, |kernel| kernel.id)
            .ok_or_else(|| {
                HostExecutionWireError::invalid(
                    "program.launches.kernel",
                    "must reference a declared kernel",
                )
            })?;
        if launch.bindings.len() != kernel.slots.len() {
            return Err(HostExecutionWireError::invalid(
                "program.launches.bindings",
                "must bind every kernel slot exactly once",
            ));
        }
        for (binding_index, binding) in launch.bindings.iter().enumerate() {
            let expected_slot = kernel.slots[binding_index].id;
            if binding.slot != expected_slot {
                return Err(HostExecutionWireError::invalid(
                    "program.launches.bindings.slot",
                    "must follow the referenced kernel slot order",
                ));
            }
            let resource =
                resource_by_id(&program.resources, binding.resource, |resource| resource.id)
                    .ok_or_else(|| {
                        HostExecutionWireError::invalid(
                            "program.launches.bindings.resource",
                            "must reference a declared resource",
                        )
                    })?;
            validate_window(
                "program.launches.bindings.window",
                &binding.window,
                resource,
                &mut dynamic_windows,
                &mut next_dynamic_slot,
            )?;
        }
    }
    Ok((dynamic_windows, next_dynamic_slot))
}

/// Dependencies in strict (before, after) order, no self-edges, every end
/// referencing a declared launch, and the graph acyclic — checked with a
/// Kahn-style in-degree sweep so a cycle is reported as an ordering defect
/// rather than a hang.
fn validate_dependencies(
    launches: &[WireHostLaunchV1],
    dependencies: &[WireHostDependencyV1],
) -> Result<(), HostExecutionWireError> {
    let mut previous = None;
    let mut successors = vec![Vec::new(); launches.len()];
    let mut inbound = vec![0_usize; launches.len()];

    for dependency in dependencies {
        let pair = (dependency.before, dependency.after);
        if previous.is_some_and(|prior| prior >= pair) {
            return Err(HostExecutionWireError::invalid(
                "program.dependencies",
                "must be in strict (before, after) order",
            ));
        }
        previous = Some(pair);
        if dependency.before == dependency.after {
            return Err(HostExecutionWireError::invalid(
                "program.dependencies",
                "cannot depend on the same launch",
            ));
        }
        let before = launch_index(launches, dependency.before)?;
        let after = launch_index(launches, dependency.after)?;
        successors[before].push(after);
        inbound[after] += 1;
    }

    let mut ready = (0..launches.len())
        .filter(|&index| inbound[index] == 0)
        .collect::<Vec<_>>();
    let mut admitted = 0;
    while let Some(index) = ready.pop() {
        admitted += 1;
        for &successor in &successors[index] {
            inbound[successor] -= 1;
            if inbound[successor] == 0 {
                ready.push(successor);
            }
        }
    }
    if admitted != launches.len() {
        return Err(HostExecutionWireError::invalid(
            "program.dependencies",
            "must be acyclic",
        ));
    }
    Ok(())
}

/// Observations in canonical physical order (producing launch, resource,
/// then the window's kind and numeric fields), each referencing declared
/// rows, with windows validated by the same rules as binding windows.
fn validate_observations(
    program: &WireHostExecutionProgramV1,
    dynamic_windows: &mut BTreeMap<u32, DynamicWindow>,
    next_dynamic_slot: &mut u32,
) -> Result<(), HostExecutionWireError> {
    let mut previous_key = None;

    for (index, observation) in program.observations.iter().enumerate() {
        require_canonical_id("program.observations", observation.id, index)?;
        let resource = resource_by_id(&program.resources, observation.resource, |resource| {
            resource.id
        })
        .ok_or_else(|| {
            HostExecutionWireError::invalid(
                "program.observations.resource",
                "must reference a declared resource",
            )
        })?;
        launch_index(&program.launches, observation.after_launch)?;
        let key = observation_key(observation);
        if previous_key.is_some_and(|previous| previous >= key) {
            return Err(HostExecutionWireError::invalid(
                "program.observations",
                "must be in canonical physical order",
            ));
        }
        previous_key = Some(key);
        validate_window(
            "program.observations.window",
            &observation.window,
            resource,
            dynamic_windows,
            next_dynamic_slot,
        )?;
    }
    Ok(())
}

/// One window against its resource: nonzero lengths, an in-capacity range,
/// and alignment; a dynamic window is additionally admitted into the
/// per-packet slot map.
fn validate_window(
    field: &'static str,
    window: &WireHostBindingWindowV1,
    resource: &WireHostResourceV1,
    dynamic_windows: &mut BTreeMap<u32, DynamicWindow>,
    next_dynamic_slot: &mut u32,
) -> Result<(), HostExecutionWireError> {
    match window {
        WireHostBindingWindowV1::Exact {
            byte_offset,
            byte_length,
        } => {
            require_nonzero(field, *byte_length)?;
            require_range(field, *byte_offset, *byte_length, resource.byte_capacity)?;
            if byte_offset % u64::from(resource.byte_alignment) != 0 {
                return Err(HostExecutionWireError::invalid(
                    field,
                    "exact byte offset must satisfy the resource alignment",
                ));
            }
        }
        WireHostBindingWindowV1::Invocation {
            window_slot,
            maximum_byte_offset,
            maximum_byte_length,
            byte_alignment,
        } => {
            require_nonzero(field, *window_slot)?;
            require_nonzero(field, *maximum_byte_length)?;
            require_nonzero(field, *byte_alignment)?;
            require_range(
                field,
                *maximum_byte_offset,
                *maximum_byte_length,
                resource.byte_capacity,
            )?;
            if maximum_byte_offset % u64::from(*byte_alignment) != 0 {
                return Err(HostExecutionWireError::invalid(
                    field,
                    "maximum byte offset must satisfy the declared alignment",
                ));
            }
            admit_dynamic_window(
                field,
                *window_slot,
                DynamicWindow {
                    maximum_byte_offset: *maximum_byte_offset,
                    maximum_byte_length: *maximum_byte_length,
                    byte_alignment: *byte_alignment,
                },
                dynamic_windows,
                next_dynamic_slot,
            )?;
        }
    }
    Ok(())
}

/// Admit one invocation window against the per-packet dynamic-slot map.
///
/// A slot is assigned on first use in physical order (`next_dynamic_slot`)
/// and every later reuse must repeat the exact physical envelope; a slot may
/// not be silently redefined at a new launch.
fn admit_dynamic_window(
    field: &'static str,
    window_slot: u32,
    declared: DynamicWindow,
    dynamic_windows: &mut BTreeMap<u32, DynamicWindow>,
    next_dynamic_slot: &mut u32,
) -> Result<(), HostExecutionWireError> {
    match dynamic_windows.get(&window_slot) {
        Some(previous) if previous != &declared => Err(HostExecutionWireError::invalid(
            field,
            "reused dynamic window slots must retain one physical envelope",
        )),
        Some(_) => Ok(()),
        None if window_slot == *next_dynamic_slot => {
            dynamic_windows.insert(window_slot, declared);
            *next_dynamic_slot = next_dynamic_slot.checked_add(1).ok_or_else(|| {
                HostExecutionWireError::invalid(
                    field,
                    "dynamic window-slot assignment overflows u32",
                )
            })?;
            Ok(())
        }
        None => Err(HostExecutionWireError::invalid(
            field,
            "dynamic window slots must be assigned by first use starting at one",
        )),
    }
}

fn validate_invocation(
    envelope: &WireHostInvocationEnvelopeV1,
) -> Result<(), HostExecutionWireError> {
    // Schema and version first, then the digest the packet is bound by.
    if envelope.schema != HOST_INVOCATION_SCHEMA {
        return Err(HostExecutionWireError::invalid(
            "schema",
            "must be faber.host-invocation",
        ));
    }
    if envelope.version != HOST_INVOCATION_WIRE_VERSION {
        return Err(HostExecutionWireError::invalid("version", "must be 1"));
    }
    require_sha256(
        "invocation.execution_sha256",
        &envelope.invocation.execution_sha256,
    )?;

    let mut previous_slot = None;
    for window in &envelope.invocation.windows {
        require_nonzero("invocation.windows.window_slot", window.window_slot)?;
        require_nonzero("invocation.windows.byte_length", window.byte_length)?;
        if previous_slot.is_some_and(|previous| previous >= window.window_slot) {
            return Err(HostExecutionWireError::invalid(
                "invocation.windows",
                "must be in strict window-slot order",
            ));
        }
        previous_slot = Some(window.window_slot);
    }
    require_strict_ids(
        "invocation.requested_observations",
        &envelope.invocation.requested_observations,
    )
}

/// Require a nonempty string; empty identifiers and names are never
/// meaningful on this wire.
fn require_nonempty(field: &'static str, value: &str) -> Result<(), HostExecutionWireError> {
    if value.is_empty() {
        Err(HostExecutionWireError::invalid(field, "must not be empty"))
    } else {
        Ok(())
    }
}

/// Require a nonzero value for any of the numeric fields where zero is
/// not a meaningful quantity (ids, capacities, lengths, dimensions).
fn require_nonzero<T>(field: &'static str, value: T) -> Result<(), HostExecutionWireError>
where
    T: Copy + PartialEq + From<u8>,
{
    if value == T::from(0) {
        Err(HostExecutionWireError::invalid(field, "must be nonzero"))
    } else {
        Ok(())
    }
}

/// Require the canonical row-id discipline: row `index` carries id
/// `index + 1`. Ids are positional — the packet needs no id namespace
/// beyond vector order — so any other value is a malformed packet.
fn require_canonical_id(
    field: &'static str,
    actual: u32,
    index: usize,
) -> Result<(), HostExecutionWireError> {
    let expected = u32::try_from(index + 1)
        .map_err(|_| HostExecutionWireError::invalid(field, "contains too many rows"))?;
    if actual == expected {
        Ok(())
    } else {
        Err(HostExecutionWireError::invalid(
            field,
            "must be nonzero sequential IDs in canonical order",
        ))
    }
}

/// Require nonempty strings in strict lexicographic order: sets on the
/// wire are sorted so equal packets encode to equal bytes.
fn require_strict_strings(
    field: &'static str,
    values: &[String],
) -> Result<(), HostExecutionWireError> {
    let mut previous = None;
    for value in values {
        require_nonempty(field, value)?;
        if previous.is_some_and(|prior| prior >= value.as_str()) {
            return Err(HostExecutionWireError::invalid(
                field,
                "must be strict lexicographic order",
            ));
        }
        previous = Some(value.as_str());
    }
    Ok(())
}

/// Require nonzero ids in strict ascending order, so a request list cannot
/// name one observation twice.
fn require_strict_ids(field: &'static str, values: &[u32]) -> Result<(), HostExecutionWireError> {
    let mut previous = None;
    for &value in values {
        require_nonzero(field, value)?;
        if previous.is_some_and(|prior| prior >= value) {
            return Err(HostExecutionWireError::invalid(
                field,
                "must be strict ascending numeric order",
            ));
        }
        previous = Some(value);
    }
    Ok(())
}

/// Require the canonical digest spelling `sha256:` + 64 lowercase hex
/// digits; every digest on this wire uses it, so a consumer can parse
/// without tolerating variants.
fn require_sha256(field: &'static str, value: &str) -> Result<(), HostExecutionWireError> {
    let valid = value.strip_prefix("sha256:").is_some_and(|hex| {
        hex.len() == 64
            && hex
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    });
    if valid {
        Ok(())
    } else {
        Err(HostExecutionWireError::invalid(
            field,
            "must use sha256:<64 lowercase hex digits>",
        ))
    }
}

/// All three components nonzero and their product fitting in `u64`: a
/// block or grid whose total thread count overflows is not addressable.
fn validate_dimensions(
    field: &'static str,
    dimensions: [u32; 3],
) -> Result<(), HostExecutionWireError> {
    let mut product = 1_u64;
    for dimension in dimensions {
        require_nonzero(field, dimension)?;
        product = product.checked_mul(u64::from(dimension)).ok_or_else(|| {
            HostExecutionWireError::invalid(field, "total dimension count overflows u64")
        })?;
    }
    Ok(())
}

/// A byte range must not overflow `u64` addition and must lie within the
/// resource capacity — checked with `checked_add` so a hostile offset
/// cannot wrap into an apparent in-bounds range.
fn require_range(
    field: &'static str,
    byte_offset: u64,
    byte_length: u64,
    byte_capacity: u64,
) -> Result<(), HostExecutionWireError> {
    let end = byte_offset
        .checked_add(byte_length)
        .ok_or_else(|| HostExecutionWireError::invalid(field, "byte range overflows u64"))?;
    if end > byte_capacity {
        Err(HostExecutionWireError::invalid(
            field,
            "byte range exceeds resource capacity",
        ))
    } else {
        Ok(())
    }
}

/// Find a row by its canonical id; used for kernel and resource references.
fn resource_by_id<T, F>(rows: &[T], id: u32, identifier: F) -> Option<&T>
where
    F: Fn(&T) -> u32,
{
    rows.iter().find(|row| identifier(row) == id)
}

/// Resolve a launch id to its vector position; dependencies and
/// observations must name declared launches.
fn launch_index(launches: &[WireHostLaunchV1], id: u32) -> Result<usize, HostExecutionWireError> {
    launches
        .iter()
        .position(|launch| launch.id == id)
        .ok_or_else(|| {
            HostExecutionWireError::invalid(
                "program.launches",
                "dependency or observation must reference a declared launch",
            )
        })
}

/// The physical envelope a dynamic window slot is first declared with; a
/// later use of the same slot must repeat it exactly, so one slot always
/// names one bounded region.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DynamicWindow {
    maximum_byte_offset: u64,
    maximum_byte_length: u64,
    byte_alignment: u32,
}

/// The canonical ordering key of an observation: producing launch,
/// resource, then the window kind and its numeric fields in declaration
/// order. Two observations sharing a prefix are ordered by their windows,
/// which makes the sequence total and stable.
fn observation_key(observation: &WireHostObservationV1) -> (u32, u32, u8, u64, u64, u64, u32) {
    let (kind, first, second, third, alignment) = match &observation.window {
        WireHostBindingWindowV1::Exact {
            byte_offset,
            byte_length,
        } => (0, *byte_offset, *byte_length, 0, 0),
        WireHostBindingWindowV1::Invocation {
            window_slot,
            maximum_byte_offset,
            maximum_byte_length,
            byte_alignment,
        } => (
            1,
            u64::from(*window_slot),
            *maximum_byte_offset,
            *maximum_byte_length,
            *byte_alignment,
        ),
    };
    (
        observation.after_launch,
        observation.resource,
        kind,
        first,
        second,
        third,
        alignment,
    )
}

/// SHA-256 identity of the exact encoded execution-packet bytes, in the
/// canonical `sha256:<64-hex>` spelling. An invocation packet names its
/// execution packet through this digest, so it must cover the bytes as
/// encoded — a re-serialization of the same struct is not guaranteed to be
/// the compared value.
#[must_use]
pub fn host_execution_sha256(bytes: &[u8]) -> String {
    sha256_digest(bytes)
}

/// SHA-256 identity of the exact encoded invocation-packet bytes, in the
/// canonical `sha256:<64-hex>` spelling, for receipt and correlation use.
#[must_use]
pub fn host_invocation_sha256(bytes: &[u8]) -> String {
    sha256_digest(bytes)
}
