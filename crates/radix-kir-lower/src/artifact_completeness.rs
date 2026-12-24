//! Preparation facts derived from a host/device partition and cross-checked against artifacts.
//!
//! `derive_region_preparation_facts` projects one boundary region into ordered member,
//! resource, and launch-dimension rows. `check_preparation_completeness` compares those
//! facts with a partition record, typed host calls, and a packet-facts adapter. Inputs
//! must describe the same partition and type-ID namespace; this is not MIR validation
//! or device-program legality checking. `crate::host_partition` produces the partition;
//! `crate::boundary_abi` owns call records and the numeric direct-call argument layout.
//!
//! The gate returns bundles in boundary-call order or the first `CompletenessError`.
//! It requires record membership, a callsite row, equal call members/layout, nonempty
//! emitted symbols, and reflected coverage of declared binding numbers. It does not
//! compare all fields of those records: names, binding groups, call bindings, effects,
//! and symbol uniqueness are not established here. Extra rows are ignored. Matching
//! uses the first region/entry row, so duplicate keys are not a uniqueness proof.
//! Derivation copies launch dimensions without validating them; an empty region
//! yields zero dispatch extent. Preparation consumers must retain the earlier
//! validation proofs; a serializable bundle is not an unforgeable admission token.
//!
//! All work is in-memory. No emitted text is parsed, code loaded, buffers allocated
//! on a device, files written, diagnostics published, or processes launched. Packet
//! adaptation remains with the caller, avoiding a dependency on the FMIR codec.

use crate::boundary_abi::{HostDeviceCall, MemberKernel, RegionArgumentLayout};
use crate::device_program::{KernelUnit, LaunchId};
use crate::host_partition::{HostPartition, PartitionRecord};
use radix_mir::MirFunctionId;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt;

/// Owned preparation data for one region, without device handles or emitted code.
///
/// Rows follow the partition's member/resource order and retain program-local IDs.
/// Constructing this public record directly carries no completeness proof; derive it
/// from a validated partition and use the gate for the packet/record cross-checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegionPreparationFacts {
    /// One-based boundary-call position in this partition, not a persistent global ID.
    /// Conversion to `u32` saturates at `u32::MAX` in the derivation helpers.
    pub region: u32,
    /// Numeric direct-call layout; currently the first member's x-axis thread coverage.
    pub argument_layout: RegionArgumentLayout,
    /// Kernel and logical-entry pairs in region order; empty for an empty region.
    pub members: Vec<MemberKernel>,
    /// Member resource rows in member order, then each member's resource order.
    /// Shared buffers may appear more than once because bindings are per kernel.
    pub resources: Vec<PreparedResourceFact>,
    /// One copied launch-dimension row per member, in member order.
    pub dimensions: Vec<LaunchDimensionFact>,
    /// Number of result rows produced by member launches, saturated to `u32::MAX`.
    /// Zero means no declared readbacks; this is not inferred from kernel count.
    /// Counts rows, including repeated buffer observations, across all program
    /// launches of these members rather than one host invocation's runtime trace.
    pub declared_observations: u32,
}

/// One member-kernel resource slot copied from typed device-program facts.
///
/// This describes a binding, not an allocated buffer or a backend-specific handle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreparedResourceFact {
    /// Owning MIR function ID in the partition's program.
    pub kernel: MirFunctionId,
    /// Numeric program `BufferId`, shared by resources that reference the same buffer.
    pub buffer: u32,
    /// Program-level input, output, or intermediate role; not per-slot access mode.
    pub role: crate::boundary_abi::CallBindingRole,
    /// Target-neutral first-level binding group.
    pub group: u32,
    /// Second-level binding number within the group, not the resource vector index.
    pub binding: u32,
    /// Number of elements copied from this resource's buffer-version shape, including
    /// zero if that is the recorded count. The gate does not compare it with reflection.
    pub element_count: u64,
    /// Semantic `TypeId` number in the originating arena; not a portable type code.
    pub element_type: u32,
}

/// Launch geometry copied from one member kernel without recomputing its contract.
///
/// The gate does not validate nonzero dimensions or relationships among these triples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchDimensionFact {
    /// Numeric MIR function ID in the partition's program.
    pub kernel: u32,
    /// Threads per workgroup as `(x, y, z)`.
    pub workgroup: (u64, u64, u64),
    /// Operation-dependent dispatch extents as `(x, y, z)`; not always thread counts.
    pub dispatch: (u64, u64, u64),
    /// Workgroup grid as `(x, y, z)`, copied from the launch plan.
    pub workgroup_count: (u64, u64, u64),
}

/// Caller-built view of the packet fields needed by this gate.
///
/// The adapter from `FmirDeviceArtifact` belongs to the caller so the MIR model need
/// not depend on its serializer. `Default` has no rows and only passes for a partition
/// with no required entries. This view does not verify packet versions or digests.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactPacketFacts {
    /// Logical-entry to emitted-symbol rows. The gate uses the first matching entry
    /// and requires its symbol to be nonempty; it does not check symbol uniqueness.
    pub entrypoint_symbols: Vec<EntrypointSymbolFact>,
    /// Logical-entry resource-reflection rows. The first matching entry is used;
    /// only coverage of declared binding numbers is compared.
    pub reflected_kernels: Vec<ReflectedKernelFact>,
}

/// One packet mapping from a logical entry identity to an emitted launch symbol.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntrypointSymbolFact {
    /// Logical entry identity compared as an exact string; no naming rule is inferred.
    pub entry: String,
    /// Emitted launch symbol. The gate rejects an empty string but does not resolve it.
    pub symbol: String,
}

/// Packet reflection for one logical entry, without backend-specific layout parsing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReflectedKernelFact {
    /// Logical entry identity used for exact-string matching to a member.
    pub entry: String,
    /// Declared resource rows. Ordering and extras are ignored by this gate; an empty
    /// list passes only if the member has no required binding numbers.
    pub resources: Vec<ReflectedResourceFact>,
}

/// One declared binding number and its descriptive name.
///
/// No group or type is represented, so this row cannot prove full binding identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReflectedResourceFact {
    /// Recorded resource name; not consulted by the completeness comparison.
    pub name: String,
    /// Declared binding number checked for membership, independent of row order.
    /// Repeated numbers do not establish that distinct physical resources exist.
    pub binding: u32,
}

/// First missing or inconsistent preparation fact found by the gate.
///
/// Region numbers are one-based boundary-call positions. Errors carry data for caller
/// reporting; returning an error does not itself publish a diagnostic or perform I/O.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompletenessError {
    /// No boundary call at the requested index, or no corresponding record row.
    /// `region` identifies the expected one-based region.
    AbsentRegionRecord { region: u32 },
    /// Recorded members differ in identity or order from the partition.
    /// `region` identifies the inconsistent region.
    RegionRecordMismatch { region: u32 },
    /// No record callsite row refers to `region`; callsite contents are not checked.
    AbsentCallsite { region: u32 },
    /// No typed host-call row refers to `region`.
    AbsentHostDeviceCall { region: u32 },
    /// The first host-call row has different members or argument layout.
    /// `region` identifies the row and `detail` describes which comparison failed.
    HostDeviceCallMismatch { region: u32, detail: String },
    /// Diagnostic vocabulary for a missing extent in `region`. Current derivation
    /// does not produce this variant: empty membership instead retains zero extent.
    AbsentDispatchExtent { region: u32 },
    /// A member function has no matching kernel unit in the device program.
    /// `region` identifies its region and `kernel` is the missing MIR function ID.
    /// An empty entry string on an existing unit is not rejected by derivation.
    AbsentMemberEntry { region: u32, kernel: MirFunctionId },
    /// No packet symbol row for the member entry, or its first symbol is empty.
    AbsentPacketEntrypointSymbol {
        /// Region containing the member whose packet fact is missing or inconsistent.
        region: u32,
        /// Member MIR function ID in the partition's program.
        kernel: MirFunctionId,
        /// Logical entry identity used for the packet lookup.
        entry: String,
    },
    /// No packet reflection row matches the member's logical entry.
    AbsentPacketReflectionRow {
        /// Region containing the member whose packet fact is missing or inconsistent.
        region: u32,
        /// Member MIR function ID in the partition's program.
        kernel: MirFunctionId,
        /// Logical entry identity used for the packet lookup.
        entry: String,
    },
    /// At least one declared member binding number is absent from reflection.
    /// Extra reflected bindings and resource names do not cause this error.
    PacketReflectionMismatch {
        /// Region containing the member whose packet fact is missing or inconsistent.
        region: u32,
        /// Member MIR function ID in the partition's program.
        kernel: MirFunctionId,
        /// Logical entry identity used for the packet lookup.
        entry: String,
    },
}

impl fmt::Display for CompletenessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AbsentRegionRecord { region } => {
                write!(f, "region {region} has no partition-record region row")
            }
            Self::RegionRecordMismatch { region } => {
                write!(
                    f,
                    "region {region}: the record's region members disagree with the derived partition"
                )
            }
            Self::AbsentCallsite { region } => {
                write!(f, "region {region} has no recorded callsite mapping")
            }
            Self::AbsentHostDeviceCall { region } => {
                write!(f, "region {region} has no typed HostDeviceCall row")
            }
            Self::HostDeviceCallMismatch { region, detail } => {
                write!(
                    f,
                    "region {region}: the typed HostDeviceCall disagrees with the derived partition ({detail})"
                )
            }
            Self::AbsentDispatchExtent { region } => {
                write!(
                    f,
                    "region {region} has no derivable dispatch extent (missing dimension fact)"
                )
            }
            Self::AbsentMemberEntry { region, kernel } => {
                write!(
                    f,
                    "region {region} kernel f{} has no typed logical entrypoint identity",
                    kernel.0
                )
            }
            Self::AbsentPacketEntrypointSymbol {
                region,
                kernel,
                entry,
            } => write!(
                f,
                "region {region} kernel f{} entry `{entry}` has no packet entrypoint-symbol row (or an empty emitted symbol)",
                kernel.0
            ),
            Self::AbsentPacketReflectionRow {
                region,
                kernel,
                entry,
            } => write!(
                f,
                "region {region} kernel f{} entry `{entry}` has no packet reflection row",
                kernel.0
            ),
            Self::PacketReflectionMismatch {
                region,
                kernel,
                entry,
            } => write!(
                f,
                "region {region} kernel f{} entry `{entry}`: the packet reflection disagrees with the typed resource facts",
                kernel.0
            ),
        }
    }
}

impl std::error::Error for CompletenessError {}

struct PreparationIndex<'a> {
    kernels: HashMap<MirFunctionId, &'a KernelUnit>,
    launches: HashMap<MirFunctionId, Vec<LaunchId>>,
    results: HashMap<LaunchId, usize>,
}

impl<'a> PreparationIndex<'a> {
    fn new(partition: &'a HostPartition) -> Self {
        let mut kernels = HashMap::new();
        for unit in &partition.device_program.kernels {
            kernels.entry(unit.function).or_insert(unit);
        }
        let mut launches: HashMap<_, Vec<_>> = HashMap::new();
        for launch in &partition.device_program.launches {
            if let Some(unit) = partition.device_program.kernels.get(launch.kernel_index) {
                launches.entry(unit.function).or_default().push(launch.id);
            }
        }
        let mut results = HashMap::new();
        for result in &partition.device_program.results {
            *results.entry(result.produced_by).or_insert(0usize) += 1;
        }
        Self {
            kernels,
            launches,
            results,
        }
    }

    fn observations(&self, members: &[MirFunctionId]) -> u32 {
        let ids: HashSet<_> = members
            .iter()
            .filter_map(|id| self.launches.get(id))
            .flatten()
            .copied()
            .collect();
        let count: usize = ids
            .iter()
            .map(|id| self.results.get(id).copied().unwrap_or(0))
            .sum();
        u32::try_from(count).unwrap_or(u32::MAX)
    }
}

/// Project the boundary call at zero-based `index` into an owned preparation bundle.
///
/// `partition` must already have coherent member IDs, resource versions, and launch
/// plans. This helper does not consult a packet or record and does not revalidate
/// geometry. The argument extent multiplies the first member's x workgroup count
/// by its x workgroup width, not all three axes. Empty regions keep an extent of
/// zero; member entry strings are copied verbatim, including empty ones. Member lookup
/// uses the first kernel unit with the requested function ID; duplicate units are not
/// diagnosed. Resource and dimension rows are copied from that same selected unit.
///
/// # Errors
///
/// Returns `AbsentRegionRecord` when `index` is outside `boundary_calls`, or
/// `AbsentMemberEntry` when a member ID has no device kernel unit. The current
/// implementation does not return `AbsentDispatchExtent`.
///
/// # Panics
///
/// In overflow-checking builds, `index + 1` or the first member's x-axis coverage
/// multiplication can panic on overflow. Callers must keep both values representable.
pub fn derive_region_preparation_facts(
    partition: &HostPartition,
    index: usize,
) -> Result<RegionPreparationFacts, CompletenessError> {
    derive_with_index(partition, index, &PreparationIndex::new(partition))
}

fn derive_with_index(
    partition: &HostPartition,
    index: usize,
    lookup: &PreparationIndex<'_>,
) -> Result<RegionPreparationFacts, CompletenessError> {
    let region = u32::try_from(index + 1).unwrap_or(u32::MAX);
    let call = partition
        .boundary_calls
        .get(index)
        .ok_or(CompletenessError::AbsentRegionRecord { region })?;
    let mut members = Vec::with_capacity(call.region.kernels.len());
    let mut resources = Vec::new();
    let mut dimensions = Vec::new();
    let mut dispatch_extent = 0;
    for (position, &kernel) in call.region.kernels.iter().enumerate() {
        let unit = lookup
            .kernels
            .get(&kernel)
            .ok_or(CompletenessError::AbsentMemberEntry { region, kernel })?;
        members.push(MemberKernel {
            kernel,
            entry: unit.entry.clone(),
        });
        for resource in &unit.resources {
            resources.push(PreparedResourceFact {
                kernel,
                buffer: resource.buffer.id.0,
                role: resource.buffer.role.into(),
                group: resource.binding.group,
                binding: resource.binding.binding,
                element_count: resource.version.element_count,
                element_type: resource.version.element_ty.semantic_id().0,
            });
        }
        dimensions.push(LaunchDimensionFact {
            kernel: kernel.0,
            workgroup: (
                u64::from(unit.launch.workgroup.x),
                u64::from(unit.launch.workgroup.y),
                u64::from(unit.launch.workgroup.z),
            ),
            dispatch: (
                unit.launch.dispatch_size.x,
                unit.launch.dispatch_size.y,
                unit.launch.dispatch_size.z,
            ),
            workgroup_count: (
                unit.launch.workgroup_count.x,
                unit.launch.workgroup_count.y,
                unit.launch.workgroup_count.z,
            ),
        });
        if position == 0 {
            // The direct-call argument describes the first member's x coverage,
            // while full per-member geometry remains available in `dimensions`.
            dispatch_extent = unit.launch.workgroup_count.x * u64::from(unit.launch.workgroup.x);
        }
    }
    let declared_observations = lookup.observations(&call.region.kernels);
    Ok(RegionPreparationFacts {
        region,
        argument_layout: RegionArgumentLayout { dispatch_extent },
        members,
        resources,
        dimensions,
        declared_observations,
    })
}

/// Cross-check preparation facts for every boundary call, in partition order.
///
/// The inputs must come from the same partition snapshot. Success returns the
/// same projections as `derive_region_preparation_facts`, not packet symbols or
/// loaded device objects. A partition with no boundary calls returns an empty vector.
///
/// Checks record member order and callsite presence, host-call member/layout equality,
/// a nonempty emitted symbol, and reflection containing every required binding number.
/// Only the first row matching a region/entry is used. Extra rows and reflected
/// bindings are permitted. Callsite contents, host-call bindings/failure/effect fields,
/// resource names/groups/types, symbol resolvability, and dimension validity are not
/// compared. Consequently this is not a substitute for packet integrity or legality
/// validation, nor a proof that every preparation-relevant field agrees.
///
/// # Errors
///
/// Returns the first `CompletenessError` from derivation or these cross-checks; no
/// partial bundle vector is returned. Within each boundary call, derivation runs
/// first, then record membership/callsite checks, then host-call comparisons, then
/// symbol/reflection checks in member order. A missing later member can therefore
/// precede an inconsistent record for that region in the reported error.
///
/// # Panics
///
/// Has the arithmetic overflow preconditions of `derive_region_preparation_facts`.
pub fn check_preparation_completeness(
    partition: &HostPartition,
    record: &PartitionRecord,
    calls: &[HostDeviceCall],
    packet: &ArtifactPacketFacts,
) -> Result<Vec<RegionPreparationFacts>, CompletenessError> {
    let lookup = PreparationIndex::new(partition);
    let mut regions = HashMap::new();
    for row in &record.regions {
        regions.entry(row.region).or_insert(row);
    }
    let callsites: HashSet<_> = record.callsites.iter().map(|row| row.region).collect();
    let mut call_rows = HashMap::new();
    for row in calls {
        call_rows.entry(row.region).or_insert(row);
    }
    let mut symbols = HashMap::new();
    for row in &packet.entrypoint_symbols {
        symbols.entry(row.entry.as_str()).or_insert(row);
    }
    let mut reflections = HashMap::new();
    for row in &packet.reflected_kernels {
        reflections.entry(row.entry.as_str()).or_insert_with(|| {
            row.resources
                .iter()
                .map(|r| r.binding)
                .collect::<HashSet<_>>()
        });
    }
    let mut bundles = Vec::with_capacity(partition.boundary_calls.len());
    for (index, call) in partition.boundary_calls.iter().enumerate() {
        let region = u32::try_from(index + 1).unwrap_or(u32::MAX);
        let bundle = derive_with_index(partition, index, &lookup)?;

        // Compare independent recorded membership before trusting packet entry
        // facts; a well-formed packet for another partition is not sufficient.
        let record_region = regions
            .get(&region)
            .ok_or(CompletenessError::AbsentRegionRecord { region })?;
        if record_region.member_kernels != call.region.kernels {
            return Err(CompletenessError::RegionRecordMismatch { region });
        }
        if !callsites.contains(&region) {
            return Err(CompletenessError::AbsentCallsite { region });
        }

        let call_row = call_rows
            .get(&region)
            .ok_or(CompletenessError::AbsentHostDeviceCall { region })?;
        if call_row.members != bundle.members {
            return Err(CompletenessError::HostDeviceCallMismatch {
                region,
                detail: "member kernel/entrypoint identities disagree with the derived partition"
                    .to_owned(),
            });
        }
        if call_row.argument_layout != bundle.argument_layout {
            return Err(CompletenessError::HostDeviceCallMismatch {
                region,
                detail: "argument layout disagrees with the derived partition".to_owned(),
            });
        }

        for member in &bundle.members {
            let symbol = symbols.get(member.entry.as_str()).ok_or_else(|| {
                CompletenessError::AbsentPacketEntrypointSymbol {
                    region,
                    kernel: member.kernel,
                    entry: member.entry.clone(),
                }
            })?;
            if symbol.symbol.is_empty() {
                return Err(CompletenessError::AbsentPacketEntrypointSymbol {
                    region,
                    kernel: member.kernel,
                    entry: member.entry.clone(),
                });
            }
            let reflected = reflections.get(member.entry.as_str()).ok_or_else(|| {
                CompletenessError::AbsentPacketReflectionRow {
                    region,
                    kernel: member.kernel,
                    entry: member.entry.clone(),
                }
            })?;
            // This is intentionally a coverage test, not vector equality. The
            // adapter exposes no group/type information and names are descriptive.
            // One reflected number can satisfy repeated declarations; this cannot
            // establish binding uniqueness or distinguish groups sharing a number.
            if !lookup.kernels[&member.kernel]
                .resources
                .iter()
                .all(|resource| reflected.contains(&resource.binding.binding))
            {
                return Err(CompletenessError::PacketReflectionMismatch {
                    region,
                    kernel: member.kernel,
                    entry: member.entry.clone(),
                });
            }
        }
        bundles.push(bundle);
    }
    Ok(bundles)
}

#[cfg(test)]
#[path = "artifact_completeness_test.rs"]
mod tests;
