//! Field-ordered encoding of a logical distributed plan for identity hashing.
//!
//! [`encode_logical_plan`] borrows the records in `distributed::types` and returns owned bytes;
//! `radix-mir-fmir` hashes them separately from device-program and artifact bytes. The stream
//! starts with a magic header and encoding revision, then the plan version, placement,
//! partitions, operations, and graph completion boundary. Integers are little-endian, list
//! lengths are `u64`, and enum/option tags are single bytes.
//!
//! Canonical means fixed field encoding, not normalization: all vector order and duplicates are
//! preserved, even for lists that represent sets. Callers must establish validation, ordering,
//! and coherent ID namespaces before comparing identities. MIR types encode numeric semantic
//! and optional layout IDs, not arena contents; equivalent types in unrelated arenas need not
//! encode alike. This module has no decoder or validation gate, emits no diagnostics, and uses
//! host allocations only, with no files, devices, or processes.

use crate::distributed::types::{
    CollectiveKind, DistributedExecutionPlan, ExecutionCommitBoundary, ExecutionOperation,
    PlacementConstraint, PlacementContract, PlacementObjective, TransferDirection, TransportPath,
};
use radix_mir::layout::MirTensorStorageLayout;

/// Eight-byte `RDXLPLAN` prefix emitted before the encoding revision.
///
/// This identifies the byte domain, not a validated plan; no decoder is provided here.
pub const CANONICAL_MAGIC: &[u8; 8] = b"RDXLPLAN";

/// Byte-format revision emitted after [`CANONICAL_MAGIC`].
///
/// Incompatible changes to fields, order, widths, or tags require a new revision. This is
/// separate from the plan model's [`crate::distributed::LOGICAL_PLAN_VERSION`].
pub const CANONICAL_REVISION: u8 = 1;

/// Encode one logical plan as the canonical byte string.
///
/// The same stored fields produce the same bytes, including list order and duplicate entries.
/// Nothing is sorted, rejected, or resolved through a type table: even unsupported plan versions
/// and inconsistent references are encoded verbatim. Validation belongs to
/// [`DistributedExecutionPlan::validate`], not hashing.
///
/// Allocates the output and temporary ID vectors; the input is unchanged. Semantic and layout
/// IDs must already use the namespace intended for the digest. FMIR identity callers use the
/// wire-reconstructed plan, whose element-type handles can differ from producer-local IDs.
/// Incompatible byte-format changes require a new [`CANONICAL_REVISION`]; the plan shape version
/// remains a separate field.
#[must_use]
pub fn encode_logical_plan(plan: &DistributedExecutionPlan) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(CANONICAL_MAGIC);
    bytes.push(CANONICAL_REVISION);

    // Plan version.
    write_u32(&mut bytes, plan.version.0);

    // Preserve declared list order: silently sorting here would hide differences in the
    // records whose identity the caller asked to hash.
    write_count(&mut bytes, plan.declared_placement.placements.len());
    for placement in &plan.declared_placement.placements {
        write_u32(&mut bytes, placement.value.0);
        write_contract(&mut bytes, &placement.contract);
    }
    write_count(&mut bytes, plan.declared_placement.constraints.len());
    for constraint in &plan.declared_placement.constraints {
        match constraint {
            PlacementConstraint::PartitionBudgetBytes {
                partition,
                budget_bytes,
            } => {
                bytes.push(0x00);
                write_u32(&mut bytes, partition.0);
                write_u64(&mut bytes, *budget_bytes);
            }
            PlacementConstraint::RequireOwner { value, partition } => {
                bytes.push(0x01);
                write_u32(&mut bytes, value.0);
                write_u32(&mut bytes, partition.0);
            }
        }
    }
    write_count(&mut bytes, plan.declared_placement.objectives.len());
    for objective in &plan.declared_placement.objectives {
        match objective {
            PlacementObjective::MinimizeTransferBytes => bytes.push(0x00),
            PlacementObjective::MaximizeOwnerAffinity => bytes.push(0x01),
        }
    }

    // Producer ordering is retained, including kernel indices in the program index space.
    write_count(&mut bytes, plan.partitions.len());
    for partition in &plan.partitions {
        write_u32(&mut bytes, partition.id.0);
        write_count(&mut bytes, partition.kernels.len());
        for kernel in &partition.kernels {
            write_u64(&mut bytes, *kernel as u64);
        }
        write_u32_list(
            &mut bytes,
            &partition.launches.iter().map(|id| id.0).collect::<Vec<_>>(),
        );
        write_u32_list(
            &mut bytes,
            &partition.buffers.iter().map(|id| id.0).collect::<Vec<_>>(),
        );
        write_count(&mut bytes, partition.results.len());
        for result in &partition.results {
            write_u32(&mut bytes, result.buffer.0);
            write_u32(&mut bytes, result.version);
            write_u32(&mut bytes, result.produced_by.0);
        }
        write_count(&mut bytes, partition.placements.len());
        for placement in &partition.placements {
            write_u32(&mut bytes, placement.value.0);
            write_contract(&mut bytes, &placement.contract);
        }
    }

    // Execution graph operations, in plan order.
    write_count(&mut bytes, plan.graph.operations.len());
    for operation in &plan.graph.operations {
        match operation {
            ExecutionOperation::Launch(launch) => {
                bytes.push(0x00);
                write_u32(&mut bytes, launch.launch.0);
                write_u32(&mut bytes, launch.partition.0);
            }
            ExecutionOperation::Transfer(transfer) => {
                bytes.push(0x01);
                write_u32(&mut bytes, transfer.id.0);
                write_u32(&mut bytes, transfer.value.0);
                write_u32(&mut bytes, transfer.source.0);
                write_u32(&mut bytes, transfer.destination.0);
                write_u64(&mut bytes, transfer.byte_count);
                match transfer.direction {
                    TransferDirection::H2D => bytes.push(0x00),
                    TransferDirection::D2H => bytes.push(0x01),
                    TransferDirection::BIDI => bytes.push(0x02),
                }
                write_mir_type(&mut bytes, transfer.element_ty);
                write_storage_layout(&mut bytes, transfer.layout);
                match transfer.path_label {
                    TransportPath::HostStaged => bytes.push(0x00),
                }
                write_u32(&mut bytes, transfer.producer_generation);
                write_u32(&mut bytes, transfer.consumer_generation);
                write_boundary(&mut bytes, &transfer.completion_boundary);
            }
            ExecutionOperation::Collective(collective) => {
                bytes.push(0x02);
                write_u32(&mut bytes, collective.id.0);
                write_u32(&mut bytes, collective.value.0);
                match collective.kind {
                    CollectiveKind::Broadcast => bytes.push(0x00),
                }
                write_u32(&mut bytes, collective.source.0);
                write_u32_list(
                    &mut bytes,
                    &collective
                        .participants
                        .iter()
                        .map(|id| id.0)
                        .collect::<Vec<_>>(),
                );
                write_u64(&mut bytes, collective.byte_count);
            }
            ExecutionOperation::Barrier(barrier) => {
                bytes.push(0x03);
                write_u32(&mut bytes, barrier.id.0);
                write_u32_list(
                    &mut bytes,
                    &barrier.partitions.iter().map(|id| id.0).collect::<Vec<_>>(),
                );
            }
        }
    }

    // Graph-level declared commit boundary.
    write_boundary(&mut bytes, &plan.graph.commit_boundary);

    bytes
}

/// Tag ownership versus replication; retain replica order rather than treating it as a set.
fn write_contract(bytes: &mut Vec<u8>, contract: &PlacementContract) {
    match contract {
        PlacementContract::Owned { owner } => {
            bytes.push(0x00);
            write_u32(bytes, owner.0);
        }
        PlacementContract::Replicated { primary, replicas } => {
            bytes.push(0x01);
            write_u32(bytes, primary.0);
            write_u32_list(bytes, &replicas.iter().map(|id| id.0).collect::<Vec<_>>());
        }
    }
}

/// Prefix each boundary list separately (barriers before launches), so empty lists and the
/// division between the two ID namespaces remain unambiguous.
fn write_boundary(bytes: &mut Vec<u8>, boundary: &ExecutionCommitBoundary) {
    write_u32_list(
        bytes,
        &boundary.barriers.iter().map(|id| id.0).collect::<Vec<_>>(),
    );
    write_u32_list(
        bytes,
        &boundary.launches.iter().map(|id| id.0).collect::<Vec<_>>(),
    );
}

/// Encode arena-local type/layout handles, not the types or layouts they denote.
/// The option tag distinguishes no layout from a present layout whose numeric ID is zero.
fn write_mir_type(bytes: &mut Vec<u8>, ty: radix_mir::MirType) {
    write_u32(bytes, ty.semantic_id().0);
    match ty.layout_id() {
        None => bytes.push(0x00),
        Some(layout) => {
            bytes.push(0x01);
            write_u32(bytes, layout.0);
        }
    }
}

/// Use fixed storage tags, independent of Rust enum layout or debug spellings.
fn write_storage_layout(bytes: &mut Vec<u8>, layout: MirTensorStorageLayout) {
    match layout {
        MirTensorStorageLayout::HostOwned => bytes.push(0x00),
        MirTensorStorageLayout::DeviceHandle => bytes.push(0x01),
        MirTensorStorageLayout::Sparse => bytes.push(0x02),
    }
}

/// Use a fixed `u64` count rather than the host-dependent width of `usize`.
fn write_count(bytes: &mut Vec<u8>, count: usize) {
    write_u64(bytes, count as u64);
}

/// Write a u32, little-endian.
fn write_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

/// Write a u64, little-endian.
fn write_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

/// Encode the list length even when empty; preserve element order and repeated IDs.
fn write_u32_list(bytes: &mut Vec<u8>, values: &[u32]) {
    write_count(bytes, values.len());
    for value in values {
        write_u32(bytes, *value);
    }
}
