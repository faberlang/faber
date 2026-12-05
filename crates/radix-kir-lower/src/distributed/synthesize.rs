//! Wrap a single-device semantic program in a one-partition logical plan.
//!
//! [`synthesize`] borrows a `DeviceProgram` and copies its kernel indices, launch IDs, registry
//! buffer IDs, and result triples into partition zero. The graph contains launch operations only:
//! no transfers, collectives, barriers, or ownership declarations are invented. Result producers
//! still form the graph's launch-only completion boundary.
//!
//! This is construction, not admission: invalid references remain invalid, and callers must keep
//! the source program and its type/semantic tables available. Unlike placement-based `derive`,
//! even an empty program produces one partition. The constructor returns owned records without
//! diagnostics, I/O, physical device assignment, or device work; plan-local checks live in
//! `distributed::validate` and byte encoding in `distributed::canonical`.

use crate::device_program::{DeviceProgram, LaunchId};
use crate::distributed::types::{
    DeclaredPlacement, DeviceProgramPartition, DistributedExecutionGraph, DistributedExecutionPlan,
    ExecutionCommitBoundary, ExecutionOperation, LOGICAL_PLAN_VERSION, LaunchOperation,
    PartitionId, PlanVersion, ResultRef,
};

/// The single logical partition of an N=1 synthesized plan: rank 0. There is
/// exactly one partition, so this constant is the whole partition universe.
const N1_PARTITION: PartitionId = PartitionId(0);

/// Synthesize the N=1 logical plan from a single-device program.
///
/// The resulting plan has:
/// - exactly one [`DeviceProgramPartition`] (`PartitionId(0)`) covering the
///   program's kernels, launches, buffers, and results;
/// - Launch operations only — zero Transfer, Collective, or Barrier;
/// - empty declared placement (no invented ownership facts or objectives);
/// - [`LOGICAL_PLAN_VERSION`].
///
/// Launches and results retain source order; buffers are sorted by ID; kernels include every
/// source kernel, even unlaunched ones. The commit boundary has no barriers and deduplicates
/// result-producing launches in first-result order. An empty program still yields partition zero
/// with empty membership and graph lists.
///
/// Identical input yields an identical plan. The source is unchanged, and no validation is run:
/// invalid source launch-to-kernel associations or result producers are not diagnosed.
#[must_use]
pub fn synthesize(program: &DeviceProgram) -> DistributedExecutionPlan {
    let kernels: Vec<usize> = (0..program.kernels.len()).collect();
    let launches: Vec<LaunchId> = program.launches.iter().map(|launch| launch.id).collect();

    let mut buffers: Vec<_> = program
        .buffer_registry()
        .buffers
        .iter()
        .map(|entry| entry.identity.id)
        .collect();
    buffers.sort_unstable();

    let results: Vec<ResultRef> = program
        .results
        .iter()
        .map(|result| ResultRef {
            buffer: result.buffer.id,
            version: result.version.version,
            produced_by: result.produced_by,
        })
        .collect();

    let partition = DeviceProgramPartition {
        id: N1_PARTITION,
        kernels,
        launches,
        buffers,
        results,
        placements: Vec::new(),
    };

    let operations: Vec<ExecutionOperation> = program
        .launches
        .iter()
        .map(|launch| {
            ExecutionOperation::Launch(LaunchOperation {
                launch: launch.id,
                partition: N1_PARTITION,
            })
        })
        .collect();

    // A local-only plan needs no communication barrier, but declared results still depend on
    // their producing launches. Do not replace this boundary with every launch in the program.
    let mut boundary_launches: Vec<LaunchId> = Vec::new();
    for result in &program.results {
        if !boundary_launches.contains(&result.produced_by) {
            boundary_launches.push(result.produced_by);
        }
    }

    let graph = DistributedExecutionGraph {
        operations,
        commit_boundary: ExecutionCommitBoundary {
            barriers: Vec::new(),
            launches: boundary_launches,
        },
    };

    DistributedExecutionPlan::assemble(
        DeclaredPlacement::default(),
        vec![partition],
        graph,
        PlanVersion(LOGICAL_PLAN_VERSION),
    )
}

#[cfg(test)]
#[path = "synthesize_test.rs"]
mod synthesize_tests;
