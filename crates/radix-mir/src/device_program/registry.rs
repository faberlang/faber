//! Derived buffer/version access records for a target-neutral device program.
//!
//! `DeviceProgram::buffer_registry` in `program.rs` builds these owned rows by visiting launches
//! and then results. IDs are local to that program; types in version snapshots require its
//! matching MIR tables. Buffer and version order is first encounter, not numeric or temporal
//! version order. Producer/consumer lists preserve resource occurrences and can contain repeats.
//!
//! This module only performs lookups and expands access lists into candidate data-flow pairs.
//! It neither validates the source program nor proves a schedule: loop-carried and persistent-state
//! edges are filtered by the constructor. Unlaunched kernel declarations do not contribute
//! accesses. Empty lists are legitimate for host inputs or result-only references. No device
//! storage allocation, submission, diagnostics, or I/O occurs.

use super::types::{BufferId, BufferIdentity, BufferVersion, LaunchId};

/// Owned buffer/version access records derived by
/// [`crate::device_program::DeviceProgram::buffer_registry`].
///
/// These records describe declared accesses, not allocations or semantic value generations.
/// Public construction and mutation are unchecked; consistency comes from validating the source
/// program. An empty registry means no launched resource or result supplied a buffer reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferRegistry {
    /// Buffer rows in first-reference order when derived from a program.
    ///
    /// Public mutation can introduce duplicate IDs; [`Self::buffer`] returns the first match.
    pub buffers: Vec<RegistryBuffer>,
}

impl BufferRegistry {
    /// Borrow the first row with this program-local buffer ID, or `None` when absent.
    ///
    /// The lookup is linear and does not validate or merge duplicate rows.
    #[must_use]
    pub fn buffer(&self, id: BufferId) -> Option<&RegistryBuffer> {
        self.buffers.iter().find(|entry| entry.identity.id == id)
    }

    /// Enumerate the Cartesian product of writers and readers for each buffer/version row.
    ///
    /// Pairs carry declared identity, never connectivity inferred from names or binding positions.
    /// Equal producer/consumer IDs are omitted because read-write access within one launch is not
    /// an inter-launch dependency. No execution-order test or deduplication is performed: a later
    /// writer can pair with an earlier reader, and repeated accesses can produce repeated pairs.
    /// The constructor filters these candidates before creating semantic dependencies.
    ///
    /// Output order follows buffer rows, version rows, writers, then readers. Empty access lists
    /// contribute no pairs. Cost and output size grow with the product of writer and reader
    /// occurrences per version, not merely the number of launches.
    #[must_use]
    pub fn data_flow_pairs(&self) -> Vec<DataFlowPair> {
        let mut pairs = Vec::new();
        for entry in &self.buffers {
            for version in &entry.versions {
                for &producer in &version.produced_by {
                    for &consumer in &version.consumed_by {
                        if producer != consumer {
                            pairs.push(DataFlowPair {
                                buffer: entry.identity.id,
                                version: version.version.version,
                                producer,
                                consumer,
                            });
                        }
                    }
                }
            }
        }
        pairs
    }
}

/// One buffer's retained identity and encountered content versions.
///
/// A derived row keeps the first identity snapshot; consistency is established by program
/// validation, not by constructing or reading this record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistryBuffer {
    /// The buffer's program-level identity facts.
    pub identity: BufferIdentity,
    /// Content-version snapshots in first-reference order, not sorted by version number.
    /// Empty until a resource or result supplies a version.
    pub versions: Vec<RegistryVersion>,
}

/// One content-version snapshot with the launches that access it.
///
/// Lists record slot occurrences, not unique launch sets. Result declarations add snapshots but
/// do not themselves add accesses; consequently a result-only row has both lists empty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistryVersion {
    /// The content version and its shape.
    pub version: BufferVersion,
    /// One launch ID per write or read-write resource occurrence, in launch/resource order.
    /// Empty for a version with no recorded device writer.
    pub produced_by: Vec<LaunchId>,
    /// One launch ID per read or read-write resource occurrence, in launch/resource order.
    /// Empty for a version with no recorded device reader.
    pub consumed_by: Vec<LaunchId>,
}

/// Candidate inter-launch flow for one buffer/version key.
///
/// [`BufferRegistry::data_flow_pairs`] supplies distinct writer and reader IDs, but does not prove
/// that the writer precedes the reader. These IDs refer to launches, not kernel-vector indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DataFlowPair {
    /// Buffer whose content flows between the two launches.
    pub buffer: BufferId,
    /// Nonzero content-version key in a validated program; not a semantic generation number.
    pub version: u32,
    /// Launch that writes the version.
    pub producer: LaunchId,
    /// Launch that reads the version.
    pub consumer: LaunchId,
}
