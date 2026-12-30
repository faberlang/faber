//! Typed, versioned device worker messages and admission checks.

use serde::{
    Deserialize, Deserializer, Serialize,
    de::{SeqAccess, Visitor},
};
use std::{fmt, marker::PhantomData};

pub const PROTOCOL_VERSION: u16 = 2;
pub const ARTIFACT_ABI: u16 = 2;
pub const MAX_CHUNK_BYTES: usize = 1024 * 1024;
pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_ARTIFACT_BYTES: u64 = 256 * 1024 * 1024;
pub const MAX_COLLECTION_ITEMS: usize = 16_384;
pub const MAX_ENTRY_NAME_BYTES: usize = 1024;

/// Feature bit advertising asynchronous GPU command execution (`AllocZeroed`,
/// `ClearRange`, `SubmitGpuBatch`, `Sync`, `LocalPeerCopy`).
pub const FEATURE_GPU_ASYNC: u64 = 1 << 0;
/// Feature bit advertising single-hop multi-destination peer fan-out
/// (`BeginBroadcastPeer` / `PeerBroadcastChunk`).
pub const FEATURE_PEER_FANOUT: u64 = 1 << 1;
/// Feature bit advertising autonomous multi-step worker-side collective execution
/// (`BeginCollectivePlan`).
pub const FEATURE_AXIS_COLLECTIVE: u64 = 1 << 2;
/// Feature bit advertising a recursive sub-cluster controller endpoint
/// (`AllocSlabWindow`, `SubmitSubSpan`).
pub const FEATURE_SUBCLUSTER: u64 = 1 << 3;

macro_rules! id {
    ($($name:ident($inner:ty)),* $(,)?) => {$ (
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        pub struct $name(pub $inner);
    )*};
}
id!(
    JobId([u8; 16]),
    SessionId([u8; 16]),
    WorkerId(u64),
    Incarnation([u8; 16]),
    RequestId(u64),
    CompletionId(u64),
    ArtifactId(u64),
    Version(u64),
    Digest([u8; 32])
);

impl Digest {
    pub fn of(bytes: &[u8]) -> Self {
        Self(handroll::sha256(bytes))
    }

    /// Stream SHA-256 of `path` using the hardware-accelerated ring hash provider without
    /// buffering the entire file in memory.
    ///
    /// # Errors
    /// Propagates file open or read errors, or reports an I/O error if the SHA-256 suite is
    /// unavailable.
    pub fn of_file(path: &std::path::Path) -> std::io::Result<Self> {
        use std::io::Read as _;
        let mut file = std::fs::File::open(path)?;
        let suite = rustls::crypto::ring::cipher_suite::TLS13_AES_128_GCM_SHA256
            .tls13()
            .ok_or_else(|| std::io::Error::other("TLS 1.3 SHA-256 hash provider unavailable"))?;
        let mut ctx = suite.common.hash_provider.start();
        let mut buf = [0u8; 64 * 1024];
        loop {
            let read = file.read(&mut buf)?;
            if read == 0 {
                break;
            }
            ctx.update(&buf[..read]);
        }
        let output = ctx.finish();
        let bytes: [u8; 32] = output
            .as_ref()
            .try_into()
            .map_err(|_| std::io::Error::other("SHA-256 digest length mismatch"))?;
        Ok(Self(bytes))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceClass {
    Cpu,
    Cuda,
    Metal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChannelRole {
    Coordinator,
    Worker,
    Peer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Identity {
    pub worker: WorkerId,
    pub incarnation: Incarnation,
    pub role: ChannelRole,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteHandle {
    pub worker: WorkerId,
    pub incarnation: Incarnation,
    pub id: u64,
    pub generation: u64,
}

/// Half-open global element range, encoded without a platform-sized integer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlobalRange {
    pub start: u64,
    pub len: u64,
}

impl GlobalRange {
    /// # Errors
    /// Rejects an overflowing range endpoint.
    pub fn end(self) -> Result<u64, ProtocolError> {
        self.start.checked_add(self.len).ok_or(ProtocolError::Range)
    }
    /// # Errors
    /// Rejects an overflowing endpoint in either range.
    pub fn contains(self, other: Self) -> Result<bool, ProtocolError> {
        let self_end = self.end()?;
        let other_end = other.end()?;
        Ok(other.start >= self.start && other_end <= self_end)
    }
}

/// Global lanes execute against a private allocation window, including any halo.
/// `allocation_origin` is the global element represented by allocation element zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchWindow {
    pub global: GlobalRange,
    pub allocation_origin: u64,
    pub allocation_len: u64,
}

impl LaunchWindow {
    /// # Errors
    /// Rejects empty lanes, overflow or lanes outside the private allocation window.
    pub fn validate(self) -> Result<(), ProtocolError> {
        if self.global.len == 0
            || !(GlobalRange {
                start: self.allocation_origin,
                len: self.allocation_len,
            })
            .contains(self.global)?
        {
            return Err(ProtocolError::Range);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    pub max_frame_bytes: u32,
    pub max_chunk_bytes: u32,
    pub max_artifact_bytes: u64,
    pub max_inflight_bytes: u64,
    pub max_inflight_commands: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_frame_bytes: 16 * 1024 * 1024,
            max_chunk_bytes: 1024 * 1024,
            max_artifact_bytes: MAX_ARTIFACT_BYTES,
            max_inflight_bytes: 64 * 1024 * 1024,
            max_inflight_commands: 1024,
        }
    }
}

impl Limits {
    /// # Errors
    /// Rejects zero budgets or limits exceeding the protocol's hard ceilings.
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.max_frame_bytes == 0
            || u64::from(self.max_frame_bytes) > MAX_FRAME_BYTES as u64
            || self.max_chunk_bytes == 0
            || u64::from(self.max_chunk_bytes) > MAX_CHUNK_BYTES as u64
            || self.max_chunk_bytes >= self.max_frame_bytes
            || self.max_artifact_bytes == 0
            || self.max_artifact_bytes > MAX_ARTIFACT_BYTES
            || self.max_inflight_bytes == 0
            || self.max_inflight_commands == 0
            || self.max_inflight_commands as usize > MAX_COLLECTION_ITEMS
        {
            return Err(ProtocolError::Budget);
        }
        Ok(())
    }
}

/// Per-partition hardware metadata reported by a worker during admission so the
/// coordinator can construct honest `VirtualDevice::worker_endpoint` entries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionDescriptor {
    pub id: u32,
    pub memory_bytes: u64,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub sm_count: u32,
    pub max_threads_per_workgroup: u32,
    pub shared_memory_min_bytes: u32,
    pub shared_memory_max_bytes: u32,
    pub collective_width: u32,
    pub unified_memory: bool,
    pub supports_fp16: bool,
    pub supports_bf16: bool,
    pub supports_fp64: bool,
}

impl PartitionDescriptor {
    /// # Errors
    /// Rejects zero memory/workgroup/collective bounds or inverted shared-memory limits.
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.memory_bytes == 0
            || self.max_threads_per_workgroup == 0
            || self.collective_width == 0
            || self.shared_memory_min_bytes > self.shared_memory_max_bytes
        {
            return Err(ProtocolError::Budget);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Admission {
    pub protocol: u16,
    pub artifact_abi: u16,
    pub build: Digest,
    pub identity: Identity,
    pub device: DeviceClass,
    pub partitions: u32,
    pub memory_bytes: u64,
    pub threads: u32,
    /// Required launch/footprint capabilities. Unknown bits fail closed.
    pub features: u64,
    pub limits: Limits,
    /// Per-partition hardware capabilities reported by GPU/multi-partition workers.
    #[serde(deserialize_with = "bounded_vec")]
    pub partition_descriptors: Vec<PartitionDescriptor>,
    /// Intra-worker `(source_partition, destination_partition)` pairs probed as `HostStaged`
    /// rather than direct device-to-device P2P. Empty on full-mesh `NVLink` or single-GPU workers.
    #[serde(default, deserialize_with = "bounded_vec")]
    pub non_peer_pairs: Vec<(u32, u32)>,
}

impl Admission {
    /// # Errors
    /// Rejects malformed limits, invalid/duplicate partition descriptors, or malformed non-peer pairs.
    pub fn validate_self(&self) -> Result<(), ProtocolError> {
        self.limits.validate()?;
        if self.partition_descriptors.len() > MAX_COLLECTION_ITEMS
            || self.non_peer_pairs.len() > MAX_COLLECTION_ITEMS
        {
            return Err(ProtocolError::Budget);
        }
        let is_subcluster = (self.features & FEATURE_SUBCLUSTER) != 0;
        let requires_descriptors =
            self.device != DeviceClass::Cpu && self.identity.role == ChannelRole::Worker;
        let descriptor_count_valid = if is_subcluster {
            self.partition_descriptors.len() == 1
                || self.partition_descriptors.len() == self.partitions as usize
        } else {
            self.partition_descriptors.len() == self.partitions as usize
        };
        if (requires_descriptors || !self.partition_descriptors.is_empty())
            && !descriptor_count_valid
        {
            return Err(ProtocolError::Budget);
        }
        let mut seen = std::collections::BTreeSet::new();
        for descriptor in &self.partition_descriptors {
            descriptor.validate()?;
            if !seen.insert(descriptor.id) {
                return Err(ProtocolError::Duplicate);
            }
        }
        let mut seen_pairs = std::collections::BTreeSet::new();
        for &(src, dst) in &self.non_peer_pairs {
            if src == dst {
                return Err(ProtocolError::Malformed);
            }
            if !self.partition_descriptors.is_empty()
                && (!seen.contains(&src) || !seen.contains(&dst))
            {
                return Err(ProtocolError::Malformed);
            }
            if !seen_pairs.insert((src, dst)) {
                return Err(ProtocolError::Duplicate);
            }
        }
        Ok(())
    }

    /// # Errors
    /// Rejects incompatible versions/build/device/features or requests exceeding available budgets.
    pub fn validate_against(&self, available: &Self) -> Result<(), ProtocolError> {
        self.validate_self()?;
        available.validate_self()?;
        if self.protocol != PROTOCOL_VERSION
            || self.protocol != available.protocol
            || self.artifact_abi != ARTIFACT_ABI
            || self.artifact_abi != available.artifact_abi
        {
            return Err(ProtocolError::Version);
        }
        if self.build != available.build {
            return Err(ProtocolError::Build);
        }
        if self.device != available.device {
            return Err(ProtocolError::Device);
        }
        let threads_invalid = match self.device {
            DeviceClass::Cpu => self.threads == 0 || self.threads > available.threads,
            DeviceClass::Cuda | DeviceClass::Metal => {
                available.threads > 0 && self.threads > available.threads
            }
        };
        if self.partitions == 0
            || self.partitions > available.partitions
            || self.memory_bytes == 0
            || self.memory_bytes > available.memory_bytes
            || threads_invalid
            || self.limits.max_frame_bytes > available.limits.max_frame_bytes
            || self.limits.max_chunk_bytes > available.limits.max_chunk_bytes
            || self.limits.max_artifact_bytes > available.limits.max_artifact_bytes
            || self.limits.max_inflight_bytes > available.limits.max_inflight_bytes
            || self.limits.max_inflight_commands > available.limits.max_inflight_commands
        {
            return Err(ProtocolError::Budget);
        }
        if self.features & !available.features != 0 {
            return Err(ProtocolError::Capability);
        }
        Ok(())
    }
}

/// Kind of prepared executable artifact carried over the wire.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArtifactKind {
    /// Portable CPU binary image.
    #[default]
    CpuImage,
    /// Portable GPU module source text (PTX or MSL) with sorted entry names.
    ModuleSource,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactSpec {
    pub id: ArtifactId,
    pub abi: u16,
    pub kind: ArtifactKind,
    pub bytes: u64,
    pub digest: Digest,
    /// Sorted, unique declared entry names for [`ArtifactKind::ModuleSource`].
    #[serde(deserialize_with = "bounded_vec")]
    pub entries: Vec<String>,
}

impl ArtifactSpec {
    /// # Errors
    /// Rejects ABI mismatch, over-budget byte counts, or malformed entry lists.
    pub fn validate(&self, limits: &Limits) -> Result<(), ProtocolError> {
        if self.abi != ARTIFACT_ABI {
            return Err(ProtocolError::Version);
        }
        if self.bytes == 0 || self.bytes > limits.max_artifact_bytes {
            return Err(ProtocolError::Budget);
        }
        match self.kind {
            ArtifactKind::CpuImage => {
                if !self.entries.is_empty() {
                    return Err(ProtocolError::Malformed);
                }
            }
            ArtifactKind::ModuleSource => {
                if self.entries.is_empty() || self.entries.len() > MAX_COLLECTION_ITEMS {
                    return Err(ProtocolError::Budget);
                }
                for (index, entry) in self.entries.iter().enumerate() {
                    if entry.is_empty() || entry.len() > MAX_ENTRY_NAME_BYTES {
                        return Err(ProtocolError::Malformed);
                    }
                    if index > 0 && self.entries[index - 1] >= *entry {
                        return Err(ProtocolError::Malformed);
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferBinding {
    pub slot: u32,
    pub handle: RemoteHandle,
    pub byte_offset: u64,
    pub byte_len: u64,
    /// Full source-visible buffer size; independent of the private physical window.
    pub logical_bytes: u64,
    /// Global byte represented by the first byte of this binding's private window.
    pub origin_bytes: u64,
    pub version: Version,
    pub writable: bool,
    /// Verified written byte range relative to this physical binding; never inferred from shape.
    pub write_bytes: Option<GlobalRange>,
    /// Version published for verified written bytes after successful completion.
    pub write_version: Version,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InlineBinding {
    pub slot: u32,
    #[serde(deserialize_with = "bounded_bytes")]
    pub data: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Launch {
    pub artifact: ArtifactId,
    pub entry: u32,
    pub logical_call: u64,
    pub partition: u32,
    pub window: LaunchWindow,
    #[serde(deserialize_with = "bounded_vec")]
    pub bindings: Vec<BufferBinding>,
    /// Slot-addressed scalar ABI bytes, not native values or addresses.
    #[serde(deserialize_with = "bounded_vec")]
    pub scalars: Vec<InlineBinding>,
    #[serde(deserialize_with = "bounded_vec")]
    pub waits: Vec<CompletionId>,
    pub completion: CompletionId,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerRange {
    pub source: RemoteHandle,
    pub destination: RemoteHandle,
    pub source_byte_offset: u64,
    pub destination_byte_offset: u64,
    pub bytes: u64,
    pub version: Version,
    pub produced: CompletionId,
    #[serde(deserialize_with = "bounded_vec")]
    pub consumers: Vec<CompletionId>,
    pub completion: CompletionId,
}

/// One argument to an asynchronous GPU kernel launch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuArg {
    Buffer {
        handle: RemoteHandle,
        offset_bytes: u64,
        span_bytes: u64,
        /// Optional version stamped onto `[offset_bytes, offset_bytes + span_bytes)`
        /// when this binding is written by the GPU launch.
        #[serde(default)]
        write_version: Option<Version>,
    },
    Bytes(#[serde(deserialize_with = "bounded_bytes")] Vec<u8>),
}

/// One asynchronous GPU kernel launch queued on a partition's device stream.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuLaunch {
    pub artifact: ArtifactId,
    pub entry: String,
    pub logical_call: u64,
    pub partition: u32,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    #[serde(deserialize_with = "bounded_vec")]
    pub args: Vec<GpuArg>,
    #[serde(deserialize_with = "bounded_vec")]
    pub waits: Vec<CompletionId>,
    pub completion: CompletionId,
}

/// One destination buffer slice on a receiving worker for single-hop node fan-out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerTarget {
    pub handle: RemoteHandle,
    pub byte_offset: u64,
}

/// Cross-node peer transfer targeting one or more local partitions on the same
/// destination worker so a single network payload fans out locally over NVLink.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BroadcastPeerRange {
    pub source: RemoteHandle,
    pub source_byte_offset: u64,
    #[serde(deserialize_with = "bounded_vec")]
    pub destinations: Vec<PeerTarget>,
    pub bytes: u64,
    pub version: Version,
    pub produced: CompletionId,
    pub completion: CompletionId,
}

/// One dependency-ordered round inside an autonomous worker-side [`CollectivePlan`].
///
/// The worker waits until every completion in `wait_completions` has finished locally
/// (synchronizing any asynchronous GPU stream that produced them), then snapshots and
/// sends each transfer in `sends` to its destination worker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollectiveStep {
    #[serde(deserialize_with = "bounded_vec")]
    pub wait_completions: Vec<CompletionId>,
    #[serde(deserialize_with = "bounded_vec")]
    pub sends: Vec<BroadcastPeerRange>,
}

/// Multi-step collective program executed autonomously by one worker without per-round
/// coordinator round trips.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollectivePlan {
    pub completion: CompletionId,
    #[serde(deserialize_with = "bounded_vec")]
    pub steps: Vec<CollectiveStep>,
    #[serde(deserialize_with = "bounded_vec")]
    pub final_waits: Vec<CompletionId>,
}

/// Wire mirror of `radix_device_core::runtime::InlineWord`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireInlineWord {
    pub argument: u32,
    pub offset_bytes: u32,
}

/// Wire mirror of `radix_device_core::runtime::SlabSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireSlabSpec {
    pub row_bytes: u64,
    pub align_rows: u64,
    pub halo_bytes: u64,
}

/// Wire mirror of `radix_device_core::runtime::UnitExtent`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WireUnitExtent {
    Whole,
    Clipped(u64),
    Mirrored(u64),
    Tiled {
        rows: u64,
        columns: u64,
        stride_bytes: u64,
        total: u64,
    },
}

/// Wire mirror of `radix_device_core::runtime::UnitWrite`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireUnitWrite {
    pub argument: u32,
    pub base_bytes: u64,
    pub bytes_per_unit: u64,
    pub extent: WireUnitExtent,
}

/// Wire mirror of `radix_device_core::runtime::BindingWriteRange`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireBindingWriteRange {
    pub argument: u32,
    pub offset_bytes: u64,
    pub len_bytes: u64,
}

/// Wire mirror of `radix_device_core::runtime::SlabReadWindow`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WireSlabReadWindow {
    LocalHalo {
        bytes_per_unit: u64,
        before_bytes: u64,
        after_bytes: u64,
        align_units: u64,
    },
    ExplicitGather {
        offset_bytes: u64,
        len_bytes: u64,
    },
}

/// Wire mirror of `radix_device_core::runtime::SlabBinding`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireSlabBinding {
    pub argument: u32,
    pub origin_argument: WireInlineWord,
    pub element_bytes: u64,
    pub local_stride: u64,
    pub read_window: Option<WireSlabReadWindow>,
}

/// Wire mirror of `radix_device_core::runtime::SpanFallback`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WireSpanFallback {
    WritesNotLaneLocal,
    Recipe,
    Staged,
    NoLaneRange,
    NotLinear,
    Unstated,
}

/// Wire mirror of `radix_device_core::runtime::LaunchSpan` dispatched to a recursive
/// sub-cluster controller.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WireLaunchSpan {
    Split {
        lane_range_arg: WireInlineWord,
        lanes: u64,
        #[serde(deserialize_with = "bounded_vec")]
        own_writes: Vec<WireUnitWrite>,
        #[serde(deserialize_with = "bounded_vec")]
        min_nonzero_u32: Vec<u32>,
        #[serde(deserialize_with = "bounded_vec")]
        fault_records: Vec<u32>,
        #[serde(deserialize_with = "bounded_vec")]
        slab_bindings: Vec<WireSlabBinding>,
    },
    SplitWorkgroups {
        range_arg: WireInlineWord,
        workgroups_per_unit: u32,
        #[serde(deserialize_with = "bounded_vec")]
        own_writes: Vec<WireUnitWrite>,
        #[serde(deserialize_with = "bounded_vec")]
        min_nonzero_u32: Vec<u32>,
        #[serde(deserialize_with = "bounded_vec")]
        slab_bindings: Vec<WireSlabBinding>,
    },
    Replicate,
    First {
        #[serde(deserialize_with = "bounded_vec")]
        written: Vec<WireBindingWriteRange>,
        #[serde(deserialize_with = "bounded_vec")]
        local: Vec<u32>,
        reason: WireSpanFallback,
    },
}

/// One recursive sub-span launch dispatched from a parent coordinator/controller to a
/// child sub-cluster controller.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubSpanLaunch {
    pub artifact: ArtifactId,
    pub entry: String,
    pub logical_call: u64,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    #[serde(deserialize_with = "bounded_vec")]
    pub args: Vec<GpuArg>,
    pub span: WireLaunchSpan,
    pub unit_start: u64,
    pub unit_end: u64,
    pub completion: CompletionId,
}

pub const LAUNCH_LOG_BOUND: usize = 4096;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionStats {
    pub partition: u32,
    pub configured_threads: u64,
    pub runtime_threads: u64,
    #[serde(deserialize_with = "bounded_vec")]
    pub worker_priorities: Vec<String>,
    pub allocated_bytes: u64,
    pub peak_allocated_bytes: u64,
    pub allocation_calls: u64,
    pub release_calls: u64,
    pub completed_launches: u64,
    pub gpu_busy_ns: u64,
    pub gpu_launch_count: u64,
    pub timed_launch_count: u64,
    pub untimed_launch_count: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntryGpuTiming {
    pub partition: u32,
    pub entry: String,
    pub launches: u64,
    pub timed_launches: u64,
    pub gpu_busy_ns: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchRecord {
    pub partition: u32,
    pub entry: String,
    pub logical_call: u64,
    pub range: GlobalRange,
    pub completion: CompletionId,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntryStats {
    pub partition: u32,
    pub entry: String,
    pub completed_launches: u64,
    pub completed_lanes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerStats {
    pub worker: WorkerId,
    pub incarnation: Incarnation,
    pub process_id: u32,
    pub configured_threads: u64,
    pub runtime_threads: u64,
    pub resource_bytes: u64,
    pub peak_resource_bytes: u64,
    pub allocation_calls: u64,
    pub completed_launches: u64,
    pub unlogged_launches: u64,
    pub completed_reductions: u64,
    pub command_submit_count: u64,
    pub blocking_wait_count: u64,
    pub blocking_wait_ns: u64,
    #[serde(deserialize_with = "bounded_vec")]
    pub launches: Vec<LaunchRecord>,
    #[serde(deserialize_with = "bounded_vec")]
    pub partitions: Vec<PartitionStats>,
    #[serde(deserialize_with = "bounded_vec")]
    pub entries: Vec<EntryStats>,
    #[serde(deserialize_with = "bounded_vec")]
    pub entry_gpu: Vec<EntryGpuTiming>,
    pub artifact_bytes: u64,
    pub read_bytes: u64,
    pub write_bytes: u64,
    pub peer_sent_bytes: u64,
    pub peer_received_bytes: u64,
    /// Cumulative outbound peer mTLS handshakes established by this worker's peer pool.
    #[serde(default)]
    pub peer_connections: u64,
    pub local_transfer_bytes: u64,
    pub reduction_bytes: u64,
    /// Aggregated inner-tier span counters reported by recursive sub-cluster controllers.
    #[serde(default)]
    pub sub_span_moved_bytes: u64,
    #[serde(default)]
    pub sub_span_transfers: u64,
    #[serde(default)]
    pub sub_span_peer_bytes: u64,
    #[serde(default)]
    pub sub_span_cluster_peer_bytes: u64,
    #[serde(default)]
    pub sub_span_host_staged_bytes: u64,
    #[serde(default)]
    pub sub_configured_workers: u64,
    #[serde(default)]
    pub sub_global_partitions: u64,
    #[serde(default)]
    pub sub_max_partition_peak_bytes: u64,
    /// Observed peak allocated bytes for each inner leaf partition, in partition order.
    /// Empty when leaf-level peaks are unavailable or unreported; never padded or synthesized.
    #[serde(default, deserialize_with = "bounded_vec")]
    pub sub_leaf_peak_bytes: Vec<u64>,
}

impl WorkerStats {
    /// # Errors
    /// Rejects unbounded collections or inconsistent sub-cluster per-leaf peak cardinality.
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.launches.len() > MAX_COLLECTION_ITEMS
            || self.partitions.len() > MAX_COLLECTION_ITEMS
            || self.entries.len() > MAX_COLLECTION_ITEMS
            || self.entry_gpu.len() > MAX_COLLECTION_ITEMS
            || self.sub_leaf_peak_bytes.len() > MAX_COLLECTION_ITEMS
        {
            return Err(ProtocolError::Budget);
        }
        if !self.sub_leaf_peak_bytes.is_empty()
            && self.sub_global_partitions != self.sub_leaf_peak_bytes.len() as u64
        {
            return Err(ProtocolError::Malformed);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Message {
    Admit(Admission),
    Admitted(Admission),
    Prepare(ArtifactSpec),
    ArtifactChunk {
        artifact: ArtifactId,
        offset: u64,
        #[serde(deserialize_with = "bounded_bytes")]
        data: Vec<u8>,
    },
    Prepared {
        artifact: ArtifactId,
    },
    Allocate {
        partition: u32,
        handle: RemoteHandle,
        bytes: u64,
        alignment: u32,
    },
    /// Allocate and zero-initialize a buffer on-device without streaming host zeros.
    AllocZeroed {
        partition: u32,
        handle: RemoteHandle,
        bytes: u64,
        alignment: u32,
    },
    /// Allocate a contiguous slab window across a recursive sub-cluster controller.
    AllocSlabWindow {
        handle: RemoteHandle,
        global_len_bytes: u64,
        spec: WireSlabSpec,
        owned_lo: u64,
        owned_hi: u64,
        extent_lo: u64,
        extent_hi: u64,
        zeroed: bool,
    },
    Allocated {
        handle: RemoteHandle,
    },
    /// Zero a byte range on-device in stream order without streaming host zeros.
    ClearRange {
        handle: RemoteHandle,
        offset: u64,
        bytes: u64,
        version: Version,
    },
    Write {
        handle: RemoteHandle,
        offset: u64,
        version: Version,
        #[serde(deserialize_with = "bounded_bytes")]
        data: Vec<u8>,
        /// `true` on the final chunk of a logical write (clears multi-chunk continuation state).
        last: bool,
        /// `true` when the worker must reply with `Message::Completed` for this chunk.
        #[serde(default)]
        ack: bool,
    },
    Read {
        handle: RemoteHandle,
        offset: u64,
        bytes: u64,
        version: Version,
        after: CompletionId,
    },
    ReduceI32 {
        handle: RemoteHandle,
        offset_bytes: u64,
        elements: u32,
        version: Version,
        after: CompletionId,
        completion: CompletionId,
    },
    ReducedI64 {
        completion: CompletionId,
        value: i64,
    },
    ReadChunk {
        handle: RemoteHandle,
        offset: u64,
        version: Version,
        #[serde(deserialize_with = "bounded_bytes")]
        data: Vec<u8>,
        last: bool,
    },
    SubmitBatch {
        #[serde(deserialize_with = "bounded_vec")]
        launches: Vec<Launch>,
    },
    /// Queue asynchronous GPU launches onto partition streams without per-launch sync.
    SubmitGpuBatch {
        #[serde(deserialize_with = "bounded_vec")]
        launches: Vec<GpuLaunch>,
    },
    /// Dispatch a recursive sub-span launch onto a sub-cluster controller.
    SubmitSubSpan(SubSpanLaunch),
    /// Explicit stream synchronization point for one partition.
    Sync {
        partition: u32,
        completion: CompletionId,
    },
    /// Toggle per-launch GPU timing collection on this worker's partitions.
    SetGpuTiming {
        enabled: bool,
    },
    /// Intra-worker device-to-device copy (NVLink `cuMemcpyPeerAsync` or `SameDevice`).
    LocalPeerCopy {
        source: RemoteHandle,
        destination: RemoteHandle,
        source_byte_offset: u64,
        destination_byte_offset: u64,
        bytes: u64,
        version: Version,
        completion: CompletionId,
    },
    Transfer(PeerRange),
    /// Accepted means source bytes were snapshotted; Completed follows the destination's ACK.
    BeginTransfer(PeerRange),
    /// Single-hop cross-node transfer fanning out to one or more local partitions on the destination node.
    BeginBroadcastPeer(BroadcastPeerRange),
    /// Autonomous multi-step collective executed by the worker without per-round
    /// coordinator round trips. `Accepted` is sent immediately after reserving
    /// `plan.completion`; `Completed` follows once all steps and `final_waits` finish.
    BeginCollectivePlan(CollectivePlan),
    /// Global quiescent barrier; old completion IDs remain invalid for replay.
    RetireCompleted {
        through: CompletionId,
    },
    Retired {
        through: CompletionId,
    },
    PeerChunk {
        transfer: CompletionId,
        destination: RemoteHandle,
        offset: u64,
        version: Version,
        #[serde(deserialize_with = "bounded_bytes")]
        data: Vec<u8>,
        last: bool,
    },
    /// Chunk of a single-hop cross-node broadcast delivered to one destination worker
    /// for local NVLink fan-out across all listed `destinations`.
    PeerBroadcastChunk {
        transfer: CompletionId,
        #[serde(deserialize_with = "bounded_vec")]
        destinations: Vec<PeerTarget>,
        chunk_offset: u64,
        version: Version,
        #[serde(deserialize_with = "bounded_bytes")]
        data: Vec<u8>,
        last: bool,
    },
    /// Receipt of a submission does not imply execution has finished.
    Accepted {
        request: RequestId,
    },
    Completed {
        completion: CompletionId,
    },
    Fault {
        code: FaultCode,
        logical_call: Option<u64>,
        lane: Option<u64>,
    },
    Inspect,
    Stats(WorkerStats),
    Release {
        handle: RemoteHandle,
    },
    Released {
        handle: RemoteHandle,
    },
    Cancel,
    Cancelled,
    Close,
    Closed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FaultCode {
    Admission,
    Artifact,
    Budget,
    StaleHandle,
    Malformed,
    Dependency,
    WorkerLost,
    ContextLost,
    Cancelled,
    Execution,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Envelope {
    pub job: JobId,
    pub session: SessionId,
    pub request: RequestId,
    pub message: Message,
}

impl Envelope {
    /// # Errors
    /// Rejects malformed ranges, versions, collection sizes and chunk/artifact budgets.
    pub fn validate(&self, limits: &Limits) -> Result<(), ProtocolError> {
        match &self.message {
            Message::Admit(a) | Message::Admitted(a) => a.validate_self(),
            Message::Prepare(a) => a.validate(limits),
            Message::ArtifactChunk { offset, data, .. }
            | Message::Write { offset, data, .. }
            | Message::ReadChunk { offset, data, .. }
            | Message::PeerChunk { offset, data, .. } => check_chunk(*offset, data, limits),
            Message::PeerBroadcastChunk {
                destinations,
                chunk_offset,
                data,
                ..
            } => {
                if destinations.is_empty() || destinations.len() > MAX_COLLECTION_ITEMS {
                    return Err(ProtocolError::Budget);
                }
                check_chunk(*chunk_offset, data, limits)?;
                let worker = destinations[0].handle.worker;
                let chunk_len = data.len() as u64;
                for target in destinations {
                    if target.handle.worker != worker {
                        return Err(ProtocolError::Identity);
                    }
                    let start = target
                        .byte_offset
                        .checked_add(*chunk_offset)
                        .ok_or(ProtocolError::Range)?;
                    check_range(start, chunk_len)?;
                }
                Ok(())
            }
            Message::Allocate {
                bytes, alignment, ..
            }
            | Message::AllocZeroed {
                bytes, alignment, ..
            } => {
                if *bytes == 0 || *alignment == 0 || !alignment.is_power_of_two() {
                    return Err(ProtocolError::Range);
                }
                Ok(())
            }
            Message::AllocSlabWindow {
                global_len_bytes,
                spec,
                owned_lo,
                owned_hi,
                extent_lo,
                extent_hi,
                ..
            } => {
                if *global_len_bytes == 0
                    || spec.row_bytes == 0
                    || spec.align_rows == 0
                    || !global_len_bytes.is_multiple_of(spec.row_bytes)
                    || *owned_lo > *owned_hi
                    || *owned_lo < *extent_lo
                    || *owned_hi > *extent_hi
                    || *extent_hi > *global_len_bytes
                    || *extent_lo >= *extent_hi
                {
                    return Err(ProtocolError::Range);
                }
                Ok(())
            }
            Message::ClearRange { offset, bytes, .. } | Message::Read { offset, bytes, .. } => {
                check_range(*offset, *bytes)
            }
            Message::ReduceI32 {
                offset_bytes,
                elements,
                ..
            } => check_range(*offset_bytes, u64::from(*elements) * 4),
            Message::LocalPeerCopy {
                source,
                destination,
                source_byte_offset,
                destination_byte_offset,
                bytes,
                ..
            } => {
                if source.worker != destination.worker {
                    return Err(ProtocolError::Identity);
                }
                check_range(*source_byte_offset, *bytes)?;
                check_range(*destination_byte_offset, *bytes)
            }
            Message::Transfer(p) | Message::BeginTransfer(p) => {
                check_range(p.source_byte_offset, p.bytes)?;
                check_range(p.destination_byte_offset, p.bytes)?;
                if p.consumers.len() > MAX_COLLECTION_ITEMS {
                    return Err(ProtocolError::Budget);
                }
                Ok(())
            }
            Message::BeginBroadcastPeer(b) => validate_broadcast_peer_range(b),
            Message::BeginCollectivePlan(plan) => {
                if plan.completion.0 == 0 || (plan.steps.is_empty() && plan.final_waits.is_empty())
                {
                    return Err(ProtocolError::Malformed);
                }
                if plan.steps.len() > MAX_COLLECTION_ITEMS
                    || plan.final_waits.len() > MAX_COLLECTION_ITEMS
                {
                    return Err(ProtocolError::Budget);
                }
                let mut total_sends = 0usize;
                for step in &plan.steps {
                    if step.sends.is_empty() {
                        return Err(ProtocolError::Malformed);
                    }
                    if step.wait_completions.len() > MAX_COLLECTION_ITEMS
                        || step.sends.len() > MAX_COLLECTION_ITEMS
                    {
                        return Err(ProtocolError::Budget);
                    }
                    total_sends = total_sends.saturating_add(step.sends.len());
                    if total_sends > MAX_COLLECTION_ITEMS {
                        return Err(ProtocolError::Budget);
                    }
                    for broadcast in &step.sends {
                        validate_broadcast_peer_range(broadcast)?;
                    }
                }
                Ok(())
            }
            Message::SubmitSubSpan(launch) => {
                if launch.entry.is_empty() || launch.entry.len() > MAX_ENTRY_NAME_BYTES {
                    return Err(ProtocolError::Malformed);
                }
                if launch.grid.contains(&0)
                    || launch.block.contains(&0)
                    || launch.unit_start > launch.unit_end
                {
                    return Err(ProtocolError::Range);
                }
                if launch.args.len() > MAX_COLLECTION_ITEMS {
                    return Err(ProtocolError::Budget);
                }
                for arg in &launch.args {
                    match arg {
                        GpuArg::Buffer {
                            offset_bytes,
                            span_bytes,
                            ..
                        } => {
                            check_range(*offset_bytes, *span_bytes)?;
                        }
                        GpuArg::Bytes(data) => {
                            if data.is_empty() || data.len() > limits.max_chunk_bytes as usize {
                                return Err(ProtocolError::Budget);
                            }
                        }
                    }
                }
                match &launch.span {
                    WireLaunchSpan::Split {
                        own_writes,
                        min_nonzero_u32,
                        fault_records,
                        slab_bindings,
                        ..
                    } => {
                        if own_writes.len() > MAX_COLLECTION_ITEMS
                            || min_nonzero_u32.len() > MAX_COLLECTION_ITEMS
                            || fault_records.len() > MAX_COLLECTION_ITEMS
                            || slab_bindings.len() > MAX_COLLECTION_ITEMS
                        {
                            return Err(ProtocolError::Budget);
                        }
                    }
                    WireLaunchSpan::SplitWorkgroups {
                        workgroups_per_unit,
                        own_writes,
                        min_nonzero_u32,
                        slab_bindings,
                        ..
                    } => {
                        if *workgroups_per_unit == 0 {
                            return Err(ProtocolError::Range);
                        }
                        if own_writes.len() > MAX_COLLECTION_ITEMS
                            || min_nonzero_u32.len() > MAX_COLLECTION_ITEMS
                            || slab_bindings.len() > MAX_COLLECTION_ITEMS
                        {
                            return Err(ProtocolError::Budget);
                        }
                    }
                    WireLaunchSpan::Replicate => {}
                    WireLaunchSpan::First { written, local, .. } => {
                        if written.len() > MAX_COLLECTION_ITEMS
                            || local.len() > MAX_COLLECTION_ITEMS
                        {
                            return Err(ProtocolError::Budget);
                        }
                    }
                }
                Ok(())
            }
            Message::SubmitGpuBatch { launches } => {
                if launches.is_empty() || launches.len() > limits.max_inflight_commands as usize {
                    return Err(ProtocolError::Budget);
                }
                for launch in launches {
                    if launch.entry.is_empty() || launch.entry.len() > MAX_ENTRY_NAME_BYTES {
                        return Err(ProtocolError::Malformed);
                    }
                    if launch.grid.contains(&0) || launch.block.contains(&0) {
                        return Err(ProtocolError::Range);
                    }
                    if launch.args.len() > MAX_COLLECTION_ITEMS
                        || launch.waits.len() > MAX_COLLECTION_ITEMS
                    {
                        return Err(ProtocolError::Budget);
                    }
                    for arg in &launch.args {
                        match arg {
                            GpuArg::Buffer {
                                offset_bytes,
                                span_bytes,
                                ..
                            } => {
                                check_range(*offset_bytes, *span_bytes)?;
                            }
                            GpuArg::Bytes(data) => {
                                if data.is_empty() || data.len() > limits.max_chunk_bytes as usize {
                                    return Err(ProtocolError::Budget);
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
            Message::SubmitBatch { launches } => {
                if launches.is_empty() || launches.len() > limits.max_inflight_commands as usize {
                    return Err(ProtocolError::Budget);
                }
                for launch in launches {
                    launch.window.validate()?;
                    if launch.bindings.len() > MAX_COLLECTION_ITEMS
                        || launch.waits.len() > MAX_COLLECTION_ITEMS
                        || launch.scalars.len() > MAX_COLLECTION_ITEMS
                    {
                        return Err(ProtocolError::Budget);
                    }
                    for binding in &launch.bindings {
                        check_range(binding.byte_offset, binding.byte_len)?;
                        if binding
                            .origin_bytes
                            .checked_add(binding.byte_len)
                            .is_none_or(|end| end > binding.logical_bytes)
                        {
                            return Err(ProtocolError::Range);
                        }
                        match (binding.writable, binding.write_bytes) {
                            (true, Some(range))
                                if range.len > 0 && range.end()? <= binding.byte_len => {}
                            (false, None) => {}
                            _ => return Err(ProtocolError::Range),
                        }
                    }
                    for scalar in &launch.scalars {
                        if scalar.data.is_empty()
                            || scalar.data.len() > limits.max_chunk_bytes as usize
                        {
                            return Err(ProtocolError::Budget);
                        }
                    }
                }
                Ok(())
            }
            Message::Stats(stats) => stats.validate(),
            _ => Ok(()),
        }
    }
}

fn validate_broadcast_peer_range(b: &BroadcastPeerRange) -> Result<(), ProtocolError> {
    if b.destinations.is_empty() || b.destinations.len() > MAX_COLLECTION_ITEMS {
        return Err(ProtocolError::Budget);
    }
    check_range(b.source_byte_offset, b.bytes)?;
    let dest_worker = b.destinations[0].handle.worker;
    for target in &b.destinations {
        if target.handle.worker != dest_worker {
            return Err(ProtocolError::Identity);
        }
        check_range(target.byte_offset, b.bytes)?;
    }
    Ok(())
}

fn check_chunk(offset: u64, bytes: &[u8], limits: &Limits) -> Result<(), ProtocolError> {
    if bytes.is_empty() || bytes.len() > limits.max_chunk_bytes as usize {
        return Err(ProtocolError::Budget);
    }
    check_range(offset, bytes.len() as u64)
}

fn check_range(offset: u64, bytes: u64) -> Result<(), ProtocolError> {
    if bytes == 0 || offset.checked_add(bytes).is_none() {
        return Err(ProtocolError::Range);
    }
    Ok(())
}

/// Avoid trusting an attacker-controlled sequence size hint before checking its bound.
fn read_bounded<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
    max: usize,
) -> Result<Vec<T>, D::Error> {
    struct Bounded<T> {
        max: usize,
        marker: PhantomData<T>,
    }
    impl<'de, T: Deserialize<'de>> Visitor<'de> for Bounded<T> {
        type Value = Vec<T>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a bounded sequence")
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            if seq.size_hint().is_some_and(|n| n > self.max) {
                return Err(serde::de::Error::custom("sequence exceeds protocol limit"));
            }
            let mut values = Vec::new();
            while let Some(value) = seq.next_element()? {
                if values.len() >= self.max {
                    return Err(serde::de::Error::custom("sequence exceeds protocol limit"));
                }
                values.push(value);
            }
            Ok(values)
        }
    }
    deserializer.deserialize_seq(Bounded {
        max,
        marker: PhantomData,
    })
}

fn bounded_vec<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Vec<T>, D::Error> {
    read_bounded(d, MAX_COLLECTION_ITEMS)
}
fn bounded_bytes<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
    read_bounded(d, MAX_CHUNK_BYTES)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProtocolError {
    Version,
    Build,
    Device,
    Capability,
    Identity,
    Session,
    Budget,
    Range,
    Digest,
    Duplicate,
    StaleHandle,
    NotAdmitted,
    NotPrepared,
    Dependency,
    Closed,
    Malformed,
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cluster protocol: {self:?}")
    }
}
impl std::error::Error for ProtocolError {}
