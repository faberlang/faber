//! Pure ownership, identity, and halo dependency planning for device jobs.
//!
//! The planner knows logical ranges and placement facts only. It has no
//! transport, compiler, or backend dependency, so local and remote endpoints
//! can consume the same result.

use crate::error::{HostError, HostResult};
use crate::partition::VirtualDevicePartitionId;

/// Stable identity of one execution job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct JobId([u8; 16]);

impl JobId {
    /// Construct a job identity from its stable bytes.
    #[must_use]
    pub const fn new(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    /// Return the stable bytes used by a transport adapter.
    #[must_use]
    pub const fn as_bytes(self) -> [u8; 16] {
        self.0
    }
}

/// Stable logical identity of one worker across its incarnations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct WorkerId(u64);

impl WorkerId {
    /// Construct a worker id.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Return the transport-neutral integer representation.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// One process lifetime of a worker. Reconnecting workers must use a new
/// incarnation so their old handles cannot become valid again.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct WorkerIncarnation([u8; 16]);

impl WorkerIncarnation {
    /// Construct an incarnation from its deployment-supplied nonce.
    #[must_use]
    pub const fn new(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    /// Return the nonce bytes for a transport adapter.
    #[must_use]
    pub const fn as_bytes(self) -> [u8; 16] {
        self.0
    }
}

/// A worker identity qualified by the process incarnation that owns its
/// machine-local resources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct WorkerIdentity {
    id: WorkerId,
    incarnation: WorkerIncarnation,
}

impl WorkerIdentity {
    /// Construct a worker process identity.
    #[must_use]
    pub const fn new(id: WorkerId, incarnation: WorkerIncarnation) -> Self {
        Self { id, incarnation }
    }

    /// The stable worker id.
    #[must_use]
    pub const fn id(self) -> WorkerId {
        self.id
    }

    /// The process incarnation.
    #[must_use]
    pub const fn incarnation(self) -> WorkerIncarnation {
        self.incarnation
    }
}

/// Opaque id of a store within one worker incarnation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StoreId(u64);

impl StoreId {
    /// Construct a store id.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Return the transport-neutral integer representation.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Identity of a store, scoped to one worker process incarnation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StoreLocation {
    worker: WorkerIdentity,
    store: StoreId,
}

impl StoreLocation {
    /// Construct a worker-local store identity.
    #[must_use]
    pub const fn new(worker: WorkerIdentity, store: StoreId) -> Self {
        Self { worker, store }
    }

    /// Worker process that owns the store.
    #[must_use]
    pub const fn worker(self) -> WorkerIdentity {
        self.worker
    }

    /// Opaque store id within that process.
    #[must_use]
    pub const fn store(self) -> StoreId {
        self.store
    }
}

/// Generation of a logical buffer allocation. A resized or replaced buffer
/// must use a fresh generation even when its logical id is reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BufferGeneration(u64);

impl BufferGeneration {
    /// Construct a buffer generation.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Return the integer representation.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Logical buffer id, scoped by the containing job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BufferId(u64);

impl BufferId {
    /// Construct a logical buffer id.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Return the integer representation.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Complete logical identity of one buffer allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BufferIdentity {
    job: JobId,
    id: BufferId,
    generation: BufferGeneration,
}

impl BufferIdentity {
    /// Construct a job-scoped buffer identity.
    #[must_use]
    pub const fn new(job: JobId, id: BufferId, generation: BufferGeneration) -> Self {
        Self {
            job,
            id,
            generation,
        }
    }

    /// Job that owns this logical identity.
    #[must_use]
    pub const fn job(self) -> JobId {
        self.job
    }

    /// Logical buffer id.
    #[must_use]
    pub const fn id(self) -> BufferId {
        self.id
    }

    /// Allocation generation.
    #[must_use]
    pub const fn generation(self) -> BufferGeneration {
        self.generation
    }
}

/// Monotonic logical contents version of a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BufferVersion(u64);

impl BufferVersion {
    /// Construct a version id.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Return the integer representation.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Completion identity for a producer or other execution dependency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CompletionId(u64);

impl CompletionId {
    /// Construct a completion id.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Return the integer representation.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Generation of a worker-local allocation handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AllocationGeneration(u64);

impl AllocationGeneration {
    /// Construct an allocation generation.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Return the integer representation.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Process-local resource reference carried with its job and worker scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WorkerResourceRef {
    job: JobId,
    worker: WorkerIdentity,
    handle: u64,
    generation: AllocationGeneration,
}

impl WorkerResourceRef {
    /// Construct a resource reference. The numeric handle is opaque outside
    /// the named worker incarnation.
    #[must_use]
    pub const fn new(
        job: JobId,
        worker: WorkerIdentity,
        handle: u64,
        generation: AllocationGeneration,
    ) -> Self {
        Self {
            job,
            worker,
            handle,
            generation,
        }
    }

    /// Job scope carried by the reference.
    #[must_use]
    pub const fn job(self) -> JobId {
        self.job
    }

    /// Worker process scope carried by the reference.
    #[must_use]
    pub const fn worker(self) -> WorkerIdentity {
        self.worker
    }

    /// Opaque process-local handle.
    #[must_use]
    pub const fn handle(self) -> u64 {
        self.handle
    }

    /// Allocation generation carried by the reference.
    #[must_use]
    pub const fn generation(self) -> AllocationGeneration {
        self.generation
    }
}

/// A logical partition's worker and worker-local storage placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PartitionPlacement {
    partition: VirtualDevicePartitionId,
    worker: WorkerIdentity,
    store: StoreLocation,
}

impl PartitionPlacement {
    /// Bind a logical partition to a worker incarnation and a store.
    #[must_use]
    pub const fn new(
        partition: VirtualDevicePartitionId,
        worker: WorkerIdentity,
        store: StoreId,
    ) -> Self {
        Self {
            partition,
            worker,
            store: StoreLocation::new(worker, store),
        }
    }

    /// Logical partition identity.
    #[must_use]
    pub const fn partition(self) -> VirtualDevicePartitionId {
        self.partition
    }

    /// Worker incarnation that executes the partition.
    #[must_use]
    pub const fn worker(self) -> WorkerIdentity {
        self.worker
    }

    /// Backing store for this partition. Equal locations mean shared storage.
    #[must_use]
    pub const fn store(self) -> StoreLocation {
        self.store
    }
}

/// Validated mapping of logical partitions to worker incarnations and stores.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterPlacement {
    job: JobId,
    partitions: Vec<PartitionPlacement>,
}

impl ClusterPlacement {
    /// Validate and canonicalize the placement. Partition ids must be unique;
    /// an empty placement cannot own a range, including an empty range.
    ///
    /// # Errors
    ///
    /// Returns an invalid-arguments error if the placement is empty or has
    /// duplicate partition ids.
    pub fn new(job: JobId, mut partitions: Vec<PartitionPlacement>) -> HostResult<Self> {
        if partitions.is_empty() {
            return Err(HostError::invalid_args(
                "cluster placement must contain at least one partition",
            ));
        }
        partitions.sort_by_key(|placement| placement.partition);
        for pair in partitions.windows(2) {
            if pair[0].partition == pair[1].partition {
                return Err(HostError::invalid_args("duplicate logical partition id")
                    .with_arg("partition", pair[0].partition.get().to_string()));
            }
        }
        Ok(Self { job, partitions })
    }

    /// Job owning this placement.
    #[must_use]
    pub const fn job(&self) -> JobId {
        self.job
    }

    /// Canonically sorted partition placements.
    #[must_use]
    pub fn partitions(&self) -> &[PartitionPlacement] {
        &self.partitions
    }

    /// Find the placement of a logical partition.
    #[must_use]
    pub fn partition(&self, id: VirtualDevicePartitionId) -> Option<PartitionPlacement> {
        self.partitions
            .binary_search_by_key(&id, |placement| placement.partition)
            .ok()
            .map(|index| self.partitions[index])
    }

    /// Check that a resource reference belongs to this job and to the exact
    /// worker incarnation and allocation generation expected by the caller.
    ///
    /// # Errors
    ///
    /// Returns an invalid-handle error if the resource belongs to another job,
    /// an unexpected worker incarnation, or a different allocation generation.
    pub fn validate_resource_ref(
        &self,
        resource: WorkerResourceRef,
        expected_worker: WorkerIdentity,
        expected_generation: AllocationGeneration,
    ) -> HostResult<()> {
        if resource.job != self.job {
            return Err(HostError::device_invalid_handle(
                "resource belongs to a different job",
            ));
        }
        if resource.worker != expected_worker
            || !self
                .partitions
                .iter()
                .any(|placement| placement.worker == resource.worker)
        {
            return Err(HostError::device_invalid_handle(
                "resource belongs to a stale or unexpected worker incarnation",
            ));
        }
        if resource.generation != expected_generation {
            return Err(HostError::device_invalid_handle(
                "resource belongs to a stale allocation generation",
            ));
        }
        Ok(())
    }

    fn has_store(&self, store: StoreLocation) -> bool {
        self.partitions
            .iter()
            .any(|placement| placement.store == store)
    }
}

/// Half-open range of global element indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ElementRange {
    start: u64,
    end: u64,
}

impl ElementRange {
    /// Construct `[start, end)`. Empty ranges are valid, reversed ranges are
    /// rejected.
    ///
    /// # Errors
    ///
    /// Returns an invalid-arguments error if `end` precedes `start`.
    pub fn new(start: u64, end: u64) -> HostResult<Self> {
        if end < start {
            return Err(HostError::invalid_args("element range end precedes start")
                .with_arg("start", start.to_string())
                .with_arg("end", end.to_string()));
        }
        Ok(Self { start, end })
    }

    /// Construct an empty range at one index.
    #[must_use]
    pub const fn empty(at: u64) -> Self {
        Self { start: at, end: at }
    }

    /// First included global element.
    #[must_use]
    pub const fn start(self) -> u64 {
        self.start
    }

    /// One past the last included global element.
    #[must_use]
    pub const fn end(self) -> u64 {
        self.end
    }

    /// Number of elements in this range.
    #[must_use]
    pub const fn len(self) -> u64 {
        self.end - self.start
    }

    /// Whether the range contains no elements.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.start == self.end
    }

    /// Return the intersection, including an empty range when disjoint.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        let start = if self.start > other.start {
            self.start
        } else {
            other.start
        };
        let end = if self.end < other.end {
            self.end
        } else {
            other.end
        };
        if end < start {
            Self::empty(start)
        } else {
            Self { start, end }
        }
    }
}

/// Owned global range for one logical partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OwnedRange {
    partition: VirtualDevicePartitionId,
    worker: WorkerIdentity,
    store: StoreLocation,
    range: ElementRange,
}

impl OwnedRange {
    /// Owning logical partition.
    #[must_use]
    pub const fn partition(self) -> VirtualDevicePartitionId {
        self.partition
    }

    /// Worker incarnation executing the owner.
    #[must_use]
    pub const fn worker(self) -> WorkerIdentity {
        self.worker
    }

    /// Backing store containing the owned values.
    #[must_use]
    pub const fn store(self) -> StoreLocation {
        self.store
    }

    /// Half-open global range owned by this partition.
    #[must_use]
    pub const fn range(self) -> ElementRange {
        self.range
    }
}

/// Deterministic contiguous ownership of a one-dimensional logical buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnershipMap {
    element_count: u64,
    ranges: Vec<OwnedRange>,
}

impl OwnershipMap {
    /// Split `element_count` contiguously across all placements. The first
    /// `element_count % partitions` placements receive one extra element.
    /// Empty owners remain present when there are more partitions than
    /// elements.
    ///
    /// # Errors
    ///
    /// Returns an invalid-arguments error if the placement has no partitions,
    /// a count cannot fit the range capacity, or an ownership range overflows.
    /// Returns an internal error if the resulting ranges do not cover the
    /// requested extent.
    pub fn contiguous(element_count: u64, placement: &ClusterPlacement) -> HostResult<Self> {
        let owners = u64::try_from(placement.partitions.len())
            .map_err(|_| HostError::invalid_args("partition count exceeds range capacity"))?;
        if owners == 0 {
            return Err(HostError::invalid_args("ownership requires a partition"));
        }
        let base = element_count / owners;
        let extra = element_count % owners;
        let mut start = 0_u64;
        let mut ranges = Vec::with_capacity(placement.partitions.len());
        for (index, partition) in placement.partitions.iter().enumerate() {
            let index = u64::try_from(index)
                .map_err(|_| HostError::invalid_args("partition index exceeds range capacity"))?;
            let len = base + u64::from(index < extra);
            let end = start
                .checked_add(len)
                .ok_or_else(|| HostError::invalid_args("ownership range overflows"))?;
            ranges.push(OwnedRange {
                partition: partition.partition,
                worker: partition.worker,
                store: partition.store,
                range: ElementRange { start, end },
            });
            start = end;
        }
        if start != element_count {
            return Err(HostError::internal(
                "contiguous ownership did not cover the requested extent",
            ));
        }
        Ok(Self {
            element_count,
            ranges,
        })
    }

    /// Total logical element count.
    #[must_use]
    pub const fn element_count(&self) -> u64 {
        self.element_count
    }

    /// Owned ranges, sorted by logical partition id and then global start.
    #[must_use]
    pub fn ranges(&self) -> &[OwnedRange] {
        &self.ranges
    }

    /// Find the non-empty owner of an element index.
    #[must_use]
    pub fn owner_at(&self, index: u64) -> Option<OwnedRange> {
        if index >= self.element_count {
            return None;
        }
        self.ranges
            .iter()
            .copied()
            .find(|owned| owned.range.start <= index && index < owned.range.end)
    }
}

/// A range known to contain the named version in one store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VersionedRange {
    store: StoreLocation,
    range: ElementRange,
    version: BufferVersion,
}

impl VersionedRange {
    /// Declare valid contents in one store.
    #[must_use]
    pub const fn new(store: StoreLocation, range: ElementRange, version: BufferVersion) -> Self {
        Self {
            store,
            range,
            version,
        }
    }

    /// Store holding the contents.
    #[must_use]
    pub const fn store(self) -> StoreLocation {
        self.store
    }

    /// Global element range held by the store.
    #[must_use]
    pub const fn range(self) -> ElementRange {
        self.range
    }

    /// Version of the held contents.
    #[must_use]
    pub const fn version(self) -> BufferVersion {
        self.version
    }
}

/// Validated current buffer state supplied to the pure halo planner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferState {
    identity: BufferIdentity,
    element_bytes: u64,
    version: BufferVersion,
    version_ready: Option<CompletionId>,
    ownership: OwnershipMap,
    valid_ranges: Vec<VersionedRange>,
}

impl BufferState {
    /// Validate buffer identity, complete ownership, allocation facts, and
    /// every valid-range claim before planning a transfer.
    ///
    /// # Errors
    ///
    /// Returns an invalid-arguments error if the identity belongs to another
    /// job, the element size is zero, the ownership does not match the
    /// placement, or a valid range is empty or out of bounds. Returns an
    /// invalid-handle error if a valid range names a store outside the
    /// placement.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        identity: BufferIdentity,
        element_bytes: u64,
        version: BufferVersion,
        version_ready: Option<CompletionId>,
        ownership: OwnershipMap,
        valid_ranges: Vec<VersionedRange>,
        placement: &ClusterPlacement,
    ) -> HostResult<Self> {
        if identity.job != placement.job {
            return Err(HostError::invalid_args(
                "buffer identity belongs to a different job",
            ));
        }
        if element_bytes == 0 {
            return Err(HostError::invalid_args("element size must be non-zero"));
        }
        Self::validate_ownership(&ownership, placement)?;
        let mut normalized = Vec::with_capacity(valid_ranges.len());
        for valid in valid_ranges {
            if valid.range.is_empty() || valid.range.end > ownership.element_count {
                return Err(HostError::invalid_args(
                    "valid range is empty or exceeds the buffer extent",
                )
                .with_arg("start", valid.range.start.to_string())
                .with_arg("end", valid.range.end.to_string())
                .with_arg("element_count", ownership.element_count.to_string()));
            }
            if !placement.has_store(valid.store) {
                return Err(HostError::device_invalid_handle(
                    "valid range names a store outside this placement",
                ));
            }
            normalized.push(valid);
        }
        normalized.sort_by_key(|valid| (valid.store, valid.version, valid.range));
        let valid_ranges = Self::coalesce_valid_ranges(normalized);
        Ok(Self {
            identity,
            element_bytes,
            version,
            version_ready,
            ownership,
            valid_ranges,
        })
    }

    /// Logical allocation identity.
    #[must_use]
    pub const fn identity(&self) -> BufferIdentity {
        self.identity
    }

    /// Reject a stale logical id or allocation generation before an adapter
    /// uses this state for a later request.
    ///
    /// # Errors
    ///
    /// Returns an invalid-handle error if the expected identity or allocation
    /// generation does not match this buffer.
    pub fn validate_identity(&self, expected: BufferIdentity) -> HostResult<()> {
        if self.identity != expected {
            return Err(HostError::device_invalid_handle(
                "buffer identity or allocation generation is stale",
            )
            .with_arg("buffer_id", self.identity.id.get().to_string())
            .with_arg(
                "buffer_generation",
                self.identity.generation.get().to_string(),
            ));
        }
        Ok(())
    }

    /// Current logical contents version.
    #[must_use]
    pub const fn version(&self) -> BufferVersion {
        self.version
    }

    /// Current version's producer dependency, if it has not completed yet.
    #[must_use]
    pub const fn version_ready(&self) -> Option<CompletionId> {
        self.version_ready
    }

    /// Deterministic ownership map for this buffer.
    #[must_use]
    pub const fn ownership(&self) -> &OwnershipMap {
        &self.ownership
    }

    /// Plan the missing radius-sized neighbor ranges for every non-empty
    /// partition. The current owner must hold the requested version; older
    /// destination copies are ignored and refreshed. Equal source and target
    /// stores need no physical copy.
    ///
    /// # Errors
    ///
    /// Returns an invalid-arguments error if an owner lacks the requested
    /// version, a transfer count exceeds id capacity, or a transfer byte count
    /// overflows. Returns an internal error if a transfer references a
    /// partition outside the ownership map.
    pub fn plan_halos(&self, radius: u64) -> HostResult<HaloPlan> {
        self.validate_owner_versions()?;
        let mut needs = Vec::new();
        for destination in &self.ownership.ranges {
            if destination.range.is_empty() || radius == 0 {
                continue;
            }
            let halo_start = destination.range.start.saturating_sub(radius);
            let halo_end = destination
                .range
                .end
                .saturating_add(radius)
                .min(self.ownership.element_count);
            self.add_missing_halo(
                destination,
                ElementRange {
                    start: halo_start,
                    end: destination.range.start,
                },
                &mut needs,
            )?;
            self.add_missing_halo(
                destination,
                ElementRange {
                    start: destination.range.end,
                    end: halo_end,
                },
                &mut needs,
            )?;
        }
        HaloPlan::from_needs(
            self.identity,
            self.version,
            self.version_ready,
            self.element_bytes,
            self.ownership
                .ranges
                .iter()
                .map(|owned| owned.partition)
                .collect(),
            needs,
        )
    }

    fn validate_ownership(
        ownership: &OwnershipMap,
        placement: &ClusterPlacement,
    ) -> HostResult<()> {
        if ownership.ranges.len() != placement.partitions.len() {
            return Err(HostError::invalid_args(
                "ownership partition count does not match placement",
            ));
        }
        let mut cursor = 0_u64;
        for (owned, placed) in ownership.ranges.iter().zip(&placement.partitions) {
            if owned.partition != placed.partition
                || owned.worker != placed.worker
                || owned.store != placed.store
                || owned.range.start != cursor
                || owned.range.end < owned.range.start
                || owned.range.end > ownership.element_count
            {
                return Err(HostError::invalid_args(
                    "ownership ranges do not match the placement or form a contiguous extent",
                ));
            }
            cursor = owned.range.end;
        }
        if cursor != ownership.element_count {
            return Err(HostError::invalid_args(
                "ownership ranges do not cover the complete buffer extent",
            ));
        }
        Ok(())
    }

    fn coalesce_valid_ranges(ranges: Vec<VersionedRange>) -> Vec<VersionedRange> {
        let mut result: Vec<VersionedRange> = Vec::with_capacity(ranges.len());
        for current in ranges {
            if let Some(previous) = result.last_mut()
                && previous.store == current.store
                && previous.version == current.version
                && current.range.start <= previous.range.end
            {
                previous.range.end = previous.range.end.max(current.range.end);
                continue;
            }
            result.push(current);
        }
        result
    }

    fn valid_covers(&self, store: StoreLocation, range: ElementRange) -> bool {
        if range.is_empty() {
            return true;
        }
        let mut cursor = range.start;
        for valid in &self.valid_ranges {
            if valid.store != store || valid.version != self.version || valid.range.end <= cursor {
                continue;
            }
            if valid.range.start > cursor {
                return false;
            }
            cursor = cursor.max(valid.range.end);
            if cursor >= range.end {
                return true;
            }
        }
        false
    }

    fn validate_owner_versions(&self) -> HostResult<()> {
        for owner in &self.ownership.ranges {
            if !owner.range.is_empty() && !self.valid_covers(owner.store, owner.range) {
                return Err(HostError::invalid_args(
                    "current owner does not hold the requested buffer version",
                )
                .with_arg("partition", owner.partition.get().to_string())
                .with_arg("version", self.version.get().to_string())
                .with_arg(
                    "buffer_generation",
                    self.identity.generation.get().to_string(),
                ));
            }
        }
        Ok(())
    }

    fn add_missing_halo(
        &self,
        destination: &OwnedRange,
        requested: ElementRange,
        needs: &mut Vec<TransferNeed>,
    ) -> HostResult<()> {
        if requested.is_empty() {
            return Ok(());
        }
        for owner in &self.ownership.ranges {
            let owned_part = owner.range.intersection(requested);
            if owned_part.is_empty() || owner.store == destination.store {
                continue;
            }
            if !self.valid_covers(owner.store, owned_part) {
                return Err(HostError::invalid_args(
                    "halo source owner does not hold the requested buffer version",
                )
                .with_arg("source_partition", owner.partition.get().to_string())
                .with_arg("version", self.version.get().to_string()));
            }
            for missing in self.missing_ranges(destination.store, owned_part) {
                needs.push(TransferNeed {
                    source: owner.store,
                    destination: destination.store,
                    range: missing,
                    consumer: destination.partition,
                });
            }
        }
        Ok(())
    }

    fn missing_ranges(&self, store: StoreLocation, requested: ElementRange) -> Vec<ElementRange> {
        let mut missing = Vec::new();
        let mut cursor = requested.start;
        for valid in &self.valid_ranges {
            if valid.store != store || valid.version != self.version || valid.range.end <= cursor {
                continue;
            }
            if valid.range.start > cursor {
                missing.push(ElementRange {
                    start: cursor,
                    end: valid.range.start.min(requested.end),
                });
            }
            cursor = cursor.max(valid.range.end);
            if cursor >= requested.end {
                return missing;
            }
        }
        if cursor < requested.end {
            missing.push(ElementRange {
                start: cursor,
                end: requested.end,
            });
        }
        missing
    }
}

/// Stable identity for one planned transfer in a halo plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TransferId(u64);

impl TransferId {
    /// Return the deterministic ordinal assigned by the planner.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// One source-to-destination range copy for a buffer version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HaloTransfer {
    id: TransferId,
    buffer: BufferIdentity,
    version: BufferVersion,
    source: StoreLocation,
    destination: StoreLocation,
    range: ElementRange,
    bytes: u64,
    consumers: Vec<VirtualDevicePartitionId>,
    after: Vec<CompletionId>,
}

impl HaloTransfer {
    /// Stable id within its containing plan.
    #[must_use]
    pub const fn id(&self) -> TransferId {
        self.id
    }

    /// Logical buffer identity, including its allocation generation.
    #[must_use]
    pub const fn buffer(&self) -> BufferIdentity {
        self.buffer
    }

    /// Contents version to be copied.
    #[must_use]
    pub const fn version(&self) -> BufferVersion {
        self.version
    }

    /// Store that owns the current source values.
    #[must_use]
    pub const fn source(&self) -> StoreLocation {
        self.source
    }

    /// Destination store that needs the halo values.
    #[must_use]
    pub const fn destination(&self) -> StoreLocation {
        self.destination
    }

    /// Global element range to copy.
    #[must_use]
    pub const fn range(&self) -> ElementRange {
        self.range
    }

    /// Logical payload size, excluding protocol overhead.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Partitions whose halo reads are satisfied by this copy.
    #[must_use]
    pub fn consumers(&self) -> &[VirtualDevicePartitionId] {
        &self.consumers
    }

    /// Work that must complete before this range can be copied.
    #[must_use]
    pub fn after(&self) -> &[CompletionId] {
        &self.after
    }
}

/// Transfer ids a destination partition must await before using its halo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionTransferDependencies {
    partition: VirtualDevicePartitionId,
    transfers: Vec<TransferId>,
}

impl PartitionTransferDependencies {
    /// Partition whose read window is described.
    #[must_use]
    pub const fn partition(&self) -> VirtualDevicePartitionId {
        self.partition
    }

    /// Transfer completions required before this partition can consume its
    /// halo.
    #[must_use]
    pub fn transfers(&self) -> &[TransferId] {
        &self.transfers
    }
}

/// Deterministic range transfers and completion dependencies for halo reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HaloPlan {
    buffer: BufferIdentity,
    version: BufferVersion,
    transfers: Vec<HaloTransfer>,
    dependencies: Vec<PartitionTransferDependencies>,
}

impl HaloPlan {
    /// Buffer identity planned.
    #[must_use]
    pub const fn buffer(&self) -> BufferIdentity {
        self.buffer
    }

    /// Version planned.
    #[must_use]
    pub const fn version(&self) -> BufferVersion {
        self.version
    }

    /// Coalesced physical copies in stable order.
    #[must_use]
    pub fn transfers(&self) -> &[HaloTransfer] {
        &self.transfers
    }

    /// Transfer dependencies for all logical partitions, including empty
    /// owners and partitions with no halo transfers.
    #[must_use]
    pub fn dependencies(&self) -> &[PartitionTransferDependencies] {
        &self.dependencies
    }

    /// Find the required transfer ids for one destination partition.
    #[must_use]
    pub fn dependencies_for(&self, partition: VirtualDevicePartitionId) -> Option<&[TransferId]> {
        self.dependencies
            .binary_search_by_key(&partition, |entry| entry.partition)
            .ok()
            .map(|index| self.dependencies[index].transfers.as_slice())
    }

    fn from_needs(
        buffer: BufferIdentity,
        version: BufferVersion,
        version_ready: Option<CompletionId>,
        element_bytes: u64,
        partitions: Vec<VirtualDevicePartitionId>,
        mut needs: Vec<TransferNeed>,
    ) -> HostResult<Self> {
        needs.sort_by_key(|need| (need.source, need.destination, need.range));
        let mut transfers: Vec<HaloTransfer> = Vec::new();
        for need in needs {
            if let Some(previous) = transfers.last_mut()
                && previous.source == need.source
                && previous.destination == need.destination
                && need.range.start <= previous.range.end
            {
                previous.range.end = previous.range.end.max(need.range.end);
                if !previous.consumers.contains(&need.consumer) {
                    previous.consumers.push(need.consumer);
                    previous.consumers.sort_unstable();
                }
                continue;
            }
            transfers.push(HaloTransfer {
                id: TransferId(0),
                buffer,
                version,
                source: need.source,
                destination: need.destination,
                range: need.range,
                bytes: 0,
                consumers: vec![need.consumer],
                after: version_ready.into_iter().collect(),
            });
        }
        for (index, transfer) in transfers.iter_mut().enumerate() {
            let ordinal = u64::try_from(index)
                .map_err(|_| HostError::invalid_args("transfer count exceeds id capacity"))?;
            transfer.id = TransferId(ordinal);
            transfer.bytes = transfer
                .range
                .len()
                .checked_mul(element_bytes)
                .ok_or_else(|| HostError::invalid_args("halo transfer byte count overflows"))?;
        }
        let mut dependencies: Vec<_> = partitions
            .into_iter()
            .map(|partition| PartitionTransferDependencies {
                partition,
                transfers: Vec::new(),
            })
            .collect();
        for transfer in &transfers {
            for &consumer in &transfer.consumers {
                match dependencies.binary_search_by_key(&consumer, |entry| entry.partition) {
                    Ok(index) => dependencies[index].transfers.push(transfer.id),
                    Err(_) => {
                        return Err(HostError::internal(
                            "halo transfer references a partition outside its ownership map",
                        ));
                    }
                }
            }
        }
        for dependency in &mut dependencies {
            dependency.transfers.sort_unstable();
            dependency.transfers.dedup();
        }
        Ok(Self {
            buffer,
            version,
            transfers,
            dependencies,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct TransferNeed {
    source: StoreLocation,
    destination: StoreLocation,
    range: ElementRange,
    consumer: VirtualDevicePartitionId,
}

#[cfg(test)]
#[path = "cluster_plan_test.rs"]
mod tests;
