//! Logical buffer staging, typed private layouts, halo transfers, and host observation.
//!
//! Allocation initially reserves zeroed coordinator bytes within the aggregate logical
//! budget. Compiler-provided element width/count and access facts later select contiguous
//! shards (with halo capacity) or full replicas. Successful materialization uploads initial
//! bytes, drops staging, and retains logical handles plus private allocation metadata. A
//! later launch proving a wider read radius grows a shard's windows in place under the same
//! partition budgets; owned bytes and versions survive the swap.
//!
//! Ownership and halo plans use element ranges; private offsets, capacities, and host I/O
//! use bytes. Shards publish one authoritative version per owned range, while replicas keep
//! byte-range versions through `versions`. Host reads gather owned shard bytes, choose the
//! first ordinary replica, or merge aligned fault words by lowest nonzero value.
//!
//! Planning does not itself move bytes. `begin_halos` performs local copies or begins peer
//! snapshots; `finish_halos` waits before publishing validity/dependencies. Errors return
//! host results and can follow partial worker effects; callers in `launch` and the parent
//! runtime own terminal failure policy. Removing logical state for mutation never lends
//! worker storage into coordinator address space; mapped buffers remain unsupported.

use super::{
    ClusterRuntime, DeviceHandle, DeviceHandleKind, Distributed, HostError, HostResult,
    LogicalBuffer, Physical, RangeVersion, failure, plan, wire,
};

impl ClusterRuntime {
    /// Allocate a zero-initialized staging buffer and coordinator-owned logical handle.
    ///
    /// Checks the sum of live logical extents against all declared partition budgets. This is
    /// not a reservation of every future replica/halo allocation; materialization checks those
    /// per partition. A zero-byte handle is allowed here.
    ///
    /// # Errors
    /// Returns inactive-state, byte-total overflow, logical out-of-memory, host reservation/size
    /// conversion, or identity/handle construction errors. No worker allocation occurs.
    pub(super) fn allocate_logical(&mut self, bytes: u64) -> HostResult<DeviceHandle> {
        self.active()?;
        let budget = self
            .config
            .workers
            .iter()
            .flat_map(|worker| &worker.partitions)
            .try_fold(0u64, |total, partition| {
                total.checked_add(partition.budget_bytes)
            })
            .ok_or_else(|| failure("logical budget overflows"))?;
        let live = self
            .buffers
            .values()
            .try_fold(0u64, |total, buffer| {
                total.checked_add(buffer.handle.len_bytes().unwrap_or(0))
            })
            .ok_or_else(|| failure("logical byte total overflows"))?;
        if live.checked_add(bytes).is_none_or(|total| total > budget) {
            return Err(HostError::device_out_of_memory(bytes, budget));
        }
        let len = usize::try_from(bytes).map_err(failure)?;
        let mut staging = Vec::new();
        staging.try_reserve_exact(len).map_err(failure)?;
        staging.resize(len, 0);
        let id = self.id()?;
        let handle = self.native_handle(id, DeviceHandleKind::Buffer { len_bytes: bytes })?;
        self.buffers.insert(
            id,
            LogicalBuffer {
                handle: handle.clone(),
                staging: Some(staging),
                distributed: None,
            },
        );
        Ok(handle)
    }

    /// Require an active runtime, an exact stored handle match, and a bounded logical byte range.
    ///
    /// Checking the whole handle prevents a reused ID with altered kind/extent/owner metadata from
    /// being accepted. Zero-length ranges at the end are valid at this logical boundary.
    fn validate_buffer(&self, handle: &DeviceHandle, offset: u64, bytes: u64) -> HostResult<()> {
        self.active()?;
        let buffer = self
            .buffers
            .get(&handle.id)
            .ok_or_else(|| failure("unknown logical buffer"))?;
        if &buffer.handle != handle
            || offset
                .checked_add(bytes)
                .is_none_or(|end| end > handle.len_bytes().unwrap_or(0))
        {
            return Err(failure("logical handle or byte range is invalid"));
        }
        Ok(())
    }

    /// Establish a private layout once from typed width/count and sharding facts.
    ///
    /// Width must be nonzero and width times elements must equal the logical extent. Reuse must
    /// match width/count and sharding. Replicas cannot gain a halo radius. Sharded reuse may
    /// grow the stored radius through `grow_private_layout`: every partition preflights at the
    /// peak footprint, wider windows replace the old ones as a unit, and owned bytes survive at
    /// their producing version. Radius never shrinks an allocation; narrower reuse simply
    /// exposes a narrower window. A fault-observation request is sticky. New shards reserve at
    /// least one halo element per side where possible, replicas none. Empty owned ranges create
    /// no private allocation.
    ///
    /// All partition byte budgets are preflighted before allocation, both on first use and on
    /// growth. Initial worker contents and validity start at version zero; staging is discarded
    /// only after all uploads succeed.
    ///
    /// # Errors
    /// Returns absent buffers/placement, overflow, incompatible layout, partition out-of-memory,
    /// or worker allocation/upload errors. The logical record is reinserted on error, but remote
    /// effects already performed are not rolled back here.
    pub(super) fn materialize(
        &mut self,
        id: u64,
        width: u64,
        elements: u64,
        sharded: bool,
        radius: u64,
        fault: bool,
    ) -> HostResult<()> {
        let mut buffer = self
            .buffers
            .remove(&id)
            .ok_or_else(|| failure("logical buffer is absent"))?;
        let mut grew = false;
        let result = (|| {
            let bytes = width
                .checked_mul(elements)
                .ok_or_else(|| failure("logical extent overflows"))?;
            if width == 0 || buffer.handle.len_bytes() != Some(bytes) {
                return Err(failure(
                    "typed element facts differ from logical buffer extent",
                ));
            }
            if let Some(distributed) = &mut buffer.distributed {
                if distributed.width != width
                    || distributed.elements != elements
                    || distributed.ownership.is_some() != sharded
                    || (radius > distributed.radius && distributed.ownership.is_none())
                {
                    return Err(HostError::device_unsupported(
                        "logical buffer is reused with incompatible private layout facts",
                    ));
                }
            }
            let needs_growth = buffer
                .distributed
                .as_ref()
                .is_some_and(|distributed| radius > distributed.radius);
            if needs_growth {
                self.grow_private_layout(&mut buffer, radius, fault)?;
                grew = true;
                return Ok(());
            }
            if let Some(distributed) = &mut buffer.distributed {
                distributed.fault |= fault;
                return Ok(());
            }
            let radius = if sharded { radius.max(1) } else { 0 };
            let ownership = if sharded {
                Some(plan::OwnershipMap::contiguous(elements, self.placement()?)?)
            } else {
                None
            };
            // Preflight every partition before the first native allocation: a late budget
            // refusal must not strand earlier allocations merely because owners were ordered.
            let mut physical = Vec::new();
            let mut valid = Vec::new();
            let placements = self.placement()?.partitions().to_vec();
            for (index, _) in placements.iter().enumerate() {
                let partition = u32::try_from(index).map_err(failure)?;
                let owned = match &ownership {
                    Some(map) => map.ranges()[index].range(),
                    None => plan::ElementRange::new(0, elements)?,
                };
                if owned.is_empty() {
                    continue;
                }
                let start = owned.start().saturating_sub(radius);
                let end = owned.end().saturating_add(radius).min(elements);
                let needed = (end - start)
                    .checked_mul(width)
                    .ok_or_else(|| failure("private extent overflows"))?;
                let worker = self.endpoint_for_partition(partition)?;
                let budget = self.config.workers[worker]
                    .partitions
                    .iter()
                    .find(|entry| entry.id == partition)
                    .ok_or_else(|| failure("partition budget is absent"))?
                    .budget_bytes;
                let used = self
                    .buffers
                    .values()
                    .filter_map(|buffer| buffer.distributed.as_ref())
                    .flat_map(|distributed| &distributed.physical)
                    .filter(|physical| physical.partition == partition)
                    .try_fold(0u64, |used, physical| used.checked_add(physical.bytes))
                    .ok_or_else(|| failure("private byte total overflows"))?;
                if used.checked_add(needed).is_none_or(|total| total > budget) {
                    return Err(HostError::device_out_of_memory(needed, budget));
                }
            }
            for (index, placement) in placements.iter().enumerate() {
                let partition = u32::try_from(index).map_err(failure)?;
                let owned = match &ownership {
                    Some(map) => map.ranges()[index].range(),
                    None => plan::ElementRange::new(0, elements)?,
                };
                if owned.is_empty() {
                    continue;
                }
                let start = owned.start().saturating_sub(radius);
                let end = owned.end().saturating_add(radius).min(elements);
                let origin = start
                    .checked_mul(width)
                    .ok_or_else(|| failure("private origin overflows"))?;
                let len = (end - start)
                    .checked_mul(width)
                    .ok_or_else(|| failure("private extent overflows"))?;
                let worker = self.endpoint_for_partition(partition)?;
                let worker_config = &self.config.workers[worker];
                let worker_id = worker_config.worker;
                let incarnation = worker_config.incarnation;
                let remote = wire::RemoteHandle {
                    worker: worker_id,
                    incarnation,
                    id: self.id()?,
                    generation: 1,
                };
                self.endpoints[worker]
                    .allocate(partition, remote, len)
                    .map_err(failure)?;
                if let Some(staging) = &buffer.staging {
                    let start = usize::try_from(origin).map_err(failure)?;
                    let end = usize::try_from(
                        origin
                            .checked_add(len)
                            .ok_or_else(|| failure("private end overflows"))?,
                    )
                    .map_err(failure)?;
                    self.endpoints[worker]
                        .write(remote, 0, 0, &staging[start..end])
                        .map_err(failure)?;
                }
                valid.push(plan::VersionedRange::new(
                    placement.store(),
                    plan::ElementRange::new(start, end)?,
                    plan::BufferVersion::new(0),
                ));
                physical.push(Physical {
                    worker,
                    partition,
                    remote,
                    origin,
                    bytes: len,
                    owned: owned.start() * width..owned.end() * width,
                    version: 0,
                    after: 0,
                    halo_waits: vec![],
                    versions: vec![RangeVersion {
                        range: 0..len,
                        version: 0,
                    }],
                });
            }
            buffer.staging = None;
            buffer.distributed = Some(Distributed {
                width,
                elements,
                ownership,
                valid,
                physical,
                version: 0,
                radius,
                fault,
            });
            Ok(())
        })();
        // Restore coordinator identity even when a worker effect failed. Remote rollback is
        // not implied by reinsertion; the caller decides whether the job can remain active.
        self.buffers.insert(id, buffer);
        result
    }

    /// Grow an established sharded layout to a wider proven read radius in place.
    ///
    /// Every partition is preflighted against its budget at the peak footprint — the old
    /// allocation keeps living while the wider window is built, so both count against the
    /// budget — before any new allocation. The wider windows are then allocated, the
    /// authoritative owned bytes are copied at their producing version, the record swaps to
    /// the new windows as one unit, and only then are the old allocations released. Halo
    /// validity is dropped with the layout, so the triggering launch re-plans the full new
    /// radius through the ordinary halo path at the unchanged distributed version. Owned
    /// bytes, versions, and the authoritative version are preserved by the swap.
    ///
    /// A failure before the swap releases the new allocations and leaves the established
    /// layout untouched. A release failure after a successful swap leaks old allocations
    /// under the same terminal-failure policy as every other unrolled remote effect.
    /// `finish_halos` observes every asynchronous halo transfer within its own launch, so
    /// between launches no peer write can still target an old allocation, and endpoint
    /// releases are stream-ordered behind earlier effects exactly as `release_buffer` and
    /// the between-launch `write_logical` republication already rely on.
    ///
    /// # Errors
    /// Returns partition out-of-memory at the honest peak requirement, identity exhaustion,
    /// or worker allocate/read/write/release errors.
    fn grow_private_layout(
        &mut self,
        buffer: &mut LogicalBuffer,
        radius: u64,
        fault: bool,
    ) -> HostResult<()> {
        let Some(distributed) = buffer.distributed.as_mut() else {
            return Err(failure("logical buffer is not materialized"));
        };
        let Some(ownership) = distributed.ownership.clone() else {
            return Err(failure("replica layouts have no halo radius to grow"));
        };
        let width = distributed.width;
        let elements = distributed.elements;
        let old = distributed.physical.clone();
        let mut spans = Vec::new();
        for (index, entry) in ownership.ranges().iter().enumerate() {
            let owned = entry.range();
            if owned.is_empty() {
                continue;
            }
            let partition = u32::try_from(index).map_err(failure)?;
            let start = owned.start().saturating_sub(radius);
            let end = owned.end().saturating_add(radius).min(elements);
            let needed = (end - start)
                .checked_mul(width)
                .ok_or_else(|| failure("private extent overflows"))?;
            let worker = self.endpoint_for_partition(partition)?;
            let budget = self.config.workers[worker]
                .partitions
                .iter()
                .find(|entry| entry.id == partition)
                .ok_or_else(|| failure("partition budget is absent"))?
                .budget_bytes;
            let peer_bytes = self
                .buffers
                .values()
                .filter_map(|buffer| buffer.distributed.as_ref())
                .flat_map(|distributed| &distributed.physical)
                .filter(|physical| physical.partition == partition)
                .try_fold(0u64, |used, physical| used.checked_add(physical.bytes))
                .ok_or_else(|| failure("private byte total overflows"))?;
            let old_bytes = old
                .iter()
                .find(|physical| physical.partition == partition)
                .map(|physical| physical.bytes)
                .unwrap_or(0);
            let used = peer_bytes
                .checked_add(old_bytes)
                .ok_or_else(|| failure("private byte total overflows"))?;
            if used.checked_add(needed).is_none_or(|total| total > budget) {
                return Err(HostError::device_out_of_memory(needed, budget));
            }
            spans.push((partition, worker, start, end, needed));
        }
        let mut allocated = Vec::new();
        let mut grown = Vec::new();
        let mut growth_error = None;
        for (partition, worker, start, end, needed) in spans {
            match self.allocate_grown_window(partition, worker, start, end, needed, width, &old) {
                Ok(physical) => {
                    allocated.push((worker, physical.remote.clone()));
                    grown.push(physical);
                }
                Err(error) => {
                    growth_error = Some(error);
                    break;
                }
            }
        }
        if let Some(error) = growth_error {
            for (worker, remote) in allocated {
                drop(self.endpoints[worker].release(remote));
            }
            return Err(error);
        }
        let distributed = buffer
            .distributed
            .as_mut()
            .ok_or_else(|| failure("logical buffer is not materialized"))?;
        distributed.physical = grown;
        distributed.radius = radius;
        distributed.fault |= fault;
        distributed.valid = self.owned_valid_ranges(distributed)?;
        for physical in old {
            self.endpoints[physical.worker]
                .release(physical.remote)
                .map_err(failure)?;
        }
        #[cfg(debug_assertions)]
        {
            // Tripwire for the swap: each worker's live private bytes must equal the
            // coordinator's metadata, proving the old windows were actually freed and
            // nothing allocated behind the runtime's back during the growth.
            let grown = buffer
                .distributed
                .as_ref()
                .ok_or_else(|| failure("logical buffer is not materialized"))?
                .physical
                .clone();
            for (index, endpoint) in self.endpoints.iter_mut().enumerate() {
                let mut expected: u64 = grown
                    .iter()
                    .filter(|physical| physical.worker == index)
                    .map(|physical| physical.bytes)
                    .sum();
                for physical in self
                    .buffers
                    .values()
                    .filter_map(|buffer| buffer.distributed.as_ref())
                    .flat_map(|distributed| &distributed.physical)
                    .filter(|physical| physical.worker == index)
                {
                    expected = expected.saturating_add(physical.bytes);
                }
                let observed = endpoint.inspect().map_err(failure)?.resource_bytes;
                assert_eq!(
                    observed, expected,
                    "worker {index} private bytes diverge from coordinator metadata after growth"
                );
            }
        }
        Ok(())
    }

    /// Allocate one wider window and fill it with the old window's authoritative owned bytes.
    ///
    /// The read waits on the old window's producer dependency, so the copy observes the
    /// completed producing launch even when retirement has not caught up. The new window
    /// starts with no producer dependency: its owned bytes are already current, and its
    /// halo bytes are refilled by the triggering launch's halo plan before any consumer.
    ///
    /// # Errors
    /// Returns identity exhaustion or worker allocate/read/write errors; a failed read/write
    /// releases the new allocation on a best-effort basis.
    fn allocate_grown_window(
        &mut self,
        partition: u32,
        worker: usize,
        start: u64,
        end: u64,
        needed: u64,
        width: u64,
        old: &[Physical],
    ) -> HostResult<Physical> {
        let previous = old
            .iter()
            .find(|physical| physical.partition == partition)
            .ok_or_else(|| failure("the grown partition had no previous allocation"))?;
        let origin = start
            .checked_mul(width)
            .ok_or_else(|| failure("private origin overflows"))?;
        let remote = wire::RemoteHandle {
            worker: self.config.workers[worker].worker,
            incarnation: self.config.workers[worker].incarnation,
            id: self.id()?,
            generation: 1,
        };
        self.endpoints[worker]
            .allocate(partition, remote, needed)
            .map_err(failure)?;
        let result = (|| {
            let owned_bytes = self.endpoints[previous.worker]
                .read(
                    previous.remote,
                    previous.owned.start - previous.origin,
                    previous.owned.end - previous.owned.start,
                    previous.version,
                    previous.after,
                )
                .map_err(failure)?;
            // The old owned bytes live at `owned.start * width`, which is never before the
            // new window origin because the old radius was at most the new radius.
            self.endpoints[worker]
                .write(
                    remote,
                    previous.owned.start - origin,
                    previous.version,
                    &owned_bytes,
                )
                .map_err(failure)?;
            Ok(Physical {
                worker,
                partition,
                remote,
                origin,
                bytes: needed,
                owned: previous.owned.clone(),
                version: previous.version,
                after: 0,
                halo_waits: vec![],
                versions: vec![RangeVersion {
                    range: 0..needed,
                    version: previous.version,
                }],
            })
        })();
        if result.is_err() {
            drop(self.endpoints[worker].release(remote));
        }
        result
    }

    /// Write a checked logical byte range to staging or publish a new distributed version.
    ///
    /// Staged writes only change coordinator bytes. Replica writes publish the range to every
    /// replica and update byte-range versions. Shard writes read/patch/republish each full owned
    /// range, including owners not intersecting the write, so all owned ranges share the new
    /// version and halos become stale. Successful writes count the requested host byte length.
    ///
    /// # Errors
    /// Returns handle/range, conversion/version overflow, metadata, or worker read/write errors.
    /// The logical record is restored to the table, but partial publications are not undone.
    /// The caller applies host-effect failure policy.
    pub(super) fn write_logical(
        &mut self,
        handle: &DeviceHandle,
        offset: u64,
        data: &[u8],
    ) -> HostResult<()> {
        let len = u64::try_from(data.len()).map_err(failure)?;
        self.validate_buffer(handle, offset, len)?;
        let mut buffer = self
            .buffers
            .remove(&handle.id)
            .ok_or_else(|| failure("logical buffer is absent"))?;
        let result = (|| {
            if let Some(staging) = &mut buffer.staging {
                let start = usize::try_from(offset).map_err(failure)?;
                staging[start..start + data.len()].copy_from_slice(data);
                return Ok(());
            }
            let distributed = buffer
                .distributed
                .as_mut()
                .ok_or_else(|| failure("logical store is absent"))?;
            let next = distributed
                .version
                .checked_add(1)
                .ok_or_else(|| failure("buffer version overflows"))?;
            if distributed.ownership.is_none() {
                let end = offset
                    .checked_add(len)
                    .ok_or_else(|| failure("replica write range overflows"))?;
                for physical in &mut distributed.physical {
                    self.endpoints[physical.worker]
                        .write(physical.remote, offset, next, data)
                        .map_err(failure)?;
                    physical.set_version(offset..end, next)?;
                    physical.version = next;
                    physical.after = 0;
                }
                distributed.version = next;
                distributed.valid.clear();
                return Ok(());
            }
            // Republish complete owners, not just the patched subrange: shard metadata has
            // one authoritative version, and halo validity must refer to that same version.
            for physical in &mut distributed.physical {
                let owned_start = physical.owned.start;
                let owned_end = physical.owned.end;
                let mut owned = self.endpoints[physical.worker]
                    .read(
                        physical.remote,
                        owned_start - physical.origin,
                        owned_end - owned_start,
                        physical.version,
                        physical.after,
                    )
                    .map_err(failure)?;
                let start = offset.max(owned_start);
                let end = offset.saturating_add(len).min(owned_end);
                if start < end {
                    let target = usize::try_from(start - owned_start).map_err(failure)?;
                    let source = usize::try_from(start - offset).map_err(failure)?;
                    let count = usize::try_from(end - start).map_err(failure)?;
                    owned[target..target + count].copy_from_slice(&data[source..source + count]);
                }
                self.endpoints[physical.worker]
                    .write(physical.remote, owned_start - physical.origin, next, &owned)
                    .map_err(failure)?;
                physical.version = next;
                physical.after = 0;
                physical.halo_waits.clear();
            }
            distributed.version = next;
            distributed.valid = self.owned_valid_ranges(distributed)?;
            Ok(())
        })();
        self.buffers.insert(handle.id, buffer);
        if result.is_ok() {
            self.stats.host_to_device_bytes += len;
        }
        result
    }

    /// Observe a checked logical range without gathering redundant halo bytes.
    ///
    /// Before materialization, returns staging bytes. Ordinary replicas read only the first
    /// physical store; fault replicas merge all stores as little-endian u32 words, preserving
    /// zero when none is set and otherwise choosing the smallest nonzero value per word. Shards
    /// read only authoritative owned intersections. Replica reads split at byte-version changes.
    ///
    /// # Errors
    /// Returns invalid handle/range, conversion, absent metadata, version-coverage, fault-word
    /// alignment, or worker read errors. Successful reads count requested bytes, not replicated
    /// traffic. The caller applies host-effect failure policy.
    pub(super) fn read_logical(
        &mut self,
        handle: &DeviceHandle,
        offset: u64,
        bytes: u64,
    ) -> HostResult<Vec<u8>> {
        self.validate_buffer(handle, offset, bytes)?;
        let buffer = self
            .buffers
            .get(&handle.id)
            .ok_or_else(|| failure("logical buffer is absent"))?;
        if let Some(staging) = &buffer.staging {
            let start = usize::try_from(offset).map_err(failure)?;
            let count = usize::try_from(bytes).map_err(failure)?;
            let output = staging[start..start + count].to_vec();
            self.stats.device_to_host_bytes += bytes;
            return Ok(output);
        }
        let distributed = buffer
            .distributed
            .as_ref()
            .ok_or_else(|| failure("logical store is absent"))?;
        let replicas = distributed.ownership.is_none();
        let fault = distributed.fault;
        let physical = distributed.physical.clone();
        let mut output = vec![0; usize::try_from(bytes).map_err(failure)?];
        for (index, physical) in physical.iter().enumerate() {
            // Ordinary replicas are interchangeable; fault replicas instead carry distinct
            // per-partition reports that must all participate in observation.
            if replicas && !fault && index != 0 {
                break;
            }
            let start = offset.max(physical.owned.start);
            let end = offset.saturating_add(bytes).min(physical.owned.end);
            if start >= end {
                continue;
            }
            let segments = if replicas {
                physical.version_segments(start - physical.origin..end - physical.origin)?
            } else {
                vec![RangeVersion {
                    range: start - physical.origin..end - physical.origin,
                    version: physical.version,
                }]
            };
            for segment in segments {
                let data = self.endpoints[physical.worker]
                    .read(
                        physical.remote,
                        segment.range.start,
                        segment.range.end - segment.range.start,
                        segment.version,
                        physical.after,
                    )
                    .map_err(failure)?;
                let destination = usize::try_from(physical.origin + segment.range.start - offset)
                    .map_err(failure)?;
                if replicas && fault {
                    if !destination.is_multiple_of(4) || !data.len().is_multiple_of(4) {
                        return Err(failure("fault observation is not word aligned"));
                    }
                    for (word, value) in data.as_chunks::<4>().0.iter().enumerate() {
                        let at = destination + word * 4;
                        let incoming = u32::from_le_bytes(*value);
                        let old =
                            u32::from_le_bytes(output[at..at + 4].try_into().map_err(failure)?);
                        let result = if incoming == 0 {
                            old
                        } else if old == 0 {
                            incoming
                        } else {
                            old.min(incoming)
                        };
                        output[at..at + 4].copy_from_slice(&result.to_le_bytes());
                    }
                } else {
                    output[destination..destination + data.len()].copy_from_slice(&data);
                }
            }
        }
        self.stats.device_to_host_bytes += bytes;
        Ok(output)
    }

    /// Rebuild authoritative store validity in element coordinates at the distributed version.
    ///
    /// Requires a materialized nonzero width and partition IDs matching admitted vector indices.
    /// Halo validity is deliberately excluded so a new publication forces fresh halo planning.
    ///
    /// # Errors
    /// Returns missing partition/placement/store or invalid element-range errors.
    pub(super) fn owned_valid_ranges(
        &self,
        distributed: &Distributed,
    ) -> HostResult<Vec<plan::VersionedRange>> {
        distributed
            .physical
            .iter()
            .map(|physical| {
                let partition = self
                    .partitions
                    .get(physical.partition as usize)
                    .ok_or_else(|| failure("partition is absent"))?
                    .partition_id();
                let store = self
                    .placement()?
                    .partition(partition)
                    .ok_or_else(|| failure("store placement is absent"))?
                    .store();
                Ok(plan::VersionedRange::new(
                    store,
                    plan::ElementRange::new(
                        physical.owned.start / distributed.width,
                        physical.owned.end / distributed.width,
                    )?,
                    plan::BufferVersion::new(distributed.version),
                ))
            })
            .collect()
    }

    /// Translate missing halo ranges into source/destination private-byte transfer requests.
    ///
    /// A zero radius returns no jobs without looking up the buffer; replicas also need none.
    /// Sharded requests are planned against current element-range validity and version. Each
    /// job receives a fresh completion ID, but this method performs no worker effects or validity
    /// publication. The caller must begin and finish jobs before boundary consumers run.
    ///
    /// # Errors
    /// Returns absent/unmaterialized buffers, invalid planner state/radius, missing source or
    /// destination stores, byte-offset overflow, or identity exhaustion.
    pub(super) fn plan_halo_jobs(&mut self, id: u64, radius: u64) -> HostResult<Vec<HaloJob>> {
        if radius == 0 {
            return Ok(vec![]);
        }
        let buffer = self
            .buffers
            .get(&id)
            .ok_or_else(|| failure("logical buffer is absent"))?;
        let distributed = buffer
            .distributed
            .as_ref()
            .ok_or_else(|| failure("buffer is not materialized"))?;
        let Some(ownership) = &distributed.ownership else {
            return Ok(vec![]);
        };
        let state = plan::BufferState::new(
            plan::BufferIdentity::new(
                self.placement()?.job(),
                plan::BufferId::new(id),
                plan::BufferGeneration::new(1),
            ),
            distributed.width,
            plan::BufferVersion::new(distributed.version),
            None,
            ownership.clone(),
            distributed.valid.clone(),
            self.placement()?,
        )?;
        let halos = state.plan_halos(radius)?;
        let physical = distributed.physical.clone();
        let width = distributed.width;
        let mut jobs = Vec::new();
        for transfer in halos.transfers() {
            let source_partition =
                u32::try_from(transfer.source().store().get()).map_err(failure)?;
            let destination_partition =
                u32::try_from(transfer.destination().store().get()).map_err(failure)?;
            let source = physical
                .iter()
                .find(|physical| physical.partition == source_partition)
                .ok_or_else(|| failure("halo source store is absent"))?;
            let destination = physical
                .iter()
                .find(|physical| physical.partition == destination_partition)
                .ok_or_else(|| failure("halo destination store is absent"))?;
            let global = transfer
                .range()
                .start()
                .checked_mul(width)
                .ok_or_else(|| failure("halo offset overflows"))?;
            let completion = self.id()?;
            jobs.push(HaloJob {
                buffer: id,
                source_worker: source.worker,
                destination_worker: destination.worker,
                destination_partition,
                destination_store: transfer.destination(),
                range: transfer.range(),
                transfer: wire::PeerRange {
                    source: source.remote,
                    destination: destination.remote,
                    source_byte_offset: global - source.origin,
                    destination_byte_offset: global - destination.origin,
                    bytes: transfer.bytes(),
                    version: wire::Version(transfer.version().get()),
                    produced: wire::CompletionId(source.after),
                    consumers: vec![],
                    completion: wire::CompletionId(completion),
                },
                asynchronous: false,
            });
        }
        Ok(jobs)
    }

    /// Start planned movement without publishing destination validity.
    ///
    /// In-process transfers across workers stage bytes through the coordinator. Network transfers
    /// across workers use split-phase snapshots only when `overlap` is allowed; same-worker and
    /// non-overlapped transfers await completion immediately. `asynchronous` marks jobs needing
    /// explicit observation by `finish_halos`.
    ///
    /// # Errors
    /// Returns worker read/write/transfer errors. Earlier jobs may already have moved bytes or
    /// left pending transfers; callers must not resume a failed launch as if no work began.
    pub(super) fn begin_halos(&mut self, jobs: &mut [HaloJob], overlap: bool) -> HostResult<()> {
        let result = (|| -> HostResult<()> {
            for job in jobs {
                if self.config.local && job.source_worker != job.destination_worker {
                    let transfer = &job.transfer;
                    let bytes = self.endpoints[job.source_worker]
                        .read(
                            transfer.source,
                            transfer.source_byte_offset,
                            transfer.bytes,
                            transfer.version.0,
                            transfer.produced.0,
                        )
                        .map_err(failure)?;
                    self.endpoints[job.destination_worker]
                        .write(
                            transfer.destination,
                            transfer.destination_byte_offset,
                            transfer.version.0,
                            &bytes,
                        )
                        .map_err(failure)?;
                } else if overlap
                    && !self.config.local
                    && job.source_worker != job.destination_worker
                {
                    self.endpoints[job.source_worker]
                        .begin_transfer(job.transfer.clone())
                        .map_err(failure)?;
                    job.asynchronous = true;
                } else {
                    self.endpoints[job.source_worker]
                        .transfer(job.transfer.clone())
                        .map_err(failure)?;
                }
            }
            Ok(())
        })();
        if result.is_err() {
            for endpoint in &mut self.endpoints {
                endpoint.abandon_transfers();
            }
        }
        result
    }

    /// Observe all asynchronous jobs before publishing any of this slice's halo validity.
    ///
    /// Adds destination dependencies except for coordinator-staged local cross-worker copies,
    /// whose writes already completed without a transfer ID on the destination. Counts bytes and
    /// transfers per job; the method is a one-shot publication step, not idempotent accounting.
    ///
    /// # Errors
    /// Returns transfer observation or missing buffer/store metadata errors. Publication can be
    /// partial if metadata disappears during the second loop; callers own terminal failure policy.
    pub(super) fn finish_halos(&mut self, jobs: &[HaloJob]) -> HostResult<()> {
        let result = (|| -> HostResult<()> {
            for job in jobs.iter().filter(|job| job.asynchronous) {
                self.endpoints[job.source_worker]
                    .finish_transfers(&[job.transfer.completion])
                    .map_err(failure)?;
            }
            // Do not advertise a halo until every asynchronous copy in the group is observed.
            for job in jobs {
                let buffer = self
                    .buffers
                    .get_mut(&job.buffer)
                    .ok_or_else(|| failure("logical buffer vanished"))?;
                let distributed = buffer
                    .distributed
                    .as_mut()
                    .ok_or_else(|| failure("private store vanished"))?;
                distributed.valid.push(plan::VersionedRange::new(
                    job.destination_store,
                    job.range,
                    plan::BufferVersion::new(job.transfer.version.0),
                ));
                if !(self.config.local && job.source_worker != job.destination_worker) {
                    let destination = distributed
                        .physical
                        .iter_mut()
                        .find(|physical| physical.partition == job.destination_partition)
                        .ok_or_else(|| failure("halo destination vanished"))?;
                    destination.halo_waits.push(job.transfer.completion);
                }
                if let Some(span) = &mut self.stats.span {
                    span.transfers += 1;
                    span.moved_bytes += job.transfer.bytes;
                    if self.config.local || job.source_worker == job.destination_worker {
                        span.host_staged_bytes += job.transfer.bytes;
                    } else {
                        span.peer_bytes += job.transfer.bytes;
                    }
                }
            }
            Ok(())
        })();
        if result.is_err() {
            for endpoint in &mut self.endpoints {
                endpoint.abandon_transfers();
            }
        }
        result
    }

    /// Exercise synchronous halo planning, movement, and publication in focused runtime tests.
    ///
    /// Returns the same planner/effect errors as the three individual phases.
    #[cfg(test)]
    pub(super) fn cohere(&mut self, id: u64, radius: u64) -> HostResult<()> {
        let mut jobs = self.plan_halo_jobs(id, radius)?;
        self.begin_halos(&mut jobs, false)?;
        self.finish_halos(&jobs)
    }

    /// Forget a logical buffer, release its materialized allocations, and refresh worker receipts.
    ///
    /// For an already failed runtime, forgetting an absent ID is allowed and performs no effects.
    /// Otherwise the logical record is removed before worker release and is not restored on error.
    ///
    /// # Errors
    /// Returns unknown-buffer, missing-endpoint, worker release, or statistics refresh errors.
    /// Staging-only buffers have no private allocations to release.
    pub(super) fn release_buffer(&mut self, id: u64) -> HostResult<()> {
        if self.failed {
            self.buffers.remove(&id);
            return Ok(());
        }
        let buffer = self
            .buffers
            .remove(&id)
            .ok_or_else(|| failure("unknown logical buffer"))?;
        if let Some(distributed) = buffer.distributed {
            for physical in distributed.physical {
                self.endpoints
                    .get_mut(physical.worker)
                    .ok_or_else(|| failure("private endpoint is unavailable during release"))?
                    .release(physical.remote)
                    .map_err(failure)?;
            }
        }
        self.refresh()
    }
}

/// One planned element-range halo copy plus its translated wire request and observation state.
///
/// The range/store pair is used only after successful movement to publish destination validity.
/// This record does not itself own remote allocations or cancel an in-flight transfer.
pub(super) struct HaloJob {
    /// Runtime-local logical buffer ID whose validity will be updated.
    buffer: u64,
    /// Source endpoint index in configured worker order.
    source_worker: usize,
    /// Destination endpoint index; distinct local indices require coordinator staging.
    destination_worker: usize,
    /// Dense global partition ID used to attach destination launch dependencies.
    destination_partition: u32,
    /// Planner store identity receiving the newly valid element range.
    destination_store: plan::StoreLocation,
    /// Global element range, not private byte coordinates.
    range: plan::ElementRange,
    /// Versioned private-byte copy request, producer dependency, and fresh completion ID.
    transfer: wire::PeerRange,
    /// True only after split-phase network acceptance; completion still needs observation.
    asynchronous: bool,
}
