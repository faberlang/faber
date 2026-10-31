use super::{
    ClusterRuntime, DeviceHandle, DeviceHandleKind, Distributed, HostError, HostResult,
    LogicalBuffer, Physical, RangeVersion, failure, plan, wire,
};

impl ClusterRuntime {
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
                    || radius > distributed.radius
                {
                    return Err(HostError::device_unsupported(
                        "logical buffer is reused with incompatible private layout facts",
                    ));
                }
                distributed.fault |= fault;
                return Ok(());
            }
            let radius = if sharded { radius.max(1) } else { 0 };
            let ownership = if sharded {
                Some(plan::OwnershipMap::contiguous(elements, self.placement()?)?)
            } else {
                None
            };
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
        self.buffers.insert(id, buffer);
        result
    }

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

    pub(super) fn begin_halos(&mut self, jobs: &mut [HaloJob], overlap: bool) -> HostResult<()> {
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
            } else if overlap && !self.config.local && job.source_worker != job.destination_worker {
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
    }

    pub(super) fn finish_halos(&mut self, jobs: &[HaloJob]) -> HostResult<()> {
        for job in jobs.iter().filter(|job| job.asynchronous) {
            self.endpoints[job.source_worker]
                .finish_transfers(&[job.transfer.completion])
                .map_err(failure)?;
        }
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
    }

    #[cfg(test)]
    pub(super) fn cohere(&mut self, id: u64, radius: u64) -> HostResult<()> {
        let mut jobs = self.plan_halo_jobs(id, radius)?;
        self.begin_halos(&mut jobs, false)?;
        self.finish_halos(&jobs)
    }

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

pub(super) struct HaloJob {
    buffer: u64,
    source_worker: usize,
    destination_worker: usize,
    destination_partition: u32,
    destination_store: plan::StoreLocation,
    range: plan::ElementRange,
    transfer: wire::PeerRange,
    asynchronous: bool,
}
