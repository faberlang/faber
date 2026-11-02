use super::buffers::HaloJob;
use super::{
    Arg, BTreeMap, ClusterRuntime, HostError, HostResult, ModuleId, PartitionBinding, failure,
    plan, wire,
};
use std::collections::BTreeSet;

type Fields = BTreeMap<usize, (u64, PartitionBinding)>;
type Batches = Vec<Vec<wire::Launch>>;

struct LaneSlice {
    partition: u32,
    range: plan::ElementRange,
    interior: bool,
}

fn buffer_arg(args: &[Arg<'_>], argument: usize) -> HostResult<(u64, u64, u64)> {
    match args.get(argument) {
        Some(Arg::Buffer {
            id,
            offset_bytes,
            span_bytes,
        }) => Ok((*id, *offset_bytes, *span_bytes)),
        _ => Err(failure("typed tensor binding is not a logical buffer")),
    }
}
fn radius(binding: &PartitionBinding) -> u64 {
    binding
        .read_offsets
        .map_or(0, |(low, high)| low.unsigned_abs().max(high.unsigned_abs()))
}

impl ClusterRuntime {
    fn prepare_lane_fields(
        &mut self,
        args: &[Arg<'_>],
        lanes: u64,
        bindings: &[PartitionBinding],
        fault: Option<usize>,
    ) -> HostResult<Fields> {
        let mut fields = BTreeMap::new();
        for binding in bindings {
            let (id, offset, span) = buffer_arg(args, binding.argument)?;
            if offset != 0
                || binding.elements != lanes
                || span
                    != binding
                        .elements
                        .checked_mul(binding.element_bytes)
                        .ok_or_else(|| failure("binding extent overflows"))?
            {
                return Err(HostError::device_unsupported(
                    "private lane binding is not the full compiler-proven lane domain",
                ));
            }
            self.materialize(
                id,
                binding.element_bytes,
                binding.elements,
                true,
                radius(binding),
                false,
            )?;
            fields.insert(binding.argument, (id, binding.clone()));
        }
        for (argument, arg) in args.iter().enumerate() {
            if fields.contains_key(&argument) {
                continue;
            }
            if let Arg::Buffer { id, .. } = arg {
                let bytes = self
                    .buffers
                    .get(id)
                    .and_then(|buffer| buffer.handle.len_bytes())
                    .ok_or_else(|| failure("extra launch buffer is absent"))?;
                self.materialize(*id, 1, bytes, false, 0, fault == Some(argument))?;
            }
        }
        Ok(fields)
    }

    fn lane_halos(&mut self, fields: &Fields) -> HostResult<Vec<HaloJob>> {
        let mut needed = BTreeMap::<u64, u64>::new();
        for (id, binding) in fields
            .values()
            .filter(|(_, binding)| binding.read_offsets.is_some())
        {
            needed
                .entry(*id)
                .and_modify(|prior| *prior = (*prior).max(radius(binding)))
                .or_insert_with(|| radius(binding));
        }
        let mut jobs = Vec::new();
        for (id, radius) in needed {
            jobs.extend(self.plan_halo_jobs(id, radius)?);
        }
        Ok(jobs)
    }

    fn lane_slices(
        &self,
        lanes: u64,
        halo: u64,
        overlap: bool,
    ) -> HostResult<(Vec<LaneSlice>, Vec<LaneSlice>)> {
        let ownership = plan::OwnershipMap::contiguous(lanes, self.placement()?)?;
        let mut interiors = Vec::new();
        let mut boundaries = Vec::new();
        for (index, owned) in ownership.ranges().iter().enumerate() {
            let range = owned.range();
            if range.is_empty() {
                continue;
            }
            let partition = u32::try_from(index).map_err(failure)?;
            if overlap && range.len() > halo.saturating_mul(2) {
                let middle = plan::ElementRange::new(range.start() + halo, range.end() - halo)?;
                interiors.push(LaneSlice {
                    partition,
                    range: middle,
                    interior: true,
                });
                boundaries.push(LaneSlice {
                    partition,
                    range: plan::ElementRange::new(range.start(), middle.start())?,
                    interior: false,
                });
                boundaries.push(LaneSlice {
                    partition,
                    range: plan::ElementRange::new(middle.end(), range.end())?,
                    interior: false,
                });
            } else {
                boundaries.push(LaneSlice {
                    partition,
                    range,
                    interior: false,
                });
            }
        }
        Ok((interiors, boundaries))
    }

    fn lane_resources(
        &self,
        args: &[Arg<'_>],
        fields: &Fields,
        slice: &LaneSlice,
        fault: Option<usize>,
        fault_seen: bool,
    ) -> HostResult<(
        Vec<wire::BufferBinding>,
        Vec<wire::InlineBinding>,
        Vec<wire::CompletionId>,
    )> {
        let mut resources = Vec::new();
        let mut scalars = Vec::new();
        let mut waits = BTreeSet::from([wire::CompletionId(0)]);
        for (argument, arg) in args.iter().enumerate() {
            let slot = u32::try_from(argument).map_err(failure)?;
            match arg {
                Arg::Bytes(bytes) => scalars.push(wire::InlineBinding {
                    slot,
                    data: bytes.to_vec(),
                }),
                Arg::Buffer {
                    id,
                    offset_bytes,
                    span_bytes,
                } => {
                    let buffer = self
                        .buffers
                        .get(id)
                        .ok_or_else(|| failure("logical binding is absent"))?;
                    let distributed = buffer
                        .distributed
                        .as_ref()
                        .ok_or_else(|| failure("private binding is absent"))?;
                    let physical = distributed
                        .physical
                        .iter()
                        .find(|physical| physical.partition == slice.partition)
                        .ok_or_else(|| failure("partition has no private binding"))?;
                    let field = fields.get(&argument);
                    let is_fault = fault == Some(argument);
                    let written = field.is_some_and(|(_, binding)| binding.written) || is_fault;
                    let (byte_offset, byte_len, origin) = if let Some((_, binding)) = field {
                        // Reuse can leave a wider allocation than this launch's refreshed halo.
                        let halo = if slice.interior { 0 } else { radius(binding) };
                        let origin = (physical.owned.start / distributed.width)
                            .saturating_sub(halo)
                            * distributed.width;
                        let end = (physical.owned.end / distributed.width)
                            .saturating_add(halo)
                            .min(distributed.elements)
                            * distributed.width;
                        (origin - physical.origin, end - origin, origin)
                    } else {
                        (*offset_bytes, *span_bytes, 0)
                    };
                    let write_bytes = if written {
                        let (start, len) = match field {
                            Some((_, binding)) => (
                                slice.range.start() * binding.element_bytes - origin,
                                slice.range.len() * binding.element_bytes,
                            ),
                            None => (0, byte_len),
                        };
                        Some(wire::GlobalRange { start, len })
                    } else {
                        None
                    };
                    let target = distributed
                        .version
                        .checked_add(1)
                        .ok_or_else(|| failure("buffer version overflows"))?;
                    let expected = if is_fault && fault_seen {
                        target
                    } else if distributed.ownership.is_none() {
                        physical.version_for(byte_offset..byte_offset + byte_len)?
                    } else {
                        physical.version
                    };
                    resources.push(wire::BufferBinding {
                        slot,
                        handle: physical.remote,
                        byte_offset,
                        byte_len,
                        logical_bytes: buffer
                            .handle
                            .len_bytes()
                            .ok_or_else(|| failure("buffer extent is absent"))?,
                        origin_bytes: origin,
                        version: wire::Version(expected),
                        writable: written,
                        write_bytes,
                        write_version: wire::Version(if written { target } else { expected }),
                    });
                    waits.insert(wire::CompletionId(physical.after));
                    if !slice.interior {
                        waits.extend(physical.halo_waits.iter().copied());
                    }
                }
            }
        }
        Ok((resources, scalars, waits.into_iter().collect()))
    }

    fn lane_batches(
        &mut self,
        logical_call: u64,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        fields: &Fields,
        slices: &[LaneSlice],
        fault: Option<usize>,
        fault_seen: &mut BTreeSet<u32>,
    ) -> HostResult<Batches> {
        let module = self
            .modules
            .get(&module.get())
            .ok_or_else(|| failure("module is absent"))?;
        let artifact = module.artifact;
        let entry = *module
            .entries
            .get(entry)
            .ok_or_else(|| failure("entry is absent"))?;
        let mut batches: Batches = (0..self.endpoints.len()).map(|_| Vec::new()).collect();
        for slice in slices {
            let worker = self.endpoint_for_partition(slice.partition)?;
            let completion = wire::CompletionId(self.id()?);
            let (bindings, scalars, waits) = self.lane_resources(
                args,
                fields,
                slice,
                fault,
                fault_seen.contains(&slice.partition),
            )?;
            batches[worker].push(wire::Launch {
                artifact,
                entry,
                logical_call,
                partition: slice.partition,
                window: wire::LaunchWindow {
                    global: wire::GlobalRange {
                        start: slice.range.start(),
                        len: slice.range.len(),
                    },
                    allocation_origin: slice.range.start(),
                    allocation_len: slice.range.len(),
                },
                bindings,
                scalars,
                waits,
                completion,
            });
            fault_seen.insert(slice.partition);
        }
        Ok(batches)
    }

    fn execute_lane_batches(&mut self, batches: &Batches) -> HostResult<BTreeMap<u32, u64>> {
        for (worker, batch) in batches.iter().enumerate() {
            if !batch.is_empty() {
                self.endpoints[worker]
                    .submit(batch.clone())
                    .map_err(failure)?;
            }
        }
        let mut completed = BTreeMap::new();
        for (worker, batch) in batches.iter().enumerate() {
            let completions: Vec<_> = batch.iter().map(|launch| launch.completion).collect();
            if !completions.is_empty() {
                self.endpoints[worker]
                    .complete(&completions)
                    .map_err(failure)?;
            }
            for launch in batch {
                completed.insert(launch.partition, launch.completion.0);
            }
        }
        Ok(completed)
    }

    fn commit_lane_versions(
        &mut self,
        args: &[Arg<'_>],
        fields: &Fields,
        fault: Option<usize>,
        completed: &BTreeMap<u32, u64>,
    ) -> HostResult<()> {
        let mut written: BTreeSet<u64> = fields
            .values()
            .filter(|(_, binding)| binding.written)
            .map(|(id, _)| *id)
            .collect();
        if let Some(argument) = fault {
            written.insert(buffer_arg(args, argument)?.0);
        }
        for id in written {
            let mut buffer = self
                .buffers
                .remove(&id)
                .ok_or_else(|| failure("written logical buffer vanished"))?;
            let result = (|| {
                let distributed = buffer
                    .distributed
                    .as_mut()
                    .ok_or_else(|| failure("written private buffer vanished"))?;
                distributed.version = distributed
                    .version
                    .checked_add(1)
                    .ok_or_else(|| failure("buffer version overflows"))?;
                for physical in &mut distributed.physical {
                    if let Some(completion) = completed.get(&physical.partition) {
                        if distributed.ownership.is_none() {
                            let argument = fault
                                .ok_or_else(|| failure("replica write has no fault binding"))?;
                            let (_, offset, span) = buffer_arg(args, argument)?;
                            physical.set_version(offset..offset + span, distributed.version)?;
                        }
                        physical.version = distributed.version;
                        physical.after = *completion;
                        physical.halo_waits.clear();
                    }
                }
                distributed.valid = if distributed.ownership.is_some() {
                    self.owned_valid_ranges(distributed)?
                } else {
                    vec![]
                };
                Ok(())
            })();
            self.buffers.insert(id, buffer);
            result?;
        }
        Ok(())
    }

    pub(super) fn launch_lanes(
        &mut self,
        logical_call: u64,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        lanes: u64,
        bindings: &[PartitionBinding],
        fault: Option<usize>,
    ) -> HostResult<()> {
        let fields = self.prepare_lane_fields(args, lanes, bindings, fault)?;
        let halo = fields
            .values()
            .map(|(_, binding)| radius(binding))
            .max()
            .unwrap_or(0);
        let reads: BTreeSet<_> = fields
            .values()
            .filter(|(_, binding)| binding.read_offsets.is_some())
            .map(|(id, _)| *id)
            .collect();
        let aliases = fields
            .values()
            .any(|(id, binding)| binding.written && reads.contains(id));
        let overlap = halo > 0 && !aliases;
        let (interiors, boundaries) = self.lane_slices(lanes, halo, overlap)?;
        let mut jobs = self.lane_halos(&fields)?;
        self.begin_halos(&mut jobs, overlap)?;
        let mut fault_seen = BTreeSet::new();
        let mut completed = BTreeMap::new();
        if !interiors.is_empty() {
            let batches = self.lane_batches(
                logical_call,
                module,
                entry,
                args,
                &fields,
                &interiors,
                fault,
                &mut fault_seen,
            )?;
            completed.extend(self.execute_lane_batches(&batches)?);
        }
        self.finish_halos(&jobs)?;
        let batches = self.lane_batches(
            logical_call,
            module,
            entry,
            args,
            &fields,
            &boundaries,
            fault,
            &mut fault_seen,
        )?;
        completed.extend(self.execute_lane_batches(&batches)?);
        self.commit_lane_versions(args, &fields, fault, &completed)?;
        if let Some(span) = &mut self.stats.span {
            span.split_launches += 1;
        }
        Ok(())
    }

    pub(super) fn launch_sum(
        &mut self,
        args: &[Arg<'_>],
        source: usize,
        destination: usize,
        elements: u64,
    ) -> HostResult<()> {
        let (source, source_offset, source_span) = buffer_arg(args, source)?;
        let (destination, destination_offset, destination_span) = buffer_arg(args, destination)?;
        if source_offset != 0
            || source_span
                != elements
                    .checked_mul(4)
                    .ok_or_else(|| failure("sum extent overflows"))?
            || destination_span != 4
            || elements > u64::from(u32::MAX)
        {
            return Err(HostError::device_unsupported(
                "private sum does not match the proven i32 identity operation",
            ));
        }
        self.materialize(source, 4, elements, true, 0, false)?;
        let physical = self
            .buffers
            .get(&source)
            .and_then(|buffer| buffer.distributed.as_ref())
            .ok_or_else(|| failure("sum source is absent"))?
            .physical
            .clone();
        let mut total = 0i64;
        for physical in physical {
            let completion = self.id()?;
            let elements =
                u32::try_from((physical.owned.end - physical.owned.start) / 4).map_err(failure)?;
            let partial = self.endpoints[physical.worker]
                .reduce(
                    physical.remote,
                    physical.owned.start - physical.origin,
                    elements,
                    physical.version,
                    physical.after,
                    completion,
                )
                .map_err(failure)?;
            total = total
                .checked_add(partial)
                .ok_or_else(|| failure("sum i64 intermediate overflows"))?;
        }
        let value = i32::try_from(total).map_err(|_| {
            HostError::device_kernel_fault("i32 sum overflows at destination store", vec![])
        })?;
        let handle = self
            .buffers
            .get(&destination)
            .ok_or_else(|| failure("sum destination is absent"))?
            .handle
            .clone();
        self.write_logical(&handle, destination_offset, &value.to_le_bytes())
    }
}

#[cfg(test)]
#[path = "launch_test.rs"]
mod tests;
