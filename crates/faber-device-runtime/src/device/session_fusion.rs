//! Opt-in capture of one proven producer/combine window.
use super::*;

struct Combine {
    entry: String,
    class_id: usize,
    shapes: Vec<Vec<u64>>,
    geometry: LaunchGeometry,
    output: LaunchSlot,
    module: SessionHandle,
    plan: Arc<super::super::metal_schedule::ProducerPlan>,
}

pub(super) struct CachedCombine {
    producer_shapes: Vec<Vec<u64>>,
    combine_shapes: Vec<Vec<u64>>,
    module: SessionHandle,
    plan: Arc<super::super::metal_schedule::ProducerPlan>,
}

pub(super) struct FusionState {
    producer_entry: String,
    producer_class: usize,
    producer_program: Arc<radix_kir::Program>,
    producer_shapes: Vec<Vec<u64>>,
    producer_plan: Arc<super::super::metal_schedule::ProducerPlan>,
    producer_module: SessionHandle,
    producer_geometry: LaunchGeometry,
    producer_slots: Vec<LaunchSlot>,
    readonly: [SessionHandle; 2],
    scratch: u64,
    next_start: u32,
    pairs: u32,
    awaiting_combine: bool,
    commands: usize,
    revision: u64,
    combine: Option<Combine>,
}

fn scalar(slot: &LaunchSlot) -> Option<u32> {
    let LaunchSlot::Bytes(bytes) = slot else {
        return None;
    };
    if bytes.as_slice().len() != 8 {
        return None;
    }
    u32::try_from(i32::from_le_bytes(bytes.as_slice()[..4].try_into().ok()?)).ok()
}
fn buffer(slot: &LaunchSlot) -> Option<(u64, u64)> {
    match slot {
        LaunchSlot::Buffer {
            id,
            offset: 0,
            span_bytes,
        } => Some((*id, *span_bytes)),
        _ => None,
    }
}
fn valid_record(slot: &LaunchSlot, reservation: Option<&Reservation>) -> bool {
    let Some(record) = reservation else {
        return false;
    };
    matches!(slot, LaunchSlot::Record { id, offset, span_bytes } if *id == record.arena.id() && *offset == record.offset && *span_bytes == record.size && record.kir && record.size == radix_device_core::runtime::FAULT_RECORD_BYTES)
}

impl SessionKernelDispatcher {
    /// An unexpected command or observation invalidates the local sequence.
    /// The session owns the original commands and drains them in program order.
    pub(super) fn drain_metal_fusion(&mut self) -> HostResult<()> {
        self.metal_fusion = None;
        self.session.flush_proven()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_metal_fusion(
        &mut self,
        unit: &KernelUnit,
        class: &KirClass,
        shapes: &[Vec<u64>],
        geometry: LaunchGeometry,
        slots: &[LaunchSlot],
        reservation: Option<&Reservation>,
        alternative: Option<&(SessionHandle, LaunchGeometry, [SessionHandle; 2])>,
    ) -> HostResult<bool> {
        if !super::super::metal_schedule::fused_enabled() {
            return Ok(false);
        }
        let mut state = self.metal_fusion.take();
        if state.as_ref().is_some_and(|s| {
            self.session.pending_proven_count() != s.commands
                || self.session.proven_revision() != s.revision
        }) {
            state = None;
        }
        if self.faults.owner().is_some()
            || self.spanned
            || self.private_facts_enabled
            || self.faults.has_recoverable_sites(&unit.entry)
        {
            if state.is_some() {
                self.session.flush_proven()?;
            }
            return Ok(false);
        }
        if let Some((module, producer_geometry, readonly)) = alternative {
            let Some(start) = slots.first().and_then(scalar) else {
                if state.is_some() {
                    self.session.flush_proven()?;
                }
                return Ok(false);
            };
            if state.is_none() && start == 0 && self.session.pending_proven_count() == 0 {
                let Some(program) = self.metal_candidates.get(&unit.entry).cloned() else {
                    return Ok(false);
                };
                let Some(plan) = self
                    .metal_plans
                    .get(&class.class_id)
                    .and_then(|p| p.plan.clone())
                else {
                    return Ok(false);
                };
                let Some((scratch, _)) = slots.get(3).and_then(buffer) else {
                    return Ok(false);
                };
                state = Some(FusionState {
                    producer_entry: unit.entry.clone(),
                    producer_class: class.class_id,
                    producer_program: program,
                    producer_shapes: shapes.to_vec(),
                    producer_plan: plan,
                    producer_module: *module,
                    producer_geometry: *producer_geometry,
                    producer_slots: slots.to_vec(),
                    readonly: *readonly,
                    scratch,
                    next_start: 0,
                    pairs: 0,
                    awaiting_combine: false,
                    commands: 0,
                    revision: self.session.proven_revision(),
                    combine: None,
                });
            }
            let Some(mut s) = state else { return Ok(false) };
            let compatible = !s.awaiting_combine
                && s.producer_entry == unit.entry
                && s.producer_class == class.class_id
                && s.producer_shapes == shapes
                && s.producer_module == *module
                && s.producer_geometry == *producer_geometry
                && s.readonly == *readonly
                && start == s.next_start
                && slots.get(3).and_then(buffer) == s.producer_slots.get(3).and_then(buffer)
                && slots.get(1).and_then(buffer) == s.producer_slots.get(1).and_then(buffer)
                && slots.get(2).and_then(buffer) == s.producer_slots.get(2).and_then(buffer);
            if !compatible {
                self.session.flush_proven()?;
                return Ok(false);
            }
            // SAFETY: the selected producer passed the structural, bounds,
            // arithmetic, alias, start and fault checks in metal_producer.
            with_launch_args(slots, |args| unsafe {
                self.session.defer_proven_launch(
                    *module,
                    "scheduled_producer",
                    args,
                    *producer_geometry,
                    readonly,
                )
            })?;
            self.settlement_proven = false;
            s.producer_slots = slots.to_vec();
            s.awaiting_combine = true;
            s.commands += 1;
            s.revision = self.session.proven_revision();
            self.metal_fusion = Some(s);
            return Ok(true);
        }
        let Some(mut s) = state else { return Ok(false) };
        let valid = s.awaiting_combine
            && slots.len() == 4
            && scalar(&slots[0]) == Some(s.next_start)
            && matches!((&slots[0], &s.producer_slots[0]), (LaunchSlot::Bytes(a), LaunchSlot::Bytes(b)) if a.as_slice() == b.as_slice())
            && buffer(&slots[1]) == s.producer_slots.get(3).and_then(buffer)
            && valid_record(&slots[3], reservation)
            && geometry.grid[1..] == [1, 1]
            && geometry.block[1..] == [1, 1]
            && u64::from(geometry.grid[0]) * u64::from(geometry.block[0])
                == u64::from(s.producer_plan.rows);
        let Some((out_id, out_bytes)) = slots.get(2).and_then(buffer) else {
            self.session.flush_proven()?;
            return Ok(false);
        };
        if !matches!(self.residency.get_resolved(out_id), Some((_, Residency::Resident(v))) if v.handle.id() == out_id)
        {
            self.session.flush_proven()?;
            return Ok(false);
        }
        let fault_id = reservation.map(|r| r.arena.id()).unwrap_or(u64::MAX);
        if !valid
            || [s.readonly[0].id(), s.readonly[1].id(), s.scratch, fault_id].contains(&out_id)
            || [s.readonly[0].id(), s.readonly[1].id(), s.scratch].contains(&fault_id)
        {
            self.session.flush_proven()?;
            return Ok(false);
        }
        if let Some(c) = &s.combine {
            if c.entry != unit.entry
                || c.class_id != class.class_id
                || c.shapes != shapes
                || c.geometry != geometry
                || buffer(&c.output) != Some((out_id, out_bytes))
            {
                self.session.flush_proven()?;
                return Ok(false);
            }
        } else {
            let key = (s.producer_class, class.class_id);
            if let Some(cached) = self.metal_fused_cache.get(&key) {
                if cached.producer_shapes != s.producer_shapes || cached.combine_shapes != shapes {
                    self.session.flush_proven()?;
                    return Ok(false);
                }
            } else {
                let Some(program) = self.metal_candidates.get(&unit.entry) else {
                    self.session.flush_proven()?;
                    return Ok(false);
                };
                let Some(plan) = super::super::metal_schedule::fused_candidate(
                    &s.producer_program,
                    &s.producer_shapes,
                    program,
                    shapes,
                ) else {
                    self.session.flush_proven()?;
                    return Ok(false);
                };
                let source = ModuleSource::new(
                    plan.source.as_bytes().to_vec(),
                    vec!["scheduled_fused".to_owned()],
                );
                let module = match self.session.compile(&source) {
                    Ok(module) => module,
                    Err(error) if error.is_recoverable() => {
                        self.session.flush_proven()?;
                        return Ok(false);
                    }
                    Err(error) => return Err(error),
                };
                self.metal_fused_cache.insert(
                    key,
                    CachedCombine {
                        producer_shapes: s.producer_shapes.clone(),
                        combine_shapes: shapes.to_vec(),
                        module,
                        plan: Arc::new(plan),
                    },
                );
            }
            let cached = self
                .metal_fused_cache
                .get(&key)
                .expect("cache entry was inserted");
            let plan = Arc::clone(&cached.plan);
            if plan.rows == 0
                || plan.rows % s.producer_plan.rows != 0
                || u64::from(plan.rows).checked_mul(4) != Some(out_bytes)
                || plan.start_step != s.producer_plan.start_step
                || plan.max_start != s.producer_plan.max_start
                || plan.start_step == 0
                || plan.max_start % plan.start_step != 0
                || (plan.max_start / plan.start_step).checked_add(1)
                    != Some(plan.rows / s.producer_plan.rows)
                || plan.max_terms > s.producer_plan.max_terms
                || plan.prefix_max < s.producer_plan.prefix_max
            {
                self.session.flush_proven()?;
                return Ok(false);
            }
            s.combine = Some(Combine {
                entry: unit.entry.clone(),
                class_id: class.class_id,
                shapes: shapes.to_vec(),
                geometry,
                output: slots[2].clone(),
                module: cached.module,
                plan,
            });
        }
        let input = match self.residency.get_resolved(s.scratch) {
            Some((_, Residency::Resident(v))) if v.handle.id() == s.scratch => v.handle,
            _ => {
                self.session.flush_proven()?;
                return Ok(false);
            }
        };
        // SAFETY: the registered combine verifier proves this exact KIR and
        // shape fault-free with one read-only input and a disjoint output.
        let combine_module = class_module(self, class)?;
        with_launch_args(slots, |args| unsafe {
            self.session.defer_proven_launch(
                combine_module,
                &class.record.stages[0].entry,
                args,
                geometry,
                &[input],
            )
        })?;
        self.settlement_proven = false;
        s.commands += 1;
        s.revision = self.session.proven_revision();
        s.pairs += 1;
        s.awaiting_combine = false;
        let c = s.combine.as_ref().expect("combine was installed");
        if u64::from(s.pairs) * u64::from(s.producer_plan.rows) == u64::from(c.plan.rows) {
            let fused_slots = [
                s.producer_slots[1].clone(),
                s.producer_slots[2].clone(),
                c.output.clone(),
                s.producer_slots[3].clone(),
            ];
            // SAFETY: the registered fused provider proves the entire output
            // and final scratch effects of these fault-free queued commands;
            // input handles are read-only and disjoint from both outputs.
            let fused = with_launch_args(&fused_slots, |args| unsafe {
                self.session.replace_proven(
                    c.module,
                    "scheduled_fused",
                    args,
                    LaunchGeometry::new([c.plan.rows, 1, 1], [128, 1, 1]),
                    &s.readonly,
                )
            })?;
            if let Some(fused) = fused {
                self.remember_launch(fused);
                self.call_launches += 1;
                self.kir_stage_launches += 1;
            } else {
                self.call_launches = self
                    .call_launches
                    .saturating_add(u32::try_from(s.commands).unwrap_or(u32::MAX));
            }
            return Ok(true);
        }
        s.next_start = s
            .next_start
            .checked_add(s.producer_plan.start_step)
            .ok_or_else(|| HostError::invalid_args("fusion start overflow"))?;
        self.metal_fusion = Some(s);
        Ok(true)
    }
}

fn class_module(
    dispatcher: &SessionKernelDispatcher,
    class: &KirClass,
) -> HostResult<SessionHandle> {
    dispatcher
        .kir_modules
        .get(class.module)
        .and_then(|m| m.compiled)
        .ok_or_else(|| HostError::invalid_args("combine module not compiled"))
}
