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
    fast_producer: Option<FastCall>,
    fast_combine: Option<FastCall>,
    fast_calls: u32,
}

struct FastTensor {
    tensor: Weak<RefCell<TensorValue>>,
    data: std::sync::Weak<DenseCell>,
    shape: Vec<i64>,
    strides: Vec<isize>,
    token: DeviceToken,
    optional_elements: bool,
}

struct FastCall {
    function: MirFunctionId,
    unsigned: bool,
    tensors: Vec<FastTensor>,
}

impl FastCall {
    fn capture(function: MirFunctionId, args: &[Value], start: u32) -> Option<Self> {
        let unsigned = match args.first()? {
            Value::Int(n) if *n == i64::from(start) => false,
            Value::UInt(n) if *n == u64::from(start) => true,
            _ => return None,
        };
        let mut tensors = Vec::with_capacity(args.len().saturating_sub(1));
        for arg in &args[1..] {
            let Value::Tensor(tensor) = arg else {
                return None;
            };
            let value = tensor.try_borrow().ok()?;
            let (token, true) = value.device_residency()? else {
                return None;
            };
            let elements = value
                .shape
                .iter()
                .try_fold(1usize, |n, d| n.checked_mul(usize::try_from(*d).ok()?))?;
            if value.offset != 0
                || !value.is_contiguous()
                || elements != value.data.len()
                || value.edge_base.is_some()
                || !value.edge_ops.is_empty()
            {
                return None;
            }
            tensors.push(FastTensor {
                tensor: Rc::downgrade(tensor),
                data: Arc::downgrade(&value.data),
                shape: value.shape.clone(),
                strides: value.strides.clone(),
                token,
                optional_elements: value.optional_elements,
            });
        }
        Some(Self {
            function,
            unsigned,
            tensors,
        })
    }

    fn matches(&self, function: MirFunctionId, args: &[Value], start: u32) -> bool {
        if self.function != function || args.len() != self.tensors.len() + 1 {
            return false;
        }
        let scalar_ok = match args.first() {
            Some(Value::Int(n)) if !self.unsigned => *n == i64::from(start),
            Some(Value::UInt(n)) if self.unsigned => *n == u64::from(start),
            _ => false,
        };
        scalar_ok
            && self.tensors.iter().zip(&args[1..]).all(|(saved, arg)| {
                let Value::Tensor(tensor) = arg else {
                    return false;
                };
                if saved.tensor.as_ptr() != Rc::as_ptr(tensor) {
                    return false;
                }
                let Ok(value) = tensor.try_borrow() else {
                    return false;
                };
                saved.data.as_ptr() == Arc::as_ptr(&value.data)
                    && value.shape == saved.shape
                    && value.strides == saved.strides
                    && value.offset == 0
                    && value.edge_base.is_none()
                    && value.edge_ops.is_empty()
                    && value.optional_elements == saved.optional_elements
                    && value.device_residency() == Some((saved.token, true))
            })
    }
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
    pub(super) fn capture_fast_fusion_call(
        &mut self,
        function: MirFunctionId,
        args: &[Value],
        entry: &str,
    ) {
        if self.metal_fusion.is_none() {
            return;
        }
        static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *DISABLED.get_or_init(|| std::env::var_os("FABER_TEST_NO_HOST_FAST").is_some()) {
            return;
        }
        let direct = self.genus.get(entry).is_none_or(|row| row.is_empty())
            && self.resource_sources.get(entry).is_none_or(|row| {
                row.iter().enumerate().all(|(index, source)| {
                    source
                        .is_none_or(|source| source.field.is_none() && source.param_index == index)
                })
            });
        if !direct {
            return;
        }
        let Some(s) = self.metal_fusion.as_mut() else {
            return;
        };
        if s.pairs == 0 && s.awaiting_combine {
            let captured = FastCall::capture(function, args, 0);
            s.fast_producer = captured.filter(|call| {
                call.tensors.len() == 3
                    && call
                        .tensors
                        .iter()
                        .zip(&s.producer_slots[1..4])
                        .all(|(tensor, slot)| {
                            buffer(slot).is_some_and(|(id, _)| id == tensor.token.0)
                        })
            });
        } else if s.pairs == 1 && !s.awaiting_combine && s.combine.is_some() {
            let captured = FastCall::capture(function, args, 0);
            let output = s
                .combine
                .as_ref()
                .and_then(|c| buffer(&c.output))
                .map(|(id, _)| id);
            s.fast_combine = captured.filter(|call| {
                call.tensors.len() == 2
                    && call.tensors[0].token.0 == s.scratch
                    && Some(call.tensors[1].token.0) == output
            });
        }
    }

    fn fast_fusion_resident(&self, s: &FusionState) -> bool {
        s.fast_producer.iter().chain(&s.fast_combine).flat_map(|t| &t.tensors).all(|t| {
            matches!(self.residency.get_resolved(t.token.0), Some((id, Residency::Resident(v)))
                if id == t.token.0 && v.handle.id() == id && std::sync::Weak::ptr_eq(&v.data, &t.data))
        })
    }

    pub(super) fn try_fast_fusion_call(
        &mut self,
        function: MirFunctionId,
        args: &[Value],
    ) -> HostResult<bool> {
        let Some(mut s) = self.metal_fusion.take() else {
            return Ok(false);
        };
        let template = if s.awaiting_combine {
            &s.fast_combine
        } else {
            &s.fast_producer
        };
        let entry = if s.awaiting_combine {
            s.combine.as_ref().map(|c| c.entry.as_str())
        } else {
            Some(s.producer_entry.as_str())
        };
        let valid = self.faults.owner().is_none()
            && s.pairs > 0
            && s.combine.is_some()
            && s.fast_producer.is_some()
            && s.fast_combine.is_some()
            && self.session.pending_proven_count() == s.commands
            && self.session.proven_revision() == s.revision
            && template
                .as_ref()
                .is_some_and(|t| t.matches(function, args, s.next_start))
            && self.fast_fusion_resident(&s)
            && entry
                .and_then(|entry| self.kir_launches.get(entry))
                .is_some_and(|counts| !counts.is_empty());
        if !valid {
            if s.fast_calls > 0 {
                self.session.flush_proven()?;
            } else {
                if s.pairs > 0 {
                    s.fast_producer = None;
                    s.fast_combine = None;
                }
                self.metal_fusion = Some(s);
            }
            return Ok(false);
        }
        // SAFETY: the first pair was admitted by the structural fusion proof;
        // identity, layout, coherence and queue revision are unchanged.
        unsafe { self.session.extend_proven_pair(s.next_start) }?;
        self.settlement_proven = false;
        s.commands += 1;
        s.revision = self.session.proven_revision();
        s.fast_calls += 1;
        let Some(count) = entry
            .and_then(|entry| self.kir_launches.get_mut(entry))
            .and_then(|counts| counts.first_mut())
        else {
            self.session.flush_proven()?;
            return Ok(false);
        };
        *count += 1;
        if !s.awaiting_combine {
            s.awaiting_combine = true;
            self.metal_fusion = Some(s);
            return Ok(true);
        }
        s.awaiting_combine = false;
        s.pairs += 1;
        self.finish_fusion_pair(s)
    }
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
                    fast_producer: None,
                    fast_combine: None,
                    fast_calls: 0,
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
            let Some(cached) = self.metal_fused_cache.get(&key) else {
                self.session.flush_proven()?;
                return Ok(false);
            };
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
        self.finish_fusion_pair(s)
    }

    fn finish_fusion_pair(&mut self, mut s: FusionState) -> HostResult<bool> {
        let Some(c) = s.combine.as_ref() else {
            self.session.flush_proven()?;
            return Ok(false);
        };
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
            if s.fast_calls > 0 && std::env::var("FABER_TEST_HOST_PROFILE").as_deref() == Ok("1") {
                eprintln!("metal fusion host fast calls: {}", s.fast_calls);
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
