//! Compiler-vs-runtime prepared-region handoff trace and audit verifier.
//!
//! Records actual runtime kernel launches, bound buffer handles and byte ranges,
//! monotonic per-buffer write generations, host readbacks (observations), and
//! deferred fault deliveries during `SessionKernelDispatcher` execution, and
//! audits them against [`PreparedLaunchRegion`] schedules derived from
//! `DeviceProgram` and `DeviceSemantics`.

use super::session_dispatch::Delivered;
#[cfg(test)]
use super::session_dispatch::FaultKind;
use radix_device_core::runtime::LaunchId as SessionLaunchId;
use radix_kir_lower::boundary_abi::PreparedLaunchRegion;
use radix_kir_lower::device_program::{BufferId, LaunchId, RegionId};
use radix_mir::MirFunctionId;
use radix_mir::abi::{MirKernelResourceAccess, RUNTIME_SHAPED_ELEMENT_COUNT};
use std::collections::BTreeMap;
use std::fmt;

/// One storage-buffer binding observed on a runtime kernel launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TracedBufferAccess {
    /// Program-local buffer identity from `KernelUnit::resources`.
    pub buffer_id: BufferId,
    /// Underlying session buffer handle (`SessionHandle::id()`).
    pub session_handle: u64,
    /// Byte offset inside the session buffer.
    pub byte_offset: u64,
    /// Byte span bound for this launch slot.
    pub span_bytes: u64,
    /// Slot access mode (`Read`, `Write`, or `ReadWrite`).
    pub access: MirKernelResourceAccess,
    /// Monotonic runtime write generation of `buffer_id` immediately after this launch.
    pub write_generation_after: u32,
}

/// One physical launch observed by the runtime dispatcher.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeLaunchEvent {
    /// One-based monotonic launch ordinal within this trace.
    pub seq: u64,
    /// Originating MIR function ID of the launched kernel.
    pub function: MirFunctionId,
    /// Logical/physical entry name launched on the session.
    pub entry: String,
    /// Session-returned launch handle, when tracked.
    pub session_launch: Option<SessionLaunchId>,
    /// Ordered storage-buffer slots bound for this launch.
    pub buffers: Vec<TracedBufferAccess>,
}

/// One host download / readback boundary observed by the runtime dispatcher.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeObservationEvent {
    /// Number of runtime launches already issued when the host readback ran.
    pub after_launch_seq: u64,
    /// Session buffer handle downloaded to the host.
    pub session_handle: u64,
    /// First byte downloaded.
    pub byte_offset: u64,
    /// Number of bytes downloaded.
    pub span_bytes: u64,
}

/// Classified fault observed at a delivery point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeFaultKind {
    /// Fatal fault that terminated execution.
    Fatal { text: String },
    /// Recoverable fault routed with its handler owner tag.
    Recoverable { text: String, owner: Option<u64> },
}

/// One fault delivered from the device fault channel during a traced run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeFaultEvent {
    /// Number of runtime launches issued prior to delivery.
    pub after_launch_seq: u64,
    /// MIR function ID of the faulting launch.
    pub function: MirFunctionId,
    /// Entry name of the faulting launch.
    pub entry: String,
    /// Lowest faulting lane reported by the device record, when recoverable.
    pub lane: Option<u64>,
    /// Fatal vs recoverable fault classification.
    pub kind: RuntimeFaultKind,
    /// Session launch IDs covered by the faulting record.
    pub session_launch_ids: Vec<SessionLaunchId>,
}

/// Runtime trace captured across dispatch, host readback, and fault delivery.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HandoffTrace {
    /// Ordered physical launches recorded by the dispatcher.
    pub launches: Vec<RuntimeLaunchEvent>,
    /// Ordered host readbacks recorded at `download`.
    pub observations: Vec<RuntimeObservationEvent>,
    /// Delivered faults recorded at `deliver_faults`.
    pub faults: Vec<RuntimeFaultEvent>,
    /// Current runtime write generation per program buffer ID.
    write_generations: BTreeMap<BufferId, u32>,
}

impl HandoffTrace {
    /// Record one submitted launch and advance runtime write generations for written buffers.
    pub fn record_launch(
        &mut self,
        function: MirFunctionId,
        entry: String,
        session_launch: Option<SessionLaunchId>,
        slots: Vec<(BufferId, u64, u64, u64, MirKernelResourceAccess)>,
    ) {
        let seq = u64::try_from(self.launches.len() + 1).unwrap_or(u64::MAX);
        let mut buffers = Vec::with_capacity(slots.len());
        for (buffer_id, session_handle, byte_offset, span_bytes, access) in slots {
            let gen_slot = self.write_generations.entry(buffer_id).or_insert(0);
            if matches!(
                access,
                MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite
            ) {
                *gen_slot = gen_slot.saturating_add(1);
            }
            buffers.push(TracedBufferAccess {
                buffer_id,
                session_handle,
                byte_offset,
                span_bytes,
                access,
                write_generation_after: *gen_slot,
            });
        }
        self.launches.push(RuntimeLaunchEvent {
            seq,
            function,
            entry,
            session_launch,
            buffers,
        });
    }

    /// Bump a buffer's runtime write generation externally (e.g., on host re-upload/rebind)
    /// so stale-binding checks can detect out-of-band generation drift.
    pub fn note_host_write_generation(&mut self, buffer_id: BufferId) {
        let gen_slot = self.write_generations.entry(buffer_id).or_insert(0);
        *gen_slot = gen_slot.saturating_add(1);
    }

    /// Record one completed host readback event.
    pub fn record_observation(&mut self, session_handle: u64, byte_offset: u64, span_bytes: u64) {
        let after_launch_seq = u64::try_from(self.launches.len()).unwrap_or(u64::MAX);
        self.observations.push(RuntimeObservationEvent {
            after_launch_seq,
            session_handle,
            byte_offset,
            span_bytes,
        });
    }

    /// Record a delivered device fault from `FaultChannel::deliver_tracked`.
    pub fn record_delivered_fault(&mut self, delivered: &Delivered) {
        let after_launch_seq = u64::try_from(self.launches.len()).unwrap_or(u64::MAX);
        match delivered {
            Delivered::Fatal(error) => {
                let entry = error
                    .args
                    .iter()
                    .find(|(k, _)| k == "kernel")
                    .map_or_else(String::new, |(_, v)| v.clone());
                self.faults.push(RuntimeFaultEvent {
                    after_launch_seq,
                    function: MirFunctionId(0),
                    entry,
                    lane: None,
                    kind: RuntimeFaultKind::Fatal {
                        text: error.message.clone(),
                    },
                    session_launch_ids: Vec::new(),
                });
            }
            Delivered::Recoverable { text, launch, lane } => {
                self.faults.push(RuntimeFaultEvent {
                    after_launch_seq,
                    function: launch.function,
                    entry: launch.entry.clone(),
                    lane: Some(*lane),
                    kind: RuntimeFaultKind::Recoverable {
                        text: text.clone(),
                        owner: launch.owner,
                    },
                    session_launch_ids: launch.launch_ids.clone(),
                });
            }
        }
    }

    /// Record a fault captured from `FaultKind` + launch context when testing fault order directly.
    #[cfg(test)]
    pub fn record_fault_site(
        &mut self,
        function: MirFunctionId,
        entry: String,
        lane: Option<u64>,
        kind: &FaultKind,
        owner: Option<u64>,
        session_launch_ids: Vec<SessionLaunchId>,
    ) {
        let after_launch_seq = u64::try_from(self.launches.len()).unwrap_or(u64::MAX);
        let mapped = match kind {
            FaultKind::Fatal => RuntimeFaultKind::Fatal {
                text: "fatal".to_owned(),
            },
            FaultKind::Recoverable(text) => RuntimeFaultKind::Recoverable {
                text: text.clone(),
                owner,
            },
        };
        self.faults.push(RuntimeFaultEvent {
            after_launch_seq,
            function,
            entry,
            lane,
            kind: mapped,
            session_launch_ids,
        });
    }
}

/// First mismatch detected when comparing declared prepared regions against a runtime trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HandoffMismatch {
    /// Total runtime launches differed from the declared occurrence count without a fault.
    OccurrenceCountMismatch { expected: usize, found: usize },
    /// A runtime launch's kernel or entry disagreed with the declared occurrence at that index.
    LaunchSequenceMismatch {
        region: RegionId,
        index: usize,
        expected_kernel: MirFunctionId,
        expected_entry: String,
        found_kernel: MirFunctionId,
        found_entry: String,
    },
    /// Bound buffer byte span disagreed with declared `element_count * element_bytes`.
    ByteRangeMismatch {
        launch: LaunchId,
        buffer: BufferId,
        expected_bytes: u64,
        found_bytes: u64,
    },
    /// A buffer's bound session handle or read generation drifted from the last declared producer.
    StaleBinding {
        launch: LaunchId,
        buffer: BufferId,
        detail: String,
    },
    /// Runtime write generation differed from `PreparedLaunchOccurrence::written_generations`.
    WriteGenerationMismatch {
        launch: LaunchId,
        buffer: BufferId,
        expected: u32,
        found: u32,
    },
    /// A host readback occurred inside a multi-launch region without an observation boundary split.
    MidRegionObservation {
        region: RegionId,
        after_launch_seq: u64,
        session_handle: u64,
    },
    /// Additional launches ran after a fault had already been observed (speculative retry violation).
    SpeculativeRetryAfterFault {
        fault_after_seq: u64,
        total_launches: usize,
    },
}

impl fmt::Display for HandoffMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OccurrenceCountMismatch { expected, found } => {
                write!(f, "expected {expected} launches, runtime issued {found}")
            }
            Self::LaunchSequenceMismatch {
                region,
                index,
                expected_kernel,
                expected_entry,
                found_kernel,
                found_entry,
            } => write!(
                f,
                "region {} occurrence {index}: expected f{} (`{expected_entry}`), got f{} (`{found_entry}`)",
                region.0, expected_kernel.0, found_kernel.0
            ),
            Self::ByteRangeMismatch {
                launch,
                buffer,
                expected_bytes,
                found_bytes,
            } => write!(
                f,
                "launch {} buffer {}: expected {expected_bytes} bytes, bound {found_bytes} bytes",
                launch.0, buffer.0
            ),
            Self::StaleBinding {
                launch,
                buffer,
                detail,
            } => write!(
                f,
                "launch {} buffer {}: stale binding ({detail})",
                launch.0, buffer.0
            ),
            Self::WriteGenerationMismatch {
                launch,
                buffer,
                expected,
                found,
            } => write!(
                f,
                "launch {} buffer {}: expected write generation {expected}, got {found}",
                launch.0, buffer.0
            ),
            Self::MidRegionObservation {
                region,
                after_launch_seq,
                session_handle,
            } => write!(
                f,
                "mid-region host readback of handle {session_handle} after launch {after_launch_seq} inside region {}",
                region.0
            ),
            Self::SpeculativeRetryAfterFault {
                fault_after_seq,
                total_launches,
            } => write!(
                f,
                "runtime issued {total_launches} launches after fault observed at launch {fault_after_seq}"
            ),
        }
    }
}

impl std::error::Error for HandoffMismatch {}

/// Successful handoff audit summary comparing declared prepared regions to runtime execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandoffAuditReport {
    /// Number of declared regions checked (or reached before a fault).
    pub verified_regions: usize,
    /// Number of runtime launches matched against declared occurrences.
    pub verified_launches: usize,
    /// Number of host readbacks matched to declared observation splits.
    pub verified_observations: usize,
    /// Launch ordinal where execution halted on a delivered fault, if any.
    pub halted_at_fault: Option<u64>,
}

/// Audit a captured runtime [`HandoffTrace`] against compiler-derived [`PreparedLaunchRegion`]s.
///
/// `element_bytes` maps semantic `TypeId` numeric keys (from [`CallBinding::element_type`])
/// to element byte widths so static byte ranges can be cross-checked against runtime bindings.
///
/// # Errors
///
/// Returns the first [`HandoffMismatch`] if launch occurrences, byte ranges, handle/generation
/// bindings, observation boundaries, or post-fault non-retry invariants diverge.
pub fn verify_handoff_against_prepared_regions(
    regions: &[PreparedLaunchRegion],
    trace: &HandoffTrace,
    element_bytes: &BTreeMap<u32, u64>,
) -> Result<HandoffAuditReport, HandoffMismatch> {
    let mut flat = Vec::new();
    for region in regions {
        let len = region.occurrences.len();
        for (pos, occ) in region.occurrences.iter().enumerate() {
            flat.push((region.id, pos + 1 == len, occ));
        }
    }

    let halted_at_fault = trace.faults.first().map(|fault| fault.after_launch_seq);
    if let Some(fault_seq) = halted_at_fault {
        // EDGE: Never blindly retry or enqueue additional launches after a delivered fault.
        if trace.launches.len() as u64 > fault_seq {
            return Err(HandoffMismatch::SpeculativeRetryAfterFault {
                fault_after_seq: fault_seq,
                total_launches: trace.launches.len(),
            });
        }
        if trace.launches.len() > flat.len() {
            return Err(HandoffMismatch::OccurrenceCountMismatch {
                expected: flat.len(),
                found: trace.launches.len(),
            });
        }
    } else if trace.launches.len() != flat.len() {
        return Err(HandoffMismatch::OccurrenceCountMismatch {
            expected: flat.len(),
            found: trace.launches.len(),
        });
    }

    // Track last producer `(session_handle, expected_generation)` per buffer ID to detect
    // stale handle rebinds or out-of-band generation mutations across launches.
    let mut producer_state: BTreeMap<BufferId, (u64, u32)> = BTreeMap::new();
    let mut verified_regions = 0usize;

    for (index, event) in trace.launches.iter().enumerate() {
        let (region_id, is_region_end, occ) = &flat[index];
        if event.function != occ.kernel || event.entry != occ.entry {
            return Err(HandoffMismatch::LaunchSequenceMismatch {
                region: *region_id,
                index,
                expected_kernel: occ.kernel,
                expected_entry: occ.entry.clone(),
                found_kernel: event.function,
                found_entry: event.entry.clone(),
            });
        }

        for binding in &occ.bindings {
            let buffer_id = BufferId(binding.buffer);
            let Some(traced) = event
                .buffers
                .iter()
                .find(|candidate| candidate.buffer_id == buffer_id)
            else {
                continue;
            };
            if binding.element_count != RUNTIME_SHAPED_ELEMENT_COUNT
                && let Some(&elem_width) = element_bytes.get(&binding.element_type)
            {
                let expected_bytes = binding.element_count.saturating_mul(elem_width);
                if traced.span_bytes != expected_bytes {
                    return Err(HandoffMismatch::ByteRangeMismatch {
                        launch: occ.launch,
                        buffer: buffer_id,
                        expected_bytes,
                        found_bytes: traced.span_bytes,
                    });
                }
            }
            if let Some(&(prev_handle, prev_gen)) = producer_state.get(&buffer_id) {
                if traced.session_handle != prev_handle {
                    return Err(HandoffMismatch::StaleBinding {
                        launch: occ.launch,
                        buffer: buffer_id,
                        detail: format!(
                            "bound handle {} differs from prior producer handle {prev_handle}",
                            traced.session_handle
                        ),
                    });
                }
                let pre_launch_gen = if matches!(
                    traced.access,
                    MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite
                ) {
                    traced.write_generation_after.saturating_sub(1)
                } else {
                    traced.write_generation_after
                };
                if pre_launch_gen != prev_gen {
                    return Err(HandoffMismatch::StaleBinding {
                        launch: occ.launch,
                        buffer: buffer_id,
                        detail: format!(
                            "observed generation {pre_launch_gen} before launch, expected {prev_gen}"
                        ),
                    });
                }
            }
            if matches!(
                traced.access,
                MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite
            ) {
                producer_state.insert(
                    buffer_id,
                    (traced.session_handle, traced.write_generation_after),
                );
            }
        }

        for &(buffer_id, _, expected_gen) in &occ.written_generations {
            let Some(traced) = event.buffers.iter().find(|candidate| {
                candidate.buffer_id == buffer_id
                    && matches!(
                        candidate.access,
                        MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite
                    )
            }) else {
                return Err(HandoffMismatch::WriteGenerationMismatch {
                    launch: occ.launch,
                    buffer: buffer_id,
                    expected: expected_gen,
                    found: 0,
                });
            };
            if traced.write_generation_after != expected_gen {
                return Err(HandoffMismatch::WriteGenerationMismatch {
                    launch: occ.launch,
                    buffer: buffer_id,
                    expected: expected_gen,
                    found: traced.write_generation_after,
                });
            }
            producer_state.insert(buffer_id, (traced.session_handle, expected_gen));
        }

        if *is_region_end {
            verified_regions += 1;
        }
    }

    for obs in &trace.observations {
        let Some(index) = obs.after_launch_seq.checked_sub(1) else {
            continue;
        };
        let Some(&(region_id, is_region_end, occ)) =
            usize::try_from(index).ok().and_then(|pos| flat.get(pos))
        else {
            continue;
        };
        if !is_region_end || occ.observation_boundary.is_empty() {
            return Err(HandoffMismatch::MidRegionObservation {
                region: region_id,
                after_launch_seq: obs.after_launch_seq,
                session_handle: obs.session_handle,
            });
        }
    }

    Ok(HandoffAuditReport {
        verified_regions,
        verified_launches: trace.launches.len(),
        verified_observations: trace.observations.len(),
        halted_at_fault,
    })
}

/// Validated compiler semantic sidecar and derived prepared regions installed onto
/// [`SessionKernelDispatcher`](super::session_dispatch::SessionKernelDispatcher)
/// from [`DeviceImage`](super::image::DeviceImage).
#[derive(Debug, Default)]
pub(in crate::device) struct InstalledDeviceSemantics {
    pub semantics: Option<radix_kir_lower::device_semantics::DeviceSemantics>,
    pub prepared_regions: Vec<radix_kir_lower::device_program::PreparedRegion>,
    pub caller_regions:
        BTreeMap<MirFunctionId, Vec<radix_kir_lower::device_program::PreparedRegion>>,
}

impl super::session_dispatch::SessionKernelDispatcher {
    /// Install validated [`DeviceSemantics`] and caller-scoped [`PreparedRegion`]s retained
    /// from [`DeviceImage`] construction.
    pub fn set_device_semantics(
        &mut self,
        semantics: radix_kir_lower::device_semantics::DeviceSemantics,
        caller_regions: BTreeMap<
            MirFunctionId,
            Vec<radix_kir_lower::device_program::PreparedRegion>,
        >,
    ) {
        self.semantics_state.semantics = Some(semantics);
        self.semantics_state.caller_regions = caller_regions;
    }

    /// Install validated [`DeviceSemantics`], context-free [`PreparedRegion`]s, and
    /// caller-scoped [`PreparedRegion`]s retained from [`DeviceImage`] construction.
    pub fn install_device_semantics(
        &mut self,
        semantics: radix_kir_lower::device_semantics::DeviceSemantics,
        prepared_regions: Vec<radix_kir_lower::device_program::PreparedRegion>,
        caller_regions: BTreeMap<
            MirFunctionId,
            Vec<radix_kir_lower::device_program::PreparedRegion>,
        >,
    ) {
        self.semantics_state.semantics = Some(semantics);
        self.semantics_state.prepared_regions = prepared_regions;
        self.semantics_state.caller_regions = caller_regions;
    }

    /// Return the installed compiler [`DeviceSemantics`], when wired from [`DeviceImage`].
    #[must_use]
    pub fn device_semantics(&self) -> Option<&radix_kir_lower::device_semantics::DeviceSemantics> {
        self.semantics_state.semantics.as_ref()
    }

    /// Return the installed context-free prepared regions retained from [`DeviceImage`].
    #[must_use]
    pub fn prepared_regions(&self) -> &[radix_kir_lower::device_program::PreparedRegion] {
        &self.semantics_state.prepared_regions
    }

    /// Return the installed caller-scoped prepared regions keyed by host caller function ID.
    #[must_use]
    pub fn caller_regions(
        &self,
    ) -> &BTreeMap<MirFunctionId, Vec<radix_kir_lower::device_program::PreparedRegion>> {
        &self.semantics_state.caller_regions
    }

    /// Enable runtime handoff tracing (launches, byte ranges, generations, observations, faults).
    pub fn enable_handoff_trace(&mut self) {
        self.handoff_trace.get_or_insert_with(HandoffTrace::default);
    }

    /// Inspect the captured handoff trace, if enabled.
    #[must_use]
    pub fn handoff_trace(&self) -> Option<&HandoffTrace> {
        self.handoff_trace.as_ref()
    }

    /// Mutably borrow the captured handoff trace, if enabled.
    pub fn handoff_trace_mut(&mut self) -> Option<&mut HandoffTrace> {
        self.handoff_trace.as_mut()
    }

    pub(in crate::device) fn trace_unit_launch(
        &mut self,
        function: MirFunctionId,
        entry: &str,
        id: SessionLaunchId,
        resources: &[radix_kir_lower::device_program::DeviceResource],
        bound: &[super::session_dispatch::LaunchSlot],
        genus_bindings: &[u32],
    ) {
        let Some(trace) = &mut self.handoff_trace else {
            return;
        };
        let traced_slots: Vec<_> = resources
            .iter()
            .enumerate()
            .filter_map(|(slot, resource)| {
                let pos = slot
                    + super::session_dispatch::genus_below(
                        genus_bindings,
                        resource.binding.binding,
                    );
                match bound.get(pos) {
                    Some(super::session_dispatch::LaunchSlot::Buffer {
                        id: handle,
                        offset,
                        span_bytes,
                    }) => Some((
                        resource.buffer.id,
                        *handle,
                        *offset,
                        *span_bytes,
                        resource.access,
                    )),
                    _ => None,
                }
            })
            .collect();
        trace.record_launch(function, entry.to_owned(), Some(id), traced_slots);
    }

    pub(in crate::device) fn trace_kir_launch(
        &mut self,
        function: MirFunctionId,
        entry: &str,
        launch_id: SessionLaunchId,
        unit: &radix_kir_lower::device_program::KernelUnit,
        stage: &radix_kir::StageRecord,
        slots: &[super::session_dispatch::LaunchSlot],
    ) {
        let Some(trace) = &mut self.handoff_trace else {
            return;
        };
        let traced_slots: Vec<_> = stage
            .bindings
            .iter()
            .zip(slots)
            .filter_map(|(binding, slot)| match (&binding.source, slot) {
                (
                    radix_kir::BindingSource::Param(
                        param @ radix_kir::BoundParam::Buffer { access, .. },
                    ),
                    super::session_dispatch::LaunchSlot::Buffer {
                        id: handle,
                        offset,
                        span_bytes,
                    },
                ) => {
                    let binding_num = super::session_dispatch::binding_slot(param.name())?;
                    let resource = unit
                        .resources
                        .iter()
                        .find(|res| res.binding.binding == binding_num)?;
                    let mapped_access = match access {
                        radix_kir::Access::Read => MirKernelResourceAccess::Read,
                        radix_kir::Access::Write => MirKernelResourceAccess::Write,
                        radix_kir::Access::ReadWrite => MirKernelResourceAccess::ReadWrite,
                    };
                    Some((
                        resource.buffer.id,
                        *handle,
                        *offset,
                        *span_bytes,
                        mapped_access,
                    ))
                }
                _ => None,
            })
            .collect();
        trace.record_launch(function, entry.to_owned(), Some(launch_id), traced_slots);
    }

    pub(in crate::device) fn record_traced_observation(
        &mut self,
        handle: u64,
        byte_offset: u64,
        read_bytes: u64,
    ) {
        if let Some(trace) = &mut self.handoff_trace {
            trace.record_observation(handle, byte_offset, read_bytes);
        }
    }

    pub(in crate::device) fn record_traced_fault(
        &mut self,
        delivered: &radix_device_core::error::HostResult<Option<Delivered>>,
    ) {
        if let Ok(Some(fault)) = delivered
            && let Some(trace) = &mut self.handoff_trace
        {
            trace.record_delivered_fault(fault);
        }
    }
}

#[cfg(test)]
#[path = "handoff_trace_test.rs"]
mod tests;
