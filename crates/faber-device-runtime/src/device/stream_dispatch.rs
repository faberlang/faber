//! Pre-launch eligibility and host-input preparation for chunked streaming.

use super::*;
use radix_device_core::stream::StreamOutcome;
use std::num::NonZeroU64;

/// One closed fallback reason used in run receipts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamFallback {
    DeviceNotStreamable,
    PartitionsAboveOne,
    NoPartitions,
    FactsUnproven(Option<String>),
    FaultRecord,
    MultiStage,
    LaneRangeAbsent,
    InputDeviceCurrent,
    Halo,
    ChunkBelowElement,
}

impl StreamFallback {
    /// Stable machine-readable receipt identifier.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::DeviceNotStreamable => "device_not_streamable",
            Self::PartitionsAboveOne => "partitions_above_one",
            Self::NoPartitions => "no_partitions",
            Self::FactsUnproven(_) => "facts_unproven",
            Self::FaultRecord => "fault_record",
            Self::MultiStage => "multi_stage",
            Self::LaneRangeAbsent => "lane_range_absent",
            Self::InputDeviceCurrent => "input_device_current",
            Self::Halo => "halo",
            Self::ChunkBelowElement => "chunk_below_element",
        }
    }
}

/// Streaming admission decision for one call.
#[derive(Debug)]
pub enum StreamDecision {
    Off,
    Stream {
        op: PartitionOperation,
        lane_range_arg: InlineWord,
        entry: String,
        #[allow(dead_code)]
        geometry: LaunchGeometry,
    },
    Fallback(StreamFallback),
}

/// One routed call's streaming facts: the lane operation, its stage entry, the
/// host bytes of every read binding, and the chunk limit.
pub struct StreamPlan {
    #[allow(dead_code)]
    pub entry: String,
    pub lane_range_arg: InlineWord,
    pub chunk_bytes: u64,
    pub op: PartitionOperation,
    /// `(launch argument position, complete host bytes)` per read binding.
    pub host_bytes: Vec<(usize, Vec<u8>)>,
}

impl StreamPlan {
    /// Whether `argument` is a windowed buffer binding replaced by ring
    /// allocations during `stream_lanes`.
    #[must_use]
    pub fn covers_argument(&self, argument: usize) -> bool {
        match &self.op {
            PartitionOperation::Lanes { bindings, .. } => {
                bindings.iter().any(|binding| binding.argument == argument)
            }
            _ => false,
        }
    }
}

/// Extract the `Window` inline word and populate each windowed binding's
/// `SlabOrigin` inline word from a single-stage `SplitLanes` KIR stage.
/// Returns `None` if the stage lacks a `SplitLanes` window or if any
/// `PartitionBinding` lacks a matching `SlabOrigin` entry.
pub fn kir_stage_stream_words(
    stage: &radix_kir::StageRecord,
    bindings: &mut [PartitionBinding],
) -> Option<InlineWord> {
    let radix_kir::StageSpan::SplitLanes { range, .. } = &stage.span else {
        return None;
    };
    let window = stage
        .bindings
        .iter()
        .enumerate()
        .find_map(|(argument, binding)| {
            let radix_kir::BindingSource::Constants(block) = &binding.source else {
                return None;
            };
            block.entries.iter().find_map(|entry| match &entry.value {
                radix_kir::ConstantValue::Window(name) if name == range => Some(InlineWord {
                    argument,
                    offset_bytes: usize::try_from(entry.offset).ok()?,
                }),
                _ => None,
            })
        })?;
    let origins: Vec<(&str, InlineWord)> = stage
        .bindings
        .iter()
        .enumerate()
        .flat_map(|(argument, binding)| match &binding.source {
            radix_kir::BindingSource::Constants(block) => block
                .entries
                .iter()
                .filter_map(|entry| match &entry.value {
                    radix_kir::ConstantValue::SlabOrigin { buffer } => Some((
                        buffer.as_str(),
                        InlineWord {
                            argument,
                            offset_bytes: usize::try_from(entry.offset).ok()?,
                        },
                    )),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        })
        .collect();
    let mut resolved = Vec::with_capacity(bindings.len());
    for binding in bindings.iter() {
        let Some(radix_kir::BindingSource::Param(radix_kir::BoundParam::Buffer { name, .. })) =
            stage.bindings.get(binding.argument).map(|b| &b.source)
        else {
            return None;
        };
        let origin = origins
            .iter()
            .find_map(|(buffer, word)| (*buffer == name.as_str()).then_some(*word))?;
        resolved.push(origin);
    }
    for (binding, origin) in bindings.iter_mut().zip(resolved) {
        binding.origin_argument = Some(origin);
    }
    Some(window)
}

/// Select the bytes of a contiguous tensor view rather than its entire backing.
fn stream_view_bytes(bytes: Vec<u8>, offset: isize, elements: u64, width: u64) -> Option<Vec<u8>> {
    let start = usize::try_from(offset)
        .ok()?
        .checked_mul(usize::try_from(width).ok()?)?;
    let len = usize::try_from(elements.checked_mul(width)?).ok()?;
    if start == 0 && len == bytes.len() {
        return Some(bytes);
    }
    Some(bytes.get(start..start.checked_add(len)?)?.to_vec())
}

/// Facts gathered before ordinary resource binding begins.
pub struct StreamCandidate {
    pub chunk: Option<NonZeroU64>,
    pub supported_device: bool,
    pub partitions: usize,
    pub backing_bytes: u64,
    pub element_bytes: u64,
    pub fault_record: bool,
    pub private_operation: Result<PartitionOperation, Option<String>>,
    pub lane_range_arg: Option<InlineWord>,
    pub entry: String,
    pub geometry: Option<LaunchGeometry>,
    pub input_device_current: bool,
    pub halo: bool,
}

impl StreamDecision {
    /// Apply the closed eligibility policy to already-derived call facts.
    #[must_use]
    pub fn decide(candidate: StreamCandidate) -> Self {
        let Some(chunk) = candidate.chunk else {
            return Self::Off;
        };
        // Calls that fit wholly in one transfer are ordinary calls, not failed stream attempts.
        if candidate.backing_bytes <= chunk.get() {
            return Self::Off;
        }
        if !candidate.supported_device {
            return Self::Fallback(StreamFallback::DeviceNotStreamable);
        }
        if candidate.partitions == 0 {
            return Self::Fallback(StreamFallback::NoPartitions);
        }
        if candidate.partitions > 1 {
            return Self::Fallback(StreamFallback::PartitionsAboveOne);
        }
        if candidate.fault_record {
            return Self::Fallback(StreamFallback::FaultRecord);
        }
        let op = match candidate.private_operation {
            Ok(op @ PartitionOperation::Lanes { .. }) => op,
            Ok(_) => return Self::Fallback(StreamFallback::DeviceNotStreamable),
            Err(refusal) => return Self::Fallback(StreamFallback::FactsUnproven(refusal)),
        };
        let Some(geometry) = candidate.geometry else {
            return Self::Fallback(StreamFallback::MultiStage);
        };
        let Some(lane_range_arg) = candidate.lane_range_arg else {
            return Self::Fallback(StreamFallback::LaneRangeAbsent);
        };
        if candidate.input_device_current {
            return Self::Fallback(StreamFallback::InputDeviceCurrent);
        }
        if candidate.halo {
            return Self::Fallback(StreamFallback::Halo);
        }
        // The executor rounds chunks down to whole workgroups. A chunk that
        // holds an element but not a full block cannot be streamed.
        if candidate.element_bytes == 0
            || chunk.get() / candidate.element_bytes < u64::from(geometry.block[0]).max(1)
        {
            return Self::Fallback(StreamFallback::ChunkBelowElement);
        }
        Self::Stream {
            op,
            lane_range_arg,
            entry: candidate.entry,
            geometry,
        }
    }
}

impl SessionKernelDispatcher {
    /// Derive stream eligibility from the call arguments before ordinary resource binding.
    pub fn stream_decision(
        &self,
        unit: &KernelUnit,
        kinds: &[Result<ElementKind, UnsupportedElement>],
        args: &[Value],
        genus_bindings: &[u32],
        sources: Option<&[Option<super::ResourceSource>]>,
    ) -> stream_dispatch::StreamDecision {
        use stream_dispatch::{StreamCandidate, StreamDecision};

        let Some(chunk) = self.stream_chunk_bytes else {
            return StreamDecision::Off;
        };
        let source_shape = match &unit.plan {
            CollectionKernelPlan::LaneGrid {
                source_resource,
                head_axes,
                ..
            } if head_axes.is_empty() => source_resource.and_then(|source_resource| {
                unit.resources.get(source_resource).and_then(|resource| {
                    let value = super::resolve_resource_value(
                        source_resource,
                        resource,
                        args,
                        sources,
                        genus_bindings,
                    )
                    .map(|(_, value)| value);
                    call_shape(value.as_ref(), resource)
                })
            }),
            _ => None,
        };
        let mut shapes = Vec::with_capacity(unit.resources.len());
        let mut positions = Vec::with_capacity(unit.resources.len());
        let mut backing_bytes = 0_u64;
        let mut element_bytes = 0_u64;
        let mut input_device_current = false;
        let mut written_partial_view = false;
        let mut shape_known = true;
        for (slot, resource) in unit.resources.iter().enumerate() {
            let arg = slot + genus_below(genus_bindings, resource.binding.binding);
            let value_storage =
                super::resolve_resource_value(slot, resource, args, sources, genus_bindings)
                    .map(|(_, value)| value);
            let value = value_storage.as_ref();
            let shape = call_shape(value, resource).or_else(|| {
                (resource.access != MirKernelResourceAccess::Read)
                    .then(|| source_shape.clone())
                    .flatten()
            });
            if let Some(shape) = shape {
                let Some(kind) = kinds.get(slot).and_then(|kind| kind.as_ref().ok()) else {
                    shape_known = false;
                    shapes.push(shape);
                    positions.push(arg);
                    continue;
                };
                let width = kind.width() as u64;
                element_bytes = element_bytes.max(width);
                if let Some(bytes) = kind.byte_len_for_shape(&shape) {
                    backing_bytes = backing_bytes.max(bytes);
                } else {
                    shape_known = false;
                }
                if let Some(Value::Tensor(tensor)) = value {
                    let tensor = tensor.borrow();
                    let bytes = match kind.scalar {
                        ScalarKind::PackedWord { .. } => tensor
                            .data
                            .to_bytes_le_be(false)
                            .and_then(|bytes| u64::try_from(bytes.len()).ok()),
                        _ => u64::try_from(tensor.data.len())
                            .ok()
                            .and_then(|len| len.checked_mul(width)),
                    };
                    if let Some(bytes) = bytes {
                        backing_bytes = backing_bytes.max(bytes);
                    } else {
                        shape_known = false;
                    }
                    // Any device-current backing (read or `mut` written) disqualifies
                    // streaming so host reads are never stale and live device copies
                    // are never corrupted or invalidated.
                    if tensor
                        .device_residency()
                        .is_some_and(|(_, current)| current)
                    {
                        input_device_current = true;
                    }
                    // Written `mut tensor` arguments must cover their entire backing
                    // contiguously; partial-view streaming would overwrite or corrupt
                    // untouched elements when writing reassembled bytes back.
                    if resource.access != MirKernelResourceAccess::Read {
                        let whole_elements = kind
                            .cell_count_for_shape(&shape)
                            .and_then(|count| usize::try_from(count).ok());
                        if !tensor.is_contiguous()
                            || tensor.offset != 0
                            || whole_elements != Some(tensor.data.len())
                        {
                            written_partial_view = true;
                        }
                    }
                }
                shapes.push(shape);
            } else {
                shape_known = false;
                shapes.push(Vec::new());
            }
            positions.push(arg);
        }
        if !shape_known {
            return StreamDecision::decide(StreamCandidate {
                chunk: Some(chunk),
                supported_device: true,
                partitions: self.stream_partitions,
                backing_bytes: chunk.get().saturating_add(1),
                element_bytes,
                fault_record: self.faults.has_sites(&unit.entry),
                private_operation: Err(None),
                lane_range_arg: None,
                entry: unit.entry.clone(),
                geometry: None,
                input_device_current,
                halo: false,
            });
        }
        let supported_device = matches!(self.session.class().spelling(), "cpu" | "cuda");
        let mut private_operation = if written_partial_view {
            Err(Some("stream_written_partial_view".to_owned()))
        } else {
            self.private_partition_operation(unit, kinds, &shapes, &positions, 0, None)
                .map_err(|error| {
                    error
                        .args
                        .iter()
                        .find(|(key, _)| *key == "refusal")
                        .map(|(_, value)| value.clone())
                })
        };
        let halo = match &private_operation {
            Ok(PartitionOperation::Lanes { bindings, .. }) => bindings.iter().any(|binding| {
                binding
                    .read_offsets
                    .is_some_and(|(min, max)| min != 0 || max != 0)
            }),
            _ => false,
        };
        let stages = launch_stages_for_call(unit, &shapes).ok();
        let geometry = match stages {
            Some(LaunchStages::Single(geometry)) => {
                Some(LaunchGeometry::new(geometry.grid, geometry.block))
            }
            _ => None,
        };
        let mut extents = radix_kir::ExtentBindings::new();
        let selected_class = self.kir.get(&unit.entry).and_then(|classes| {
            select_kir_class_index(classes, unit, &shapes, &mut extents)
                .ok()
                .and_then(|index| classes.get(index))
        });
        // KIR windows and slab origins are words inside a constants-block argument.
        let lane_range_arg = if let Some(class) = selected_class {
            (class.record.stages.len() == 1)
                .then(|| &class.record.stages[0])
                .and_then(|stage| {
                    // The stream planner uses the original resource positions. Refuse
                    // streaming if a folded ABI moved any of those buffers.
                    if unit.resources.iter().zip(&positions).any(|(resource, position)| {
                        !matches!(stage.bindings.get(*position).map(|b| &b.source),
                            Some(radix_kir::BindingSource::Param(radix_kir::BoundParam::Buffer { name, .. }))
                                if binding_slot(name) == Some(resource.binding.binding))
                    }) {
                        return None;
                    }
                    let Ok(PartitionOperation::Lanes { bindings, .. }) = &mut private_operation
                    else {
                        return None;
                    };
                    stream_dispatch::kir_stage_stream_words(stage, bindings)
                })
        } else {
            self.lane_ranges.get(&unit.entry).map(|binding| InlineWord {
                argument: *binding as usize,
                offset_bytes: 0,
            })
        };
        StreamDecision::decide(StreamCandidate {
            chunk: Some(chunk),
            supported_device,
            partitions: self.stream_partitions,
            backing_bytes,
            element_bytes,
            fault_record: self.faults.has_sites(&unit.entry),
            private_operation,
            lane_range_arg,
            entry: unit.entry.clone(),
            geometry,
            input_device_current,
            halo,
        })
    }

    /// The streaming facts of one admitted call, or `None` when its host bytes
    /// are not available as typed little-endian storage (the call then takes
    /// the ordinary launch).
    pub fn stream_plan(
        &self,
        unit: &KernelUnit,
        kinds: &[Result<ElementKind, UnsupportedElement>],
        args: &[Value],
        genus_bindings: &[u32],
        sources: Option<&[Option<super::ResourceSource>]>,
        decision: &stream_dispatch::StreamDecision,
    ) -> Option<stream_dispatch::StreamPlan> {
        let stream_dispatch::StreamDecision::Stream {
            op,
            lane_range_arg,
            entry,
            ..
        } = decision
        else {
            return None;
        };
        let PartitionOperation::Lanes { bindings, .. } = op else {
            return None;
        };
        if !self.kir.contains_key(&unit.entry) {
            return None;
        }
        // Every written resource must be covered by a windowed binding so the
        // bind loop never mixes placeholder handles with unstreamed writes.
        for (slot, resource) in unit.resources.iter().enumerate() {
            if resource.access != MirKernelResourceAccess::Read {
                let position = slot + genus_below(genus_bindings, resource.binding.binding);
                if !bindings
                    .iter()
                    .any(|binding| binding.written && binding.argument == position)
                {
                    return None;
                }
            }
        }
        let mut host_bytes = Vec::new();
        for binding in bindings {
            if binding.written {
                let slot = unit
                    .resources
                    .iter()
                    .enumerate()
                    .position(|(slot, resource)| {
                        resource.access != MirKernelResourceAccess::Read
                            && slot + genus_below(genus_bindings, resource.binding.binding)
                                == binding.argument
                    })?;
                if let Some((_, Value::Tensor(tensor))) = super::resolve_resource_value(
                    slot,
                    &unit.resources[slot],
                    args,
                    sources,
                    genus_bindings,
                ) {
                    let tensor = tensor.borrow();
                    if !tensor.is_contiguous()
                        || tensor.offset != 0
                        || usize::try_from(binding.elements).ok() != Some(tensor.data.len())
                        || tensor
                            .device_residency()
                            .is_some_and(|(_, current)| current)
                        || tensor.data.with_le_bytes(0..0, |_| ()).is_none()
                    {
                        return None;
                    }
                }
                // A written window with reads needs its old host values: ring
                // allocations do not retain the tensor's data. A read-write
                // permission alone does not imply that the kernel reads it.
                if unit.resources[slot].access != MirKernelResourceAccess::ReadWrite
                    || binding.read_offsets.is_none()
                {
                    continue;
                }
            }
            let slot = unit
                .resources
                .iter()
                .enumerate()
                .position(|(slot, resource)| {
                    matches!(
                        resource.access,
                        MirKernelResourceAccess::Read | MirKernelResourceAccess::ReadWrite
                    ) && slot + genus_below(genus_bindings, resource.binding.binding)
                        == binding.argument
                })?;
            let resolved = super::resolve_resource_value(
                slot,
                &unit.resources[slot],
                args,
                sources,
                genus_bindings,
            )
            .map(|(_, value)| value);
            let Some(Value::Tensor(tensor)) = resolved else {
                return None;
            };
            let kind = *kinds.get(slot)?.as_ref().ok()?;
            let tensor = tensor.borrow();
            if !tensor.is_contiguous()
                || tensor
                    .device_residency()
                    .is_some_and(|(_, current)| current)
            {
                return None;
            }
            let bytes = crate::device::element::typed_upload_bytes(kind, &tensor.data)?;
            let bytes = stream_view_bytes(
                bytes,
                tensor.offset,
                binding.elements,
                binding.element_bytes,
            )?;
            host_bytes.push((binding.argument, bytes));
        }
        Some(stream_dispatch::StreamPlan {
            entry: entry.clone(),
            lane_range_arg: *lane_range_arg,
            chunk_bytes: self.stream_chunk_bytes?.get(),
            op: op.clone(),
            host_bytes,
        })
    }

    /// Count one routed stream launch in the run receipt.
    pub fn record_stream_outcome(&mut self, outcome: &StreamOutcome) {
        self.stream.accumulate(outcome);
    }

    /// Add one decision to the receipt. An admitted call is counted by the
    /// launch it makes, not here.
    pub fn record_stream_decision(
        &mut self,
        entry: &str,
        decision: stream_dispatch::StreamDecision,
    ) {
        match decision {
            stream_dispatch::StreamDecision::Off => {}
            stream_dispatch::StreamDecision::Stream { .. } => {}
            stream_dispatch::StreamDecision::Fallback(reason) => {
                if let Some(row) = self
                    .stream
                    .fallbacks
                    .iter_mut()
                    .find(|row| row.entry == entry && row.reason == reason.as_str())
                {
                    row.calls = row.calls.saturating_add(1);
                } else {
                    self.stream
                        .fallbacks
                        .push(crate::receipt::StreamFallbackReceipt {
                            entry: entry.to_owned(),
                            reason: reason.as_str().to_owned(),
                            calls: 1,
                        });
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "stream_dispatch_test.rs"]
mod tests;

impl crate::receipt::StreamReceipt {
    pub fn accumulate(&mut self, outcome: &StreamOutcome) {
        self.inter_chunk_idle_ns = if self.launches == 0 {
            outcome.inter_chunk_idle_ns
        } else {
            self.inter_chunk_idle_ns
                .zip(outcome.inter_chunk_idle_ns)
                .map(|(a, b)| a.saturating_add(b))
        };
        self.launches = self.launches.saturating_add(outcome.calls);
        self.chunks = self.chunks.saturating_add(outcome.chunks);
        self.h2d_bytes = self.h2d_bytes.saturating_add(outcome.streamed_h2d_bytes);
        self.d2h_bytes = self.d2h_bytes.saturating_add(outcome.streamed_d2h_bytes);
        self.chunk_bytes = self.chunk_bytes.max(outcome.chunk_bytes);
    }
}
