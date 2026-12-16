//! The runtime span of one KIR stage, from its record's span and the resolved
//! form of that span.
//!
//! Kept beside the dispatcher that calls it; this module is a child so it reads
//! the dispatcher's private launch-slot and launch-template types.

use super::{
    BindingWriteRange, InlineWord, KirBindingTemplate, KirScratchTemplate, KirStageTemplate,
    LaunchSlot, LaunchSpan, SlabBinding, SlabReadWindow, UnitExtent, UnitWrite, span_fallback,
};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn kir_launch_span(
    stage: &radix_kir::StageRecord,
    template: &KirStageTemplate,
    resolved: &radix_kir::ResolvedStage,
    slots: &[LaunchSlot],
    extents: &radix_kir::ExtentBindings,
    halos: &[(u32, u64)],
    scratch: &[KirScratchTemplate],
) -> Result<LaunchSpan, String> {
    use radix_kir::param::BoundParam;
    use radix_kir::{BindingSource, StageSpan, UnitOrder, WriteTarget};
    // The stage's own fault record: the binding a faulting stage reserved one for.
    let record = stage
        .bindings
        .iter()
        .position(|binding| matches!(binding.source, BindingSource::FaultRecord));
    let position_of = |target: &WriteTarget| -> Option<usize> {
        stage
            .bindings
            .iter()
            .position(|binding| match (&binding.source, target) {
                (BindingSource::Param(BoundParam::Buffer { name, .. }), WriteTarget::Buffer(t))
                | (BindingSource::Scratch(name), WriteTarget::Scratch(t)) => name == t,
                _ => false,
            })
    };
    // The window is an entry of the stage's constants block, addressed as an
    // inline word.
    let window = |range: &str| -> Result<InlineWord, String> {
        stage
            .bindings
            .iter()
            .enumerate()
            .find_map(|(argument, binding)| match &binding.source {
                BindingSource::Constants(block) => {
                    block.entries.iter().find_map(|entry| match &entry.value {
                        radix_kir::ConstantValue::Window(name) if name == range => {
                            Some(InlineWord {
                                argument,
                                offset_bytes: usize::try_from(entry.offset).ok()?,
                            })
                        }
                        _ => None,
                    })
                }
                _ => None,
            })
            .ok_or_else(|| format!("the split's window `{range}` is not bound"))
    };
    // The resolved stage's owned writes are the span's, in the same order, with
    // their byte counts already keyed by slot.
    let own = || -> Result<Vec<UnitWrite>, String> {
        resolved
            .owned
            .iter()
            .map(|write| {
                Ok(UnitWrite {
                    argument: position_of(&write.target)
                        .ok_or_else(|| format!("owned write {:?} is not bound", write.target))?,
                    base_bytes: 0,
                    bytes_per_unit: write
                        .bytes_per_unit
                        .eval(extents)
                        .map_err(|error| format!("owned write: {error}"))?,
                    extent: match (&stage.span, write.order) {
                        (StageSpan::SplitWorkgroupsTiled { tile, .. }, UnitOrder::Ascending) => {
                            UnitExtent::Tiled {
                                rows: u64::from(tile.rows),
                                columns: u64::from(tile.columns),
                                stride_bytes: resolved
                                    .tile_stride
                                    .as_ref()
                                    .ok_or("tiled split: no stride")?
                                    .eval(extents)
                                    .map_err(|error| format!("tiled split stride: {error}"))?,
                                total: write
                                    .total_bytes
                                    .eval(extents)
                                    .map_err(|error| format!("owned write total: {error}"))?,
                            }
                        }
                        (StageSpan::SplitWorkgroupsTiled { .. }, UnitOrder::Mirrored) => {
                            return Err("tiled writes must be ascending".to_owned());
                        }
                        (_, UnitOrder::Ascending) => UnitExtent::Clipped(
                            write
                                .total_bytes
                                .eval(extents)
                                .map_err(|error| format!("owned write total: {error}"))?,
                        ),
                        (_, UnitOrder::Mirrored) => UnitExtent::Mirrored(
                            write
                                .total_bytes
                                .eval(extents)
                                .map_err(|error| format!("owned write total: {error}"))?,
                        ),
                    },
                })
            })
            .collect()
    };
    // Each slab origin ties its buffer argument to the 16-byte
    // `[origin, stride]` word of its constants-block entry. Shared by the
    // split-lane and split-workgroup arms; the buffer argument must be a
    // value-typed buffer binding of the same buffer. Returns the buffer's
    // name so a stated read window can be matched to its binding.
    let slab_origin_bindings =
        |stage: &radix_kir::StageRecord| -> Vec<(String, usize, InlineWord, u64)> {
            // Every origin the stage binds: an entry of its constants block.
            let origins: Vec<(&str, InlineWord)> = stage
                .bindings
                .iter()
                .enumerate()
                .flat_map(|(argument, binding)| match &binding.source {
                    BindingSource::Constants(block) => block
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
            origins
                .into_iter()
                .filter_map(|(buffer, origin)| {
                    stage
                        .bindings
                        .iter()
                        .enumerate()
                        .find_map(|(argument, candidate)| match &candidate.source {
                            BindingSource::Param(BoundParam::Buffer {
                                name,
                                elem: radix_kir::ElemType::Value(ty),
                                ..
                            }) if name == buffer => {
                                Some((name.clone(), argument, origin, u64::from(ty.size_bytes())))
                            }
                            _ => None,
                        })
                })
                .collect()
        };
    let build_slab_bindings = |reads: &[radix_kir::program::ReadWindow],
                               owned: &[UnitWrite],
                               require_read_window: bool,
                               halos: Option<&[(u32, u64)]>|
     -> Result<Vec<SlabBinding>, String> {
        let stated_reads: BTreeMap<&str, &radix_kir::program::ReadWindow> = reads
            .iter()
            .filter_map(|read| match &read.target {
                WriteTarget::Buffer(name) => Some((name.as_str(), read)),
                WriteTarget::Scratch(_) => None,
            })
            .collect();
        let read_bytes = |size: &radix_kir::Size| {
            size.resolve(&mut |name| {
                resolved
                    .buffers
                    .iter()
                    .find(|(bound, _)| bound == name)
                    .and_then(|(_, slot)| *slot)
            })
            .eval(extents)
            .map_err(|error| format!("stated read window: {error}"))
        };
        let planned_halo = |name: &str| -> u64 {
            let Some(halos) = halos else {
                return 0;
            };
            let Some(binding) = name
                .strip_prefix('b')
                .and_then(|number| number.parse::<u32>().ok())
            else {
                return 0;
            };
            halos
                .iter()
                .find(|(bound, _)| *bound == binding)
                .map_or(0, |(_, halo)| *halo)
        };
        let written: BTreeSet<usize> = owned.iter().map(|write| write.argument).collect();
        slab_origin_bindings(stage)
            .into_iter()
            .map(|(name, argument, origin_argument, element_bytes)| {
                let read_window = if written.contains(&argument) {
                    None
                } else if let Some(window) = stated_reads.get(name.as_str()) {
                    if halos.is_some() {
                        // A lane split's planned halo decides whether the stated
                        // relative window is local; each side must fit on its own.
                        let halo = planned_halo(&name);
                        let local = match &window.relative {
                            Some(relative) => {
                                read_bytes(&relative.before_bytes)? <= halo
                                    && read_bytes(&relative.after_bytes)? <= halo
                            }
                            None => false,
                        };
                        if local {
                            if let Some(relative) = &window.relative {
                                Some(SlabReadWindow::LocalHalo {
                                    bytes_per_unit: read_bytes(&relative.bytes_per_unit)?,
                                    before_bytes: read_bytes(&relative.before_bytes)?,
                                    after_bytes: read_bytes(&relative.after_bytes)?,
                                    align_units: relative.align_rows,
                                })
                            } else {
                                None
                            }
                        } else if let Some((offset, len)) = &window.absolute {
                            Some(SlabReadWindow::ExplicitGather {
                                offset_bytes: read_bytes(offset)?,
                                len_bytes: read_bytes(len)?,
                            })
                        } else {
                            None
                        }
                    } else {
                        match (&window.relative, &window.absolute) {
                            (Some(relative), _) => Some(SlabReadWindow::LocalHalo {
                                bytes_per_unit: read_bytes(&relative.bytes_per_unit)?,
                                before_bytes: read_bytes(&relative.before_bytes)?,
                                after_bytes: read_bytes(&relative.after_bytes)?,
                                align_units: relative.align_rows,
                            }),
                            (None, Some((offset, len))) => Some(SlabReadWindow::ExplicitGather {
                                offset_bytes: read_bytes(offset)?,
                                len_bytes: read_bytes(len)?,
                            }),
                            (None, None) => {
                                return Err(format!(
                                    "the split's stated read of slab `{name}` proves no window"
                                ));
                            }
                        }
                    }
                } else if require_read_window {
                    return Err(format!(
                        "the workgroup split reads slab `{name}` with no stated read window"
                    ));
                } else {
                    None
                };
                Ok(SlabBinding {
                    argument,
                    origin_argument,
                    element_bytes,
                    local_stride: 0,
                    read_window,
                })
            })
            .collect()
    };
    Ok(match &stage.span {
        StageSpan::SplitWorkgroups { .. } | StageSpan::SplitWorkgroupsTiled { .. }
            if record.is_some() =>
        {
            return Err(
                "a workgroup split that writes a fault record (a fault's lane is numbered by the \
                 launch's own workgroups, so partitions cannot be ordered)"
                    .to_owned(),
            );
        }
        StageSpan::SplitWorkgroups {
            range,
            workgroups_per_unit,
            reads,
            ..
        }
        | StageSpan::SplitWorkgroupsTiled {
            range,
            workgroups_per_unit,
            reads,
            ..
        } => {
            let owned = own()?;
            // A unit's reads of a slab are the stage's stated window in that
            // buffer's own read bytes (a GEMV weight's `rows per workgroup ×
            // K × weight element bytes`, which the owned output's unit does
            // not describe). A read-only slab with no stated window stays
            // unproven: the runtime refuses it rather than guessing a window.
            let slab_bindings = build_slab_bindings(reads, &owned, true, None)?;
            LaunchSpan::SplitWorkgroups {
                range_arg: window(range)?,
                workgroups_per_unit: *workgroups_per_unit,
                own_writes: owned,
                min_nonzero_u32: Vec::new(),
                slab_bindings,
            }
        }
        StageSpan::SplitLanes { range, reads, .. } => {
            let lanes = resolved
                .lanes
                .as_ref()
                .ok_or_else(|| "split lanes: the stage states no lane count".to_owned())?
                .eval(extents)
                .map_err(|error| format!("split lanes: {error}"))?;
            // The fault record's lane word numbers a fault's lane plus one in 63 bits, across
            // every partition's lanes.
            if record.is_some() && lanes > radix_kir::FAULT_LANE_LIMIT {
                return Err(format!(
                    "a launch of {lanes} lanes writes a fault record, which numbers at most {} \
                     lanes",
                    radix_kir::FAULT_LANE_LIMIT
                ));
            }
            let owned = own()?;
            let slab_bindings = build_slab_bindings(reads, &owned, false, Some(halos))?;
            LaunchSpan::Split {
                lane_range_arg: window(range)?,
                lanes,
                own_writes: owned,
                min_nonzero_u32: Vec::new(),
                // Each partition's record names the window's global lane, so the whole record of
                // the lowest lane is the launch's fault.
                fault_records: record.into_iter().collect(),
                slab_bindings,
            }
        }
        StageSpan::Replicate => LaunchSpan::Replicate,
        StageSpan::First { reason } => {
            let mut written = Vec::new();
            let mut local = Vec::new();
            for (position, (binding, slot)) in stage.bindings.iter().zip(slots).enumerate() {
                // The stage's fault record is written on the first partition and read from it
                // by the host: broadcast with the buffers.
                if let LaunchSlot::Record { span_bytes, .. } = slot {
                    written.push(BindingWriteRange {
                        argument: position,
                        offset_bytes: 0,
                        len_bytes: *span_bytes,
                    });
                    continue;
                }
                let LaunchSlot::Buffer { span_bytes, .. } = slot else {
                    continue;
                };
                let range = BindingWriteRange {
                    argument: position,
                    offset_bytes: 0,
                    len_bytes: *span_bytes,
                };
                match &binding.source {
                    BindingSource::Param(BoundParam::Buffer {
                        access: radix_kir::Access::Write | radix_kir::Access::ReadWrite,
                        ..
                    }) => written.push(range),
                    BindingSource::Scratch(_) => match template.bindings[position] {
                        KirBindingTemplate::Scratch(Some(index)) if scratch[index].shared => {
                            written.push(range);
                        }
                        _ => local.push(position),
                    },
                    BindingSource::Param(_)
                    | BindingSource::FaultRecord
                    | BindingSource::Constants(_) => {}
                }
            }
            LaunchSpan::First {
                written,
                local,
                reason: span_fallback(*reason),
            }
        }
    })
}
