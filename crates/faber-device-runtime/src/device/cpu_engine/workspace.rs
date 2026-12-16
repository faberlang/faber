//! Worker-local CPU launch snapshots and lane-proven writeback.
//!
//! The CPU lane engine (`super`, `cpu_engine.rs`) runs one launch as several
//! chunks on a worker pool. This module owns the per-worker bookkeeping
//! around each chunk: caching one launch's decoded arguments, forking them so
//! a chunk writes only its own copies, and capturing, per written tensor,
//! only the elements whose bytes changed against the immutable launch
//! snapshot. The chunk's lanes and the whole-call route live in the parent;
//! the runtime receives buffered writes through `LaunchContext::write` and
//! owns their application and cross-chunk overlap checks. Private shard and
//! halo allocations instead use the global-coordinate views in `window`.
//!
//! Inputs are the kernel's parameter table (`CpuKernel`), the launch
//! bindings (`LaunchContext`: snapshot bytes per argument, and the write
//! recorder) and the call-site tensor shapes; outputs are `BufferedWrite`
//! lists. The caller must keep parameter order, shapes, decoded values and
//! snapshot IDs coherent: an ID must identify both the kernel and immutable
//! launch bindings. Written tensors must not alias read-only arguments whose
//! backing is shared. All operations are worker-local; the cache is not a
//! synchronization mechanism.
//!
//! Capture and decode failures are `String` errors returned to the chunk
//! executor. Nothing here reads files, launches processes or touches a
//! device. The parent invalidates the cached launch after a failed capture,
//! so the next chunk re-decodes from the snapshot. A kernel with a complete
//! lane-write map from the kernel image gets the cheap path: reusable write
//! buffers and a per-chunk slice scan; any other kernel falls back to
//! per-chunk deep copies and a whole-buffer diff.

// The interpreted lane path of the CPU engine is retired (the native executor is the only
// launch path), and the cluster client ran the host program on the interpreter; their scaffolding
// is unreachable until it is deleted.
#![allow(dead_code)]

use super::{
    CpuKernel, CpuParam, ElementKind, LaunchContext, Value, changed_element_ranges, decode_scalar,
    dense_kind_of,
};
use radix_mir::abi::{LaneWriteMap, LaneWriteSelector};
use radix_mir_values::dense::DenseCell;
use radix_mir_values::value::TensorValue;
use std::collections::BTreeMap;

/// One worker's decoded launch snapshot and reusable, isolated write buffers.
/// The cache holds only the most recent launch, so retained tensor memory is
/// bounded by one launch per worker.
pub(super) struct WorkerLaunchWorkspace {
    /// The launch's snapshot key; equal keys mean the same immutable
    /// bindings, so the decoded arguments can be reused across chunks.
    snapshot_id: u64,
    /// The decoded launch arguments, shared by every chunk this worker runs
    /// (`Value::clone` on a tensor shares the backing; only writable
    /// parameters get isolated copies, in `chunk_args`).
    snapshot_args: Vec<Value>,
    /// Per writable tensor parameter: one worker-local deep copy the chunks
    /// write into and capture restores, or `None` when the parameter must
    /// take a fresh deep copy per chunk (see `new`).
    reusable_writes: Vec<Option<Value>>,
}

impl WorkerLaunchWorkspace {
    /// Build the workspace over already-decoded `snapshot_args`. A writable
    /// tensor parameter gets a reusable deep copy only when the chunk path
    /// can use one: the kernel carries a write map for its binding (only a
    /// mapped launch forks the reusable buffer instead of a fresh copy) and
    /// the argument's backing supports both halves of capture — a scalar
    /// element's typed dense storage, whose little-endian bytes are exactly
    /// the device bytes, or a vector element's boxed values backing, whose
    /// snapshot bytes restore by replacing whole elements
    /// (`restore_snapshot_elements`). Anything else stays `None` and pays a
    /// fresh deep copy per chunk.
    /// `snapshot_args` must follow this kernel's ordinary parameter order;
    /// this constructor does not validate argument counts or types.
    pub(super) fn new(snapshot_id: u64, kernel: &CpuKernel, snapshot_args: Vec<Value>) -> Self {
        let reusable_writes = kernel
            .params
            .iter()
            .enumerate()
            .map(|(index, param)| {
                let CpuParam::Tensor {
                    kind,
                    written: true,
                    ..
                } = param
                else {
                    return None;
                };
                let has_map = kernel
                    .write_maps
                    .as_ref()
                    .is_some_and(|maps| maps.iter().any(|map| map.binding as usize == index));
                let Some(Value::Tensor(tensor)) = snapshot_args.get(index) else {
                    return None;
                };
                // Both capture directions must work before a buffer is
                // reusable: a scalar element needs the typed dense backing
                // whose bytes are read directly and copied back, while a
                // vector element's snapshot is boxed values — encoded
                // element-wise by `capture_backing_ranges` and restored by
                // replacing whole elements. Other backings (records, boxed
                // scalars, deferred zeros) keep the per-chunk deep copy.
                let restorable = match dense_kind_of(*kind) {
                    Some(dense) => tensor.borrow().data.kind() == Some(dense),
                    None => {
                        kind.lanes.is_some() && tensor.borrow().data.with_values(|_| ()).is_some()
                    }
                };
                if !restorable || !has_map {
                    return None;
                }
                Some(snapshot_args.get(index)?.deep_copy())
            })
            .collect();
        Self {
            snapshot_id,
            snapshot_args,
            reusable_writes,
        }
    }

    /// Fork the launch arguments for one chunk. Read-only tensors are shared
    /// — a cheap clone of the same backing, relying on upstream resource
    /// access admission to prevent mutation; writable tensors get an isolated buffer:
    /// the reusable one when `mapped` says this launch resolved its write
    /// maps, else a fresh deep copy. The returned flags mark which arguments
    /// are the shared reusable buffers, so capture knows what to restore.
    /// Use the same kernel as at construction, and set `mapped` only after
    /// resolving a complete write-range proof. Execute and capture one chunk
    /// before reusing these buffers for the next chunk on this worker.
    pub(super) fn chunk_args(&self, kernel: &CpuKernel, mapped: bool) -> (Vec<Value>, Vec<bool>) {
        let mut reused = vec![false; kernel.params.len()];
        let args = self
            .snapshot_args
            .iter()
            .enumerate()
            .map(|(index, value)| {
                let writable = matches!(
                    kernel.params.get(index),
                    Some(CpuParam::Tensor { written: true, .. })
                );
                if writable {
                    if mapped
                        && let Some(reusable) =
                            self.reusable_writes.get(index).and_then(Option::as_ref)
                    {
                        reused[index] = true;
                        reusable.clone()
                    } else {
                        value.deep_copy()
                    }
                } else {
                    value.clone()
                }
            })
            .collect();
        (args, reused)
    }
}

/// One worker's most recent decoded launch workspace. Repeated chunks can
/// avoid decoding the same bindings again; switching snapshots or invalidating
/// after capture failure requires another decode. Interleaved launches are
/// not retained in a multi-entry cache.
#[derive(Default)]
pub(super) struct WorkerLaunchCache {
    /// `None` before the first successful decode or after explicit invalidation.
    workspace: Option<WorkerLaunchWorkspace>,
}

impl WorkerLaunchCache {
    /// The workspace for `snapshot_id`, decoding the launch through `decode`
    /// only on a miss (a new launch, or after `invalidate`). Reusing an ID
    /// also reuses the old arguments without inspecting `kernel` or calling
    /// `decode`; the caller must not recycle IDs across distinct snapshots.
    /// A failed decode leaves any previous workspace in place.
    ///
    /// # Errors
    /// Whatever `decode` reports on a miss.
    pub(super) fn prepare(
        &mut self,
        snapshot_id: u64,
        kernel: &CpuKernel,
        decode: impl FnOnce() -> Result<Vec<Value>, String>,
    ) -> Result<&mut WorkerLaunchWorkspace, String> {
        if self
            .workspace
            .as_ref()
            .is_none_or(|workspace| workspace.snapshot_id != snapshot_id)
        {
            self.workspace = Some(WorkerLaunchWorkspace::new(snapshot_id, kernel, decode()?));
        }
        self.workspace
            .as_mut()
            .ok_or_else(|| "cpu launch workspace is unavailable".to_owned())
    }

    /// Drop the cached workspace for `snapshot_id`. Called after a failed
    /// capture: the reusable buffers may hold a half-captured state, so the
    /// next chunk must re-decode from the snapshot instead of reusing them.
    pub(super) fn invalidate(&mut self, snapshot_id: u64) {
        if self
            .workspace
            .as_ref()
            .is_some_and(|workspace| workspace.snapshot_id == snapshot_id)
        {
            self.workspace = None;
        }
    }
}

/// Per written argument (by parameter index), the coalesced dense element
/// ranges one chunk provably touches — the slices capture scans and restores
/// instead of the whole buffer.
pub(super) type WriteRanges = BTreeMap<usize, Vec<std::ops::Range<usize>>>;

/// A write captured against one launch snapshot, ready to enter the runtime's
/// cross-chunk overlap check after the chunk's ordered commit point: the
/// post-run bytes of a run of changed elements, at their byte offset inside
/// the written argument's buffer.
pub(super) struct BufferedWrite {
    /// Parameter index of the written argument.
    pub(super) argument: usize,
    /// Byte offset of the changed run inside that argument's buffer.
    pub(super) offset: usize,
    /// The changed elements' encoded bytes.
    pub(super) bytes: Vec<u8>,
}

/// Resolve a complete lane-local write map to this chunk's dense element
/// ranges. `domain` is the lane-domain parameter's index and
/// `lane_start..lane_end` the chunk's lanes. Any unsupported shape, selector
/// or binding — or a written tensor whose snapshot buffer cannot hold its
/// call-site shape — yields `None`, and the caller stays on the conservative
/// whole-buffer path rather than failing the launch. The kernel's maps must
/// describe the executed MIR; `shapes` is in parameter order. `Some` contains
/// element ranges, not byte ranges; it may be empty if no tensor is written.
pub(super) fn lane_write_ranges(
    kernel: &CpuKernel,
    context: &LaunchContext,
    shapes: &[Option<Vec<i64>>],
    domain: usize,
    lane_start: u32,
    lane_end: u32,
) -> Option<WriteRanges> {
    let maps = kernel.write_maps.as_ref()?;
    let writes = mapped_lane_ranges(
        kernel,
        maps,
        shapes,
        domain,
        lane_start,
        lane_end,
        |argument| scalar_index_argument(kernel, context, argument),
    )?;
    for (index, param) in kernel.params.iter().enumerate() {
        let CpuParam::Tensor {
            kind,
            written: true,
            ..
        } = param
        else {
            continue;
        };
        let elements = shape_elements(shapes.get(index)?.as_ref()?)?;
        let required = elements.checked_mul(kind.width())?;
        if context.buffer(index).ok()?.len() < required {
            return None;
        }
    }
    Some(writes)
}

/// The range arithmetic behind `lane_write_ranges`, parameterized over how
/// an `Argument` selector resolves. Every written tensor parameter must carry
/// the domain shape as its trailing axes (the lane domain is the tensor's
/// suffix); each map's leading coordinates then address one row of
/// domain-shaped elements, and the chunk's lanes address the row's suffix —
/// so one map is one contiguous element range `[row·domain_len + lane_start,
/// row·domain_len + lane_end)`. All arithmetic is checked: an infeasible
/// coordinate, a mismatched prefix or a range past the tensor's end refuses
/// the whole result, and a written binding with no map at all does too (an
/// unrecognized write is not proven local).
fn mapped_lane_ranges(
    kernel: &CpuKernel,
    maps: &[LaneWriteMap],
    shapes: &[Option<Vec<i64>>],
    domain: usize,
    lane_start: u32,
    lane_end: u32,
    mut scalar_argument: impl FnMut(usize) -> Option<usize>,
) -> Option<WriteRanges> {
    let domain_shape = shapes.get(domain)?.as_ref()?;
    let domain_len = shape_elements(domain_shape)?;
    let lane_start = usize::try_from(lane_start).ok()?;
    let lane_end = usize::try_from(lane_end).ok()?;
    if lane_start > lane_end || lane_end > domain_len {
        return None;
    }

    let mut writes = BTreeMap::new();
    for (index, param) in kernel.params.iter().enumerate() {
        let CpuParam::Tensor { written: true, .. } = param else {
            continue;
        };
        let shape = shapes.get(index)?.as_ref()?;
        let prefix_len = shape.len().checked_sub(domain_shape.len())?;
        if shape.get(prefix_len..)? != domain_shape {
            return None;
        }
        let elements = shape_elements(shape)?;
        let mut found = false;
        let mut ranges = Vec::new();
        for map in maps.iter().filter(|map| map.binding as usize == index) {
            found = true;
            if map.prefix.len() != prefix_len {
                return None;
            }
            let mut row = 0usize;
            for (selector, extent) in map.prefix.iter().zip(&shape[..prefix_len]) {
                let coordinate = match selector {
                    LaneWriteSelector::Constant(value) => usize::try_from(*value).ok()?,
                    LaneWriteSelector::Argument(argument) => scalar_argument(*argument)?,
                };
                let extent = usize::try_from(*extent).ok()?;
                if coordinate >= extent {
                    return None;
                }
                row = row.checked_mul(extent)?.checked_add(coordinate)?;
            }
            let start = row.checked_mul(domain_len)?.checked_add(lane_start)?;
            let end = row.checked_mul(domain_len)?.checked_add(lane_end)?;
            if end > elements {
                return None;
            }
            ranges.push(start..end);
        }
        if !found {
            return None;
        }
        writes.insert(index, coalesce_ranges(ranges));
    }
    Some(writes)
}

/// Resolve one `Argument` selector: the parameter must be a non-boolean
/// integer scalar, decoded from the launch snapshot into a non-negative
/// `usize`. Anything else — a tensor, a genus, a bool — refuses the map.
fn scalar_index_argument(
    kernel: &CpuKernel,
    context: &LaunchContext,
    index: usize,
) -> Option<usize> {
    let CpuParam::Scalar {
        kind,
        as_bool: false,
    } = kernel.params.get(index)?
    else {
        return None;
    };
    match decode_scalar(context.bytes(index).ok()?, *kind, false)? {
        Value::Int(value) => usize::try_from(value).ok(),
        Value::UInt(value) => usize::try_from(value).ok(),
        _ => None,
    }
}

/// The checked element count of a shape; a negative extent or an overflow
/// refuses the map (shapes come from the call site, not the compiler).
/// An empty shape has one element; any zero extent makes the product zero.
fn shape_elements(shape: &[i64]) -> Option<usize> {
    shape.iter().try_fold(1usize, |elements, dimension| {
        elements.checked_mul(usize::try_from(*dimension).ok()?)
    })
}

/// Merge sorted ranges that touch or overlap into maximal ranges, so a
/// prefix hitting adjacent rows captures as one scan and one write run.
fn coalesce_ranges(mut ranges: Vec<std::ops::Range<usize>>) -> Vec<std::ops::Range<usize>> {
    ranges.sort_by_key(|range| range.start);
    let mut coalesced: Vec<std::ops::Range<usize>> = Vec::with_capacity(ranges.len());
    for range in ranges {
        match coalesced.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => coalesced.push(range),
        }
    }
    coalesced
}

/// Capture only each proven chunk slice, then restore reusable worker-local
/// storage from the immutable launch snapshot before another chunk runs.
///
/// For every written tensor parameter the post-run backing is encoded and
/// diffed against the snapshot bytes (`context.buffer`) over the mapped
/// ranges — or the whole buffer when `mapped` is `None`, when a range leaves
/// the argument, or when the body left a tensor of a different shape than
/// the call site (a rebinding would invalidate the map's flat indices). Only
/// the changed elements' bytes become `BufferedWrite`s; the runtime applies
/// them in chunk order and rejects overlapping captured bytes from different
/// chunks. Capture itself neither applies writes nor detects cross-chunk overlap.
///
/// The restore of the arguments flagged in `reused` is attempted after the
/// diff, even when it failed (then over the full selected ranges). An error
/// while collecting ranges returns before restore; any capture error makes
/// the parent invalidate the workspace. A capture error wins over a restore
/// error. A written argument the body left as a strided view is rejected,
/// naming the kernel.
///
/// The kernel, context, arguments and shapes must belong to one launch;
/// `reused` must be the flags returned by `chunk_args`. `mapped = None`
/// selects a full diff, while `Some` relies on the admitted lane-write proof
/// to skip bytes outside its ranges. An empty result means no scanned element
/// changed, not that no store executed.
///
/// # Errors
/// Returns errors for missing/wrong arguments or bindings, strided views,
/// failed encoding, invalid ranges, byte/count overflow, snapshot bounds or
/// restoration failure. No writes are published here.
pub(super) fn capture_grid_writes(
    kernel: &CpuKernel,
    context: &LaunchContext,
    args: &[Value],
    shapes: &[Option<Vec<i64>>],
    mapped: Option<&WriteRanges>,
    reused: &[bool],
) -> Result<Vec<BufferedWrite>, String> {
    let mut ranges_by_argument = BTreeMap::new();
    for (index, param) in kernel.params.iter().enumerate() {
        let CpuParam::Tensor { written: true, .. } = param else {
            continue;
        };
        let Some(Value::Tensor(tensor)) = args.get(index) else {
            return Err(format!("written argument {index} is not a tensor"));
        };
        let tensor = tensor.borrow();
        let len = tensor.data.len();
        // The mapped ranges were computed against the call-site shape; a
        // body that rebound the parameter to a different shape (or a shorter
        // backing) makes their flat indices meaningless, so scan the whole
        // buffer instead.
        let mapped_ranges = mapped
            .and_then(|ranges| ranges.get(&index))
            .filter(|ranges| {
                shapes.get(index).and_then(Option::as_ref) == Some(&tensor.shape)
                    && ranges.iter().all(|range| range.end <= len)
            });
        let ranges = match mapped_ranges {
            Some(ranges) => ranges.clone(),
            None => vec![0..len],
        };
        ranges_by_argument.insert(index, ranges);
    }

    let mut writes = Vec::new();
    let capture = (|| {
        for (index, ranges) in &ranges_by_argument {
            let CpuParam::Tensor { kind, .. } = &kernel.params[*index] else {
                continue;
            };
            let Some(Value::Tensor(tensor)) = args.get(*index) else {
                return Err(format!("written argument {index} is not a tensor"));
            };
            let tensor = tensor.borrow();
            let contiguous = TensorValue::try_contiguous_strides(&tensor.shape);
            if tensor.offset != 0 || Some(&tensor.strides) != contiguous.as_ref() {
                return Err(format!(
                    "kernel `{}` left written argument {index} as a strided view",
                    kernel.entry
                ));
            }
            let before = context.buffer(*index)?;
            for range in ranges {
                let (mut changed, _) = capture_backing_ranges(
                    *kind,
                    *index,
                    &tensor.data,
                    before,
                    std::slice::from_ref(range),
                )?;
                writes.append(&mut changed);
            }
        }
        Ok(())
    })();

    let restore = restore_reused_writes(
        kernel,
        context,
        args,
        &ranges_by_argument,
        &writes,
        reused,
        capture.is_err(),
    );
    match (capture, restore) {
        (Ok(()), Ok(())) => Ok(writes),
        (Err(error), _) | (Ok(()), Err(error)) => Err(error),
    }
}

/// Restore the snapshot bytes into every argument flagged in `reused`: those
/// buffers are shared by the chunks this worker runs, so each chunk must
/// leave them as the launch snapshot, or a later chunk would start from an
/// earlier chunk's writes. After a failed diff (`restore_full_ranges`) the
/// whole ranges are copied back; otherwise only the elements the diff found
/// changed.
/// Bytes equal to the snapshot are intentionally omitted, including stores
/// that wrote the old value; this is changed-element capture, not a store log.
/// Restore itself stops on its first error, so callers must discard the
/// workspace after failure rather than assume every reusable buffer is clean.
fn restore_reused_writes(
    kernel: &CpuKernel,
    context: &LaunchContext,
    args: &[Value],
    ranges: &WriteRanges,
    writes: &[BufferedWrite],
    reused: &[bool],
    restore_full_ranges: bool,
) -> Result<(), String> {
    for (index, reuse) in reused.iter().copied().enumerate() {
        if !reuse {
            continue;
        }
        let CpuParam::Tensor { kind, .. } = &kernel.params[index] else {
            return Err(format!("reusable argument {index} is not a tensor"));
        };
        let Some(Value::Tensor(tensor)) = args.get(index) else {
            return Err(format!("reusable argument {index} is not a tensor"));
        };
        let tensor = tensor.borrow();
        let before = context.buffer(index)?;
        if restore_full_ranges {
            for range in ranges.get(&index).into_iter().flatten() {
                let start = range
                    .start
                    .checked_mul(kind.width())
                    .ok_or_else(|| format!("written argument {index} offset overflows"))?;
                let end = range
                    .end
                    .checked_mul(kind.width())
                    .ok_or_else(|| format!("written argument {index} extent overflows"))?;
                let bytes = before
                    .get(start..end)
                    .ok_or_else(|| format!("written argument {index} exceeds its buffer"))?;
                if !restore_snapshot_elements(*kind, &tensor.data, range.clone(), bytes) {
                    return Err(format!(
                        "written argument {index} cannot restore its reusable buffer"
                    ));
                }
            }
        } else {
            let changed: Vec<_> = writes
                .iter()
                .filter(|write| write.argument == index)
                .collect();
            restore_changed_bytes(*kind, &tensor.data, before, &changed)?;
        }
    }
    Ok(())
}

/// Copy one range of snapshot element bytes back into a reusable backing.
/// Typed scalar and record storage takes the raw little-endian byte write;
/// a boxed values backing — a vector element's snapshot — has no byte view,
/// so the bytes are decoded and whole elements replaced, each with fresh
/// lane storage never shared with the snapshot's own values. `false` means
/// the bytes are not whole elements of `kind` or a replacement fell outside
/// the backing; earlier elements may already be restored.
fn restore_snapshot_elements(
    kind: ElementKind,
    data: &DenseCell,
    range: std::ops::Range<usize>,
    bytes: &[u8],
) -> bool {
    if data.with_values(|_| ()).is_none() {
        return data.write_le_bytes(range, bytes);
    }
    let Ok(values) = kind.decode(bytes) else {
        return false;
    };
    values.len() == range.len()
        && values
            .iter()
            .enumerate()
            .all(|(offset, value)| data.set(range.start + offset, value))
}

/// Copy the snapshot bytes of the captured writes back into one reusable
/// backing, and report how many elements were restored (a scan-cost figure
/// the caller currently discards). A write that is not element-aligned
/// cannot be a whole captured element and is an error.
fn restore_changed_bytes(
    kind: ElementKind,
    data: &DenseCell,
    before: &[u8],
    writes: &[&BufferedWrite],
) -> Result<usize, String> {
    let mut restored_elements = 0usize;
    for write in writes {
        let end = write
            .offset
            .checked_add(write.bytes.len())
            .ok_or_else(|| "written argument extent overflows".to_owned())?;
        let bytes = before
            .get(write.offset..end)
            .ok_or_else(|| "written argument exceeds its buffer".to_owned())?;
        if write.offset % kind.width() != 0 || bytes.len() % kind.width() != 0 {
            return Err("written argument has a partial element".to_owned());
        }
        let start_element = write.offset / kind.width();
        let end_element = end / kind.width();
        if !restore_snapshot_elements(kind, data, start_element..end_element, bytes) {
            return Err("written argument cannot restore its reusable buffer".to_owned());
        }
        restored_elements = restored_elements
            .checked_add(end_element - start_element)
            .ok_or_else(|| "restored element count overflows".to_owned())?;
    }
    Ok(restored_elements)
}

/// Diff one backing range against the snapshot bytes and collect the changed
/// elements: encode the range, compare per element (`changed_element_ranges`
/// coalesces adjacent changed elements), and keep each run's new bytes with
/// its byte offset. Also reports the elements compared — a scan-cost figure
/// the caller currently discards. An encoded length that disagrees with the
/// snapshot span is an error, never a partial capture.
fn capture_backing_ranges(
    kind: ElementKind,
    argument: usize,
    data: &DenseCell,
    before: &[u8],
    ranges: &[std::ops::Range<usize>],
) -> Result<(Vec<BufferedWrite>, usize), String> {
    let mut writes = Vec::new();
    let mut scanned_elements = 0usize;
    for range in ranges {
        if range.start > range.end || range.end > data.len() {
            return Err(format!("written argument {argument} range is invalid"));
        }
        let after = encode_backing_range(kind, data, range.clone())
            .ok_or_else(|| format!("written argument {argument} does not encode"))?;
        let start = range
            .start
            .checked_mul(kind.width())
            .ok_or_else(|| format!("written argument {argument} offset overflows"))?;
        let end = range
            .end
            .checked_mul(kind.width())
            .ok_or_else(|| format!("written argument {argument} extent overflows"))?;
        let old = before
            .get(start..end)
            .ok_or_else(|| format!("written argument {argument} exceeds its buffer"))?;
        if old.len() != after.len() {
            return Err(format!(
                "written argument {argument} changed encoded length"
            ));
        }
        scanned_elements = scanned_elements
            .checked_add(range.len())
            .ok_or_else(|| "write scan count overflows".to_owned())?;
        for changed in changed_element_ranges(old, &after, kind.width()) {
            writes.push(BufferedWrite {
                argument,
                offset: start + changed.start,
                bytes: after[changed].to_vec(),
            });
        }
    }
    Ok((writes, scanned_elements))
}

/// The device bytes of one element range of a backing. A typed dense storage
/// of the matching kind is already in exactly that layout, so its bytes are
/// read directly (the fast path every reusable buffer takes); anything else
/// — a `Values` backing, a vector element, a record row — decodes to values
/// and re-encodes through the element kind.
fn encode_backing_range(
    kind: ElementKind,
    data: &DenseCell,
    range: std::ops::Range<usize>,
) -> Option<Vec<u8>> {
    if kind.lanes.is_none()
        && let Some(dense) = dense_kind_of(kind)
        && data.kind() == Some(dense)
    {
        return data.with_le_bytes(range, |bytes| bytes.into_owned());
    }
    data.with_values(|values| {
        let values = values.get(range)?;
        let mut bytes = Vec::new();
        kind.encode(values, &mut bytes)?;
        Some(bytes)
    })?
}

/// Hand the captured writes to the runtime, in capture order: each becomes a
/// `LaunchContext::write`, and the runtime applies them at the chunk's
/// commit point in chunk order — the point where two chunks writing the same
/// bytes fail the launch. An empty list is a no-op.
///
/// # Errors
/// Propagates the first rejected context write. Earlier writes have already
/// been queued; this helper does not roll back the context or commit them.
pub(super) fn record_buffered_writes(
    context: &mut LaunchContext,
    writes: Vec<BufferedWrite>,
) -> super::KernelResult {
    for write in writes {
        context.write(write.argument, write.offset, &write.bytes)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "workspace_test.rs"]
mod tests;
