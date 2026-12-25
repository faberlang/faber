use super::*;

/// Small launch values avoid a separate allocation; larger values own boxed bytes.
#[derive(Clone)]
pub enum SlotBytes {
    Inline { len: u8, buf: [u8; 32] },
    Heap(Box<[u8]>),
}

impl SlotBytes {
    pub(super) fn from_slice(bytes: &[u8]) -> Self {
        if bytes.len() <= 32 {
            let mut buf = [0; 32];
            buf[..bytes.len()].copy_from_slice(bytes);
            Self::Inline {
                len: bytes.len() as u8,
                buf,
            }
        } else {
            Self::Heap(bytes.into())
        }
    }

    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { len, buf } => &buf[..usize::from(*len)],
            Self::Heap(bytes) => bytes,
        }
    }

    #[allow(dead_code)]
    pub(super) fn len(&self) -> usize {
        self.as_slice().len()
    }
}

impl std::ops::Deref for SlotBytes {
    type Target = [u8];
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

#[cfg(test)]
#[path = "session_args_test.rs"]
mod tests;

/// Owned launch argument retained until encoding, including while a producer is deferred.
///
/// Positions follow the emitted ABI: ordinary resources interleaved with by-value structs,
/// plan scratch, extents, then a fault record when present. Spanned inputs are appended later.
#[derive(Clone)]
pub enum LaunchSlot {
    /// A buffer bound at a byte offset, 16-byte aligned.
    Buffer {
        id: u64,
        offset: u64,
        span_bytes: u64,
    },
    /// A buffer bound at a byte offset (the fault record), 16-byte aligned;
    /// a distinct variant so a reader can tell the fault arena apart from
    /// the data buffers.
    Record {
        id: u64,
        offset: u64,
        span_bytes: u64,
    },
    /// Inline scalar, vector, struct, or extent bytes; kept alive while `Arg::Bytes` borrows them.
    Bytes(SlotBytes),
    /// Pointer-backed scalar, retaining its host bytes for folded KIR constants.
    ScalarBuffer {
        id: u64,
        offset: u64,
        span_bytes: u64,
        bytes: SlotBytes,
    },
}

impl LaunchSlot {
    /// The launch argument this slot binds.
    pub(super) fn arg(&self) -> Arg<'_> {
        match self {
            Self::Buffer {
                id,
                offset,
                span_bytes,
            }
            | Self::Record {
                id,
                offset,
                span_bytes,
            }
            | Self::ScalarBuffer {
                id,
                offset,
                span_bytes,
                ..
            } => Arg::Buffer {
                id: *id,
                offset_bytes: *offset,
                span_bytes: *span_bytes,
            },
            Self::Bytes(bytes) => Arg::Bytes(bytes.as_slice()),
        }
    }
}

/// Byte stride of one scalar/extent slot in the persistent argument arena:
/// binding offsets must be 16-byte aligned (`BUFFER_BINDING_ALIGNMENT_BYTES`).
pub const SCALAR_SLOT_STRIDE_BYTES: u64 = BUFFER_BINDING_ALIGNMENT_BYTES;
/// Persistent device arena for scalar/extent slots: chunks of 16-byte-aligned
/// slots handed out without release between flushes and recycled only after a
/// flush's sync, so no slot is overwritten while a queued launch still reads
/// it.
#[derive(Default)]
pub struct ScalarArena {
    /// Chunk allocations in creation order. Slots are handed out of the
    /// newest chunk only; older chunks stay allocated until `finish`, because
    /// releasing a buffer mid-run would force the very sync the arena exists
    /// to avoid.
    pub chunks: Vec<SessionHandle>,
    /// Slots of the newest chunk already handed out since the last recycle.
    pub used: u64,
    /// Slot capacity of the newest chunk.
    capacity: u64,
}

impl ScalarArena {
    /// Reserve an aligned byte run, returning its chunk handle and byte offset.
    ///
    /// Even zero bytes consume one slot. The first chunk holds 64 slots; growth doubles until
    /// the run fits, retaining older chunks so queued launches keep valid arguments. Allocation
    /// errors propagate from the session. Callers supply sizes whose slot arithmetic fits `u64`.
    pub(super) fn take(
        &mut self,
        session: &mut DeviceSession,
        bytes: u64,
    ) -> HostResult<(SessionHandle, u64)> {
        let need = bytes.div_ceil(SCALAR_SLOT_STRIDE_BYTES).max(1);
        if self.used + need > self.capacity {
            let mut slots = if self.capacity == 0 {
                64
            } else {
                self.capacity * 2
            };
            while slots < need {
                slots *= 2;
            }
            self.chunks
                .push(session.alloc(slots * SCALAR_SLOT_STRIDE_BYTES)?);
            self.capacity = slots;
            self.used = 0;
        }
        let chunk = self.chunks[self.chunks.len() - 1];
        let offset = self.used * SCALAR_SLOT_STRIDE_BYTES;
        self.used += need;
        Ok((chunk, offset))
    }

    /// Hand every slot out again; called only after a flush's sync drained
    /// the queued launches.
    pub(super) fn recycle(&mut self) {
        self.used = 0;
    }

    /// The chunk handles, for release at `finish`.
    pub(super) fn take_chunks(&mut self) -> Vec<SessionHandle> {
        std::mem::take(&mut self.chunks)
    }
}

/// Encode a scalar argument for its count-one resource slot. The element codec
/// carries bool, 8-bit integer, 32-bit and 64-bit scalars without changing their
/// declared width; vectors and other narrow scalar slots fail before launch.
pub(super) fn encode_scalar_slot(
    value: &Value,
    kind: ElementKind,
    out: &mut Vec<u8>,
    entry: &str,
    span: Span,
) -> Result<(), RunnerError> {
    if kind.lanes.is_some()
        || !(matches!(kind.width(), 4 | 8)
            || matches!(
                kind.scalar,
                super::ScalarKind::I8 | super::ScalarKind::U8 | super::ScalarKind::Bool
            ))
    {
        return Err(not_yet(
            span,
            format!(
                "kernel `{entry}`: scalar parameter of {}-byte element type has no device encoding (only bool, 8-bit integers and 32-bit or 64-bit scalars)",
                kind.width()
            ),
        ));
    }
    encode_scalar_into(value, kind, out).ok_or_else(|| {
        missing_fact(
            span,
            E_INVALID_ARGS,
            format!("kernel `{entry}`: scalar argument does not match its parameter type"),
        )
    })
}

/// Encode a by-value vector argument for its count-one resource slot: the
/// lanes pack little-endian at the slot (`vf32[4]` is 16 bytes). The kind
/// must be a vector row (a scalar kind here means the ABI bound the argument
/// against a scalar parameter — a call/type mismatch).
pub(super) fn encode_vector_slot(
    value: &Value,
    kind: ElementKind,
    out: &mut Vec<u8>,
    entry: &str,
    span: Span,
) -> Result<(), RunnerError> {
    if kind.lanes.is_none() {
        return Err(missing_fact(
            span,
            E_INVALID_ARGS,
            format!("kernel `{entry}`: vector argument does not match its scalar parameter type"),
        ));
    }
    kind.encode(std::slice::from_ref(value), out)
        .ok_or_else(|| {
            missing_fact(
                span,
                E_INVALID_ARGS,
                format!("kernel `{entry}`: vector argument does not match its parameter type"),
            )
        })
}

/// One planned KIR stage launch stored in reusable dispatcher scratch buffers.
pub(super) struct PlannedKirLaunch {
    pub stage_index: usize,
    pub geometry: LaunchGeometry,
    pub slots: std::ops::Range<usize>,
    pub span: Option<LaunchSpan>,
    pub record: Option<Reservation>,
}

/// Build an `&[Arg<'_>]` slice on the stack for up to 32 arguments, avoiding a
/// per-launch heap allocation in steady state.
pub(super) fn with_launch_args<R>(slots: &[LaunchSlot], f: impl FnOnce(&[Arg<'_>]) -> R) -> R {
    const INLINE_ARGS: usize = 32;
    if slots.len() <= INLINE_ARGS {
        let mut buf = [const { Arg::Bytes(&[]) }; INLINE_ARGS];
        for (dst, slot) in buf.iter_mut().zip(slots) {
            *dst = slot.arg();
        }
        return f(&buf[..slots.len()]);
    }
    let heap: Vec<Arg<'_>> = slots.iter().map(LaunchSlot::arg).collect();
    f(&heap)
}

/// Build borrowed `(arg_index, bytes)` pairs on the stack for small stream host inputs.
pub(super) fn with_stream_host_inputs<R>(
    host_bytes: &[(usize, Vec<u8>)],
    f: impl FnOnce(&[(usize, &[u8])]) -> R,
) -> R {
    const INLINE_HOST: usize = 16;
    if host_bytes.len() <= INLINE_HOST {
        let mut buf: [(usize, &[u8]); INLINE_HOST] = [(0, &[]); INLINE_HOST];
        for (dst, (argument, bytes)) in buf.iter_mut().zip(host_bytes) {
            *dst = (*argument, bytes.as_slice());
        }
        return f(&buf[..host_bytes.len()]);
    }
    let heap: Vec<(usize, &[u8])> = host_bytes
        .iter()
        .map(|(argument, bytes)| (*argument, bytes.as_slice()))
        .collect();
    f(&heap)
}

/// A launch's name and span, raising the two refusal classes by name: what
/// this class never supports ([`KirRefusal::impossible`]) and what a
/// not-yet-built feature needs ([`KirRefusal::not_yet`]).
pub(super) struct KirRefusal<'a> {
    pub span: Span,
    pub entry: &'a str,
}

impl<'a> KirRefusal<'a> {
    pub(super) const fn new(span: Span, entry: &'a str) -> Self {
        Self { span, entry }
    }

    pub(super) fn impossible(&self, message: String) -> RunnerError {
        device_refusal(
            self.span,
            DeviceRefusalClass::Impossible,
            format!("kernel `{}`: {message}", self.entry),
        )
    }

    pub(super) fn not_yet(&self, message: String) -> RunnerError {
        device_refusal(
            self.span,
            DeviceRefusalClass::NotYet,
            format!("kernel `{}`: {message}", self.entry),
        )
    }
}

/// Pack one stage's constants block: the window and slab origins are the
/// whole-lane window and the replica origin, an extent is its 32-bit logical
/// value, and a scalar is the bytes the call bound for it.
///
/// # Errors
///
/// A value the call cannot supply, by name: an extent with no 32-bit value, a
/// scalar with no resource, a scalar bound as a tensor buffer, or a scalar whose
/// bytes are not its entry's size. Pointer-backed scalar slots retain their
/// original host bytes for packing.
pub(super) fn pack_constants(
    block: &radix_kir::ConstantsBlock,
    template: &[KirConstantTemplate],
    extents: &radix_kir::ExtentBindings,
    bound: &[LaunchSlot],
    out: &mut Vec<u8>,
) -> Result<(), String> {
    use radix_kir::ConstantValue;
    let mut resolved = template.iter();
    block
        .pack_into(out, |value, bytes| {
            let template = resolved.next().ok_or_else(|| {
                format!(
                    "constants block `{}` has no resolved value for `{}`",
                    block.name,
                    value.name()
                )
            })?;
            match (value, template) {
                (ConstantValue::Window(_), KirConstantTemplate::Window) => {
                    bytes.copy_from_slice(&span_plan::WHOLE_LANE_RANGE);
                    Ok(())
                }
                (ConstantValue::SlabOrigin { .. }, KirConstantTemplate::SlabOrigin) => {
                    bytes.copy_from_slice(&span_plan::REPLICA_SLAB_ORIGIN);
                    Ok(())
                }
                (ConstantValue::Extent { buffer, axis }, KirConstantTemplate::Extent(size)) => {
                    let value = size
                        .eval(extents)
                        .ok()
                        .and_then(|value| u32::try_from(value).ok())
                        .ok_or_else(|| {
                            // target: an extent argument is 32-bit
                            format!("no 32-bit extent for `{buffer}` axis {axis}")
                        })?;
                    bytes.copy_from_slice(&value.to_le_bytes());
                    Ok(())
                }
                (ConstantValue::Scalar { name, .. }, KirConstantTemplate::Scalar { slot }) => {
                    let slot = slot.ok_or_else(|| format!("no resource for `{name}`"))?;
                    let raw = match bound
                        .get(slot)
                        .ok_or_else(|| format!("resource `{name}` is not bound"))?
                    {
                        LaunchSlot::Bytes(raw) | LaunchSlot::ScalarBuffer { bytes: raw, .. } => raw,
                        _ => {
                            return Err(format!(
                                "the scalar `{name}` is bound as a buffer, not as bytes"
                            ));
                        }
                    };
                    let raw = raw.as_slice();
                    let expected = value.size() as usize;
                    if raw.len() != expected {
                        return Err(format!(
                            "the scalar `{name}` has {} bytes, not its {expected}",
                            raw.len()
                        ));
                    }
                    bytes.copy_from_slice(raw);
                    Ok(())
                }
                (value, _) => Err(format!(
                    "constants value `{}` does not match its launch template",
                    value.name()
                )),
            }
        })
        .map_err(|error| error.to_string())
}

/// Fill `extents` with each resource's shape, keyed by the resource's binding
/// slot. A resource with no shape stays unbound, as it did when extents were
/// keyed by buffer name.
///
/// # Errors
///
/// A shape whose rank does not fit a KIR tensor axis (`u8`).
pub(super) fn fill_kir_extents(
    resources: &[DeviceResource],
    shapes: &[Vec<u64>],
    extents: &mut radix_kir::ExtentBindings,
) -> Result<(), String> {
    extents.clear();
    for (position, resource) in resources.iter().enumerate() {
        let Some(shape) = shapes.get(position) else {
            continue;
        };
        // target: KIR tensor axes are a u8
        if shape.len() > usize::from(u8::MAX) + 1 {
            return Err("an axis above 255".to_owned());
        }
        extents.set_slot(resource.binding.binding, shape);
    }
    Ok(())
}

/// A grow-only cached device buffer of at least `bytes`, with its capacity.
/// A smaller cached buffer is released only after a sync, so launches queued
/// against it finish first; deferred faults are not delivered. The cache
/// never keeps an entry for a released handle, even when the replacement
/// allocation fails.
pub(super) fn grown_buffer<K: Ord>(
    session: &mut DeviceSession,
    cache: &mut BTreeMap<K, (SessionHandle, u64)>,
    key: K,
    bytes: u64,
) -> HostResult<(SessionHandle, u64)> {
    if let Some(&(handle, capacity)) = cache.get(&key) {
        if capacity >= bytes {
            return Ok((handle, capacity));
        }
        session.sync()?;
        session.release(handle)?;
        cache.remove(&key);
    }
    let handle = session.alloc(bytes)?;
    cache.insert(key, (handle, bytes));
    Ok((handle, bytes))
}

/// Pre-allocated per-dispatcher scratch vectors reused across steady-state kernel launches.
#[derive(Default)]
pub(super) struct DispatchScratch {
    pub(super) encode: Vec<u8>,
    pub(super) consts: Vec<u8>,
    pub(super) kir_halos: Vec<(u32, u64)>,
    pub(super) kir_planned: Vec<PlannedKirLaunch>,
    pub(super) kir_slots: Vec<LaunchSlot>,
    pub(super) dispatch_tensors: Vec<usize>,
    pub(super) dispatch_bound: Vec<LaunchSlot>,
    pub(super) dispatch_written_bindings: Vec<WrittenBinding>,
    pub(super) planned_layouts: Vec<Option<Option<Layout>>>,
}
