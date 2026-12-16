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
