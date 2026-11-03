//! Backend-neutral records for fusing a lane producer with a whole-grid reduction.
//!
//! The host-call scan supplies `ReduceFusionRequest`s; an emitter either records a
//! `FusedReduceEntry` in its artifact or a `ReduceFusionRefusal`. The dispatcher uses accepted
//! entries only after checking call order, argument identity, and the actual lane domain. The
//! candidate scan lives in `faber/src/package/device/reduce_fusion.rs`; launch-time checks and
//! scratch ownership live in `faber/src/package/device/session_dispatch.rs`.
//!
//! Function IDs share the accompanying MIR program's namespace. Argument positions are
//! zero-based call-argument indexes, excluding the implicit `Lane` builtin. These public records
//! do not validate IDs, mapping lengths, bindings, or reduction semantics. They describe the
//! producer/whole-grid `max` or `min` protocol, not a proof that an arbitrary pair can fuse.
//! Construction has no diagnostics or I/O; epilogue synchronization is not verified here.

use crate::MirFunctionId;

/// Candidate request to absorb `reducer` into the epilogue of `producer`.
///
/// The scan establishes supported call adjacency and shared argument storage, not operator or
/// synchronization safety. An emitter may refuse the request without invalidating either
/// original kernel; the dispatcher must still check the dynamic calls before using a fused entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReduceFusionRequest {
    /// The lane kernel the reduction's source is written by.
    pub producer: MirFunctionId,
    /// The whole-grid reduction kernel.
    pub reducer: MirFunctionId,
    /// For reducer argument `i`, `reducer_to_producer[i]` names its producer argument.
    /// Must cover every reducer argument and stay within the producer's argument row. Repeated
    /// indexes are permitted; an empty mapping describes a reducer with no explicit arguments.
    pub reducer_to_producer: Vec<usize>,
}

/// Artifact metadata for one emitted producer/reduction entry.
///
/// The unfused producer remains separately named so unsupported dynamic pairings can launch
/// normally. The fused entry keeps the producer's bindings and appends scratch and lane-count
/// bindings. These records neither allocate buffers nor execute kernels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedReduceEntry {
    /// The lane kernel.
    pub producer: MirFunctionId,
    /// The reduction it absorbed.
    pub reducer: MirFunctionId,
    /// The producer's own (unfused) entry name.
    pub producer_entry: String,
    /// The fused kernel's entry name, distinct from `producer_entry`. A launch takes the
    /// producer's arguments followed by the scratch buffer and one `u32` lane-count binding.
    pub entry: String,
    /// Binding number of the [`FUSION_SCRATCH_BYTES`]-byte scratch buffer; the following
    /// binding holds one `u32` lane-domain element count. Scratch must start zeroed. The protocol
    /// requires successful launches to reset it; fault delivery clears it separately before reuse.
    pub scratch_binding: u32,
    /// Reducer call-argument index of the tensor whose elements are reduced.
    pub source_argument: usize,
    /// Reducer call-argument index of the tensor receiving the reduction result.
    pub destination_argument: usize,
    /// Reducer-to-producer call-argument mapping accepted by the emitter, in reducer order.
    /// Every index must be in range; the dispatcher compares the corresponding bound values.
    pub reducer_to_producer: Vec<usize>,
}

/// Emitter explanation for a candidate pair that did not produce a fused entry.
///
/// This is optimization metadata, not by itself a compilation error: ordinary launches remain
/// available. The pair identifies functions rather than a particular dynamic call site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReduceFusionRefusal {
    /// The lane kernel.
    pub producer: MirFunctionId,
    /// The reduction.
    pub reducer: MirFunctionId,
    /// Human-readable refusal detail, not a structured diagnostic code.
    pub reason: String,
}

/// Scratch size in bytes: two `u32` words, initially zero.
///
/// Word zero holds an encoded best-candidate key; word one counts completed lanes through
/// group tickets. The last completing group must reset both words for the next successful
/// launch. A fault may prevent that completion, so the dispatcher resets scratch after fault
/// delivery instead of assuming that every launch leaves it zeroed. This constant specifies
/// storage only; it does not enforce the emitter's atomic or synchronization protocol.
pub const FUSION_SCRATCH_BYTES: u64 = 8;
