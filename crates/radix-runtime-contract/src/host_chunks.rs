//! Pure runtime policy for deciding when host-side lane work should be dispatched.
//!
//! The decision is based only on the checkpoint sample supplied by the caller. It owns no clock,
//! scheduler, or worker pool and does not launch work.

/// Minimum estimated work for one dispatched chunk: 20 microseconds.
pub const GRAIN: u64 = 20_000;
/// First timing checkpoint, in completed lanes.
pub const FIRST_CHECKPOINT_LANES: u64 = 64;
/// Maximum chunks per worker at one dispatch decision.
pub const CHUNKS_PER_WORKER: u64 = 4;

/// Return the next timing checkpoint, doubling from the supplied lane count.
#[must_use]
pub const fn next_host_checkpoint_lanes(checkpoint_lanes: u64) -> u64 {
    checkpoint_lanes.saturating_mul(2)
}

/// Runtime action at a host-lane timing checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkDecision {
    /// Continue executing lane work inline.
    Continue,
    /// Dispatch the remaining lanes using this many chunks.
    Dispatch { chunks: u64 },
}

/// Decide whether the remaining lane work is substantial enough to dispatch.
///
/// Estimated remaining time scales the observed elapsed time linearly by remaining lanes. Missing
/// progress, zero elapsed time, one worker, or fewer than two worthwhile chunks stays inline.
#[must_use]
pub fn decide_host_chunks(
    lanes: u64,
    workers: u64,
    lanes_done: u64,
    elapsed_ns: u64,
) -> ChunkDecision {
    let remaining = lanes.saturating_sub(lanes_done);
    if workers <= 1 || lanes_done == 0 || elapsed_ns == 0 || remaining == 0 {
        return ChunkDecision::Continue;
    }
    let estimated_remaining = elapsed_ns.saturating_mul(remaining) / lanes_done;
    let chunks = (workers.saturating_mul(CHUNKS_PER_WORKER))
        .min(remaining)
        .min(estimated_remaining / GRAIN);
    if chunks >= 2 {
        ChunkDecision::Dispatch { chunks }
    } else {
        ChunkDecision::Continue
    }
}

#[cfg(test)]
#[path = "host_chunks_test.rs"]
mod tests;
