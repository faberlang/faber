use super::{
    CHUNKS_PER_WORKER, ChunkDecision, FIRST_CHECKPOINT_LANES, GRAIN, decide_host_chunks,
    next_host_checkpoint_lanes,
};

#[test]
fn worker_count_and_small_work_never_dispatch() {
    for workers in [0, 1] {
        assert_eq!(
            decide_host_chunks(10_000, workers, FIRST_CHECKPOINT_LANES, 1_000_000),
            ChunkDecision::Continue
        );
    }
    assert_eq!(
        decide_host_chunks(10_000, 8, FIRST_CHECKPOINT_LANES, 1),
        ChunkDecision::Continue
    );
    assert_eq!(
        decide_host_chunks(128, 8, FIRST_CHECKPOINT_LANES, GRAIN),
        ChunkDecision::Continue
    );
}

#[test]
fn dispatch_size_is_limited_by_worker_cap_remaining_and_estimate() {
    assert_eq!(
        decide_host_chunks(10_000, 3, 64, GRAIN * 100),
        ChunkDecision::Dispatch { chunks: 12 }
    );
    assert_eq!(
        decide_host_chunks(70, 8, 64, GRAIN * 100),
        ChunkDecision::Dispatch { chunks: 6 }
    );
    assert_eq!(
        decide_host_chunks(128, 8, 64, GRAIN * 3),
        ChunkDecision::Dispatch { chunks: 3 }
    );
}

#[test]
fn one_chunk_is_not_dispatched_and_zero_progress_has_no_estimate() {
    assert_eq!(
        decide_host_chunks(128, 8, 64, GRAIN),
        ChunkDecision::Continue
    );
    assert_eq!(
        decide_host_chunks(10_000, 8, 0, GRAIN * 100),
        ChunkDecision::Continue
    );
}

#[test]
fn checkpoint_schedule_doubles_from_sixty_four_lanes() {
    assert_eq!(FIRST_CHECKPOINT_LANES, 64);
    assert_eq!(next_host_checkpoint_lanes(FIRST_CHECKPOINT_LANES), 128);
    assert_eq!(next_host_checkpoint_lanes(128), 256);
}

#[test]
fn worker_cap_is_four_chunks_per_worker() {
    assert_eq!(CHUNKS_PER_WORKER, 4);
}
