//! Deterministic worker-pool execution for generated lane kernels.
//!
//! The caller supplies the immutable launch-start snapshot and one body call
//! per row-major lane. A body returns its writes explicitly, so the module can
//! validate cross-chunk independence and leave publication to the caller.

use rayon::prelude::*;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// A byte range written to one logical output buffer by a lane.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LaneWrite {
    /// Stable identity of the destination tensor/buffer for this launch.
    pub buffer: u64,
    /// Starting byte offset in that buffer.
    pub start: usize,
    /// Bytes to publish.
    pub bytes: Vec<u8>,
}

/// Result of one lane body. A fault carries writes made before the throw site.
#[derive(Debug)]
pub enum LaneResult<E> {
    /// Lane completed successfully.
    Complete(Vec<LaneWrite>),
    /// Lane faulted after producing the listed prefix writes.
    Fault { writes: Vec<LaneWrite>, error: E },
}

/// Failure from lane execution or from the cross-chunk write-independence rule.
#[derive(Debug)]
pub enum LaneLaunchError<E> {
    /// Recoverable body fault. `writes` contains successful lower chunks and
    /// the prefix of the faulting chunk through the faulting lane.
    Fault {
        lane: usize,
        error: E,
        writes: Vec<Vec<LaneWrite>>,
    },
    /// Two chunks wrote an overlapping byte range. No writes may be published.
    Overlap { message: String },
}

/// Runtime host-chunk policy mirrored from `crates/radix-runtime-contract/src/host_chunks.rs`.
/// Keep these constants and the probe formula in sync with that standalone contract crate.
const HOST_GRAIN_NS: u64 = 20_000;
const HOST_FIRST_CHECKPOINT_LANES: usize = 64;
const HOST_CHUNKS_PER_WORKER: usize = 4;
static HOST_POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
static LANE_POOLS: OnceLock<Mutex<BTreeMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();

#[cfg(feature = "test-support")]
static HOST_FORCED_CHUNKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Force a chunk count for emitted-program tests; zero restores the normal policy.
#[cfg(feature = "test-support")]
pub fn test_force_host_chunks(chunks: usize) {
    HOST_FORCED_CHUNKS.store(chunks, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn host_pool() -> &'static rayon::ThreadPool {
    HOST_POOL.get_or_init(|| {
        let workers = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers.max(1))
            .thread_name(|index| format!("faber-host-lane-{index}"))
            .build()
            .expect("failed to create the host lane worker pool")
    })
}

/// Run host lanes against disjoint mutable views using a process-lifetime pool.
/// The callback receives the global lane range and the matching view into `output`.
/// Initial lanes run inline until the host-chunk probe recommends dispatch; all
/// chunk panics are caught and the panic from the lowest lane is resumed.
pub fn run_host<T, F>(
    lanes: usize,
    workers: usize,
    min_parallel_lanes: usize,
    output: &mut [T],
    chunk_fn: F,
) where
    T: Send,
    F: Fn(Range<usize>, &mut [T]) + Sync,
{
    assert_eq!(
        lanes,
        output.len(),
        "host lane output length must match lane count"
    );
    #[cfg(feature = "test-support")]
    {
        let chunks = HOST_FORCED_CHUNKS.load(std::sync::atomic::Ordering::Relaxed);
        if chunks != 0 {
            run_host_inner(
                lanes,
                workers,
                min_parallel_lanes,
                output,
                &chunk_fn,
                Some(chunks),
            );
            return;
        }
    }
    run_host_inner(lanes, workers, min_parallel_lanes, output, &chunk_fn, None);
}

#[cfg(test)]
pub(super) fn run_host_forced_chunks<T, F>(
    lanes: usize,
    workers: usize,
    output: &mut [T],
    chunk_fn: F,
) where
    T: Send,
    F: Fn(Range<usize>, &mut [T]) + Sync,
{
    assert_eq!(
        lanes,
        output.len(),
        "host lane output length must match lane count"
    );
    run_host_inner(lanes, workers, 0, output, &chunk_fn, Some(workers.max(1)));
}

fn run_host_inner<T, F>(
    lanes: usize,
    workers: usize,
    min_parallel_lanes: usize,
    output: &mut [T],
    chunk_fn: &F,
    forced_chunks: Option<usize>,
) where
    T: Send,
    F: Fn(Range<usize>, &mut [T]) + Sync,
{
    if lanes == 0 {
        return;
    }
    let worker_limit = workers.max(1);
    let mut completed = 0;
    let mut checkpoint = min_parallel_lanes
        .max(HOST_FIRST_CHECKPOINT_LANES)
        .min(lanes);
    let started = Instant::now();

    if let Some(chunks) = forced_chunks {
        if chunks <= 1 || lanes <= 1 {
            invoke_host_chunk(chunk_fn, 0..lanes, output);
            return;
        }
        execute_host_chunks(0, lanes, chunks.min(lanes), worker_limit, output, chunk_fn);
        return;
    }

    loop {
        let next = checkpoint.max(completed + 1).min(lanes);
        invoke_host_chunk(chunk_fn, completed..next, &mut output[completed..next]);
        completed = next;
        if completed == lanes {
            return;
        }
        if worker_limit <= 1 {
            checkpoint = lanes;
            continue;
        }
        let remaining = lanes - completed;
        let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let estimated_remaining = elapsed_ns.saturating_mul(remaining as u64) / completed as u64;
        let chunks = worker_limit
            .saturating_mul(HOST_CHUNKS_PER_WORKER)
            .min(remaining)
            .min(usize::try_from(estimated_remaining / HOST_GRAIN_NS).unwrap_or(usize::MAX));
        if chunks >= 2 {
            execute_host_chunks(
                completed,
                remaining,
                chunks,
                worker_limit,
                &mut output[completed..],
                chunk_fn,
            );
            return;
        }
        checkpoint = checkpoint.saturating_mul(2).max(completed + 1).min(lanes);
    }
}

fn invoke_host_chunk<T, F>(chunk_fn: &F, range: Range<usize>, view: &mut [T])
where
    F: Fn(Range<usize>, &mut [T]) + Sync,
{
    if let Err(panic) =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| chunk_fn(range, view)))
    {
        std::panic::resume_unwind(panic);
    }
}

struct HostOutputPointer<T>(*mut T);

// SAFETY: the pointer is used only for disjoint ranges assigned to distinct tasks in
// `execute_host_chunks`; no task can access another task's sub-slice.
unsafe impl<T: Send> Send for HostOutputPointer<T> {}
// SAFETY: sharing the pointer value is sound for the same disjoint-range partition proof above.
unsafe impl<T: Send> Sync for HostOutputPointer<T> {}

fn execute_host_chunks<T, F>(
    offset: usize,
    lanes: usize,
    chunks: usize,
    worker_limit: usize,
    output: &mut [T],
    chunk_fn: &F,
) where
    T: Send,
    F: Fn(Range<usize>, &mut [T]) + Sync,
{
    let ranges = balanced_ranges(lanes, chunks);
    let base = HostOutputPointer(output.as_mut_ptr());
    let base_ref = &base;
    let mut panics = Vec::new();
    for batch in ranges.chunks(worker_limit) {
        let results = host_pool().install(|| {
            batch
                .par_iter()
                .map(|range| {
                    let range = range.clone();
                    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        // SAFETY: `balanced_ranges` yields non-empty disjoint ranges, and
                        // batches retain those ranges unchanged. Each task owns exactly its
                        // corresponding mutable sub-slice for the duration of the callback.
                        let view = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ref.0.add(range.start),
                                range.end - range.start,
                            )
                        };
                        chunk_fn(offset + range.start..offset + range.end, view);
                    }))
                    .err();
                    (range.start, panic)
                })
                .collect::<Vec<_>>()
        });
        panics.extend(
            results
                .into_iter()
                .filter_map(|(lane, panic)| panic.map(|panic| (lane, panic))),
        );
    }
    if let Some((_, panic)) = panics.into_iter().min_by_key(|(lane, _)| *lane) {
        std::panic::resume_unwind(panic);
    }
}

fn balanced_ranges(lanes: usize, chunks: usize) -> Vec<Range<usize>> {
    if lanes == 0 || chunks == 0 {
        return Vec::new();
    }
    let chunks = chunks.min(lanes);
    let base = lanes / chunks;
    let extra = lanes % chunks;
    (0..chunks)
        .map(|chunk| {
            let start = chunk * base + chunk.min(extra);
            start..start + base + usize::from(chunk < extra)
        })
        .collect()
}

/// Number of contiguous chunks selected for a lane region.
#[must_use]
pub fn chunk_count(lanes: usize, workers: usize) -> usize {
    lanes.min(workers.max(1).saturating_mul(4))
}

/// Contiguous balanced chunk ranges in row-major linear lane order.
#[must_use]
pub fn chunk_ranges(lanes: usize, workers: usize) -> Vec<Range<usize>> {
    let count = chunk_count(lanes, workers);
    if count == 0 {
        return Vec::new();
    }
    let base = lanes / count;
    let extra = lanes % count;
    (0..count)
        .map(|chunk| {
            let start = chunk * base + chunk.min(extra);
            start..start + base + usize::from(chunk < extra)
        })
        .collect()
}

/// Run every lane on the process-lifetime Rayon pool for `workers` explicit
/// workers. `snapshot` is shared immutably with every lane, so reads cannot
/// see this launch's logged writes. Successful chunk logs are returned in
/// chunk order; the caller publishes them only after this function succeeds.
///
/// On a recoverable fault, lower chunks and the prefix of the faulting chunk
/// are returned in the error. All later-chunk writes are discarded. Writes
/// within one chunk may overlap; writes in distinct chunks may not.
///
/// # Errors
/// Returns [`LaneLaunchError::Fault`] when a lane reports a recoverable fault,
/// or [`LaneLaunchError::Overlap`] when distinct chunks write overlapping
/// ranges. Fault errors contain only the launch-order prefix writes.
///
/// # Panics
/// Panics if Rayon cannot create the explicitly sized lane worker pool, or if
/// a lane body itself panics rather than returning [`LaneResult::Fault`].
pub fn run<S, E, F>(
    lanes: usize,
    workers: usize,
    snapshot: &S,
    body: F,
) -> Result<Vec<Vec<LaneWrite>>, LaneLaunchError<E>>
where
    S: Sync,
    E: Send,
    F: Fn(usize, &S) -> LaneResult<E> + Send + Sync,
{
    let ranges = chunk_ranges(lanes, workers);
    if ranges.is_empty() {
        return Ok(Vec::new());
    }

    let pool = lane_pool(workers);
    let mut chunks = pool.install(|| {
        ranges
            .par_iter()
            .map(|range| {
                let mut writes = Vec::new();
                for lane in range.clone() {
                    match body(lane, snapshot) {
                        LaneResult::Complete(mut lane_writes) => writes.append(&mut lane_writes),
                        LaneResult::Fault {
                            writes: mut fault_writes,
                            error,
                        } => {
                            writes.append(&mut fault_writes);
                            return ChunkResult {
                                writes,
                                fault: Some((lane, error)),
                            };
                        }
                    }
                }
                ChunkResult {
                    writes,
                    fault: None,
                }
            })
            .collect::<Vec<_>>()
    });

    if let Some(fault_chunk) = chunks.iter().position(|result| result.fault.is_some()) {
        let fault_result = chunks
            .get_mut(fault_chunk)
            .expect("fault chunk selected above");
        let (lane, error) = fault_result.fault.take().expect("fault selected above");
        let prefix = chunks
            .into_iter()
            .take(fault_chunk + 1)
            .map(|result| result.writes)
            .collect();
        return Err(LaneLaunchError::Fault {
            lane,
            error,
            writes: prefix,
        });
    }

    let chunk_writes = chunks
        .into_iter()
        .map(|chunk| chunk.writes)
        .collect::<Vec<_>>();
    let spans = chunk_writes
        .iter()
        .map(|chunk| chunk.iter().map(byte_span).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    if let Some((buffer, start, end, first, second)) = find_overlap(&spans) {
        return Err(LaneLaunchError::Overlap {
            message: format!(
                "buffer {buffer}: chunks {first} and {second} both write bytes {start}..{end} (lanes must write disjoint ranges)"
            ),
        });
    }
    Ok(chunk_writes)
}

struct ChunkResult<W, E> {
    writes: Vec<W>,
    fault: Option<(usize, E)>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorWrite<T> {
    /// Destination tensor identity within this launch.
    pub buffer: u64,
    /// Row-major element index.
    pub index: usize,
    /// Element value to publish.
    pub value: T,
}

/// Per-lane outcome for typed tensor writes. The lane appends its writes to
/// the chunk-owned log the body receives, so neither outcome carries one.
#[derive(Debug)]
pub enum TensorLaneResult<E> {
    /// Lane finished; its writes are already in the chunk log.
    Complete,
    /// Lane faulted after appending its prefix writes to the chunk log.
    Fault { error: E },
}

/// Error from a typed lane launch.
#[derive(Debug)]
pub enum TensorLaneLaunchError<T, E> {
    Fault {
        lane: usize,
        error: E,
        writes: Vec<Vec<TensorWrite<T>>>,
    },
    Overlap {
        message: String,
    },
}

/// Parallel lane access over launch-start snapshots. Stores are appended to
/// the lane log and never mutate either snapshot.
pub struct LaneAccess<'a, T> {
    source: &'a [T],
    destination: &'a [T],
    shape: &'a [usize],
    writes: &'a mut Vec<TensorWrite<T>>,
    buffer: u64,
}

impl<'a, T: Clone> LaneAccess<'a, T> {
    pub fn new(
        source: &'a [T],
        destination: &'a [T],
        shape: &'a [usize],
        writes: &'a mut Vec<TensorWrite<T>>,
        buffer: u64,
    ) -> Self {
        Self {
            source,
            destination,
            shape,
            writes,
            buffer,
        }
    }

    #[must_use]
    pub fn source_get(&self, indices: &[i64]) -> T {
        self.source[typed_lane_offset(indices, self.shape)].clone()
    }

    #[must_use]
    pub fn destination_get(&self, indices: &[i64]) -> T {
        self.destination[typed_lane_offset(indices, self.shape)].clone()
    }

    pub fn destination_set(&mut self, indices: &[i64], value: T) {
        self.writes.push(TensorWrite {
            buffer: self.buffer,
            index: typed_lane_offset(indices, self.shape),
            value,
        });
    }

    #[must_use]
    pub fn source_get_lane(&self, indices: &[i64]) -> T {
        self.source_get(indices)
    }

    #[must_use]
    pub fn destination_get_lane(&self, indices: &[i64]) -> T {
        self.destination_get(indices)
    }

    pub fn destination_set_lane(&mut self, indices: &[i64], value: T) {
        self.destination_set(indices, value);
    }

    /// Read a source value at a rank-one signed offset.
    ///
    /// # Panics
    /// Panics if the index is not rank one, the offset overflows, or the
    /// adjusted coordinate is outside the launch shape.
    #[must_use]
    pub fn source_get_lane_offset(&self, indices: &[i64], offset: i64) -> T {
        let mut adjusted = indices.to_vec();
        let coordinate = adjusted.first_mut().expect("lane rank is nonzero");
        *coordinate = coordinate
            .checked_add(offset)
            .expect("lane offset overflow");
        self.source_get_lane(&adjusted)
    }

    /// Read a source value at an axis-relative signed offset.
    ///
    /// # Panics
    /// Panics if `axis` is outside the rank, the offset overflows, or the
    /// adjusted coordinate is outside the launch shape.
    #[must_use]
    pub fn source_get_lane_axis_offset(&self, indices: &[i64], axis: usize, offset: i64) -> T {
        let mut adjusted = indices.to_vec();
        let coordinate = adjusted.get_mut(axis).expect("lane axis is in range");
        *coordinate = coordinate
            .checked_add(offset)
            .expect("lane offset overflow");
        self.source_get_lane(&adjusted)
    }
}

fn typed_lane_offset(indices: &[i64], shape: &[usize]) -> usize {
    assert_eq!(
        indices.len(),
        shape.len(),
        "tensor lane index rank mismatch"
    );
    indices
        .iter()
        .zip(shape)
        .fold(0_usize, |offset, (&index, &extent)| {
            let index = usize::try_from(index).expect("tensor lane index is negative");
            assert!(index < extent, "tensor lane index outside the launch shape");
            offset
                .checked_mul(extent)
                .and_then(|base| base.checked_add(index))
                .expect("tensor lane offset overflow")
        })
}

/// Run typed lane bodies with the same contiguous chunk and prefix-fault rules
/// as [`run`]. The explicit worker count selects the process-lifetime Rayon
/// pool for that count. Each body appends into the chunk's write log, so a
/// launch allocates one log per chunk rather than one per lane.
///
/// # Errors
/// Returns an overlap error before any caller publishes writes, or a fault
/// carrying exactly the writes before the lowest-lane failure.
///
/// # Panics
/// Panics if the explicitly sized worker pool cannot be created.
pub fn run_typed<S, T, E, F>(
    lanes: usize,
    workers: usize,
    snapshot: &S,
    body: F,
) -> Result<Vec<Vec<TensorWrite<T>>>, TensorLaneLaunchError<T, E>>
where
    S: Sync,
    T: Send + Sync,
    E: Send,
    F: Fn(usize, &S, &mut Vec<TensorWrite<T>>) -> TensorLaneResult<E> + Send + Sync,
{
    let ranges = chunk_ranges(lanes, workers);
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    let pool = lane_pool(workers);
    let mut chunks = pool.install(|| {
        ranges
            .par_iter()
            .map(|range| {
                let mut writes = Vec::with_capacity(range.len());
                for lane in range.clone() {
                    if let TensorLaneResult::Fault { error } = body(lane, snapshot, &mut writes) {
                        return ChunkResult {
                            writes,
                            fault: Some((lane, error)),
                        };
                    }
                }
                ChunkResult {
                    writes,
                    fault: None,
                }
            })
            .collect::<Vec<_>>()
    });

    if let Some(fault_chunk) = chunks.iter().position(|chunk| chunk.fault.is_some()) {
        let (lane, error) = chunks[fault_chunk]
            .fault
            .take()
            .expect("fault chunk exists");
        let writes = chunks
            .into_iter()
            .take(fault_chunk + 1)
            .map(|chunk| chunk.writes)
            .collect();
        return Err(TensorLaneLaunchError::Fault {
            lane,
            error,
            writes,
        });
    }
    let writes = chunks
        .into_iter()
        .map(|chunk| chunk.writes)
        .collect::<Vec<_>>();
    let size = std::mem::size_of::<T>();
    let spans = writes
        .iter()
        .map(|chunk| {
            chunk
                .iter()
                .map(|write| {
                    let start = write.index.saturating_mul(size);
                    ByteSpan {
                        buffer: write.buffer,
                        start,
                        end: start.saturating_add(size),
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    if let Some((buffer, start, end, first, second)) = find_overlap(&spans) {
        return Err(TensorLaneLaunchError::Overlap {
            message: format!(
                "buffer {buffer}: chunks {first} and {second} both write bytes {start}..{end} (lanes must write disjoint ranges)"
            ),
        });
    }
    Ok(writes)
}

/// A published byte span of one chunk, as the cross-chunk overlap rule sees it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ByteSpan {
    buffer: u64,
    start: usize,
    end: usize,
}

fn byte_span(write: &LaneWrite) -> ByteSpan {
    ByteSpan {
        buffer: write.buffer,
        start: write.start,
        end: write.start.saturating_add(write.bytes.len()),
    }
}

/// The process-lifetime pool for one explicit worker count, so a launch does
/// not create and destroy OS threads.
pub(super) fn lane_pool(workers: usize) -> Arc<rayon::ThreadPool> {
    let workers = workers.max(1);
    let pools = LANE_POOLS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut pools = pools
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(pool) = pools.get(&workers) {
        return Arc::clone(pool);
    }
    let built = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .thread_name(|index| format!("faber-lane-{index}"))
            .build()
            .expect("failed to create the lane worker pool"),
    );
    pools.insert(workers, Arc::clone(&built));
    built
}

/// Find the first cross-chunk overlap in buffer/range ordering, while merging
/// each chunk's own intervals (same-chunk overlap is explicitly permitted).
/// Empty spans publish no bytes and never overlap.
fn find_overlap(chunks: &[Vec<ByteSpan>]) -> Option<(u64, usize, usize, usize, usize)> {
    type Interval = (usize, usize, usize);
    let mut by_buffer: BTreeMap<u64, Vec<Interval>> = BTreeMap::new();
    for (chunk, writes) in chunks.iter().enumerate() {
        let mut own: BTreeMap<u64, Vec<(usize, usize)>> = BTreeMap::new();
        for write in writes.iter().filter(|write| write.start < write.end) {
            own.entry(write.buffer)
                .or_default()
                .push((write.start, write.end));
        }
        for (buffer, mut intervals) in own {
            intervals.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::new();
            for (start, end) in intervals {
                match merged.last_mut() {
                    Some(last) if start <= last.1 => last.1 = last.1.max(end),
                    _ => merged.push((start, end)),
                }
            }
            by_buffer
                .entry(buffer)
                .or_default()
                .extend(merged.into_iter().map(|(start, end)| (start, end, chunk)));
        }
    }
    for (buffer, mut intervals) in by_buffer {
        intervals.sort_unstable();
        let mut reach: Option<Interval> = None;
        for &(start, end, chunk) in &intervals {
            if let Some((_, held_end, held_chunk)) = reach
                && start < held_end
                && held_chunk != chunk
            {
                return Some((buffer, start, end.min(held_end), held_chunk, chunk));
            }
            if reach.is_none_or(|(_, held_end, _)| end > held_end) {
                reach = Some((start, end, chunk));
            }
        }
    }
    None
}
