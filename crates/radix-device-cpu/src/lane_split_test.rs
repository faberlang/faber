//! Cutting a launch below its workgroups: the plan's lane arithmetic, the
//! cost gate, and the contract that the cut never changes a result.
//!
//! - the plan covers the grid exactly once, in order, whatever the chunk
//!   count, worker count and partition count; coverage certifies a workgroup
//!   only when every lane of it committed;
//! - a lane-granular entry is cut only after a lane of it was measured and
//!   only into chunks the policy says pay for themselves; any other entry
//!   keeps its workgroup chunks;
//! - output bytes, the fault lane of a fatal status and the lane a recoverable
//!   stop reports are the same at every worker count, partition count and cut.

use super::*;
use crate::KernelResult;
use crate::native::{
    ChunkCall, ChunkStatus, FATAL_BOUNDS, NativeSignature, WriteExtents, run_native_chunk_within,
};
use radix_device_core::backend::DeviceClass;
use radix_device_core::error::E_DEVICE_KERNEL_FAULT;
use radix_device_core::policy::BudgetRequest;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_core::runtime::Arg;
use radix_device_core::session::{DeviceSession, SessionHandle};
use std::num::NonZeroU32;

const LANES: usize = 1000;
const BLOCK: u32 = 64;
const WORKGROUPS: u32 = 16;
/// The lane a recoverable stop is raised at: inside a cut chunk at most cuts.
const THROW_LANE: u32 = 337;
/// Fatal statuses are raised from this lane on.
const FATAL_FROM: u32 = 700;

/// Chunks that found their target lent direct, across all launches of the
/// direct entries.
static DIRECT_TARGET_CHUNKS: AtomicU64 = AtomicU64::new(0);

fn nz(workers: usize) -> NonZeroUsize {
    NonZeroUsize::new(workers).expect("workers")
}

fn lanes_of(plan: &LaunchPlan) -> Vec<std::ops::Range<u64>> {
    plan.chunks
        .iter()
        .map(|chunk| chunk.lanes.clone())
        .collect()
}

#[test]
fn a_workgroup_plan_has_whole_workgroup_lanes_and_unchanged_counts() {
    // 8 workgroups on 2 workers: 8 chunks of one workgroup, as before.
    let plan = LaunchPlan::new(8, 1, nz(2), 128, None);
    assert_eq!(plan.chunk_count, 8);
    for (index, chunk) in plan.chunks.iter().enumerate() {
        let index = index as u64;
        assert_eq!(chunk.workgroups, index..index + 1);
        assert_eq!(chunk.lanes, index * 128..(index + 1) * 128);
        assert_eq!(plan.completed_end(index as usize), index + 1);
    }
    // A lane request below the workgroup plan's count changes nothing.
    let asked = LaunchPlan::new(8, 1, nz(2), 128, Some(3));
    assert_eq!(lanes_of(&asked), lanes_of(&plan));
}

#[test]
fn a_lane_plan_covers_the_grid_once_in_order_at_any_count_and_partition() {
    for partitions in [1usize, 2, 3, 5] {
        for workgroups in [1u64, 2, 3, 7] {
            for workers in [1usize, 4, 18] {
                for asked in [1u64, 5, 18, 72, 500] {
                    let plan = LaunchPlan::new(workgroups, partitions, nz(workers), 8, Some(asked));
                    let mut next = 0;
                    let mut last_partition = 0;
                    for chunk in plan.chunks.iter() {
                        assert_eq!(chunk.lanes.start, next, "contiguous");
                        assert!(chunk.lanes.start <= chunk.lanes.end);
                        assert!(chunk.partition >= last_partition, "partition order");
                        last_partition = chunk.partition;
                        next = chunk.lanes.end;
                        // The chunk's workgroups are exactly those its lanes touch.
                        if !chunk.lanes.is_empty() {
                            assert_eq!(chunk.workgroups.start, chunk.lanes.start / 8);
                            assert_eq!(chunk.workgroups.end, chunk.lanes.end.div_ceil(8));
                        }
                    }
                    assert_eq!(
                        next,
                        workgroups * 8,
                        "{partitions}p {workgroups}wg {workers}w {asked}"
                    );
                    assert_eq!(plan.completed_end(plan.chunks.len() - 1), workgroups);
                    // Every nonempty partition owns the workgroups it was dealt.
                    let rows = plan.coverage();
                    assert_eq!(
                        rows.iter()
                            .map(|row| row.scheduled.end - row.scheduled.start)
                            .sum::<u64>(),
                        workgroups
                    );
                }
            }
        }
    }
}

#[test]
fn a_lane_plan_certifies_a_workgroup_only_when_all_its_lanes_committed() {
    // 2 workgroups of 4 lanes cut into 4 chunks of 2 lanes.
    let plan = LaunchPlan::new(2, 1, nz(1), 4, Some(4));
    assert_eq!(lanes_of(&plan), vec![0..2, 2..4, 4..6, 6..8]);
    let completed: Vec<u64> = (0..4).map(|chunk| plan.completed_end(chunk)).collect();
    assert_eq!(completed, vec![0, 1, 1, 2]);
}

#[test]
fn a_lane_plan_never_gives_a_partition_without_workgroups_a_chunk() {
    // 2 workgroups over 4 partitions, cut into 8: only the two partitions
    // with workgroups get chunks.
    let plan = LaunchPlan::new(2, 4, nz(8), 16, Some(8));
    assert_eq!(plan.chunk_count, 8);
    assert!(plan.chunks.iter().all(|chunk| chunk.partition < 2));
    assert_eq!(plan.coverage().len(), 2);
}

/// Resolves three entries over `LANES` f32 elements by launch-grid lane
/// interval, never by workgroup, so a cut below the workgroup is honoured.
struct LaneEngine {
    granular: bool,
    /// Body time the entries report per lane, on top of the real time their
    /// executors take: the pricing the cost model sees, pinned instead of
    /// timed.
    lane_ns: u64,
}

fn clamped_lanes(context: &LaunchContext) -> std::ops::Range<u64> {
    let lanes = context.lanes();
    let end = lanes.end.min(LANES as u64);
    let start = lanes.start.min(end);
    start..end
}

fn value_of(lane: u64) -> f32 {
    (lane * 3 + 1) as f32
}

fn fill_executor(call: &mut ChunkCall) -> ChunkStatus {
    let lanes = call.lanes();
    let arg = &call.args_mut()[0];
    let out = arg.scratch;
    assert!(!out.is_null());
    let len = arg.len;
    for lane in lanes {
        let at = lane as usize * 4;
        assert!(at + 4 <= len);
        // SAFETY: each chunk owns its lanes and writes only their bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                value_of(lane).to_bits().to_le_bytes().as_ptr(),
                out.add(at),
                4,
            )
        };
    }
    ChunkStatus::ok()
}

fn throw_executor(call: &mut ChunkCall) -> ChunkStatus {
    let lanes = call.lanes();
    let arg = &call.args_mut()[0];
    let out = arg.scratch;
    assert!(!out.is_null());
    let len = arg.len;
    for lane in lanes {
        let at = lane as usize * 4;
        assert!(at + 4 <= len);
        // SAFETY: each chunk owns its lanes and writes only their bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                value_of(lane).to_bits().to_le_bytes().as_ptr(),
                out.add(at),
                4,
            )
        };
        if lane == u64::from(THROW_LANE) {
            return ChunkStatus::recoverable(lane, 0);
        }
    }
    ChunkStatus::ok()
}

fn fatal_executor(call: &mut ChunkCall) -> ChunkStatus {
    let lanes = call.lanes();
    let arg = &call.args_mut()[0];
    let out = arg.scratch;
    assert!(!out.is_null());
    let len = arg.len;
    for lane in lanes {
        let at = lane as usize * 4;
        assert!(at + 4 <= len);
        // SAFETY: each chunk owns its lanes and writes only their bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                value_of(lane).to_bits().to_le_bytes().as_ptr(),
                out.add(at),
                4,
            )
        };
        if lane >= u64::from(FATAL_FROM) {
            return ChunkStatus::fatal(lane, FATAL_BOUNDS);
        }
    }
    ChunkStatus::ok()
}

fn run_lanes(
    context: &mut LaunchContext,
    entry: &str,
    signature: &NativeSignature,
    extents: Option<&WriteExtents>,
    lane_ns: u64,
    executor: fn(&mut ChunkCall) -> ChunkStatus,
) -> KernelResult {
    let lanes = clamped_lanes(context);
    let count = u64::from(lanes.end - lanes.start);
    // The boundary records the lanes it ran and its real body time; the engine
    // adds the pinned part.
    context.record_cpu_evaluation(0, count * lane_ns);
    run_native_chunk_within(context, entry, signature, lanes, extents, executor)
}

impl KernelEngine for LaneEngine {
    fn resolve(&self, _source: &ModuleSource, entry: &str) -> Option<Kernel> {
        let plain = NativeSignature {
            element_of: vec![Some(4), None],
            fault_record: None,
            kir_record: false,
            gather: Vec::new(),
        };
        let recoverable = NativeSignature {
            element_of: vec![Some(4), None],
            fault_record: Some(1),
            kir_record: false,
            gather: Vec::new(),
        };
        let lane_ns = self.lane_ns;
        let kernel: Kernel = match entry {
            "lane_fill" => Arc::new(move |context| {
                run_lanes(context, "lane_fill", &plain, None, lane_ns, fill_executor)
            }),
            // A chunk that reports 20 ms of setup before its lanes run.
            "lane_fill_slow_start" => Arc::new(move |context| {
                context.record_cpu_workspace_setup(20_000_000);
                run_lanes(
                    context,
                    "lane_fill_slow_start",
                    &plain,
                    None,
                    lane_ns,
                    fill_executor,
                )
            }),
            // The proof says the chunk writes exactly its own lanes.
            "lane_fill_proven" => Arc::new(move |context| {
                let lanes = clamped_lanes(context);
                let extents =
                    WriteExtents::from([(0, vec![lanes.start as usize..lanes.end as usize])]);
                run_lanes(
                    context,
                    "lane_fill_proven",
                    &plain,
                    Some(&extents),
                    lane_ns,
                    fill_executor,
                )
            }),
            "lane_throws" => Arc::new(move |context| {
                run_lanes(
                    context,
                    "lane_throws",
                    &recoverable,
                    None,
                    lane_ns,
                    throw_executor,
                )
            }),
            "lane_fatal" => Arc::new(move |context| {
                run_lanes(context, "lane_fatal", &plain, None, lane_ns, fatal_executor)
            }),
            // The same fill, run through the launch's lent buffer when the
            // runtime lends it.
            "lane_fill_direct" => Arc::new(move |context| {
                if unsafe { context.direct_target(0) }.is_some() {
                    DIRECT_TARGET_CHUNKS.fetch_add(1, Ordering::Relaxed);
                }
                run_lanes(
                    context,
                    "lane_fill_direct",
                    &plain,
                    None,
                    lane_ns,
                    fill_executor,
                )
            }),
            // The same fatal body, direct: the prefix stores stay in the
            // lent buffer and the fault is still delivered.
            "lane_fatal_direct" => Arc::new(move |context| {
                run_lanes(
                    context,
                    "lane_fatal_direct",
                    &plain,
                    None,
                    lane_ns,
                    fatal_executor,
                )
            }),
            _ => return None,
        };
        Some(kernel)
    }

    fn lane_granular(&self, _source: &ModuleSource, _entry: &str) -> bool {
        self.granular
    }

    fn direct_write_slots(&self, _source: &ModuleSource, entry: &str) -> Vec<usize> {
        match entry {
            "lane_fill_direct" | "lane_fatal_direct" => vec![0],
            _ => Vec::new(),
        }
    }
}

fn module_source() -> ModuleSource {
    ModuleSource::new(
        b"lane split".as_slice(),
        [
            "lane_fill",
            "lane_fill_slow_start",
            "lane_fill_proven",
            "lane_throws",
            "lane_fatal",
            "lane_fill_direct",
            "lane_fatal_direct",
        ]
        .map(str::to_owned)
        .to_vec(),
    )
}

/// A lane of these entries is priced at 50 us: a launch of them is worth cutting.
const PRICED_LANE_NS: u64 = 50_000;

fn lane_session(
    granular: bool,
    workers: usize,
    partitions: u32,
    policy: LaneSplitPolicy,
) -> (DeviceSession, SessionHandle) {
    lane_session_priced(granular, PRICED_LANE_NS, workers, partitions, policy)
}

fn lane_session_priced(
    granular: bool,
    lane_ns: u64,
    workers: usize,
    partitions: u32,
    policy: LaneSplitPolicy,
) -> (DeviceSession, SessionHandle) {
    let mut runtime = CpuRuntime::new(Arc::new(LaneEngine { granular, lane_ns }), nz(workers))
        .with_lane_split(policy);
    for entry in [
        "lane_fill",
        "lane_fill_slow_start",
        "lane_fill_proven",
        "lane_throws",
        "lane_fatal",
        "lane_fill_direct",
        "lane_fatal_direct",
    ] {
        runtime = runtime.with_test_lane_cost(entry, lane_ns, 0);
    }
    lane_session_with_runtime(runtime, workers, partitions)
}

fn lane_session_with_runtime(
    runtime: CpuRuntime,
    workers: usize,
    partitions: u32,
) -> (DeviceSession, SessionHandle) {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(runtime));
    let opened = registry
        .open_partitioned(
            DeviceSelection::Class(DeviceClass::Cpu),
            BudgetRequest::Declared(1 << 20),
            NonZeroU32::new(u32::try_from(workers).expect("workers")),
            NonZeroU32::new(partitions).expect("partitions"),
        )
        .expect("cpu partitions admit");
    let mut session = DeviceSession::from_opened(opened).expect("session");
    let module = session.compile(&module_source()).expect("module compiles");
    (session, module)
}

/// A policy that cuts into the full chunk budget as soon as a lane is priced.
const EAGER: LaneSplitPolicy = LaneSplitPolicy { min_chunk_ns: 1 };

fn geometry() -> LaunchGeometry {
    LaunchGeometry::new([WORKGROUPS, 1, 1], [BLOCK, 1, 1])
}

fn buffer(session: &mut DeviceSession, bytes: u64) -> (SessionHandle, SessionHandle) {
    (
        session.alloc(bytes).expect("out"),
        session.alloc(4).expect("fault record"),
    )
}

fn launch(
    session: &mut DeviceSession,
    module: SessionHandle,
    entry: &str,
    out: &SessionHandle,
    record: &SessionHandle,
) {
    let bytes = (LANES * 4) as u64;
    session
        .launch(
            module,
            entry,
            &[
                Arg::Buffer {
                    id: out.id(),
                    offset_bytes: 0,
                    span_bytes: bytes,
                },
                Arg::Buffer {
                    id: record.id(),
                    offset_bytes: 0,
                    span_bytes: 4,
                },
            ],
            geometry(),
        )
        .expect("launch encodes");
}

fn planned(session: &mut DeviceSession) -> u64 {
    session
        .stats()
        .cpu_partitions
        .expect("cpu coverage")
        .work
        .planned_chunks
}

fn expected_fill() -> Vec<u8> {
    (0..LANES as u64)
        .flat_map(|lane| value_of(lane).to_bits().to_le_bytes())
        .collect()
}

#[test]
fn a_lane_granular_entry_uses_the_injected_lane_price_to_cut_below_its_workgroups() {
    let (mut session, module) = lane_session(true, 8, 1, EAGER);
    let bytes = (LANES * 4) as u64;
    let (out, record) = buffer(&mut session, bytes);

    launch(&mut session, module, "lane_fill", &out, &record);
    session.sync().expect("priced launch");
    assert_eq!(
        planned(&mut session),
        128,
        "injected 50 us lanes and zero chunk overhead: the priced budget is 16 per worker"
    );
    assert_eq!(session.read(out, 0, bytes).expect("read"), expected_fill());

    let coverage = session.stats().cpu_partitions.expect("coverage");
    let first = &coverage.launches[0];
    assert!(first.complete && !first.faulted);
    assert_eq!(first.partitions[0].scheduled, 0..16);
    assert_eq!(first.partitions[0].completed, 0..16);
}

#[test]
fn an_entry_that_is_not_lane_granular_keeps_its_workgroup_chunks() {
    let (mut session, module) = lane_session(false, 8, 1, EAGER);
    let (out, record) = buffer(&mut session, (LANES * 4) as u64);
    for _ in 0..3 {
        launch(&mut session, module, "lane_fill", &out, &record);
        session.sync().expect("launch");
    }
    assert_eq!(planned(&mut session), 16 * 3);
}

#[test]
fn a_launch_too_cheap_to_split_keeps_its_workgroup_chunks() {
    // The default policy wants 100 us per chunk; a launch of a trivial
    // 1,000-lane entry (10 ns a lane) is far below that, so it never gains
    // chunks.
    let (mut session, module) = lane_session_priced(true, 10, 8, 1, LaneSplitPolicy::default());
    let (out, record) = buffer(&mut session, (LANES * 4) as u64);
    for _ in 0..4 {
        launch(&mut session, module, "lane_fill", &out, &record);
        session.sync().expect("launch");
    }
    assert_eq!(planned(&mut session), 16 * 4);
}

#[test]
fn a_zero_floor_cuts_every_priced_launch_into_the_whole_budget() {
    // Injected zero lane and chunk prices still establish a known entry; with
    // the zero floor, each of two launches uses all 64 budgeted chunks.
    let (mut session, module) =
        lane_session_priced(true, 0, 4, 1, LaneSplitPolicy { min_chunk_ns: 0 });
    let (out, record) = buffer(&mut session, (LANES * 4) as u64);
    for _ in 0..2 {
        launch(&mut session, module, "lane_fill", &out, &record);
        session.sync().expect("launch");
    }
    assert_eq!(planned(&mut session), 64 * 2);
}

#[test]
fn a_chunk_that_costs_more_to_start_than_to_run_is_not_cut() {
    // Each chunk spends 20 ms before its lanes run, so a chunk must run 200 ms
    // to be worth starting; the whole launch is priced at 51 ms, so it keeps
    // its workgroup chunks however eager the policy.
    let mut runtime = CpuRuntime::new(
        Arc::new(LaneEngine {
            granular: true,
            lane_ns: 50_000,
        }),
        nz(8),
    )
    .with_lane_split(EAGER);
    for entry in [
        "lane_fill",
        "lane_fill_slow_start",
        "lane_fill_proven",
        "lane_throws",
        "lane_fatal",
    ] {
        runtime = runtime.with_test_lane_cost(entry, 50_000, 0);
    }
    let runtime = runtime.with_test_lane_cost("lane_fill_slow_start", 50_000, 20_000_000);
    let (mut session, module) = lane_session_with_runtime(runtime, 8, 1);
    let (out, record) = buffer(&mut session, (LANES * 4) as u64);
    for _ in 0..3 {
        launch(&mut session, module, "lane_fill_slow_start", &out, &record);
        session.sync().expect("launch");
    }
    assert_eq!(planned(&mut session), 16 * 3);
}

#[test]
fn a_cut_never_exceeds_the_priced_budget_or_the_lanes_of_the_launch() {
    // This one intentionally uses real observations, not the injected test
    // prices: only universal bounds and output equivalence are asserted.
    let (mut session, module) = lane_session_measured(true, 2, 1, EAGER);
    let (out, record) = buffer(&mut session, (LANES * 4) as u64);
    let mut previous = planned(&mut session);
    for _ in 0..3 {
        launch(&mut session, module, "lane_fill", &out, &record);
        session.sync().expect("launch");
        let now = planned(&mut session);
        let cut = now - previous;
        assert!(cut <= 32, "cut {cut} exceeds the 2-worker priced budget");
        assert!(cut <= WORKGROUPS as u64 * u64::from(BLOCK));
        previous = now;
    }
    assert_eq!(
        session.read(out, 0, (LANES * 4) as u64).expect("read"),
        expected_fill()
    );
    let (mut session, module) = lane_session_measured(true, 18, 1, EAGER);
    let (out, record) = buffer(&mut session, (LANES * 4) as u64);
    let mut previous = planned(&mut session);
    for _ in 0..2 {
        launch(&mut session, module, "lane_fill", &out, &record);
        session.sync().expect("launch");
        let now = planned(&mut session);
        let cut = now - previous;
        assert!(cut <= 288, "cut {cut} exceeds the 18-worker priced budget");
        assert!(cut <= WORKGROUPS as u64 * u64::from(BLOCK));
        previous = now;
    }
    assert_eq!(
        session.read(out, 0, (LANES * 4) as u64).expect("read"),
        expected_fill()
    );
}

fn lane_session_measured(
    granular: bool,
    workers: usize,
    partitions: u32,
    policy: LaneSplitPolicy,
) -> (DeviceSession, SessionHandle) {
    let runtime = CpuRuntime::new(
        Arc::new(LaneEngine {
            granular,
            lane_ns: PRICED_LANE_NS,
        }),
        nz(workers),
    )
    .with_lane_split(policy);
    lane_session_with_runtime(runtime, workers, partitions)
}

/// The bytes of the output after `launches` launches of `entry`, and the
/// chunk count of the last.
fn run_entry(
    entry: &str,
    granular: bool,
    workers: usize,
    partitions: u32,
    launches: usize,
) -> (Vec<u8>, u64) {
    let (mut session, module) = lane_session(granular, workers, partitions, EAGER);
    let (out, record) = buffer(&mut session, (LANES * 4) as u64);
    let mut last = 0;
    for _ in 0..launches {
        let before = planned(&mut session);
        launch(&mut session, module, entry, &out, &record);
        session.sync().expect("launch");
        last = planned(&mut session) - before;
    }
    (
        session.read(out, 0, (LANES * 4) as u64).expect("read"),
        last,
    )
}

#[test]
fn output_is_byte_identical_at_any_worker_count_partition_count_and_cut() {
    let expected = expected_fill();
    let mut counts = BTreeSet::new();
    for entry in ["lane_fill", "lane_fill_proven"] {
        for workers in [1usize, 2, 3, 8, 18] {
            for partitions in [1u32, 2, 3] {
                for granular in [false, true] {
                    let (bytes, chunks) = run_entry(entry, granular, workers, partitions, 3);
                    assert_eq!(
                        bytes, expected,
                        "{entry} workers {workers} partitions {partitions} granular {granular}"
                    );
                    counts.insert(chunks);
                }
            }
        }
    }
    assert!(
        counts.len() > 3,
        "the matrix ran several different cuts: {counts:?}"
    );
}

#[test]
fn a_recoverable_stop_reports_the_same_lane_and_commits_the_same_prefix_at_any_cut() {
    let mut expected = Vec::new();
    for lane in 0..LANES as u64 {
        let value = if lane <= u64::from(THROW_LANE) {
            value_of(lane)
        } else {
            0.0
        };
        expected.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    for workers in [1usize, 2, 3, 8, 18] {
        for partitions in [1u32, 2, 3] {
            for granular in [false, true] {
                let (mut session, module) = lane_session(granular, workers, partitions, EAGER);
                let bytes = (LANES * 4) as u64;
                let (out, record) = buffer(&mut session, bytes);
                // Three launches: the later ones run cut.
                for _ in 0..3 {
                    launch(&mut session, module, "lane_throws", &out, &record);
                    session.sync().expect("a recoverable stop is not a fault");
                }
                assert_eq!(
                    session.read(out, 0, bytes).expect("read"),
                    expected,
                    "workers {workers} partitions {partitions} granular {granular}"
                );
                assert_eq!(
                    session.read(record, 0, 4).expect("record"),
                    (THROW_LANE + 1).to_le_bytes().to_vec(),
                    "lane + 1 lands in the fault record"
                );
            }
        }
    }
}

#[test]
fn a_fatal_status_names_the_same_lane_and_drops_every_write_at_any_cut() {
    for workers in [1usize, 3, 18] {
        for partitions in [1u32, 2] {
            for granular in [false, true] {
                let (mut session, module) = lane_session(granular, workers, partitions, EAGER);
                let bytes = (LANES * 4) as u64;
                let (out, record) = buffer(&mut session, bytes);
                // A clean launch first prices the lane; the second is cut.
                launch(&mut session, module, "lane_fill", &out, &record);
                session.sync().expect("clean launch");
                launch(&mut session, module, "lane_fatal", &out, &record);
                let error = session
                    .sync()
                    .expect_err("a fatal status faults the launch");
                assert_eq!(error.code, E_DEVICE_KERNEL_FAULT);
                assert!(
                    error.has_arg("lane", &FATAL_FROM.to_string()),
                    "workers {workers} partitions {partitions} granular {granular}: {error:?}"
                );
                assert_eq!(
                    session.read(out, 0, bytes).expect("read"),
                    expected_fill(),
                    "the faulted launch left the first launch's bytes"
                );
            }
        }
    }
}

#[test]
fn a_direct_launch_matches_the_scratch_launch_byte_for_byte_at_any_cut() {
    let expected = expected_fill();
    let mut counts = BTreeSet::new();
    for workers in [1usize, 2, 3, 8, 18] {
        for partitions in [1u32, 2, 3] {
            for granular in [false, true] {
                let (bytes, chunks) =
                    run_entry("lane_fill_direct", granular, workers, partitions, 3);
                assert_eq!(
                    bytes, expected,
                    "workers {workers} partitions {partitions} granular {granular}"
                );
                counts.insert(chunks);
            }
        }
    }
    assert!(
        counts.len() > 1,
        "the matrix ran several different cuts: {counts:?}"
    );
    assert!(
        DIRECT_TARGET_CHUNKS.load(Ordering::Relaxed) > 0,
        "the launches ran through lent buffers"
    );
}

#[test]
fn a_fatal_direct_launch_delivers_the_fault_and_keeps_the_prefix_stores() {
    // A scratch fatal launch drops every write; a direct one cannot: what
    // its chunks stored up to the fatal lane is in the lent buffer, and the
    // fault is still delivered at sync. Lanes past the fatal chunk are
    // whatever their speculatively-run chunks stored, so only the prefix
    // is asserted.
    let mut prefix = Vec::new();
    for lane in 0..=FATAL_FROM {
        prefix.extend_from_slice(&value_of(u64::from(lane)).to_bits().to_le_bytes());
    }
    for workers in [1usize, 3, 8] {
        let (mut session, module) = lane_session(true, workers, 1, EAGER);
        let bytes = (LANES * 4) as u64;
        let (out, record) = buffer(&mut session, bytes);
        launch(&mut session, module, "lane_fatal_direct", &out, &record);
        let error = session
            .sync()
            .expect_err("a fatal status faults the launch");
        assert_eq!(error.code, E_DEVICE_KERNEL_FAULT);
        assert_eq!(
            &session.read(out, 0, bytes).expect("read")[..prefix.len()],
            &prefix[..],
            "workers {workers}: the direct prefix stores stayed in the buffer"
        );
    }
}
