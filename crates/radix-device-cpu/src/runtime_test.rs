//! CpuRuntime tests over the closure engine: discovery, the recoverable byte
//! budget, worker-count independence, range chunking, cross-chunk overlap
//! refusal, and fault attribution.

use crate::{ClosureEngine, CpuRuntime, KernelEngine, LaneSplitPolicy, WorkerPool, WorkerPriority};
use radix_device_core::backend::DeviceClass;
use radix_device_core::error::E_DEVICE_KERNEL_FAULT;
use radix_device_core::policy::BudgetRequest;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_core::runtime::{Arg, DeviceRuntime, LaunchGeometry, LaunchId, ModuleSource};
use radix_device_core::session::{DeviceSession, SessionHandle};
use std::collections::HashSet;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread::{self, ThreadId};
use std::time::Duration;

const ELEMENTS: usize = 1000;
const PER_WORKGROUP: usize = 4;

/// out[i] = in[i] * in[i] + 0.5, element by element, `PER_WORKGROUP` per
/// workgroup of the chunk's range.
fn square_plus_half(context: &mut crate::LaunchContext) -> crate::KernelResult {
    let input = context.buffer(0)?.to_vec();
    for workgroup in context.workgroups() {
        let first = usize::try_from(workgroup).map_err(|e| e.to_string())? * PER_WORKGROUP;
        let mut out = Vec::new();
        for element in first..(first + PER_WORKGROUP).min(ELEMENTS) {
            let bytes: [u8; 4] = input[element * 4..element * 4 + 4]
                .try_into()
                .map_err(|_| "short read".to_owned())?;
            let value = f32::from_bits(u32::from_le_bytes(bytes));
            out.extend_from_slice(&value.mul_add(value, 0.5).to_bits().to_le_bytes());
        }
        context.write(1, first * 4, &out)?;
    }
    Ok(())
}

/// Workgroups 0..4 write byte `workgroup` through argument 0 (view [0, 4))
/// and workgroups 4..8 write byte `workgroup - 4` through argument 1 (view
/// [16, 20) of the same 32 B backing): two disjoint views, one byte per
/// chunk. Both view bases are 16-byte aligned, as launch bindings require.
fn write_own_view(context: &mut crate::LaunchContext) -> crate::KernelResult {
    for workgroup in context.workgroups() {
        let at = usize::try_from(workgroup).map_err(|e| e.to_string())?;
        let value = u8::try_from(workgroup).map_err(|e| e.to_string())?;
        if at < 4 {
            context.write(0, at, &[value])?;
        } else {
            context.write(1, at - 4, &[value])?;
        }
    }
    Ok(())
}

/// Chunk `i` writes byte 0 of argument `i % 2`: both arguments view the
/// same bytes of one backing, so different chunks collide through different
/// arguments.
fn collide_through_views(context: &mut crate::LaunchContext) -> crate::KernelResult {
    let chunk = u8::try_from(context.chunk_index()).map_err(|e| e.to_string())?;
    let argument = usize::try_from(context.chunk_index() % 2).map_err(|e| e.to_string())?;
    context.write(argument, 0, &[chunk])
}

/// One workgroup writes byte 0 through both arguments: overlapping views,
/// but one chunk, so the last write wins.
fn write_both_views(context: &mut crate::LaunchContext) -> crate::KernelResult {
    context.write(0, 0, &[1])?;
    context.write(1, 0, &[2])
}

/// Fails at workgroup 3 when the uniform flag is 1; panics at workgroup 5
/// when 2.
fn flaky(context: &mut crate::LaunchContext) -> crate::KernelResult {
    let flag = context.bytes(1)?[0];
    for workgroup in context.workgroups() {
        if flag == 1 && workgroup == 3 {
            return Err("workgroup three refuses".to_owned());
        }
        assert!(!(flag == 2 && workgroup == 5), "workgroup five blew up");
        context.write(
            0,
            usize::try_from(workgroup).map_err(|e| e.to_string())?,
            &[7],
        )?;
    }
    Ok(())
}

/// Chunk `i` records its workgroup range as two u64s at byte `16 * i`.
fn record_range(context: &mut crate::LaunchContext) -> crate::KernelResult {
    let range = context.workgroups();
    let mut bytes = range.start.to_le_bytes().to_vec();
    bytes.extend_from_slice(&range.end.to_le_bytes());
    let at = usize::try_from(context.chunk_index()).map_err(|e| e.to_string())? * 16;
    context.write(0, at, &bytes)
}

/// Every workgroup writes byte 0: different chunks collide.
fn collide(context: &mut crate::LaunchContext) -> crate::KernelResult {
    let chunk = u8::try_from(context.chunk_index()).map_err(|e| e.to_string())?;
    context.write(0, 0, &[chunk])
}

/// Each workgroup of a chunk overwrites the same 4 bytes (owned by the
/// chunk) with its own index: the chunk's last workgroup wins.
fn overwrite_within_chunk(context: &mut crate::LaunchContext) -> crate::KernelResult {
    let at = usize::try_from(context.chunk_index()).map_err(|e| e.to_string())? * 4;
    for workgroup in context.workgroups() {
        let value = u32::try_from(workgroup).map_err(|e| e.to_string())?;
        context.write(0, at, &value.to_le_bytes())?;
    }
    Ok(())
}

/// Chunk `i` records `[start, end, partition, partition_count]` as four
/// u64s at byte `32 * i`.
fn record_place(context: &mut crate::LaunchContext) -> crate::KernelResult {
    let range = context.workgroups();
    let mut bytes = Vec::with_capacity(32);
    for word in [
        range.start,
        range.end,
        context.partition_index(),
        context.partition_count(),
    ] {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    let at = usize::try_from(context.chunk_index()).map_err(|e| e.to_string())? * 32;
    context.write(0, at, &bytes)
}

/// Records the immutable launch argument snapshot key once per chunk.
fn record_snapshot(context: &mut crate::LaunchContext) -> crate::KernelResult {
    let at = usize::try_from(context.chunk_index()).map_err(|e| e.to_string())? * 8;
    context.write(0, at, &context.launch_snapshot_id().to_le_bytes())
}

/// Workgroups 0 and 1 fault, but the higher chunk faults first in wall time.
fn competing_faults(context: &mut crate::LaunchContext) -> crate::KernelResult {
    for workgroup in context.workgroups() {
        match workgroup {
            0 => {
                thread::sleep(Duration::from_millis(10));
                return Err("lowest chunk fault".to_owned());
            }
            1 => return Err("later chunk fault".to_owned()),
            _ => {}
        }
    }
    Ok(())
}

/// Writes its workgroup index as one byte, then stops the launch at
/// workgroup 5 (a recoverable fault site): the chunk that stops keeps its
/// own writes, every later chunk's are dropped.
fn stop_at_five(context: &mut crate::LaunchContext) -> crate::KernelResult {
    for workgroup in context.workgroups() {
        if workgroup == 5 {
            context.stop_launch();
            break;
        }
        let at = usize::try_from(workgroup).map_err(|e| e.to_string())?;
        context.write(0, at, &[1])?;
    }
    Ok(())
}

/// Writes one byte 9 at offset 0 of argument 0.
fn write_nine(context: &mut crate::LaunchContext) -> crate::KernelResult {
    context.write(0, 0, &[9])
}

/// Chunks that found argument 1 lent direct, across all launches.
static DIRECT_CHUNKS: AtomicU64 = AtomicU64::new(0);

/// Doubles `ELEMENTS` f32s into argument 1, through the launch's lent
/// buffer when it was given, through recorded writes otherwise. Each
/// workgroup stores only its own elements.
fn double_into(
    context: &mut crate::LaunchContext,
    direct: Option<(*mut u8, usize)>,
) -> crate::KernelResult {
    let input = context.buffer(0)?.to_vec();
    for workgroup in context.workgroups() {
        let first = usize::try_from(workgroup).map_err(|e| e.to_string())? * PER_WORKGROUP;
        let mut out = Vec::new();
        for element in first..(first + PER_WORKGROUP).min(ELEMENTS) {
            let bytes: [u8; 4] = input[element * 4..element * 4 + 4]
                .try_into()
                .map_err(|_| "short read".to_owned())?;
            let value = f32::from_bits(u32::from_le_bytes(bytes));
            out.extend_from_slice(&(value * 2.0).to_bits().to_le_bytes());
        }
        if let Some((target, len)) = direct {
            // SAFETY: the launch lent argument 1 uniquely for this launch;
            // the chunks own disjoint workgroup ranges, so the concurrent
            // stores write disjoint bytes.
            assert!(first * 4 + out.len() <= len);
            unsafe {
                std::ptr::copy_nonoverlapping(out.as_ptr(), target.add(first * 4), out.len())
            };
        } else {
            context.write(1, first * 4, &out)?;
        }
    }
    Ok(())
}

/// [`double_into`] counting the chunks that found their target lent direct
/// in the process-wide counter the byte-identity test reads.
fn double_either(context: &mut crate::LaunchContext) -> crate::KernelResult {
    let direct = unsafe { context.direct_target(1) };
    if direct.is_some() {
        DIRECT_CHUNKS.fetch_add(1, Ordering::Relaxed);
    }
    double_into(context, direct)
}

/// Writes its workgroup's byte through a direct target when lent, then
/// faults at workgroup 3.
fn flaky_direct(context: &mut crate::LaunchContext) -> crate::KernelResult {
    for workgroup in context.workgroups() {
        let at = usize::try_from(workgroup).map_err(|e| e.to_string())?;
        let byte = [u8::try_from(workgroup).map_err(|e| e.to_string())?];
        if let Some((target, len)) = unsafe { context.direct_target(0) } {
            // SAFETY: the launch lent argument 0 uniquely; the chunks own
            // disjoint workgroups, so the stores write disjoint bytes.
            assert!(at < len);
            unsafe { target.add(at).write(byte[0]) };
        } else {
            context.write(0, at, &byte)?;
        }
        if workgroup == 3 {
            return Err("workgroup three refuses".to_owned());
        }
    }
    Ok(())
}

fn session(budget_bytes: u64, workers: Option<u32>) -> DeviceSession {
    session_spanned(budget_bytes, workers, 1)
}

/// A session over one logical CPU device spanning `partitions` partitions.
fn session_spanned(budget_bytes: u64, workers: Option<u32>, partitions: u32) -> DeviceSession {
    let engine = ClosureEngine::new()
        .with_kernel("square", square_plus_half)
        .with_kernel("flaky", flaky)
        .with_kernel("record_range", record_range)
        .with_kernel("collide", collide)
        .with_kernel("overwrite", overwrite_within_chunk)
        .with_kernel("record_place", record_place)
        .with_kernel("record_snapshot", record_snapshot)
        .with_kernel("competing_faults", competing_faults)
        .with_kernel("stop_at_five", stop_at_five)
        .with_kernel("write_own_view", write_own_view)
        .with_kernel("collide_through_views", collide_through_views)
        .with_kernel("write_both_views", write_both_views);
    session_spanned_with_engine(budget_bytes, workers, partitions, Arc::new(engine))
}

fn session_spanned_with_engine(
    budget_bytes: u64,
    workers: Option<u32>,
    partitions: u32,
    engine: Arc<dyn KernelEngine>,
) -> DeviceSession {
    let worker_budget = workers
        .and_then(|workers| NonZeroUsize::new(usize::try_from(workers).unwrap_or(usize::MAX)))
        .unwrap_or_else(|| thread::available_parallelism().unwrap_or(NonZeroUsize::MIN));
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CpuRuntime::new(engine, worker_budget)));
    let opened = registry
        .open_partitioned(
            DeviceSelection::Class(DeviceClass::Cpu),
            BudgetRequest::Declared(budget_bytes),
            workers.and_then(NonZeroU32::new),
            NonZeroU32::new(partitions).expect("at least one partition"),
        )
        .expect("cpu partition admits");
    DeviceSession::from_opened(opened).expect("session over the opened device")
}

fn module(session: &mut DeviceSession) -> SessionHandle {
    module_with_entries(
        session,
        &[
            "square",
            "flaky",
            "record_range",
            "collide",
            "overwrite",
            "record_place",
            "record_snapshot",
            "competing_faults",
            "stop_at_five",
            "write_own_view",
            "collide_through_views",
            "write_both_views",
        ],
    )
}

fn module_with_entries(session: &mut DeviceSession, entries: &[&str]) -> SessionHandle {
    session
        .compile(&ModuleSource::new(
            b"closure engine".as_slice(),
            entries.iter().map(|entry| (*entry).to_owned()).collect(),
        ))
        .expect("module compiles")
}

fn buffer_arg(handle: SessionHandle, span_bytes: u64) -> Arg<'static> {
    Arg::Buffer {
        id: handle.id(),
        offset_bytes: 0,
        span_bytes,
    }
}

fn input_bytes() -> Vec<u8> {
    (0..ELEMENTS)
        .flat_map(|i| (i as f32 * 0.37 - 111.0).to_bits().to_le_bytes())
        .collect()
}

fn run_square(workers: u32) -> Vec<u8> {
    run_square_spanned(workers, 1)
}

fn run_square_spanned(workers: u32, partitions: u32) -> Vec<u8> {
    let mut session = session_spanned(1 << 20, Some(workers), partitions);
    let module = module(&mut session);
    let bytes = (ELEMENTS * 4) as u64;
    let input = session.alloc(bytes).expect("input");
    let output = session.alloc(bytes).expect("output");
    session.write(input, 0, &input_bytes()).expect("write");
    let grid = (ELEMENTS / PER_WORKGROUP) as u32;
    session
        .launch(
            module,
            "square",
            &[buffer_arg(input, bytes), buffer_arg(output, bytes)],
            LaunchGeometry::new([grid, 1, 1], [PER_WORKGROUP as u32, 1, 1]),
        )
        .expect("launch");
    session.read(output, 0, bytes).expect("read")
}

#[test]
fn discovery_reports_one_cpu_entry_with_the_core_count_as_worker_capacity() {
    let mut runtime = CpuRuntime::new(
        Arc::new(ClosureEngine::new()),
        thread::available_parallelism().unwrap_or(NonZeroUsize::MIN),
    );
    let snapshot = runtime.discover().expect("discovery");
    assert_eq!(snapshot.devices().len(), 1);
    let entry = snapshot.devices().values().next().expect("one entry");
    assert_eq!(entry.class(), DeviceClass::Cpu);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    assert_eq!(entry.capabilities.max_threads_per_workgroup, cores);
    assert!(entry.device_model.as_deref().is_some_and(|m| !m.is_empty()));
}

#[test]
fn over_budget_allocation_is_recoverable_and_the_session_keeps_working() {
    let mut session = session(64, Some(2));
    let first = session.alloc(32).expect("within budget");
    let error = session.alloc(64).expect_err("over budget");
    assert_eq!(error.code, "E_DEVICE_OUT_OF_MEMORY");
    assert!(error.is_recoverable());
    // The session survived with its resident buffer intact.
    session
        .write(first, 0, &[1, 2, 3, 4])
        .expect("write after oom");
    assert_eq!(session.read(first, 0, 4).expect("read"), vec![1, 2, 3, 4]);
    let second = session.alloc(32).expect("the budget is still 32 B free");
    session.release(second).expect("release");
    session.alloc(32).expect("release returned the bytes");
}

#[test]
fn chunked_elementwise_output_is_byte_identical_for_any_worker_count() {
    let expected: Vec<u8> = input_bytes()
        .chunks_exact(4)
        .flat_map(|chunk| {
            let value =
                f32::from_bits(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            value.mul_add(value, 0.5).to_bits().to_le_bytes()
        })
        .collect();
    let one = run_square(1);
    assert_eq!(one, expected);
    for workers in [2, 3, 7, 8, 18] {
        assert_eq!(run_square(workers), one, "{workers} workers");
    }
}

/// A session over the doubling engine, with argument 1 listed direct.
fn direct_session(workers: u32) -> DeviceSession {
    let engine = ClosureEngine::new()
        .with_kernel("double", double_either)
        .with_kernel("flaky_direct", flaky_direct)
        .with_kernel("write_nine", write_nine)
        .with_direct_slots("double", vec![1])
        .with_direct_slots("flaky_direct", vec![0]);
    session_spanned_with_engine(1 << 20, Some(workers), 1, Arc::new(engine))
}

/// The doubled `input_bytes()`, element by element.
fn doubled_bytes() -> Vec<u8> {
    input_bytes()
        .chunks_exact(4)
        .flat_map(|chunk| {
            let value =
                f32::from_bits(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            (value * 2.0).to_bits().to_le_bytes()
        })
        .collect()
}

/// Run one `double` launch of `workers` workers; `aliased` binds the
/// output a second time (read-only), so its slot cannot be lent.
fn run_double(workers: u32, aliased: bool) -> Vec<u8> {
    let mut session = direct_session(workers);
    let module = module_with_entries(&mut session, &["double"]);
    let bytes = (ELEMENTS * 4) as u64;
    let input = session.alloc(bytes).expect("input");
    let output = session.alloc(bytes).expect("output");
    session.write(input, 0, &input_bytes()).expect("write");
    let mut args = vec![buffer_arg(input, bytes), buffer_arg(output, bytes)];
    if aliased {
        args.push(Arg::Buffer {
            id: output.id(),
            offset_bytes: 0,
            span_bytes: bytes,
        });
    }
    let grid = (ELEMENTS / PER_WORKGROUP) as u32;
    session
        .launch(
            module,
            "double",
            &args,
            LaunchGeometry::new([grid, 1, 1], [PER_WORKGROUP as u32, 1, 1]),
        )
        .expect("launch");
    session.sync().expect("the launch runs");
    session.read(output, 0, bytes).expect("read")
}

/// Run one `double` launch over an engine whose kernel counts, in
/// `direct_chunks`, the chunks that found their target lent direct. With
/// `aliased` the output is bound a second time (read-only).
fn run_double_counting(workers: u32, aliased: bool, direct_chunks: Arc<AtomicU64>) -> Vec<u8> {
    let counter = Arc::clone(&direct_chunks);
    let engine = ClosureEngine::new()
        .with_kernel("double", move |context: &mut crate::LaunchContext| {
            let direct = unsafe { context.direct_target(1) };
            if direct.is_some() {
                counter.fetch_add(1, Ordering::Relaxed);
            }
            double_into(context, direct)
        })
        .with_direct_slots("double", vec![1]);
    let mut session = session_spanned_with_engine(1 << 20, Some(workers), 1, Arc::new(engine));
    let module = module_with_entries(&mut session, &["double"]);
    let bytes = (ELEMENTS * 4) as u64;
    let input = session.alloc(bytes).expect("input");
    let output = session.alloc(bytes).expect("output");
    session.write(input, 0, &input_bytes()).expect("write");
    let mut args = vec![buffer_arg(input, bytes), buffer_arg(output, bytes)];
    if aliased {
        args.push(Arg::Buffer {
            id: output.id(),
            offset_bytes: 0,
            span_bytes: bytes,
        });
    }
    let grid = (ELEMENTS / PER_WORKGROUP) as u32;
    session
        .launch(
            module,
            "double",
            &args,
            LaunchGeometry::new([grid, 1, 1], [PER_WORKGROUP as u32, 1, 1]),
        )
        .expect("launch");
    session.sync().expect("the launch runs");
    session.read(output, 0, bytes).expect("read")
}

#[test]
fn a_direct_launch_is_byte_identical_to_the_scratch_launch_at_any_worker_count() {
    let expected = doubled_bytes();
    let before = DIRECT_CHUNKS.load(Ordering::Relaxed);
    for workers in [1u32, 4, 8] {
        assert_eq!(
            run_double(workers, false),
            expected,
            "{workers} workers through the lent buffer"
        );
    }
    assert!(
        DIRECT_CHUNKS.load(Ordering::Relaxed) > before,
        "the launches ran through lent buffers"
    );
}

#[test]
fn an_aliased_buffer_is_not_lent_direct_and_the_launch_keeps_the_snapshot_path() {
    // The output is bound twice (the second binding read-only), so the
    // slot is not lent: the kernel writes through recorded snapshots and
    // the bytes still land.
    let expected = doubled_bytes();
    let direct_chunks = Arc::new(AtomicU64::new(0));
    assert_eq!(
        run_double_counting(4, true, Arc::clone(&direct_chunks)),
        expected
    );
    assert_eq!(
        direct_chunks.load(Ordering::Relaxed),
        0,
        "nothing was lent to the aliased launch"
    );
    // The same kernel without the alias is lent, by the same checks.
    assert_eq!(
        run_double_counting(4, false, Arc::clone(&direct_chunks)),
        expected
    );
    assert!(
        direct_chunks.load(Ordering::Relaxed) > 0,
        "the unaliased launch was lent"
    );
}

#[test]
fn direct_slots_leave_partial_buffer_views_on_snapshot_path() {
    for offset in [0u64, 16] {
        let direct_chunks = Arc::new(AtomicU64::new(0));
        let counter = Arc::clone(&direct_chunks);
        let engine = ClosureEngine::new()
            .with_kernel("double", move |context: &mut crate::LaunchContext| {
                let direct = unsafe { context.direct_target(1) };
                if direct.is_some() {
                    counter.fetch_add(1, Ordering::Relaxed);
                }
                double_into(context, direct)
            })
            .with_direct_slots("double", vec![1]);
        let mut session = session_spanned_with_engine(1 << 20, Some(4), 1, Arc::new(engine));
        let module = module_with_entries(&mut session, &["double"]);
        let bytes = (ELEMENTS * 4) as u64;
        let input = session.alloc(bytes).expect("input");
        let output = session.alloc(bytes + 32).expect("output");
        session.write(input, 0, &input_bytes()).expect("write");
        session
            .write(output, 0, &vec![0x5a; (bytes + 32) as usize])
            .expect("seed");
        let args = [
            buffer_arg(input, bytes),
            Arg::Buffer {
                id: output.id(),
                offset_bytes: offset,
                span_bytes: bytes,
            },
        ];
        let grid = (ELEMENTS / PER_WORKGROUP) as u32;
        session
            .launch(
                module,
                "double",
                &args,
                LaunchGeometry::new([grid, 1, 1], [PER_WORKGROUP as u32, 1, 1]),
            )
            .expect("launch");
        session.sync().expect("sync");
        assert_eq!(
            direct_chunks.load(Ordering::Relaxed),
            0,
            "partial view at {offset}"
        );
        let mut expected = vec![0x5a; (bytes + 32) as usize];
        expected[offset as usize..(offset + bytes) as usize].copy_from_slice(&doubled_bytes());
        assert_eq!(session.read(output, 0, bytes + 32).expect("read"), expected);
    }
}

#[test]
fn a_faulting_launch_keeps_its_direct_writes_and_a_later_launch_sees_them() {
    // The faulting launch's scratch writes would be dropped; its direct
    // writes already landed, so they stay, and the later queued launch
    // writes over byte 0 before the fault is delivered at sync.
    let mut session = direct_session(1);
    let module = module_with_entries(&mut session, &["flaky_direct", "write_nine"]);
    let out = session.alloc(8).expect("out");
    session
        .launch(
            module,
            "flaky_direct",
            &[buffer_arg(out, 8)],
            LaunchGeometry::new([8, 1, 1], [1, 1, 1]),
        )
        .expect("launch");
    session
        .launch(
            module,
            "write_nine",
            &[buffer_arg(out, 8)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .expect("launch");
    let error = session.sync().expect_err("the first launch faults");
    assert_eq!(error.code, E_DEVICE_KERNEL_FAULT);
    assert_eq!(
        session.read(out, 0, 8).expect("read"),
        vec![9, 1, 2, 3, 4, 5, 6, 7],
        "the faulting launch's direct writes stayed and the later launch's write won"
    );
}

fn read_ranges(bytes: &[u8]) -> Vec<(u64, u64)> {
    let word = |at: usize| {
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&bytes[at..at + 8]);
        u64::from_le_bytes(raw)
    };
    (0..bytes.len() / 16)
        .map(|chunk| (word(chunk * 16), word(chunk * 16 + 8)))
        .collect()
}

#[test]
fn chunk_ranges_partition_every_workgroup_once_in_order() {
    // 100 workgroups, 2 workers: 8 chunks (4 per worker), 13 or 12 each.
    let mut session = session(1 << 20, Some(2));
    let module = module(&mut session);
    let out = session.alloc(8 * 16).expect("out");
    session
        .launch(
            module,
            "record_range",
            &[buffer_arg(out, 8 * 16)],
            LaunchGeometry::new([10, 5, 2], [1, 1, 1]),
        )
        .expect("launch");
    let ranges = read_ranges(&session.read(out, 0, 8 * 16).expect("read"));
    assert_eq!(ranges.len(), 8);
    let mut next = 0;
    for (chunk, (start, end)) in ranges.iter().enumerate() {
        assert_eq!(*start, next, "chunk {chunk} starts where the last ended");
        assert_eq!(end - start, if chunk < 4 { 13 } else { 12 });
        next = *end;
    }
    assert_eq!(next, 100);
}

#[test]
fn small_launches_get_one_chunk_per_workgroup_and_chunk_workgroups_covers_the_grid() {
    for (total, workers) in [(1, 1), (3, 4), (16, 4), (17, 4), (1000, 18), (0, 3)] {
        let count = crate::engine::chunk_total(total, workers);
        assert_eq!(count, total.min(4 * workers as u64).max(1));
        let mut next = 0;
        for chunk in 0..count {
            let range = crate::chunk_workgroups(total, chunk, count);
            assert_eq!(range.start, next, "total {total} chunk {chunk}");
            next = range.end;
        }
        assert_eq!(next, total, "total {total} workers {workers}");
    }
}

#[test]
fn two_chunks_writing_the_same_byte_fail_the_launch_and_leave_the_buffer_unchanged() {
    let mut session = session(1 << 20, Some(2));
    let module = module(&mut session);
    let out = session.alloc(8).expect("out");
    session.write(out, 0, &[9; 8]).expect("seed");
    let launch = session
        .launch(
            module,
            "collide",
            &[buffer_arg(out, 8)],
            LaunchGeometry::new([8, 1, 1], [1, 1, 1]),
        )
        .expect("launch encodes");
    let error = session.sync().expect_err("the overlap is a fault");
    assert_eq!(error.code, E_DEVICE_KERNEL_FAULT);
    assert_eq!(error.launch_ids, vec![launch]);
    // The check runs before any write lands.
    assert_eq!(session.read(out, 0, 8).expect("read"), vec![9; 8]);
}

#[test]
fn a_one_workgroup_launch_is_one_chunk_and_cannot_collide() {
    let mut session = session(1 << 20, Some(1));
    let module = module(&mut session);
    let out = session.alloc(8).expect("out");
    session
        .launch(
            module,
            "collide",
            &[buffer_arg(out, 8)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .expect("launch");
    assert_eq!(session.read(out, 0, 1).expect("read"), vec![0]);
}

#[test]
fn overlapping_writes_inside_one_chunk_are_allowed_and_the_last_wins() {
    // 1 worker, 16 workgroups: 4 chunks of 4 workgroups; each chunk rewrites
    // its own word per workgroup.
    let mut session = session(1 << 20, Some(1));
    let module = module(&mut session);
    let out = session.alloc(16).expect("out");
    session
        .launch(
            module,
            "overwrite",
            &[buffer_arg(out, 16)],
            LaunchGeometry::new([16, 1, 1], [1, 1, 1]),
        )
        .expect("launch");
    let bytes = session.read(out, 0, 16).expect("read");
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect();
    assert_eq!(words, vec![3, 7, 11, 15]);
}

#[test]
fn a_fault_is_attributed_to_the_launch_that_raised_it() {
    let mut session = session(1 << 20, Some(4));
    let module = module(&mut session);
    let out = session.alloc(16).expect("out");
    let launch = |session: &mut DeviceSession, flag: u8| -> LaunchId {
        session
            .launch(
                module,
                "flaky",
                &[buffer_arg(out, 16), Arg::Bytes(&[flag])],
                LaunchGeometry::new([8, 1, 1], [1, 1, 1]),
            )
            .expect("launch encodes")
    };
    let good = launch(&mut session, 0);
    let bad = launch(&mut session, 1);
    let panicking = launch(&mut session, 2);
    let error = session.sync().expect_err("the sync delivers the faults");
    assert_eq!(error.code, E_DEVICE_KERNEL_FAULT);
    assert_eq!(error.launch_ids, vec![bad, panicking]);
    assert!(!error.launch_ids.contains(&good));
    assert!(error.is_recoverable());
    let work = coverage_of(&mut session).work;
    assert_eq!(work.stage_launches, 3);
    assert_eq!(work.planned_chunks, 24);
    assert_eq!(work.started_chunks, 24);
    assert_eq!(work.completed_chunks, 24);
    assert_eq!(work.observed_chunks, 23);
    assert_eq!(
        work.unobserved_chunks, 1,
        "the panicking chunk has no returned timing record"
    );
    // The good launch's writes landed; the session is still usable.
    let bytes = session.read(out, 0, 8).expect("session survives a fault");
    assert_eq!(bytes, vec![7; 8]);
}

#[test]
fn lowest_chunk_fault_wins_even_when_a_later_chunk_finishes_first() {
    let mut session = session(1 << 20, Some(2));
    let module = module(&mut session);
    let launch = session
        .launch(
            module,
            "competing_faults",
            &[],
            LaunchGeometry::new([2, 1, 1], [1, 1, 1]),
        )
        .expect("launch encodes");
    let error = session.sync().expect_err("both chunks fault");
    assert_eq!(error.launch_ids, vec![launch]);
    // Chunk order decides: the reported fault is chunk 0's, and the later
    // chunk's fault is not reported even though it finished first.
    assert!(error.has_arg("chunk", "0"), "{error:?}");
    assert_eq!(
        error
            .args
            .iter()
            .filter(|(name, _)| *name == "chunk")
            .count(),
        1,
        "{error:?}"
    );
}

#[test]
fn a_faulting_launch_discards_writes_from_successful_chunks() {
    let mut session = session(1 << 20, Some(4));
    let module = module(&mut session);
    let out = session.alloc(8).expect("out");
    session.write(out, 0, &[9; 8]).expect("seed");
    let launch = session
        .launch(
            module,
            "flaky",
            &[buffer_arg(out, 8), Arg::Bytes(&[1])],
            LaunchGeometry::new([8, 1, 1], [1, 1, 1]),
        )
        .expect("launch encodes");
    let error = session.sync().expect_err("one chunk faults");
    assert_eq!(error.launch_ids, vec![launch]);
    assert_eq!(session.read(out, 0, 8).expect("read"), vec![9; 8]);
}

/// Two disjoint views of one backing buffer write independently across
/// chunks: the overlap check follows absolute backing ranges, so both
/// views' writes land.
#[test]
fn disjoint_views_of_one_backing_write_independently_across_chunks() {
    let mut session = session(1 << 20, Some(2));
    let module = module(&mut session);
    let backing = session.alloc(32).expect("backing");
    session.write(backing, 0, &[9; 32]).expect("seed");
    session
        .launch(
            module,
            "write_own_view",
            &[
                Arg::Buffer {
                    id: backing.id(),
                    offset_bytes: 0,
                    span_bytes: 4,
                },
                Arg::Buffer {
                    id: backing.id(),
                    offset_bytes: 16,
                    span_bytes: 4,
                },
            ],
            LaunchGeometry::new([8, 1, 1], [1, 1, 1]),
        )
        .expect("launch");
    let mut expected = vec![9; 32];
    expected[0..4].copy_from_slice(&[0, 1, 2, 3]);
    expected[16..20].copy_from_slice(&[4, 5, 6, 7]);
    assert_eq!(session.read(backing, 0, 32).expect("read"), expected);
}

/// Two overlapping views of one backing are one range to the overlap
/// check: different chunks writing them through different arguments fail
/// the launch and leave the buffer unchanged.
#[test]
fn overlapping_views_of_one_backing_are_refused_across_chunks_by_absolute_range() {
    let mut session = session(1 << 20, Some(2));
    let module = module(&mut session);
    let backing = session.alloc(8).expect("backing");
    session.write(backing, 0, &[9; 8]).expect("seed");
    session
        .launch(
            module,
            "collide_through_views",
            &[
                Arg::Buffer {
                    id: backing.id(),
                    offset_bytes: 0,
                    span_bytes: 8,
                },
                Arg::Buffer {
                    id: backing.id(),
                    offset_bytes: 0,
                    span_bytes: 8,
                },
            ],
            LaunchGeometry::new([2, 1, 1], [1, 1, 1]),
        )
        .expect("launch encodes");
    let error = session.sync().expect_err("the views overlap absolutely");
    assert_eq!(error.code, E_DEVICE_KERNEL_FAULT);
    assert_eq!(
        session.read(backing, 0, 8).expect("read"),
        vec![9; 8],
        "the check runs before any write lands"
    );
}

/// Writes through overlapping views inside one chunk may overlap: the
/// chunk's last write wins, whatever argument it went through.
#[test]
fn overlapping_views_inside_one_chunk_are_allowed_and_the_last_wins() {
    let mut session = session(1 << 20, Some(1));
    let module = module(&mut session);
    let backing = session.alloc(2).expect("backing");
    session.write(backing, 0, &[7, 7]).expect("seed");
    session
        .launch(
            module,
            "write_both_views",
            &[
                Arg::Buffer {
                    id: backing.id(),
                    offset_bytes: 0,
                    span_bytes: 2,
                },
                Arg::Buffer {
                    id: backing.id(),
                    offset_bytes: 0,
                    span_bytes: 2,
                },
            ],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .expect("launch");
    assert_eq!(session.read(backing, 0, 2).expect("read"), vec![2, 7]);
}

#[test]
fn snapshot_keys_are_shared_by_chunks_and_unique_across_runtime_instances() {
    let read_snapshot = |session: &mut DeviceSession| {
        let module = module_with_entries(session, &["record_snapshot"]);
        let out = session.alloc(8 * 8).expect("out");
        session
            .launch(
                module,
                "record_snapshot",
                &[buffer_arg(out, 8 * 8)],
                LaunchGeometry::new([8, 1, 1], [1, 1, 1]),
            )
            .expect("launch");
        let bytes = session.read(out, 0, 8 * 8).expect("read");
        (0..8)
            .map(|chunk| {
                u64::from_le_bytes(bytes[chunk * 8..chunk * 8 + 8].try_into().expect("8 bytes"))
            })
            .collect::<Vec<_>>()
    };
    let mut first = session(1 << 20, Some(2));
    let mut second = session(1 << 20, Some(2));
    let first_keys = read_snapshot(&mut first);
    let second_keys = read_snapshot(&mut second);
    assert!(first_keys.iter().all(|key| *key == first_keys[0]));
    assert!(second_keys.iter().all(|key| *key == second_keys[0]));
    assert_ne!(first_keys[0], second_keys[0]);
}

#[test]
fn host_name_empty_first_candidate_falls_through_to_the_second() {
    let picked = crate::runtime::first_non_empty_trimmed([
        Some(String::new()),
        Some("  box.local\n".to_owned()),
    ]);
    assert_eq!(picked.as_deref(), Some("box.local"));
}

#[test]
fn host_name_whitespace_only_candidate_falls_through() {
    let picked = crate::runtime::first_non_empty_trimmed([
        Some(" \t\n".to_owned()),
        None,
        Some("worker-host".to_owned()),
    ]);
    assert_eq!(picked.as_deref(), Some("worker-host"));
}

#[test]
fn host_name_all_empty_candidates_give_none() {
    let picked = crate::runtime::first_non_empty_trimmed([
        Some(String::new()),
        None,
        Some("   ".to_owned()),
    ]);
    assert_eq!(picked, None);
}

/// The calling thread's nice value. Linux exposes it per thread; the other
/// targets have no readable equivalent here, so the probe reports zero there
/// and the priority comparison is gated to Linux.
#[cfg(target_os = "linux")]
fn nice_of_current_thread() -> i32 {
    // SAFETY: `SYS_gettid` takes no arguments and cannot fail.
    let tid = unsafe { libc::syscall(libc::SYS_gettid) };
    let tid = libc::id_t::try_from(tid).expect("a TID fits id_t");
    // SAFETY: `__errno_location` returns the calling thread's errno slot;
    // clearing it first lets the assertion tell a real failure from a legal
    // nice value of -1.
    unsafe { *libc::__errno_location() = 0 };
    // SAFETY: `getpriority` only reads the nice value of the thread
    // identified by `tid`.
    let nice = unsafe { libc::getpriority(libc::PRIO_PROCESS, tid) };
    let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
    assert!(
        !(nice == -1 && errno != 0),
        "the test thread has a readable nice value"
    );
    nice
}

#[cfg(not(target_os = "linux"))]
fn nice_of_current_thread() -> i32 {
    0
}

fn run_nice_probe(pool: &WorkerPool) -> Vec<i32> {
    pool.run_chunks(2, |_| nice_of_current_thread())
        .into_iter()
        .map(|chunk| chunk.expect("the nice probe chunk runs"))
        .collect()
}

#[test]
fn worker_priority_default_is_normal() {
    assert_eq!(WorkerPriority::default(), WorkerPriority::Normal);
}

#[test]
fn worker_priority_observations_come_from_each_started_pool_thread() {
    let pool = WorkerPool::new(
        std::num::NonZeroUsize::new(2).expect("two workers"),
        WorkerPriority::Reduced,
    );
    let observations = pool.priority_observations();
    assert_eq!(observations.len(), 2);
    #[cfg(target_os = "macos")]
    assert!(
        observations
            .iter()
            .all(|label| label == "macos-qos=17,relative=0"),
        "{observations:?}"
    );
    #[cfg(target_os = "linux")]
    assert!(
        observations
            .iter()
            .all(|label| label.starts_with("linux-nice=")),
        "{observations:?}"
    );
    assert_eq!(pool.run_chunks(2, |index| index), vec![Ok(0), Ok(1)]);
}

/// Back-to-back launches hand chunks to workers that are still polling for the
/// next job; results must stay in chunk order, a panic must stay in its chunk,
/// and a pool that went idle past the polling budget must still wake.
#[test]
fn chunk_runs_stay_ordered_across_back_to_back_and_idle_launches() {
    for workers in [1usize, 3] {
        let pool = WorkerPool::new(
            NonZeroUsize::new(workers).expect("workers"),
            WorkerPriority::Normal,
        );
        for round in 0..300u64 {
            let out = pool.run_chunks(7, move |index| index * 10 + round);
            let expected: Vec<Result<u64, String>> =
                (0..7).map(|index| Ok(index * 10 + round)).collect();
            assert_eq!(out, expected, "round {round} on {workers} workers");
        }
        let out = pool.run_chunks(4, |index| {
            assert_ne!(index, 2, "chunk two fails");
            index
        });
        assert_eq!(out[0], Ok(0));
        assert_eq!(out[3], Ok(3));
        assert!(
            out[2]
                .as_ref()
                .is_err_and(|message| message.contains("chunk two fails")),
            "the panic is that chunk's error: {out:?}"
        );
        thread::sleep(Duration::from_millis(5));
        assert_eq!(pool.run_chunks(2, |index| index), vec![Ok(0), Ok(1)]);
        assert!(pool.run_chunks(0, |index| index).is_empty());
    }
}

#[test]
fn worker_priority_reduced_workers_raise_nice_above_normal_ones() {
    #[cfg(target_os = "linux")]
    let spawner_nice = nice_of_current_thread();
    let normal_pool = WorkerPool::new(
        NonZeroUsize::new(2).expect("two workers"),
        WorkerPriority::Normal,
    );
    let normal = run_nice_probe(&normal_pool);
    let reduced_pool = WorkerPool::new(
        NonZeroUsize::new(2).expect("two workers"),
        WorkerPriority::Reduced,
    );
    let reduced = run_nice_probe(&reduced_pool);
    assert_eq!(normal.len(), 2, "the Normal pool ran both chunks");
    assert_eq!(reduced.len(), 2, "the Reduced pool ran both chunks");
    #[cfg(target_os = "linux")]
    {
        assert!(
            normal.iter().all(|nice| *nice == spawner_nice),
            "Normal workers keep the spawning thread's nice value: {normal:?} vs {spawner_nice}"
        );
        let baseline = normal.first().copied().expect("a Normal worker value");
        let expected = baseline.saturating_add(10).min(19);
        assert!(
            reduced.iter().all(|nice| *nice >= expected),
            "Reduced workers raise their nice value toward the maximum by 10: {reduced:?} vs {baseline}"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn reduced_nice_raises_valid_negative_one_to_nine() {
    assert_eq!(crate::pool::reduced_nice(-1, 0), Some(9));
}

#[cfg(target_os = "linux")]
#[test]
fn reduced_nice_treats_minus_one_with_errno_as_query_failure() {
    assert_eq!(crate::pool::reduced_nice(-1, libc::EPERM), None);
    assert_eq!(crate::pool::reduced_nice(-1, libc::ESRCH), None);
}

#[cfg(target_os = "linux")]
#[test]
fn reduced_nice_adds_ten_to_ordinary_values() {
    assert_eq!(crate::pool::reduced_nice(0, 0), Some(10));
    assert_eq!(crate::pool::reduced_nice(5, 0), Some(15));
    assert_eq!(crate::pool::reduced_nice(10, 0), Some(19));
    assert_eq!(crate::pool::reduced_nice(19, 0), Some(19));
}

#[cfg(target_os = "linux")]
#[test]
fn reduced_nice_ignores_stale_errno_for_non_minus_one() {
    assert_eq!(crate::pool::reduced_nice(3, libc::EPERM), Some(13));
}

/// Rule 18: the output of one logical device is byte-identical however many
/// partitions it spans and however many workers each core set holds.
#[test]
fn spanned_output_is_byte_identical_for_any_partition_and_worker_count() {
    let one = run_square(1);
    for partitions in [1, 2, 3, 6] {
        for workers in [1, 2, 6, 7, 12] {
            assert_eq!(
                run_square_spanned(workers, partitions),
                one,
                "{partitions} partitions x {workers} workers"
            );
        }
    }
}

/// Each partition owns one contiguous workgroup range in partition order;
/// the global chunks cover the grid once in linear order, and every chunk
/// sees the partition that ran it.
#[test]
fn spanned_chunks_cover_the_grid_in_partition_order_and_name_their_partition() {
    // 100 workgroups over 3 partitions of 6 workers (2 each): partition
    // ranges 34, 33, 33; each split into 8 chunks.
    let mut session = session_spanned(1 << 20, Some(6), 3);
    let module = module(&mut session);
    let chunks = 24;
    let out = session.alloc(chunks * 32).expect("out");
    session
        .launch(
            module,
            "record_place",
            &[buffer_arg(out, chunks * 32)],
            LaunchGeometry::new([10, 5, 2], [1, 1, 1]),
        )
        .expect("launch");
    let bytes = session.read(out, 0, chunks * 32).expect("read");
    let word = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"));
    let mut next = 0;
    let mut per_partition = [0u64; 3];
    let mut last_partition = 0;
    for chunk in 0..chunks as usize {
        let (start, end) = (word(chunk * 32), word(chunk * 32 + 8));
        let (partition, count) = (word(chunk * 32 + 16), word(chunk * 32 + 24));
        assert_eq!(start, next, "chunk {chunk} starts where the last ended");
        assert_eq!(count, 3);
        assert!(partition >= last_partition, "partition order");
        last_partition = partition;
        per_partition[partition as usize] += end - start;
        next = end;
    }
    assert_eq!(next, 100);
    assert_eq!(per_partition, [34, 33, 33]);
}

/// The original requested budget remains global when partition core sets
/// floor to one worker each; chunk coverage and identity survive 512 parts.
#[test]
fn one_pool_bounds_workers_and_covers_512_partitions() {
    let partitions = 512u32;
    let workgroups_per_partition = 16u32;
    for workers in [9u32, 18] {
        let worker_ids = Arc::new(Mutex::new(HashSet::<ThreadId>::new()));
        let rendezvous = Arc::new(Barrier::new(workers as usize));
        let seen = Arc::clone(&worker_ids);
        let barrier = Arc::clone(&rendezvous);
        let engine = ClosureEngine::new().with_kernel("record_place", move |context| {
            if context.chunk_index() < u64::from(workers) {
                barrier.wait();
            }
            seen.lock()
                .map_err(|_| "worker-id lock poisoned".to_owned())?
                .insert(thread::current().id());
            record_place(context)
        });
        let mut session =
            session_spanned_with_engine(1 << 20, Some(workers), partitions, Arc::new(engine));
        let module = module_with_entries(&mut session, &["record_place"]);
        let chunks = partitions as usize;
        let out = session.alloc((chunks * 32) as u64).expect("out");
        session
            .launch(
                module,
                "record_place",
                &[buffer_arg(out, (chunks * 32) as u64)],
                LaunchGeometry::new([partitions * workgroups_per_partition, 1, 1], [1, 1, 1]),
            )
            .expect("launch");
        let bytes = session
            .read(out, 0, (chunks * 32) as u64)
            .expect("all chunks complete");
        let word = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"));
        for partition in 0..partitions as usize {
            let at = partition * 32;
            let first = (partition * workgroups_per_partition as usize) as u64;
            assert_eq!(word(at), first, "partition {partition} start");
            assert_eq!(
                word(at + 8),
                first + u64::from(workgroups_per_partition),
                "partition {partition} end"
            );
            assert_eq!(word(at + 16), partition as u64, "partition identity");
            assert_eq!(word(at + 24), u64::from(partitions), "partition count");
        }
        assert_eq!(
            worker_ids.lock().expect("worker ids").len(),
            workers as usize
        );
    }
}

/// Every chunk of every partition is overlap-checked together: two
/// partitions writing the same byte fail the launch, the fault names both
/// partitions, and no write lands.
#[test]
fn chunks_of_two_partitions_writing_the_same_byte_fail_the_launch() {
    let mut session = session_spanned(1 << 20, Some(2), 2);
    let module = module(&mut session);
    let out = session.alloc(8).expect("out");
    session.write(out, 0, &[9; 8]).expect("seed");
    let launch = session
        .launch(
            module,
            "collide",
            &[buffer_arg(out, 8)],
            LaunchGeometry::new([2, 1, 1], [1, 1, 1]),
        )
        .expect("launch encodes");
    let error = session
        .sync()
        .expect_err("the cross-partition overlap is a fault");
    assert_eq!(error.code, E_DEVICE_KERNEL_FAULT);
    assert_eq!(error.launch_ids, vec![launch]);
    assert_eq!(session.read(out, 0, 8).expect("read"), vec![9; 8]);
}

/// The partitions share one buffer store under the summed budget (rule
/// 16.3: no partitioned buffers): one buffer may take the whole budget.
#[test]
fn spanned_partitions_share_one_store_under_the_summed_budget() {
    let mut session = session_spanned(90, Some(3), 3);
    let whole = session.alloc(90).expect("one buffer takes every share");
    let error = session.alloc(1).expect_err("the summed budget is spent");
    assert_eq!(error.code, "E_DEVICE_OUT_OF_MEMORY");
    session.release(whole).expect("release");
    session.alloc(45).expect("the bytes came back");
}

/// A grid smaller than the partition count leaves trailing partitions
/// without work; an empty grid still runs (one empty chunk), as on one
/// partition.
#[test]
fn small_and_empty_grids_run_on_a_spanned_device() {
    let mut session = session_spanned(1 << 20, Some(6), 6);
    let module = module(&mut session);
    let out = session.alloc(6 * 32).expect("out");
    for grid in [0, 2] {
        session
            .launch(
                module,
                "record_place",
                &[buffer_arg(out, 6 * 32)],
                LaunchGeometry::new([grid, 1, 1], [1, 1, 1]),
            )
            .expect("launch");
        session.sync().expect("runs");
    }
    let bytes = session.read(out, 0, 6 * 32).expect("read");
    let word = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"));
    // The grid of 2: chunk 0 on partition 0, chunk 1 on partition 1.
    assert_eq!((word(0), word(8), word(16)), (0, 1, 0));
    assert_eq!((word(32), word(40), word(48)), (1, 2, 1));
}

/// The runtime refuses a malformed span: zero partitions, a repeated
/// partition id, and a second bind.
#[test]
fn open_partitions_refuses_empty_duplicate_and_rebinding() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CpuRuntime::new(
        Arc::new(ClosureEngine::new()),
        NonZeroUsize::new(2).expect("two workers"),
    )));
    let Ok(opened) = registry.open_partitioned(
        DeviceSelection::Class(DeviceClass::Cpu),
        BudgetRequest::Declared(64),
        NonZeroU32::new(2),
        NonZeroU32::new(2).expect("two"),
    ) else {
        panic!("two partitions admit");
    };
    let partitions: Vec<_> = opened.partitions().cloned().collect();
    let mut fresh = CpuRuntime::new(
        Arc::new(ClosureEngine::new()),
        NonZeroUsize::new(2).expect("two workers"),
    );
    fresh.discover().expect("discovers");
    assert_eq!(
        fresh.open_partitions(&[]).expect_err("empty").code,
        "E_INVALID_ARGS"
    );
    let twice = [partitions[0].clone(), partitions[0].clone()];
    assert_eq!(
        fresh
            .open_partitions(&twice)
            .expect_err("duplicate id")
            .code,
        "E_INVALID_ARGS"
    );
    fresh.open_partitions(&partitions).expect("binds");
    assert_eq!(
        fresh.open_partitions(&partitions).expect_err("rebind").code,
        "E_INTERNAL"
    );
}

#[test]
fn empty_grid_validates_bindings_without_running_kernel() {
    let engine = ClosureEngine::new().with_kernel("write_one", |context| context.write(0, 0, &[9]));
    let mut session = session_spanned_with_engine(256, Some(1), 1, Arc::new(engine));
    let module = module_with_entries(&mut session, &["write_one"]);
    let output = session.alloc(16).unwrap();
    session.write(output, 0, &[7; 16]).unwrap();
    let geometry = LaunchGeometry::new([0, 1, 1], [1, 1, 1]);
    assert!(
        session
            .launch(module, "write_one", &[buffer_arg(output, 17)], geometry)
            .is_err()
    );
    session
        .launch(module, "write_one", &[buffer_arg(output, 16)], geometry)
        .unwrap();
    assert_eq!(session.read(output, 0, 16).unwrap(), vec![7; 16]);
}

#[test]
fn zeroed_allocation_first_output_launch_preserves_unwritten_bytes() {
    let engine = ClosureEngine::new().with_kernel("write_one", |context| context.write(0, 0, &[9]));
    let mut session = session_spanned_with_engine(256, Some(1), 1, Arc::new(engine));
    let module = module_with_entries(&mut session, &["write_one"]);
    let output = session.alloc_zeroed(16).unwrap();
    assert_eq!(session.stats().host_to_device_bytes, 0);
    session
        .launch(
            module,
            "write_one",
            &[buffer_arg(output, 16)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    assert_eq!(session.stats().host_to_device_bytes, 0);
    let mut expected = vec![0; 16];
    expected[0] = 9;
    assert_eq!(session.read(output, 0, 16).unwrap(), expected);
}

#[test]
fn zeroed_allocation_scratch_is_zero_on_first_launch_with_input() {
    let engine = ClosureEngine::new().with_kernel("use_scratch", |context| {
        let input = context.buffer(0)?.to_vec();
        let scratch = context.buffer(1)?.to_vec();
        if scratch != [0; 16] {
            return Err("scratch was not zeroed".to_owned());
        }
        context.write(1, 0, &input)
    });
    let mut session = session_spanned_with_engine(256, Some(1), 1, Arc::new(engine));
    let module = module_with_entries(&mut session, &["use_scratch"]);
    let input = session.alloc(16).unwrap();
    session.write(input, 0, &[7; 16]).unwrap();
    let scratch = session.alloc_zeroed(16).unwrap();
    session
        .launch(
            module,
            "use_scratch",
            &[buffer_arg(input, 16), buffer_arg(scratch, 16)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    assert_eq!(session.read(scratch, 0, 16).unwrap(), vec![7; 16]);
    assert_eq!(session.stats().host_to_device_bytes, 0);
}

#[test]
fn zeroed_allocation_does_not_submit_queued_work_and_reuses_zeroed_buffers() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let calls = Arc::new(AtomicUsize::new(0));
    let recorded = Arc::clone(&calls);
    let engine = ClosureEngine::new().with_kernel("record", move |_| {
        recorded.fetch_add(1, Ordering::SeqCst);
        Ok(())
    });
    let mut session = session_spanned_with_engine(256, Some(1), 1, Arc::new(engine));
    let module = module_with_entries(&mut session, &["record"]);
    let dirty = session.alloc(16).unwrap();
    session.write(dirty, 0, &[7; 16]).unwrap();
    session.release(dirty).unwrap();
    session
        .launch(
            module,
            "record",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    let reused = session.alloc_zeroed(16).unwrap();
    let fresh = session.alloc_zeroed(24).unwrap();
    let empty = session.alloc_zeroed(0).unwrap();
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "allocation must not submit queued work"
    );
    assert_eq!(session.read(reused, 0, 16).unwrap(), vec![0; 16]);
    assert_eq!(session.read(fresh, 0, 24).unwrap(), vec![0; 24]);
    assert_eq!(session.read(empty, 0, 0).unwrap(), Vec::<u8>::new());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(session.stats().buffer_pool_hits, 1);
}

#[test]
fn a_released_buffer_is_reused_without_a_backing_allocation_and_reads_as_zeros() {
    let mut session = session(256, None);
    let buffer = session.alloc(16).unwrap();
    session.write(buffer, 0, &[7; 8]).unwrap();
    session.release(buffer).unwrap();
    let reused = session.alloc(16).unwrap();
    let stats = session.stats();
    assert_eq!(
        stats.buffer_alloc_count, 1,
        "the reuse allocates no backing"
    );
    assert_eq!(
        stats.buffer_release_count, 0,
        "parking a released buffer frees no backing"
    );
    assert_eq!(stats.buffer_pool_hits, 1);
    assert_eq!(stats.buffer_pool_buffers, 0);
    // The pool's zero law: a reused allocation reads exactly like a fresh one.
    assert_eq!(session.read(reused, 0, 8).unwrap(), vec![0; 8]);
    let stats = session.stats();
    assert_eq!(stats.allocated_bytes, 16);
    assert_eq!(stats.peak_allocated_bytes, 16);
}

#[test]
fn releasing_a_buffer_no_queued_launch_names_does_not_submit_and_parks_it() {
    let engine = ClosureEngine::new().with_kernel("write_one", |context| context.write(0, 0, &[9]));
    let mut session = session_spanned_with_engine(256, Some(1), 1, Arc::new(engine));
    let module = module_with_entries(&mut session, &["write_one"]);
    let launched = session.alloc(16).unwrap();
    let spare = session.alloc(16).unwrap();
    session
        .launch(
            module,
            "write_one",
            &[buffer_arg(launched, 16)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    session.write(spare, 0, &[7; 16]).unwrap();
    session.release(spare).unwrap();
    assert_eq!(
        coverage_of(&mut session).work.submissions,
        0,
        "neither the write nor the release names a queued binding"
    );
    // The parked buffer is handed out zeroed; the read that shows it is the
    // sync point that runs the still-queued launch.
    let reused = session.alloc(16).unwrap();
    assert_eq!(session.read(reused, 0, 16).unwrap(), vec![0; 16]);
    assert_eq!(coverage_of(&mut session).work.submissions, 1);
    let mut expected = vec![0; 16];
    expected[0] = 9;
    assert_eq!(session.read(launched, 0, 16).unwrap(), expected);
}

/// A host write no queued launch names needs no sync point of its own: the
/// queue keeps waiting, and the launch still runs and lands at the read.
#[test]
fn writing_a_buffer_no_queued_launch_names_does_not_submit() {
    let engine = ClosureEngine::new().with_kernel("write_one", |context| context.write(0, 0, &[9]));
    let mut session = session_spanned_with_engine(256, Some(1), 1, Arc::new(engine));
    let module = module_with_entries(&mut session, &["write_one"]);
    let launched = session.alloc(16).unwrap();
    let other = session.alloc(16).unwrap();
    session
        .launch(
            module,
            "write_one",
            &[buffer_arg(launched, 16)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    session.write(other, 0, &[7; 16]).unwrap();
    assert_eq!(
        coverage_of(&mut session).work.submissions,
        0,
        "the queued launch does not name the written buffer"
    );
    // The read is the sync point: it runs the launch, and `other` kept its
    // write.
    assert_eq!(session.read(other, 0, 16).unwrap(), vec![7; 16]);
    assert_eq!(coverage_of(&mut session).work.submissions, 1);
    let mut expected = vec![0; 16];
    expected[0] = 9;
    assert_eq!(session.read(launched, 0, 16).unwrap(), expected);
}

/// A write naming a queued binding runs the launch first, so the launch can
/// never overwrite the bytes the host wrote after encoding it.
#[test]
fn writing_a_buffer_a_queued_launch_names_runs_the_launch_first() {
    let engine = ClosureEngine::new().with_kernel("write_one", |context| context.write(0, 0, &[9]));
    let mut session = session_spanned_with_engine(256, Some(1), 1, Arc::new(engine));
    let module = module_with_entries(&mut session, &["write_one"]);
    let target = session.alloc(16).unwrap();
    session
        .launch(
            module,
            "write_one",
            &[buffer_arg(target, 16)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    session.write(target, 0, &[7; 16]).unwrap();
    assert_eq!(
        coverage_of(&mut session).work.submissions,
        1,
        "the write flushes the launch it names"
    );
    assert_eq!(session.read(target, 0, 16).unwrap(), vec![7; 16]);
    assert_eq!(
        coverage_of(&mut session).work.submissions,
        1,
        "the write left the queue drained"
    );
}

/// Releasing a buffer a queued launch names runs the launch first: it still
/// sees the bytes, and the release adds no second submission.
#[test]
fn releasing_a_buffer_a_queued_launch_names_runs_the_launch_first() {
    let engine = ClosureEngine::new().with_kernel("write_sink", |context| {
        let source = context.buffer(0)?.to_vec();
        context.write(1, 0, &source[..1])
    });
    let mut session = session_spanned_with_engine(256, Some(1), 1, Arc::new(engine));
    let module = module_with_entries(&mut session, &["write_sink"]);
    let source = session.alloc(16).unwrap();
    let sink = session.alloc(16).unwrap();
    session.write(source, 0, &[5; 16]).unwrap();
    session
        .launch(
            module,
            "write_sink",
            &[buffer_arg(source, 16), buffer_arg(sink, 16)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    session.release(source).unwrap();
    assert_eq!(
        coverage_of(&mut session).work.submissions,
        1,
        "the release flushes the launch it names"
    );
    assert_eq!(session.read(sink, 0, 1).unwrap(), vec![5]);
    assert_eq!(coverage_of(&mut session).work.submissions, 1);
}

#[test]
fn cpu_budget_pressure_evicts_parked_buffers_through_real_frees() {
    let mut session = session(64, None);
    let parked = session.alloc(16).unwrap();
    session.release(parked).unwrap();
    // The parked 16 bytes still hold the budget: a 64-byte allocation evicts
    // the parked buffer for real first.
    let buffer = session.alloc(64).unwrap();
    let stats = session.stats();
    assert_eq!(stats.buffer_alloc_count, 2);
    assert_eq!(stats.buffer_release_count, 1, "the eviction is a real free");
    assert_eq!(stats.buffer_pool_buffers, 0);
    assert_eq!(stats.allocated_bytes, 64);
    session.release(buffer).unwrap();
    // An allocation that cannot fit even with an empty pool still fails
    // closed, recoverably.
    let error = session.alloc(128).unwrap_err();
    assert_eq!(error.code, "E_DEVICE_OUT_OF_MEMORY");
}

/// The coverage block of a session's stats (every CPU runtime reports one).
fn coverage_of(session: &mut DeviceSession) -> radix_device_core::runtime::CpuPartitionStats {
    session
        .stats()
        .cpu_partitions
        .expect("the CPU runtime reports its partition coverage")
}

/// The CPU-specific counters keep dispatcher calls, encoded stages, chunks,
/// evaluator calls, idle work, and queue submissions distinct. Injected phase
/// observations pin attribution without relying on elapsed-time thresholds.
#[test]
fn cpu_work_stats_separate_logical_stages_chunks_evaluation_and_submissions() {
    let engine = ClosureEngine::new()
        .with_kernel("measured", |context| {
            context.record_cpu_binding_decode(11);
            context.record_cpu_workspace_setup(13);
            context.record_cpu_evaluation(2, 17);
            context.record_cpu_write_encode(19);
            Ok(())
        })
        .with_kernel("noop", |context| {
            context.record_cpu_idle();
            Ok(())
        })
        .with_kernel("empty", |context| {
            assert!(context.workgroups().is_empty());
            context.record_cpu_idle();
            Ok(())
        });
    let mut session = session_spanned_with_engine(1 << 20, Some(2), 1, Arc::new(engine));
    let module = module_with_entries(&mut session, &["measured", "noop", "empty"]);
    session.record_cpu_logical_call();
    session
        .launch(
            module,
            "measured",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .expect("encode measured stage");
    session
        .launch(
            module,
            "noop",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .expect("encode no-op stage");
    session
        .launch(
            module,
            "empty",
            &[],
            LaunchGeometry::new([0, 1, 1], [1, 1, 1]),
        )
        .expect("encode empty-grid stage");
    session.sync().expect("one queue submission");

    let work = coverage_of(&mut session).work;
    assert_eq!(work.logical_calls, 1);
    assert_eq!(work.stage_launches, 3);
    assert_eq!(work.planned_chunks, 3);
    assert_eq!(work.started_chunks, 3);
    assert_eq!(work.completed_chunks, 3);
    assert_eq!(work.observed_chunks, 3);
    assert_eq!(work.unobserved_chunks, 0);
    assert_eq!(work.evaluator_invocations, 2);
    assert_eq!(work.idle_chunks, 2);
    assert_eq!(work.submissions, 1);
    assert_eq!(work.binding_decode_ns, Some(11));
    assert_eq!(work.workspace_setup_ns, Some(13));
    assert_eq!(work.evaluation_ns, Some(17));
    assert_eq!(work.write_encode_ns, Some(19));
    let runtime = session.stats();
    assert_eq!(runtime.cpu_launch_count, work.stage_launches);
    assert_eq!(runtime.gpu_launch_count, 0, "CPU work is not GPU launches");
    assert_eq!(
        runtime.launch_count,
        runtime.cpu_launch_count + runtime.gpu_launch_count
    );
    assert_eq!(runtime.gpu_busy_ns, 0, "CPU work is not GPU time");
    assert_eq!(runtime.gpu_timer_available, None);
    assert_eq!(runtime.timed_launch_count, 0);
    assert!(runtime.gpu_steps.is_empty());
}

#[test]
fn coverage_stats_entry_evaluation_sums_multichunk_launches() {
    let engine = ClosureEngine::new()
        .with_kernel("measured", |context| {
            context.record_cpu_evaluation(1, 17);
            Ok(())
        })
        .with_kernel("other", |context| {
            context.record_cpu_evaluation(1, 23);
            Ok(())
        });
    let mut session = session_spanned_with_engine(1 << 20, Some(3), 1, Arc::new(engine));
    let module = module_with_entries(&mut session, &["measured", "other"]);
    for entry in ["measured", "other", "measured"] {
        session
            .launch(
                module,
                entry,
                &[],
                LaunchGeometry::new([100, 1, 1], [1, 1, 1]),
            )
            .unwrap();
    }
    session.sync().unwrap();
    let coverage = coverage_of(&mut session);
    assert!(coverage.work.started_chunks > 3);
    assert_eq!(coverage.entries.len(), 2);
    let total: u64 = coverage
        .entries
        .iter()
        .map(|row| row.evaluation_ns.expect("entry timing"))
        .sum();
    assert_eq!(Some(total), coverage.work.evaluation_ns);
    assert!(
        coverage
            .entries
            .iter()
            .all(|row| row.evaluation_ns.unwrap() > 0)
    );
}

/// One completed launch over uneven partition ranges: the per-partition
/// scheduled ranges are disjoint, in partition order, and their union is
/// exactly the workgroup range; completed equals scheduled everywhere, and
/// the per-entry totals agree.
#[test]
fn coverage_stats_report_disjoint_complete_partition_ranges_for_uneven_division() {
    // 100 workgroups over 3 partitions of 4 workers: 34/33/33 workgroups.
    let mut session = session_spanned(1 << 20, Some(4), 3);
    let module = module(&mut session);
    let out = session.alloc(24 * 32).expect("out");
    session
        .launch(
            module,
            "record_place",
            &[buffer_arg(out, 24 * 32)],
            LaunchGeometry::new([10, 5, 2], [1, 1, 1]),
        )
        .expect("launch");
    session.sync().expect("the launch runs");
    let coverage = coverage_of(&mut session);
    assert_eq!(coverage.partitions, 3);
    assert_eq!(coverage.workers, 4, "the one shared pool's worker total");
    assert_eq!(coverage.memory_model.as_str(), "shared-store");
    assert_eq!(coverage.logged_launches, 1);
    assert_eq!(coverage.unlogged_launches, 0);
    assert_eq!(coverage.launches.len(), 1);
    let launch = &coverage.launches[0];
    assert_eq!(launch.launch, 1);
    assert_eq!(launch.entry, "record_place");
    assert_eq!(launch.workgroups, 100);
    assert!(launch.complete, "every chunk ran and committed");
    assert!(!launch.faulted);
    let rows = &launch.partitions;
    assert_eq!(
        rows.iter().map(|row| row.partition).collect::<Vec<_>>(),
        vec![0, 1, 2],
        "partition identities in partition order"
    );
    assert_eq!(rows[0].scheduled, 0..34);
    assert_eq!(rows[1].scheduled, 34..67);
    assert_eq!(rows[2].scheduled, 67..100);
    for row in rows {
        assert_eq!(row.completed, row.scheduled, "completed equals scheduled");
    }
    let entry = coverage
        .entries
        .iter()
        .find(|entry| entry.entry == "record_place")
        .expect("per-entry totals");
    assert_eq!(entry.launches, 1);
    assert_eq!(entry.logged_launches, 1);
    assert_eq!(entry.scheduled_workgroups, 100);
    assert_eq!(entry.completed_workgroups, 100);
    assert_eq!(entry.complete_launches, 1);
    assert_eq!(entry.faulted_launches, 0);
}

/// More partitions than workgroups: the partitions that own no workgroup
/// get no coverage row, the rest stay disjoint and complete, and an empty
/// grid records one empty row on the first partition.
#[test]
fn coverage_stats_skip_idle_partitions_when_partitions_outnumber_workgroups() {
    let mut session = session_spanned(1 << 20, Some(6), 6);
    let module = module(&mut session);
    let out = session.alloc(6 * 32).expect("out");
    for grid in [2u32, 0] {
        session
            .launch(
                module,
                "record_place",
                &[buffer_arg(out, 6 * 32)],
                LaunchGeometry::new([grid, 1, 1], [1, 1, 1]),
            )
            .expect("launch");
    }
    session.sync().expect("both launches run");
    let coverage = coverage_of(&mut session);
    assert_eq!(coverage.partitions, 6);
    assert_eq!(coverage.launches.len(), 2);
    let small = &coverage.launches[0];
    assert_eq!(small.workgroups, 2);
    assert!(small.complete);
    assert_eq!(
        small
            .partitions
            .iter()
            .map(|row| (row.partition, row.scheduled.clone(), row.completed.clone()))
            .collect::<Vec<_>>(),
        vec![(0, 0..1, 0..1), (1, 1..2, 1..2)],
        "partitions 2..=5 own no workgroup and get no row"
    );
    let empty = &coverage.launches[1];
    assert_eq!(empty.workgroups, 0);
    assert!(empty.complete);
    assert_eq!(empty.partitions.len(), 1);
    assert_eq!(empty.partitions[0].partition, 0);
    assert_eq!(empty.partitions[0].scheduled, 0..0);
    assert_eq!(empty.partitions[0].completed, 0..0);
}

/// A faulted launch cannot certify its scheduled ranges as completed: the
/// record keeps the plan's ranges but certifies nothing, and the per-entry
/// totals keep the good launch apart from the faulted one.
#[test]
fn coverage_stats_of_a_faulted_launch_certify_nothing_of_its_plan() {
    let mut session = session(1 << 20, Some(4));
    let module = module(&mut session);
    let out = session.alloc(16).expect("out");
    let launch = |session: &mut DeviceSession, flag: u8| {
        session
            .launch(
                module,
                "flaky",
                &[buffer_arg(out, 16), Arg::Bytes(&[flag])],
                LaunchGeometry::new([8, 1, 1], [1, 1, 1]),
            )
            .expect("launch encodes")
    };
    launch(&mut session, 0);
    session.sync().expect("the good launch runs");
    launch(&mut session, 1);
    session.sync().expect_err("the faulting launch fails");
    let coverage = coverage_of(&mut session);
    assert_eq!(coverage.launches.len(), 2);
    let good = &coverage.launches[0];
    assert!(good.complete);
    assert_eq!(good.partitions[0].completed, 0..8);
    let faulted = &coverage.launches[1];
    assert!(faulted.faulted);
    assert!(!faulted.complete, "unfinished work is not certified");
    assert_eq!(faulted.partitions.len(), 1);
    assert_eq!(faulted.partitions[0].partition, 0);
    assert_eq!(
        faulted.partitions[0].scheduled,
        0..8,
        "the plan is reported"
    );
    assert_eq!(
        faulted.partitions[0].completed,
        0..0,
        "a refused launch leaves buffers unchanged, so no range is certified"
    );
    assert_ne!(
        faulted.partitions[0].completed, faulted.partitions[0].scheduled,
        "scheduled and completed stay distinct"
    );
    let entry = coverage
        .entries
        .iter()
        .find(|entry| entry.entry == "flaky")
        .expect("per-entry totals");
    assert_eq!(entry.launches, 2);
    assert_eq!(entry.scheduled_workgroups, 16);
    assert_eq!(entry.completed_workgroups, 8);
    assert_eq!(entry.complete_launches, 1);
    assert_eq!(entry.faulted_launches, 1);
    assert_eq!(
        entry.evaluation_ns,
        Some(coverage.work.evaluation_ns.unwrap_or(0))
    );
    assert_eq!(coverage.work.stage_launches, 2);
    assert_eq!(coverage.work.planned_chunks, 16);
    assert_eq!(coverage.work.started_chunks, 16);
    assert_eq!(coverage.work.completed_chunks, 16);
    assert_eq!(coverage.work.observed_chunks, 16);
    assert_eq!(coverage.work.unobserved_chunks, 0);
}

/// A launch stopped at a recoverable site is not faulted, but the chunks
/// from the stop onwards are not certified: completed is a strict prefix of
/// scheduled, so the metadata cannot certify unfinished work as completed.
#[test]
fn coverage_stats_of_a_stopped_launch_certify_only_the_committed_prefix() {
    // 16 workgroups, 1 worker: 4 chunks of 4; the chunk covering workgroup 5
    // (chunk 1, range 4..8) stops, so only chunk 0's range is certified.
    let mut session = session(1 << 20, Some(1));
    let module = module(&mut session);
    let out = session.alloc(16).expect("out");
    session
        .launch(
            module,
            "stop_at_five",
            &[buffer_arg(out, 16)],
            LaunchGeometry::new([16, 1, 1], [1, 1, 1]),
        )
        .expect("launch");
    session.sync().expect("a recoverable stop is not a fault");
    let coverage = coverage_of(&mut session);
    let launch = &coverage.launches[0];
    assert!(!launch.faulted);
    assert!(!launch.complete);
    assert_eq!(launch.partitions.len(), 1);
    assert_eq!(launch.partitions[0].scheduled, 0..16);
    assert_eq!(
        launch.partitions[0].completed,
        0..4,
        "only the chunk before the stop is certified"
    );
    assert_eq!(coverage.work.stage_launches, 1);
    assert_eq!(coverage.work.planned_chunks, 4);
    assert_eq!(coverage.work.started_chunks, 4);
    assert_eq!(coverage.work.completed_chunks, 4);
    assert_eq!(coverage.work.observed_chunks, 4);
    assert_eq!(coverage.work.unobserved_chunks, 0);
}

/// The per-launch log is bounded: launches past the bound stay in the
/// per-entry totals only, and the bound itself is reported.
#[test]
fn coverage_launch_log_is_bounded_and_reports_its_bound() {
    let mut session = session(1 << 20, Some(2));
    let module = module(&mut session);
    let out = session.alloc(8 * 16).expect("out");
    let total = 66u32;
    for _ in 0..total {
        session
            .launch(
                module,
                "record_range",
                &[buffer_arg(out, 8 * 16)],
                LaunchGeometry::new([8, 1, 1], [1, 1, 1]),
            )
            .expect("launch");
    }
    session.sync().expect("the launches run");
    let coverage = coverage_of(&mut session);
    assert_eq!(coverage.launch_log_bound, 64);
    assert_eq!(coverage.logged_launches, 64);
    assert_eq!(coverage.unlogged_launches, u64::from(total) - 64);
    assert_eq!(coverage.launches.len(), 64);
    assert!(coverage.launches.iter().all(|launch| launch.complete));
    let entry = coverage
        .entries
        .iter()
        .find(|entry| entry.entry == "record_range")
        .expect("per-entry totals");
    assert_eq!(entry.launches, u64::from(total));
    assert_eq!(entry.logged_launches, 64);
    assert_eq!(entry.scheduled_workgroups, 8 * u64::from(total));
    assert_eq!(entry.completed_workgroups, 8 * u64::from(total));
}

#[test]
fn launch_geometry_rejects_workgroup_and_lane_count_overflow() {
    assert_eq!(
        CpuRuntime::checked_workgroups(LaunchGeometry::new([u32::MAX, 1, 1], [2, 1, 1])),
        Some(u64::from(u32::MAX))
    );
    assert_eq!(
        CpuRuntime::checked_workgroups(LaunchGeometry::new([u32::MAX, u32::MAX, 2], [1, 1, 1])),
        None
    );
    assert_eq!(
        CpuRuntime::checked_workgroups(LaunchGeometry::new(
            [u32::MAX, u32::MAX, 1],
            [u32::MAX, 1, 1]
        )),
        None
    );
}

#[test]
fn clear_range_zeroes_its_range_leaves_neighbours_and_moves_no_host_bytes() {
    let mut session = session(64, Some(2));
    let buffer = session.alloc(16).expect("buffer");
    session
        .write(buffer.clone(), 0, &[1, 2, 3, 4, 5, 6, 7, 8])
        .expect("write");
    session.clear_range(buffer.clone(), 2, 4).expect("clear");
    assert_eq!(
        session.read(buffer.clone(), 0, 8).expect("read"),
        vec![1, 2, 0, 0, 0, 0, 7, 8]
    );
    assert_eq!(
        session.stats().host_to_device_bytes,
        0,
        "a clear moves no host bytes"
    );
    let error = session
        .clear_range(buffer.clone(), 12, 8)
        .expect_err("out of range");
    assert_eq!(error.code, "E_INVALID_ARGS");
    assert_eq!(session.stats().host_to_device_bytes, 0);
}

#[test]
fn clear_range_after_an_encoded_launch_runs_the_queue_and_reads_back_zero() {
    let mut session = session(1 << 20, Some(2));
    let module = module(&mut session);
    let buffer = session.alloc(16).expect("buffer");
    session.write(buffer.clone(), 0, &[9; 16]).expect("write");
    session
        .launch(
            module,
            "write_own_view",
            &[buffer_arg(buffer.clone(), 16)],
            LaunchGeometry::new([2, 1, 1], [1, 1, 1]),
        )
        .expect("launch encodes");
    session.clear_range(buffer.clone(), 0, 16).expect("clear");
    assert_eq!(
        session.read(buffer.clone(), 0, 16).expect("read"),
        vec![0; 16]
    );
}

#[test]
fn empty_contraction_identity_clears_only_output_without_launch() {
    let mut session = session(1 << 20, Some(2));
    let buffer = session.alloc(64).expect("buffer");
    session.write(buffer.clone(), 0, &[9; 64]).expect("write");
    let before = session.stats().cpu_launch_count;
    session
        .clear_range(buffer.clone(), 16, 32)
        .expect("clear output");
    let bytes = session.read(buffer, 0, 64).expect("read");
    assert_eq!(&bytes[..16], &[9; 16]);
    assert_eq!(&bytes[16..48], &[0; 32]);
    assert_eq!(&bytes[48..], &[9; 16]);
    assert_eq!(session.stats().cpu_launch_count, before);
}

#[test]
fn buffer_len_reports_the_bound_view_and_rejects_non_buffers() {
    let engine = ClosureEngine::new().with_kernel("view_length", |context| {
        assert_eq!(context.buffer_len(0)?, 4);
        assert_eq!(context.buffer_len(1)?, 0);
        assert_eq!(
            context.buffer_len(2).unwrap_err(),
            "argument 2 is not a buffer binding"
        );
        assert_eq!(
            context.buffer_len(3).unwrap_err(),
            "argument 3 is not a buffer binding"
        );
        Ok(())
    });
    let mut session = session_spanned_with_engine(256, Some(1), 1, Arc::new(engine));
    let module = module_with_entries(&mut session, &["view_length"]);
    let backing = session.alloc(32).unwrap();
    session
        .launch(
            module,
            "view_length",
            &[
                Arg::Buffer {
                    id: backing.id(),
                    offset_bytes: 16,
                    span_bytes: 4,
                },
                buffer_arg(backing, 0),
                Arg::Bytes(&[42]),
            ],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    session.sync().unwrap();
}

#[test]
fn closure_engine_declares_no_direct_write_slots_by_default() {
    let engine = ClosureEngine::new().with_kernel("entry", |_| Ok(()));
    let source = ModuleSource::new(b"closure engine".as_slice(), vec!["entry".to_owned()]);
    assert!(engine.direct_write_slots(&source, "entry").is_empty());
    assert!(engine.direct_write_slots(&source, "missing").is_empty());
    let engine = engine.with_direct_slots("entry", vec![0, 2]);
    assert_eq!(engine.direct_write_slots(&source, "entry"), vec![0, 2]);
    assert!(engine.direct_write_slots(&source, "missing").is_empty());
}

/// The direct-write harness: one kernel whose every workgroup writes its own
/// index byte into argument 0 — through the lent live buffer when the
/// launch grants one and through a pending write when not; `lent` records
/// whether a grant happened. A second buffer binding (a later slot lend
/// refused) takes the same index byte through a pending write.
/// `direct_slots` declares the proven slots; `granular` makes the entry
/// lane-granular so a priced launch is cut below its workgroups.
struct DirectWriteEngine {
    lent: Arc<AtomicBool>,
    direct_slots: Vec<usize>,
    granular: bool,
}

impl KernelEngine for DirectWriteEngine {
    fn resolve(&self, _source: &ModuleSource, _entry: &str) -> Option<crate::Kernel> {
        let lent = Arc::clone(&self.lent);
        Some(Arc::new(
            move |context: &mut crate::LaunchContext| -> crate::KernelResult {
                for workgroup in context.workgroups() {
                    let at = usize::try_from(workgroup).map_err(|e| e.to_string())?;
                    let value = u8::try_from(workgroup).map_err(|e| e.to_string())?;
                    // SAFETY: a granted target is the launch's exclusive
                    // live buffer, lent only for a slot whose writes are
                    // proven disjoint across chunks; `at` is inside the
                    // view this chunk owns.
                    if let Some((base, len)) = unsafe { context.direct_target(0) } {
                        lent.store(true, Ordering::Relaxed);
                        assert!(at < len, "the write stays inside the lent view");
                        // SAFETY: `at` is inside the lent view.
                        unsafe { base.add(at).write(value) };
                    } else {
                        context.write(0, at, &[value])?;
                    }
                    // A second buffer write target keeps its snapshot
                    // binding when lend refused its slot (a subview, an
                    // aliased buffer): its writes record as pending and
                    // must land beside a lent earlier slot. Absent or lent,
                    // `buffer_len` errors and nothing fires.
                    if context.buffer_len(1).is_ok() {
                        context.write(1, at, &[value])?;
                    }
                }
                Ok(())
            },
        ))
    }

    fn direct_write_slots(&self, _source: &ModuleSource, _entry: &str) -> Vec<usize> {
        self.direct_slots.clone()
    }

    fn lane_granular(&self, _source: &ModuleSource, _entry: &str) -> bool {
        self.granular
    }
}

const DIRECT_GRID: usize = 8;

fn direct_write_session(
    workers: u32,
    granular: bool,
    direct_slots: Vec<usize>,
    lent: Arc<AtomicBool>,
) -> DeviceSession {
    let mut runtime = CpuRuntime::new(
        Arc::new(DirectWriteEngine {
            lent,
            direct_slots,
            granular,
        }),
        NonZeroUsize::new(usize::try_from(workers).expect("workers")).expect("workers"),
    );
    if granular {
        // A priced lane and no chunk floor: the launch is cut below its
        // workgroups, into the priced budget bounded by the lane count.
        runtime = runtime
            .with_lane_split(LaneSplitPolicy { min_chunk_ns: 0 })
            .with_test_lane_cost("write_stripe", 50_000, 0);
    }
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(runtime));
    let opened = registry
        .open_partitioned(
            DeviceSelection::Class(DeviceClass::Cpu),
            BudgetRequest::Declared(1 << 20),
            NonZeroU32::new(workers),
            NonZeroU32::MIN,
        )
        .expect("cpu partition admits");
    DeviceSession::from_opened(opened).expect("session over the opened device")
}

fn run_write_stripe(
    workers: u32,
    granular: bool,
    direct_slots: Vec<usize>,
    lent: Arc<AtomicBool>,
) -> Vec<u8> {
    let mut session = direct_write_session(workers, granular, direct_slots, Arc::clone(&lent));
    let module = session
        .compile(&ModuleSource::new(
            b"direct write".as_slice(),
            vec!["write_stripe".to_owned()],
        ))
        .expect("module compiles");
    let backing = session.alloc(DIRECT_GRID as u64).expect("backing");
    session.write(backing, 0, &[9; DIRECT_GRID]).expect("seed");
    session
        .launch(
            module,
            "write_stripe",
            &[buffer_arg(backing, DIRECT_GRID as u64)],
            LaunchGeometry::new([DIRECT_GRID as u32, 1, 1], [1, 1, 1]),
        )
        .expect("launch");
    session.sync().expect("the launch runs");
    let bytes = session.read(backing, 0, DIRECT_GRID as u64).expect("read");
    // The lent buffer is back in the store: a host write after the launch
    // reaches it.
    session
        .write(backing, 0, &[1; DIRECT_GRID])
        .expect("host write after the launch");
    bytes
}

/// A proven-disjoint slot is lent the live buffer, and the result is byte
/// identical to the scratch path's, at any worker count; the buffer is back
/// in the store afterwards.
#[test]
fn a_proven_disjoint_slot_is_lent_the_live_buffer_and_matches_the_scratch_result_at_any_worker_count()
 {
    let expected: Vec<u8> = (0..DIRECT_GRID as u8).collect();
    let scratch_lent = Arc::new(AtomicBool::new(false));
    let scratch = run_write_stripe(1, false, Vec::new(), Arc::clone(&scratch_lent));
    assert_eq!(scratch, expected, "the scratch path is the oracle");
    assert!(
        !scratch_lent.load(Ordering::Relaxed),
        "no slots declared: nothing was lent"
    );
    for workers in [1, 4, 8] {
        let lent = Arc::new(AtomicBool::new(false));
        let bytes = run_write_stripe(workers, false, vec![0], Arc::clone(&lent));
        assert_eq!(bytes, expected, "{workers} workers");
        assert!(
            lent.load(Ordering::Relaxed),
            "the live buffer was lent at {workers} workers"
        );
    }
}

/// The same buffer bound twice is never lent: the launch keeps the scratch
/// path and still writes the right bytes through pending writes.
#[test]
fn an_aliased_binding_keeps_the_scratch_path_and_the_right_bytes() {
    let lent = Arc::new(AtomicBool::new(false));
    let mut session = direct_write_session(4, false, vec![0], Arc::clone(&lent));
    let module = session
        .compile(&ModuleSource::new(
            b"direct write".as_slice(),
            vec!["write_stripe".to_owned()],
        ))
        .expect("module compiles");
    let backing = session.alloc(DIRECT_GRID as u64).expect("backing");
    session.write(backing, 0, &[9; DIRECT_GRID]).expect("seed");
    session
        .launch(
            module,
            "write_stripe",
            &[
                buffer_arg(backing, DIRECT_GRID as u64),
                buffer_arg(backing, DIRECT_GRID as u64),
            ],
            LaunchGeometry::new([DIRECT_GRID as u32, 1, 1], [1, 1, 1]),
        )
        .expect("launch");
    session.sync().expect("the launch runs");
    let expected: Vec<u8> = (0..DIRECT_GRID as u8).collect();
    assert_eq!(
        session.read(backing, 0, DIRECT_GRID as u64).expect("read"),
        expected,
        "the scratch path still produces the kernel's bytes"
    );
    assert!(
        !lent.load(Ordering::Relaxed),
        "an aliased buffer is never lent"
    );
}

/// A later declared direct slot that lend refuses keeps its snapshot
/// binding: its pending writes land beside an earlier slot's lent live
/// stores, at any worker count. Refusal reasons: a view that does not
/// cover its whole buffer, and a buffer the launch binds twice.
#[test]
fn a_refused_later_slot_publishes_beside_a_lent_earlier_slot() {
    let stripe: Vec<u8> = (0..DIRECT_GRID as u8).collect();
    for (aliased, reason) in [(false, "partial view"), (true, "aliased")] {
        for workers in [1, 4] {
            let lent = Arc::new(AtomicBool::new(false));
            let mut session = direct_write_session(workers, false, vec![0, 1], Arc::clone(&lent));
            let module = session
                .compile(&ModuleSource::new(
                    b"direct write".as_slice(),
                    vec!["write_stripe".to_owned()],
                ))
                .expect("module compiles");
            // Slot 0 covers its whole allocation, so lend grants it. Slot 1
            // is refused: with `aliased` its whole 32 B buffer is bound a
            // second time; otherwise it is an 8 B view at aligned offset
            // 16 of that buffer, which never covers it, so lend refuses it.
            let direct = session.alloc(DIRECT_GRID as u64).expect("direct backing");
            session
                .write(direct, 0, &[9; DIRECT_GRID])
                .expect("seed direct");
            let snapshot = session
                .alloc((DIRECT_GRID as u64) * 4)
                .expect("snapshot backing");
            session
                .write(snapshot, 0, &[9; DIRECT_GRID * 4])
                .expect("seed snapshot");
            let slot_view = if aliased {
                Arg::Buffer {
                    id: snapshot.id(),
                    offset_bytes: 0,
                    span_bytes: (DIRECT_GRID as u64) * 4,
                }
            } else {
                Arg::Buffer {
                    id: snapshot.id(),
                    offset_bytes: (DIRECT_GRID as u64) * 2,
                    span_bytes: DIRECT_GRID as u64,
                }
            };
            let mut args = vec![buffer_arg(direct, DIRECT_GRID as u64), slot_view];
            if aliased {
                args.push(Arg::Buffer {
                    id: snapshot.id(),
                    offset_bytes: 0,
                    span_bytes: (DIRECT_GRID as u64) * 4,
                });
            }
            session
                .launch(
                    module,
                    "write_stripe",
                    &args,
                    LaunchGeometry::new([DIRECT_GRID as u32, 1, 1], [1, 1, 1]),
                )
                .expect("launch");
            session.sync().expect("the mixed launch runs");
            assert!(
                lent.load(Ordering::Relaxed),
                "{reason}: the earlier slot was lent at {workers} workers"
            );
            assert_eq!(
                session.read(direct, 0, DIRECT_GRID as u64).expect("read"),
                stripe,
                "{reason}: the lent slot stored live at {workers} workers"
            );
            let mut expected = vec![9_u8; DIRECT_GRID * 4];
            let view = if aliased {
                0..DIRECT_GRID
            } else {
                DIRECT_GRID * 2..DIRECT_GRID * 3
            };
            expected[view].copy_from_slice(&stripe);
            assert_eq!(
                session
                    .read(snapshot, 0, (DIRECT_GRID as u64) * 4)
                    .expect("read"),
                expected,
                "{reason}: the refused later slot's snapshot writes landed at {workers} workers"
            );
        }
    }
}

/// A lane-granular priced launch is cut below its workgroups and every cut
/// chunk still runs on the lent live buffer, byte-identically, with its
/// coverage complete.
#[test]
fn a_proven_slot_survives_lane_cuts_with_complete_coverage() {
    let lent = Arc::new(AtomicBool::new(false));
    let mut session = direct_write_session(4, true, vec![0], Arc::clone(&lent));
    let module = session
        .compile(&ModuleSource::new(
            b"direct write".as_slice(),
            vec!["write_stripe".to_owned()],
        ))
        .expect("module compiles");
    let backing = session.alloc(DIRECT_GRID as u64).expect("backing");
    session.write(backing, 0, &[9; DIRECT_GRID]).expect("seed");
    session
        .launch(
            module,
            "write_stripe",
            &[buffer_arg(backing, DIRECT_GRID as u64)],
            LaunchGeometry::new([DIRECT_GRID as u32, 1, 1], [1, 1, 1]),
        )
        .expect("launch");
    session.sync().expect("the priced launch runs");
    let expected: Vec<u8> = (0..DIRECT_GRID as u8).collect();
    assert_eq!(
        session.read(backing, 0, DIRECT_GRID as u64).expect("read"),
        expected,
        "the lent path agrees with the workgroup chunks"
    );
    assert!(
        lent.load(Ordering::Relaxed),
        "the live buffer was lent across the lane cut"
    );
    let coverage = coverage_of(&mut session);
    assert_eq!(
        coverage.work.planned_chunks, DIRECT_GRID as u64,
        "the priced budget cut one chunk per lane (more than the 4 workgroup chunks)"
    );
    let launch = coverage
        .launches
        .first()
        .expect("the priced launch is logged");
    assert!(
        launch.complete && !launch.faulted,
        "coverage stays complete"
    );
}

#[test]
fn session_trace_observes_real_cpu_dispatch_and_readback() {
    let mut session = session(1 << 20, Some(1));
    let module = module(&mut session);
    let size = (ELEMENTS * 4) as u64;
    let input = session.alloc(size).unwrap();
    let intermediate = session.alloc(size).unwrap();
    let output = session.alloc(size).unwrap();
    let ones: Vec<u8> = (0..ELEMENTS).flat_map(|_| 1_f32.to_le_bytes()).collect();
    session.write(input, 0, &ones).unwrap();
    session.set_trace(true);
    let geometry = LaunchGeometry::new([(ELEMENTS / PER_WORKGROUP) as u32, 1, 1], [1, 1, 1]);
    session
        .launch(
            module,
            "square",
            &[buffer_arg(input, size), buffer_arg(intermediate, size)],
            geometry,
        )
        .unwrap();
    session
        .launch(
            module,
            "square",
            &[buffer_arg(intermediate, size), buffer_arg(output, size)],
            geometry,
        )
        .unwrap();
    let bytes = session.read(output, 0, size).unwrap();
    assert_eq!(bytes.len(), size as usize);
    assert!(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .all(|word| f32::from_le_bytes(*word) == 2.75)
    );
    session
        .launch(
            module,
            "square",
            &[buffer_arg(input, size), buffer_arg(intermediate, size)],
            geometry,
        )
        .unwrap();
    session.sync().unwrap();
    let events = session.take_trace();
    assert_eq!(
        events
            .iter()
            .map(|event| event.operation)
            .collect::<Vec<_>>(),
        ["launch", "launch", "read", "launch", "sync"]
    );
    assert!(
        events[0]
            .detail
            .contains(&format!("buffers=[{}, {}]", input.id(), intermediate.id()))
    );
    assert!(events[1].detail.contains(&format!(
        "buffers=[{}, {}]",
        intermediate.id(),
        output.id()
    )));
    assert!(
        events[2]
            .detail
            .contains(&format!("buffer={}", output.id()))
    );
    assert_eq!(events[0].waits, 0);
    assert_eq!(events[1].waits, 0);
    assert_eq!(events[2].waits, 1);
    assert_eq!(events[4].waits, 1);
}

#[test]
fn stream_events_order_and_refuse_unknown_or_released_waits() {
    use radix_device_core::runtime::StreamEvent;
    let mut runtime = CpuRuntime::new(
        Arc::new(ClosureEngine::new()),
        thread::available_parallelism().unwrap_or(NonZeroUsize::MIN),
    );
    // Recorded events are distinct markers and wait on the FIFO stream.
    let first = runtime.record_event().expect("record");
    let second = runtime.record_event().expect("record");
    assert_ne!(first, second, "event ids are distinct");
    runtime
        .wait_event(first)
        .expect("wait on the recorded event");
    runtime
        .wait_event(second)
        .expect("wait on the recorded event");
    // A released event's handle is no longer live, and neither is an
    // id this runtime never recorded.
    runtime.release_event(second);
    runtime
        .wait_event(second)
        .expect_err("a released event is refused");
    runtime
        .wait_event(StreamEvent(u64::MAX))
        .expect_err("an unknown event is refused");
}
