//! Fault arena, site table, launch queue and delivery,
//! against a fake driver that writes fault words the way a lane's atomic min
//! would. Driven through the dispatcher's `dispatch` / `flush` directly.

use super::fault::FAULT_ARENA_BYTES;
use super::*;
use radix_device_core::backend::DeviceClass;
use radix_device_core::device_handle::DeviceHandle;
use radix_device_core::discovery::DeviceDiscoverySnapshot;
use radix_device_core::error::{E_DEVICE_KERNEL_FAULT, E_DEVICE_OUT_OF_MEMORY};
use radix_device_core::partition::{MemoryBudget, VirtualDevice};
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_core::runtime::{DeviceRuntime, LaunchId, MappedRegion, ModuleId, RuntimeStats};
use radix_device_metal::{FakeMetalDriver, MetalDeviceInfo, MetalRuntime};
use radix_kir_lower::device_plan_compiler::LibraryOperation;
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceResource,
    KernelLaunchPlan,
};
use radix_mir::MirType;
use radix_mir::abi::{MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize};
use radix_mir::layout::MirTensorStorageLayout;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// What the fake saw and what it should do, shared with the test.
#[derive(Default)]
struct Probe {
    /// Byte length of every `alloc`.
    alloc_sizes: Vec<u64>,
    handles: BTreeMap<u64, DeviceHandle>,
    /// Per launch (1-based ordinal order): argument count and the
    /// `(buffer id, offset)` of a trailing buffer argument.
    launches: Vec<(usize, Option<(u64, u64)>)>,
    /// Launch ordinal (1-based) to the `(slot, word)` pairs its lanes write
    /// into the trailing buffer argument.
    script: BTreeMap<usize, Vec<(u32, u32)>>,
    /// Emulated device word memory of the fault arena, `(buffer id, byte)`.
    words: BTreeMap<(u64, u64), u32>,
    /// Make the next `sync` fail with a recoverable kernel fault (it leaves the session open).
    fail_next_sync: bool,
    fail_sync_launch: Option<LaunchId>,
    /// Make the next `write` fail with a host error.
    fail_next_write: bool,
    /// Make the next `read` fail with a host error.
    fail_next_read: bool,
    /// Number of `write` calls, including the default `clear_range` route.
    writes: usize,
    reads: usize,
    prefix_probe: bool,
    fail_prefix_fault_read: bool,
    fail_prefix_replay_sync: bool,
    windows: Vec<[u32; 2]>,
    prefix_in_flight: bool,
}

struct FakeFaultDevice {
    inner: MetalRuntime<FakeMetalDriver>,
    probe: Arc<Mutex<Probe>>,
}

impl DeviceRuntime for FakeFaultDevice {
    fn class(&self) -> DeviceClass {
        self.inner.class()
    }
    fn discover(&mut self) -> radix_device_core::error::HostResult<DeviceDiscoverySnapshot> {
        self.inner.discover()
    }
    fn open_partition(
        &mut self,
        partition: &VirtualDevice,
    ) -> radix_device_core::error::HostResult<()> {
        self.inner.open_partition(partition)
    }
    fn compile(
        &mut self,
        source: &radix_device_core::runtime::ModuleSource,
    ) -> radix_device_core::error::HostResult<ModuleId> {
        self.inner.compile(source)
    }
    fn alloc(&mut self, len: u64) -> radix_device_core::error::HostResult<DeviceHandle> {
        let handle = self.inner.alloc(len)?;
        let mut probe = self.probe.lock().expect("probe");
        probe.alloc_sizes.push(len);
        probe.handles.insert(handle.id, handle.clone());
        Ok(handle)
    }
    fn wrap_mapped(
        &mut self,
        region: &MappedRegion,
    ) -> radix_device_core::error::HostResult<DeviceHandle> {
        self.inner.wrap_mapped(region)
    }
    fn write(
        &mut self,
        buffer: DeviceHandle,
        offset: u64,
        bytes: &[u8],
    ) -> radix_device_core::error::HostResult<()> {
        // A host write clears the emulated words it overwrites.
        let mut probe = self.probe.lock().expect("probe");
        probe.writes += 1;
        if probe.fail_next_write {
            probe.fail_next_write = false;
            return Err(radix_device_core::error::HostError::invalid_args(
                "injected arena zero-init write failure",
            ));
        }
        let id = buffer.id;
        probe
            .words
            .retain(|(b, at), _| *b != id || *at < offset || *at >= offset + bytes.len() as u64);
        drop(probe);
        self.inner.write(buffer, offset, bytes)
    }
    fn read(
        &mut self,
        buffer: DeviceHandle,
        offset: u64,
        len: u64,
    ) -> radix_device_core::error::HostResult<Vec<u8>> {
        let mut probe = self.probe.lock().expect("probe");
        probe.reads += 1;
        probe.prefix_in_flight = false;
        if std::mem::take(&mut probe.fail_next_read) {
            return Err(radix_device_core::error::HostError::invalid_args(
                "injected arena read failure",
            ));
        }
        drop(probe);
        self.inner.read(buffer, offset, len)
    }
    fn launch(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[radix_device_core::runtime::Arg<'_>],
        geometry: LaunchGeometry,
    ) -> radix_device_core::error::HostResult<LaunchId> {
        let id = self.inner.launch(module, entry, args, geometry)?;
        if self.probe.lock().expect("probe").prefix_probe {
            let Arg::Buffer {
                id: output,
                offset_bytes,
                ..
            } = &args[0]
            else {
                panic!("output")
            };
            let Arg::Bytes(window) = &args[1] else {
                panic!("window")
            };
            let first = u32::from_le_bytes(window[..4].try_into().unwrap());
            let end = u32::from_le_bytes(window[4..8].try_into().unwrap());
            if end != u32::MAX {
                assert_eq!(end, first + 1);
                assert_eq!(geometry.grid, [1, 1, 1]);
            }
            let Arg::Buffer {
                id: fault,
                offset_bytes: fault_offset,
                ..
            } = &args[2]
            else {
                panic!("fault")
            };
            let (output, fault) = {
                let mut probe = self.probe.lock().expect("probe");
                assert!(
                    !probe.prefix_in_flight,
                    "prefix launches must settle in order"
                );
                probe.prefix_in_flight = true;
                if end == u32::MAX && std::mem::take(&mut probe.fail_prefix_fault_read) {
                    probe.fail_next_read = true;
                }
                if end != u32::MAX && std::mem::take(&mut probe.fail_prefix_replay_sync) {
                    probe.fail_next_sync = true;
                }
                probe.windows.push([first, end]);
                (probe.handles[output].clone(), probe.handles[fault].clone())
            };
            let lanes = if end == u32::MAX { 64 } else { end };
            // The speculative launch runs in reverse to expose dependencies
            // that a parallel prefix replay would not preserve.
            let order: Vec<_> = if end == u32::MAX {
                (first..lanes).rev().collect()
            } else {
                (first..lanes).collect()
            };
            for lane in order {
                let value = if lane == 0 {
                    10u32
                } else {
                    let previous = self.inner.read(
                        output.clone(),
                        *offset_bytes + u64::from(lane - 1) * 4,
                        4,
                    )?;
                    u32::from_le_bytes(previous.try_into().unwrap()).wrapping_add(10)
                };
                self.inner.write(
                    output.clone(),
                    *offset_bytes + u64::from(lane) * 4,
                    &value.to_le_bytes(),
                )?;
                if lane == 37 {
                    self.inner
                        .write(fault.clone(), *fault_offset + 8, &38u64.to_le_bytes())?;
                }
            }
            return Ok(id);
        }
        let tail = match args.last() {
            Some(Arg::Buffer {
                id, offset_bytes, ..
            }) => Some((*id, *offset_bytes)),
            _ => None,
        };
        let (handle, writes) = {
            let mut probe = self.probe.lock().expect("probe");
            probe.launches.push((args.len(), tail));
            let ordinal = probe.launches.len();
            let writes = probe.script.get(&ordinal).cloned().unwrap_or_default();
            (
                tail.and_then(|(b, _)| probe.handles.get(&b).cloned()),
                writes,
            )
        };
        for (slot, word) in writes {
            let (Some(handle), Some((buffer, offset))) = (handle.clone(), tail) else {
                panic!("scripted fault word with no trailing buffer binding");
            };
            let at = offset + u64::from(slot) * 4;
            let mut probe = self.probe.lock().expect("probe");
            let slot_word = probe.words.entry((buffer, at)).or_insert(0);
            // atomic_fetch_min where 0 means "empty"
            *slot_word = if *slot_word == 0 {
                word
            } else {
                (*slot_word).min(word)
            };
            let value = *slot_word;
            drop(probe);
            self.inner.write(handle, at, &value.to_le_bytes())?;
        }
        Ok(id)
    }
    fn sync(&mut self) -> radix_device_core::error::HostResult<()> {
        let mut probe = self.probe.lock().expect("probe");
        probe.prefix_in_flight = false;
        let fail = std::mem::take(&mut probe.fail_next_sync);
        let launches = probe.fail_sync_launch.take().into_iter().collect();
        drop(probe);
        if fail {
            return Err(radix_device_core::error::HostError::device_kernel_fault(
                "injected sync failure",
                launches,
            )
            .with_arg("sync_failure", "injected"));
        }
        self.inner.sync()
    }
    fn release(&mut self, handle: DeviceHandle) -> radix_device_core::error::HostResult<()> {
        self.inner.release(handle)
    }
    fn stats(&self) -> RuntimeStats {
        self.inner.stats()
    }
}

fn device_info() -> MetalDeviceInfo {
    MetalDeviceInfo {
        name: "fake metal".into(),
        registry_id: 77,
        api_total_bytes: 96_000_000,
        max_threads_per_workgroup: 768,
        workgroup_shared_memory_min_bytes: 24_576,
        workgroup_shared_memory_max_bytes: 24_576,
        collective_width: 16,
        unified_memory: false,
        macos_major: 0,
        apple_gpu_family: 0,
    }
}

fn kernel_unit(function: MirFunctionId, entry: &str, types: &mut TypeTable) -> KernelUnit {
    use MirKernelResourceAccess::{Read, Write};
    use radix_kir_lower::kernel_plan::CollectionKernelPlan;
    let element_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let resource = |index: u32, access: MirKernelResourceAccess| DeviceResource {
        buffer: BufferIdentity {
            id: BufferId(index),
            name: format!("b{index}"),
            role: if access == Read {
                BufferRole::Input
            } else {
                BufferRole::Output
            },
            storage: MirTensorStorageLayout::DeviceHandle,
            lifetime: BufferLifetime::PerProgram,
        },
        version: BufferVersion {
            version: 1,
            element_ty,
            element_count: 4,
            shape: Some(vec![4]),
            reduced_projection: None,
        },
        binding: Binding {
            group: 0,
            binding: index,
        },
        access,
    };
    KernelUnit {
        function,
        entry: entry.to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::Elementwise,
        resources: vec![resource(0, Read), resource(1, Read), resource(2, Write)],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    }
}

const KA: MirFunctionId = MirFunctionId(1);

struct Rig {
    dispatcher: Rc<RefCell<SessionKernelDispatcher>>,
    probe: Arc<Mutex<Probe>>,
    /// The input tensors, shared by every launch so they upload once, and the
    /// outputs: a dropped host tensor would release its buffer (which commits).
    inputs: [Value; 2],
    outputs: RefCell<Vec<Value>>,
}

fn rig(sites_for_ka: Vec<FaultSite>, script: &[(usize, Vec<(u32, u32)>)]) -> Rig {
    rig_with_budget(sites_for_ka, script, 8 << 20)
}

fn rig_with_budget(
    sites_for_ka: Vec<FaultSite>,
    script: &[(usize, Vec<(u32, u32)>)],
    budget_bytes: u64,
) -> Rig {
    let probe = Arc::new(Mutex::new(Probe::default()));
    probe.lock().expect("probe").script = script.iter().cloned().collect();
    let runtime = FakeFaultDevice {
        inner: MetalRuntime::new(FakeMetalDriver::with_devices(vec![device_info()])),
        probe: Arc::clone(&probe),
    };
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(runtime));
    let session = DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(budget_bytes),
    )
    .expect("fake session");
    let mut types = TypeTable::new();
    let dispatcher = SessionKernelDispatcher::new(
        session,
        b"kernel void ka() {}".to_vec(),
        vec![kernel_unit(KA, "ka", &mut types)],
        &types,
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_fault_sites("ka", sites_for_ka);
    Rig {
        dispatcher,
        probe,
        inputs: [tensor(), tensor()],
        outputs: RefCell::new(Vec::new()),
    }
}

fn tensor() -> Value {
    let data = (0..4).map(|i| Value::Float(f64::from(i))).collect();
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, vec![4]).expect("tensor"),
    )))
}

fn launch(rig: &Rig, span: Span) {
    let mut args = rig.inputs.clone();
    let output = rig
        .dispatcher
        .borrow_mut()
        .dispatch(KA, &mut args, span)
        .expect("dispatch")
        .expect("fresh output");
    rig.outputs.borrow_mut().push(output);
}

fn fatal(text: &str) -> FaultSite {
    FaultSite {
        id: 0,
        kind: FaultKind::Fatal,
        text: text.to_owned(),
    }
}

/// A named structured fact of a delivered fault (`kernel`, `fault`, `lane`).
fn fault_arg<'a>(error: &'a RunnerError, name: &str) -> Option<&'a str> {
    error
        .args
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.as_str())
}

fn stats(rig: &Rig) -> RuntimeStats {
    rig.dispatcher.borrow().runtime_stats()
}

fn arena_allocs(rig: &Rig) -> usize {
    let probe = rig.probe.lock().expect("probe");
    probe
        .alloc_sizes
        .iter()
        .filter(|len| **len == FAULT_ARENA_BYTES)
        .count()
}

#[test]
fn fault_arena_adapts_to_sub_mib_budget() {
    let rig = rig_with_budget(
        vec![fatal("index out of range")],
        &[(1, vec![(0, 4)])],
        64 << 10,
    );
    launch(&rig, Span::new(17, 23));

    let error = rig
        .dispatcher
        .borrow_mut()
        .flush()
        .expect_err("fatal fault");
    assert_eq!(error.issue, E_DEVICE_KERNEL_FAULT);
    assert_eq!(fault_arg(&error, "kernel"), Some("ka"));
    assert_eq!(fault_arg(&error, "fault"), Some("index out of range"));
    assert_eq!(fault_arg(&error, "lane"), Some("3"));
    assert_eq!(error.span, Span::new(17, 23));

    let allocated = rig.probe.lock().expect("probe").alloc_sizes.clone();
    let arena_size = allocated.last().copied().expect("fault arena allocated");
    assert!(
        arena_size < FAULT_ARENA_BYTES,
        "arena was {arena_size} bytes"
    );
}

#[test]
fn fault_arena_reports_out_of_memory_when_one_record_cannot_fit() {
    let rig = rig_with_budget(vec![fatal("x")], &[], 48);
    let mut args = rig.inputs.clone();
    let error = rig
        .dispatcher
        .borrow_mut()
        .dispatch(KA, &mut args, Span::new(30, 34))
        .expect_err("budget cannot hold the fault record");

    assert_eq!(error.issue, E_DEVICE_OUT_OF_MEMORY);
    assert_eq!(fault_arg(&error, "code"), Some(E_DEVICE_OUT_OF_MEMORY));
    assert_eq!(fault_arg(&error, "requested_bytes"), Some("16"));
    assert_eq!(
        stats(&rig).gpu_launch_count,
        0,
        "launch was not silently issued"
    );
}

#[test]
fn fault_word_surfaces_at_the_next_sync_as_the_first_error() {
    let rig = rig(
        vec![fatal("index out of range")],
        &[(2, vec![(0, 6)])], // launch 2, lane 5
    );
    for at in [10, 20, 30] {
        launch(&rig, Span::new(at, at + 5));
    }
    assert_eq!(stats(&rig).command_submit_count, 0, "no sync before flush");
    let error = rig
        .dispatcher
        .borrow_mut()
        .flush()
        .expect_err("fault surfaces at the flush");
    assert_eq!(error.issue, E_DEVICE_KERNEL_FAULT);
    assert_eq!(fault_arg(&error, "kernel"), Some("ka"));
    assert_eq!(fault_arg(&error, "fault"), Some("index out of range"));
    assert_eq!(fault_arg(&error, "lane"), Some("5"));
    assert_eq!(error.span, Span::new(20, 25));
}

#[test]
fn fault_earlier_launch_wins_and_lower_lane_wins_within_a_launch() {
    // Launch 1 (lane 8) beats launch 3 (lane 1).
    let rig = rig(vec![fatal("x")], &[(1, vec![(0, 9)]), (3, vec![(0, 2)])]);
    for at in [10, 20, 30] {
        launch(&rig, Span::new(at, at + 1));
    }
    let error = rig.dispatcher.borrow_mut().flush().expect_err("fault");
    assert_eq!(fault_arg(&error, "lane"), Some("8"));
    assert_eq!(error.span, Span::new(10, 11), "launch 1's span");

    // Two lanes of one launch write one slot: the lower lane wins.
    let rig = self::rig(vec![fatal("x")], &[(1, vec![(0, 7), (0, 3)])]);
    launch(&rig, Span::new(5, 6));
    let error = rig.dispatcher.borrow_mut().flush().expect_err("fault");
    assert_eq!(fault_arg(&error, "lane"), Some("2"));

    // Two sites of one launch: the smallest nonzero word picks site and lane.
    let sites = vec![
        fatal("first site"),
        FaultSite {
            id: 1,
            kind: FaultKind::Fatal,
            text: "second site".into(),
        },
    ];
    let rig = self::rig(sites, &[(1, vec![(0, 7), (1, 3)])]);
    launch(&rig, Span::new(5, 6));
    let error = rig.dispatcher.borrow_mut().flush().expect_err("fault");
    assert_eq!(fault_arg(&error, "fault"), Some("second site"));
    assert_eq!(fault_arg(&error, "lane"), Some("2"));
}

#[test]
fn fault_no_sites_no_arena_and_same_counts_as_with_sites() {
    let plain = rig(Vec::new(), &[]);
    for at in 0..3 {
        launch(&plain, Span::new(at, at + 1));
    }
    plain.dispatcher.borrow_mut().flush().expect("clean");
    assert_eq!(
        arena_allocs(&plain),
        0,
        "a program with no sites allocates no arena"
    );
    let plain_stats = stats(&plain);
    assert_eq!(plain_stats.command_submit_count, 1);
    assert_eq!(plain_stats.blocking_wait_count, 1);
    let plain_args = plain.probe.lock().expect("probe").launches.clone();

    let sited = rig(vec![fatal("x")], &[]);
    for at in 0..3 {
        launch(&sited, Span::new(at, at + 1));
    }
    sited.dispatcher.borrow_mut().flush().expect("clean");
    assert_eq!(arena_allocs(&sited), 1, "one arena, allocated once");
    let sited_stats = stats(&sited);
    assert_eq!(
        sited_stats.command_submit_count,
        plain_stats.command_submit_count
    );
    assert_eq!(
        sited_stats.blocking_wait_count,
        plain_stats.blocking_wait_count
    );

    // The fault binding is one extra trailing buffer, 16-byte aligned, one
    // record per launch.
    let sited_args = sited.probe.lock().expect("probe").launches.clone();
    for (plain, sited) in plain_args.iter().zip(&sited_args) {
        assert_eq!(sited.0, plain.0 + 1);
    }
    let offsets: Vec<u64> = sited_args.iter().map(|l| l.1.expect("record").1).collect();
    assert_eq!(offsets, [0, 16, 32]);
    assert!(plain_args.iter().all(|l| l.1.is_some_and(|(_, o)| o == 0)));
}

#[test]
fn fault_counts_unchanged_when_a_fault_is_delivered() {
    let rig = rig(vec![fatal("x")], &[(1, vec![(0, 1)])]);
    launch(&rig, Span::new(1, 2));
    rig.dispatcher.borrow_mut().flush().expect_err("fault");
    let delivered = stats(&rig);
    assert_eq!(delivered.command_submit_count, 1);
    assert_eq!(delivered.blocking_wait_count, 1);
}

#[test]
fn retained_fault_delivery_settles_the_queued_clear() {
    let rig = rig(vec![fatal("x")], &[(1, vec![(0, 4)])]);
    rig.dispatcher.borrow_mut().set_retain_session(true);
    launch(&rig, Span::new(1, 2));
    let error = rig.dispatcher.borrow_mut().flush().expect_err("fault");
    assert_eq!(error.issue, radix_device_core::error::E_DEVICE_KERNEL_FAULT);
    assert!(
        rig.dispatcher.borrow().settlement_proven,
        "fault clear must be settled"
    );
    launch(&rig, Span::new(3, 4));
    rig.dispatcher
        .borrow_mut()
        .flush()
        .expect("next launch is clean");
    assert!(rig.dispatcher.borrow().settlement_proven);
}

#[test]
fn fault_arena_is_re_zeroed_after_delivery() {
    let rig = rig(vec![fatal("x")], &[(1, vec![(0, 4)])]);
    launch(&rig, Span::new(1, 2));
    rig.dispatcher.borrow_mut().flush().expect_err("fault");
    // A second flush with new clean launches is clean, and the bump pointer
    // restarted at the arena base.
    launch(&rig, Span::new(3, 4));
    rig.dispatcher
        .borrow_mut()
        .flush()
        .expect("second flush is clean");
    let probe = rig.probe.lock().expect("probe");
    assert_eq!(probe.launches[1].1.map(|(_, o)| o), Some(0));
    assert!(probe.words.is_empty(), "no stale words survive");
}

#[test]
fn a_clean_flush_writes_nothing_after_reserve() {
    let rig = rig(vec![fatal("x")], &[]);
    launch(&rig, Span::new(1, 2));
    launch(&rig, Span::new(3, 4));
    assert_eq!(arena_allocs(&rig), 1, "the fault arena was reserved");
    let before_flush = rig.probe.lock().expect("probe").writes;
    rig.dispatcher.borrow_mut().flush().expect("clean");
    assert_eq!(
        rig.probe.lock().expect("probe").writes,
        before_flush,
        "an all-zero readback is not re-zeroed"
    );
}

#[test]
fn a_failed_read_still_clears_the_arena() {
    let rig = rig(vec![fatal("x")], &[]);
    launch(&rig, Span::new(1, 2));
    let after_reserve = rig.probe.lock().expect("probe").writes;
    rig.probe.lock().expect("probe").fail_next_read = true;
    let error = rig
        .dispatcher
        .borrow_mut()
        .flush()
        .expect_err("the injected read failure");
    assert_eq!(error.issue, radix_device_core::error::E_INVALID_ARGS);
    assert_eq!(
        rig.probe.lock().expect("probe").writes,
        after_reserve + 1,
        "the failed read still clears the used range"
    );
}

#[test]
fn fault_recoverable_site_yields_its_text() {
    let site = FaultSite {
        id: 0,
        kind: FaultKind::Recoverable("bad input".into()),
        text: "bounds".into(),
    };
    let rig = rig(vec![site], &[(1, vec![(0, 3)])]);
    launch(&rig, Span::new(7, 9));
    let delivered = rig
        .dispatcher
        .borrow_mut()
        .deliver_faults()
        .expect("read")
        .expect("a fault");
    let Delivered::Recoverable { text, launch, .. } = delivered else {
        panic!("recoverable site delivered as fatal");
    };
    assert_eq!(text, "bad input");
    assert_eq!(launch.entry, "ka");
    assert_eq!(launch.call_span, Span::new(7, 9));
    assert!(
        rig.dispatcher
            .borrow_mut()
            .deliver_faults()
            .expect("read")
            .is_none(),
        "delivered once"
    );
    assert_eq!(stats(&rig).command_submit_count, 1);
}

#[test]
fn fault_full_arena_delivers_early_and_keeps_the_first_error() {
    // 32 bytes hold two 16-byte records: the third launch forces a delivery.
    let rig = rig(vec![fatal("x")], &[(1, vec![(0, 5)]), (3, vec![(0, 1)])]);
    rig.dispatcher.borrow_mut().set_fault_arena_capacity(32);
    for at in [10, 20, 30] {
        launch(&rig, Span::new(at, at + 1));
    }
    let error = rig.dispatcher.borrow_mut().flush().expect_err("fault");
    assert_eq!(fault_arg(&error, "lane"), Some("4"));
    assert_eq!(error.span, Span::new(10, 11), "launch 1's span");
    assert_eq!(stats(&rig).command_submit_count, 2, "one early delivery");
}

#[test]
fn a_failed_sync_while_delivering_early_still_frees_the_arena_and_keeps_the_sync_error() {
    // 32 bytes hold two 16-byte records: the third launch forces a delivery, whose sync fails.
    // The queue is consumed and the bump pointer reset anyway, so the third launch binds a record
    // inside the arena rather than one past its end, and the sync error is the first error.
    let rig = rig(vec![fatal("x")], &[]);
    rig.dispatcher.borrow_mut().set_fault_arena_capacity(32);
    for at in [10, 20] {
        launch(&rig, Span::new(at, at + 1));
    }
    rig.probe.lock().expect("probe").fail_next_sync = true;
    launch(&rig, Span::new(30, 31));
    let probe = rig.probe.lock().expect("probe");
    let (_, tail) = probe.launches[2];
    assert_eq!(
        tail.map(|(_, offset)| offset),
        Some(0),
        "the arena restarts at its head"
    );
    drop(probe);
    let error = rig
        .dispatcher
        .borrow_mut()
        .flush()
        .expect_err("the deferred sync failure");
    assert_eq!(error.issue, E_DEVICE_KERNEL_FAULT);
    assert_eq!(
        error.arg("sync_failure"),
        Some("injected"),
        "the sync error, not a binding refusal"
    );
}

/// A session on the fake driver, with no dispatcher.
fn bare_session() -> DeviceSession {
    let runtime = FakeFaultDevice {
        inner: MetalRuntime::new(FakeMetalDriver::with_devices(vec![device_info()])),
        probe: Arc::new(Mutex::new(Probe::default())),
    };
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(runtime));
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(8 << 20),
    )
    .expect("fake session")
}

fn kir_fault_bytes(code: u32, lane: u64, detail: u64) -> [u8; 32] {
    let mut bytes = [0; 32];
    bytes[..4].copy_from_slice(&code.to_le_bytes());
    bytes[8..16].copy_from_slice(&lane.to_le_bytes());
    bytes[16..24].copy_from_slice(&detail.to_le_bytes());
    bytes
}

/// Reserve a KIR fault record, let a launch write `words` into it (code, lane
/// plus one, detail low, detail high), queue it, and deliver.
fn deliver_kir_record(
    sites: Vec<FaultSite>,
    words: [u32; 4],
) -> (Option<fault::Delivered>, fault::LaunchRecord) {
    let mut session = bare_session();
    let mut channel = fault::FaultChannel::new();
    channel.set_sites("ka", sites);
    let record = channel
        .reserve_kir(&mut session, "ka", 0)
        .expect("a KIR record");
    assert!(record.kir);
    assert_eq!(record.size, 32, "padded aligned KIR record");
    let bytes = kir_fault_bytes(
        words[0],
        u64::from(words[1]),
        u64::from(words[2]) | (u64::from(words[3]) << 32),
    );
    session
        .write(record.arena, record.offset, &bytes)
        .expect("device write");
    channel.enqueue(KA, "ka", Span::new(3, 9), record, Vec::new());
    let mut settled = true;
    let delivered = channel
        .deliver_tracked(&mut session, &mut settled)
        .expect("delivery");
    assert_eq!(
        settled,
        words.iter().all(|word| *word == 0),
        "only a nonzero record queues a clear"
    );
    let queued = fault::LaunchRecord {
        seq: 0,
        function: KA,
        entry: "ka".to_owned(),
        call_span: Span::new(3, 9),
        record_offset: 0,
        n_sites: 8,
        kir: true,
        launch_ids: Vec::new(),
        owner: None,
        call: None,
    };
    (delivered, queued)
}

#[test]
fn stage_records_of_one_call_are_separate_and_the_earliest_stage_wins() {
    // Two stages of one call each bind their own record. Stage-1 faults at a lower lane than
    // stage-0, but stage-0 ran first, so its fault is the one delivered.
    let mut session = bare_session();
    let mut channel = fault::FaultChannel::new();
    let first = channel
        .reserve_kir(&mut session, "ka", 0)
        .expect("record 0");
    let second = channel
        .reserve_kir(&mut session, "ka", 1)
        .expect("record 1");
    assert_eq!(
        second.offset,
        first.offset + first.size,
        "records do not overlap"
    );
    let write = |session: &mut DeviceSession, record: &fault::Reservation, words: [u32; 4]| {
        let bytes = kir_fault_bytes(
            words[0],
            u64::from(words[1]),
            u64::from(words[2]) | (u64::from(words[3]) << 32),
        );
        session
            .write(record.arena, record.offset, &bytes)
            .expect("device write");
    };
    write(
        &mut session,
        &first,
        [radix_kir::FAULT_FATAL_ARITHMETIC, 9, 0, 0],
    );
    write(
        &mut session,
        &second,
        [radix_kir::FAULT_FATAL_BOUNDS, 2, 0, 0],
    );
    channel.enqueue(KA, "ka", Span::new(3, 9), first, Vec::new());
    channel.enqueue(KA, "ka", Span::new(3, 9), second, Vec::new());
    let Some(fault::Delivered::Fatal(error)) = channel.deliver(&mut session).expect("delivery")
    else {
        panic!("a fatal fault");
    };
    assert_eq!(
        fault_arg(&error, "lane"),
        Some("8"),
        "stage-0's lane, not stage-1's"
    );
    assert!(
        fault_arg(&error, "fault").is_some_and(|text| text.contains("arithmetic")),
        "stage-0's fault class"
    );
}

#[test]
fn stage_records_that_do_not_fit_are_refused_and_counted_for_early_delivery() {
    let mut session = bare_session();
    let mut channel = fault::FaultChannel::new();
    channel.set_capacity(64);
    assert!(!channel.needs_kir_delivery_first(2));
    assert!(channel.needs_kir_delivery_first(3));
    channel
        .reserve_kir(&mut session, "ka", 1)
        .expect("two records fit");
    let error = channel
        .reserve_kir(&mut session, "ka", 2)
        .expect_err("a third does not");
    assert_eq!(error.code, radix_device_core::error::E_INVALID_ARGS);
}

#[test]
fn a_kir_bounds_fault_is_delivered_as_the_index_fault_of_its_lane() {
    let (delivered, _) = deliver_kir_record(Vec::new(), [radix_kir::FAULT_FATAL_BOUNDS, 5, 9, 0]);
    let Some(fault::Delivered::Fatal(error)) = delivered else {
        panic!("a fatal fault");
    };
    assert_eq!(error.issue, E_DEVICE_KERNEL_FAULT);
    assert_eq!(fault_arg(&error, "kernel"), Some("ka"));
    assert_eq!(fault_arg(&error, "fault"), Some("index out of range"));
    assert_eq!(fault_arg(&error, "lane"), Some("4"));
    assert_eq!(error.span, Span::new(3, 9));
    assert_eq!(
        fault_arg(&error, "call"),
        None,
        "a launch without a runner ordinal fabricates no call fact"
    );
}

#[test]
fn a_fatal_fault_carries_the_ordinal_of_the_launch_that_fired() {
    // Two queued launches; the second is the one that faults. Each record keeps the ordinal it
    // was enqueued with, so delivery timing cannot attribute the fault to the last dispatch.
    let mut session = bare_session();
    let mut channel = fault::FaultChannel::new();
    let first = channel
        .reserve_kir(&mut session, "ka", 0)
        .expect("record 0");
    channel.set_call(Some(2));
    channel.enqueue(KA, "ka", Span::new(1, 2), first, Vec::new());
    let second = channel
        .reserve_kir(&mut session, "ka", 0)
        .expect("record 1");
    let bytes = kir_fault_bytes(radix_kir::FAULT_FATAL_BOUNDS, (1 << 32) + 5, 0);
    session
        .write(second.arena, second.offset, &bytes)
        .expect("device write");
    channel.set_call(Some(3));
    channel.enqueue(KA, "ka", Span::new(3, 9), second, Vec::new());
    let Some(fault::Delivered::Fatal(error)) = channel.deliver(&mut session).expect("delivery")
    else {
        panic!("a fatal fault");
    };
    assert_eq!(fault_arg(&error, "call"), Some("3"));
    assert_eq!(fault_arg(&error, "lane"), Some("4294967300"));
    assert_eq!(error.span, Span::new(3, 9));
}

#[test]
fn a_kir_arithmetic_fault_is_a_fatal_fault_of_its_lane() {
    let (delivered, _) =
        deliver_kir_record(Vec::new(), [radix_kir::FAULT_FATAL_ARITHMETIC, 1, 0, 0]);
    let Some(fault::Delivered::Fatal(error)) = delivered else {
        panic!("a fatal fault");
    };
    assert_eq!(error.issue, E_DEVICE_KERNEL_FAULT);
    assert!(
        fault_arg(&error, "fault").is_some_and(|text| text.starts_with("arithmetic fault")),
        "{error:?}"
    );
    assert_eq!(fault_arg(&error, "lane"), Some("0"));
}

#[test]
fn a_kir_gather_bounds_fault_is_a_fatal_fault_of_its_lane() {
    let (delivered, _) =
        deliver_kir_record(Vec::new(), [radix_kir::FAULT_FATAL_GATHER_BOUNDS, 3, 9, 0]);
    let Some(fault::Delivered::Fatal(error)) = delivered else {
        panic!("a fatal fault");
    };
    assert_eq!(error.issue, E_DEVICE_KERNEL_FAULT);
    assert_eq!(fault_arg(&error, "kernel"), Some("ka"));
    assert_eq!(
        fault_arg(&error, "fault"),
        Some("tensor gather id is out of range for table rows")
    );
    assert_eq!(fault_arg(&error, "lane"), Some("2"));
}

#[test]
fn a_kir_gather_bounds_fault_names_its_id_and_row_extent() {
    // The lowering packs the row extent biased by one into the detail's high
    // half and the offending id into the low half: rows 5, id 7 is the detail
    // (6 << 32) | 7, so the message names both like the CPU device's fault.
    let (delivered, _) =
        deliver_kir_record(Vec::new(), [radix_kir::FAULT_FATAL_GATHER_BOUNDS, 3, 7, 6]);
    let Some(fault::Delivered::Fatal(error)) = delivered else {
        panic!("a fatal fault");
    };
    assert_eq!(error.issue, E_DEVICE_KERNEL_FAULT);
    assert_eq!(
        fault_arg(&error, "fault"),
        Some("tensor gather id 7 is out of range for table rows 5")
    );
    assert_eq!(fault_arg(&error, "id"), Some("7"));
    assert_eq!(fault_arg(&error, "rows"), Some("5"));
}

#[test]
fn a_signed_kir_gather_bounds_fault_names_a_negative_id() {
    let (delivered, _) = deliver_kir_record(
        Vec::new(),
        [radix_kir::FAULT_FATAL_GATHER_SIGNED_BOUNDS, 3, u32::MAX, 4],
    );
    let Some(fault::Delivered::Fatal(error)) = delivered else {
        panic!("a fatal fault");
    };
    assert_eq!(error.issue, E_DEVICE_KERNEL_FAULT);
    assert_eq!(
        fault_arg(&error, "fault"),
        Some("tensor gather id -1 is out of range for table rows 3")
    );
    assert_eq!(fault_arg(&error, "id"), Some("-1"));
    assert_eq!(fault_arg(&error, "rows"), Some("3"));
}

#[test]
fn a_u32_kir_gather_bounds_fault_keeps_high_bit_ids_unsigned() {
    let (delivered, _) = deliver_kir_record(
        Vec::new(),
        [radix_kir::FAULT_FATAL_GATHER_BOUNDS, 3, u32::MAX, 4],
    );
    let Some(fault::Delivered::Fatal(error)) = delivered else {
        panic!("a fatal fault");
    };
    assert_eq!(
        fault_arg(&error, "fault"),
        Some("tensor gather id 4294967295 is out of range for table rows 3")
    );
    assert_eq!(fault_arg(&error, "id"), Some("4294967295"));
}

#[test]
fn a_kir_record_with_no_lane_word_is_no_fault() {
    let (delivered, _) = deliver_kir_record(Vec::new(), [radix_kir::FAULT_FATAL_BOUNDS, 0, 7, 0]);
    assert!(delivered.is_none(), "a zero lane word means no fault");
}

#[test]
fn a_kir_site_code_is_delivered_as_its_reflected_site() {
    let site = FaultSite {
        id: 2,
        kind: FaultKind::Recoverable("bad input".to_owned()),
        text: String::new(),
    };
    let (delivered, _) = deliver_kir_record(vec![site], [2, 3, 0, 0]);
    let Some(fault::Delivered::Recoverable { text, launch, .. }) = delivered else {
        panic!("a recoverable fault");
    };
    assert_eq!(text, "bad input");
    assert_eq!(launch.entry, "ka");
}

#[test]
fn failed_arena_zero_init_releases_newly_allocated_buffer() {
    let probe = Arc::new(Mutex::new(Probe::default()));
    probe.lock().expect("probe").fail_next_write = true;
    let runtime = FakeFaultDevice {
        inner: MetalRuntime::new(FakeMetalDriver::with_devices(vec![device_info()])),
        probe: Arc::clone(&probe),
    };
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(runtime));
    let mut session = DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(8 << 20),
    )
    .expect("open fake session");
    let mut channel = fault::FaultChannel::new();
    channel.set_sites(
        "ka",
        vec![FaultSite {
            id: 0,
            kind: FaultKind::Fatal,
            text: "boom".to_owned(),
        }],
    );

    let err = channel
        .reserve(&mut session, "ka")
        .expect_err("injected write failure must propagate");
    assert_eq!(err.code, radix_device_core::error::E_INVALID_ARGS);
    assert_eq!(
        session.stats().live_buffers,
        0,
        "arena allocated before failed zero-init must be released, not leaked"
    );
    assert!(channel.take_arena().is_none());

    // Subsequent reserve succeeds cleanly once writes work again.
    let reservation = channel
        .reserve(&mut session, "ka")
        .expect("retry reserve succeeds")
        .expect("entry has sites");
    assert_eq!(session.stats().live_buffers, 1);
    assert_eq!(reservation.offset, 0);
}

#[test]
fn launch_attribution_retires_on_flush_and_deferred_sync() {
    let rig = rig(vec![], &[]);
    for call in 1..=3 {
        rig.dispatcher.borrow_mut().set_call_ordinal(Some(call));
        launch(&rig, Span::default());
        assert_eq!(rig.dispatcher.borrow().call_by_launch.len(), 1);
        if call == 2 {
            rig.dispatcher.borrow_mut().sync_and_defer_faults();
        } else {
            rig.dispatcher.borrow_mut().flush().expect("flush");
        }
        assert!(rig.dispatcher.borrow().call_by_launch.is_empty());
    }
}

#[test]
fn launch_attribution_survives_recoverable_sync_failure() {
    let rig = rig(vec![], &[]);
    rig.dispatcher.borrow_mut().set_call_ordinal(Some(41));
    launch(&rig, Span::default());
    let id = *rig
        .dispatcher
        .borrow()
        .call_by_launch
        .keys()
        .next()
        .unwrap();
    {
        let mut probe = rig.probe.lock().expect("probe");
        probe.fail_next_sync = true;
        probe.fail_sync_launch = Some(id);
    }
    let error = rig
        .dispatcher
        .borrow_mut()
        .flush()
        .expect_err("injected failure");
    assert_eq!(error.arg("call"), Some("41"));
    assert_eq!(rig.dispatcher.borrow().call_by_launch.len(), 1);
    rig.dispatcher.borrow_mut().flush().expect("retry");
    assert!(rig.dispatcher.borrow().call_by_launch.is_empty());
}

#[test]
fn launch_attribution_retires_on_tensor_download() {
    let rig = rig(vec![], &[]);
    rig.dispatcher.borrow_mut().set_call_ordinal(Some(7));
    launch(&rig, Span::default());
    let output = rig.outputs.borrow();
    let Value::Tensor(tensor) = &output[0] else {
        panic!("tensor output")
    };
    let token = tensor.borrow().device_residency().expect("resident").0;
    assert_eq!(rig.dispatcher.borrow().call_by_launch.len(), 1);
    let hook: ResidencyHook = rig.dispatcher.clone();
    hook.borrow_mut()
        .make_host_current(token, ElementRange { start: 0, end: 4 })
        .expect("download");
    assert!(rig.dispatcher.borrow().call_by_launch.is_empty());
}

#[test]
fn launch_attribution_retires_only_after_fault_arena_read() {
    let plain = rig(vec![], &[]);
    plain.dispatcher.borrow_mut().set_call_ordinal(Some(1));
    launch(&plain, Span::default());
    assert!(
        plain
            .dispatcher
            .borrow_mut()
            .deliver_faults()
            .unwrap()
            .is_none()
    );
    assert_eq!(plain.dispatcher.borrow().call_by_launch.len(), 1);

    let faultable = rig(vec![fatal("fault")], &[]);
    faultable.dispatcher.borrow_mut().set_call_ordinal(Some(2));
    launch(&faultable, Span::default());
    assert_eq!(faultable.dispatcher.borrow().call_by_launch.len(), 1);
    assert!(
        faultable
            .dispatcher
            .borrow_mut()
            .deliver_faults()
            .unwrap()
            .is_none()
    );
    assert!(faultable.dispatcher.borrow().call_by_launch.is_empty());
}

#[test]
fn transactional_kir_launch_restores_nonzero_suffix_and_replays_prefix() {
    use radix_kir::{
        Access, BindingSource, BoundParam, ConstantEntry, ConstantValue, ConstantsBlock, StageSpan,
    };
    let rig = rig(
        vec![FaultSite {
            id: 0,
            kind: FaultKind::Recoverable("site at lane 37".into()),
            text: String::new(),
        }],
        &[],
    );
    rig.probe.lock().unwrap().prefix_probe = true;
    let mut dispatcher = rig.dispatcher.borrow_mut();
    let output = dispatcher.session.alloc(256).unwrap();
    let sentinel = vec![0x7b; 256];
    dispatcher.session.write(output, 0, &sentinel).unwrap();
    let tensor = match &rig.inputs[0] {
        Value::Tensor(tensor) => tensor.borrow().data.clone(),
        _ => unreachable!(),
    };
    dispatcher.residency.insert(
        output.id(),
        Residency::Resident(BufferState {
            handle: output,
            kind: ElementKind {
                scalar: ScalarKind::F32,
                lanes: None,
            },
            len: 64,
            data: Arc::downgrade(&tensor),
            layout: LayoutKind::Replica,
            laid_out_by: "ka".into(),
        }),
    );
    let module = dispatcher.module.unwrap();
    let record = {
        let dispatcher = &mut *dispatcher;
        dispatcher
            .faults
            .reserve_kir(&mut dispatcher.session, "ka", 0)
            .unwrap()
    };
    let stage = radix_kir::StageRecord {
        entry: "ka".into(),
        launch: radix_kir::Launch::linear(radix_kir::Size::lit(64), radix_kir::Size::lit(1)),
        bindings: vec![
            radix_kir::Binding {
                slot: 0,
                source: BindingSource::Param(BoundParam::buffer(
                    "out",
                    radix_kir::ScalarType::I32,
                    Access::ReadWrite,
                )),
            },
            radix_kir::Binding {
                slot: 1,
                source: BindingSource::Constants(ConstantsBlock {
                    name: "constants".into(),
                    entries: vec![ConstantEntry {
                        offset: 0,
                        value: ConstantValue::Window("lanes".into()),
                    }],
                    size: 8,
                }),
            },
            radix_kir::Binding {
                slot: 2,
                source: BindingSource::FaultRecord,
            },
        ],
        span: StageSpan::SplitLanes {
            range: "lanes".into(),
            lanes: radix_kir::Size::lit(64),
            owned: vec![],
            reads: vec![],
        },
        wide_buffers: vec![],
        no_buffer_reads: false,
    };
    let mut launch = KirLaunch {
        stage: &stage,
        entry: "ka",
        geometry: LaunchGeometry::new([1, 1, 1], [64, 1, 1]),
        slots: vec![
            LaunchSlot::Buffer {
                id: output.id(),
                offset: 0,
                span_bytes: 256,
            },
            LaunchSlot::Bytes(SlotBytes::from_slice(&span_plan::WHOLE_LANE_RANGE)),
            LaunchSlot::Record {
                id: record.arena.id(),
                offset: record.offset,
                span_bytes: record.size,
            },
        ],
        span: None,
        record: Some(record),
    };
    let unit = kernel_unit(KA, "ka", &mut TypeTable::new());
    // Reflection alone is not enough: without a record there is no lane to
    // replay, so the writer must be refused before the device sees it.
    let unrecorded = KirLaunch {
        stage: &stage,
        entry: "ka",
        geometry: launch.geometry,
        slots: launch.slots.clone(),
        span: None,
        record: None,
    };
    assert!(
        dispatcher
            .submit_kir_launch(KA, module, &unit, unrecorded, Span::default())
            .is_err()
    );
    assert!(rig.probe.lock().unwrap().windows.is_empty());
    assert_eq!(dispatcher.session.read(output, 0, 256).unwrap(), sentinel);
    // A reservation that is not actually bound is equally unusable.
    let stray_record = {
        let dispatcher = &mut *dispatcher;
        dispatcher
            .faults
            .reserve_kir(&mut dispatcher.session, "ka", 1)
            .unwrap()
    };
    let mismatched = KirLaunch {
        stage: &stage,
        entry: "ka",
        geometry: launch.geometry,
        slots: launch.slots.clone(),
        span: None,
        record: Some(stray_record),
    };
    assert!(
        dispatcher
            .submit_kir_launch(KA, module, &unit, mismatched, Span::default())
            .is_err()
    );
    assert!(rig.probe.lock().unwrap().windows.is_empty());
    let stray_record = {
        let dispatcher = &mut *dispatcher;
        dispatcher
            .faults
            .reserve_kir(&mut dispatcher.session, "ka", 0)
            .unwrap()
    };
    let mut unbound_stage = stage.clone();
    unbound_stage.bindings.pop();
    let unbound = KirLaunch {
        stage: &unbound_stage,
        entry: "ka",
        geometry: launch.geometry,
        slots: launch.slots[..2].to_vec(),
        span: None,
        record: Some(stray_record),
    };
    assert!(
        dispatcher
            .submit_kir_launch(KA, module, &unit, unbound, Span::default())
            .is_err()
    );
    assert!(rig.probe.lock().unwrap().windows.is_empty());
    // Unsupported replay shapes must be refused before submitting any work.
    let mut cooperative_stage = stage.clone();
    cooperative_stage.span = StageSpan::SplitWorkgroups {
        range: "lanes".into(),
        workgroups_per_unit: 1,
        owned: vec![],
        reads: vec![],
    };
    let mut scratch_stage = stage.clone();
    scratch_stage.bindings.push(radix_kir::Binding {
        slot: 3,
        source: BindingSource::Scratch("scratch".into()),
    });
    for (refused_stage, spanned, scratch) in [
        (&cooperative_stage, false, false),
        (&stage, true, false),
        (&scratch_stage, false, true),
    ] {
        let mut slots = launch.slots.clone();
        if scratch {
            slots.push(LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])));
        }
        let refused = KirLaunch {
            stage: refused_stage,
            entry: "ka",
            geometry: launch.geometry,
            slots,
            span: spanned.then_some(LaunchSpan::Replicate),
            record: launch.record.take(),
        };
        let error = dispatcher
            .submit_kir_launch(KA, module, &unit, refused, Span::default())
            .expect_err("unsupported replay shape must be refused");
        assert_eq!(
            error.issue,
            radix_device_core::error::E_DEVICE_UNSUPPORTED_NOT_YET
        );
        assert_eq!(error.arg("refusal_class"), Some("not_yet"));
        // Recreate the reservation for the next independent refusal.
        launch.record = Some({
            let dispatcher = &mut *dispatcher;
            dispatcher
                .faults
                .reserve_kir(&mut dispatcher.session, "ka", 0)
                .unwrap()
        });
        assert!(rig.probe.lock().unwrap().windows.is_empty());
    }
    // Every writable binding must be snapshotted, not just the first one.
    let mut malformed_stage = stage.clone();
    malformed_stage.bindings.push(radix_kir::Binding {
        slot: 3,
        source: BindingSource::Param(BoundParam::buffer(
            "other",
            radix_kir::ScalarType::I32,
            Access::Write,
        )),
    });
    let mut malformed_slots = launch.slots.clone();
    malformed_slots.push(LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 8])));
    let mut malformed = KirLaunch {
        stage: &malformed_stage,
        entry: "ka",
        geometry: launch.geometry,
        slots: malformed_slots,
        span: None,
        record: launch.record.take(),
    };
    assert!(
        dispatcher
            .prepare_prefix_replay(module, &malformed, Span::default())
            .is_err()
    );
    launch.record = malformed.record.take();

    // Different parameter names may bind overlapping ranges of one buffer.
    // Reject before snapshot or launch; adjacent ranges are safe.
    let mut alias_stage = stage.clone();
    alias_stage.bindings.push(radix_kir::Binding {
        slot: 3,
        source: BindingSource::Param(BoundParam::buffer(
            "input",
            radix_kir::ScalarType::I32,
            Access::Read,
        )),
    });
    let mut alias_slots = launch.slots.clone();
    alias_slots[0] = LaunchSlot::Buffer {
        id: output.id(),
        offset: 0,
        span_bytes: 128,
    };
    alias_slots.push(LaunchSlot::Buffer {
        id: output.id(),
        offset: 64,
        span_bytes: 128,
    });
    let mut alias = KirLaunch {
        stage: &alias_stage,
        entry: "ka",
        geometry: launch.geometry,
        slots: alias_slots,
        span: None,
        record: launch.record.take(),
    };
    let reads = rig.probe.lock().unwrap().reads;
    assert!(
        dispatcher
            .prepare_prefix_replay(module, &alias, Span::default())
            .is_err()
    );
    assert_eq!(rig.probe.lock().unwrap().reads, reads);
    alias.slots[3] = LaunchSlot::Buffer {
        id: output.id(),
        offset: u64::MAX,
        span_bytes: 2,
    };
    assert!(
        dispatcher
            .prepare_prefix_replay(module, &alias, Span::default())
            .is_err()
    );
    alias.slots[3] = LaunchSlot::Buffer {
        id: output.id(),
        offset: 128,
        span_bytes: 128,
    };
    dispatcher
        .prepare_prefix_replay(module, &alias, Span::default())
        .unwrap();
    assert!(dispatcher.prefix_replay.take().is_some());
    launch.record = alias.record.take();
    assert!(rig.probe.lock().unwrap().windows.is_empty());

    // A malformed window cannot be discovered only after speculative writes.
    let mut short_slots = launch.slots.clone();
    short_slots[1] = LaunchSlot::Bytes(SlotBytes::from_slice(&[0; 4]));
    let mut short_window = KirLaunch {
        stage: &stage,
        entry: "ka",
        geometry: launch.geometry,
        slots: short_slots,
        span: None,
        record: launch.record.take(),
    };
    assert!(
        dispatcher
            .prepare_prefix_replay(module, &short_window, Span::default())
            .is_err()
    );
    launch.record = short_window.record.take();
    let mut shifted_slots = launch.slots.clone();
    shifted_slots[1] = LaunchSlot::Bytes(SlotBytes::from_slice(&[1, 0, 0, 0, 255, 255, 255, 255]));
    let mut shifted_window = KirLaunch {
        stage: &stage,
        entry: "ka",
        geometry: launch.geometry,
        slots: shifted_slots,
        span: None,
        record: launch.record.take(),
    };
    assert!(
        dispatcher
            .prepare_prefix_replay(module, &shifted_window, Span::default())
            .is_err()
    );
    launch.record = shifted_window.record.take();
    let mut zero_block = KirLaunch {
        stage: &stage,
        entry: "ka",
        geometry: LaunchGeometry::new([1, 1, 1], [0, 1, 1]),
        slots: launch.slots.clone(),
        span: None,
        record: launch.record.take(),
    };
    assert!(
        dispatcher
            .prepare_prefix_replay(module, &zero_block, Span::default())
            .is_err()
    );
    launch.record = zero_block.record.take();
    assert!(rig.probe.lock().unwrap().windows.is_empty());
    assert_eq!(dispatcher.session.read(output, 0, 256).unwrap(), sentinel);

    dispatcher
        .submit_kir_launch(KA, module, &unit, launch, Span::default())
        .unwrap();
    let result = dispatcher.session.read(output, 0, 256).unwrap();
    for lane in 0..38 {
        assert_eq!(
            &result[lane * 4..lane * 4 + 4],
            &((lane as u32 + 1) * 10).to_le_bytes()
        );
    }
    assert_eq!(&result[38 * 4..], &sentinel[38 * 4..]);
    let mut expected_windows = vec![[0, u32::MAX]];
    expected_windows.extend((0..38).map(|lane| [lane, lane + 1]));
    assert_eq!(rig.probe.lock().unwrap().windows, expected_windows);
    assert_eq!(
        dispatcher.recoverable.take().unwrap().text,
        "site at lane 37"
    );
    assert!(dispatcher.deliver_faults().unwrap().is_none());

    // A transport failure while reading the fault record must not expose the
    // speculative suffix through a session that remains usable.
    dispatcher.session.write(output, 0, &sentinel).unwrap();
    let record = {
        let dispatcher = &mut *dispatcher;
        dispatcher
            .faults
            .reserve_kir(&mut dispatcher.session, "ka", 0)
            .unwrap()
    };
    let failed = KirLaunch {
        stage: &stage,
        entry: "ka",
        geometry: LaunchGeometry::new([1, 1, 1], [64, 1, 1]),
        slots: vec![
            LaunchSlot::Buffer {
                id: output.id(),
                offset: 0,
                span_bytes: 256,
            },
            LaunchSlot::Bytes(SlotBytes::from_slice(&span_plan::WHOLE_LANE_RANGE)),
            LaunchSlot::Record {
                id: record.arena.id(),
                offset: record.offset,
                span_bytes: record.size,
            },
        ],
        span: None,
        record: Some(record),
    };
    rig.probe.lock().unwrap().fail_prefix_fault_read = true;
    assert!(
        dispatcher
            .submit_kir_launch(KA, module, &unit, failed, Span::default())
            .is_err()
    );
    assert_eq!(dispatcher.session.read(output, 0, 256).unwrap(), sentinel);
    assert!(dispatcher.deliver_faults().unwrap().is_none());

    // If replay itself fails, the partially restored session must fail closed.
    let record = {
        let dispatcher = &mut *dispatcher;
        dispatcher
            .faults
            .reserve_kir(&mut dispatcher.session, "ka", 0)
            .unwrap()
    };
    let failed_replay = KirLaunch {
        stage: &stage,
        entry: "ka",
        geometry: LaunchGeometry::new([1, 1, 1], [64, 1, 1]),
        slots: vec![
            LaunchSlot::Buffer {
                id: output.id(),
                offset: 0,
                span_bytes: 256,
            },
            LaunchSlot::Bytes(SlotBytes::from_slice(&span_plan::WHOLE_LANE_RANGE)),
            LaunchSlot::Record {
                id: record.arena.id(),
                offset: record.offset,
                span_bytes: record.size,
            },
        ],
        span: None,
        record: Some(record),
    };
    rig.probe.lock().unwrap().fail_prefix_replay_sync = true;
    assert!(
        dispatcher
            .submit_kir_launch(KA, module, &unit, failed_replay, Span::default())
            .is_err()
    );
    assert!(dispatcher.session.is_closed());

    // Streamed and multi-stage recoverable calls refuse before compiling or launching.
    let gated = self::rig(
        vec![FaultSite {
            id: 0,
            kind: FaultKind::Recoverable("not raised".into()),
            text: String::new(),
        }],
        &[],
    );
    let mut gated_dispatcher = gated.dispatcher.borrow_mut();
    let record = radix_kir::DispatchRecord {
        program: "gated".into(),
        target: radix_kir::Target::metal().id,
        selection: radix_kir::ClassPredicate::Always,
        stages: vec![stage.clone()],
        extent_map: radix_kir::ExtentMap::default(),
        scratch: vec![],
    };
    let class = KirClass {
        resolved: record.resolve(&mut |_name: &str| None),
        template: kir_launch_template(&record, &unit.resources, &[]),
        record,
        module: 0,
        class_id: 0,
    };
    let stream = stream_dispatch::StreamPlan {
        entry: "ka".into(),
        lane_range_arg: radix_device_core::runtime::InlineWord {
            argument: 1,
            offset_bytes: 0,
        },
        chunk_bytes: 64,
        op: PartitionOperation::Lanes {
            lanes: 64,
            bindings: vec![],
            fault_binding: None,
        },
        host_bytes: vec![],
    };
    for streamed in [true, false] {
        let mut candidate = class.clone();
        if !streamed {
            candidate.record.stages.push(stage.clone());
            candidate.resolved = candidate.record.resolve(&mut |_name: &str| None);
            candidate.template = kir_launch_template(&candidate.record, &unit.resources, &[]);
        }
        let before = {
            let probe = gated.probe.lock().unwrap();
            (probe.reads, probe.launches.len())
        };
        let error = gated_dispatcher
            .launch_kir_bound_streamed(
                KA,
                &unit,
                &[candidate],
                &[vec![4], vec![4], vec![4]],
                &[],
                Span::default(),
                &mut radix_kir::ExtentBindings::new(),
                &mut Vec::new(),
                streamed.then_some(&stream),
            )
            .err()
            .expect("recoverable stream or multi-stage call must be refused");
        assert_eq!(
            error.issue,
            radix_device_core::error::E_DEVICE_UNSUPPORTED_NOT_YET
        );
        assert_eq!(error.arg("refusal_class"), Some("not_yet"));
        let probe = gated.probe.lock().unwrap();
        assert_eq!((probe.reads, probe.launches.len()), before);
    }

    // A class with no fault record and no recoverable sites launches a writer
    // without reading its output back for replay.
    let clean = self::rig(vec![], &[]);
    let mut clean_dispatcher = clean.dispatcher.borrow_mut();
    let output = clean_dispatcher.session.alloc(256).unwrap();
    let mut clean_stage = stage.clone();
    clean_stage.bindings.pop();
    clean_stage.bindings[0].source = BindingSource::Param(BoundParam::buffer(
        "b2",
        radix_kir::ScalarType::I32,
        Access::Write,
    ));
    let clean_record = radix_kir::DispatchRecord {
        program: "clean".into(),
        target: radix_kir::Target::metal().id,
        selection: radix_kir::ClassPredicate::Always,
        stages: vec![clean_stage],
        extent_map: radix_kir::ExtentMap::default(),
        scratch: vec![],
    };
    let clean_class = KirClass {
        resolved: clean_record.resolve(&mut |_name: &str| None),
        template: kir_launch_template(&clean_record, &unit.resources, &[]),
        record: clean_record,
        module: 0,
        class_id: 0,
    };
    assert_eq!(clean_class.template.fault_stages, 0);
    let module = clean_dispatcher.module.unwrap();
    clean_dispatcher.kir_modules.push(KirModule {
        source: None,
        compiled: Some(module),
        failure: None,
    });
    let bound = vec![
        LaunchSlot::Bytes(SlotBytes::from_slice(&[])),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[])),
        LaunchSlot::Buffer {
            id: output.id(),
            offset: 0,
            span_bytes: 256,
        },
    ];
    let reads = clean.probe.lock().unwrap().reads;
    clean_dispatcher
        .launch_kir_bound(
            KA,
            &unit,
            &[clean_class],
            &[vec![4], vec![4], vec![4]],
            &bound,
            Span::default(),
            &mut radix_kir::ExtentBindings::new(),
            &mut Vec::new(),
        )
        .expect("non-faultable writer launches");
    assert_eq!(clean.probe.lock().unwrap().reads, reads);
    assert_eq!(clean.probe.lock().unwrap().launches.len(), 1);

    // A reflected recoverable writer without a record refuses without a snapshot.
    let no_record = self::rig(
        vec![FaultSite {
            id: 0,
            kind: FaultKind::Recoverable("not raised".into()),
            text: String::new(),
        }],
        &[],
    );
    let mut no_record_dispatcher = no_record.dispatcher.borrow_mut();
    let output = no_record_dispatcher.session.alloc(256).unwrap();
    let mut no_record_stage = stage.clone();
    no_record_stage.bindings.pop();
    no_record_stage.bindings[0].source = BindingSource::Param(BoundParam::buffer(
        "b2",
        radix_kir::ScalarType::I32,
        Access::Write,
    ));
    let no_record_definition = radix_kir::DispatchRecord {
        program: "no_record".into(),
        target: radix_kir::Target::metal().id,
        selection: radix_kir::ClassPredicate::Always,
        stages: vec![no_record_stage],
        extent_map: radix_kir::ExtentMap::default(),
        scratch: vec![],
    };
    let no_record_class = KirClass {
        resolved: no_record_definition.resolve(&mut |_name: &str| None),
        template: kir_launch_template(&no_record_definition, &unit.resources, &[]),
        record: no_record_definition,
        module: 0,
        class_id: 0,
    };
    assert_eq!(no_record_class.template.fault_stages, 0);
    let module = no_record_dispatcher.module.unwrap();
    no_record_dispatcher.kir_modules.push(KirModule {
        source: None,
        compiled: Some(module),
        failure: None,
    });
    let bound = vec![
        LaunchSlot::Bytes(SlotBytes::from_slice(&[])),
        LaunchSlot::Bytes(SlotBytes::from_slice(&[])),
        LaunchSlot::Buffer {
            id: output.id(),
            offset: 0,
            span_bytes: 256,
        },
    ];
    let reads = no_record.probe.lock().unwrap().reads;
    let tensor = match &no_record.inputs[0] {
        Value::Tensor(tensor) => tensor.borrow().data.clone(),
        _ => unreachable!(),
    };
    no_record_dispatcher.residency.insert(
        output.id(),
        Residency::Resident(BufferState {
            handle: output,
            kind: ElementKind {
                scalar: ScalarKind::F32,
                lanes: None,
            },
            len: 64,
            data: Arc::downgrade(&tensor),
            layout: LayoutKind::Replica,
            laid_out_by: "ka".into(),
        }),
    );
    let error = no_record_dispatcher
        .launch_kir_bound(
            KA,
            &unit,
            &[no_record_class],
            &[vec![4], vec![4], vec![4]],
            &bound,
            Span::default(),
            &mut radix_kir::ExtentBindings::new(),
            &mut Vec::new(),
        )
        .err()
        .expect("recoverable reflection without a record is refused");
    assert_eq!(
        error.issue,
        radix_device_core::error::E_DEVICE_UNSUPPORTED_NOT_YET
    );
    assert_eq!(no_record.probe.lock().unwrap().reads, reads);
    assert!(no_record.probe.lock().unwrap().launches.is_empty());

    // A recoverable read-only stage needs no output snapshot.
    let readonly = self::rig(
        vec![FaultSite {
            id: 0,
            kind: FaultKind::Recoverable("not raised".into()),
            text: String::new(),
        }],
        &[],
    );
    let mut reader = readonly.dispatcher.borrow_mut();
    let output = reader.session.alloc(256).unwrap();
    let module = reader.module.unwrap();
    let mut read_stage = stage.clone();
    read_stage.bindings[0].source = BindingSource::Param(BoundParam::buffer(
        "out",
        radix_kir::ScalarType::I32,
        Access::Read,
    ));
    let read_record = {
        let reader = &mut *reader;
        reader
            .faults
            .reserve_kir(&mut reader.session, "ka", 0)
            .unwrap()
    };
    let read_launch = KirLaunch {
        stage: &read_stage,
        entry: "ka",
        geometry: LaunchGeometry::new([1, 1, 1], [64, 1, 1]),
        slots: vec![
            LaunchSlot::Buffer {
                id: output.id(),
                offset: 0,
                span_bytes: 256,
            },
            LaunchSlot::Bytes(SlotBytes::from_slice(&span_plan::WHOLE_LANE_RANGE)),
            LaunchSlot::Record {
                id: read_record.arena.id(),
                offset: read_record.offset,
                span_bytes: read_record.size,
            },
        ],
        span: None,
        record: Some(read_record),
    };
    let tensor = match &readonly.inputs[0] {
        Value::Tensor(tensor) => tensor.borrow().data.clone(),
        _ => unreachable!(),
    };
    reader.residency.insert(
        output.id(),
        Residency::Resident(BufferState {
            handle: output,
            kind: ElementKind {
                scalar: ScalarKind::F32,
                lanes: None,
            },
            len: 64,
            data: Arc::downgrade(&tensor),
            layout: LayoutKind::Replica,
            laid_out_by: "ka".into(),
        }),
    );
    let reads = readonly.probe.lock().unwrap().reads;
    reader
        .submit_kir_launch(KA, module, &unit, read_launch, Span::default())
        .unwrap();
    assert_eq!(readonly.probe.lock().unwrap().reads, reads);
    assert_eq!(readonly.probe.lock().unwrap().launches.len(), 1);

    // A writer with no fault sites must not pay for snapshot or replay I/O.
    let nonfaultable = self::rig(vec![], &[]);
    let mut plain = nonfaultable.dispatcher.borrow_mut();
    let output = plain.session.alloc(256).unwrap();
    let module = plain.module.unwrap();
    let mut plain_stage = stage.clone();
    plain_stage.bindings.pop();
    let plain_launch = KirLaunch {
        stage: &plain_stage,
        entry: "ka",
        geometry: LaunchGeometry::new([1, 1, 1], [64, 1, 1]),
        slots: vec![
            LaunchSlot::Buffer {
                id: output.id(),
                offset: 0,
                span_bytes: 256,
            },
            LaunchSlot::Bytes(SlotBytes::from_slice(&span_plan::WHOLE_LANE_RANGE)),
        ],
        span: None,
        record: None,
    };
    let before = {
        let probe = nonfaultable.probe.lock().unwrap();
        (probe.reads, probe.writes)
    };
    plain
        .submit_kir_launch(KA, module, &unit, plain_launch, Span::default())
        .unwrap();
    let probe = nonfaultable.probe.lock().unwrap();
    assert_eq!((probe.reads, probe.writes), before);
    assert_eq!(probe.launches.len(), 1);
}
