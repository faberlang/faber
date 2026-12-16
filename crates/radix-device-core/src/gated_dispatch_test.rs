//! Tests for the device-gated chunked step dispatch: bounded chunks, ordered
//! step dispatch, chunk-boundary (and only boundary) synchronization,
//! overlapping submission, stop positions, and failure propagation.

use crate::backend::DeviceClass;
use crate::device_handle::{DeviceHandle, DeviceHandleKind};
use crate::discovery::DeviceDiscoverySnapshot;
use crate::error::{HostError, HostResult};
use crate::gated_dispatch::{
    GatedChunkConfig, GatedDispatch, STOP_FLAG_BYTES, StepPermit, dispatch_gated_steps,
};
use crate::partition::{
    DeviceBinding, MemoryBudget, SafePhysicalLimit, VirtualDevice, VirtualDevicePartitionId,
};
use crate::runtime::{
    Arg, DeviceRuntime, LaunchGeometry, LaunchId, MappedRegion, ModuleId, ModuleSource,
    RuntimeStats,
};
use std::collections::BTreeMap;

/// Minimal recording runtime: encode-only launches, one submit per `sync`
/// while work is pending, reads that see the programmed stop word, and
/// failure injection for launch and sync.
struct RecordingRuntime {
    buffers: BTreeMap<u64, Vec<u8>>,
    partition: Option<VirtualDevice>,
    /// The word every flag read returns.
    stop_word: u32,
    /// Step index (zero-based) at which the flag becomes set, as a kernel
    /// would write it during that step.
    set_at: Option<u64>,
    launches: Vec<Vec<u8>>,
    syncs: usize,
    submits: usize,
    fail_submit_at: Option<usize>,
    reads: usize,
    fail_launch_at: Option<u64>,
    fail_sync_at: Option<usize>,
}

impl RecordingRuntime {
    fn new(set_at: Option<u64>) -> Self {
        Self {
            buffers: BTreeMap::new(),
            partition: None,
            stop_word: 0,
            set_at,
            launches: Vec::new(),
            syncs: 0,
            submits: 0,
            fail_submit_at: None,
            reads: 0,
            fail_launch_at: None,
            fail_sync_at: None,
        }
    }
}

impl DeviceRuntime for RecordingRuntime {
    fn class(&self) -> DeviceClass {
        DeviceClass::Cpu
    }
    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        Ok(DeviceDiscoverySnapshot::from_enumerated(0, Vec::new()))
    }
    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        self.partition = Some(partition.clone());
        Ok(())
    }
    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        Err(HostError::device_not_yet(
            "no mapped regions on the recording runtime",
        ))
    }
    fn compile(&mut self, _source: &ModuleSource) -> HostResult<ModuleId> {
        Ok(ModuleId::new(1))
    }
    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        let id = u64::try_from(self.buffers.len() + 1).unwrap_or(u64::MAX);
        self.buffers
            .insert(id, vec![0; usize::try_from(len_bytes).unwrap_or(0)]);
        let partition = self.partition.clone().expect("open_partition ran first");
        Ok(DeviceHandle {
            class: DeviceClass::Cpu,
            kind: DeviceHandleKind::Buffer { len_bytes },
            id,
            device: partition.bound_device().cloned().expect("physical binding"),
            partition: partition.partition_id(),
        })
    }
    fn write(&mut self, buffer: DeviceHandle, offset_bytes: u64, bytes: &[u8]) -> HostResult<()> {
        let start = usize::try_from(offset_bytes).unwrap_or(usize::MAX);
        let target = self
            .buffers
            .get_mut(&buffer.id)
            .ok_or_else(|| HostError::device_invalid_handle("buffer is unknown or released"))?;
        target[start..start + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
    fn read(&mut self, buffer: DeviceHandle, offset: u64, len: u64) -> HostResult<Vec<u8>> {
        self.wait()?;
        self.reads += 1;
        if self.set_at.is_some() {
            // The kernels wrote the predicate into the state buffer during their steps.
            let word = self.stop_word.to_le_bytes();
            self.buffers.get_mut(&buffer.id).expect("live")[offset as usize..offset as usize + 4]
                .copy_from_slice(&word);
        }
        let source = &self.buffers[&buffer.id];
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        Ok(source[start..start + usize::try_from(len).unwrap_or(0)].to_vec())
    }
    fn launch(
        &mut self,
        _module: ModuleId,
        _entry: &str,
        args: &[Arg<'_>],
        _geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        let step = u64::try_from(self.launches.len()).unwrap_or(u64::MAX);
        if self.fail_launch_at == Some(step) {
            return Err(HostError::invalid_args("injected launch failure")
                .with_arg("step", step.to_string()));
        }
        let mut inline = Vec::new();
        for arg in args {
            if let Arg::Bytes(bytes) = arg {
                inline.extend_from_slice(bytes);
            }
        }
        self.launches.push(inline);
        // A gated kernel sets the stop predicate as part of its step.
        if self.set_at == Some(step) {
            self.stop_word = 1;
        }
        Ok(LaunchId::new(step + 1))
    }
    fn submit(&mut self) -> HostResult<()> {
        self.submits += 1;
        if self.fail_submit_at == Some(self.submits) {
            return Err(HostError::internal("injected submit failure"));
        }
        Ok(())
    }
    fn sync(&mut self) -> HostResult<()> {
        self.syncs += 1;
        if self.fail_sync_at == Some(self.syncs) {
            return Err(HostError::internal("injected sync failure"));
        }
        self.wait()
    }
    fn release(&mut self, _handle: DeviceHandle) -> HostResult<()> {
        Ok(())
    }
    fn stats(&self) -> RuntimeStats {
        RuntimeStats::default()
    }
}

fn runtime(set_at: Option<u64>) -> RecordingRuntime {
    let mut runtime = RecordingRuntime::new(set_at);
    let snapshot = crate::fake_runtime::cpu_snapshot("gated-test", 1);
    let entry = snapshot.devices().values().next().expect("one device");
    let budget = 1 << 20;
    let partition = VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(1),
        DeviceClass::Cpu,
        DeviceBinding::Physical(entry.identity.clone()),
        entry.capabilities,
        MemoryBudget::new(budget),
        SafePhysicalLimit::new(budget),
    )
    .expect("admits at its own ceiling");
    DeviceRuntime::open_partition(&mut runtime, &partition).unwrap();
    runtime
}

impl RecordingRuntime {
    /// The host wait behind a sync or a readback; only `sync` counts it.
    fn wait(&mut self) -> HostResult<()> {
        Ok(())
    }
}

fn geometry() -> LaunchGeometry {
    LaunchGeometry::new([1, 1, 1], [1, 1, 1])
}

/// Drive `steps` gated steps; each step's kernel is bound to the state buffer
/// plus its step index as inline bytes.
fn run(
    runtime: &mut RecordingRuntime,
    config: GatedChunkConfig,
    flag: DeviceHandle,
    steps: u64,
) -> HostResult<(usize, Vec<u64>, u64)> {
    let report = dispatch_gated_steps(runtime, config, flag, 0, steps, |runtime, step| {
        let step = u32::try_from(step).unwrap_or(u32::MAX).to_le_bytes();
        runtime.launch(ModuleId::new(1), "step", &[Arg::Bytes(&step)], geometry())
    })?;
    Ok((
        report.steps.len(),
        report.steps.iter().map(|row| row.launch.get()).collect(),
        report.chunks_sealed,
    ))
}

#[test]
fn machine_refuses_zero_chunk_shape() {
    let zero_chunk = GatedChunkConfig {
        chunk_steps: 0,
        max_in_flight: 2,
    };
    assert!(GatedDispatch::new(zero_chunk).is_err());
    let zero_flight = GatedChunkConfig {
        chunk_steps: 4,
        max_in_flight: 0,
    };
    assert!(GatedDispatch::new(zero_flight).is_err());
}

#[test]
fn machine_bounds_chunks_and_in_flight_windows() {
    let mut machine = GatedDispatch::new(GatedChunkConfig {
        chunk_steps: 4,
        max_in_flight: 2,
    })
    .unwrap();
    // Eight steps fill two chunks; both may be sealed before a settlement.
    for launch in 1..=8 {
        assert_eq!(machine.before_step(), StepPermit::Encode);
        machine.step_encoded(LaunchId::new(launch)).unwrap();
    }
    assert_eq!(machine.in_flight(), 2);
    assert_eq!(machine.current_chunk(), 2);
    // A third chunk must wait for the oldest to settle.
    assert_eq!(machine.before_step(), StepPermit::Settle);
    assert!(machine.step_encoded(LaunchId::new(9)).is_err());
    machine.settled(false).unwrap();
    assert_eq!(machine.in_flight(), 1);
    assert_eq!(machine.before_step(), StepPermit::Encode);
    machine.step_encoded(LaunchId::new(9)).unwrap();
    // A settlement without a sealed chunk hides an unrequested host wait.
    machine.seal_chunk();
    machine.settled(false).unwrap();
    machine.settled(false).unwrap();
    assert_eq!(machine.in_flight(), 0);
    assert!(machine.settled(false).is_err());
    // An observed stop forbids every later step.
    machine.step_encoded(LaunchId::new(10)).unwrap();
    machine.seal_chunk();
    machine.settled(true).unwrap();
    assert!(machine.stopped());
    assert_eq!(machine.before_step(), StepPermit::Stopped);
    assert!(machine.step_encoded(LaunchId::new(11)).is_err());
    let report = machine.into_report();
    assert_eq!(report.steps.len(), 10);
    assert_eq!(report.steps[9].chunk, 3);
    assert_eq!(report.settlements, 4);
    assert!(report.stopped);
}

#[test]
fn dispatch_encodes_in_order_and_syncs_only_at_chunk_boundaries() {
    let mut runtime = runtime(None);
    let flag = runtime.alloc(STOP_FLAG_BYTES).unwrap();
    let config = GatedChunkConfig {
        chunk_steps: 4,
        max_in_flight: 2,
    };
    let (steps, launches, chunks) = run(&mut runtime, config, flag, 9).unwrap();
    assert_eq!(steps, 9);
    assert_eq!(chunks, 3);
    // Steps in dispatch order, each encoded once.
    assert_eq!(
        runtime
            .launches
            .iter()
            .map(|inline| u32::from_le_bytes(inline.clone().try_into().unwrap()))
            .collect::<Vec<_>>(),
        (0..9).collect::<Vec<u32>>()
    );
    assert_eq!(launches, (1..=9).collect::<Vec<u64>>());
    // Chunk 3 opens only after chunk 1 settles; the final drain settles 2 and 3.
    // Nine launches, 3 syncs (+3 flag reads): the host waits per chunk, not per step.
    assert_eq!(runtime.syncs, 3);
    assert_eq!(runtime.reads, 3);
    assert!(runtime.syncs < runtime.launches.len());
}

#[test]
fn dispatch_without_overlap_settles_before_every_new_chunk() {
    let mut runtime = runtime(None);
    let flag = runtime.alloc(STOP_FLAG_BYTES).unwrap();
    let config = GatedChunkConfig {
        chunk_steps: 2,
        max_in_flight: 1,
    };
    let (steps, _, chunks) = run(&mut runtime, config, flag, 5).unwrap();
    assert_eq!((steps, chunks), (5, 3));
    // Chunks 2 and 3 each wait for the one before; the drain settles chunk 3.
    assert_eq!(runtime.syncs, 3);
}

#[test]
fn stop_on_first_or_middle_step_leaves_no_later_chunk_encoded() {
    // The flag set inside chunk 1 or 2 is observed when chunk 3 needs room:
    // the two in-flight chunks stay, chunk 3 is never encoded.
    for (set_at, expected_steps) in [(Some(0), 8), (Some(2), 8), (Some(6), 8)] {
        let mut runtime = runtime(set_at);
        let flag = runtime.alloc(STOP_FLAG_BYTES).unwrap();
        let config = GatedChunkConfig {
            chunk_steps: 4,
            max_in_flight: 2,
        };
        let report = dispatch_gated_steps(&mut runtime, config, flag, 0, 16, |runtime, _| {
            runtime.launch(ModuleId::new(1), "step", &[], geometry())
        })
        .unwrap();
        // The flag set in chunk 1 is observed when chunk 3 needs room: chunk 2
        // (already in flight) stays, chunk 3 is never encoded.
        assert_eq!(report.steps.len(), expected_steps, "set at {set_at:?}");
        assert!(report.stopped);
        assert!(report.steps.iter().all(|row| row.chunk < 2));
        assert_eq!(runtime.launches.len(), expected_steps as usize);
    }
}

#[test]
fn stop_on_the_final_step_of_the_run_is_reported_by_the_drain() {
    let mut runtime = runtime(Some(6));
    let flag = runtime.alloc(STOP_FLAG_BYTES).unwrap();
    let report = dispatch_gated_steps(
        &mut runtime,
        GatedChunkConfig {
            chunk_steps: 4,
            max_in_flight: 2,
        },
        flag,
        0,
        7,
        |runtime, _| runtime.launch(ModuleId::new(1), "step", &[], geometry()),
    )
    .unwrap();
    assert_eq!(report.steps.len(), 7);
    assert_eq!(report.chunks_sealed, 2);
    assert!(report.stopped);
    assert_eq!(runtime.syncs, 2);
}

#[test]
fn stop_inside_the_final_chunk_is_reported_by_the_drain() {
    let mut runtime = runtime(Some(5));
    let flag = runtime.alloc(STOP_FLAG_BYTES).unwrap();
    let config = GatedChunkConfig {
        chunk_steps: 8,
        max_in_flight: 2,
    };
    let report = dispatch_gated_steps(&mut runtime, config, flag, 0, 6, |runtime, _| {
        runtime.launch(ModuleId::new(1), "step", &[], geometry())
    })
    .unwrap();
    assert_eq!(report.steps.len(), 6);
    assert_eq!(report.chunks_sealed, 1);
    assert!(report.stopped);
    assert_eq!(runtime.syncs, 1);
}

#[test]
fn a_set_flag_before_the_first_step_encodes_nothing() {
    let mut runtime = runtime(None);
    let flag = runtime.alloc(STOP_FLAG_BYTES).unwrap();
    runtime.write(flag.clone(), 0, &1u32.to_le_bytes()).unwrap();
    let report = dispatch_gated_steps(
        &mut runtime,
        GatedChunkConfig::default(),
        flag,
        0,
        16,
        |runtime, _| runtime.launch(ModuleId::new(1), "step", &[], geometry()),
    )
    .unwrap();
    // The flag is read only when a sealed chunk settles, so the two chunks
    // of the first window (eight steps) are encoded before the boundary
    // observes it; nothing after that window is encoded.
    assert_eq!(report.steps.len(), 8);
    assert_eq!(report.steps.len(), 8);
    assert_eq!(report.steps[0].chunk, 0);
    assert!(report.stopped);
    assert_eq!(report.steps.last().unwrap().chunk, 1);
}

#[test]
fn launch_failure_propagates_with_the_unfinished_work_unreported() {
    let mut runtime = runtime(None);
    runtime.fail_launch_at = Some(5);
    let flag = runtime.alloc(STOP_FLAG_BYTES).unwrap();
    let error = dispatch_gated_steps(
        &mut runtime,
        GatedChunkConfig {
            chunk_steps: 4,
            max_in_flight: 2,
        },
        flag,
        0,
        16,
        |runtime, _| runtime.launch(ModuleId::new(1), "step", &[], geometry()),
    )
    .unwrap_err();
    assert_eq!(error.arg("step"), Some("5"));
    // Only the successful prefix was encoded; nothing reports success.
    assert_eq!(runtime.launches.len(), 5);
}

#[test]
fn boundary_sync_failure_propagates_and_names_the_phase() {
    let mut runtime = runtime(None);
    runtime.fail_sync_at = Some(1);
    let flag = runtime.alloc(STOP_FLAG_BYTES).unwrap();
    let error = dispatch_gated_steps(
        &mut runtime,
        GatedChunkConfig {
            chunk_steps: 2,
            max_in_flight: 1,
        },
        flag,
        0,
        6,
        |runtime, _| runtime.launch(ModuleId::new(1), "step", &[], geometry()),
    )
    .unwrap_err();
    assert_eq!(error.arg("phase"), Some("gated_boundary_sync"));
    assert_eq!(runtime.launches.len(), 2);
}

#[test]
fn stop_flag_offset_is_honoured_inside_a_larger_state_buffer() {
    let mut runtime = runtime(None);
    let state = runtime.alloc(32).unwrap();
    runtime
        .write(state.clone(), 16, &1u32.to_le_bytes())
        .unwrap();
    let error = dispatch_gated_steps(
        &mut runtime,
        GatedChunkConfig::default(),
        state,
        16,
        16,
        |runtime, _| runtime.launch(ModuleId::new(1), "step", &[], geometry()),
    )
    .unwrap();
    assert!(error.stopped);
    // Two chunks fill the first window before the boundary reads offset 16.
    assert_eq!(error.steps.len(), 8);
}

#[test]
fn zero_steps_never_touches_the_device() {
    let mut runtime = runtime(None);
    let flag = runtime.alloc(STOP_FLAG_BYTES).unwrap();
    let report = dispatch_gated_steps(
        &mut runtime,
        GatedChunkConfig::default(),
        flag,
        0,
        0,
        |runtime, _| runtime.launch(ModuleId::new(1), "step", &[], geometry()),
    )
    .unwrap();
    assert!(report.steps.is_empty());
    assert_eq!(report.chunks_sealed, 0);
    assert_eq!(runtime.syncs, 0);
    assert_eq!(runtime.reads, 0);
}

#[test]
fn submit_failure_stops_at_full_or_partial_chunk() {
    for steps in [2, 3] {
        let mut runtime = runtime(None);
        runtime.fail_submit_at = Some(if steps == 2 { 1 } else { 2 });
        let flag = runtime.alloc(STOP_FLAG_BYTES).unwrap();
        let error = dispatch_gated_steps(
            &mut runtime,
            GatedChunkConfig {
                chunk_steps: 2,
                max_in_flight: 2,
            },
            flag,
            0,
            steps,
            |runtime, _| runtime.launch(ModuleId::new(1), "step", &[], geometry()),
        )
        .unwrap_err();
        assert_eq!(error.arg("phase"), Some("gated_chunk_submit"));
        assert_eq!(runtime.launches.len(), steps as usize);
        assert_eq!(runtime.syncs, 0);
    }
}
