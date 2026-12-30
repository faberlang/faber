use super::*;
use crate::backend::{DeviceBackend, DeviceClass};
use crate::device_handle::DeviceHandle;
use crate::discovery::DeviceDiscoverySnapshot;
use crate::error::{
    E_DEVICE_INVALID_HANDLE, E_DEVICE_KERNEL_FAULT, E_DEVICE_OUT_OF_MEMORY, E_INVALID_ARGS,
};
use crate::fake_runtime::{FakeRuntime, cpu_snapshot, metal_snapshot};
use crate::partition::{MemoryBudget, VirtualDevice};
use crate::runtime::{
    Arg, BUFFER_BINDING_ALIGNMENT_BYTES, DeviceRuntime, InlineWord, LaunchGeometry, LaunchId,
    MappedRegion, ModuleId, PartitionBinding, PartitionOperation, RuntimeStats, StreamEvent,
};
use crate::stream::{Ring, StreamHostInputs};
use std::sync::{Arc, Mutex};

#[path = "session_backing_test.rs"]
mod backing;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failure {
    ModuleLoad,
    Alloc,
    CopyIn,
    Launch,
    Configure,
    Sync,
    Readback,
    Completion,
}

/// Shared, armable one-shot fault: the test arms it after setup so the
/// failing operation is the one under test, and it fires exactly once.
#[derive(Clone, Debug)]
struct WindowedCall {
    module: u64,
    args: Vec<Option<u64>>,
}

#[derive(Default)]
struct RuntimeObservations {
    module_ids: Vec<u64>,
    buffer_ids: Vec<u64>,
    windowed_calls: Vec<WindowedCall>,
    completions: usize,
    reads: usize,
    fatal_read_at: Option<usize>,
    recoverable_read_at: Option<usize>,
    completion_errors: Vec<(usize, HostError)>,
    pending_async: bool,
    pending_bytes: BTreeMap<crate::runtime::ReadbackToken, Vec<u8>>,
    launch_inline_bytes: Vec<Vec<Vec<u8>>>,
}

#[derive(Clone, Default)]
struct Injector(
    Arc<Mutex<Option<(Failure, HostError)>>>,
    Arc<Mutex<RuntimeObservations>>,
);

impl Injector {
    fn arm(&self, stage: Failure, error: HostError) {
        *self.0.lock().unwrap() = Some((stage, error));
    }

    fn fire(&self, stage: Failure) -> HostResult<()> {
        let mut armed = self.0.lock().unwrap();
        if matches!(&*armed, Some((armed_stage, _)) if *armed_stage == stage) {
            let (_, error) = armed.take().expect("armed checked above");
            Err(error)
        } else {
            Ok(())
        }
    }
}

struct InjectingRuntime {
    inner: FakeRuntime,
    injector: Injector,
    next_event: u64,
}

impl DeviceRuntime for InjectingRuntime {
    fn class(&self) -> DeviceClass {
        self.inner.class()
    }
    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        self.inner.discover()
    }
    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        self.inner.open_partition(partition)
    }
    fn compile(&mut self, source: &ModuleSource) -> HostResult<ModuleId> {
        self.injector.fire(Failure::ModuleLoad)?;
        let module = self.inner.compile(source)?;
        self.injector
            .1
            .lock()
            .unwrap()
            .module_ids
            .push(module.get());
        Ok(module)
    }
    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        self.injector.fire(Failure::Alloc)?;
        let buffer = self.inner.alloc(len_bytes)?;
        self.injector.1.lock().unwrap().buffer_ids.push(buffer.id);
        Ok(buffer)
    }
    fn wrap_mapped(&mut self, region: &MappedRegion) -> HostResult<DeviceHandle> {
        self.inner.wrap_mapped(region)
    }
    fn write(&mut self, buffer: DeviceHandle, offset_bytes: u64, bytes: &[u8]) -> HostResult<()> {
        self.injector.fire(Failure::CopyIn)?;
        self.inner.write(buffer, offset_bytes, bytes)
    }
    fn read(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<Vec<u8>> {
        self.injector.fire(Failure::Readback)?;
        {
            let mut observations = self.injector.1.lock().unwrap();
            observations.reads += 1;
            if observations.recoverable_read_at == Some(observations.reads) {
                return Err(
                    HostError::invalid_args("submission rejected").with_arg("stage", "submission")
                );
            }
            if observations.fatal_read_at == Some(observations.reads) {
                return Err(HostError::internal("submission failed"));
            }
        }
        self.inner.read(buffer, offset_bytes, len_bytes)
    }
    fn read_async(
        &mut self,
        buffer: DeviceHandle,
        offset: u64,
        len: u64,
    ) -> HostResult<crate::runtime::AsyncReadback> {
        let bytes = self.read(buffer, offset, len)?;
        let mut observations = self.injector.1.lock().unwrap();
        if !observations.pending_async {
            return Ok(crate::runtime::AsyncReadback::completed(bytes));
        }
        let readback = crate::runtime::AsyncReadback::pending()?;
        observations
            .pending_bytes
            .insert(readback.token().unwrap(), bytes);
        Ok(readback)
    }
    fn complete_readback(
        &mut self,
        readback: crate::runtime::AsyncReadback,
    ) -> HostResult<Vec<u8>> {
        {
            let mut observations = self.injector.1.lock().unwrap();
            observations.completions += 1;
            let count = observations.completions;
            if let Some(index) = observations
                .completion_errors
                .iter()
                .position(|(at, _)| *at == count)
            {
                return Err(observations.completion_errors.remove(index).1);
            }
        }
        self.injector.fire(Failure::Completion)?;
        if let Some(token) = readback.token() {
            return self
                .injector
                .1
                .lock()
                .unwrap()
                .pending_bytes
                .remove(&token)
                .ok_or_else(|| HostError::device_invalid_handle("unknown readback"));
        }
        readback
            .into_completed()
            .ok_or_else(|| HostError::internal("expected completed readback"))
    }
    fn launch(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        self.injector.fire(Failure::Launch)?;
        self.injector.1.lock().unwrap().launch_inline_bytes.push(
            args.iter()
                .filter_map(|arg| match arg {
                    Arg::Bytes(bytes) => Some(bytes.to_vec()),
                    _ => None,
                })
                .collect(),
        );
        self.inner.launch(module, entry, args, geometry)
    }
    fn launch_windowed(
        &mut self,
        _module: ModuleId,
        _entry: &str,
        args: &[Arg<'_>],
        _geometry: LaunchGeometry,
        _window: &crate::runtime::LaunchWindow,
    ) -> HostResult<LaunchId> {
        self.injector.fire(Failure::Launch)?;
        self.injector
            .1
            .lock()
            .unwrap()
            .windowed_calls
            .push(WindowedCall {
                module: _module.get(),
                args: args
                    .iter()
                    .map(|arg| match arg {
                        Arg::Buffer { id, .. } => Some(*id),
                        Arg::Bytes(_) => None,
                    })
                    .collect(),
            });
        Ok(LaunchId::new(1))
    }
    fn record_event(&mut self) -> HostResult<StreamEvent> {
        self.next_event += 1;
        Ok(StreamEvent(self.next_event))
    }
    fn wait_event(&mut self, _event: StreamEvent) -> HostResult<()> {
        Ok(())
    }
    fn configure_partitioned_launch(
        &mut self,
        module: ModuleId,
        entry: &str,
        operation: crate::runtime::PartitionOperation,
    ) -> HostResult<()> {
        self.injector.fire(Failure::Configure)?;
        self.inner
            .configure_partitioned_launch(module, entry, operation)
    }
    fn sync(&mut self) -> HostResult<()> {
        self.injector.fire(Failure::Sync)?;
        self.inner.sync()
    }
    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        self.inner.release(handle)
    }
    fn stats(&self) -> RuntimeStats {
        self.inner.stats()
    }
}

fn session_over(inner: FakeRuntime, class: DeviceClass) -> (DeviceSession, Injector) {
    let injector = Injector::default();
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(InjectingRuntime {
        inner,
        injector: injector.clone(),
        next_event: 0,
    }));
    let session = DeviceSession::open(
        &mut registry,
        DeviceSelection::Class(class),
        MemoryBudget::new(64),
    )
    .expect("admission succeeds");
    (session, injector)
}

fn session() -> (DeviceSession, Injector) {
    session_over(
        FakeRuntime::new(DeviceBackend::Metal, metal_snapshot("session-test")),
        DeviceClass::Backend(DeviceBackend::Metal),
    )
}

fn image() -> ModuleSource {
    ModuleSource::new(b"module".to_vec(), vec!["run".into()])
}

fn geometry() -> LaunchGeometry {
    LaunchGeometry::new([1, 1, 1], [1, 1, 1])
}

/// A session with one module and one resident buffer holding `[1, 2, 3]`.
fn resident_session() -> (DeviceSession, Injector, SessionHandle, SessionHandle) {
    let (mut session, injector) = session();
    let module = session.compile(&image()).unwrap();
    let resident = session.alloc(8).unwrap();
    session.write(resident, 0, &[1, 2, 3]).unwrap();
    (session, injector, module, resident)
}

/// Run the operation `stage` names, against the module and a buffer.
fn run_stage(
    session: &mut DeviceSession,
    stage: Failure,
    module: SessionHandle,
    buffer: SessionHandle,
) -> HostResult<()> {
    match stage {
        Failure::ModuleLoad => session.compile(&image()).map(|_| ()),
        Failure::Alloc => session.alloc(8).map(|_| ()),
        Failure::CopyIn => session.write(buffer, 0, &[1]),
        Failure::Launch => session.launch(module, "run", &[], geometry()).map(|_| ()),
        Failure::Configure => session.configure_partitioned_launch(
            module,
            "run",
            crate::runtime::PartitionOperation::CompletedStage {
                producer_entry: "run".into(),
            },
        ),
        Failure::Sync => session.sync(),
        Failure::Readback => session.read(buffer, 0, 1).map(|_| ()),
        Failure::Completion => unreachable!("only used by chunked read tests"),
    }
}

const STAGES: [Failure; 7] = [
    Failure::ModuleLoad,
    Failure::Alloc,
    Failure::CopyIn,
    Failure::Launch,
    Failure::Configure,
    Failure::Sync,
    Failure::Readback,
];

/// A recoverable error of the kind each stage can plausibly raise.
fn recoverable_error(stage: Failure) -> HostError {
    match stage {
        Failure::Alloc => HostError::device_out_of_memory(8, 4),
        Failure::Launch | Failure::Sync | Failure::Configure => {
            HostError::device_kernel_fault("injected kernel fault", vec![LaunchId::new(1)])
        }
        Failure::ModuleLoad | Failure::CopyIn | Failure::Readback | Failure::Completion => {
            HostError::invalid_args("injected rejected request")
        }
    }
}

#[test]
fn session_ids_are_opaque_and_teardown_releases_all_handles() {
    let (mut session, _injector) = session();
    assert!(!session.is_closed());
    let module = session.compile(&image()).unwrap();
    let buffer = session.alloc(8).unwrap();
    assert_ne!(module.id(), buffer.id());
    session.write(buffer, 0, &[1, 2, 3]).unwrap();
    assert_eq!(session.read(buffer, 0, 3).unwrap(), [1, 2, 3]);
    session
        .launch(
            module,
            "run",
            &[Arg::Buffer {
                id: buffer.id(),
                offset_bytes: 0,
                span_bytes: 8,
            }],
            geometry(),
        )
        .unwrap();
    session.sync().unwrap();
    assert_eq!(session.stats().blocking_wait_count, 2);
    session.teardown().unwrap();
    assert!(session.is_closed());
    assert_eq!(session.live_handle_count(), 0);
    assert_eq!(session.stats().live_modules, 0);
    assert_eq!(session.stats().live_buffers, 0);
}

#[test]
fn stream_lanes_translates_module_and_non_window_buffer_handles() {
    let (mut session, injector) = session();
    // Make the opaque namespace visibly distinct from the fake runtime's ids.
    session.next_handle = 50;
    let _first_module = session.compile(&image()).unwrap();
    let module = session.compile(&image()).unwrap();
    let non_window = session.alloc(16).unwrap();
    let windowed = session.alloc(16).unwrap();
    let host_bytes = [1, 2, 3, 4];
    let host_buffers = [(1, host_bytes.as_slice())];
    let host_inputs = StreamHostInputs {
        buffers: &host_buffers,
    };
    let range = [0_u8; 8];
    let args = [
        Arg::Buffer {
            id: non_window.id(),
            offset_bytes: 0,
            span_bytes: 16,
        },
        Arg::Buffer {
            id: windowed.id(),
            offset_bytes: 0,
            span_bytes: 16,
        },
        Arg::Bytes(&range),
    ];
    let operation = PartitionOperation::Lanes {
        lanes: 1,
        bindings: vec![PartitionBinding {
            argument: 1,
            origin_argument: None,
            element_bytes: 4,
            elements: 1,
            read_offsets: None,
            written: false,
        }],
        fault_binding: None,
    };
    let mut ring = Ring::new(1, 0);

    let outcome = session
        .stream_lanes(
            module,
            "run",
            &args,
            geometry(),
            InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
            &operation,
            4,
            host_inputs,
            &mut ring,
        )
        .unwrap();
    assert_eq!(outcome.calls, 1);

    let observations = injector.1.lock().unwrap();
    let call = observations.windowed_calls.first().unwrap();
    let runtime_module = observations.module_ids[0];
    let runtime_buffer = observations.buffer_ids[0];
    assert_eq!(call.module, runtime_module);
    assert_ne!(call.module, module.id());
    assert_eq!(call.args[0], Some(runtime_buffer));
    assert_ne!(call.args[0], Some(non_window.id()));
    assert_eq!(call.args[2], None);
}

#[test]
fn stream_lanes_passes_windowed_placeholder_handles_through() {
    let (mut session, _injector) = session();
    let module = session.compile(&image()).unwrap();
    let host_bytes = [0_u8; 4];
    let host_buffers = [(0, host_bytes.as_slice())];
    let host_inputs = StreamHostInputs {
        buffers: &host_buffers,
    };
    let range = [0_u8; 8];
    // The windowed binding's handle is a dispatcher placeholder: no session
    // buffer backs it, and the executor replaces it with a ring allocation.
    let args = [
        Arg::Buffer {
            id: u64::MAX,
            offset_bytes: 0,
            span_bytes: 4,
        },
        Arg::Bytes(&range),
    ];
    let operation = PartitionOperation::Lanes {
        lanes: 1,
        bindings: vec![PartitionBinding {
            argument: 0,
            origin_argument: None,
            element_bytes: 4,
            elements: 1,
            read_offsets: None,
            written: false,
        }],
        fault_binding: None,
    };
    let mut ring = Ring::new(1, 0);

    let outcome = session
        .stream_lanes(
            module,
            "run",
            &args,
            geometry(),
            InlineWord {
                argument: 1,
                offset_bytes: 0,
            },
            &operation,
            4,
            host_inputs,
            &mut ring,
        )
        .unwrap();
    assert_eq!(outcome.calls, 1);
}

#[test]
fn stream_lanes_refuses_unknown_non_window_handle_even_with_a_placeholder() {
    let (mut session, _injector) = session();
    let module = session.compile(&image()).unwrap();
    let range = [0_u8; 8];
    let args = [
        Arg::Buffer {
            id: u64::MAX,
            offset_bytes: 0,
            span_bytes: 4,
        },
        Arg::Buffer {
            id: u64::MAX,
            offset_bytes: 0,
            span_bytes: 4,
        },
        Arg::Bytes(&range),
    ];
    let operation = PartitionOperation::Lanes {
        lanes: 1,
        bindings: vec![PartitionBinding {
            argument: 0,
            origin_argument: None,
            element_bytes: 4,
            elements: 1,
            read_offsets: None,
            written: false,
        }],
        fault_binding: None,
    };
    let mut ring = Ring::new(1, 0);
    let error = session
        .stream_lanes(
            module,
            "run",
            &args,
            geometry(),
            InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
            &operation,
            4,
            StreamHostInputs::default(),
            &mut ring,
        )
        .unwrap_err();
    assert_eq!(error.code, E_DEVICE_INVALID_HANDLE);
    assert_eq!(session.live_handle_count(), 1);
}

#[test]
fn stream_lanes_refuses_unknown_session_handles_with_structured_errors() {
    let (mut session, _injector) = session();
    let module = session.compile(&image()).unwrap();
    let buffer = session.alloc(16).unwrap();
    let operation = PartitionOperation::Lanes {
        lanes: 0,
        bindings: Vec::new(),
        fault_binding: None,
    };
    let mut ring = Ring::new(1, 0);

    let error = session
        .stream_lanes(
            SessionHandle(u64::MAX),
            "run",
            &[],
            geometry(),
            InlineWord {
                argument: 0,
                offset_bytes: 0,
            },
            &operation,
            4,
            StreamHostInputs::default(),
            &mut ring,
        )
        .unwrap_err();
    assert_eq!(error.code, E_DEVICE_INVALID_HANDLE);

    let invalid_buffer = [Arg::Buffer {
        id: u64::MAX,
        offset_bytes: 0,
        span_bytes: 16,
    }];
    let error = session
        .stream_lanes(
            module,
            "run",
            &invalid_buffer,
            geometry(),
            InlineWord {
                argument: 0,
                offset_bytes: 0,
            },
            &operation,
            4,
            StreamHostInputs::default(),
            &mut ring,
        )
        .unwrap_err();
    assert_eq!(error.code, E_DEVICE_INVALID_HANDLE);
    assert_eq!(session.live_handle_count(), 2);
    assert_eq!(session.read(buffer, 0, 1).unwrap(), [0]);
}

#[test]
fn fatal_stream_lanes_error_closes_the_session() {
    let (mut session, injector, module, resident) = resident_session();
    injector.arm(
        Failure::Launch,
        HostError::internal("injected windowed launch failure"),
    );
    let host_bytes = [1, 2, 3, 4];
    let host_buffers = [(0, host_bytes.as_slice())];
    let range = [0_u8; 8];
    let args = [
        Arg::Buffer {
            id: resident.id(),
            offset_bytes: 0,
            span_bytes: 8,
        },
        Arg::Bytes(&range),
    ];
    let operation = PartitionOperation::Lanes {
        lanes: 1,
        bindings: vec![PartitionBinding {
            argument: 0,
            origin_argument: None,
            element_bytes: 4,
            elements: 1,
            read_offsets: None,
            written: false,
        }],
        fault_binding: None,
    };
    let mut ring = Ring::new(1, 0);
    let error = session
        .stream_lanes(
            module,
            "run",
            &args,
            geometry(),
            InlineWord {
                argument: 1,
                offset_bytes: 0,
            },
            &operation,
            4,
            StreamHostInputs {
                buffers: &host_buffers,
            },
            &mut ring,
        )
        .unwrap_err();
    assert_eq!(error.code, "E_INTERNAL");
    assert_eq!(session.live_handle_count(), 0);
    assert_eq!(session.stats().live_modules, 0);
    assert_eq!(session.stats().live_buffers, 0);
}

#[test]
fn read_chunked_hands_every_piece_to_the_sink_in_order() {
    let (mut session, _injector) = session();
    let buffer = session.alloc(16).unwrap();
    session
        .write(buffer, 0, &(0..16).collect::<Vec<u8>>())
        .unwrap();
    let mut pieces = Vec::new();
    session
        .read_chunked(buffer, 4, 10, 4, |offset, bytes| {
            pieces.push((offset, bytes.to_vec()));
        })
        .unwrap();
    assert_eq!(
        pieces,
        [
            (4, vec![4, 5, 6, 7]),
            (8, vec![8, 9, 10, 11]),
            (12, vec![12, 13]),
        ],
        "whole pieces in order, then the remainder at its own offset"
    );

    // A zero chunk reads the range as one piece.
    let mut whole = Vec::new();
    session
        .read_chunked(buffer, 2, 6, 0, |offset, bytes| {
            whole.push((offset, bytes.to_vec()));
        })
        .unwrap();
    assert_eq!(whole, [(2, vec![2, 3, 4, 5, 6, 7])]);

    // An empty range completes without a read.
    let mut none = Vec::new();
    session
        .read_chunked(buffer, 4, 0, 4, |offset, bytes| {
            none.push((offset, bytes.to_vec()));
        })
        .unwrap();
    assert!(none.is_empty());
    assert_eq!(session.stats().live_buffers, 1);
}

#[test]
fn read_chunked_drains_after_fatal_completion_and_rejects_overflow() {
    let (mut session, injector) = session();
    let buffer = session.alloc(16).unwrap();
    let error = session
        .read_chunked(buffer, u64::MAX - 1, 4, 2, |_, _| panic!("overflow"))
        .unwrap_err();
    assert_eq!(error.code, E_INVALID_ARGS);
    assert_eq!(injector.1.lock().unwrap().completions, 0);

    injector.arm(
        Failure::Completion,
        HostError::internal("completion failed"),
    );
    let mut delivered = 0;
    let error = session
        .read_chunked(buffer, 0, 12, 4, |_, _| delivered += 1)
        .unwrap_err();
    assert_eq!(error.code, "E_INTERNAL");
    assert_eq!(delivered, 0);
    assert_eq!(injector.1.lock().unwrap().completions, 3);
    assert_eq!(session.live_handle_count(), 0);
}

#[test]
fn read_chunked_drains_before_teardown_on_fatal_submission() {
    let (mut session, injector) = session();
    let buffer = session.alloc(16).unwrap();
    injector.1.lock().unwrap().fatal_read_at = Some(3);
    let error = session
        .read_chunked(buffer, 0, 16, 4, |_, _| panic!("submission failed"))
        .unwrap_err();
    assert_eq!(error.code, "E_INTERNAL");
    assert_eq!(injector.1.lock().unwrap().completions, 2);
    assert_eq!(session.live_handle_count(), 0);
}

#[test]
fn read_chunked_returns_fatal_drain_error_after_recoverable_submission() {
    let (mut session, injector) = session();
    let buffer = session.alloc(16).unwrap();
    {
        let mut observations = injector.1.lock().unwrap();
        observations.recoverable_read_at = Some(3);
        observations
            .completion_errors
            .push((1, HostError::internal("drain failed")));
    }
    let error = session
        .read_chunked(buffer, 0, 16, 4, |_, _| panic!("submission failed"))
        .unwrap_err();
    assert_eq!(error.code, "E_INTERNAL");
    assert_eq!(injector.1.lock().unwrap().completions, 2);
    assert_eq!(session.live_handle_count(), 0);
    assert_eq!(
        session.read(buffer, 0, 1).unwrap_err().code,
        E_DEVICE_INVALID_HANDLE
    );
}

#[test]
fn read_chunked_returns_fatal_drain_error_after_recoverable_completion() {
    let (mut session, injector) = session();
    let buffer = session.alloc(16).unwrap();
    {
        let mut observations = injector.1.lock().unwrap();
        observations
            .completion_errors
            .push((1, HostError::invalid_args("completion rejected")));
        observations
            .completion_errors
            .push((2, HostError::internal("drain failed")));
    }
    let error = session
        .read_chunked(buffer, 0, 16, 4, |_, _| panic!("completion failed"))
        .unwrap_err();
    assert_eq!(error.code, "E_INTERNAL");
    assert_eq!(injector.1.lock().unwrap().completions, 4);
    assert_eq!(session.live_handle_count(), 0);
    assert_eq!(
        session.read(buffer, 0, 1).unwrap_err().code,
        E_DEVICE_INVALID_HANDLE
    );
}

#[test]
fn read_chunked_recoverable_drain_errors_leave_session_open() {
    let (mut session, injector) = session();
    let buffer = session.alloc(16).unwrap();
    {
        let mut observations = injector.1.lock().unwrap();
        observations.recoverable_read_at = Some(3);
        observations
            .completion_errors
            .push((1, HostError::invalid_args("drain rejected")));
    }
    let error = session
        .read_chunked(buffer, 0, 16, 4, |_, _| panic!("submission failed"))
        .unwrap_err();
    assert_eq!(error.code, E_INVALID_ARGS);
    assert!(error.has_arg("stage", "submission"));
    assert_eq!(injector.1.lock().unwrap().completions, 2);
    assert_eq!(session.read(buffer, 0, 1).unwrap(), [0]);
}

#[test]
fn write_async_forwards_to_the_runtime_and_lands_at_the_offset() {
    let (mut session, _injector) = session();
    let buffer = session.alloc(16).unwrap();
    session.write_async(buffer, 0, &[1, 2]).unwrap();
    session.write_async(buffer, 8, &[3, 4]).unwrap();
    assert_eq!(session.read(buffer, 0, 2).unwrap(), [1, 2]);
    assert_eq!(session.read(buffer, 8, 2).unwrap(), [3, 4]);
    assert_eq!(session.stats().live_buffers, 1);
}

/// Pins the failure rule for **fatal** errors (this test formerly pinned
/// "any error tears the session down"; the rule is now fatal-only, see
/// `recoverable_runtime_failures_leave_the_session_and_buffers_intact`):
/// an `E_INTERNAL` fault at any stage releases every handle, closes the
/// session, and invalidates every earlier handle.
#[test]
fn fatal_runtime_failures_release_every_registered_handle() {
    for stage in STAGES {
        let (mut session, injector, module, resident) = resident_session();
        injector.arm(
            stage,
            HostError::internal(format!("injected {stage:?} failure")),
        );

        let error = run_stage(&mut session, stage, module, resident)
            .expect_err(&format!("{stage:?} must fail"));
        assert_eq!(error.code, "E_INTERNAL", "{stage:?}");
        assert!(!error.is_recoverable(), "{stage:?}");
        assert!(
            session.is_closed(),
            "{stage:?}: fatal failure closes the session"
        );

        assert_eq!(
            session.live_handle_count(),
            0,
            "{stage:?} must clear opaque registry"
        );
        assert_eq!(
            session.stats().live_modules,
            0,
            "{stage:?} must release modules"
        );
        assert_eq!(
            session.stats().live_buffers,
            0,
            "{stage:?} must release buffers"
        );

        // The session is closed and every earlier handle is invalid.
        assert_eq!(
            session.read(resident, 0, 3).unwrap_err().code,
            E_DEVICE_INVALID_HANDLE,
            "{stage:?}: a fatal fault invalidates earlier handles"
        );
        assert_eq!(
            session.alloc(8).unwrap_err().code,
            E_DEVICE_INVALID_HANDLE,
            "{stage:?}: a fatal fault closes the session"
        );
        session.teardown().unwrap();
    }
}

/// Pins the failure rule for **recoverable** errors (campaign rules 9 and
/// 13.3): a recoverable error at any stage is returned to the caller, the
/// session stays open, and the resident buffer and module are untouched and
/// still readable and launchable.
#[test]
fn recoverable_runtime_failures_leave_the_session_and_buffers_intact() {
    for stage in STAGES {
        let (mut session, injector, module, resident) = resident_session();
        let error = recoverable_error(stage);
        assert!(
            error.is_recoverable(),
            "{stage:?} fixture must be recoverable"
        );
        injector.arm(stage, error.clone());

        let got = run_stage(&mut session, stage, module, resident)
            .expect_err(&format!("{stage:?} must fail"));
        assert_eq!(got, error, "{stage:?} returns the runtime's own error");
        assert!(
            !session.is_closed(),
            "{stage:?}: recoverable failure keeps the session open"
        );

        assert_eq!(
            session.live_handle_count(),
            2,
            "{stage:?} keeps both handles"
        );
        assert_eq!(
            session.stats().live_buffers,
            1,
            "{stage:?} keeps the buffer"
        );
        assert_eq!(
            session.stats().live_modules,
            1,
            "{stage:?} keeps the module"
        );
        assert_eq!(
            session.read(resident, 0, 3).unwrap(),
            [1, 2, 3],
            "{stage:?}: the resident buffer is still readable"
        );

        // The session is still usable for every operation.
        let extra = session.alloc(8).unwrap();
        session.write(extra, 0, &[9]).unwrap();
        session.launch(module, "run", &[], geometry()).unwrap();
        session.sync().unwrap();
        session.release(extra).unwrap();
        session.teardown().unwrap();
    }
}

/// A real (not injected) out-of-memory: the second allocation exceeds the
/// 64-byte budget and fails recoverably; the first buffer survives and the
/// budget still serves a smaller allocation.
#[test]
fn recoverable_out_of_memory_leaves_resident_buffers_readable() {
    let (mut session, _injector) = session();
    let first = session.alloc(48).unwrap();
    session.write(first, 0, &[7, 8, 9]).unwrap();

    let error = session.alloc(48).unwrap_err();
    assert_eq!(error.code, E_DEVICE_OUT_OF_MEMORY);
    assert!(error.retryable);

    assert_eq!(session.live_handle_count(), 1);
    assert_eq!(session.read(first, 0, 3).unwrap(), [7, 8, 9]);
    let smaller = session.alloc(8).unwrap();
    assert_ne!(smaller.id(), first.id());
    assert_eq!(session.stats().live_buffers, 2);
}

/// A kernel fault delivered at `sync` is attributed to its launch ids and
/// leaves resident data readable; a later `sync` succeeds.
#[test]
fn recoverable_kernel_fault_at_sync_keeps_resident_data() {
    let (mut session, injector, module, resident) = resident_session();
    let launch = session.launch(module, "run", &[], geometry()).unwrap();
    injector.arm(
        Failure::Sync,
        HostError::device_kernel_fault("lane 3 out of range", vec![launch]),
    );

    let error = session.sync().unwrap_err();
    assert_eq!(error.code, E_DEVICE_KERNEL_FAULT);
    assert_eq!(error.launch_ids, vec![launch]);

    assert_eq!(session.read(resident, 0, 3).unwrap(), [1, 2, 3]);
    session.sync().unwrap();
}

/// Naming a released or unknown session handle is the caller's error: it is
/// recoverable and costs the session nothing.
#[test]
fn invalid_session_handle_is_recoverable() {
    let (mut session, _injector, module, resident) = resident_session();
    let extra = session.alloc(8).unwrap();
    session.release(extra).unwrap();

    for result in [
        session.read(extra, 0, 1).map(|_| ()),
        session.write(extra, 0, &[1]),
        session.release(extra),
        session.launch(extra, "run", &[], geometry()).map(|_| ()),
    ] {
        assert_eq!(result.unwrap_err().code, E_DEVICE_INVALID_HANDLE);
    }
    assert_eq!(session.live_handle_count(), 2);
    assert_eq!(session.read(resident, 0, 3).unwrap(), [1, 2, 3]);
    session.launch(module, "run", &[], geometry()).unwrap();
}

/// A session over a CPU-class runtime obeys the same failure rule and its
/// module and buffer handles carry the cpu class.
#[test]
fn cpu_class_session_obeys_the_same_failure_rule() {
    let (mut session, injector) = session_over(
        FakeRuntime::new(DeviceClass::Cpu, cpu_snapshot("cpu-session-test", 4)),
        DeviceClass::Cpu,
    );
    let module = session.compile(&image()).unwrap();
    let resident = session.alloc(8).unwrap();
    session.write(resident, 0, &[4, 5]).unwrap();

    injector.arm(Failure::Alloc, HostError::device_out_of_memory(8, 4));
    assert!(session.alloc(8).is_err());
    assert_eq!(session.read(resident, 0, 2).unwrap(), [4, 5]);

    injector.arm(Failure::Launch, HostError::internal("worker pool lost"));
    assert!(session.launch(module, "run", &[], geometry()).is_err());
    assert_eq!(session.live_handle_count(), 0);
    assert_eq!(
        session.read(resident, 0, 2).unwrap_err().code,
        E_DEVICE_INVALID_HANDLE
    );
}

#[test]
fn failed_admission_fails_closed() {
    let mut registry = DeviceRegistry::new();
    let error =
        match DeviceSession::open(&mut registry, DeviceSelection::Auto, MemoryBudget::new(8)) {
            Ok(_) => panic!("empty registry must fail closed"),
            Err(error) => error,
        };
    assert_eq!(error.code, "E_DEVICE_NONE_ADMITTED");
}

// -- the 16-byte buffer-binding invariant (P6) --

fn bind(buffer: SessionHandle, offset_bytes: u64) -> Arg<'static> {
    Arg::Buffer {
        id: buffer.id(),
        offset_bytes,
        span_bytes: 8,
    }
}

/// A misaligned device access is an asynchronous fault that loses the context, so
/// the session refuses it before anything is encoded. Proven by arming a one-shot
/// runtime failure: if the runtime had seen the refused launch it would have
/// consumed it.
#[test]
fn a_misaligned_buffer_offset_is_refused_before_the_runtime_sees_it() {
    let (mut session, injector) = session();
    let module = session.compile(&image()).unwrap();
    let buffer = session.alloc(64).unwrap();
    injector.arm(
        Failure::Launch,
        HostError::device_kernel_fault("armed", Vec::new()),
    );

    for misaligned in [1, 4, 8, 12, 15, 17, 31] {
        let error = session
            .launch(module, "run", &[bind(buffer, misaligned)], geometry())
            .unwrap_err();
        assert_eq!(error.code, E_INVALID_ARGS, "offset {misaligned}");
        assert!(error.is_recoverable(), "a refusal leaves the session open");
    }
    // The armed failure is still waiting: the runtime never saw those launches.
    let error = session
        .launch(module, "run", &[bind(buffer, 0)], geometry())
        .unwrap_err();
    assert_eq!(error.code, E_DEVICE_KERNEL_FAULT);
}

#[test]
fn every_multiple_of_the_alignment_is_admitted() {
    let (mut session, _injector) = session();
    let module = session.compile(&image()).unwrap();
    let buffer = session.alloc(64).unwrap();
    for offset in (0..=48).step_by(usize::try_from(BUFFER_BINDING_ALIGNMENT_BYTES).unwrap()) {
        session
            .launch(module, "run", &[bind(buffer, offset)], geometry())
            .unwrap_or_else(|error| panic!("offset {offset}: {error:?}"));
    }
}

/// The refusal does not close the session, and inline bytes carry no alignment
/// requirement (they are copied into the argument buffer, not bound).
#[test]
fn a_refused_binding_leaves_the_session_usable_and_inline_bytes_are_unconstrained() {
    let (mut session, _injector) = session();
    let module = session.compile(&image()).unwrap();
    let buffer = session.alloc(64).unwrap();
    session.write(buffer, 0, &[7]).unwrap();
    assert!(
        session
            .launch(module, "run", &[bind(buffer, 4)], geometry())
            .is_err()
    );
    session
        .launch(
            module,
            "run",
            &[bind(buffer, 16), Arg::Bytes(&[1, 2, 3])],
            geometry(),
        )
        .unwrap();
    session.sync().unwrap();
    assert_eq!(session.read(buffer, 0, 1).unwrap(), vec![7]);
}

#[test]
fn zeroed_allocation_fallback_releases_buffer_when_write_fails() {
    let (mut session, injector) = session();
    injector.arm(
        Failure::CopyIn,
        HostError::invalid_args("injected write failure"),
    );
    assert!(session.alloc_zeroed(16).is_err());
    assert_eq!(session.stats().live_buffers, 0);
    assert_eq!(session.stats().allocated_bytes, 0);
    let buffer = session.alloc_zeroed(16).unwrap();
    assert_eq!(session.read(buffer, 0, 16).unwrap(), vec![0; 16]);
}

#[test]
fn clear_range_defaults_to_streamed_zeros_when_the_runtime_has_no_override() {
    let (mut session, _injector) = session();
    let buffer = session.alloc(16).unwrap();
    session
        .write(buffer.clone(), 0, &[1, 2, 3, 4, 5, 6, 7, 8])
        .unwrap();
    session.clear_range(buffer.clone(), 2, 4).unwrap();
    assert_eq!(
        session.read(buffer.clone(), 0, 8).unwrap(),
        [1, 2, 0, 0, 0, 0, 7, 8]
    );
    assert!(session.clear_range(buffer.clone(), 12, 8).is_err());
}

#[test]
fn session_trace_separates_readback_from_other_waits() {
    let (mut session, _, module, buffer) = resident_session();
    session.set_trace(true);
    let args = [Arg::Buffer {
        id: buffer.id(),
        offset_bytes: 0,
        span_bytes: 8,
    }];
    session.launch(module, "reduce", &args, geometry()).unwrap();
    session.launch(module, "scale", &args, geometry()).unwrap();
    assert_eq!(session.read(buffer, 0, 3).unwrap(), [1, 2, 3]);
    session.launch(module, "other", &[], geometry()).unwrap();
    session.sync().unwrap();
    let events = session.take_trace();
    assert_eq!(
        events.iter().map(|e| e.operation).collect::<Vec<_>>(),
        ["launch", "launch", "read", "launch", "sync"]
    );
    assert!(events[0].detail.contains("reduce"));
    assert!(events[1].detail.contains("scale"));
    assert!(
        events[1]
            .detail
            .contains(&format!("buffers=[{}]", buffer.id()))
    );
    assert!(
        events[2]
            .detail
            .contains(&format!("buffer={}", buffer.id()))
    );
    assert_eq!(events[2].waits, 1);
    assert_eq!(events[4].waits, 1);
    assert!(events.iter().all(|e| e.succeeded));
    assert!(session.take_trace().is_empty());
}

#[test]
fn session_trace_records_chunked_and_failed_readbacks() {
    let (mut session, injector, _, buffer) = resident_session();
    session.set_trace(true);
    let mut result = Vec::new();
    session
        .read_chunked(buffer, 0, 3, 2, |_, bytes| result.extend_from_slice(bytes))
        .unwrap();
    assert_eq!(result, [1, 2, 3]);
    injector.arm(Failure::Readback, HostError::invalid_args("failed read"));
    assert!(session.read(buffer, 0, 1).is_err());
    let events = session.take_trace();
    assert_eq!(
        events.iter().map(|e| e.operation).collect::<Vec<_>>(),
        [
            "read_async",
            "read_async",
            "complete_readback",
            "complete_readback",
            "read"
        ]
    );
    assert!(!events[4].succeeded);
    assert_eq!(events[4].waits, 0);
    assert!(!session.is_closed());
}

#[test]
fn session_trace_correlates_out_of_order_async_completions() {
    let (mut session, injector, _, buffer) = resident_session();
    injector.1.lock().unwrap().pending_async = true;
    session.set_trace(true);
    let first = session.read_async(buffer, 0, 1).unwrap();
    let second = session.read_async(buffer, 1, 2).unwrap();
    let first_token = format!("token={:?}", first.token());
    let second_token = format!("token={:?}", second.token());
    let first_id = first.session_trace().unwrap();
    let second_id = second.session_trace().unwrap();
    assert_ne!(first_token, second_token);
    assert_ne!(first_id, second_id);
    assert_eq!(session.complete_readback(second).unwrap(), [2, 3]);
    assert_eq!(session.complete_readback(first).unwrap(), [1]);
    let events = session.take_trace();
    assert_eq!(events.len(), 4);
    assert!(events[0].detail.contains(&first_token));
    assert!(events[1].detail.contains(&second_token));
    assert!(events[2].detail.contains(&second_token));
    assert!(events[3].detail.contains(&first_token));
    assert!(events[0].detail.contains(&format!("readback={first_id}")));
    assert!(events[1].detail.contains(&format!("readback={second_id}")));
    assert!(events[2].detail.contains(&format!("readback={second_id}")));
    assert!(events[3].detail.contains(&format!("readback={first_id}")));
}

#[test]
fn session_trace_correlates_out_of_order_completed_fallback_readbacks() {
    let (mut session, injector, _, buffer) = resident_session();
    assert!(!injector.1.lock().unwrap().pending_async);
    session.set_trace(true);
    let first = session.read_async(buffer, 0, 1).unwrap();
    let second = session.read_async(buffer, 1, 2).unwrap();
    assert!(first.token().is_none() && second.token().is_none());
    let first_id = first.session_trace().unwrap();
    let second_id = second.session_trace().unwrap();
    assert_ne!(first_id, second_id);
    assert_eq!(session.complete_readback(second).unwrap(), [2, 3]);
    assert_eq!(session.complete_readback(first).unwrap(), [1]);
    let events = session.take_trace();
    assert_eq!(
        events.iter().map(|e| e.operation).collect::<Vec<_>>(),
        [
            "read_async",
            "read_async",
            "complete_readback",
            "complete_readback"
        ]
    );
    assert!(events.iter().all(|e| e.succeeded));
    assert!(events.iter().all(|e| e.detail.contains("token=None")));
    assert!(events[0].detail.contains(&format!("readback={first_id}")));
    assert!(events[1].detail.contains(&format!("readback={second_id}")));
    assert!(events[2].detail.contains(&format!("readback={second_id}")));
    assert!(events[3].detail.contains(&format!("readback={first_id}")));
}

#[test]
fn session_trace_correlates_chunked_piece_submissions_and_completions() {
    let (mut session, _injector, _, buffer) = resident_session();
    session.set_trace(true);
    let mut result = Vec::new();
    session
        .read_chunked(buffer, 0, 3, 2, |_, bytes| result.extend_from_slice(bytes))
        .unwrap();
    assert_eq!(result, [1, 2, 3]);
    let events = session.take_trace();
    assert_eq!(
        events.iter().map(|e| e.operation).collect::<Vec<_>>(),
        [
            "read_async",
            "read_async",
            "complete_readback",
            "complete_readback"
        ]
    );
    let ids: Vec<u64> = events.iter().map(readback_id).collect();
    assert_eq!(ids[0], ids[2]);
    assert_eq!(ids[1], ids[3]);
    assert_ne!(ids[0], ids[1]);
}

#[test]
fn session_trace_correlates_drained_pieces_after_a_failed_submission() {
    let (mut session, injector) = session();
    let buffer = session.alloc(16).unwrap();
    session.set_trace(true);
    injector.1.lock().unwrap().recoverable_read_at = Some(3);
    let error = session
        .read_chunked(buffer, 0, 16, 4, |_, _| panic!("submission failed"))
        .unwrap_err();
    assert_eq!(error.code, "E_INVALID_ARGS");
    let events = session.take_trace();
    assert_eq!(
        events.iter().map(|e| e.operation).collect::<Vec<_>>(),
        [
            "read_async",
            "read_async",
            "read_async",
            "complete_readback",
            "complete_readback"
        ]
    );
    let first_id = readback_id(&events[0]);
    let second_id = readback_id(&events[1]);
    let failed_id = readback_id(&events[2]);
    assert_ne!(first_id, second_id);
    assert_ne!(failed_id, first_id);
    assert_ne!(failed_id, second_id);
    assert!(!events[2].succeeded);
    assert!(events[3].detail.contains(&format!("readback={first_id}")));
    assert!(events[4].detail.contains(&format!("readback={second_id}")));
}

/// The session-local readback id an event's detail names.
fn readback_id(event: &SessionTraceEvent) -> u64 {
    let detail = &event.detail;
    let start = detail.find("readback=").expect("readback id") + "readback=".len();
    detail[start..]
        .split_whitespace()
        .next()
        .expect("id digits")
        .parse()
        .expect("numeric readback id")
}

#[test]
fn session_trace_preserves_fatal_read_and_teardown_events() {
    let (mut session, injector, _, buffer) = resident_session();
    session.set_trace(true);
    injector.arm(Failure::Readback, HostError::internal("fatal read"));
    assert!(session.read(buffer, 0, 1).is_err());
    assert!(session.is_closed());
    let events = session.take_trace();
    assert_eq!(events[0].operation, "read");
    assert!(!events[0].succeeded);
    assert!(
        events[1..]
            .iter()
            .all(|event| event.operation == "teardown_release" && event.succeeded)
    );
    assert_eq!(events.len(), 3);
}

#[test]
fn upload_facts_track_only_watched_complete_first_writes_and_mutations() {
    let (mut session, _) = session();
    let unwatched = session.alloc(8).unwrap();
    session.write(unwatched, 0, &[0; 8]).unwrap();
    assert!(session.upload_facts(unwatched).is_none());
    session.watch_first_upload_size(8);
    let buf = session.alloc(8).unwrap();
    let bytes = [(-7_i32).to_le_bytes(), 42_i32.to_le_bytes()].concat();
    session.write(buf, 0, &bytes).unwrap();
    let facts = session.upload_facts(buf).unwrap();
    assert_eq!(
        (facts.bytes, facts.i32_min, facts.i32_max),
        (8, Some(-7), Some(42))
    );
    assert_eq!((facts.u8_min, facts.u8_max), (0, 255));
    session.write(buf, 0, &[1]).unwrap();
    assert!(session.upload_facts(buf).is_none());
    session.write(buf, 0, &bytes).unwrap();
    assert!(
        session.upload_facts(buf).is_none(),
        "rewrites do not regain first-upload facts"
    );
    let partial = session.alloc(8).unwrap();
    session.write(partial, 0, &[0; 4]).unwrap();
    session.write(partial, 0, &[0; 8]).unwrap();
    assert!(session.upload_facts(partial).is_none());
    let wrong_size = session.alloc(4).unwrap();
    session.write(wrong_size, 0, &[0; 4]).unwrap();
    assert!(session.upload_facts(wrong_size).is_none());
}

#[test]
fn upload_facts_survive_only_explicitly_proven_readonly_launches() {
    let (mut session, _) = session();
    session.watch_first_upload_size(8);
    let module = session.compile(&image()).unwrap();
    let input = session.alloc(8).unwrap();
    let output = session.alloc(8).unwrap();
    session.write(input, 0, &[0; 8]).unwrap();
    session.write(output, 0, &[0; 8]).unwrap();
    let args = [
        Arg::Buffer {
            id: input.id(),
            offset_bytes: 0,
            span_bytes: 8,
        },
        Arg::Buffer {
            id: output.id(),
            offset_bytes: 0,
            span_bytes: 8,
        },
    ];
    // The fake test kernel is a no-op, so the input is read-only.
    unsafe {
        session
            .launch_with_readonly(module, "run", &args, geometry(), &[input])
            .unwrap();
    }
    assert!(session.upload_facts(input).is_some());
    assert!(session.upload_facts(output).is_none());
    session.launch(module, "run", &args, geometry()).unwrap();
    assert!(session.upload_facts(input).is_none());
    session.release(input).unwrap();
    assert!(session.upload_facts(input).is_none());
}

#[test]
fn upload_facts_invalidate_on_clear_async_release_and_failed_upload() {
    let (mut session, injector) = session();
    session.watch_first_upload_size(8);
    let clear = session.alloc(8).unwrap();
    session.write(clear, 0, &[1; 8]).unwrap();
    assert!(session.upload_facts(clear).is_some());
    session.clear_range(clear, 0, 1).unwrap();
    assert!(session.upload_facts(clear).is_none());

    let asynchronous = session.alloc(8).unwrap();
    session.write(asynchronous, 0, &[1; 8]).unwrap();
    session.write_async(asynchronous, 0, &[2; 8]).unwrap();
    assert!(session.upload_facts(asynchronous).is_none());
    session.write(asynchronous, 0, &[2; 8]).unwrap();
    assert!(session.upload_facts(asynchronous).is_none());

    let released = session.alloc(8).unwrap();
    session.write(released, 0, &[1; 8]).unwrap();
    session.release(released).unwrap();
    assert!(session.upload_facts(released).is_none());

    let failed = session.alloc(8).unwrap();
    injector.arm(
        Failure::CopyIn,
        HostError::invalid_args("injected upload failure"),
    );
    assert!(session.write(failed, 0, &[1; 8]).is_err());
    assert!(session.upload_facts(failed).is_none());
    session.write(failed, 0, &[1; 8]).unwrap();
    assert!(session.upload_facts(failed).is_none());
}

#[test]
fn proven_pair_replays_odd_suffix_with_template_bytes_and_held_write() {
    let (mut session, injector) = session();
    let module = session.compile(&image()).unwrap();
    let buffer = session.alloc(16).unwrap();
    let first = [1, 0, 0, 0, 11, 12, 13, 14];
    let second = [2, 0, 0, 0, 21, 22, 23, 24];
    let binding = Arg::Buffer {
        id: buffer.id(),
        offset_bytes: 0,
        span_bytes: 16,
    };
    unsafe {
        session
            .defer_proven_launch(
                module,
                "run",
                &[Arg::Bytes(&first), binding.clone()],
                geometry(),
                &[buffer],
            )
            .unwrap();
        session
            .defer_proven_launch(
                module,
                "run",
                &[Arg::Bytes(&second), binding],
                geometry(),
                &[buffer],
            )
            .unwrap();
        session.extend_proven_pair(3).unwrap();
        session.extend_proven_pair(4).unwrap();
        session.extend_proven_pair(5).unwrap();
    }
    assert_eq!(session.pending_proven_count(), 5);
    assert_eq!(session.proven_revision(), 5);
    session.write(buffer, 0, &[1]).unwrap();
    assert_eq!(session.pending_proven_count(), 0);
    assert_eq!(session.proven_replayed_launches(), 5);
    assert_eq!(
        injector.1.lock().unwrap().launch_inline_bytes,
        vec![
            vec![first.to_vec()],
            vec![second.to_vec()],
            vec![vec![3, 0, 0, 0, 11, 12, 13, 14]],
            vec![vec![4, 0, 0, 0, 21, 22, 23, 24]],
            vec![vec![5, 0, 0, 0, 11, 12, 13, 14]],
        ]
    );
}

#[test]
fn proven_pair_discard_and_replay_error_clear_suffix() {
    let (mut session, injector) = session();
    let module = session.compile(&image()).unwrap();
    let inline = [0; 8];
    let args = [Arg::Bytes(&inline)];
    for discard in [true, false] {
        unsafe {
            session
                .defer_proven_launch(module, "run", &args, geometry(), &[])
                .unwrap();
            session
                .defer_proven_launch(module, "run", &args, geometry(), &[])
                .unwrap();
            session.extend_proven_pair(42).unwrap();
        }
        if discard {
            unsafe { session.discard_proven() };
        } else {
            injector.arm(Failure::Launch, HostError::invalid_args("replay rejected"));
            assert!(session.flush_proven().is_err());
        }
        assert_eq!(session.pending_proven_count(), 0);
        assert!(session.proven_starts.is_empty());
    }
    session.sync().unwrap();
    assert_eq!(session.stats().launch_count, 0);
}

#[test]
fn proven_capture_owns_arguments_and_drains_before_observation() {
    let (mut session, injector) = session();
    let module = session.compile(&image()).unwrap();
    let buffer = session.alloc(16).unwrap();
    let unrelated = session.alloc(16).unwrap();
    let mut inline = vec![7_u8, 8];
    let args = [
        Arg::Buffer {
            id: buffer.id(),
            offset_bytes: 0,
            span_bytes: 16,
        },
        Arg::Bytes(&inline),
    ];
    // The fake kernel has no side effects or faults.
    unsafe {
        session
            .defer_proven_launch(module, "run", &args, geometry(), &[buffer])
            .unwrap();
    }
    let first_revision = session.proven_revision();
    assert_eq!(session.pending_proven_count(), 1);
    assert_eq!(session.stats().launch_count, 0);
    inline[0] = 99;
    session.write(unrelated, 0, &[1]).unwrap();
    assert_eq!(session.pending_proven_count(), 1);
    let _ = session.read(buffer, 0, 1).unwrap();
    assert_eq!(session.pending_proven_count(), 0);
    assert!(session.proven_revision() > first_revision);
    assert_eq!(injector.1.lock().unwrap().launch_inline_bytes.len(), 1);
    assert_eq!(
        injector.1.lock().unwrap().launch_inline_bytes[0],
        vec![vec![7, 8]]
    );
}

#[test]
fn proven_capture_flushes_on_held_write_and_ordinary_launch() {
    let (mut session, injector) = session();
    let module = session.compile(&image()).unwrap();
    let buffer = session.alloc(16).unwrap();
    let args = [Arg::Buffer {
        id: buffer.id(),
        offset_bytes: 0,
        span_bytes: 16,
    }];
    unsafe {
        session
            .defer_proven_launch(module, "run", &args, geometry(), &[buffer])
            .unwrap();
    }
    session.write_async(buffer, 0, &[1]).unwrap();
    assert_eq!(session.pending_proven_count(), 0);
    assert_eq!(injector.1.lock().unwrap().launch_inline_bytes.len(), 1);
    unsafe {
        session
            .defer_proven_launch(module, "run", &args, geometry(), &[buffer])
            .unwrap();
    }
    session.launch(module, "run", &args, geometry()).unwrap();
    assert_eq!(injector.1.lock().unwrap().launch_inline_bytes.len(), 3);
    assert_eq!(session.pending_proven_count(), 0);
}

#[test]
fn proven_capture_abandons_remaining_commands_on_submission_error() {
    let (mut session, injector) = session();
    let module = session.compile(&image()).unwrap();
    let buffer = session.alloc(16).unwrap();
    let args = [Arg::Buffer {
        id: buffer.id(),
        offset_bytes: 0,
        span_bytes: 16,
    }];
    unsafe {
        session
            .defer_proven_launch(module, "run", &args, geometry(), &[buffer])
            .unwrap();
        session
            .defer_proven_launch(module, "run", &args, geometry(), &[buffer])
            .unwrap();
    }
    injector.arm(Failure::Launch, HostError::invalid_args("replay rejected"));
    assert!(session.flush_proven().is_err());
    assert_eq!(session.pending_proven_count(), 0);
    session.sync().unwrap();
    assert_eq!(session.stats().launch_count, 0);
}

#[test]
fn proven_capture_discard_and_validation_never_create_fake_launches() {
    let (mut session, _) = session();
    let module = session.compile(&image()).unwrap();
    let buffer = session.alloc(16).unwrap();
    let args = [Arg::Buffer {
        id: buffer.id(),
        offset_bytes: 0,
        span_bytes: 16,
    }];
    unsafe {
        session
            .defer_proven_launch(module, "run", &args, geometry(), &[buffer])
            .unwrap();
    }
    let revision = session.proven_revision();
    // The test's no-op has an equivalent empty replacement.
    unsafe {
        session.discard_proven();
    }
    assert_eq!(session.pending_proven_count(), 0);
    assert!(session.proven_revision() > revision);
    assert_eq!(session.stats().launch_count, 0);
    let bad = [Arg::Buffer {
        id: buffer.id(),
        offset_bytes: 16,
        span_bytes: 1,
    }];
    assert!(unsafe { session.defer_proven_launch(module, "run", &bad, geometry(), &[]) }.is_err());
    assert_eq!(session.pending_proven_count(), 0);
}

#[test]
fn proven_replacement_submits_once_and_discards_only_after_success() {
    let (mut session, injector) = session();
    let module = session.compile(&image()).unwrap();
    let buffer = session.alloc(16).unwrap();
    let args = [Arg::Buffer {
        id: buffer.id(),
        offset_bytes: 0,
        span_bytes: 16,
    }];
    unsafe {
        session
            .defer_proven_launch(module, "run", &args, geometry(), &[buffer])
            .unwrap();
        session
            .defer_proven_launch(module, "run", &args, geometry(), &[buffer])
            .unwrap();
    }
    let revision = session.proven_revision();
    // All test launches are no-ops; one is an equivalent replacement for two.
    let result =
        unsafe { session.replace_proven(module, "run", &args, geometry(), &[buffer]) }.unwrap();
    assert!(result.is_some());
    assert!(session.proven_revision() > revision);
    assert_eq!(session.pending_proven_count(), 0);
    assert_eq!(session.proven_replayed_launches(), 0);
    assert_eq!(injector.1.lock().unwrap().launch_inline_bytes.len(), 1);
}

#[test]
fn proven_replacement_replays_only_pre_execution_rejections() {
    let (mut session, injector) = session();
    let module = session.compile(&image()).unwrap();
    let buffer = session.alloc(16).unwrap();
    let args = [Arg::Buffer {
        id: buffer.id(),
        offset_bytes: 0,
        span_bytes: 16,
    }];
    unsafe {
        session
            .defer_proven_launch(module, "run", &args, geometry(), &[buffer])
            .unwrap();
        session
            .defer_proven_launch(module, "run", &args, geometry(), &[buffer])
            .unwrap();
    }
    injector.arm(
        Failure::Launch,
        HostError::invalid_args("rejected before submission"),
    );
    assert!(
        unsafe { session.replace_proven(module, "run", &args, geometry(), &[buffer]) }
            .unwrap()
            .is_none()
    );
    assert_eq!(session.pending_proven_count(), 0);
    assert_eq!(session.proven_replayed_launches(), 2);
    assert_eq!(injector.1.lock().unwrap().launch_inline_bytes.len(), 2);
    unsafe {
        session
            .defer_proven_launch(module, "run", &args, geometry(), &[buffer])
            .unwrap();
    }
    injector.arm(
        Failure::Launch,
        HostError::device_kernel_fault("ambiguous", vec![LaunchId::new(1)]),
    );
    assert!(
        unsafe { session.replace_proven(module, "run", &args, geometry(), &[buffer]) }.is_err()
    );
    assert_eq!(session.pending_proven_count(), 0);
    assert_eq!(session.proven_replayed_launches(), 2);
    assert_eq!(injector.1.lock().unwrap().launch_inline_bytes.len(), 2);
}
