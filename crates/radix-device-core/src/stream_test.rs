//! Tests for the chunked stream executor over an in-memory runtime.

use super::{Ring, SlotState, StreamHostInputs, stream_lanes};
use crate::backend::DeviceClass;
use crate::device_handle::{DeviceHandle, DeviceHandleKind};
use crate::device_identity::PhysicalDeviceId;
use crate::discovery::DeviceDiscoverySnapshot;
use crate::error::{HostError, HostResult};
use crate::partition::{VirtualDevice, VirtualDevicePartitionId};
use crate::runtime::{
    Arg, AsyncReadback, DeviceRuntime, InlineWord, LaunchGeometry, LaunchId, LaunchWindow,
    MappedRegion, ModuleId, ModuleSource, PartitionBinding, PartitionOperation, RuntimeStats,
    StreamEvent,
};
use std::collections::BTreeMap;

/// One in-memory runtime: buffers are `Vec<u8>`, a windowed launch copies the
/// bound input lanes into the bound output lanes using the window origin.
struct StreamRuntime {
    buffers: BTreeMap<u64, Vec<u8>>,
    next_id: u64,
    events: u64,
    waits: Vec<u64>,
    launches: Vec<(u64, u64)>,
    uploads: usize,
    fail_upload_at: Option<usize>,
    releases: usize,
    fail_release_at: Option<usize>,
    release_failures: usize,
    idle_open: bool,
    idle_result: Option<u64>,
    fail_idle_end: bool,
    /// Input and output element widths the kernel reads and writes.
    widths: (u64, u64),
}

impl StreamRuntime {
    fn new() -> Self {
        Self {
            buffers: BTreeMap::new(),
            next_id: 1,
            events: 0,
            waits: Vec::new(),
            launches: Vec::new(),
            uploads: 0,
            fail_upload_at: None,
            releases: 0,
            fail_release_at: None,
            release_failures: 0,
            idle_open: false,
            idle_result: None,
            fail_idle_end: false,
            widths: (4, 4),
        }
    }

    fn handle(&self, id: u64, len: u64) -> DeviceHandle {
        DeviceHandle {
            class: DeviceClass::Cpu,
            kind: DeviceHandleKind::Buffer { len_bytes: len },
            id,
            device: PhysicalDeviceId::cuda("stream-test", None),
            partition: VirtualDevicePartitionId::new(0),
        }
    }

    fn store(&self, id: u64) -> HostResult<&Vec<u8>> {
        self.buffers
            .get(&id)
            .ok_or_else(|| HostError::device_invalid_handle("stream test buffer missing"))
    }

    fn release_failed(&mut self, _error: HostError) {
        self.release_failures += 1;
    }

    fn run(&mut self, args: &[Arg<'_>], window: &LaunchWindow) -> HostResult<LaunchId> {
        let lanes = match args.get(2) {
            Some(Arg::Bytes(range)) if range.len() == 8 => (
                u64::from(u32::from_le_bytes(range[..4].try_into().expect("start"))),
                u64::from(u32::from_le_bytes(range[4..].try_into().expect("end"))),
            ),
            _ => return Err(HostError::invalid_args("stream test lane range")),
        };
        let input = match args.first() {
            Some(Arg::Buffer { id, .. }) => *id,
            _ => return Err(HostError::invalid_args("stream test input binding")),
        };
        let output = match args.get(1) {
            Some(Arg::Buffer { id, .. }) => *id,
            _ => return Err(HostError::invalid_args("stream test output binding")),
        };
        let origin = |binding: u32| {
            window
                .buffers
                .iter()
                .find(|descriptor| descriptor.binding == binding)
                .map_or(0, |descriptor| descriptor.origin_bytes)
        };
        let (input_bytes, output_bytes) = self.widths;
        let source = self.store(input)?.clone();
        let target = self
            .buffers
            .get_mut(&output)
            .ok_or_else(|| HostError::device_invalid_handle("stream test output missing"))?;
        for lane in lanes.0..lanes.1 {
            let from = usize::try_from(lane * input_bytes - origin(0)).expect("lane byte");
            let to = usize::try_from(lane * output_bytes - origin(1)).expect("lane byte");
            let input_width = usize::try_from(input_bytes).expect("input width");
            let value = if input_width == 4 {
                i64::from(i32::from_le_bytes(
                    source[from..from + 4].try_into().expect("lane"),
                ))
            } else {
                i64::from_le_bytes(source[from..from + 8].try_into().expect("lane"))
            };
            let shifted = (value + 1).to_le_bytes();
            let output_width = usize::try_from(output_bytes).expect("output width");
            target[to..to + output_width].copy_from_slice(&shifted[..output_width]);
        }
        self.launches.push(lanes);
        Ok(LaunchId::new(self.launches.len() as u64))
    }
}

impl DeviceRuntime for StreamRuntime {
    fn begin_stream_idle(&mut self) -> HostResult<()> {
        assert!(!self.idle_open);
        self.idle_open = true;
        Ok(())
    }

    fn end_stream_idle(&mut self) -> HostResult<Option<u64>> {
        assert!(self.idle_open);
        self.idle_open = false;
        if self.fail_idle_end {
            return Err(HostError::invalid_args("idle end failure"));
        }
        Ok(self.idle_result)
    }

    fn class(&self) -> DeviceClass {
        DeviceClass::Cpu
    }

    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        Err(HostError::device_unsupported(
            "stream test has no discovery",
        ))
    }

    fn open_partition(&mut self, _partition: &VirtualDevice) -> HostResult<()> {
        Ok(())
    }

    fn compile(&mut self, _source: &ModuleSource) -> HostResult<ModuleId> {
        Ok(ModuleId::new(1))
    }

    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        let id = self.next_id;
        self.next_id += 1;
        self.buffers.insert(id, vec![0; len_bytes as usize]);
        Ok(self.handle(id, len_bytes))
    }

    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        Err(HostError::device_unsupported(
            "stream test has no mapped regions",
        ))
    }

    fn write(&mut self, buffer: DeviceHandle, offset_bytes: u64, bytes: &[u8]) -> HostResult<()> {
        let target = self
            .buffers
            .get_mut(&buffer.id)
            .ok_or_else(|| HostError::device_invalid_handle("stream test write missing"))?;
        let start = offset_bytes as usize;
        target[start..start + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn write_async(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        bytes: &[u8],
    ) -> HostResult<()> {
        self.uploads += 1;
        if self.fail_upload_at == Some(self.uploads) {
            return Err(HostError::internal("injected stream upload failure"));
        }
        self.write(buffer, offset_bytes, bytes)
    }

    fn read(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<Vec<u8>> {
        let source = self.store(buffer.id)?;
        let start = offset_bytes as usize;
        Ok(source[start..start + len_bytes as usize].to_vec())
    }

    fn read_async(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<AsyncReadback> {
        self.read(buffer, offset_bytes, len_bytes)
            .map(AsyncReadback::completed)
    }

    fn launch(
        &mut self,
        _module: ModuleId,
        _entry: &str,
        args: &[Arg<'_>],
        _geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        let whole = LaunchWindow {
            buffers: vec![crate::runtime::BufferWindow {
                binding: 0,
                logical_bytes: 400,
                origin_bytes: 0,
            }],
            lane_start: 0,
            lane_end: 100,
        };
        self.run(args, &whole)
    }

    fn launch_windowed(
        &mut self,
        _module: ModuleId,
        _entry: &str,
        args: &[Arg<'_>],
        _geometry: LaunchGeometry,
        window: &LaunchWindow,
    ) -> HostResult<LaunchId> {
        self.run(args, window)
    }

    fn record_event(&mut self) -> HostResult<StreamEvent> {
        self.events += 1;
        Ok(StreamEvent(self.events))
    }

    fn wait_event(&mut self, event: StreamEvent) -> HostResult<()> {
        self.waits.push(event.0);
        Ok(())
    }

    fn sync(&mut self) -> HostResult<()> {
        Ok(())
    }

    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        self.releases += 1;
        if self.fail_release_at == Some(self.releases) {
            return Err(HostError::invalid_args("injected stream release failure"));
        }
        self.buffers
            .remove(&handle.id)
            .map(|_| ())
            .ok_or_else(|| HostError::device_invalid_handle("stream test release missing"))
    }

    fn owns_handle(&self, handle: &DeviceHandle) -> bool {
        self.buffers.contains_key(&handle.id)
    }

    fn stats(&self) -> RuntimeStats {
        RuntimeStats::default()
    }
}

fn lanes_op(read_offsets: Option<(i64, i64)>) -> PartitionOperation {
    PartitionOperation::Lanes {
        lanes: 100,
        bindings: vec![
            PartitionBinding {
                argument: 0,
                origin_argument: Some(InlineWord {
                    argument: 3,
                    offset_bytes: 0,
                }),
                element_bytes: 4,
                elements: 100,
                read_offsets,
                written: false,
            },
            PartitionBinding {
                argument: 1,
                origin_argument: None,
                element_bytes: 4,
                elements: 100,
                read_offsets: None,
                written: true,
            },
        ],
        fault_binding: None,
    }
}

/// The tensor, its handles, and the inline arguments one streamed call needs.
fn setup(runtime: &mut StreamRuntime) -> (Vec<u8>, Vec<Arg<'static>>, Vec<u8>) {
    let input: Vec<u8> = (0..100_i32)
        .flat_map(|value| (value * 7 - 13).to_le_bytes())
        .collect();
    let input_handle = runtime.alloc(400).expect("input");
    runtime
        .write(input_handle.clone(), 0, &input)
        .expect("host input");
    let output_handle = runtime.alloc(400).expect("output");
    let mut range_bytes = [0_u8; 8];
    range_bytes[4..].copy_from_slice(&100_u32.to_le_bytes());
    let range: &'static [u8] = Box::leak(range_bytes.to_vec().into_boxed_slice());
    let origin: &'static [u8] = Box::leak(vec![0_u8; 16].into_boxed_slice());
    let args = vec![
        Arg::Buffer {
            id: input_handle.id,
            offset_bytes: 0,
            span_bytes: 400,
        },
        Arg::Buffer {
            id: output_handle.id,
            offset_bytes: 0,
            span_bytes: 400,
        },
        Arg::Bytes(range),
        Arg::Bytes(origin),
    ];
    let expected: Vec<u8> = input
        .chunks_exact(4)
        .flat_map(|chunk| {
            let value = i32::from_le_bytes(chunk.try_into().expect("lane"));
            (value + 1).to_le_bytes()
        })
        .collect();
    (input, args, expected)
}

#[test]
fn streamed_lanes_match_an_unchunked_launch_byte_for_byte() {
    let mut runtime = StreamRuntime::new();
    let (_input, args, expected) = setup(&mut runtime);
    let geometry = LaunchGeometry::new([13, 1, 1], [8, 1, 1]);

    let output_handle = match args.get(1) {
        Some(Arg::Buffer { id, .. }) => *id,
        _ => panic!("output binding"),
    };
    runtime
        .launch(ModuleId::new(1), "scale", &args, geometry)
        .expect("unchunked launch");
    let unchunked = runtime
        .read(runtime.handle(output_handle, 400), 0, 400)
        .expect("read");
    assert_eq!(unchunked, expected);

    let mut runtime = StreamRuntime::new();
    let (input, args, expected) = setup(&mut runtime);
    runtime.idle_result = Some(42);
    let mut ring = Ring::new(3, 1);
    let inputs = StreamHostInputs {
        buffers: &[(0, input.as_slice())],
    };
    // One seventh of the tensor, cut to the block width (8 lanes) with an odd
    // 4-lane tail: 100 lanes over chunk 8 gives 13 chunks.
    let outcome = stream_lanes(
        &mut runtime,
        ModuleId::new(1),
        "scale",
        &args,
        geometry,
        InlineWord {
            argument: 2,
            offset_bytes: 0,
        },
        &lanes_op(None),
        400 / 7,
        inputs,
        &mut ring,
    )
    .expect("streamed lanes");
    assert_eq!(outcome.chunks, 13);
    assert_eq!(outcome.calls, 13);
    assert_eq!(outcome.launches.len(), 13);
    assert_eq!(outcome.chunk_bytes, 32);
    assert_eq!(outcome.inter_chunk_idle_ns, Some(42));
    assert!(!runtime.idle_open);
    assert_eq!(outcome.streamed_h2d_bytes, 400);
    assert_eq!(outcome.streamed_d2h_bytes, 400);
    let streamed = &outcome.outputs[0].1;
    assert_eq!(streamed, &expected);
    assert_eq!(streamed, &unchunked);
}

fn lanes_op_mixed_width() -> PartitionOperation {
    PartitionOperation::Lanes {
        lanes: 100,
        bindings: vec![
            PartitionBinding {
                argument: 0,
                origin_argument: Some(InlineWord {
                    argument: 3,
                    offset_bytes: 0,
                }),
                element_bytes: 4,
                elements: 100,
                read_offsets: None,
                written: false,
            },
            PartitionBinding {
                argument: 1,
                origin_argument: None,
                element_bytes: 8,
                elements: 100,
                read_offsets: None,
                written: true,
            },
        ],
        fault_binding: None,
    }
}

#[test]
fn streamed_mixed_width_output_lands_at_each_bindings_own_offset() {
    let mut runtime = StreamRuntime::new();
    runtime.widths = (4, 8);
    let input: Vec<u8> = (0..100_i32)
        .flat_map(|value| (value * 7 - 13).to_le_bytes())
        .collect();
    let input_handle = runtime.alloc(400).expect("input");
    runtime
        .write(input_handle.clone(), 0, &input)
        .expect("host input");
    let output_handle = runtime.alloc(800).expect("output");
    let mut range_bytes = [0_u8; 8];
    range_bytes[4..].copy_from_slice(&100_u32.to_le_bytes());
    let range: &'static [u8] = Box::leak(range_bytes.to_vec().into_boxed_slice());
    let origin: &'static [u8] = Box::leak(vec![0_u8; 16].into_boxed_slice());
    let args = vec![
        Arg::Buffer {
            id: input_handle.id,
            offset_bytes: 0,
            span_bytes: 400,
        },
        Arg::Buffer {
            id: output_handle.id,
            offset_bytes: 0,
            span_bytes: 800,
        },
        Arg::Bytes(range),
        Arg::Bytes(origin),
    ];
    let expected: Vec<u8> = input
        .chunks_exact(4)
        .flat_map(|chunk| {
            let value = i32::from_le_bytes(chunk.try_into().expect("lane"));
            (i64::from(value) + 1).to_le_bytes()
        })
        .collect();

    let mut ring = Ring::new(3, 1);
    let inputs = StreamHostInputs {
        buffers: &[(0, input.as_slice())],
    };
    // The widest binding determines the chunk: 96 bytes holds 12 output
    // elements, rounded down to one 8-lane workgroup (not 16 lanes).
    let outcome = stream_lanes(
        &mut runtime,
        ModuleId::new(1),
        "widen",
        &args,
        LaunchGeometry::new([13, 1, 1], [8, 1, 1]),
        InlineWord {
            argument: 2,
            offset_bytes: 0,
        },
        &lanes_op_mixed_width(),
        96,
        inputs,
        &mut ring,
    )
    .expect("streamed mixed-width lanes");
    assert_eq!(outcome.chunks, 13);
    assert_eq!(outcome.chunk_bytes, 64);
    assert_eq!(outcome.outputs[0].0, 1);
    assert_eq!(outcome.outputs[0].1, expected);
    assert_eq!(outcome.streamed_h2d_bytes, 400);
    assert_eq!(outcome.streamed_d2h_bytes, 800);
}

#[test]
fn streamed_lanes_refuse_unproven_operations() {
    let mut runtime = StreamRuntime::new();
    let (input, args, _) = setup(&mut runtime);
    let geometry = LaunchGeometry::new([13, 1, 1], [8, 1, 1]);
    let word = InlineWord {
        argument: 2,
        offset_bytes: 0,
    };
    let ring = |runtime: &mut StreamRuntime, op: &PartitionOperation, chunk: u64| {
        let inputs = StreamHostInputs {
            buffers: &[(0, input.as_slice())],
        };
        let mut slots = Ring::new(2, 1);
        stream_lanes(
            runtime,
            ModuleId::new(1),
            "scale",
            &args,
            geometry,
            word,
            op,
            chunk,
            inputs,
            &mut slots,
        )
        .map(|_| ())
    };
    assert_eq!(
        refusal(
            ring(
                &mut runtime,
                &PartitionOperation::SumI32 {
                    source: 0,
                    destination: 1,
                    elements: 100,
                },
                64,
            )
            .expect_err("a non-Lanes operation")
        ),
        Some("stream_operation_not_lanes".to_owned())
    );
    assert_eq!(
        refusal(ring(&mut runtime, &lanes_op(Some((0, 1))), 64).expect_err("halo")),
        Some("stream_halo_unproven".to_owned())
    );
    assert_eq!(
        refusal(ring(&mut runtime, &lanes_op(None), 2).expect_err("tiny chunk")),
        Some("stream_chunk_below_element".to_owned())
    );
    assert_eq!(
        refusal(ring(&mut runtime, &lanes_op_mixed_width(), 63).expect_err("wide block")),
        Some("stream_chunk_below_element".to_owned())
    );
    let mut with_fault = lanes_op(None);
    if let PartitionOperation::Lanes { fault_binding, .. } = &mut with_fault {
        *fault_binding = Some(2);
    }
    assert_eq!(
        refusal(ring(&mut runtime, &with_fault, 64).expect_err("fault record")),
        Some("stream_fault_record_unproven".to_owned())
    );
}

fn refusal(error: HostError) -> Option<String> {
    assert_eq!(
        error.code,
        crate::error::E_DEVICE_UNSUPPORTED_NOT_YET,
        "a refusal is a device_not_yet error: {:?}",
        error.args
    );
    error
        .args
        .iter()
        .find(|(name, _)| *name == "refusal")
        .map(|(_, value)| value.clone())
}

#[test]
fn a_failed_chunk_releases_every_ring_allocation() {
    let mut runtime = StreamRuntime::new();
    let (input, args, _) = setup(&mut runtime);
    runtime.fail_upload_at = Some(2);
    runtime.fail_idle_end = true;
    let mut ring = Ring::new(3, 1);
    let inputs = StreamHostInputs {
        buffers: &[(0, input.as_slice())],
    };
    let error = stream_lanes(
        &mut runtime,
        ModuleId::new(1),
        "scale",
        &args,
        LaunchGeometry::new([13, 1, 1], [8, 1, 1]),
        InlineWord {
            argument: 2,
            offset_bytes: 0,
        },
        &lanes_op(None),
        32,
        inputs,
        &mut ring,
    )
    .expect_err("injected upload failure");
    assert_eq!(error.code, "E_INTERNAL");
    assert!(!runtime.idle_open);
    assert!(
        error
            .args
            .iter()
            .any(|(name, value)| *name == "cleanup_error" && value.contains("E_INVALID_ARGS"))
    );
    assert!(error.args.iter().any(|(name, _)| *name == "chunk"));
    let live = runtime.buffers.keys().copied().filter(|id| *id > 2).count();
    assert_eq!(live, 0, "every ring allocation was released");
    assert_eq!(runtime.release_failures, 0);
}

#[test]
fn the_ring_reuses_a_slot_only_after_its_download() {
    let mut runtime = StreamRuntime::new();
    let (input, args, _) = setup(&mut runtime);
    let mut ring = Ring::new(1, 1);
    let inputs = StreamHostInputs {
        buffers: &[(0, input.as_slice())],
    };
    let outcome = stream_lanes(
        &mut runtime,
        ModuleId::new(1),
        "scale",
        &args,
        LaunchGeometry::new([13, 1, 1], [8, 1, 1]),
        InlineWord {
            argument: 2,
            offset_bytes: 0,
        },
        &lanes_op(None),
        32,
        inputs,
        &mut ring,
    )
    .expect("single-slot stream");
    assert_eq!(outcome.inter_chunk_idle_ns, None);
    assert!(!runtime.idle_open);
    assert!(ring.state(0).is_some_and(|state| *state == SlotState::Free));
    assert_eq!(runtime.launches.len(), 13);
    let live = runtime.buffers.keys().copied().filter(|id| *id > 2).count();
    assert_eq!(
        live, 0,
        "a successful stream released every ring allocation"
    );
    assert_eq!(runtime.release_failures, 0);
}

/// One 13-chunk streamed call over the setup tensor, with a fresh ring per
/// call as the dispatcher provides.
fn stream_once(runtime: &mut StreamRuntime, input: &[u8], args: &[Arg<'static>]) -> HostResult<()> {
    let mut ring = Ring::new(2, 1);
    let inputs = StreamHostInputs {
        buffers: &[(0, input)],
    };
    stream_lanes(
        runtime,
        ModuleId::new(1),
        "scale",
        args,
        LaunchGeometry::new([13, 1, 1], [8, 1, 1]),
        InlineWord {
            argument: 2,
            offset_bytes: 0,
        },
        &lanes_op(None),
        32,
        inputs,
        &mut ring,
    )
    .map(|_| ())
}

#[test]
fn repeated_streamed_calls_keep_the_live_buffer_count_flat() {
    let mut runtime = StreamRuntime::new();
    let (input, args, _) = setup(&mut runtime);
    // The setup tensor and its output are the only buffers the caller owns.
    let base = runtime.buffers.len();
    for call in 0..3 {
        stream_once(&mut runtime, &input, &args).expect("streamed call");
        assert_eq!(
            runtime.buffers.len(),
            base,
            "streamed call {call} left ring buffers live"
        );
    }
    assert_eq!(runtime.releases, 3 * 2 * 2, "each call released its ring");
}

#[test]
fn an_idle_end_failure_after_a_drained_stream_releases_the_ring() {
    let mut runtime = StreamRuntime::new();
    let (input, args, _) = setup(&mut runtime);
    runtime.fail_idle_end = true;
    let error = stream_once(&mut runtime, &input, &args).expect_err("injected idle-end failure");
    assert_eq!(error.code, "E_INVALID_ARGS");
    assert!(!runtime.idle_open);
    assert!(
        error
            .args
            .iter()
            .any(|(name, value)| *name == "chunk" && *value == "12"),
        "the failure names the last streamed chunk: {:?}",
        error.args
    );
    assert!(
        !error.args.iter().any(|(name, _)| *name == "cleanup_error"),
        "no cleanup failed: {:?}",
        error.args
    );
    let live = runtime.buffers.keys().copied().filter(|id| *id > 2).count();
    assert_eq!(live, 0, "every ring allocation was released");
}

#[test]
fn a_release_failure_on_a_successful_stream_reports_the_cleanup_error() {
    let mut runtime = StreamRuntime::new();
    let (input, args, _) = setup(&mut runtime);
    runtime.fail_release_at = Some(1);
    let error = stream_once(&mut runtime, &input, &args).expect_err("injected release failure");
    assert_eq!(error.code, "E_INVALID_ARGS");
    assert!(!runtime.idle_open);
    assert!(
        error
            .args
            .iter()
            .any(|(name, value)| *name == "cleanup_error" && value.contains("E_INVALID_ARGS")),
        "the cleanup failure is attached: {:?}",
        error.args
    );
    assert!(error.args.iter().any(|(name, _)| *name == "chunk"));
    // The failed release is the runtime's own leak; the rest of the ring is
    // still released.
    let live = runtime.buffers.keys().copied().filter(|id| *id > 2).count();
    assert_eq!(live, 1, "every ring allocation but the failed release");
}
