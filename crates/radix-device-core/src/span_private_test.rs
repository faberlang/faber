use super::*;
use crate::device_identity::PhysicalDeviceId;
use crate::discovery::{DeviceCapabilities, DeviceDiscoverySnapshot};
use crate::partition::{DeviceBinding, MemoryBudget, SafePhysicalLimit, VirtualDevicePartitionId};
use crate::runtime::{
    BufferWindow, LaunchWindow, PartitionBinding, PartitionOperation, PeerEndpoint, PeerSource,
    StreamEvent,
};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const ZERO_RANGE: [u8; 8] = [0; 8];

#[derive(Clone, Debug, PartialEq, Eq)]
enum Call {
    Launch {
        child: u32,
        start: u64,
        end: u64,
        origin: u64,
    },
    Copy {
        from: u32,
        to: u32,
        len: u64,
    },
    HostRead(u32),
    HostWrite(u32),
    HostWait(u32),
    Record(u32, u64),
    Wait(u32, u64),
    ReplicaRead {
        child: u32,
        value: i32,
    },
}

#[derive(Clone, Default)]
struct Rig {
    calls: Arc<Mutex<Vec<Call>>>,
    buffers: Arc<Mutex<BTreeMap<u64, Vec<u8>>>>,
    peer_ranges: Arc<Mutex<BTreeMap<u64, Vec<u8>>>>,
    next: Arc<AtomicU64>,
    children: Arc<AtomicU64>,
}

impl Rig {
    fn id(&self) -> u64 {
        self.next.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn calls(&self) -> Vec<Call> {
        self.calls.lock().expect("call log").clone()
    }

    fn note(&self, call: Call) {
        self.calls.lock().expect("call log").push(call);
    }
}

struct WindowToy {
    rig: Rig,
    child: u32,
    partition: Option<VirtualDevice>,
}

impl WindowToy {
    fn handle(&self, kind: DeviceHandleKind, id: u64) -> DeviceHandle {
        let partition = self.partition.as_ref().expect("partition opened");
        DeviceHandle {
            class: DeviceClass::Cpu,
            kind,
            id,
            device: partition.bound_device().expect("device").clone(),
            partition: partition.partition_id(),
        }
    }

    fn local_index(global: u64, origin_bytes: u64) -> HostResult<usize> {
        let global_bytes = global
            .checked_mul(4)
            .ok_or_else(|| HostError::invalid_args("test lane offset overflows"))?;
        usize::try_from(
            global_bytes
                .checked_sub(origin_bytes)
                .ok_or_else(|| HostError::invalid_args("test lane precedes its window"))?,
        )
        .map_err(|_| HostError::invalid_args("test local offset overflows"))
    }
}

impl DeviceRuntime for WindowToy {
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

    fn compile(&mut self, _source: &ModuleSource) -> HostResult<ModuleId> {
        Ok(ModuleId::new(self.rig.id()))
    }

    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        let id = self.rig.id();
        let len = usize::try_from(len_bytes)
            .map_err(|_| HostError::invalid_args("test allocation exceeds address space"))?;
        self.rig
            .buffers
            .lock()
            .expect("buffer store")
            .insert(id, vec![0; len]);
        Ok(self.handle(DeviceHandleKind::Buffer { len_bytes }, id))
    }

    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        Err(HostError::device_unsupported("window test runtime"))
    }

    fn write(&mut self, buffer: DeviceHandle, offset: u64, bytes: &[u8]) -> HostResult<()> {
        self.rig.note(Call::HostWrite(self.child));
        let mut buffers = self.rig.buffers.lock().expect("buffer store");
        let target = buffers
            .get_mut(&buffer.id)
            .ok_or_else(|| HostError::device_invalid_handle("test buffer missing"))?;
        let start = usize::try_from(offset)
            .map_err(|_| HostError::invalid_args("test write offset overflows"))?;
        let end = start
            .checked_add(bytes.len())
            .ok_or_else(|| HostError::invalid_args("test write end overflows"))?;
        target
            .get_mut(start..end)
            .ok_or_else(|| HostError::invalid_args("test write exceeds allocation"))?
            .copy_from_slice(bytes);
        Ok(())
    }

    fn read(&mut self, buffer: DeviceHandle, offset: u64, len: u64) -> HostResult<Vec<u8>> {
        self.rig.note(Call::HostRead(self.child));
        let buffers = self.rig.buffers.lock().expect("buffer store");
        let target = buffers
            .get(&buffer.id)
            .ok_or_else(|| HostError::device_invalid_handle("test buffer missing"))?;
        let start = usize::try_from(offset)
            .map_err(|_| HostError::invalid_args("test read offset overflows"))?;
        let end = usize::try_from(
            offset
                .checked_add(len)
                .ok_or_else(|| HostError::invalid_args("test read end overflows"))?,
        )
        .map_err(|_| HostError::invalid_args("test read end exceeds address space"))?;
        Ok(target
            .get(start..end)
            .ok_or_else(|| HostError::invalid_args("test read exceeds allocation"))?
            .to_vec())
    }

    fn launch(
        &mut self,
        _module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        _geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        if entry == "faber_private_sum_i32_combine" {
            let (partial, _, _) = SpanningRuntime::buffer_arg(args, 0)?;
            let (destination, _, _) = SpanningRuntime::buffer_arg(args, 1)?;
            let (status, _, _) = SpanningRuntime::buffer_arg(args, 3)?;
            let Some(Arg::Bytes(count)) = args.get(2) else {
                panic!("sum count");
            };
            let count = u32::from_le_bytes((*count).try_into().expect("count")) as usize;
            let mut buffers = self.rig.buffers.lock().expect("buffers");
            let sums = &buffers[&partial];
            let sum: i64 = (0..count)
                .map(|i| i64::from_le_bytes(sums[i * 16..i * 16 + 8].try_into().expect("partial")))
                .sum();
            match i32::try_from(sum) {
                Ok(sum) => {
                    buffers.get_mut(&destination).expect("destination")[..4]
                        .copy_from_slice(&sum.to_le_bytes());
                    buffers.get_mut(&status).expect("status")[..4].fill(0);
                }
                Err(_) => buffers.get_mut(&status).expect("status")[..4]
                    .copy_from_slice(&1_u32.to_le_bytes()),
            }
            return Ok(LaunchId::new(self.rig.id()));
        }
        Err(HostError::device_unsupported(
            "the private window test expects launch_windowed",
        ))
    }

    fn launch_windowed(
        &mut self,
        _module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        _geometry: LaunchGeometry,
        window: &LaunchWindow,
    ) -> HostResult<LaunchId> {
        if entry == "faber_private_sum_i32_partial" {
            let (source, _, _) = SpanningRuntime::buffer_arg(args, 0)?;
            let (partial, _, _) = SpanningRuntime::buffer_arg(args, 1)?;
            let (Some(Arg::Bytes(bounds)), Some(Arg::Bytes(origin_slot))) =
                (args.get(2), args.get(3))
            else {
                panic!("sum uniforms");
            };
            let start = u32::from_le_bytes(bounds[..4].try_into().expect("start")) as usize;
            let end = u32::from_le_bytes(bounds[4..].try_into().expect("end")) as usize;
            let origin = u64::from_le_bytes(origin_slot[..8].try_into().expect("origin")) as usize;
            let slot = u64::from_le_bytes(origin_slot[8..].try_into().expect("slot")) as usize;
            assert_eq!((window.lane_start, window.lane_end), (0, 1));
            assert_eq!(window.buffers[0].origin_bytes, origin as u64 * 4);
            let mut buffers = self.rig.buffers.lock().expect("buffers");
            let input = &buffers[&source];
            let sum: i64 = (start..end)
                .map(|i| {
                    let at = (i - origin) * 4;
                    i64::from(i32::from_le_bytes(
                        input[at..at + 4].try_into().expect("term"),
                    ))
                })
                .sum();
            buffers.get_mut(&partial).expect("partial")[slot * 16..slot * 16 + 8]
                .copy_from_slice(&sum.to_le_bytes());
            self.rig.note(Call::Launch {
                child: self.child,
                start: start as u64,
                end: end as u64,
                origin: origin as u64 * 4,
            });
            return Ok(LaunchId::new(self.rig.id()));
        }
        if entry == "consume_untyped_replica" {
            let (Some(Arg::Buffer { .. }), Some(Arg::Bytes(range)), Some(Arg::Buffer { id, .. })) =
                (args.first(), args.get(1), args.get(2))
            else {
                return Err(HostError::invalid_args("test replica read ABI mismatch"));
            };
            let descriptor = window
                .buffers
                .iter()
                .find(|descriptor| descriptor.binding == 0)
                .ok_or_else(|| HostError::invalid_args("test buffer window is absent"))?;
            let start = u64::from(u32::from_le_bytes(
                range[..4].try_into().expect("range start"),
            ));
            let end = u64::from(u32::from_le_bytes(
                range[4..].try_into().expect("range end"),
            ));
            if (start, end) != (window.lane_start, window.lane_end)
                || descriptor.logical_bytes != 1031 * 4
            {
                return Err(HostError::invalid_args("test replica read window mismatch"));
            }
            let buffers = self.rig.buffers.lock().expect("buffer store");
            let bytes = buffers
                .get(id)
                .ok_or_else(|| HostError::device_invalid_handle("test replica missing"))?;
            let value = i32::from_le_bytes(bytes[..4].try_into().expect("replica value"));
            drop(buffers);
            self.rig.note(Call::ReplicaRead {
                child: self.child,
                value,
            });
            return Ok(LaunchId::new(self.rig.id()));
        }
        let (buffer, range) = match (args.first(), args.get(1)) {
            (Some(Arg::Buffer { id, .. }), Some(Arg::Bytes(range))) if range.len() == 8 => {
                (*id, range)
            }
            _ => return Err(HostError::invalid_args("test window launch ABI mismatch")),
        };
        let descriptor: &BufferWindow = window
            .buffers
            .iter()
            .find(|descriptor| descriptor.binding == 0)
            .ok_or_else(|| HostError::invalid_args("test buffer window is absent"))?;
        let start = u64::from(u32::from_le_bytes(
            range[..4].try_into().expect("range word"),
        ));
        let end = u64::from(u32::from_le_bytes(
            range[4..].try_into().expect("range word"),
        ));
        if (start, end) != (window.lane_start, window.lane_end) {
            return Err(HostError::invalid_args(
                "test lane range disagrees with window",
            ));
        }
        let origin = descriptor.origin_bytes;
        let mut buffers = self.rig.buffers.lock().expect("buffer store");
        let data = buffers
            .get_mut(&buffer)
            .ok_or_else(|| HostError::device_invalid_handle("test launch buffer missing"))?;
        if descriptor.logical_bytes != 1031 * 4
            || origin + u64::try_from(data.len()).expect("allocation fits")
                > descriptor.logical_bytes
        {
            return Err(HostError::invalid_args(
                "test private buffer extent mismatch",
            ));
        }
        match entry {
            "initialize" | "initialize_fault" => {
                if entry == "initialize_fault"
                    && !matches!(
                        args.get(2),
                        Some(Arg::Buffer {
                            offset_bytes: 16,
                            span_bytes: 16,
                            ..
                        })
                    )
                {
                    return Err(HostError::invalid_args(
                        "test fault record view was not preserved",
                    ));
                }
                for lane in start..end {
                    let at = Self::local_index(lane, origin)?;
                    data[at..at + 4]
                        .copy_from_slice(&u32::try_from(lane).expect("lane fits").to_le_bytes());
                }
            }
            "advance" => {
                let before = data.clone();
                let mut after = before.clone();
                for lane in start..end {
                    let center_at = Self::local_index(lane, origin)?;
                    let center = u32::from_le_bytes(
                        before[center_at..center_at + 4].try_into().expect("center"),
                    );
                    let left = if lane == 0 {
                        center
                    } else {
                        let at = Self::local_index(lane - 1, origin)?;
                        u32::from_le_bytes(before[at..at + 4].try_into().expect("left"))
                    };
                    let right = if lane == 1030 {
                        center
                    } else {
                        let at = Self::local_index(lane + 1, origin)?;
                        u32::from_le_bytes(before[at..at + 4].try_into().expect("right"))
                    };
                    after[center_at..center_at + 4].copy_from_slice(
                        &left.wrapping_add(center).wrapping_add(right).to_le_bytes(),
                    );
                }
                *data = after;
            }
            _ => return Err(HostError::invalid_args("unexpected test entry")),
        }
        self.rig.note(Call::Launch {
            child: self.child,
            start,
            end,
            origin,
        });
        Ok(LaunchId::new(self.rig.id()))
    }

    fn sync(&mut self) -> HostResult<()> {
        self.rig.note(Call::HostWait(self.child));
        Ok(())
    }

    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        self.rig
            .buffers
            .lock()
            .expect("buffer store")
            .remove(&handle.id);
        Ok(())
    }

    fn peer_endpoint(&self) -> Option<PeerEndpoint> {
        Some(PeerEndpoint {
            device: self.child,
            context: 100 + u64::from(self.child),
        })
    }

    fn link_to(&mut self, _peer: PeerEndpoint) -> HostResult<PeerLinkClass> {
        Ok(PeerLinkClass::Peer)
    }

    fn peer_source(
        &mut self,
        buffer: &DeviceHandle,
        offset: u64,
        len: u64,
    ) -> HostResult<PeerSource> {
        let buffers = self.rig.buffers.lock().expect("buffer store");
        let bytes = buffers
            .get(&buffer.id)
            .ok_or_else(|| HostError::device_invalid_handle("test source missing"))?;
        let start = usize::try_from(offset)
            .map_err(|_| HostError::invalid_args("test peer source offset overflows"))?;
        let end = usize::try_from(
            offset
                .checked_add(len)
                .ok_or_else(|| HostError::invalid_args("test peer source end overflows"))?,
        )
        .map_err(|_| HostError::invalid_args("test peer source end exceeds address space"))?;
        let snapshot = bytes
            .get(start..end)
            .ok_or_else(|| HostError::invalid_args("test peer source exceeds allocation"))?
            .to_vec();
        drop(buffers);
        let address = self.rig.id();
        self.rig
            .peer_ranges
            .lock()
            .expect("peer ranges")
            .insert(address, snapshot);
        Ok(PeerSource {
            endpoint: self.peer_endpoint().expect("endpoint"),
            address,
            len,
        })
    }

    fn record_event(&mut self) -> HostResult<StreamEvent> {
        let event = self.rig.id();
        self.rig.note(Call::Record(self.child, event));
        Ok(StreamEvent(event))
    }

    fn wait_event(&mut self, event: StreamEvent) -> HostResult<()> {
        self.rig.note(Call::Wait(self.child, event.0));
        Ok(())
    }

    fn copy_from_peer(
        &mut self,
        buffer: &DeviceHandle,
        offset: u64,
        source: &PeerSource,
        after: Option<StreamEvent>,
    ) -> HostResult<()> {
        if let Some(event) = after {
            self.rig.note(Call::Wait(self.child, event.0));
        }
        let bytes = self
            .rig
            .peer_ranges
            .lock()
            .expect("peer ranges")
            .get(&source.address)
            .cloned()
            .ok_or_else(|| HostError::device_invalid_handle("test peer source expired"))?;
        let mut buffers = self.rig.buffers.lock().expect("buffer store");
        let target = buffers
            .get_mut(&buffer.id)
            .ok_or_else(|| HostError::device_invalid_handle("test destination missing"))?;
        let start = usize::try_from(offset)
            .map_err(|_| HostError::invalid_args("test peer destination offset overflows"))?;
        let end = start
            .checked_add(bytes.len())
            .ok_or_else(|| HostError::invalid_args("test peer destination end overflows"))?;
        target
            .get_mut(start..end)
            .ok_or_else(|| HostError::invalid_args("test peer destination exceeds allocation"))?
            .copy_from_slice(&bytes);
        drop(buffers);
        self.rig.note(Call::Copy {
            from: source.endpoint.device,
            to: self.child,
            len: source.len,
        });
        Ok(())
    }

    fn stats(&self) -> RuntimeStats {
        RuntimeStats::default()
    }
}

fn test_partitions(count: u64) -> Vec<VirtualDevice> {
    (0..count)
        .map(|index| {
            VirtualDevice::implicit_local(
                VirtualDevicePartitionId::new(index + 1),
                DeviceClass::Cpu,
                DeviceBinding::Physical(PhysicalDeviceId::cpu(format!("window-{index}"))),
                DeviceCapabilities {
                    compute_capability: crate::discovery::ComputeCapability { major: 0, minor: 0 },
                    sm_count: 0,
                    dtype_surface: crate::discovery::DtypeSurface::empty(),
                    max_threads_per_workgroup: 128,
                    workgroup_shared_memory_min_bytes: 0,
                    workgroup_shared_memory_max_bytes: 0,
                    collective_width: 1,
                    unified_memory: true,
                },
                MemoryBudget::new(1 << 20),
                SafePhysicalLimit::new(1 << 20),
            )
            .expect("partition admission")
        })
        .collect()
}

fn open_window(count: u64) -> (SpanningRuntime, ModuleId, Rig) {
    let rig = Rig::default();
    let made = rig.clone();
    let mut runtime = SpanningRuntime::new(Box::new(move || {
        let child = made.children.fetch_add(1, Ordering::Relaxed) as u32;
        Ok(Box::new(WindowToy {
            rig: made.clone(),
            child,
            partition: None,
        }) as Box<dyn DeviceRuntime>)
    }))
    .expect("first child");
    runtime.discover().expect("discover");
    runtime
        .open_partitions(&test_partitions(count))
        .expect("open partitions");
    let module = runtime
        .compile(&ModuleSource::new(
            "private-window",
            vec!["initialize".to_owned(), "advance".to_owned()],
        ))
        .expect("compile");
    (runtime, module, rig)
}

fn window_args<'a>(buffer: &DeviceHandle, elements: u64, range: &'a [u8; 8]) -> [Arg<'a>; 2] {
    [
        Arg::Buffer {
            id: buffer.id,
            offset_bytes: 0,
            span_bytes: elements * 4,
        },
        Arg::Bytes(range),
    ]
}

fn private_split(elements: u64) -> LaunchSpan {
    LaunchSpan::Split {
        lane_range_arg: crate::runtime::InlineWord {
            argument: 1,
            offset_bytes: 0,
        },
        lanes: elements,
        own_writes: vec![UnitWrite {
            argument: 0,
            base_bytes: 0,
            bytes_per_unit: 4,
            extent: UnitExtent::Whole,
        }],
        min_nonzero_u32: Vec::new(),
        fault_records: Vec::new(),
        slab_bindings: Vec::new(),
    }
}

fn lane_binding(
    read_offsets: Option<(i64, i64)>,
    origin_argument: Option<crate::runtime::InlineWord>,
) -> PartitionBinding {
    PartitionBinding {
        argument: 0,
        origin_argument,
        element_bytes: 4,
        elements: 1031,
        read_offsets,
        written: true,
    }
}

fn configure_lanes(
    runtime: &mut SpanningRuntime,
    module: ModuleId,
    entry: &str,
    binding: PartitionBinding,
) {
    runtime
        .configure_partitioned_launch(
            module,
            entry,
            PartitionOperation::Lanes {
                lanes: 1031,
                bindings: vec![binding],
                fault_binding: None,
            },
        )
        .expect("typed private facts");
}

#[test]
fn private_lane_windows_preserve_fault_arena_subranges() {
    const ELEMENTS: u64 = 1031;
    let (mut runtime, module, _) = open_window(6);
    let buffer = runtime
        .alloc_laid_out(
            ELEMENTS * 4,
            &Layout::Slab(SlabSpec {
                row_bytes: 4,
                align_rows: 1,
                halo_bytes: 0,
            }),
        )
        .expect("private slab");
    runtime
        .write(buffer.clone(), 0, &vec![0_u8; (ELEMENTS * 4) as usize])
        .expect("write slab");
    let fault = runtime.alloc(64).expect("replicated fault arena");
    runtime
        .write(fault.clone(), 0, &[0_u8; 64])
        .expect("zero faults");
    let args = [
        Arg::Buffer {
            id: buffer.id,
            offset_bytes: 0,
            span_bytes: ELEMENTS * 4,
        },
        Arg::Bytes(&ZERO_RANGE),
        Arg::Buffer {
            id: fault.id,
            offset_bytes: 16,
            span_bytes: 16,
        },
    ];
    runtime
        .configure_partitioned_launch(
            module,
            "initialize_fault",
            PartitionOperation::Lanes {
                lanes: ELEMENTS,
                bindings: vec![lane_binding(None, None)],
                fault_binding: Some(2),
            },
        )
        .expect("typed private facts");
    let faulting_split = LaunchSpan::Split {
        lane_range_arg: crate::runtime::InlineWord {
            argument: 1,
            offset_bytes: 0,
        },
        lanes: ELEMENTS,
        own_writes: vec![UnitWrite {
            argument: 0,
            base_bytes: 0,
            bytes_per_unit: 4,
            extent: UnitExtent::Whole,
        }],
        min_nonzero_u32: vec![2],
        fault_records: Vec::new(),
        slab_bindings: Vec::new(),
    };
    runtime
        .launch_spanned(
            module,
            "initialize_fault",
            &args,
            LaunchGeometry::new([17, 1, 1], [64, 1, 1]),
            &faulting_split,
        )
        .expect("fault records may bind an aligned arena subrange");
}

#[test]
fn private_lane_windows_use_the_shared_halo_plan_and_keep_peer_copies_off_host() {
    const ELEMENTS: u64 = 1031;
    let (mut runtime, module, rig) = open_window(6);
    let buffer = runtime
        .alloc_laid_out(
            ELEMENTS * 4,
            &Layout::Slab(SlabSpec {
                row_bytes: 4,
                align_rows: 1,
                halo_bytes: 4,
            }),
        )
        .expect("private slab");
    runtime
        .write(buffer.clone(), 0, &vec![0_u8; (ELEMENTS * 4) as usize])
        .expect("seed owner and halo ranges");
    let args = window_args(&buffer, ELEMENTS, &ZERO_RANGE);
    let geometry = LaunchGeometry::new([17, 1, 1], [64, 1, 1]);
    configure_lanes(&mut runtime, module, "initialize", lane_binding(None, None));
    runtime
        .launch_spanned(
            module,
            "initialize",
            &args,
            geometry,
            &private_split(ELEMENTS),
        )
        .expect("owned initialization");

    let before_advance = rig.calls().len();
    configure_lanes(
        &mut runtime,
        module,
        "advance",
        lane_binding(Some((-1, 1)), None),
    );
    runtime
        .launch_spanned(module, "advance", &args, geometry, &private_split(ELEMENTS))
        .expect("halo-backed lane launch");
    let after_advance = rig.calls();
    let during_advance = &after_advance[before_advance..];
    assert!(
        during_advance.iter().all(|call| !matches!(
            call,
            Call::HostRead(_) | Call::HostWrite(_) | Call::HostWait(_)
        )),
        "peer halo exchange must stay on device streams: {during_advance:?}"
    );
    let copies: Vec<_> = during_advance
        .iter()
        .filter_map(|call| match call {
            Call::Copy { from, to, len } => Some((*from, *to, *len)),
            _ => None,
        })
        .collect();
    assert_eq!(
        copies.len(),
        10,
        "each side of five owner boundaries copies"
    );
    assert!(copies.iter().all(|(_, _, bytes)| *bytes == 4));

    let launches: Vec<_> = after_advance
        .iter()
        .filter_map(|call| match call {
            Call::Launch {
                child,
                start,
                end,
                origin,
            } => Some((*child, *start, *end, *origin)),
            _ => None,
        })
        .filter(|(_, _, _, origin)| *origin != 0)
        .collect();
    assert_eq!(
        launches.len(),
        10,
        "six initial and six advance launches include nonzero origins"
    );
    assert!(launches.iter().all(|(_, start, end, _)| start < end));

    let bytes = runtime
        .read(buffer, 0, ELEMENTS * 4)
        .expect("owner readback");
    let actual = bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().expect("word")))
        .collect::<Vec<_>>();
    let expected = (0..ELEMENTS)
        .map(|lane| {
            let center = lane as u32;
            let left = lane.saturating_sub(1) as u32;
            let right = (lane + 1).min(ELEMENTS - 1) as u32;
            left + center + right
        })
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);

    let span = runtime.stats().span.expect("private span stats");
    assert_eq!(span.moved_bytes, 40);
    assert_eq!(span.peer_bytes, 40);
    assert_eq!(span.host_staged_bytes, 0);
    assert_eq!(span.transfers, 10);
    assert_eq!(
        span.syncs
            .iter()
            .filter(|row| row.kind == SpanSyncKind::HostWaitAll)
            .map(|row| row.count)
            .sum::<u64>(),
        1,
        "the final host observation waits once, after peer exchanges"
    );
}

#[test]
fn private_lane_windows_refuse_missing_halos_and_invalid_origin_words() {
    const ELEMENTS: u64 = 1031;
    let (mut runtime, module, _) = open_window(6);
    let buffer = runtime
        .alloc_laid_out(
            ELEMENTS * 4,
            &Layout::Slab(SlabSpec {
                row_bytes: 4,
                align_rows: 1,
                halo_bytes: 0,
            }),
        )
        .expect("private slab");
    runtime
        .write(buffer.clone(), 0, &vec![0_u8; (ELEMENTS * 4) as usize])
        .expect("write slab");
    let geometry = LaunchGeometry::new([17, 1, 1], [64, 1, 1]);
    let args = window_args(&buffer, ELEMENTS, &ZERO_RANGE);
    configure_lanes(&mut runtime, module, "initialize", lane_binding(None, None));
    runtime
        .launch_spanned(
            module,
            "initialize",
            &args,
            geometry,
            &private_split(ELEMENTS),
        )
        .expect("initialize owner ranges");
    configure_lanes(
        &mut runtime,
        module,
        "advance",
        lane_binding(Some((-1, 1)), None),
    );
    let missing = runtime
        .launch_spanned(module, "advance", &args, geometry, &private_split(ELEMENTS))
        .expect_err("radius-one reads need halo storage");
    assert!(missing.has_arg("refusal", "private_halo_extent_too_small"));

    let mut invalid_origin = [0_u8; 16];
    invalid_origin[8] = 1;
    let args = [
        Arg::Buffer {
            id: buffer.id,
            offset_bytes: 0,
            span_bytes: ELEMENTS * 4,
        },
        Arg::Bytes(&ZERO_RANGE),
        Arg::Bytes(&invalid_origin),
    ];
    configure_lanes(
        &mut runtime,
        module,
        "initialize",
        lane_binding(
            None,
            Some(crate::runtime::InlineWord {
                argument: 2,
                offset_bytes: 0,
            }),
        ),
    );
    let invalid = runtime
        .launch_spanned(
            module,
            "initialize",
            &args,
            geometry,
            &private_split(ELEMENTS),
        )
        .expect_err("origin placeholders must be explicitly zeroed");
    assert!(invalid.has_arg("refusal", "private_slab_origin_abi_invalid"));

    runtime
        .configure_partitioned_launch(
            module,
            "advance",
            PartitionOperation::SumI32 {
                source: 0,
                destination: 0,
                elements: ELEMENTS,
            },
        )
        .expect("typed reduction facts");
    let reduction = runtime
        .launch_spanned(module, "advance", &args, geometry, &private_split(ELEMENTS))
        .expect_err("integer partial emission is a named successor");
    assert!(reduction.has_arg("refusal", "private_sum_i32_binding_invalid"));
}

#[test]
fn a_private_origin_word_on_the_lane_window_refuses_with_the_abi_identity() {
    const ELEMENTS: u64 = 1031;
    let (mut runtime, module, _) = open_window(6);
    let buffer = runtime
        .alloc_laid_out(
            ELEMENTS * 4,
            &Layout::Slab(SlabSpec {
                row_bytes: 4,
                align_rows: 1,
                halo_bytes: 0,
            }),
        )
        .expect("private slab");
    runtime
        .write(buffer.clone(), 0, &vec![0_u8; (ELEMENTS * 4) as usize])
        .expect("write slab");
    let third_argument = [0u8; 8];
    let args = [
        Arg::Buffer {
            id: buffer.id,
            offset_bytes: 0,
            span_bytes: ELEMENTS * 4,
        },
        Arg::Bytes(&ZERO_RANGE),
        Arg::Bytes(&third_argument),
    ];
    configure_lanes(
        &mut runtime,
        module,
        "initialize",
        lane_binding(
            None,
            Some(crate::runtime::InlineWord {
                argument: 1,
                offset_bytes: 0,
            }),
        ),
    );
    let invalid = runtime
        .launch_spanned(
            module,
            "initialize",
            &args,
            LaunchGeometry::new([17, 1, 1], [64, 1, 1]),
            &private_split(ELEMENTS),
        )
        .expect_err("origin may not overlap the lane window");
    assert!(invalid.has_arg("refusal", "private_slab_origin_abi_invalid"));
}

fn sum_arguments(
    source: &DeviceHandle,
    destination: &DeviceHandle,
    count: u64,
) -> [Arg<'static>; 2] {
    [
        Arg::Buffer {
            id: source.id,
            offset_bytes: 0,
            span_bytes: count * 4,
        },
        Arg::Buffer {
            id: destination.id,
            offset_bytes: 0,
            span_bytes: 4,
        },
    ]
}

#[test]
fn private_untyped_replica_sum_coherence() {
    const ELEMENTS: u64 = 1031;
    let (mut runtime, module, rig) = open_window(2);
    let source = runtime
        .alloc_laid_out(
            ELEMENTS * 4,
            &Layout::Slab(SlabSpec {
                row_bytes: 4,
                align_rows: 1,
                halo_bytes: 0,
            }),
        )
        .expect("sum source");
    let sum_input = vec![1_i32; ELEMENTS as usize]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect::<Vec<_>>();
    runtime
        .write(source.clone(), 0, &sum_input)
        .expect("initialize sum source");
    let destination = runtime.alloc(4).expect("sum destination");
    run_private_sum(
        &mut runtime,
        module,
        &sum_arguments(&source, &destination, ELEMENTS),
        ELEMENTS,
    )
    .expect("produce replicated sum");

    let args = [
        Arg::Buffer {
            id: source.id,
            offset_bytes: 0,
            span_bytes: ELEMENTS * 4,
        },
        Arg::Bytes(&ZERO_RANGE),
        Arg::Buffer {
            id: destination.id,
            offset_bytes: 0,
            span_bytes: 4,
        },
    ];
    let geometry = LaunchGeometry::new([17, 1, 1], [64, 1, 1]);
    let split = LaunchSpan::Split {
        lane_range_arg: crate::runtime::InlineWord {
            argument: 1,
            offset_bytes: 0,
        },
        lanes: ELEMENTS,
        own_writes: Vec::new(),
        min_nonzero_u32: Vec::new(),
        fault_records: Vec::new(),
        slab_bindings: Vec::new(),
    };
    let configure = |runtime: &mut SpanningRuntime| {
        runtime
            .configure_partitioned_launch(
                module,
                "consume_untyped_replica",
                PartitionOperation::Lanes {
                    lanes: ELEMENTS,
                    bindings: vec![PartitionBinding {
                        argument: 0,
                        origin_argument: None,
                        element_bytes: 4,
                        elements: ELEMENTS,
                        read_offsets: None,
                        written: false,
                    }],
                    fault_binding: None,
                },
            )
            .expect("typed lane facts");
    };

    rig.calls.lock().expect("calls").clear();
    configure(&mut runtime);
    runtime
        .launch_spanned(module, "consume_untyped_replica", &args, geometry, &split)
        .expect("consume current replicated input");
    let observed = rig
        .calls()
        .into_iter()
        .filter_map(|call| match call {
            Call::ReplicaRead { child, value } => Some((child, value)),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(observed, vec![(0, ELEMENTS as i32), (1, ELEMENTS as i32)]);
    assert!(rig.calls().iter().any(|call| matches!(
        call,
        Call::Copy {
            from: 0,
            to: 1,
            len: 4
        }
    )));

    rig.calls.lock().expect("calls").clear();
    configure(&mut runtime);
    runtime
        .launch_spanned(module, "consume_untyped_replica", &args, geometry, &split)
        .expect("reuse current replicated input");
    assert!(
        rig.calls()
            .iter()
            .all(|call| !matches!(call, Call::Copy { .. })),
        "current replicas need no coherence transfer"
    );
}

fn run_private_sum(
    runtime: &mut SpanningRuntime,
    module: ModuleId,
    args: &[Arg<'_>],
    count: u64,
) -> HostResult<LaunchId> {
    runtime.configure_partitioned_launch(
        module,
        "sum",
        PartitionOperation::SumI32 {
            source: 0,
            destination: 1,
            elements: count,
        },
    )?;
    runtime.launch_spanned(
        module,
        "sum",
        args,
        LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        &LaunchSpan::Replicate,
    )
}

#[test]
fn private_sum_exact_partials_move_only_scalars_and_reuse_scratch() {
    let (mut runtime, module, rig) = open_window(3);
    let values = [
        i32::MAX,
        i32::MAX,
        0,
        0,
        -i32::MAX,
        -i32::MAX,
        0,
        0,
        3,
        -3,
        0,
        0,
    ];
    let source = runtime
        .alloc_laid_out(
            48,
            &Layout::Slab(SlabSpec {
                row_bytes: 4,
                align_rows: 1,
                halo_bytes: 0,
            }),
        )
        .expect("source");
    runtime
        .write(
            source.clone(),
            0,
            &values
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .expect("write source");
    let destination = runtime.alloc(4).expect("destination");
    let args = sum_arguments(&source, &destination, 12);
    rig.calls.lock().expect("calls").clear();
    run_private_sum(&mut runtime, module, &args, 12).expect("sum");
    assert_eq!(
        runtime.read(destination.clone(), 0, 4).expect("result"),
        0_i32.to_le_bytes()
    );
    let first = runtime.machine.scratch[&module.get()].clone();
    let allocations = rig.buffers.lock().expect("buffers").len();
    run_private_sum(&mut runtime, module, &args, 12).expect("repeat");
    assert_eq!(
        runtime.machine.scratch[&module.get()].partials,
        first.partials
    );
    assert_eq!(runtime.machine.scratch[&module.get()].status, first.status);
    assert_eq!(rig.buffers.lock().expect("buffers").len(), allocations);
    let copies: Vec<_> = rig
        .calls()
        .into_iter()
        .filter_map(|call| match call {
            Call::Copy { from, to, len } => Some((from, to, len)),
            _ => None,
        })
        .collect();
    assert_eq!(copies, [(1, 0, 8), (2, 0, 8), (1, 0, 8), (2, 0, 8)]);
    assert_eq!(
        rig.calls()
            .iter()
            .filter(|call| matches!(call, Call::HostRead(_)))
            .count(),
        3,
        "two status words and one explicit result observation; no host field read"
    );
    assert!(
        !rig.calls()
            .iter()
            .any(|call| matches!(call, Call::HostWrite(_))),
        "GPU partial and combine overwrite every consumed scratch/status word"
    );
    assert_eq!(runtime.span.moved_bytes, 32);
    assert!(
        super::sync::rows(runtime.sync.row("sum").expect("sum entry"))
            .iter()
            .any(|row| row.kind == SpanSyncKind::CollectivePartials && row.bytes == 32)
    );
    let mut handle = destination;
    handle.kind = DeviceHandleKind::Module;
    handle.id = module.get();
    runtime
        .release(handle)
        .expect("module releases cached scratch");
    assert!(runtime.machine.scratch.is_empty());
    assert!(
        !runtime
            .machine
            .buffers
            .entries
            .contains_key(&first.partials.id)
    );
    assert!(
        !rig.buffers
            .lock()
            .expect("buffers")
            .contains_key(&first.status.id)
    );
}

#[test]
fn private_sum_empty_owners_and_zero_identity() {
    let (mut runtime, module, _) = open_window(6);
    for (values, expected) in [
        (vec![7, -2], 5),
        (vec![11], 11),
        (vec![], 0),
        (vec![3, 4], 7),
    ] {
        let count = values.len() as u64;
        let source = runtime
            .alloc_laid_out(
                count * 4,
                &Layout::Slab(SlabSpec {
                    row_bytes: 4,
                    align_rows: 1,
                    halo_bytes: 0,
                }),
            )
            .expect("source");
        runtime
            .write(
                source.clone(),
                0,
                &values
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .expect("input");
        let destination = runtime.alloc(4).expect("destination");
        run_private_sum(
            &mut runtime,
            module,
            &sum_arguments(&source, &destination, count),
            count,
        )
        .expect("sum");
        assert_eq!(
            runtime.read(destination, 0, 4).expect("result"),
            i32::to_le_bytes(expected)
        );
    }
}

#[test]
fn private_sum_overflow_leaves_destination_and_invalidates_completion() {
    let (mut runtime, module, _) = open_window(2);
    let source = runtime
        .alloc_laid_out(
            8,
            &Layout::Slab(SlabSpec {
                row_bytes: 4,
                align_rows: 1,
                halo_bytes: 0,
            }),
        )
        .expect("source");
    runtime
        .write(
            source.clone(),
            0,
            &[i32::MAX, 1]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .expect("input");
    let destination = runtime.alloc(4).expect("destination");
    runtime
        .write(destination.clone(), 0, &19_i32.to_le_bytes())
        .expect("sentinel");
    let error = run_private_sum(
        &mut runtime,
        module,
        &sum_arguments(&source, &destination, 2),
        2,
    )
    .expect_err("store overflow");
    assert_eq!(error.code, crate::error::E_DEVICE_KERNEL_FAULT);
    assert!(error.has_arg("reason", "numeric_store_overflow"));
    assert!(error.has_arg("dtype", "i32"));
    assert!(error.has_arg("operation", "sum"));
    assert_eq!(error.launch_ids.len(), 1);
    assert_eq!(
        runtime.read(destination, 0, 4).expect("unchanged"),
        19_i32.to_le_bytes()
    );
    assert!(runtime.machine.operations.completion().is_none());
    runtime
        .configure_partitioned_launch(
            module,
            "finish",
            PartitionOperation::CompletedStage {
                producer_entry: "sum".into(),
            },
        )
        .expect("configure");
    let error = runtime
        .launch_spanned(
            module,
            "finish",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::Replicate,
        )
        .expect_err("no successful producer");
    assert!(error.has_arg("refusal", "private_completed_stage_unproven"));
}

#[test]
fn private_sum_completion_is_single_use_and_checks_the_producer() {
    let (mut runtime, module, rig) = open_window(2);
    let source = runtime.alloc(4).expect("source");
    runtime
        .write(source.clone(), 0, &7_i32.to_le_bytes())
        .expect("input");
    let destination = runtime.alloc(4).expect("destination");
    let args = sum_arguments(&source, &destination, 1);
    let geometry = LaunchGeometry::new([1, 1, 1], [1, 1, 1]);
    let complete = |runtime: &mut SpanningRuntime, producer: &str| {
        runtime.configure_partitioned_launch(
            module,
            "finish",
            PartitionOperation::CompletedStage {
                producer_entry: producer.to_owned(),
            },
        )?;
        runtime.launch_spanned(module, "finish", &[], geometry, &LaunchSpan::Replicate)
    };
    run_private_sum(&mut runtime, module, &args, 1).expect("producer");
    let calls = rig.calls().len();
    complete(&mut runtime, "sum").expect("matching completion");
    assert_eq!(
        rig.calls().len(),
        calls,
        "completion encodes no physical launch"
    );
    assert!(
        complete(&mut runtime, "sum")
            .expect_err("single use")
            .has_arg("refusal", "private_completed_stage_unproven")
    );
    run_private_sum(&mut runtime, module, &args, 1).expect("producer again");
    assert!(
        complete(&mut runtime, "another_sum")
            .expect_err("producer mismatch")
            .has_arg("refusal", "private_completed_stage_unproven")
    );
    assert!(
        complete(&mut runtime, "sum")
            .expect_err("mismatch consumed token")
            .has_arg("refusal", "private_completed_stage_unproven")
    );
    run_private_sum(&mut runtime, module, &args, 1).expect("producer again");
    runtime
        .configure_partitioned_launch(
            module,
            "next",
            PartitionOperation::Lanes {
                lanes: 1,
                bindings: Vec::new(),
                fault_binding: None,
            },
        )
        .expect("intervening operation");
    assert!(runtime.machine.operations.completion().is_none());
    assert!(
        runtime
            .launch_spanned(module, "next", &[], geometry, &LaunchSpan::Replicate)
            .is_err()
    );
    assert!(
        complete(&mut runtime, "sum")
            .expect_err("intervening operation invalidated token")
            .has_arg("refusal", "private_completed_stage_unproven")
    );
    run_private_sum(&mut runtime, module, &args, 1).expect("producer again");
    runtime
        .configure_partitioned_launch(
            module,
            "finish",
            PartitionOperation::CompletedStage {
                producer_entry: "sum".into(),
            },
        )
        .expect("configure completion");
    let stale = runtime
        .launch_spanned(module, "wrong", &[], geometry, &LaunchSpan::Replicate)
        .expect_err("mismatched launch consumes pending facts");
    assert!(stale.has_arg("refusal", "private_partition_operation_stale"));
    assert!(
        complete(&mut runtime, "sum")
            .expect_err("stale launch invalidated completion")
            .has_arg("refusal", "private_completed_stage_unproven")
    );
}

#[test]
fn private_sum_refuses_stale_owners_and_representation_overflow_before_encoding() {
    let (mut runtime, module, rig) = open_window(2);
    let source = runtime.alloc(8).expect("source");
    runtime.write(source.clone(), 0, &[0; 8]).expect("input");
    let destination = runtime.alloc(4).expect("destination");
    let allocated = rig.buffers.lock().expect("buffers").len();
    rig.calls.lock().expect("calls").clear();
    let too_many = u64::from(u32::MAX) + 1;
    let error = run_private_sum(
        &mut runtime,
        module,
        &sum_arguments(&source, &destination, too_many),
        too_many,
    )
    .expect_err("exact i64 representation contract");
    assert!(error.has_arg("refusal", "private_sum_i32_extent_invalid"));
    runtime
        .machine
        .buffers
        .entries
        .get_mut(&source.id)
        .expect("source")
        .residency
        .valid[1]
        .remove(4, 8);
    let error = run_private_sum(
        &mut runtime,
        module,
        &sum_arguments(&source, &destination, 2),
        2,
    )
    .expect_err("stale owner");
    assert!(error.has_arg("refusal", "private_sum_i32_owner_stale"));
    assert_eq!(rig.buffers.lock().expect("buffers").len(), allocated);
    assert!(
        rig.calls().is_empty(),
        "preflight cannot encode or read anything"
    );
}
