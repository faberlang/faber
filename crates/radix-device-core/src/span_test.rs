//! Spanning runtime over toy children that run two kernels. Entry `k`: lane
//! `l` (grid position plus the range's first lane) below the range end and the
//! domain writes `3 l + 1` at its own `u32` element of argument 0, and lanes
//! listed as faulting record `l + 1` into word 0 of argument 2 by the minimum
//! nonzero word. Entry `double`: every lane writes twice its element of
//! argument 0 into its element of argument 2. Entries `partial` and
//! `combine` are a toy whole-grid reduction over the `u32` input at argument
//! 0 in workgroups of 4: `partial` writes the sum of workgroup `w`'s four
//! elements (`w` = grid workgroup plus the range's first) into slot `w` of
//! the partials at argument 2; `combine` sums the `ceil(n / 4)` partials into
//! word 0 of argument 3.

use super::*;
use crate::device_identity::{DeviceHealthGeneration, DeviceOrdinal, PhysicalDeviceId};
use crate::discovery::{
    ComputeCapability, DeviceCapabilities, DeviceDiscoveryEntry, DeviceHealth, DeviceMemory,
    DtypeSurface, ProbeProvenance,
};
use crate::partition::{
    DeviceBinding, MemoryBudget, PartitionFailure, PartitionState, SafePhysicalLimit,
    VirtualDevicePartitionId,
};
use std::sync::{Arc, Mutex};

/// Every launch a toy child saw: `(first lane, threads)`.
type Seen = Arc<Mutex<Vec<(u32, u32)>>>;

/// The argument-1 bytes each `partial` launch saw, in launch order.
type Windows = Arc<Mutex<Vec<Vec<u8>>>>;

/// What [`run`] returns: the output, the record word, the launches and the
/// span counters.
type Ran = (Vec<u8>, Vec<u8>, Vec<(u32, u32)>, SpanStats);

struct Toy {
    snapshot: DeviceDiscoverySnapshot,
    partition: Option<VirtualDevice>,
    budget_bytes: u64,
    allocated_bytes: u64,
    buffers: BTreeMap<u64, Vec<u8>>,
    next: u64,
    launches: Seen,
    windows: Windows,
    faulting: Vec<u64>,
    h2d_bytes: u64,
    launch_count: u64,
    gpu_timing: bool,
    zeroed_allocs: Arc<Mutex<Vec<u64>>>,
}

impl DeviceRuntime for Toy {
    fn class(&self) -> DeviceClass {
        DeviceClass::Cpu
    }
    fn set_gpu_timing(&mut self, enabled: bool) {
        self.gpu_timing = enabled;
    }
    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        Ok(self.snapshot.clone())
    }
    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        self.partition = Some(partition.clone());
        self.budget_bytes = partition.budget().bytes();
        Ok(())
    }
    fn open_partitions(&mut self, partitions: &[VirtualDevice]) -> HostResult<()> {
        let Some((first, rest)) = partitions.split_first() else {
            return Err(HostError::invalid_args("zero partitions requested"));
        };
        self.open_partition(first)?;
        for partition in rest {
            if partition.bound_device() != first.bound_device() {
                return Err(HostError::invalid_args(
                    "spanned partitions bind different devices",
                ));
            }
            self.budget_bytes += partition.budget().bytes();
        }
        Ok(())
    }
    fn compile(&mut self, _source: &ModuleSource) -> HostResult<ModuleId> {
        self.next += 1;
        Ok(ModuleId::new(self.next))
    }
    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        if self.allocated_bytes + len_bytes > self.budget_bytes {
            return Err(HostError::device_out_of_memory(
                len_bytes,
                self.budget_bytes,
            ));
        }
        self.next += 1;
        self.buffers.insert(self.next, vec![0; len_bytes as usize]);
        self.allocated_bytes += len_bytes;
        let partition = self.partition.as_ref().expect("open");
        Ok(DeviceHandle {
            class: DeviceClass::Cpu,
            kind: DeviceHandleKind::Buffer { len_bytes },
            id: self.next,
            device: partition.bound_device().cloned().expect("bound"),
            partition: partition.partition_id(),
        })
    }
    fn alloc_zeroed(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        let handle = self.alloc(len_bytes)?;
        self.zeroed_allocs.lock().expect("lock").push(len_bytes);
        Ok(handle)
    }
    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        Err(HostError::device_unsupported("toy"))
    }
    fn write(&mut self, buffer: DeviceHandle, offset: u64, bytes: &[u8]) -> HostResult<()> {
        self.validate_handle(&buffer)?;
        let data = self.buffers.get_mut(&buffer.id).expect("live");
        data[offset as usize..offset as usize + bytes.len()].copy_from_slice(bytes);
        self.h2d_bytes += bytes.len() as u64;
        Ok(())
    }
    fn read(&mut self, buffer: DeviceHandle, offset: u64, len: u64) -> HostResult<Vec<u8>> {
        self.validate_handle(&buffer)?;
        Ok(self.buffers[&buffer.id][offset as usize..(offset + len) as usize].to_vec())
    }
    fn launch(
        &mut self,
        _module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        self.launch_count += 1;
        if entry == "partial"
            && let Some(Arg::Bytes(bytes)) = args.get(1)
        {
            self.windows.lock().expect("lock").push(bytes.to_vec());
        }
        if entry == "scan_carry" {
            let Arg::Buffer {
                id, offset_bytes, ..
            } = &args[0]
            else {
                panic!("toy scan carry ABI");
            };
            let data = self.buffers.get_mut(id).expect("scan buffer");
            let start = *offset_bytes as usize;
            let words = (0..3)
                .map(|index| {
                    let at = start + index * 4;
                    u32::from_le_bytes(data[at..at + 4].try_into().expect("word"))
                })
                .collect::<Vec<_>>();
            for (index, value) in [0, words[0], words[0] + words[1]].into_iter().enumerate() {
                let at = start + index * 4;
                data[at..at + 4].copy_from_slice(&value.to_le_bytes());
            }
            return Ok(LaunchId::new(1));
        }
        if entry == "noop" {
            return Ok(LaunchId::new(1));
        }
        if entry == "rgb" {
            let Arg::Bytes(range) = &args[3] else {
                panic!("range")
            };
            let first = u32::from_le_bytes(range[0..4].try_into().unwrap());
            let end = u32::from_le_bytes(range[4..8].try_into().unwrap());
            let threads = geometry.grid[0] * geometry.block[0];
            self.launches.lock().unwrap().push((first, threads));
            for lane in first..(first + threads).min(end) {
                for (plane, arg) in args[..3].iter().enumerate() {
                    let Arg::Buffer {
                        id,
                        offset_bytes,
                        span_bytes,
                    } = arg
                    else {
                        panic!("plane")
                    };
                    let pos = u64::from(lane) * 4;
                    assert!(pos + 4 <= *span_bytes);
                    let at = (*offset_bytes + pos) as usize;
                    let data = self.buffers.get_mut(id).unwrap();
                    let old = f32::from_le_bytes(data[at..at + 4].try_into().unwrap());
                    data[at..at + 4].copy_from_slice(&(old + (plane + 1) as f32).to_le_bytes());
                }
            }
            return Ok(LaunchId::new(1));
        }
        if entry == "advance" {
            let Arg::Buffer {
                id, offset_bytes, ..
            } = &args[0]
            else {
                panic!("toy advance ABI");
            };
            let data = self.buffers.get_mut(id).expect("advance buffer");
            let at = *offset_bytes as usize;
            let value = u32::from_le_bytes(data[at..at + 4].try_into().expect("word")) + 1;
            data[at..at + 4].copy_from_slice(&value.to_le_bytes());
            return Ok(LaunchId::new(1));
        }
        if matches!(entry, "row4" | "row8") {
            let Some(Arg::Buffer {
                id,
                offset_bytes,
                span_bytes,
            }) = args.first()
            else {
                panic!("toy row ABI");
            };
            let offset = if entry == "row4" { 4 } else { 8 };
            assert!(offset + 4 <= *span_bytes, "row fixture is in bounds");
            let absolute = (*offset_bytes + offset) as usize;
            let value = if entry == "row4" { 55u32 } else { 77u32 };
            self.buffers.get_mut(id).expect("row buffer")[absolute..absolute + 4]
                .copy_from_slice(&value.to_le_bytes());
            return Ok(LaunchId::new(1));
        }
        if entry == "row_split" {
            let (
                Arg::Buffer {
                    id,
                    offset_bytes,
                    span_bytes,
                },
                Arg::Bytes(range),
            ) = (&args[0], &args[1])
            else {
                panic!("toy row split ABI");
            };
            let first = u32::from_le_bytes([range[0], range[1], range[2], range[3]]);
            let end = u32::from_le_bytes([range[4], range[5], range[6], range[7]]);
            let threads = geometry.grid[0] * geometry.block[0];
            self.launches.lock().expect("lock").push((first, threads));
            for thread in 0..threads {
                let lane = u64::from(first) + u64::from(thread);
                if lane >= u64::from(end) {
                    continue;
                }
                let relative = 8 + lane * 4;
                assert!(
                    relative + 4 <= *span_bytes,
                    "row split fixture is in bounds"
                );
                let absolute = (*offset_bytes + relative) as usize;
                let value = (3 * lane + 1) as u32;
                self.buffers.get_mut(id).expect("row split buffer")[absolute..absolute + 4]
                    .copy_from_slice(&value.to_le_bytes());
            }
            return Ok(LaunchId::new(1));
        }
        if entry == "tiled_split" {
            let (
                Arg::Buffer {
                    id,
                    offset_bytes,
                    span_bytes,
                },
                Arg::Bytes(range),
            ) = (&args[0], &args[1])
            else {
                panic!("tiled ABI")
            };
            let first = u32::from_le_bytes(range[0..4].try_into().unwrap()) as u64;
            let end = u32::from_le_bytes(range[4..8].try_into().unwrap()) as u64;
            for unit in first..end {
                for row in 0..4 {
                    let start = (unit / 2 * 4 + row) * 20 + unit % 2 * 16;
                    let end = (start + 16)
                        .min((unit / 2 * 4 + row + 1) * 20)
                        .min(*span_bytes);
                    for byte in start.min(end)..end {
                        self.buffers.get_mut(id).unwrap()[(*offset_bytes + byte) as usize] =
                            (byte % 251 + 1) as u8;
                    }
                }
            }
            return Ok(LaunchId::new(1));
        }
        if entry == "pair_split" {
            // Lane `l` writes `3 l + 1` and `3 l + 2` at elements `2 l` and
            // `2 l + 1`, where they fall inside the buffer: an odd element
            // count leaves the last lane's unit partly full.
            let (Arg::Buffer { id, span_bytes, .. }, Arg::Bytes(range)) = (&args[0], &args[1])
            else {
                panic!("toy pair split ABI");
            };
            let first = u32::from_le_bytes([range[0], range[1], range[2], range[3]]);
            let end = u32::from_le_bytes([range[4], range[5], range[6], range[7]]);
            let n = *span_bytes / 4;
            let threads = geometry.grid[0] * geometry.block[0];
            self.launches.lock().expect("lock").push((first, threads));
            for thread in 0..threads {
                let lane = u64::from(first) + u64::from(thread);
                if lane >= u64::from(end) {
                    continue;
                }
                for (k, element) in [2 * lane, 2 * lane + 1].into_iter().enumerate() {
                    if element < n {
                        let at = (element * 4) as usize;
                        let value = (3 * lane + 1 + k as u64) as u32;
                        self.buffers.get_mut(id).expect("pair buffer")[at..at + 4]
                            .copy_from_slice(&value.to_le_bytes());
                    }
                }
            }
            return Ok(LaunchId::new(1));
        }
        if entry == "mirror_split" {
            // Lane `l` of `n` writes `3 l + 1` at element `n - 1 - l`, the
            // order a reverse scan writes its prefixes in.
            let (Arg::Buffer { id, span_bytes, .. }, Arg::Bytes(range)) = (&args[0], &args[1])
            else {
                panic!("toy mirror split ABI");
            };
            let first = u32::from_le_bytes([range[0], range[1], range[2], range[3]]);
            let end = u32::from_le_bytes([range[4], range[5], range[6], range[7]]);
            let n = *span_bytes / 4;
            let threads = geometry.grid[0] * geometry.block[0];
            self.launches.lock().expect("lock").push((first, threads));
            for thread in 0..threads {
                let lane = u64::from(first) + u64::from(thread);
                if lane >= u64::from(end) || lane >= n {
                    continue;
                }
                let at = ((n - 1 - lane) * 4) as usize;
                self.buffers.get_mut(id).expect("mirror buffer")[at..at + 4]
                    .copy_from_slice(&((3 * lane + 1) as u32).to_le_bytes());
            }
            return Ok(LaunchId::new(1));
        }
        if entry == "partial" || entry == "combine" {
            return Ok(self.toy_reduce(entry, args, geometry));
        }
        if entry == "double" {
            let (Arg::Buffer { id: input, .. }, Arg::Buffer { id: out, .. }) = (&args[0], &args[2])
            else {
                panic!("toy double ABI");
            };
            let doubled: Vec<u8> = self.buffers[input]
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|word| (2 * u32::from_le_bytes(*word)).to_le_bytes())
                .collect();
            self.buffers.get_mut(out).expect("out")[..doubled.len()].copy_from_slice(&doubled);
            return Ok(LaunchId::new(1));
        }
        let (
            Arg::Buffer {
                id: out,
                offset_bytes: out_offset,
                span_bytes: out_span,
            },
            Arg::Bytes(base),
            Arg::Buffer {
                id: record,
                offset_bytes: record_offset,
                ..
            },
        ) = (&args[0], &args[1], &args[2])
        else {
            panic!("toy kernel ABI");
        };
        let end = u64::from(u32::from_le_bytes([base[4], base[5], base[6], base[7]]));
        let base = u32::from_le_bytes([base[0], base[1], base[2], base[3]]);
        let threads = geometry.grid[0] * geometry.block[0];
        self.launches.lock().expect("lock").push((base, threads));
        let lanes = (self.buffers[out].len() / 4) as u64;
        for t in 0..u64::from(threads) {
            let lane = u64::from(base) + t;
            if lane >= lanes || lane >= end {
                continue;
            }
            let value = (3 * lane + 1) as u32;
            let at = (*out_offset + lane * 4) as usize;
            assert!(lane * 4 + 4 <= *out_span, "toy lane fixture is in bounds");
            self.buffers.get_mut(out).expect("out")[at..at + 4]
                .copy_from_slice(&value.to_le_bytes());
            if self.faulting.contains(&lane) {
                let word = (lane + 1) as u32;
                let record_offset = *record_offset as usize;
                let slot = &mut self.buffers.get_mut(record).expect("record")
                    [record_offset..record_offset + 4];
                let old = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
                if old == 0 || old > word {
                    slot.copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        Ok(LaunchId::new(1))
    }
    fn sync(&mut self) -> HostResult<()> {
        Ok(())
    }
    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        self.validate_handle(&handle)?;
        if let Some(buffer) = self.buffers.remove(&handle.id) {
            self.allocated_bytes -= buffer.len() as u64;
        }
        Ok(())
    }
    fn stats(&self) -> RuntimeStats {
        let gpu_busy_ns = if self.gpu_timing {
            self.launch_count.saturating_mul(1_000)
        } else {
            0
        };
        let timed_launch_count = if self.gpu_timing {
            self.launch_count
        } else {
            0
        };
        RuntimeStats {
            host_to_device_bytes: self.h2d_bytes,
            cpu_launch_count: self.launch_count,
            launch_count: self.launch_count,
            live_buffers: self.buffers.len() as u64,
            gpu_busy_ns,
            timed_launch_count,
            gpu_timer_available: Some(self.gpu_timing),
            ..RuntimeStats::default()
        }
    }
}

impl Toy {
    /// The identity check a real child makes (CUDA `validate_handle`): the
    /// handle must carry this child's own bound device and partition.
    fn validate_handle(&self, handle: &DeviceHandle) -> HostResult<()> {
        let partition = self.partition.as_ref().expect("open");
        if handle.class != DeviceClass::Cpu
            || handle.device != *partition.bound_device().expect("bound")
            || handle.partition != partition.partition_id()
        {
            return Err(HostError::device_invalid_handle(
                "toy handle identity, partition, backend, or kind mismatch",
            ));
        }
        Ok(())
    }

    fn toy_reduce(&mut self, entry: &str, args: &[Arg<'_>], geometry: LaunchGeometry) -> LaunchId {
        let (
            Arg::Buffer { id: input, .. },
            Arg::Bytes(range),
            Arg::Buffer { id: partials, .. },
            Arg::Buffer { id: out, .. },
        ) = (&args[0], &args[1], &args[2], &args[3])
        else {
            panic!("toy reduce ABI");
        };
        let words: Vec<u32> = self.buffers[input]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        let groups = words.len().div_ceil(4);
        if entry == "combine" {
            let sum: u32 = self.buffers[partials].as_chunks::<4>().0[..groups]
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .sum();
            self.buffers.get_mut(out).expect("out")[..4].copy_from_slice(&sum.to_le_bytes());
            return LaunchId::new(1);
        }
        let first = u32::from_le_bytes([range[0], range[1], range[2], range[3]]);
        let end = u32::from_le_bytes([range[4], range[5], range[6], range[7]]);
        self.launches
            .lock()
            .expect("lock")
            .push((first, geometry.grid[0]));
        for group in 0..geometry.grid[0] {
            let w = first + group;
            if w >= end {
                continue;
            }
            let w = w as usize;
            let sum: u32 = words.iter().skip(w * 4).take(4).sum();
            self.buffers.get_mut(partials).expect("partials")[w * 4..w * 4 + 4]
                .copy_from_slice(&sum.to_le_bytes());
        }
        LaunchId::new(1)
    }
}

fn identity() -> PhysicalDeviceId {
    PhysicalDeviceId::cpu("toy")
}

fn snapshot() -> DeviceDiscoverySnapshot {
    DeviceDiscoverySnapshot::from_enumerated(0, Vec::new())
}

fn capabilities() -> DeviceCapabilities {
    DeviceCapabilities {
        compute_capability: ComputeCapability { major: 0, minor: 0 },
        sm_count: 0,
        dtype_surface: DtypeSurface::empty(),
        max_threads_per_workgroup: 4,
        workgroup_shared_memory_min_bytes: 0,
        workgroup_shared_memory_max_bytes: 0,
        collective_width: 1,
        unified_memory: true,
    }
}

/// `count` partitions, each on its own physical device (`toy-0`, `toy-1`, ...),
/// as an across-devices run binds them. Every private-copies test runs on
/// these, so a child handle that forgets its partition's device is refused
/// by the child, as the real CUDA child refuses it.
fn partitions(count: u64) -> Vec<VirtualDevice> {
    partitions_on(count, |index| PhysicalDeviceId::cpu(format!("toy-{index}")))
}

/// `count` partitions that share the one physical device a shared-memory
/// child spans.
fn shared_partitions(count: u64) -> Vec<VirtualDevice> {
    partitions_on(count, |_| identity())
}

fn partitions_on(count: u64, device: impl Fn(u64) -> PhysicalDeviceId) -> Vec<VirtualDevice> {
    (0..count)
        .map(|index| {
            VirtualDevice::implicit_local(
                VirtualDevicePartitionId::new(index + 1),
                DeviceClass::Cpu,
                DeviceBinding::Physical(device(index)),
                capabilities(),
                MemoryBudget::new(1 << 20),
                SafePhysicalLimit::new(1 << 20),
            )
            .expect("admitted")
        })
        .collect()
}

/// An open spanning runtime over `count` toy partitions, the toy module, and
/// the launches every child saw.
fn open(count: u64, faulting: &[u64]) -> (SpanningRuntime, ModuleId, Seen) {
    let launches = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&launches);
    let faulting = faulting.to_vec();
    let mut runtime = SpanningRuntime::new(Box::new(move || {
        Ok(Box::new(Toy {
            snapshot: snapshot(),
            partition: None,
            budget_bytes: 0,
            allocated_bytes: 0,
            buffers: BTreeMap::new(),
            next: 0,
            launches: Arc::clone(&seen),
            windows: Arc::new(Mutex::new(Vec::new())),
            faulting: faulting.clone(),
            h2d_bytes: 0,
            launch_count: 0,
            gpu_timing: false,
            zeroed_allocs: Arc::new(Mutex::new(Vec::new())),
        }) as Box<dyn DeviceRuntime>)
    }))
    .expect("first child");
    runtime.discover().expect("discover");
    runtime.open_partitions(&partitions(count)).expect("open");
    let module = runtime
        .compile(&ModuleSource::new(
            "toy",
            vec![
                "k".to_owned(),
                "double".to_owned(),
                "partial".to_owned(),
                "combine".to_owned(),
                "row4".to_owned(),
                "row8".to_owned(),
                "row_split".to_owned(),
            ],
        ))
        .expect("compile");
    (runtime, module, launches)
}

fn toy_factory() -> ChildFactory {
    let launches = Arc::new(Mutex::new(Vec::new()));
    Box::new(move || {
        Ok(Box::new(Toy {
            snapshot: snapshot(),
            partition: None,
            budget_bytes: 0,
            allocated_bytes: 0,
            buffers: BTreeMap::new(),
            next: 0,
            launches: Arc::clone(&launches),
            windows: Arc::new(Mutex::new(Vec::new())),
            faulting: Vec::new(),
            h2d_bytes: 0,
            launch_count: 0,
            gpu_timing: false,
            zeroed_allocs: Arc::new(Mutex::new(Vec::new())),
        }) as Box<dyn DeviceRuntime>)
    })
}

/// Only a runtime built across devices asks the registry for one physical
/// device per partition; private copies and shared mode keep one device.
#[test]
fn only_across_devices_spans_physical_devices() {
    let across = SpanningRuntime::across_devices(toy_factory()).expect("first child");
    assert!(across.spans_partitions());
    assert!(across.spans_physical_devices());
    let private = SpanningRuntime::new(toy_factory()).expect("first child");
    assert!(private.spans_partitions());
    assert!(!private.spans_physical_devices());
    let (toy, _) = open_shared(2);
    let shared = SpanningRuntime::shared(Box::new(toy));
    assert!(shared.spans_partitions());
    assert!(!shared.spans_physical_devices());
}

/// An open toy child with one store and the summed budget of `count` partitions.
fn open_shared(count: u64) -> (Toy, ModuleId) {
    let mut runtime = Toy {
        snapshot: snapshot(),
        partition: None,
        budget_bytes: 0,
        allocated_bytes: 0,
        buffers: BTreeMap::new(),
        next: 0,
        launches: Arc::new(Mutex::new(Vec::new())),
        windows: Arc::new(Mutex::new(Vec::new())),
        faulting: Vec::new(),
        h2d_bytes: 0,
        launch_count: 0,
        gpu_timing: false,
        zeroed_allocs: Arc::new(Mutex::new(Vec::new())),
    };
    runtime.discover().expect("discover");
    runtime
        .open_partitions(&shared_partitions(count))
        .expect("open");
    let module = runtime
        .compile(&ModuleSource::new(
            "toy",
            vec!["k".to_owned(), "double".to_owned()],
        ))
        .expect("compile");
    (runtime, module)
}

/// An open shared-mode spanning runtime over one toy store and pooled budget.
fn open_shared_runtime(count: u64, faulting: &[u64]) -> (SpanningRuntime, ModuleId, Seen) {
    let launches = Arc::new(Mutex::new(Vec::new()));
    let mut runtime = SpanningRuntime::shared(Box::new(Toy {
        snapshot: snapshot(),
        partition: None,
        budget_bytes: 0,
        allocated_bytes: 0,
        buffers: BTreeMap::new(),
        next: 0,
        launches: Arc::clone(&launches),
        windows: Arc::new(Mutex::new(Vec::new())),
        faulting: faulting.to_vec(),
        h2d_bytes: 0,
        launch_count: 0,
        gpu_timing: false,
        zeroed_allocs: Arc::new(Mutex::new(Vec::new())),
    }));
    runtime.discover().expect("discover");
    runtime
        .open_partitions(&shared_partitions(count))
        .expect("open");
    let module = runtime
        .compile(&ModuleSource::new(
            "toy",
            vec![
                "k".to_owned(),
                "partial".to_owned(),
                "combine".to_owned(),
                "row4".to_owned(),
                "scan_carry".to_owned(),
                "advance".to_owned(),
                "rgb".to_owned(),
            ],
        ))
        .expect("compile");
    (runtime, module, launches)
}

/// Releasing a spanned handle reaches every child with that child's own
/// identity. Two partitions bind two physical devices, and each toy child
/// refuses a handle that names the other's device, so a release that clones
/// the logical handle and patches only `id` and `partition` fails on child 1.
#[test]
fn releasing_spanned_handles_carries_each_childs_device_identity() {
    let (mut runtime, module, _) = open(2, &[]);
    let devices: Vec<_> = runtime
        .partitions
        .iter()
        .map(|partition| partition.bound_device().cloned())
        .collect();
    assert_ne!(
        devices[0], devices[1],
        "the partitions bind distinct devices"
    );

    let module_handle = runtime
        .logical_handle(module.get(), DeviceHandleKind::Module)
        .expect("logical module handle");
    runtime
        .release(module_handle.clone())
        .expect("module release");
    let released = runtime
        .release(module_handle)
        .expect_err("a released module is gone");
    assert_eq!(released.code, "E_DEVICE_INVALID_HANDLE", "{released:?}");

    let buffer = runtime.alloc(16).expect("alloc");
    runtime
        .write(buffer.clone(), 0, &[1, 2, 3, 4])
        .expect("write");
    assert_eq!(
        runtime.read(buffer.clone(), 0, 4).expect("read"),
        [1, 2, 3, 4]
    );
    runtime.release(buffer).expect("buffer release");
    assert_eq!(runtime.stats().live_buffers, 0);
}

#[test]
fn shared_toy_allocates_and_reads_from_one_summed_budget() {
    let (mut runtime, _module) = open_shared(2);
    let handle = runtime.alloc(2 << 20).expect("summed partition budget");
    let bytes = [11, 22, 33, 44];
    runtime.write(handle.clone(), 8, &bytes).expect("write");
    assert_eq!(runtime.read(handle, 8, 4).expect("read"), bytes);
}

/// The whole lane range `[0, u32::MAX)`.
const WHOLE: [u8; 8] = [0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff];

fn buffer(handle: &DeviceHandle, span_bytes: u64) -> Arg<'static> {
    Arg::Buffer {
        id: handle.id,
        offset_bytes: 0,
        span_bytes,
    }
}

/// The span counters of a spanned runtime (zero for one partition).
fn span_stats(runtime: &SpanningRuntime) -> SpanStats {
    runtime.stats().span.unwrap_or_default()
}

/// Run the toy kernel over `lanes` lanes in workgroups of 4 on `count`
/// partitions; returns the output, the record word, the launches each child
/// saw, and the span counters.
fn run(count: u64, lanes: u64, faulting: &[u64]) -> Ran {
    let (mut runtime, module, launches) = open(count, faulting);
    let out = runtime.alloc(lanes * 4).expect("out");
    let record = runtime.alloc(16).expect("record");
    runtime.write(record.clone(), 0, &[0; 16]).expect("zero");
    let groups = u32::try_from(lanes.div_ceil(4)).expect("groups");
    let args = [
        buffer(&out, lanes * 4),
        Arg::Bytes(&WHOLE),
        buffer(&record, 16),
    ];
    runtime
        .launch_spanned(
            module,
            "k",
            &args,
            LaunchGeometry::new([groups, 1, 1], [4, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: vec![2],
                fault_records: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect("launch");
    let bytes = runtime.read(out, 0, lanes * 4).expect("read");
    let word = runtime.read(record, 0, 4).expect("record");
    let stats = span_stats(&runtime);
    let seen = launches.lock().expect("lock").clone();
    (bytes, word, seen, stats)
}

/// Run the shared Toy split kernel over `lanes` on `count` logical partitions.
fn run_shared(count: u64, lanes: u64, faulting: &[u64]) -> Ran {
    let (mut runtime, module, launches) = open_shared_runtime(count, faulting);
    let out = runtime.alloc(lanes * 4).expect("out");
    let record = runtime.alloc(16).expect("record");
    runtime.write(record.clone(), 0, &[0; 16]).expect("zero");
    let groups = u32::try_from(lanes.div_ceil(4)).expect("groups");
    let args = [
        buffer(&out, lanes * 4),
        Arg::Bytes(&WHOLE),
        buffer(&record, 16),
    ];
    runtime
        .launch_spanned(
            module,
            "k",
            &args,
            LaunchGeometry::new([groups, 1, 1], [4, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: vec![2],
                fault_records: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect("launch");
    let bytes = runtime.read(out, 0, lanes * 4).expect("read");
    let word = runtime.read(record, 0, 4).expect("record");
    let stats = span_stats(&runtime);
    let seen = launches.lock().expect("lock").clone();
    (bytes, word, seen, stats)
}

/// Run a split workgroup reduction followed by its Replicate stage in shared mode.
fn grid_reduce_shared(count: u64, n: u64) -> (Vec<u8>, Vec<u8>, Vec<(u32, u32)>, SpanStats) {
    let (mut runtime, module, launches) = open_shared_runtime(count, &[]);
    let input = runtime.alloc(n * 4).expect("input");
    let elements: Vec<u8> = (0..u32::try_from(n).expect("n"))
        .flat_map(u32::to_le_bytes)
        .collect();
    runtime.write(input.clone(), 0, &elements).expect("input");
    let partials = runtime.alloc(64).expect("partials");
    let out = runtime.alloc(4).expect("out");
    let groups = u32::try_from(n.div_ceil(4)).expect("groups");
    let args = [
        buffer(&input, n * 4),
        Arg::Bytes(&WHOLE),
        buffer(&partials, 64),
        buffer(&out, 4),
    ];
    runtime
        .launch_spanned(
            module,
            "partial",
            &args,
            LaunchGeometry::new([groups, 1, 1], [4, 1, 1]),
            &LaunchSpan::SplitWorkgroups {
                range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                workgroups_per_unit: 1,
                own_writes: vec![UnitWrite {
                    argument: 2,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect("split partial");
    runtime
        .launch_spanned(
            module,
            "combine",
            &args,
            LaunchGeometry::new([1, 1, 1], [4, 1, 1]),
            &LaunchSpan::Replicate,
        )
        .expect("combine once");
    let result = runtime.read(out, 0, 4).expect("result");
    let used = groups as u64 * 4;
    let partials = runtime.read(partials, 0, used).expect("partials");
    let stats = span_stats(&runtime);
    let launches = launches.lock().expect("lock").clone();
    (result, partials, launches, stats)
}

fn assert_shared_traffic_is_zero(stats: &SpanStats) {
    assert!(stats.syncs.is_empty(), "{:?}", stats.syncs);
    assert!(stats.entries.iter().all(|entry| entry.syncs.is_empty()));
    assert_eq!(stats.moved_bytes, 0);
    assert_eq!(stats.transfers, 0);
    assert_eq!(stats.replica_write_bytes, 0);
}

#[test]
fn shared_split_is_byte_identical_to_private_at_uneven_and_empty_shares() {
    for (count, lanes) in [(1, 10), (2, 10), (3, 10), (5, 10), (5, 3), (128, 3)] {
        let (private, private_word, _, _) = run(count, lanes, &[7, 2]);
        let (shared, shared_word, launches, stats) = run_shared(count, lanes, &[7, 2]);
        assert_eq!(shared, private, "{count} partitions, {lanes} lanes");
        assert_eq!(
            shared_word, private_word,
            "{count} partitions, {lanes} lanes"
        );
        assert_eq!(stats.split_launches, 1);
        assert_shared_traffic_is_zero(&stats);
        if lanes == 3 && count >= 5 {
            assert_eq!(launches.len(), 3, "empty shares do not launch");
        }
    }
}

#[test]
fn shared_workgroup_split_matches_one_partition_and_private_mode() {
    for (count, n) in [(1, 40), (2, 40), (3, 40), (5, 40), (5, 10)] {
        let one = grid_reduce(1, n);
        let private = grid_reduce(count, n);
        let (result, partials, launches, stats) = grid_reduce_shared(count, n);
        assert_eq!(result, one.result, "{count} partitions, {n} elements");
        assert_eq!(result, private.result, "{count} partitions, {n} elements");
        assert_eq!(
            partials, one.partials[0],
            "{count} partitions, {n} elements"
        );
        assert_eq!(
            partials, private.partials[0],
            "{count} partitions, {n} elements"
        );
        assert_eq!(stats.split_launches, 1);
        assert_eq!(stats.replicated_launches, 1);
        assert_shared_traffic_is_zero(&stats);
        if n == 10 && count == 5 {
            assert_eq!(launches.len(), 3, "empty workgroup shares do not launch");
        }
    }
}

/// An open spanning runtime over `count` private toy children whose `partial`
/// launches all report the argument-1 bytes they saw.
fn open_private_windows(count: u64) -> (SpanningRuntime, ModuleId, Windows) {
    let windows: Windows = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&windows);
    let mut runtime = SpanningRuntime::new(Box::new(move || {
        Ok(Box::new(Toy {
            snapshot: snapshot(),
            partition: None,
            budget_bytes: 0,
            allocated_bytes: 0,
            buffers: BTreeMap::new(),
            next: 0,
            launches: Arc::new(Mutex::new(Vec::new())),
            windows: Arc::clone(&recorded),
            faulting: Vec::new(),
            h2d_bytes: 0,
            launch_count: 0,
            gpu_timing: false,
            zeroed_allocs: Arc::new(Mutex::new(Vec::new())),
        }) as Box<dyn DeviceRuntime>)
    }))
    .expect("first child");
    runtime.discover().expect("discover");
    runtime.open_partitions(&partitions(count)).expect("open");
    let module = runtime
        .compile(&ModuleSource::new("toy", vec!["partial".to_owned()]))
        .expect("compile");
    (runtime, module, windows)
}

/// An open shared-mode spanning runtime over one toy store that reports the
/// argument-1 bytes of each `partial` launch.
fn open_shared_windows(count: u64) -> (SpanningRuntime, ModuleId, Windows) {
    let windows: Windows = Arc::new(Mutex::new(Vec::new()));
    let mut runtime = SpanningRuntime::shared(Box::new(Toy {
        snapshot: snapshot(),
        partition: None,
        budget_bytes: 0,
        allocated_bytes: 0,
        buffers: BTreeMap::new(),
        next: 0,
        launches: Arc::new(Mutex::new(Vec::new())),
        windows: Arc::clone(&windows),
        faulting: Vec::new(),
        h2d_bytes: 0,
        launch_count: 0,
        gpu_timing: false,
        zeroed_allocs: Arc::new(Mutex::new(Vec::new())),
    }));
    runtime.discover().expect("discover");
    runtime
        .open_partitions(&shared_partitions(count))
        .expect("open");
    let module = runtime
        .compile(&ModuleSource::new("toy", vec!["partial".to_owned()]))
        .expect("compile");
    (runtime, module, windows)
}

/// The argument-1 bytes every `partial` launch starts from: the whole range at
/// bytes 0..8 and an opaque tail at 16..24, leaving 8..16 for the window.
const WINDOW_TAIL: [u8; 8] = [7, 0, 0, 0, 9, 0, 0, 0];
const WINDOW_ARG_BYTES: u64 = 24;

fn window_arg() -> [u8; WINDOW_ARG_BYTES as usize] {
    let mut bytes = [0u8; WINDOW_ARG_BYTES as usize];
    bytes[..8].copy_from_slice(&WHOLE);
    bytes[8..16].copy_from_slice(&[0xee; 8]);
    bytes[16..24].copy_from_slice(&WINDOW_TAIL);
    bytes
}

/// Launch `partial` over `groups` workgroups of four on `count` partitions,
/// with the workgroup range window of a 24-byte argument 1 at `offset_bytes`.
fn launch_windowed_partial(
    runtime: &mut SpanningRuntime,
    module: ModuleId,
    groups: u32,
    offset_bytes: usize,
) -> HostResult<()> {
    let n = u64::from(groups) * 4;
    let input = runtime.alloc(n * 4).expect("input");
    let partials = runtime.alloc(n * 4).expect("partials");
    let out = runtime.alloc(4).expect("out");
    let window = window_arg();
    let args = [
        buffer(&input, n * 4),
        Arg::Bytes(&window),
        buffer(&partials, n * 4),
        buffer(&out, 4),
    ];
    runtime
        .launch_spanned(
            module,
            "partial",
            &args,
            LaunchGeometry::new([groups, 1, 1], [4, 1, 1]),
            &LaunchSpan::SplitWorkgroups {
                range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes,
                },
                workgroups_per_unit: 1,
                own_writes: vec![UnitWrite {
                    argument: 2,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .map(|_| ())
}

/// Each child launch keeps bytes 0..8 and 16..24 and holds its share's
/// `[first, end)` at bytes 8..16.
fn assert_window_patched(windows: &Windows, shares: &[(u32, u32)]) {
    let seen = windows.lock().expect("lock").clone();
    assert_eq!(seen.len(), shares.len(), "{seen:?}");
    for (bytes, &(first, end)) in seen.iter().zip(shares) {
        let expected = window_arg();
        assert_eq!(bytes.len() as u64, WINDOW_ARG_BYTES);
        assert_eq!(&bytes[..8], &expected[..8], "leading bytes changed");
        assert_eq!(&bytes[16..24], &expected[16..24], "trailing bytes changed");
        let mut share = [0u8; 8];
        share[..4].copy_from_slice(&first.to_le_bytes());
        share[4..].copy_from_slice(&end.to_le_bytes());
        assert_eq!(&bytes[8..16], &share, "share [{first}, {end})");
    }
}

#[test]
fn private_workgroup_window_patches_its_offset_and_keeps_the_rest() {
    let (mut runtime, module, windows) = open_private_windows(2);
    launch_windowed_partial(&mut runtime, module, 2, 8).expect("split partial");
    assert_window_patched(&windows, &[(0, 1), (1, 2)]);
}

#[test]
fn shared_workgroup_window_patches_its_offset_and_keeps_the_rest() {
    let (mut runtime, module, windows) = open_shared_windows(2);
    launch_windowed_partial(&mut runtime, module, 2, 8).expect("split partial");
    assert_window_patched(&windows, &[(0, 1), (1, 2)]);
}

#[test]
fn unaligned_workgroup_window_is_refused_before_any_launch() {
    let (mut runtime, module, windows) = open_private_windows(2);
    let error = launch_windowed_partial(&mut runtime, module, 2, 4).expect_err("offset 4");
    assert_eq!(error.code, "E_INVALID_ARGS", "{error:?}");
    assert!(
        windows.lock().expect("lock").is_empty(),
        "no share launches before the refusal"
    );

    let (mut runtime, module, windows) = open_shared_windows(2);
    let error = launch_windowed_partial(&mut runtime, module, 2, 4).expect_err("offset 4");
    assert_eq!(error.code, "E_INVALID_ARGS", "{error:?}");
    assert!(
        windows.lock().expect("lock").is_empty(),
        "no share launches before the refusal"
    );
}

#[test]
fn shared_scan_carry_replicate_runs_once() {
    let (mut runtime, module, _) = open_shared_runtime(3, &[]);
    let carry = runtime.alloc(12).expect("carry");
    runtime
        .write(
            carry.clone(),
            0,
            &[1u32, 2, 3]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .expect("carry input");
    let before = runtime.stats().cpu_launch_count;
    runtime
        .launch_spanned(
            module,
            "scan_carry",
            &[buffer(&carry, 12)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::Replicate,
        )
        .expect("scan carry");
    let values = runtime.read(carry, 0, 12).expect("scan output");
    assert_eq!(
        values,
        [0u32, 1, 3]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(runtime.stats().cpu_launch_count - before, 1);
    let stats = span_stats(&runtime);
    assert_eq!(stats.replicated_launches, 1);
    assert_shared_traffic_is_zero(&stats);
}

#[test]
fn shared_single_lane_advance_runs_once() {
    let (mut runtime, module, _) = open_shared_runtime(3, &[]);
    let state = runtime.alloc(4).expect("state");
    runtime
        .write(state.clone(), 0, &41u32.to_le_bytes())
        .expect("state");
    let before = runtime.stats().cpu_launch_count;
    runtime
        .launch_spanned(
            module,
            "advance",
            &[buffer(&state, 4)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::Replicate,
        )
        .expect("advance");
    assert_eq!(
        runtime.read(state, 0, 4).expect("state"),
        42u32.to_le_bytes()
    );
    assert_eq!(runtime.stats().cpu_launch_count - before, 1);
    let stats = span_stats(&runtime);
    assert_eq!(stats.replicated_launches, 1);
    assert_shared_traffic_is_zero(&stats);
}

#[test]
fn shared_faults_compete_across_shares_and_record_is_zeroed_once() {
    let (mut runtime, module, _) = open_shared_runtime(5, &[8, 2, 6]);
    let out = runtime.alloc(40).expect("out");
    let record = runtime.alloc(16).expect("record");
    runtime
        .write(record.clone(), 0, &[0; 16])
        .expect("zero record once");
    let host_writes = runtime.stats().host_to_device_bytes;
    let args = [buffer(&out, 40), Arg::Bytes(&WHOLE), buffer(&record, 16)];
    runtime
        .launch_spanned(
            module,
            "k",
            &args,
            LaunchGeometry::new([3, 1, 1], [4, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes: 10,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: vec![2],
                fault_records: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect("split faults");
    assert_eq!(
        runtime.read(record, 0, 4).expect("fault"),
        3u32.to_le_bytes()
    );
    assert_eq!(runtime.stats().host_to_device_bytes, host_writes);
    let stats = span_stats(&runtime);
    assert_eq!(stats.split_launches, 1);
    assert_shared_traffic_is_zero(&stats);
}

#[test]
fn shared_first_and_replicate_each_issue_one_child_launch() {
    let (mut runtime, module, _) = open_shared_runtime(3, &[]);
    let out = runtime.alloc(16).expect("out");
    let geometry = LaunchGeometry::new([1, 1, 1], [1, 1, 1]);
    let before = runtime.stats().cpu_launch_count;
    runtime
        .launch_spanned(
            module,
            "row4",
            &[buffer(&out, 16)],
            geometry,
            &LaunchSpan::First {
                written: vec![BindingWriteRange {
                    argument: 0,
                    offset_bytes: 4,
                    len_bytes: 4,
                }],
                local: Vec::new(),
                reason: SpanFallback::Staged,
            },
        )
        .expect("first");
    assert_eq!(runtime.stats().cpu_launch_count - before, 1);
    let after_first = runtime.stats().cpu_launch_count;
    runtime
        .launch_spanned(
            module,
            "row4",
            &[buffer(&out, 16)],
            geometry,
            &LaunchSpan::Replicate,
        )
        .expect("replicate");
    assert_eq!(runtime.stats().cpu_launch_count - after_first, 1);
    let stats = span_stats(&runtime);
    assert_eq!(stats.first_launches, 1);
    assert_eq!(stats.replicated_launches, 1);
    assert_shared_traffic_is_zero(&stats);
}

#[test]
fn split_launch_is_byte_identical_over_partition_counts() {
    let (one, one_word, one_launches, one_stats) = run(1, 10, &[7, 2]);
    assert_eq!(one_launches, vec![(0, 12)]);
    assert_eq!(one_stats, SpanStats::default());
    assert_eq!(
        u32::from_le_bytes([one_word[0], one_word[1], one_word[2], one_word[3]]),
        3
    );
    for count in [2, 3, 5] {
        let (bytes, word, _, stats) = run(count, 10, &[7, 2]);
        assert_eq!(bytes, one, "{count} partitions");
        assert_eq!(word, one_word, "{count} partitions");
        assert!(stats.moved_bytes > 0);
        assert_eq!(stats.split_launches, 1);
    }
}

#[test]
fn split_ranges_are_contiguous_lane_shares() {
    // Ten lanes over 3 partitions: shares 4, 3, 3 from lanes 0, 4, 7, one
    // workgroup of 4 each.
    let (_, _, launches, stats) = run(3, 10, &[]);
    assert_eq!(launches, vec![(0, 4), (4, 4), (7, 4)]);
    // Each partition's own lanes go to the two others, plus the record
    // gathered from two partitions into the first when the host reads it
    // (nothing is sent back: every host read comes from the first replica).
    assert_eq!(stats.moved_bytes, (4 + 3 + 3) * 4 * 2 + 16 * 2);
}

#[test]
fn split_unit_write_gathers_rows_from_binding_and_base_offsets() {
    let (mut runtime, module, launches) = open(3, &[]);
    let out = runtime.alloc(64).expect("out");
    runtime
        .write(out.clone(), 0, &[0xaa; 64])
        .expect("initialize");
    let binding = Arg::Buffer {
        id: out.id,
        offset_bytes: 16,
        span_bytes: 28,
    };
    runtime
        .launch_spanned(
            module,
            "row_split",
            &[binding, Arg::Bytes(&WHOLE)],
            LaunchGeometry::new([2, 1, 1], [4, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes: 5,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 8,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect("split row update");

    let mut expected = vec![0xaa; 64];
    for lane in 0..5u32 {
        let offset = 24 + lane as usize * 4;
        expected[offset..offset + 4].copy_from_slice(&(3 * lane + 1).to_le_bytes());
    }
    assert_eq!(
        runtime.read(out.clone(), 0, 64).expect("first replica"),
        expected
    );
    for child in 1..3 {
        assert_eq!(
            runtime.read_child(child, out.id, 0, 64).expect("replica"),
            expected,
            "partition {child}"
        );
    }
    assert_eq!(
        *launches.lock().expect("lock"),
        vec![(0, 4), (2, 4), (4, 4)]
    );
    assert_eq!(span_stats(&runtime).moved_bytes, 5 * 4 * 2);
}

/// Run `mirror_split` over ten lanes on `count` partitions, declaring the
/// writes with `mirror`; returns every partition's copy of the output.
fn run_mirrored(count: u64, mirror: UnitExtent) -> Vec<Vec<u8>> {
    let (mut runtime, module, _) = open(count, &[]);
    let out = runtime.alloc(40).expect("out");
    runtime
        .launch_spanned(
            module,
            "mirror_split",
            &[buffer(&out, 40), Arg::Bytes(&WHOLE)],
            LaunchGeometry::new([3, 1, 1], [4, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes: 10,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: mirror,
                }],
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect("mirrored split");
    let mut copies = vec![runtime.read(out.clone(), 0, 40).expect("first replica")];
    for child in 1..count as usize {
        copies.push(runtime.read_child(child, out.id, 0, 40).expect("replica"));
    }
    copies
}

#[test]
fn mirrored_unit_writes_gather_each_share_from_the_end() {
    let expected: Vec<u8> = (0..10u32)
        .rev()
        .flat_map(|lane| (3 * lane + 1).to_le_bytes())
        .collect();
    assert_eq!(
        run_mirrored(1, UnitExtent::Mirrored(40)),
        vec![expected.clone()]
    );
    for count in [2, 3, 5] {
        for (child, copy) in run_mirrored(count, UnitExtent::Mirrored(40))
            .iter()
            .enumerate()
        {
            assert_eq!(copy, &expected, "{count} partitions, replica {child}");
        }
    }
    // Declaring the same writes in forward order gathers the wrong bytes:
    // the defect a reverse scan had before its prefixes were mirrored.
    assert!(
        run_mirrored(3, UnitExtent::Whole)
            .iter()
            .any(|copy| copy != &expected),
        "forward declaration of mirrored writes must not reproduce the result"
    );
}

/// Run `pair_split` over five lanes of two elements into nine elements on
/// `count` partitions, declaring the writes with `extent`.
fn run_pairs(count: u64, extent: UnitExtent) -> Result<Vec<Vec<u8>>, HostError> {
    let (mut runtime, module, _) = open(count, &[]);
    let out = runtime.alloc(36).expect("out");
    runtime.launch_spanned(
        module,
        "pair_split",
        &[buffer(&out, 36), Arg::Bytes(&WHOLE)],
        LaunchGeometry::new([2, 1, 1], [4, 1, 1]),
        &LaunchSpan::Split {
            lane_range_arg: crate::runtime::InlineWord {
                argument: 1,
                offset_bytes: 0,
            },
            lanes: 5,
            own_writes: vec![UnitWrite {
                argument: 0,
                base_bytes: 0,
                bytes_per_unit: 8,
                extent,
            }],
            min_nonzero_u32: Vec::new(),
            fault_records: Vec::new(),
            slab_bindings: Vec::new(),
        },
    )?;
    let mut copies = vec![runtime.read(out.clone(), 0, 36).expect("first replica")];
    for child in 1..count as usize {
        copies.push(runtime.read_child(child, out.id, 0, 36).expect("replica"));
    }
    Ok(copies)
}

/// Units clipped at a total gather a partly full last unit: five lanes of
/// two elements write nine elements, on every partition count.
#[test]
fn clipped_unit_writes_gather_a_partly_full_last_unit() {
    let expected: Vec<u8> = (0..9u64)
        .flat_map(|element| ((3 * (element / 2) + 1 + element % 2) as u32).to_le_bytes())
        .collect();
    for count in [1, 2, 3, 5] {
        for (child, copy) in run_pairs(count, UnitExtent::Clipped(36))
            .expect("clipped split")
            .iter()
            .enumerate()
        {
            assert_eq!(copy, &expected, "{count} partitions, replica {child}");
        }
    }
    // Whole units would overrun the binding, and units that stop short of
    // the total would leave bytes no partition owns.
    let overrun = run_pairs(2, UnitExtent::Whole).expect_err("whole units overrun");
    assert!(
        overrun.to_string().contains("exceeds its binding"),
        "{overrun}"
    );
    let short = run_pairs(2, UnitExtent::Clipped(48)).expect_err("short units");
    assert!(short.to_string().contains("do not cover"), "{short}");
}

#[test]
fn more_partitions_than_lanes_skip_the_empty_ranges() {
    let (bytes, _, launches, _) = run(5, 3, &[]);
    assert_eq!(launches, vec![(0, 4), (1, 4), (2, 4)]);
    let (one, _, _, _) = run(1, 3, &[]);
    assert_eq!(bytes, one);
}

#[test]
fn a_host_write_counts_once_and_its_replica_copies_apart() {
    let (mut runtime, _, _) = open(3, &[]);
    let out = runtime.alloc(16).expect("out");
    runtime.write(out.clone(), 0, &[7; 16]).expect("write");
    runtime.read(out, 0, 8).expect("read");
    let stats = runtime.stats();
    assert_eq!(stats.host_to_device_bytes, 16);
    assert_eq!(stats.device_to_host_bytes, 8);
    let span = stats.span.expect("spanned");
    assert_eq!(span.partitions, 3);
    assert_eq!(span.replica_write_bytes, 32);
    assert_eq!(span.moved_bytes, 0);
}

#[test]
fn a_replicated_launch_moves_nothing_and_leaves_every_replica_equal() {
    let lanes = 10;
    let (mut one, one_module, _) = open(1, &[]);
    let (mut three, module, _) = open(3, &[]);
    let mut outputs = Vec::new();
    for (runtime, module, child_count) in [(&mut one, one_module, 1), (&mut three, module, 3)] {
        let out = runtime.alloc(lanes * 4).expect("out");
        let record = runtime.alloc(16).expect("record");
        let args = [
            buffer(&out, lanes * 4),
            Arg::Bytes(&WHOLE),
            buffer(&record, 16),
        ];
        runtime
            .launch_spanned(
                module,
                "k",
                &args,
                LaunchGeometry::new([3, 1, 1], [4, 1, 1]),
                &LaunchSpan::Replicate,
            )
            .expect("launch");
        outputs.push(runtime.read(out.clone(), 0, lanes * 4).expect("read"));
        for child in 1..child_count {
            let replica = runtime
                .read_child(child, out.id, 0, lanes * 4)
                .expect("replica");
            assert_eq!(replica, outputs[1], "partition {child}");
        }
    }
    assert_eq!(outputs[0], outputs[1]);
    let span = span_stats(&three);
    assert_eq!(span.moved_bytes, 0);
    assert_eq!(span.replicated_launches, 1);
    assert_eq!(span.entries[0].replicated_launches, 1);
    assert_eq!(span.entries[0].fallback, None);
}

#[test]
fn a_local_write_is_sent_before_a_launch_reads_it_on_every_partition() {
    let lanes = 8;
    let (mut runtime, module, _) = open(3, &[]);
    let input = runtime.alloc(lanes * 4).expect("input");
    let record = runtime.alloc(16).expect("record");
    let out = runtime.alloc(lanes * 4).expect("out");
    let geometry = LaunchGeometry::new([2, 1, 1], [4, 1, 1]);
    // `k` writes `input` on the first partition only.
    runtime
        .launch_spanned(
            module,
            "k",
            &[
                buffer(&input, lanes * 4),
                Arg::Bytes(&WHOLE),
                buffer(&record, 16),
            ],
            geometry,
            &LaunchSpan::First {
                written: Vec::new(),
                local: vec![0],
                reason: SpanFallback::Staged,
            },
        )
        .expect("local");
    assert_eq!(span_stats(&runtime).moved_bytes, 0);
    runtime
        .launch_spanned(
            module,
            "double",
            &[
                buffer(&input, lanes * 4),
                Arg::Bytes(&WHOLE),
                buffer(&out, lanes * 4),
            ],
            geometry,
            &LaunchSpan::Replicate,
        )
        .expect("replicate");
    let first = runtime.read(out.clone(), 0, lanes * 4).expect("read");
    assert_eq!(&first[4..8], &8u32.to_le_bytes(), "2 * (3 * 1 + 1)");
    for child in 1..3 {
        let replica = runtime
            .read_child(child, out.id, 0, lanes * 4)
            .expect("replica");
        assert_eq!(replica, first, "partition {child}");
    }
    // The stale input went to the two other partitions once.
    assert_eq!(span_stats(&runtime).moved_bytes, lanes * 4 * 2);
}

/// A local `First` write of part of a buffer leaves the other partitions
/// stale over that range only: a later `Replicate` over the whole buffer
/// fetches just the written range (a partial fetch, counted as a halo
/// exchange), and one that reads only the written window fetches the whole
/// read set (counted as stale coherence).
#[test]
fn a_partial_first_write_moves_only_the_written_range_to_a_replicate() {
    let window = |id, offset_bytes| Arg::Buffer {
        id,
        offset_bytes,
        span_bytes: 16,
    };
    let geometry = LaunchGeometry::new([1, 1, 1], [1, 1, 1]);
    for (read_whole, kind, other) in [
        (
            true,
            SpanSyncKind::HaloExchange,
            SpanSyncKind::StaleCoherence,
        ),
        (
            false,
            SpanSyncKind::StaleCoherence,
            SpanSyncKind::HaloExchange,
        ),
    ] {
        let (mut runtime, module, _) = open(3, &[]);
        let out = runtime.alloc(64).expect("out");
        let local = window(out.id, 16);
        runtime
            .launch_spanned(
                module,
                "row4",
                &[local],
                geometry,
                &LaunchSpan::First {
                    written: Vec::new(),
                    local: vec![0],
                    reason: SpanFallback::Staged,
                },
            )
            .expect("local window write");
        assert_eq!(span_stats(&runtime).moved_bytes, 0);
        let read = if read_whole {
            buffer(&out, 64)
        } else {
            window(out.id, 16)
        };
        runtime
            .launch_spanned(module, "noop", &[read], geometry, &LaunchSpan::Replicate)
            .expect("replicate");
        let stats = span_stats(&runtime);
        // 16 written bytes to each of the two other partitions.
        assert_eq!(entry_sync(&stats, "noop", kind), Some((2, 32)));
        assert_eq!(entry_sync(&stats, "noop", other), None);
        assert_eq!(stats.moved_bytes, 32);
        let first = runtime.read(out.clone(), 0, 64).expect("read");
        assert_eq!(&first[20..24], &55u32.to_le_bytes());
        for child in 1..3 {
            let replica = runtime.read_child(child, out.id, 16, 16).expect("replica");
            assert_eq!(replica, first[16..32], "partition {child}");
        }
        // Everything the launch read is now current: a second one moves nothing.
        let read = if read_whole {
            buffer(&out, 64)
        } else {
            window(out.id, 16)
        };
        runtime
            .launch_spanned(module, "noop", &[read], geometry, &LaunchSpan::Replicate)
            .expect("replicate again");
        assert_eq!(span_stats(&runtime).moved_bytes, 32);
    }
}

#[test]
fn partial_first_broadcast_coheres_stale_rows_before_updating_one_row() {
    let (mut runtime, module, _) = open(2, &[]);
    let out = runtime.alloc(16).expect("out");
    let args = [buffer(&out, 16)];
    let geometry = LaunchGeometry::new([1, 1, 1], [1, 1, 1]);
    runtime
        .launch_spanned(
            module,
            "row4",
            &args,
            geometry,
            &LaunchSpan::First {
                written: Vec::new(),
                local: vec![0],
                reason: SpanFallback::Staged,
            },
        )
        .expect("local row write");
    assert_eq!(
        runtime.read_child(1, out.id, 0, 16).expect("old replica"),
        vec![0; 16]
    );

    runtime
        .launch_spanned(
            module,
            "row8",
            &args,
            geometry,
            &LaunchSpan::First {
                written: vec![BindingWriteRange {
                    argument: 0,
                    offset_bytes: 8,
                    len_bytes: 4,
                }],
                local: Vec::new(),
                reason: SpanFallback::Recipe,
            },
        )
        .expect("partial row write");

    let expected = vec![0, 0, 0, 0, 55, 0, 0, 0, 77, 0, 0, 0, 0, 0, 0, 0];
    assert_eq!(
        runtime.read(out.clone(), 0, 16).expect("first replica"),
        expected
    );
    assert_eq!(
        runtime.read_child(1, out.id, 0, 16).expect("replica"),
        expected
    );
    assert_eq!(span_stats(&runtime).moved_bytes, 16 + 4);
}

#[test]
fn malformed_split_write_range_fails_before_any_child_launch() {
    let (mut runtime, module, launches) = open(3, &[]);
    let out = runtime.alloc(16).expect("out");
    let args = [buffer(&out, 16), Arg::Bytes(&WHOLE)];
    for (base_bytes, refusal) in [
        (8, "own_write_range_exceeds_binding"),
        (u64::MAX - 3, "own_write_range_overflows"),
    ] {
        let error = runtime
            .launch_spanned(
                module,
                "row_split",
                &args,
                LaunchGeometry::new([1, 1, 1], [4, 1, 1]),
                &LaunchSpan::Split {
                    lane_range_arg: crate::runtime::InlineWord {
                        argument: 1,
                        offset_bytes: 0,
                    },
                    lanes: 4,
                    own_writes: vec![UnitWrite {
                        argument: 0,
                        base_bytes,
                        bytes_per_unit: 4,
                        extent: UnitExtent::Whole,
                    }],
                    min_nonzero_u32: Vec::new(),
                    fault_records: Vec::new(),
                    slab_bindings: Vec::new(),
                },
            )
            .expect_err("invalid or overflowing write range");
        assert_eq!(error.code, "E_INVALID_ARGS", "{error:?}");
        assert_eq!(error.arg("refusal"), Some(refusal), "{error:?}");
    }
    assert_eq!(runtime.stats().cpu_launch_count, 0);
    assert!(launches.lock().expect("lock").is_empty());
}

#[test]
fn malformed_first_write_range_fails_before_any_child_launch() {
    let (mut runtime, module, launches) = open(2, &[]);
    let out = runtime.alloc(16).expect("out");
    let error = runtime
        .launch_spanned(
            module,
            "row8",
            &[buffer(&out, 16)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::First {
                written: vec![BindingWriteRange {
                    argument: 0,
                    offset_bytes: 12,
                    len_bytes: 8,
                }],
                local: Vec::new(),
                reason: SpanFallback::Recipe,
            },
        )
        .expect_err("write range exceeds its binding");
    assert_eq!(error.code, "E_INVALID_ARGS", "{error:?}");
    assert_eq!(
        error.arg("refusal"),
        Some("write_range_exceeds_binding"),
        "{error:?}"
    );
    assert_eq!(runtime.stats().cpu_launch_count, 0);
    assert!(launches.lock().expect("lock").is_empty());
}

#[test]
fn a_first_partition_launch_records_its_reason_per_entry() {
    let (mut runtime, module, _) = open(2, &[]);
    let out = runtime.alloc(16).expect("out");
    let record = runtime.alloc(16).expect("record");
    let args = [buffer(&out, 16), Arg::Bytes(&WHOLE), buffer(&record, 16)];
    let geometry = LaunchGeometry::new([1, 1, 1], [4, 1, 1]);
    runtime
        .launch_spanned(
            module,
            "k",
            &args,
            geometry,
            &LaunchSpan::First {
                written: vec![
                    BindingWriteRange {
                        argument: 0,
                        offset_bytes: 0,
                        len_bytes: 16,
                    },
                    BindingWriteRange {
                        argument: 2,
                        offset_bytes: 0,
                        len_bytes: 16,
                    },
                ],
                local: Vec::new(),
                reason: SpanFallback::WritesNotLaneLocal,
            },
        )
        .expect("first");
    runtime
        .launch(module, "double", &args, geometry)
        .expect("plain");
    let span = span_stats(&runtime);
    assert_eq!(span.first_launches, 2);
    assert_eq!(
        span.entries
            .iter()
            .map(|entry| (entry.entry.as_str(), entry.first_launches, entry.fallback))
            .collect::<Vec<_>>(),
        vec![
            ("double", 1, Some(SpanFallback::Unstated)),
            ("k", 1, Some(SpanFallback::WritesNotLaneLocal)),
        ]
    );
    // The written bindings were broadcast: both replicas agree.
    let first = runtime.read(out.clone(), 0, 16).expect("read");
    assert_eq!(
        runtime.read_child(1, out.id, 0, 16).expect("replica"),
        first
    );
}

#[test]
fn a_split_launch_refuses_a_grid_that_is_not_linear() {
    let (mut runtime, module, _) = open(2, &[]);
    let out = runtime.alloc(16).expect("out");
    let error = runtime
        .launch_spanned(
            module,
            "k",
            &[buffer(&out, 16), Arg::Bytes(&WHOLE)],
            LaunchGeometry::new([1, 2, 1], [4, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes: 4,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect_err("not linear");
    assert_eq!(error.code, "E_INVALID_ARGS", "{error:?}");
    assert_eq!(
        error.arg("refusal"),
        Some("workgroup_range_not_linear"),
        "{error:?}"
    );
}

/// What [`grid_reduce`] returns: the result word, each partition's partials
/// and result replicas, the first-stage launches, and the span counters.
struct Reduced {
    result: Vec<u8>,
    partials: Vec<Vec<u8>>,
    results: Vec<Vec<u8>>,
    launches: Vec<(u32, u32)>,
    stats: SpanStats,
}

/// The toy grid reduction over the elements `0..n` on `count` partitions:
/// first stage split by workgroup, second stage replicated.
fn grid_reduce(count: u64, n: u64) -> Reduced {
    let (mut runtime, module, launches) = open(count, &[]);
    let input = runtime.alloc(n * 4).expect("input");
    let elements: Vec<u8> = (0..u32::try_from(n).expect("n"))
        .flat_map(u32::to_le_bytes)
        .collect();
    runtime.write(input.clone(), 0, &elements).expect("input");
    // A scratch of 16 slots, more than the workgroups.
    let partials = runtime.alloc(64).expect("partials");
    let out = runtime.alloc(4).expect("out");
    let groups = u32::try_from(n.div_ceil(4)).expect("groups");
    let args = [
        buffer(&input, n * 4),
        Arg::Bytes(&WHOLE),
        buffer(&partials, 64),
        buffer(&out, 4),
    ];
    runtime
        .launch_spanned(
            module,
            "partial",
            &args,
            LaunchGeometry::new([groups, 1, 1], [4, 1, 1]),
            &LaunchSpan::SplitWorkgroups {
                range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                workgroups_per_unit: 1,
                own_writes: vec![UnitWrite {
                    argument: 2,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect("stage-1");
    runtime
        .launch_spanned(
            module,
            "combine",
            &args,
            LaunchGeometry::new([1, 1, 1], [4, 1, 1]),
            &LaunchSpan::Replicate,
        )
        .expect("stage-2");
    let result = runtime.read(out.clone(), 0, 4).expect("read");
    let used = u64::from(groups) * 4;
    let children = usize::try_from(count.max(1)).expect("count");
    let partials = (0..children)
        .map(|child| {
            if count > 1 {
                runtime.read_child(child, partials.id, 0, used)
            } else {
                runtime.read(partials.clone(), 0, used)
            }
            .expect("partials")
        })
        .collect();
    let results = (0..children)
        .map(|child| {
            if count > 1 {
                runtime.read_child(child, out.id, 0, 4)
            } else {
                runtime.read(out.clone(), 0, 4)
            }
            .expect("result")
        })
        .collect();
    let stats = span_stats(&runtime);
    let launches = launches.lock().expect("lock").clone();
    Reduced {
        result,
        partials,
        results,
        launches,
        stats,
    }
}

#[test]
fn a_workgroup_split_grid_reduction_gathers_every_partial_to_every_partition() {
    for n in [10u64, 40] {
        let one = grid_reduce(1, n);
        let sum: u32 = (0..u32::try_from(n).expect("n")).sum();
        assert_eq!(one.result, sum.to_le_bytes(), "{n} elements");
        let groups = n.div_ceil(4);
        for count in [2u64, 3, 4] {
            let spanned = grid_reduce(count, n);
            assert_eq!(
                spanned.result, one.result,
                "{count} partitions, {n} elements"
            );
            // The second stage saw the full partials on every partition, and wrote
            // the same result on each.
            for (child, partials) in spanned.partials.iter().enumerate() {
                assert_eq!(partials, &one.partials[0], "partition {child}");
            }
            for (child, result) in spanned.results.iter().enumerate() {
                assert_eq!(result, &one.result, "partition {child}");
            }
            assert_eq!(spanned.stats.split_launches, 1);
            assert_eq!(spanned.stats.replicated_launches, 1);
            assert_eq!(spanned.stats.first_launches, 0);
            // Each partition's slots went to every other partition once;
            // the result moved nowhere.
            assert_eq!(spanned.stats.moved_bytes, groups * 4 * (count - 1));
            let filled = groups.min(count);
            assert_eq!(spanned.stats.transfers, filled * (count - 1));
        }
    }
}

#[test]
fn a_workgroup_split_launches_contiguous_workgroup_shares() {
    // Ten workgroups over 3 partitions: shares 4, 3, 3 from workgroups 0, 4,
    // 7, each launching exactly its share.
    let reduced = grid_reduce(3, 40);
    assert_eq!(reduced.launches, vec![(0, 4), (4, 3), (7, 3)]);
}

#[test]
fn fewer_workgroups_than_partitions_leave_the_extra_partitions_idle() {
    // Three workgroups over 5 partitions: the last two launch nothing, and
    // still hold every partial and the result.
    let reduced = grid_reduce(5, 10);
    assert_eq!(reduced.launches, vec![(0, 1), (1, 1), (2, 1)]);
    let one = grid_reduce(1, 10);
    assert_eq!(reduced.result, one.result);
    assert_eq!(reduced.partials.len(), 5);
    for partials in &reduced.partials {
        assert_eq!(partials, &one.partials[0]);
    }
    assert_eq!(reduced.stats.transfers, 3 * 4);
}

#[test]
fn workgroup_split_combines_fault_words_by_the_lowest_nonzero_lane() {
    let (mut runtime, module, launches) = open(3, &[2, 6]);
    let partials = runtime.alloc(8 * 4).expect("partials");
    let record = runtime.alloc(16).expect("record");
    runtime
        .write(record.clone(), 0, &[0; 16])
        .expect("zero record");
    let args = [
        buffer(&partials, 8 * 4),
        Arg::Bytes(&WHOLE),
        buffer(&record, 16),
    ];

    runtime
        .launch_spanned(
            module,
            "k",
            &args,
            LaunchGeometry::new([8, 1, 1], [1, 1, 1]),
            &LaunchSpan::SplitWorkgroups {
                range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                workgroups_per_unit: 1,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: vec![2],
                slab_bindings: Vec::new(),
            },
        )
        .expect("split and combine fault records");

    // The launch only notes the record: no child was read for it.
    let fault = 3_u32.to_le_bytes();
    assert_eq!(runtime.read(record.clone(), 0, 4).expect("record"), fault);
    // The combined record sits on the first partition, where host reads go.
    assert_eq!(
        runtime.read_child(0, record.id, 0, 4).expect("record"),
        fault
    );
    assert_eq!(
        *launches.lock().expect("lock"),
        vec![(0, 3), (3, 3), (6, 2)]
    );
}

#[derive(Default)]
struct FailureControl {
    next_launch: u64,
    launch_count: u64,
    pending: Vec<LaunchId>,
    command_submit_count: u64,
    fail_launch_on: Option<u64>,
    launch_error: Option<HostError>,
    read_error: Option<(HostError, bool)>,
    read_success_without_submit: bool,
    write_submits: bool,
    write_error: Option<(HostError, bool)>,
    fail_read_on: Option<usize>,
    fail_write_on: Option<usize>,
    release_submits: bool,
    release_error: Option<(HostError, bool)>,
    sync_error: Option<HostError>,
}

struct FailureToy {
    class: DeviceClass,
    child_index: usize,
    snapshot: DeviceDiscoverySnapshot,
    partition: Option<VirtualDevice>,
    control: Arc<Mutex<FailureControl>>,
}

impl DeviceRuntime for FailureToy {
    fn class(&self) -> DeviceClass {
        self.class
    }

    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        Ok(self.snapshot.clone())
    }

    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        self.partition = Some(partition.clone());
        Ok(())
    }

    fn open_partitions(&mut self, partitions: &[VirtualDevice]) -> HostResult<()> {
        let Some(first) = partitions.first() else {
            return Err(HostError::invalid_args("zero partitions requested"));
        };
        self.open_partition(first)
    }

    fn compile(&mut self, _source: &ModuleSource) -> HostResult<ModuleId> {
        Ok(ModuleId::new(1))
    }

    fn alloc(&mut self, _len_bytes: u64) -> HostResult<DeviceHandle> {
        Err(HostError::device_unsupported("failure toy allocation"))
    }

    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        Err(HostError::device_unsupported("failure toy mapping"))
    }

    fn write(
        &mut self,
        _buffer: DeviceHandle,
        _offset_bytes: u64,
        _bytes: &[u8],
    ) -> HostResult<()> {
        let mut control = self.control.lock().expect("failure lock");
        if control
            .fail_write_on
            .is_none_or(|child| child == self.child_index)
            && let Some((error, submitted)) = control.write_error.clone()
        {
            if submitted {
                control.command_submit_count += 1;
            }
            return Err(error);
        }
        if control.write_submits {
            control.command_submit_count += 1;
            control.pending.clear();
        }
        Ok(())
    }

    fn read(
        &mut self,
        _buffer: DeviceHandle,
        _offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<Vec<u8>> {
        let mut control = self.control.lock().expect("failure lock");
        if control
            .fail_read_on
            .is_none_or(|child| child == self.child_index)
            && let Some((error, submitted)) = control.read_error.clone()
        {
            if submitted {
                control.command_submit_count += 1;
            }
            return Err(error);
        }
        if !control.pending.is_empty() {
            if !control.read_success_without_submit {
                control.command_submit_count += 1;
            }
            control.pending.clear();
        }
        Ok(vec![0; len_bytes as usize])
    }

    fn launch(
        &mut self,
        _module: ModuleId,
        _entry: &str,
        _args: &[Arg<'_>],
        _geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        let mut control = self.control.lock().expect("failure lock");
        let id = LaunchId::new(control.next_launch.max(1));
        control.next_launch = id.get() + 1;
        control.launch_count += 1;
        if control.fail_launch_on == Some(control.launch_count) {
            let mut error = control.launch_error.clone().expect("launch error");
            error.launch_ids = vec![id];
            return Err(error);
        }
        control.pending.push(id);
        Ok(id)
    }

    fn sync(&mut self) -> HostResult<()> {
        let mut control = self.control.lock().expect("failure lock");
        if let Some(error) = control.sync_error.clone() {
            return Err(error);
        }
        if !control.pending.is_empty() {
            control.command_submit_count += 1;
        }
        control.pending.clear();
        Ok(())
    }

    fn release(&mut self, _handle: DeviceHandle) -> HostResult<()> {
        let mut control = self.control.lock().expect("failure lock");
        if let Some((error, submitted)) = control.release_error.clone() {
            if submitted {
                control.command_submit_count += 1;
            }
            return Err(error);
        }
        if control.release_submits {
            control.command_submit_count += 1;
            control.pending.clear();
        }
        Ok(())
    }

    fn stats(&self) -> RuntimeStats {
        let control = self.control.lock().expect("failure lock");
        RuntimeStats {
            cpu_launch_count: if self.class == DeviceClass::Cpu {
                control.launch_count
            } else {
                0
            },
            gpu_launch_count: if self.class == DeviceClass::Cpu {
                0
            } else {
                control.launch_count
            },
            launch_count: control.launch_count,
            command_submit_count: control.command_submit_count,
            ..RuntimeStats::default()
        }
    }
}

fn open_failure_runtime(count: u64) -> (SpanningRuntime, ModuleId, Arc<Mutex<FailureControl>>) {
    let control = Arc::new(Mutex::new(FailureControl {
        next_launch: 1,
        ..FailureControl::default()
    }));
    let mut runtime = SpanningRuntime::shared(Box::new(FailureToy {
        class: DeviceClass::Cpu,
        child_index: 0,
        snapshot: snapshot(),
        partition: None,
        control: Arc::clone(&control),
    }));
    runtime.discover().expect("discover");
    runtime
        .open_partitions(&shared_partitions(count))
        .expect("open");
    let module = runtime
        .compile(&ModuleSource::new("failure", vec!["split".to_owned()]))
        .expect("compile");
    (runtime, module, control)
}

fn attributed_gpu_snapshot(ordinal: u32, identity: PhysicalDeviceId) -> DeviceDiscoverySnapshot {
    DeviceDiscoverySnapshot::from_enumerated(
        1,
        [DeviceDiscoveryEntry {
            ordinal: DeviceOrdinal::new(ordinal),
            identity,
            device_model: Some("synthetic CUDA device".to_owned()),
            capabilities: capabilities(),
            memory: DeviceMemory {
                tool_report_total_mib: None,
                api_total_bytes: 1 << 20,
                available_bytes: None,
            },
            health: DeviceHealth::Healthy,
            health_generation: DeviceHealthGeneration::initial(),
            probe_provenance: ProbeProvenance {
                probe: "span attribution fixture".to_owned(),
                tool_versions: "synthetic".to_owned(),
            },
        }],
    )
}

fn open_attributed_failure_runtime(
    count: u32,
    failing_child: u32,
) -> (
    SpanningRuntime,
    ModuleId,
    Arc<Mutex<FailureControl>>,
    Vec<u32>,
    Vec<VirtualDevicePartitionId>,
) {
    let ordinals: Vec<u32> = (0..count).map(|index| 17 + index * 13 + count).collect();
    let identities: Vec<PhysicalDeviceId> = (0..count)
        .map(|index| PhysicalDeviceId::cuda(format!("GPU-span-test-{index}"), None))
        .collect();
    let control = Arc::new(Mutex::new(FailureControl {
        next_launch: 1,
        fail_launch_on: Some(u64::from(failing_child + 1)),
        launch_error: Some(HostError {
            code: "E_CUDA_CONTEXT_LOST".to_owned(),
            message: "synthetic CUDA context loss".to_owned(),
            retryable: false,
            launch_ids: Vec::new(),
            args: Vec::new(),
        }),
        ..FailureControl::default()
    }));
    let factory_ordinals = ordinals.clone();
    let factory_identities = identities.clone();
    let factory_control = Arc::clone(&control);
    let mut next_child = 0_usize;
    let factory: ChildFactory = Box::new(move || {
        let index = next_child;
        next_child += 1;
        let identity = factory_identities[index].clone();
        Ok(Box::new(FailureToy {
            class: DeviceClass::Backend(crate::backend::DeviceBackend::Cuda),
            child_index: index,
            snapshot: attributed_gpu_snapshot(factory_ordinals[index], identity),
            partition: None,
            control: Arc::clone(&factory_control),
        }) as Box<dyn DeviceRuntime>)
    });
    let mut runtime = SpanningRuntime::across_devices(factory).expect("runtime");
    runtime.discover().expect("discover");
    let partition_ids: Vec<VirtualDevicePartitionId> = (0..count)
        .map(|index| VirtualDevicePartitionId::new(700 + u64::from(index) * 19 + u64::from(count)))
        .collect();
    let partitions = (0..count)
        .map(|index| {
            VirtualDevice::implicit_local(
                partition_ids[index as usize],
                DeviceClass::Backend(crate::backend::DeviceBackend::Cuda),
                DeviceBinding::Physical(identities[index as usize].clone()),
                capabilities(),
                MemoryBudget::new(1 << 20),
                SafePhysicalLimit::new(1 << 20),
            )
            .expect("admitted")
        })
        .collect::<Vec<_>>();
    runtime.open_partitions(&partitions).expect("open");
    let module = runtime
        .compile(&ModuleSource::new("failure", vec!["split".to_owned()]))
        .expect("compile");
    (runtime, module, control, ordinals, partition_ids)
}

#[test]
fn generated_fatal_child_failures_name_gpu_and_fail_every_partition() {
    for count in 2..=4 {
        for failing_child in 0..count {
            let (mut runtime, module, control, ordinals, partition_ids) =
                open_attributed_failure_runtime(count, failing_child);
            let error = runtime
                .launch_spanned(
                    module,
                    "split",
                    &[Arg::Bytes(&WHOLE)],
                    LaunchGeometry::new([4, 1, 1], [1, 1, 1]),
                    &LaunchSpan::Split {
                        lane_range_arg: crate::runtime::InlineWord {
                            argument: 0,
                            offset_bytes: 0,
                        },
                        lanes: 8,
                        own_writes: Vec::new(),
                        min_nonzero_u32: Vec::new(),
                        fault_records: Vec::new(),
                        slab_bindings: Vec::new(),
                    },
                )
                .expect_err("context loss is fatal to the spanned launch");
            let ordinal = ordinals[failing_child as usize];
            let partition_id = partition_ids[failing_child as usize];
            assert_eq!(error.code, "E_CUDA_CONTEXT_LOST");
            let ordinal_text = ordinal.to_string();
            let partition_text = partition_id.to_string();
            assert_eq!(error.arg("gpu_ordinal"), Some(ordinal_text.as_str()));
            assert_eq!(error.arg("partition_id"), Some(partition_text.as_str()));
            assert_eq!(error.launch_ids.len(), 1);
            assert_eq!(runtime.partitions.len(), count as usize);
            assert_span_device_loss(&runtime);

            let child_launches = control.lock().expect("failure lock").launch_count;
            let rejected = runtime
                .launch(
                    module,
                    "later",
                    &[],
                    LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
                )
                .expect_err("a poisoned span rejects further launches");
            assert_eq!(rejected, error);
            assert_eq!(
                control.lock().expect("failure lock").launch_count,
                child_launches,
                "no child launch runs after the first fatal failure"
            );
        }
    }
}

#[test]
fn generated_fault_combine_and_transfer_failures_poison_the_span() {
    for count in 2..=4 {
        for failing_child in 1..count {
            let (mut runtime, module, control, ordinals, partition_ids) =
                open_attributed_failure_runtime(count, failing_child);
            let buffer = install_failure_buffer(&mut runtime, 810);
            {
                let mut control = control.lock().expect("failure lock");
                control.fail_launch_on = None;
                control.fail_read_on = Some(failing_child as usize);
                control.read_error = Some((
                    HostError {
                        code: "E_CUDA_CONTEXT_LOST".to_owned(),
                        message: "synthetic deferred read loss".to_owned(),
                        retryable: false,
                        launch_ids: Vec::new(),
                        args: Vec::new(),
                    },
                    false,
                ));
            }
            runtime.machine.buffers.faults.insert(
                810,
                vec![PendingFault {
                    offset: 0,
                    len: 4,
                    entry: "fault_record".to_owned(),
                    records: false,
                }],
            );
            let error = runtime
                .read(buffer, 0, 4)
                .expect_err("deferred combine surfaces the lost child");
            generated_loss(error.clone(), failing_child, &ordinals, &partition_ids);
            assert_span_device_loss(&runtime);
            let launched_before = control.lock().expect("failure lock").launch_count;
            assert_eq!(
                runtime
                    .launch(
                        module,
                        "after_combine_loss",
                        &[],
                        LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
                    )
                    .expect_err("a later launch is rejected"),
                error
            );
            assert_eq!(
                control.lock().expect("failure lock").launch_count,
                launched_before
            );

            let (mut runtime, module, control, ordinals, partition_ids) =
                open_attributed_failure_runtime(count, failing_child);
            let _ = install_failure_buffer(&mut runtime, 811);
            {
                let mut control = control.lock().expect("failure lock");
                control.fail_launch_on = None;
                control.fail_write_on = Some(failing_child as usize);
                control.write_error = Some((
                    HostError {
                        code: "E_CUDA_CONTEXT_LOST".to_owned(),
                        message: "synthetic transfer loss".to_owned(),
                        retryable: false,
                        launch_ids: Vec::new(),
                        args: Vec::new(),
                    },
                    false,
                ));
            }
            let error = runtime
                .move_ranges(&[BufferTransfer {
                    child: 0,
                    buffer: 811,
                    offset: 0,
                    len: 4,
                }])
                .expect_err("transfer surfaces the lost destination child");
            generated_loss(error.clone(), failing_child, &ordinals, &partition_ids);
            assert_span_device_loss(&runtime);
            let launched_before = control.lock().expect("failure lock").launch_count;
            assert_eq!(
                runtime
                    .launch(
                        module,
                        "after_transfer_loss",
                        &[],
                        LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
                    )
                    .expect_err("a later launch is rejected"),
                error
            );
            assert_eq!(
                control.lock().expect("failure lock").launch_count,
                launched_before
            );
        }
    }
}

fn failure_error(launch_ids: Vec<LaunchId>) -> HostError {
    HostError {
        code: crate::error::E_DEVICE_UNSUPPORTED.to_owned(),
        message: "injected child failure".to_owned(),
        retryable: true,
        launch_ids,
        args: vec![("phase", "launch-id-test".to_owned())],
    }
}

fn assert_failure_fields(error: &HostError) {
    assert_eq!(error.code, crate::error::E_DEVICE_UNSUPPORTED);
    assert!(error.retryable);
    assert_eq!(error.args, vec![("phase", "launch-id-test".to_owned())]);
}

fn shared_failure_split(runtime: &mut SpanningRuntime, module: ModuleId) -> HostResult<LaunchId> {
    runtime.launch_spanned(
        module,
        "split",
        &[Arg::Bytes(&WHOLE)],
        LaunchGeometry::new([3, 1, 1], [1, 1, 1]),
        &LaunchSpan::Split {
            lane_range_arg: crate::runtime::InlineWord {
                argument: 0,
                offset_bytes: 0,
            },
            lanes: 9,
            own_writes: Vec::new(),
            min_nonzero_u32: Vec::new(),
            fault_records: Vec::new(),
            slab_bindings: Vec::new(),
        },
    )
}

fn shared_failure_replicate(
    runtime: &mut SpanningRuntime,
    module: ModuleId,
) -> HostResult<LaunchId> {
    runtime.launch_spanned(
        module,
        "whole",
        &[],
        LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        &LaunchSpan::Replicate,
    )
}

fn failure_buffer() -> DeviceHandle {
    let partition = partitions(1).remove(0);
    DeviceHandle {
        class: DeviceClass::Cpu,
        kind: DeviceHandleKind::Buffer { len_bytes: 4 },
        id: 99,
        device: partition.bound_device().cloned().expect("device"),
        partition: partition.partition_id(),
    }
}

fn install_failure_buffer(runtime: &mut SpanningRuntime, buffer: u64) -> DeviceHandle {
    let handles: Vec<Option<DeviceHandle>> = runtime
        .partitions
        .iter()
        .enumerate()
        .map(|(child, partition)| {
            Some(DeviceHandle {
                class: runtime.class,
                kind: DeviceHandleKind::Buffer { len_bytes: 4 },
                id: 900 + child as u64,
                device: partition.bound_device().cloned().expect("device"),
                partition: partition.partition_id(),
            })
        })
        .collect();
    let count = handles.len();
    runtime.machine.buffers.entries.insert(
        buffer,
        Logical {
            handles: handles.into(),
            len_bytes: 4,
            layout: Layout::replica(),
            residency: residency::Residency::new(vec![(0, 4); count]),
            owned: vec![(0, 4); count],
        },
    );
    runtime
        .logical_handle(buffer, DeviceHandleKind::Buffer { len_bytes: 4 })
        .expect("logical buffer handle")
}

fn generated_loss(
    error: HostError,
    child: u32,
    ordinals: &[u32],
    ids: &[VirtualDevicePartitionId],
) {
    assert_eq!(error.code, "E_CUDA_CONTEXT_LOST");
    let ordinal = ordinals[child as usize];
    let partition_id = ids[child as usize];
    let ordinal_text = ordinal.to_string();
    let partition_text = partition_id.to_string();
    assert_eq!(error.arg("gpu_ordinal"), Some(ordinal_text.as_str()));
    assert_eq!(error.arg("partition_id"), Some(partition_text.as_str()));
}

fn assert_span_device_loss(runtime: &SpanningRuntime) {
    assert!(runtime.partitions.iter().all(|partition| matches!(
        partition.state(),
        PartitionState::Failed(PartitionFailure::DeviceLoss { .. })
    )));
}

fn assert_pending_mapping(
    runtime: &SpanningRuntime,
    control: &Arc<Mutex<FailureControl>>,
    expected: usize,
) {
    let pending = control.lock().expect("failure lock").pending.len();
    assert_eq!(pending, expected);
    assert_eq!(runtime.machine.launches.pending.len(), pending);
}

#[test]
fn launch_id_mapping_shared_sync_errors_deduplicate_stably() {
    let (mut runtime, module, control) = open_failure_runtime(3);
    assert_eq!(
        shared_failure_split(&mut runtime, module).expect("split"),
        LaunchId::new(1)
    );
    assert_eq!(
        shared_failure_replicate(&mut runtime, module).expect("replicate"),
        LaunchId::new(2)
    );
    control.lock().expect("failure lock").sync_error = Some(failure_error(vec![
        LaunchId::new(4),
        LaunchId::new(2),
        LaunchId::new(4),
        LaunchId::new(1),
        LaunchId::new(2),
    ]));

    let error = runtime.sync().expect_err("injected sync error");
    assert_failure_fields(&error);
    assert_eq!(error.launch_ids, vec![LaunchId::new(2), LaunchId::new(1)]);
}

#[test]
fn launch_id_mapping_read_without_submission_keeps_pending_ids() {
    let (mut runtime, module, control) = open_failure_runtime(3);
    shared_failure_split(&mut runtime, module).expect("split");
    shared_failure_replicate(&mut runtime, module).expect("replicate");
    control.lock().expect("failure lock").read_error = Some((
        failure_error(vec![
            LaunchId::new(3),
            LaunchId::new(1),
            LaunchId::new(3),
            LaunchId::new(4),
        ]),
        false,
    ));

    let error = runtime
        .read(failure_buffer(), 0, 4)
        .expect_err("injected read error");
    assert_failure_fields(&error);
    assert_eq!(error.launch_ids, vec![LaunchId::new(1), LaunchId::new(2)]);

    control.lock().expect("failure lock").sync_error = Some(failure_error(vec![
        LaunchId::new(4),
        LaunchId::new(1),
        LaunchId::new(4),
    ]));
    let error = runtime
        .sync()
        .expect_err("read did not submit pending work");
    assert_failure_fields(&error);
    assert_eq!(error.launch_ids, vec![LaunchId::new(2), LaunchId::new(1)]);
}

#[test]
fn launch_id_mapping_read_submission_and_sync_retire_old_ids() {
    let (mut runtime, module, control) = open_failure_runtime(3);
    shared_failure_split(&mut runtime, module).expect("split");
    control.lock().expect("failure lock").read_error = Some((
        failure_error(vec![LaunchId::new(2), LaunchId::new(1)]),
        true,
    ));

    let error = runtime
        .read(failure_buffer(), 0, 4)
        .expect_err("injected read error");
    assert_failure_fields(&error);
    assert_eq!(error.launch_ids, vec![LaunchId::new(1)]);

    control.lock().expect("failure lock").sync_error = Some(failure_error(vec![
        LaunchId::new(3),
        LaunchId::new(2),
        LaunchId::new(1),
    ]));
    let error = runtime
        .sync()
        .expect_err("failed submitted read must retain pending attribution");
    assert_failure_fields(&error);
    assert_eq!(error.launch_ids, vec![LaunchId::new(1)]);

    control.lock().expect("failure lock").sync_error = None;
    control.lock().expect("failure lock").read_error = None;
    runtime
        .read(failure_buffer(), 0, 4)
        .expect("successful submitted read retires mapping");
    shared_failure_replicate(&mut runtime, module).expect("after read retirement");
    control.lock().expect("failure lock").sync_error =
        Some(failure_error(vec![LaunchId::new(4), LaunchId::new(3)]));
    let error = runtime
        .sync()
        .expect_err("old child ID after read retirement stays untranslated");
    assert_failure_fields(&error);
    assert_eq!(error.launch_ids, vec![LaunchId::new(2), LaunchId::new(3)]);

    control.lock().expect("failure lock").sync_error = None;
    runtime.sync().expect("successful sync retires mapping");
    shared_failure_replicate(&mut runtime, module).expect("after sync retirement");
    control.lock().expect("failure lock").sync_error =
        Some(failure_error(vec![LaunchId::new(5), LaunchId::new(4)]));
    let error = runtime
        .sync()
        .expect_err("old child ID after sync retirement stays untranslated");
    assert_failure_fields(&error);
    assert_eq!(error.launch_ids, vec![LaunchId::new(3), LaunchId::new(4)]);
}

#[test]
fn launch_id_mapping_successful_uncounted_read_retires_pending_ids() {
    let (mut runtime, module, control) = open_failure_runtime(3);
    shared_failure_split(&mut runtime, module).expect("split");
    assert_pending_mapping(&runtime, &control, 3);
    let submits_before = control.lock().expect("failure lock").command_submit_count;
    control
        .lock()
        .expect("failure lock")
        .read_success_without_submit = true;

    runtime
        .read(failure_buffer(), 0, 4)
        .expect("successful CPU-like read retires pending work");
    assert_eq!(
        control.lock().expect("failure lock").command_submit_count,
        submits_before
    );
    assert_pending_mapping(&runtime, &control, 0);

    assert_eq!(
        shared_failure_replicate(&mut runtime, module).expect("next launch"),
        LaunchId::new(2)
    );
    control.lock().expect("failure lock").sync_error =
        Some(failure_error(vec![LaunchId::new(4), LaunchId::new(3)]));
    let error = runtime
        .sync()
        .expect_err("child ID retired by the successful read is no longer mapped");
    assert_failure_fields(&error);
    assert_eq!(error.launch_ids, vec![LaunchId::new(2), LaunchId::new(3)]);
}

#[test]
fn launch_id_mapping_write_and_release_follow_child_retirement() {
    let (mut runtime, module, control) = open_failure_runtime(3);
    shared_failure_split(&mut runtime, module).expect("split");
    assert_pending_mapping(&runtime, &control, 3);
    let span_before = span_stats(&runtime);
    control.lock().expect("failure lock").write_error = Some((
        failure_error(vec![LaunchId::new(3), LaunchId::new(1), LaunchId::new(3)]),
        true,
    ));

    let error = runtime
        .write(failure_buffer(), 0, &[])
        .expect_err("injected submitted write error");
    assert_failure_fields(&error);
    assert_eq!(error.launch_ids, vec![LaunchId::new(1)]);
    assert_eq!(span_stats(&runtime), span_before);
    assert_pending_mapping(&runtime, &control, 3);

    control.lock().expect("failure lock").sync_error = Some(failure_error(vec![
        LaunchId::new(3),
        LaunchId::new(2),
        LaunchId::new(1),
    ]));
    let error = runtime
        .sync()
        .expect_err("failed write retained pending attribution");
    assert_failure_fields(&error);
    assert_eq!(error.launch_ids, vec![LaunchId::new(1)]);
    assert_pending_mapping(&runtime, &control, 3);

    control.lock().expect("failure lock").sync_error = None;
    control.lock().expect("failure lock").write_error = None;
    runtime
        .sync()
        .expect("successful sync retires the failed write's queue");
    assert_pending_mapping(&runtime, &control, 0);

    shared_failure_replicate(&mut runtime, module).expect("write target launch");
    let span_before = span_stats(&runtime);
    control.lock().expect("failure lock").write_submits = true;
    runtime
        .write(failure_buffer(), 0, &[])
        .expect("successful auto-retiring write");
    assert_eq!(span_stats(&runtime), span_before);
    assert_pending_mapping(&runtime, &control, 0);

    shared_failure_replicate(&mut runtime, module).expect("async write target launch");
    let span_before = span_stats(&runtime);
    runtime
        .write_async(failure_buffer(), 0, &[])
        .expect("successful auto-retiring async write");
    assert_eq!(span_stats(&runtime), span_before);
    assert_pending_mapping(&runtime, &control, 0);

    shared_failure_replicate(&mut runtime, module).expect("after writes");
    control.lock().expect("failure lock").sync_error =
        Some(failure_error(vec![LaunchId::new(6), LaunchId::new(5)]));
    let error = runtime
        .sync()
        .expect_err("write retirement drops old mappings");
    assert_failure_fields(&error);
    assert_eq!(error.launch_ids, vec![LaunchId::new(4), LaunchId::new(5)]);

    control.lock().expect("failure lock").sync_error = None;
    runtime
        .sync()
        .expect("successful sync retires write follow-up");
    shared_failure_replicate(&mut runtime, module).expect("release target launch");
    let span_before = span_stats(&runtime);
    control.lock().expect("failure lock").release_error = Some((
        failure_error(vec![LaunchId::new(7), LaunchId::new(7)]),
        true,
    ));
    let error = runtime
        .release(failure_buffer())
        .expect_err("injected submitted release error");
    assert_failure_fields(&error);
    assert_eq!(error.launch_ids, vec![LaunchId::new(5)]);
    assert_eq!(span_stats(&runtime), span_before);
    assert_pending_mapping(&runtime, &control, 1);

    control.lock().expect("failure lock").sync_error = Some(failure_error(vec![LaunchId::new(7)]));
    let error = runtime
        .sync()
        .expect_err("failed release retained pending attribution");
    assert_failure_fields(&error);
    assert_eq!(error.launch_ids, vec![LaunchId::new(5)]);
    assert_pending_mapping(&runtime, &control, 1);

    control.lock().expect("failure lock").sync_error = None;
    control.lock().expect("failure lock").release_error = None;
    runtime
        .sync()
        .expect("successful sync retires failed release");
    shared_failure_replicate(&mut runtime, module).expect("after failed release");
    let span_before = span_stats(&runtime);
    control.lock().expect("failure lock").release_submits = true;
    runtime
        .release(failure_buffer())
        .expect("successful auto-retiring release");
    assert_eq!(span_stats(&runtime), span_before);
    assert_pending_mapping(&runtime, &control, 0);

    shared_failure_replicate(&mut runtime, module).expect("after release retirement");
    control.lock().expect("failure lock").sync_error =
        Some(failure_error(vec![LaunchId::new(9), LaunchId::new(8)]));
    let error = runtime
        .sync()
        .expect_err("release retirement drops old mappings");
    assert_failure_fields(&error);
    assert_eq!(error.launch_ids, vec![LaunchId::new(7), LaunchId::new(8)]);
}

#[test]
fn launch_id_mapping_later_share_failure_burns_id_without_counting_launch() {
    let (mut runtime, module, control) = open_failure_runtime(3);
    {
        let mut control = control.lock().expect("failure lock");
        control.fail_launch_on = Some(2);
        control.launch_error = Some(failure_error(Vec::new()));
    }
    let error = shared_failure_split(&mut runtime, module).expect_err("second share fails");
    assert_failure_fields(&error);
    assert_eq!(error.launch_ids, vec![LaunchId::new(1)]);
    assert_eq!(span_stats(&runtime).split_launches, 0);

    control.lock().expect("failure lock").fail_launch_on = None;
    assert_eq!(
        shared_failure_replicate(&mut runtime, module).expect("retry call"),
        LaunchId::new(2)
    );
    control.lock().expect("failure lock").sync_error = Some(failure_error(vec![
        LaunchId::new(3),
        LaunchId::new(1),
        LaunchId::new(3),
    ]));
    let error = runtime.sync().expect_err("queued shares remain");
    assert_failure_fields(&error);
    assert_eq!(error.launch_ids, vec![LaunchId::new(2), LaunchId::new(1)]);
    let stats = span_stats(&runtime);
    assert_eq!(stats.split_launches, 0);
    assert_eq!(stats.replicated_launches, 1);
}

#[test]
fn launch_id_mapping_exhaustion_fails_before_child_launch() {
    let (mut runtime, module, control) = open_failure_runtime(3);
    runtime.machine.launches.next = u64::MAX;

    let error = shared_failure_replicate(&mut runtime, module)
        .expect_err("exhausted logical ID space must fail closed");
    assert_eq!(error.code, "E_INTERNAL");
    let control = control.lock().expect("failure lock");
    assert_eq!(control.launch_count, 0);
    assert!(control.pending.is_empty());
    drop(control);
    assert_eq!(span_stats(&runtime).replicated_launches, 0);
}

#[test]
fn private_launch_id_exhaustion_fails_before_child_launch() {
    let (mut runtime, module, _) = open(3, &[]);
    let state = runtime.alloc(4).expect("state");
    runtime.machine.launches.next = u64::MAX;

    let error = runtime
        .launch_spanned(
            module,
            "advance",
            &[buffer(&state, 4)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::Replicate,
        )
        .expect_err("exhausted logical ID space must fail closed");
    assert_eq!(error.code, "E_INTERNAL");
    assert!(
        runtime
            .children
            .iter()
            .all(|child| child.stats().launch_count == 0)
    );
    assert_eq!(span_stats(&runtime).replicated_launches, 0);
}

#[test]
fn shared_split_preflights_later_u32_range_before_child_launch() {
    let (mut runtime, module, control) = open_failure_runtime(2);
    let lanes = u64::from(u32::MAX) + 1;
    let error = runtime
        .launch_spanned(
            module,
            "split",
            &[Arg::Bytes(&WHOLE)],
            LaunchGeometry::new([u32::MAX, 1, 1], [1, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 0,
                    offset_bytes: 0,
                },
                lanes,
                own_writes: Vec::new(),
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect_err("second share's lane endpoint exceeds u32");
    assert_eq!(error.code, "E_INVALID_ARGS");
    assert_eq!(runtime.machine.launches.next, 1);
    let control = control.lock().expect("failure lock");
    assert_eq!(control.launch_count, 0);
    assert!(control.pending.is_empty());
}

/// `(count, bytes)` of one entry's syncs of `kind`, `None` when it has none.
fn entry_sync(stats: &SpanStats, entry: &str, kind: SpanSyncKind) -> Option<(u64, u64)> {
    let entry = stats.entries.iter().find(|row| row.entry == entry)?;
    entry
        .syncs
        .iter()
        .find(|row| row.kind == kind)
        .map(|row| (row.count, row.bytes))
}

/// The run total of `kind`.
fn total_sync(stats: &SpanStats, kind: SpanSyncKind) -> Option<(u64, u64)> {
    stats
        .syncs
        .iter()
        .find(|row| row.kind == kind)
        .map(|row| (row.count, row.bytes))
}

/// The planner audit's runtime half: a stencil-shaped lane split (own-write
/// gather, wait; the fault record stays deferred) followed by a workgroup-split
/// reduction (partials all-gather, wait) and its replicated combine. Every
/// sync is counted per entry and kind with its exact count and bytes; the
/// transfer kinds sum to the coarse counters.
#[test]
fn a_stencil_then_reduce_counts_every_sync_by_entry_and_kind() {
    let (mut runtime, module, _) = open(2, &[]);
    let lanes = 8u64;
    let out = runtime.alloc(lanes * 4).expect("out");
    let record = runtime.alloc(16).expect("record");
    runtime.write(record.clone(), 0, &[0; 16]).expect("zero");
    let partials = runtime.alloc(64).expect("partials");
    let sum = runtime.alloc(4).expect("sum");
    let stencil_args = [
        buffer(&out, lanes * 4),
        Arg::Bytes(&WHOLE),
        buffer(&record, 16),
    ];
    runtime
        .launch_spanned(
            module,
            "k",
            &stencil_args,
            LaunchGeometry::new([2, 1, 1], [4, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: vec![2],
                fault_records: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect("stencil");
    let reduce_args = [
        buffer(&out, lanes * 4),
        Arg::Bytes(&WHOLE),
        buffer(&partials, 64),
        buffer(&sum, 4),
    ];
    runtime
        .launch_spanned(
            module,
            "partial",
            &reduce_args,
            LaunchGeometry::new([2, 1, 1], [4, 1, 1]),
            &LaunchSpan::SplitWorkgroups {
                range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                workgroups_per_unit: 1,
                own_writes: vec![UnitWrite {
                    argument: 2,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect("stage-1");
    runtime
        .launch_spanned(
            module,
            "combine",
            &reduce_args,
            LaunchGeometry::new([1, 1, 1], [4, 1, 1]),
            &LaunchSpan::Replicate,
        )
        .expect("stage-2");
    let stats = span_stats(&runtime);

    // Two partitions each send their 16-byte half of `out` to the other.
    assert_eq!(
        entry_sync(&stats, "k", SpanSyncKind::OwnWriteGather),
        Some((2, 32))
    );
    // The 16-byte record is only noted: no host observed it, so nothing was
    // combined and the launch counts no fault-combine sync.
    assert_eq!(entry_sync(&stats, "k", SpanSyncKind::FaultCombine), None);
    assert_eq!(
        entry_sync(&stats, "k", SpanSyncKind::HostWaitAll),
        Some((1, 0))
    );
    // One 4-byte partial slot per partition, each sent to the other.
    assert_eq!(
        entry_sync(&stats, "partial", SpanSyncKind::PartialsAllGather),
        Some((2, 8))
    );
    assert_eq!(
        entry_sync(&stats, "partial", SpanSyncKind::HostWaitAll),
        Some((1, 0))
    );
    // A replicated launch over coherent replicas syncs nothing.
    assert!(
        stats
            .entries
            .iter()
            .find(|row| row.entry == "combine")
            .is_some_and(|row| row.syncs.is_empty())
    );
    assert_eq!(
        entry_sync(&stats, "partial", SpanSyncKind::OwnWriteGather),
        None
    );

    // The run totals add the entries, and the transfer kinds are exactly the
    // coarse counters.
    assert_eq!(
        total_sync(&stats, SpanSyncKind::OwnWriteGather),
        Some((2, 32))
    );
    assert_eq!(total_sync(&stats, SpanSyncKind::HostWaitAll), Some((2, 0)));
    let moving = stats.syncs.iter().filter(|row| row.kind.moves_bytes());
    assert_eq!(
        moving.clone().map(|row| row.count).sum::<u64>(),
        stats.transfers
    );
    assert_eq!(moving.map(|row| row.bytes).sum::<u64>(), stats.moved_bytes);
    assert_eq!(stats.moved_bytes, 32 + 8);
    assert!(stats.syncs.iter().all(|row| row.count > 0));
}

/// A first-partition launch's broadcast and the stale buffer a later write
/// coheres first are separate kinds, and a launch that writes nothing waits
/// on nothing.
#[test]
fn first_broadcast_and_stale_coherence_are_counted_as_their_own_kinds() {
    let (mut runtime, module, _) = open(2, &[]);
    let out = runtime.alloc(16).expect("out");
    let args = [buffer(&out, 16)];
    let geometry = LaunchGeometry::new([1, 1, 1], [1, 1, 1]);
    runtime
        .launch_spanned(
            module,
            "row4",
            &args,
            geometry,
            &LaunchSpan::First {
                written: Vec::new(),
                local: vec![0],
                reason: SpanFallback::Staged,
            },
        )
        .expect("local row write");
    runtime
        .launch_spanned(
            module,
            "row8",
            &args,
            geometry,
            &LaunchSpan::First {
                written: vec![BindingWriteRange {
                    argument: 0,
                    offset_bytes: 8,
                    len_bytes: 4,
                }],
                local: Vec::new(),
                reason: SpanFallback::Recipe,
            },
        )
        .expect("partial row write");
    let stats = span_stats(&runtime);
    assert_eq!(
        entry_sync(&stats, "row8", SpanSyncKind::StaleCoherence),
        Some((1, 16))
    );
    assert_eq!(
        entry_sync(&stats, "row8", SpanSyncKind::FirstBroadcast),
        Some((1, 4))
    );
    assert_eq!(
        entry_sync(&stats, "row8", SpanSyncKind::HostWaitAll),
        Some((1, 0))
    );
    assert_eq!(entry_sync(&stats, "row4", SpanSyncKind::HostWaitAll), None);
    assert_eq!(
        entry_sync(&stats, "row4", SpanSyncKind::FirstBroadcast),
        None
    );
    assert_eq!(stats.moved_bytes, 16 + 4);
}

/// A plain launch with no statement broadcasts every binding: the audit
/// shows it as a first-partition broadcast of the whole buffer.
#[test]
fn a_plain_launch_counts_a_first_broadcast_of_every_binding() {
    let (mut runtime, module, _) = open(2, &[]);
    let out = runtime.alloc(16).expect("out");
    runtime
        .launch(
            module,
            "row4",
            &[buffer(&out, 16)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .expect("plain launch");
    let stats = span_stats(&runtime);
    assert_eq!(
        entry_sync(&stats, "row4", SpanSyncKind::FirstBroadcast),
        Some((1, 16))
    );
}

/// The kinds' spellings are the stats artifact's stable names.
#[test]
fn sync_kinds_have_stable_spellings() {
    let names: Vec<_> = SpanSyncKind::ALL.iter().map(|kind| kind.as_str()).collect();
    assert_eq!(
        names,
        [
            "own-write-gather",
            "partials-all-gather",
            "collective-partials",
            "first-broadcast",
            "stale-coherence",
            "halo-exchange",
            "slab-gather",
            "relayout",
            "fault-combine",
            "host-wait-all"
        ]
    );
}

/// One split launch of the toy kernel over `lanes` lanes whose fault record is
/// the 16 bytes of `record` at `record_offset`.
fn launch_fault_record(
    runtime: &mut SpanningRuntime,
    module: ModuleId,
    out: &DeviceHandle,
    record: &DeviceHandle,
    record_offset: u64,
    lanes: u64,
) {
    let args = [
        buffer(out, 40),
        Arg::Bytes(&WHOLE),
        Arg::Buffer {
            id: record.id,
            offset_bytes: record_offset,
            span_bytes: 16,
        },
    ];
    runtime
        .launch_spanned(
            module,
            "k",
            &args,
            LaunchGeometry::new([3, 1, 1], [4, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: vec![2],
                fault_records: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect("split launch");
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

/// Faults stay on the partition that raised them until the host observes the
/// record: no child is read for a launch, and one read of the whole record
/// range combines every launch's record in a single sync.
#[test]
fn fault_words_stay_deferred_until_the_host_reads_the_records() {
    // Ten lanes over 3 partitions are shares [0, 4), [4, 7), [7, 10): lane 5
    // faults on partition 1, lane 8 on partition 2.
    let (mut runtime, module, _) = open(3, &[5, 8]);
    let out = runtime.alloc(40).expect("out");
    let record = runtime.alloc(48).expect("record");
    runtime.write(record.clone(), 0, &[0; 48]).expect("zero");
    // Launch 0 and 2 reach lane 5 (record word 6); launch 1 stops at lane 5.
    for (slot, lanes) in [(0, 10), (1, 5), (2, 9)] {
        launch_fault_record(&mut runtime, module, &out, &record, slot * 16, lanes);
    }
    let stats = span_stats(&runtime);
    assert_eq!(
        entry_sync(&stats, "k", SpanSyncKind::FaultCombine),
        None,
        "no combine happens at a launch"
    );
    // The first partition has seen no fault of partition 1: the words are
    // still deferred.
    assert_eq!(
        words(&runtime.read_child(0, record.id, 0, 48).expect("child 0")),
        vec![0; 12]
    );
    assert_eq!(
        runtime.read_child(1, record.id, 0, 4).expect("child 1"),
        6u32.to_le_bytes()
    );

    let combined = words(&runtime.read(record.clone(), 0, 48).expect("combined"));
    assert_eq!(combined[0], 6, "launch 0: lane 5 on partition 1");
    assert_eq!(combined[4], 0, "launch 1 did not reach a faulting lane");
    assert_eq!(combined[8], 6, "launch 2: lane 5 on partition 1");
    // One sync combined all three records: the adjacent ranges are one run,
    // read from each of the two other partitions.
    let stats = span_stats(&runtime);
    assert_eq!(
        entry_sync(&stats, "k", SpanSyncKind::FaultCombine),
        Some((2, 96))
    );
    // A second read finds nothing deferred.
    runtime.read(record.clone(), 0, 48).expect("again");
    assert_eq!(
        entry_sync(&span_stats(&runtime), "k", SpanSyncKind::FaultCombine),
        Some((2, 96))
    );
    // The delivery re-zero leaves nothing to combine.
    runtime.write(record.clone(), 0, &[0; 48]).expect("rezero");
    assert_eq!(runtime.read(record, 0, 48).expect("zeroed"), vec![0u8; 48]);
    assert_eq!(
        entry_sync(&span_stats(&runtime), "k", SpanSyncKind::FaultCombine),
        Some((2, 96))
    );
}

/// A fault record of the kernel IR is combined whole: the lowest lane word wins and carries its
/// own code and detail, never the words of another partition's lane.
#[test]
fn kernel_fault_records_combine_whole_by_the_lowest_lane() {
    let (mut runtime, module, _) = open(3, &[]);
    let out = runtime.alloc(40).expect("out");
    let record = runtime.alloc(32).expect("record");
    runtime.write(record.clone(), 0, &[0; 32]).expect("zero");
    let fault = |code: u32, lane_word: u64, detail: u64| {
        let mut bytes = [0u8; 32];
        bytes[..4].copy_from_slice(&code.to_le_bytes());
        bytes[8..16].copy_from_slice(&lane_word.to_le_bytes());
        bytes[16..24].copy_from_slice(&detail.to_le_bytes());
        bytes
    };
    // Cross the old sign-bit boundary, then compete above u32::MAX. The
    // loser there has a smaller low word than the winner.
    let pairs = [
        ((1 << 31) + 1, (1 << 31) - 1),
        ((1 << 32) + 10, (1 << 31) + 1),
        ((2 << 32) + 1, (1 << 32) + 20),
    ];
    for (higher, lower) in pairs {
        runtime.write(record.clone(), 0, &[0; 32]).expect("zero");
        let winner = fault(22, lower | (1 << 63), (1 << 48) + 400);
        for (child, bytes) in [(1, fault(11, higher, 700)), (2, winner)] {
            let handle = runtime.replica(record.id, child).expect("replica");
            runtime.write_child(child, handle, 0, &bytes).expect("seed");
        }
        let args = [
            buffer(&out, 40),
            Arg::Bytes(&WHOLE),
            Arg::Buffer {
                id: record.id,
                offset_bytes: 0,
                span_bytes: 32,
            },
        ];
        runtime
            .launch_spanned(
                module,
                "k",
                &args,
                LaunchGeometry::new([3, 1, 1], [4, 1, 1]),
                &LaunchSpan::Split {
                    lane_range_arg: crate::runtime::InlineWord {
                        argument: 1,
                        offset_bytes: 0,
                    },
                    lanes: 10,
                    own_writes: vec![UnitWrite {
                        argument: 0,
                        base_bytes: 0,
                        bytes_per_unit: 4,
                        extent: UnitExtent::Whole,
                    }],
                    min_nonzero_u32: Vec::new(),
                    fault_records: vec![2],
                    slab_bindings: Vec::new(),
                },
            )
            .expect("split launch");
        // The host read combines: partition 2's whole record wins, code and detail with it.
        assert_eq!(
            runtime.read(record.clone(), 0, 32).expect("combined"),
            winner
        );
    }
    // Without a faulting lane anywhere the record stays zero.
    let clear = runtime.alloc(32).expect("clear");
    runtime.write(clear.clone(), 0, &[0; 32]).expect("zero");
    let args = [
        buffer(&out, 40),
        Arg::Bytes(&WHOLE),
        Arg::Buffer {
            id: clear.id,
            offset_bytes: 0,
            span_bytes: 32,
        },
    ];
    runtime
        .launch_spanned(
            module,
            "k",
            &args,
            LaunchGeometry::new([3, 1, 1], [4, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes: 10,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                fault_records: vec![2],
                slab_bindings: Vec::new(),
            },
        )
        .expect("split launch");
    assert_eq!(runtime.read(clear, 0, 32).expect("clear"), vec![0u8; 32]);
}

/// A fault raised on any partition is the word N = 1 reports, at every lane
/// and partition count: the lowest faulting lane across the partitions.
#[test]
fn a_fault_on_any_partition_reports_the_one_partition_word() {
    for fault in 0..10u64 {
        let (_, one, _, _) = run(1, 10, &[fault]);
        assert_eq!(words(&one)[0], u32::try_from(fault + 1).expect("word"));
        for count in [2, 3, 4, 5] {
            let (_, word, _, _) = run(count, 10, &[fault]);
            assert_eq!(word, one, "{count} partitions, lane {fault}");
        }
    }
    // Competing lanes in two partitions: the lowest lane wins, whichever
    // partition holds it.
    for count in [2, 3, 4] {
        let (_, one, _, _) = run(1, 10, &[9, 4]);
        let (_, word, _, _) = run(count, 10, &[9, 4]);
        assert_eq!(word, one, "{count} partitions");
        assert_eq!(words(&word)[0], 5);
    }
}

/// A host write that covers a deferred record overwrites it on every
/// partition: nothing is combined. One that covers only part of it combines
/// first, so the rest of the record is still the minimum across partitions.
#[test]
fn a_host_write_over_a_deferred_record_drops_or_combines_it() {
    let (mut runtime, module, _) = open(3, &[5]);
    let out = runtime.alloc(40).expect("out");
    let record = runtime.alloc(32).expect("record");
    runtime.write(record.clone(), 0, &[0; 32]).expect("zero");
    launch_fault_record(&mut runtime, module, &out, &record, 0, 10);
    launch_fault_record(&mut runtime, module, &out, &record, 16, 10);
    // Covers the first record only: the second still combines on its own.
    runtime.write(record.clone(), 0, &[0; 16]).expect("zero 0");
    let combined = words(&runtime.read(record.clone(), 0, 32).expect("read"));
    assert_eq!((combined[0], combined[4]), (0, 6));

    launch_fault_record(&mut runtime, module, &out, &record, 0, 10);
    // Covers the whole range: no combine reads at all.
    let before = span_stats(&runtime).moved_bytes;
    runtime
        .write(record.clone(), 0, &[0; 32])
        .expect("zero all");
    assert_eq!(runtime.read(record, 0, 32).expect("zeroed"), vec![0u8; 32]);
    assert_eq!(span_stats(&runtime).moved_bytes, before);
}

/// A transfer from the first partition over a deferred record combines it
/// first, so the broadcast never overwrites another partition's fault.
#[test]
fn a_broadcast_over_a_deferred_record_combines_it_first() {
    let (mut runtime, module, _) = open(3, &[5]);
    let out = runtime.alloc(40).expect("out");
    let record = runtime.alloc(16).expect("record");
    runtime.write(record.clone(), 0, &[0; 16]).expect("zero");
    launch_fault_record(&mut runtime, module, &out, &record, 0, 10);
    runtime
        .move_ranges(&[BufferTransfer {
            child: 0,
            buffer: record.id,
            offset: 0,
            len: 16,
        }])
        .expect("broadcast");
    for child in 0..3 {
        assert_eq!(
            runtime.read_child(child, record.id, 0, 4).expect("child"),
            6u32.to_le_bytes(),
            "partition {child}"
        );
    }
}

/// Releasing the record forgets what was deferred on it.
#[test]
fn releasing_a_record_forgets_its_deferred_faults() {
    let (mut runtime, module, _) = open(3, &[5]);
    let out = runtime.alloc(40).expect("out");
    let record = runtime.alloc(16).expect("record");
    runtime.write(record.clone(), 0, &[0; 16]).expect("zero");
    launch_fault_record(&mut runtime, module, &out, &record, 0, 10);
    runtime.release(record).expect("release");
    assert!(runtime.machine.buffers.faults.is_empty());
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ErrorOp {
    Discover,
    Open,
    Compile,
    Alloc,
    Read,
    Write,
    Source,
    Record,
    Copy,
    Wait,
    Sync,
    Release,
}

#[derive(Default)]
struct ErrorControl {
    calls: Vec<(usize, ErrorOp)>,
    fail_on: BTreeMap<(usize, ErrorOp), usize>,
    recoverable_fail_on: BTreeSet<(usize, ErrorOp)>,
    /// Children whose `release` fails before the toy frees the resource:
    /// the child still owns it. The other children free first and then
    /// report the error, as a driver that tore the resource down and still
    /// failed.
    release_before_free: BTreeSet<usize>,
    next_event: u64,
    events: BTreeMap<u64, usize>,
    recorded: BTreeMap<u64, usize>,
    waits: Vec<(usize, u64)>,
    copies: Vec<(usize, usize)>,
    modules: BTreeSet<(usize, u64)>,
}

impl ErrorControl {
    fn call(&mut self, child: usize, op: ErrorOp) -> HostResult<()> {
        self.calls.push((child, op));
        if let Some(left) = self.fail_on.get_mut(&(child, op)) {
            *left -= 1;
            if *left == 0 {
                self.fail_on.remove(&(child, op));
                let error = if self.recoverable_fail_on.remove(&(child, op)) {
                    Self::recoverable_error(child, op)
                } else {
                    Self::error(child, op)
                };
                return Err(error);
            }
        }
        Ok(())
    }

    fn recoverable_error(child: usize, op: ErrorOp) -> HostError {
        HostError::device_kernel_fault("injected recoverable span child error", Vec::new())
            .with_arg("child", child.to_string())
            .with_arg("operation", format!("{op:?}"))
    }

    fn error(child: usize, op: ErrorOp) -> HostError {
        HostError::internal("injected span child error")
            .with_arg("child", child.to_string())
            .with_arg("operation", format!("{op:?}"))
    }
}

/// The ordinary toy's storage with one-shot errors and stream-event ownership
/// checks. Copy errors represent a driver that queued work before failing.
struct ErrorToy {
    toy: Toy,
    child: usize,
    control: Arc<Mutex<ErrorControl>>,
}

impl DeviceRuntime for ErrorToy {
    fn class(&self) -> DeviceClass {
        self.toy.class()
    }
    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        self.control
            .lock()
            .expect("control")
            .call(self.child, ErrorOp::Discover)?;
        self.toy.discover()
    }
    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        self.control
            .lock()
            .expect("control")
            .call(self.child, ErrorOp::Open)?;
        self.toy.open_partition(partition)
    }
    fn compile(&mut self, source: &ModuleSource) -> HostResult<ModuleId> {
        self.control
            .lock()
            .expect("control")
            .call(self.child, ErrorOp::Compile)?;
        let id = self.toy.compile(source)?;
        self.control
            .lock()
            .expect("control")
            .modules
            .insert((self.child, id.get()));
        Ok(id)
    }
    fn alloc(&mut self, len: u64) -> HostResult<DeviceHandle> {
        self.control
            .lock()
            .expect("control")
            .call(self.child, ErrorOp::Alloc)?;
        self.toy.alloc(len)
    }
    fn wrap_mapped(&mut self, region: &MappedRegion) -> HostResult<DeviceHandle> {
        self.toy.wrap_mapped(region)
    }
    fn write(&mut self, handle: DeviceHandle, offset: u64, bytes: &[u8]) -> HostResult<()> {
        self.control
            .lock()
            .expect("control")
            .call(self.child, ErrorOp::Write)?;
        self.toy.write(handle, offset, bytes)
    }
    fn read(&mut self, handle: DeviceHandle, offset: u64, len: u64) -> HostResult<Vec<u8>> {
        self.control
            .lock()
            .expect("control")
            .call(self.child, ErrorOp::Read)?;
        self.toy.read(handle, offset, len)
    }
    fn launch(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        self.toy.launch(module, entry, args, geometry)
    }
    fn sync(&mut self) -> HostResult<()> {
        self.control
            .lock()
            .expect("control")
            .call(self.child, ErrorOp::Sync)
    }
    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        if self
            .control
            .lock()
            .expect("control")
            .release_before_free
            .contains(&self.child)
        {
            // Refuse before freeing anything: the resource stays live here.
            self.control
                .lock()
                .expect("control")
                .call(self.child, ErrorOp::Release)?;
        }
        self.toy.release(handle.clone())?;
        let mut control = self.control.lock().expect("control");
        control.modules.remove(&(self.child, handle.id));
        control.call(self.child, ErrorOp::Release)
    }
    fn owns_handle(&self, handle: &DeviceHandle) -> bool {
        match handle.kind {
            DeviceHandleKind::Module => self
                .control
                .lock()
                .expect("control")
                .modules
                .contains(&(self.child, handle.id)),
            DeviceHandleKind::Buffer { .. } => self.toy.buffers.contains_key(&handle.id),
        }
    }
    fn stats(&self) -> RuntimeStats {
        self.toy.stats()
    }
    fn peer_source(
        &mut self,
        handle: &DeviceHandle,
        offset: u64,
        len: u64,
    ) -> HostResult<PeerSource> {
        self.toy.validate_handle(handle)?;
        self.control
            .lock()
            .expect("control")
            .call(self.child, ErrorOp::Source)?;
        Ok(PeerSource {
            endpoint: PeerEndpoint {
                device: self.child as u32,
                context: self.child as u64,
            },
            address: offset,
            len,
        })
    }
    fn record_event(&mut self) -> HostResult<StreamEvent> {
        let mut control = self.control.lock().expect("control");
        control.call(self.child, ErrorOp::Record)?;
        control.next_event += 1;
        let id = control.next_event;
        assert!(control.events.insert(id, self.child).is_none());
        control.recorded.insert(id, self.child);
        Ok(StreamEvent(id))
    }
    fn wait_event(&mut self, event: StreamEvent) -> HostResult<()> {
        let mut control = self.control.lock().expect("control");
        assert!(
            control.events.contains_key(&event.0),
            "wait on released event"
        );
        control.waits.push((self.child, event.0));
        control.call(self.child, ErrorOp::Wait)
    }
    fn release_event(&mut self, event: StreamEvent) {
        assert_eq!(
            self.control
                .lock()
                .expect("control")
                .events
                .remove(&event.0),
            Some(self.child)
        );
    }
    fn copy_from_peer(
        &mut self,
        _target: &DeviceHandle,
        _offset: u64,
        source: &PeerSource,
        after: Option<StreamEvent>,
    ) -> HostResult<()> {
        let mut control = self.control.lock().expect("control");
        if let Some(event) = after {
            assert_eq!(
                control.events.get(&event.0),
                Some(&(source.endpoint.device as usize))
            );
        }
        control
            .copies
            .push((source.endpoint.device as usize, self.child));
        control.call(self.child, ErrorOp::Copy)
    }
}

fn open_error_runtime(count: u64) -> (SpanningRuntime, ModuleId, Arc<Mutex<ErrorControl>>) {
    let control = Arc::new(Mutex::new(ErrorControl::default()));
    let shared = Arc::clone(&control);
    let mut child = 0;
    let mut runtime = SpanningRuntime::new(Box::new(move || {
        let toy = ErrorToy {
            toy: Toy {
                snapshot: snapshot(),
                partition: None,
                budget_bytes: 0,
                allocated_bytes: 0,
                buffers: BTreeMap::new(),
                next: 0,
                launches: Arc::new(Mutex::new(Vec::new())),
                windows: Arc::new(Mutex::new(Vec::new())),
                faulting: Vec::new(),
                h2d_bytes: 0,
                launch_count: 0,
                gpu_timing: false,
                zeroed_allocs: Arc::new(Mutex::new(Vec::new())),
            },
            child,
            control: Arc::clone(&shared),
        };
        child += 1;
        Ok(Box::new(toy) as Box<dyn DeviceRuntime>)
    }))
    .expect("runtime");
    runtime.discover().expect("discover");
    runtime.open_partitions(&partitions(count)).expect("open");
    let module = runtime
        .compile(&ModuleSource::new("errors", vec!["k".to_owned()]))
        .expect("compile");
    control.lock().expect("control").calls.clear();
    (runtime, module, control)
}

fn assert_injected(error: &HostError, child: usize, op: ErrorOp) {
    let expected = ErrorControl::error(child, op);
    let mut expected_args = expected.args;
    expected_args.push(("gpu_ordinal", child.to_string()));
    expected_args.push(("partition_id", format!("vp:{}", child + 1)));
    assert_eq!(error.code, expected.code);
    assert_eq!(error.args, expected_args);
}

fn assert_recoverable_injected(error: &HostError, child: usize, op: ErrorOp) {
    let expected = ErrorControl::recoverable_error(child, op);
    assert_eq!(error.code, expected.code);
    assert_eq!(error.args, expected.args);
    assert!(error.is_recoverable());
}

#[test]
fn failed_fault_flush_retains_all_ranges_and_retry_reports_the_first_fault() {
    for (child, op, nth) in [
        (1, ErrorOp::Read, 1),
        (0, ErrorOp::Read, 1),
        (0, ErrorOp::Write, 1),
        (1, ErrorOp::Read, 2),
    ] {
        let (mut runtime, _, control) = open_error_runtime(2);
        let record = runtime.alloc(20).expect("record");
        for (partition, value) in [(0, 9u32), (1, 4u32)] {
            let held = runtime.replica(record.id, partition).expect("replica");
            runtime.children[partition]
                .write(held, 0, &value.to_le_bytes())
                .expect("fault word");
        }
        runtime.sync.begin_entry("first");
        runtime.defer_faults(&[(record.id, 0, 4), (record.id, 8, 4), (record.id, 16, 4)]);
        control
            .lock()
            .expect("control")
            .recoverable_fail_on
            .insert((child, op));
        control
            .lock()
            .expect("control")
            .fail_on
            .insert((child, op), nth);
        assert_recoverable_injected(
            &runtime
                .flush_faults(record.id, 0, 12)
                .expect_err("flush fails once"),
            child,
            op,
        );
        assert_eq!(runtime.sync.entry(), "first");
        assert_eq!(
            runtime.machine.buffers.faults[&record.id].len(),
            3,
            "hit and non-overlapping ranges survive"
        );
        assert_eq!(
            runtime.read(record.clone(), 0, 4).expect("retry"),
            4u32.to_le_bytes()
        );
        assert_eq!(runtime.machine.buffers.faults[&record.id].len(), 2);
        runtime.read(record, 0, 20).expect("remaining runs");
        assert!(runtime.machine.buffers.faults.is_empty());
    }
}

#[test]
fn peer_errors_release_events_and_order_every_attempted_copy() {
    // Two producers feed two destinations. Fail at each driver operation,
    // including a later copy and a later producer record.
    for failure in [
        None,
        Some((0, ErrorOp::Source, 1)),
        Some((1, ErrorOp::Record, 1)),
        Some((2, ErrorOp::Copy, 1)),
        Some((2, ErrorOp::Copy, 2)),
        Some((3, ErrorOp::Copy, 1)),
        Some((2, ErrorOp::Record, 1)),
        Some((0, ErrorOp::Wait, 1)),
    ] {
        let (mut runtime, _, control) = open_error_runtime(4);
        let buffer = runtime.alloc(4).expect("buffer");
        let ranges = [
            BufferTransfer {
                child: 0,
                buffer: buffer.id,
                offset: 0,
                len: 4,
            },
            BufferTransfer {
                child: 1,
                buffer: buffer.id,
                offset: 0,
                len: 4,
            },
        ];
        let pairs = [
            (0, 2, &ranges[0], PeerLinkClass::Peer),
            (1, 2, &ranges[1], PeerLinkClass::Peer),
            (0, 3, &ranges[0], PeerLinkClass::Peer),
        ];
        if let Some((child, op, nth)) = failure {
            control
                .lock()
                .expect("control")
                .fail_on
                .insert((child, op), nth);
        }
        let result = runtime.move_peer(&pairs);
        if let Some((child, op, _)) = failure {
            assert_injected(&result.expect_err("injected peer failure"), child, op);
        } else {
            result.expect("peer success");
        }
        let control = control.lock().expect("control");
        assert!(control.events.is_empty(), "no stranded events: {failure:?}");
        for &(from, to) in &control.copies {
            let fallback = control.calls.contains(&(to, ErrorOp::Sync));
            assert!(
                fallback
                    || control.waits.iter().any(|(waiter, event)| *waiter == from
                        && control.recorded.get(event) == Some(&to)),
                "source must be ordered after even a failed copy: {failure:?}"
            );
        }
        if failure.is_none() {
            assert_eq!(control.waits.len(), 3);
            assert!(!control.calls.iter().any(|(_, op)| *op == ErrorOp::Sync));
        }
        if failure == Some((0, ErrorOp::Wait, 1)) {
            assert!(control.calls.contains(&(2, ErrorOp::Sync)));
            assert!(
                control.waits.iter().any(|(from, _)| *from == 1),
                "a failed wait must not skip other sources"
            );
        }
    }
}

#[test]
fn missing_peer_target_still_orders_prior_copies_and_releases_events() {
    let (mut runtime, _, control) = open_error_runtime(3);
    let good = runtime.alloc(4).expect("good");
    let bad = runtime.alloc(4).expect("bad");
    runtime
        .machine
        .buffers
        .entries
        .get_mut(&bad.id)
        .expect("logical")
        .handles
        .finish_release(2, false);
    let a = BufferTransfer {
        child: 0,
        buffer: good.id,
        offset: 0,
        len: 4,
    };
    let b = BufferTransfer {
        child: 1,
        buffer: bad.id,
        offset: 0,
        len: 4,
    };
    let error = runtime
        .move_peer(&[
            (0, 2, &a, PeerLinkClass::Peer),
            (1, 2, &b, PeerLinkClass::Peer),
        ])
        .expect_err("missing target");
    assert_eq!(error.code, "E_INTERNAL");
    let control = control.lock().expect("control");
    assert!(control.events.is_empty());
    assert_eq!(control.copies, [(0, 2)]);
    assert_eq!(control.waits.len(), 1);
    assert_eq!(control.waits[0].0, 0);
}

#[test]
fn release_errors_still_free_every_buffer_and_module_child() {
    for module_kind in [false, true] {
        for failing_child in 0..3 {
            let (mut runtime, module, control) = open_error_runtime(3);
            let handle = if module_kind {
                runtime
                    .logical_handle(module.get(), DeviceHandleKind::Module)
                    .expect("module")
            } else {
                let buffer = runtime.alloc(16).expect("buffer");
                runtime.defer_faults(&[(buffer.id, 0, 4)]);
                buffer
            };
            for child in failing_child..3 {
                control
                    .lock()
                    .expect("control")
                    .fail_on
                    .insert((child, ErrorOp::Release), 1);
            }
            assert_injected(
                &runtime
                    .release(handle.clone())
                    .expect_err("release reports first error"),
                failing_child,
                ErrorOp::Release,
            );
            assert!(
                runtime
                    .children
                    .iter()
                    .all(|child| child.stats().live_buffers == 0)
            );
            let locked = control.lock().expect("control");
            assert_eq!(
                locked
                    .calls
                    .iter()
                    .filter(|(_, op)| *op == ErrorOp::Release)
                    .count(),
                3
            );
            if module_kind {
                assert!(locked.modules.is_empty());
                assert!(!runtime.machine.modules.contains(handle.id));
                assert!(!runtime.machine.modules.is_cached_id(handle.id));
            } else {
                assert!(!runtime.machine.buffers.entries.contains_key(&handle.id));
                assert!(!runtime.machine.buffers.faults.contains_key(&handle.id));
            }
            drop(locked);
            assert_eq!(
                runtime
                    .release(handle)
                    .expect_err("all children already tried")
                    .code,
                "E_DEVICE_INVALID_HANDLE"
            );
        }
    }
}

/// A child whose release fails before it freed its copy keeps that copy's
/// slot in the logical entry, so the entry stays addressable and a retry
/// frees exactly the children that still hold one. Child 1 fails before
/// freeing (its copy stays live); child 2 fails after freeing (it owns
/// nothing any more, which it answers through `owns_handle`), so only
/// child 1 holds the entry open.
#[test]
fn a_pre_free_release_failure_keeps_the_live_child_for_a_retry() {
    for module_kind in [false, true] {
        let (mut runtime, module, control) = open_error_runtime(3);
        let handle = if module_kind {
            runtime
                .logical_handle(module.get(), DeviceHandleKind::Module)
                .expect("module")
        } else {
            runtime.alloc(16).expect("buffer")
        };
        if !module_kind {
            let out = runtime.alloc(40).expect("out");
            runtime.write(handle.clone(), 0, &[0; 16]).expect("zero");
            launch_fault_record(&mut runtime, module, &out, &handle, 0, 10);
            runtime.release(out).expect("release output");
            assert!(runtime.machine.buffers.faults.contains_key(&handle.id));
        }
        {
            let mut control = control.lock().expect("control");
            control.fail_on.insert((1, ErrorOp::Release), 1);
            control.fail_on.insert((2, ErrorOp::Release), 1);
            control.release_before_free.insert(1);
        }
        assert_injected(
            &runtime
                .release(handle.clone())
                .expect_err("child 1 refuses before freeing"),
            1,
            ErrorOp::Release,
        );
        let slots: Vec<bool> = if module_kind {
            runtime
                .machine
                .modules
                .slot_presence(handle.id)
                .expect("module still tracked while child 1 holds a handle")
        } else {
            runtime.machine.buffers.entries[&handle.id]
                .handles
                .as_slice()
                .iter()
                .map(Option::is_some)
                .collect()
        };
        assert_eq!(slots, [false, true, false], "only child 1 still holds one");
        if module_kind {
            assert!(control.lock().expect("control").modules.contains(&(1, 1)));
            assert!(
                !runtime.machine.modules.is_cached_id(handle.id),
                "partially-released module must be evicted from cache immediately"
            );
        } else {
            let live: Vec<u64> = runtime
                .children
                .iter()
                .map(|child| child.stats().live_buffers)
                .collect();
            assert_eq!(live, [0, 1, 0]);
        }

        if !module_kind {
            assert!(
                runtime.machine.buffers.faults.contains_key(&handle.id),
                "partially released record stays deferred"
            );
        }

        // A retry that fails again still keeps the entry: nothing is
        // stranded and the live child stays addressable.
        control
            .lock()
            .expect("control")
            .fail_on
            .insert((1, ErrorOp::Release), 1);
        assert_injected(
            &runtime
                .release(handle.clone())
                .expect_err("child 1 refuses again"),
            1,
            ErrorOp::Release,
        );
        assert!(
            if module_kind {
                runtime.machine.modules.contains(handle.id)
            } else {
                runtime.machine.buffers.entries.contains_key(&handle.id)
            },
            "the live child keeps the logical entry addressable"
        );

        runtime
            .release(handle.clone())
            .expect("the retry frees the live child");
        if module_kind {
            let locked = control.lock().expect("control");
            assert!(locked.modules.is_empty());
            assert!(!runtime.machine.modules.contains(handle.id));
            assert!(!runtime.machine.modules.is_cached_id(handle.id));
        } else {
            assert!(!runtime.machine.buffers.entries.contains_key(&handle.id));
            assert!(!runtime.machine.buffers.faults.contains_key(&handle.id));
            assert!(
                runtime
                    .children
                    .iter()
                    .all(|child| child.stats().live_buffers == 0)
            );
        }
        assert_eq!(
            runtime
                .release(handle)
                .expect_err("every child copy is freed")
                .code,
            "E_DEVICE_INVALID_HANDLE"
        );
    }
}

#[test]
fn peer_cleanup_errors_preserve_the_copy_error_and_do_not_skip_other_destinations() {
    for cleanup_op in [ErrorOp::Record, ErrorOp::Wait] {
        let (mut runtime, _, control) = open_error_runtime(4);
        let buffer = runtime.alloc(4).expect("buffer");
        let a = BufferTransfer {
            child: 0,
            buffer: buffer.id,
            offset: 0,
            len: 4,
        };
        let b = BufferTransfer {
            child: 1,
            buffer: buffer.id,
            offset: 0,
            len: 4,
        };
        {
            let mut control = control.lock().expect("control");
            control.fail_on.insert((3, ErrorOp::Copy), 1);
            let child = if cleanup_op == ErrorOp::Record { 2 } else { 0 };
            control.fail_on.insert((child, cleanup_op), 1);
            // Even a failed fallback must not strand the remaining events.
            control.fail_on.insert((2, ErrorOp::Sync), 1);
        }
        let error = runtime
            .move_peer(&[
                (0, 2, &a, PeerLinkClass::Peer),
                (1, 2, &b, PeerLinkClass::Peer),
                (0, 3, &a, PeerLinkClass::Peer),
            ])
            .expect_err("copy and cleanup errors");
        assert_injected(&error, 3, ErrorOp::Copy);
        let control = control.lock().expect("control");
        assert!(control.events.is_empty());
        assert!(control.calls.contains(&(2, ErrorOp::Sync)));
        assert!(
            control
                .waits
                .iter()
                .any(|(from, event)| *from == 0 && control.recorded.get(event) == Some(&3)),
            "later destination still ordered"
        );
    }
}

#[test]
fn tiled_write_ranges_partition_and_clip_rows() {
    let geometry = TiledWriteGeometry {
        rows: 4,
        columns: 2,
        stride: 20,
        bytes_per_unit: 16,
        total: 313,
        units: 8,
    };
    for count in [3, 5, 10] {
        let mut owners = vec![0u8; geometry.total as usize];
        for (first, end) in lane_shares(geometry.units, count) {
            let ranges = geometry.ranges(first, end).unwrap();
            for pair in ranges.windows(2) {
                assert!(pair[0].1 < pair[1].0, "ranges must be sorted and merged");
            }
            for (lo, hi) in ranges {
                for owner in &mut owners[lo as usize..hi as usize] {
                    *owner += 1;
                }
            }
        }
        assert!(owners.iter().all(|&count| count == 1));
    }
    assert_eq!(
        geometry.ranges(0, 1).unwrap()[..4],
        [(0, 16), (20, 36), (40, 56), (60, 76)]
    );
    assert!(geometry.ranges(8, 8).unwrap().is_empty());
}

#[test]
fn tiled_write_ranges_reject_invalid_geometry() {
    let valid = TiledWriteGeometry {
        rows: 4,
        columns: 2,
        stride: 20,
        bytes_per_unit: 16,
        total: 320,
        units: 8,
    };
    for bad in [
        TiledWriteGeometry { rows: 0, ..valid },
        TiledWriteGeometry {
            columns: 0,
            ..valid
        },
        TiledWriteGeometry { units: 7, ..valid },
        TiledWriteGeometry {
            total: 321,
            ..valid
        },
        TiledWriteGeometry {
            stride: 33,
            ..valid
        },
        TiledWriteGeometry {
            stride: 16,
            ..valid
        },
        TiledWriteGeometry {
            bytes_per_unit: u64::MAX,
            ..valid
        },
    ] {
        assert!(bad.ranges(0, 1).is_err());
    }
    assert!(valid.ranges(2, 1).is_err());
    assert!(valid.ranges(0, 9).is_err());
}

#[test]
fn tiled_split_gathers_disjoint_row_ranges() {
    for count in [3, 5, 10] {
        let (mut runtime, module, _) = open(count, &[]);
        let out = runtime.alloc(313).unwrap();
        runtime
            .launch_spanned(
                module,
                "tiled_split",
                &[buffer(&out, 313), Arg::Bytes(&WHOLE)],
                LaunchGeometry::new([8, 1, 1], [1, 1, 1]),
                &LaunchSpan::SplitWorkgroups {
                    range_arg: crate::runtime::InlineWord {
                        argument: 1,
                        offset_bytes: 0,
                    },
                    workgroups_per_unit: 1,
                    own_writes: vec![UnitWrite {
                        argument: 0,
                        base_bytes: 0,
                        bytes_per_unit: 16,
                        extent: UnitExtent::Tiled {
                            rows: 4,
                            columns: 2,
                            stride_bytes: 20,
                            total: 313,
                        },
                    }],
                    min_nonzero_u32: Vec::new(),
                    slab_bindings: Vec::new(),
                },
            )
            .unwrap();
        let expected: Vec<u8> = (0..313).map(|byte| (byte % 251 + 1) as u8).collect();
        for child in 0..count as usize {
            assert_eq!(
                runtime.read_child(child, out.id, 0, 313).unwrap(),
                expected,
                "{count} partitions, child {child}"
            );
        }
        let stats = span_stats(&runtime);
        if count <= 8 {
            assert_eq!(stats.moved_bytes, 313 * (count - 1));
            assert_eq!(stats.transfers, if count == 3 { 18 } else { 40 });
        }
    }
}

#[test]
fn tiled_split_refuses_bad_geometry_before_launch() {
    let (mut runtime, module, launches) = open(3, &[]);
    let out = runtime.alloc(320).unwrap();
    for (rows, columns, stride, total) in [
        (0, 2, 20, 320),
        (4, 0, 20, 320),
        (4, 2, 33, 320),
        (4, 2, 16, 320),
        (4, 2, 20, 321),
    ] {
        let result = runtime.launch_spanned(
            module,
            "tiled_split",
            &[buffer(&out, 320), Arg::Bytes(&WHOLE)],
            LaunchGeometry::new([8, 1, 1], [1, 1, 1]),
            &LaunchSpan::SplitWorkgroups {
                range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                workgroups_per_unit: 1,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: 16,
                    extent: UnitExtent::Tiled {
                        rows,
                        columns,
                        stride_bytes: stride,
                        total,
                    },
                }],
                min_nonzero_u32: Vec::new(),
                slab_bindings: Vec::new(),
            },
        );
        assert!(result.is_err());
    }
    assert!(launches.lock().unwrap().is_empty());
}

#[test]
fn allocation_rollback_stops_and_returns_the_first_release_error() {
    for before_free in [false, true] {
        let (mut runtime, _, control) = open_error_runtime(3);
        {
            let mut control = control.lock().expect("control");
            control.fail_on.insert((2, ErrorOp::Alloc), 1);
            control.fail_on.insert((0, ErrorOp::Release), 1);
            if before_free {
                control.release_before_free.insert(0);
            }
        }
        let error = runtime.alloc(16).expect_err("rollback release fails");
        let expected = ErrorControl::error(0, ErrorOp::Release);
        assert_eq!(error.code, expected.code);
        assert_eq!(error.args, expected.args);
        assert_eq!(
            control.lock().expect("control").calls,
            [
                (0, ErrorOp::Alloc),
                (1, ErrorOp::Alloc),
                (2, ErrorOp::Alloc),
                (0, ErrorOp::Release)
            ]
        );
        assert_eq!(
            runtime
                .children
                .iter()
                .map(|child| child.stats().live_buffers)
                .collect::<Vec<_>>(),
            [u64::from(before_free), 1, 0]
        );
        assert!(runtime.machine.buffers.entries.is_empty());
    }
}

#[test]
fn released_buffer_ids_are_not_reused_by_buffers_or_modules() {
    let (mut runtime, first_module, _) = open_error_runtime(2);
    let first = runtime.alloc(8).expect("first buffer");
    runtime.release(first.clone()).expect("release first");
    let second_module = runtime
        .compile(&ModuleSource::new("other", vec!["other".to_owned()]))
        .expect("second module");
    let second = runtime.alloc(8).expect("second buffer");
    assert_eq!(
        [first_module.get(), first.id, second_module.get(), second.id],
        [1, 2, 3, 4]
    );
    assert_eq!(
        runtime.release(first).expect_err("stale buffer").code,
        "E_DEVICE_INVALID_HANDLE"
    );
    runtime.release(second).expect("release second");
}

#[test]
fn compile_failure_keeps_prefix_unpublished_and_retry_compiles_all_children() {
    for failed in 0..3 {
        let (mut runtime, _, control) = open_error_runtime(3);
        let source = ModuleSource::new("retry", vec!["k".to_owned()]);
        control
            .lock()
            .unwrap()
            .fail_on
            .insert((failed, ErrorOp::Compile), 1);
        let error = runtime.compile(&source).expect_err("child compile fails");
        let expected = ErrorControl::error(failed, ErrorOp::Compile);
        assert_eq!((error.code, error.args), (expected.code, expected.args));
        assert_eq!(
            control.lock().unwrap().calls,
            (0..=failed)
                .map(|i| (i, ErrorOp::Compile))
                .collect::<Vec<_>>()
        );
        assert!(
            runtime
                .machine
                .modules
                .lookup_cached(&source.cache_key())
                .is_none()
        );
        control.lock().unwrap().calls.clear();
        let module = runtime.compile(&source).expect("retry succeeds");
        assert_eq!(
            control.lock().unwrap().calls,
            (0..3).map(|i| (i, ErrorOp::Compile)).collect::<Vec<_>>()
        );
        assert_eq!(
            runtime.machine.modules.lookup_cached(&source.cache_key()),
            Some(module.get())
        );
        control.lock().unwrap().calls.clear();
        assert_eq!(runtime.compile(&source).unwrap(), module);
        assert!(control.lock().unwrap().calls.is_empty());
    }
}

#[test]
fn private_sync_stops_on_error_but_host_wait_drains_all_children() {
    for drain in [false, true] {
        let (mut runtime, _, control) = open_error_runtime(3);
        {
            let mut control = control.lock().expect("control");
            control.calls.clear();
            for child in [1, 2] {
                control.fail_on.insert((child, ErrorOp::Sync), 1);
                control.recoverable_fail_on.insert((child, ErrorOp::Sync));
            }
        }
        let error = if drain {
            runtime.host_wait(false)
        } else {
            runtime.sync()
        }
        .expect_err("first child failure");
        assert_recoverable_injected(&error, 1, ErrorOp::Sync);
        let control = control.lock().expect("control");
        let calls: Vec<_> = control
            .calls
            .iter()
            .filter_map(|(child, op)| (*op == ErrorOp::Sync).then_some(*child))
            .collect();
        assert_eq!(calls, if drain { vec![0, 1, 2] } else { vec![0, 1] });
    }
}

#[test]
fn host_wait_returns_first_recoverable_error_but_records_later_fatal_error() {
    let (mut runtime, _, control) = open_error_runtime(3);
    {
        let mut control = control.lock().expect("control");
        control.calls.clear();
        control.fail_on.insert((1, ErrorOp::Sync), 1);
        control.recoverable_fail_on.insert((1, ErrorOp::Sync));
        control.fail_on.insert((2, ErrorOp::Sync), 1);
    }
    let error = runtime.host_wait(false).expect_err("wait failed");
    assert_recoverable_injected(&error, 1, ErrorOp::Sync);
    assert_injected(
        &runtime.check_fatal().expect_err("later fatal is retained"),
        2,
        ErrorOp::Sync,
    );
    let control = control.lock().expect("control");
    assert_eq!(
        control
            .calls
            .iter()
            .filter(|(_, op)| *op == ErrorOp::Sync)
            .count(),
        3
    );
}

#[test]
fn slab_scatter_failure_keeps_successful_prefix_and_skips_accounting() {
    let (mut runtime, _, control) = open_error_runtime(3);
    let slab = runtime
        .alloc_laid_out(
            6,
            &Layout::Slab(SlabSpec {
                row_bytes: 1,
                align_rows: 1,
                halo_bytes: 0,
            }),
        )
        .expect("slab");
    {
        let mut control = control.lock().expect("control");
        control.calls.clear();
        control.fail_on.insert((1, ErrorOp::Write), 1);
        control.recoverable_fail_on.insert((1, ErrorOp::Write));
    }
    let error = runtime
        .write(slab.clone(), 0, &[1, 2, 3, 4, 5, 6])
        .expect_err("second child fails");
    assert_recoverable_injected(&error, 1, ErrorOp::Write);
    assert_eq!(
        runtime.machine.buffers.entries[&slab.id].residency.version,
        1
    );
    assert_eq!(runtime.span.host_scatters, 0);
    assert_eq!(runtime.h2d_bytes, 0);
    let calls = control.lock().expect("control").calls.clone();
    assert_eq!(
        calls
            .iter()
            .filter_map(|(child, op)| (*op == ErrorOp::Write).then_some(*child))
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    let handle = runtime.replica(slab.id, 0).expect("first allocation");
    assert_eq!(runtime.children[0].read(handle, 0, 2).unwrap(), vec![1, 2]);
    runtime
        .write(slab.clone(), 0, &[6, 5, 4, 3, 2, 1])
        .expect("retry");
    assert_eq!(
        runtime.machine.buffers.entries[&slab.id].residency.version,
        2
    );
    assert_eq!(runtime.span.host_scatters, 1);
    assert_eq!(runtime.h2d_bytes, 6);
    assert_eq!(
        runtime.read(slab, 0, 6).expect("read after retry"),
        vec![6, 5, 4, 3, 2, 1]
    );
}

#[test]
fn private_open_factory_failure_retains_only_opened_children() {
    for fail_at in 1..=3 {
        let mut base = toy_factory();
        let mut calls = 0;
        let factory: ChildFactory = Box::new(move || {
            let index = calls;
            calls += 1;
            if index == fail_at {
                return Err(HostError::internal("factory failed"));
            }
            base()
        });
        let mut runtime = SpanningRuntime::new(factory).expect("first child");
        assert!(runtime.open_partitions(&partitions(4)).is_err());
        assert_eq!(runtime.children.len(), fail_at);
        assert!(runtime.partitions.is_empty());
        assert!(runtime.gpu_ordinals.is_empty());
    }
}

#[test]
fn replica_write_failure_keeps_coherence_unpublished() {
    for asynchronous in [false, true] {
        for failed_child in 0..3 {
            let (mut runtime, _, control) = open_error_runtime(3);
            let buffer = runtime.alloc(4).expect("allocate");
            let handles = runtime
                .logical(buffer.id)
                .unwrap()
                .handles
                .as_slice()
                .to_vec();
            let version = runtime.logical(buffer.id).unwrap().residency.version;
            {
                let mut control = control.lock().unwrap();
                control.calls.clear();
                control.fail_on.insert((failed_child, ErrorOp::Write), 1);
                control
                    .recoverable_fail_on
                    .insert((failed_child, ErrorOp::Write));
            }
            let result = if asynchronous {
                runtime.write_async(buffer.clone(), 0, &[1, 2, 3, 4])
            } else {
                runtime.write(buffer.clone(), 0, &[1, 2, 3, 4])
            };
            assert!(result.unwrap_err().is_recoverable());
            assert_eq!(runtime.h2d_bytes, 0);
            assert_eq!(runtime.span.replica_write_bytes, 0);
            assert_eq!(
                runtime.logical(buffer.id).unwrap().residency.version,
                version
            );
            assert_eq!(
                control.lock().unwrap().calls,
                (0..=failed_child)
                    .map(|i| (i, ErrorOp::Write))
                    .collect::<Vec<_>>()
            );
            for (child, handle) in handles.into_iter().enumerate() {
                let expected = if child < failed_child {
                    [1, 2, 3, 4]
                } else {
                    [0; 4]
                };
                assert_eq!(
                    runtime.children[child].read(handle.unwrap(), 0, 4).unwrap(),
                    expected
                );
            }
        }
    }
}

#[test]
fn private_open_discovery_and_open_failures_leave_only_the_open_prefix() {
    for failed_child in 0..3 {
        for op in [ErrorOp::Discover, ErrorOp::Open] {
            let control = Arc::new(Mutex::new(ErrorControl::default()));
            control
                .lock()
                .unwrap()
                .fail_on
                .insert((failed_child, op), 1);
            let shared = Arc::clone(&control);
            let mut child = 0;
            let mut runtime = SpanningRuntime::new(Box::new(move || {
                let toy = ErrorToy {
                    toy: Toy {
                        snapshot: snapshot(),
                        partition: None,
                        budget_bytes: 0,
                        allocated_bytes: 0,
                        buffers: BTreeMap::new(),
                        next: 0,
                        launches: Arc::new(Mutex::new(Vec::new())),
                        windows: Arc::new(Mutex::new(Vec::new())),
                        faulting: Vec::new(),
                        h2d_bytes: 0,
                        launch_count: 0,
                        gpu_timing: false,
                        zeroed_allocs: Arc::new(Mutex::new(Vec::new())),
                    },
                    child,
                    control: Arc::clone(&shared),
                };
                child += 1;
                Ok(Box::new(toy) as Box<dyn DeviceRuntime>)
            }))
            .unwrap();
            assert!(runtime.open_partitions(&partitions(3)).is_err());
            assert_eq!(runtime.children.len(), failed_child.max(1));
            assert!(runtime.partitions.is_empty());
            assert!(runtime.gpu_ordinals.is_empty());
            let mut expected = Vec::new();
            for i in 0..=failed_child {
                expected.push((i, ErrorOp::Discover));
                if i < failed_child || op == ErrorOp::Open {
                    expected.push((i, ErrorOp::Open));
                }
            }
            assert_eq!(control.lock().unwrap().calls, expected);
        }
    }
}

#[test]
fn replicated_launch_accounts_only_after_all_children_encode() {
    for failed_child in 0..3 {
        let (mut runtime, module, control, _, _) = open_attributed_failure_runtime(3, failed_child);
        let result = runtime.launch_spanned(
            module,
            "replica",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::Replicate,
        );
        assert!(result.is_err());
        assert_eq!(
            control.lock().unwrap().launch_count,
            u64::from(failed_child + 1)
        );
        assert_eq!(runtime.machine.launches.next, 1);
        assert_eq!(runtime.span.replicated_launches, 0);
        assert!(!runtime.entries.contains_key("replica"));
    }
    let (mut runtime, module, control, _, _) = open_attributed_failure_runtime(3, 0);
    control.lock().unwrap().fail_launch_on = None;
    let id = runtime
        .launch_spanned(
            module,
            "replica",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::Replicate,
        )
        .unwrap();
    assert_eq!(id.get(), 1);
    assert_eq!(control.lock().unwrap().launch_count, 3);
    assert_eq!(runtime.machine.launches.next, 2);
    assert_eq!(runtime.span.replicated_launches, 1);
    assert_eq!(runtime.entries["replica"].replicated_launches, 1);
}

#[test]
fn failed_peer_copy_keeps_its_error_through_failed_cleanup() {
    let (mut runtime, _, control) = open_error_runtime(3);
    let buffer = runtime.alloc(4).unwrap();
    let range = BufferTransfer {
        child: 0,
        buffer: buffer.id,
        offset: 0,
        len: 4,
    };
    {
        let mut control = control.lock().unwrap();
        control.fail_on.insert((2, ErrorOp::Copy), 1);
        control.fail_on.insert((0, ErrorOp::Wait), 1);
        control.fail_on.insert((2, ErrorOp::Sync), 1);
    }
    let error = runtime
        .move_peer(&[(0, 2, &range, PeerLinkClass::Peer)])
        .unwrap_err();
    assert_injected(&error, 2, ErrorOp::Copy);
    let control = control.lock().unwrap();
    assert!(control.calls.contains(&(0, ErrorOp::Wait)));
    assert!(control.calls.contains(&(2, ErrorOp::Sync)));
    assert!(control.events.is_empty());
}

#[test]
fn slab_gather_failure_does_not_publish_read_accounting() {
    for failed_child in 0..3 {
        let (mut runtime, _, control) = open_error_runtime(3);
        let slab = runtime
            .alloc_laid_out(
                6,
                &Layout::Slab(SlabSpec {
                    row_bytes: 1,
                    align_rows: 1,
                    halo_bytes: 0,
                }),
            )
            .unwrap();
        runtime.write(slab.clone(), 0, &[1, 2, 3, 4, 5, 6]).unwrap();
        {
            let mut control = control.lock().unwrap();
            control.calls.clear();
            control.fail_on.insert((failed_child, ErrorOp::Read), 1);
            control
                .recoverable_fail_on
                .insert((failed_child, ErrorOp::Read));
        }
        assert!(
            runtime
                .read(slab.clone(), 0, 6)
                .unwrap_err()
                .is_recoverable()
        );
        assert_eq!(runtime.d2h_bytes, 0);
        assert_eq!(runtime.span.host_gathers, 0);
        let reads = control
            .lock()
            .unwrap()
            .calls
            .iter()
            .filter_map(|&(child, op)| (op == ErrorOp::Read).then_some(child))
            .collect::<Vec<_>>();
        assert_eq!(reads, (0..=failed_child).collect::<Vec<_>>());
        assert_eq!(runtime.read(slab, 0, 6).unwrap(), [1, 2, 3, 4, 5, 6]);
        assert_eq!(runtime.d2h_bytes, 6);
        assert_eq!(runtime.span.host_gathers, 1);
    }
}

#[test]
fn replica_write_after_partial_release_stops_at_the_missing_handle() {
    for asynchronous in [false, true] {
        let (mut runtime, _, control) = open_error_runtime(3);
        let buffer = runtime.alloc(4).unwrap();
        {
            let mut control = control.lock().unwrap();
            control.fail_on.insert((1, ErrorOp::Release), 1);
            control.recoverable_fail_on.insert((1, ErrorOp::Release));
            control.release_before_free.insert(1);
        }
        assert!(
            runtime
                .release(buffer.clone())
                .unwrap_err()
                .is_recoverable()
        );
        let logical = runtime.logical(buffer.id).unwrap();
        assert_eq!(
            logical
                .handles
                .as_slice()
                .iter()
                .map(Option::is_some)
                .collect::<Vec<_>>(),
            [false, true, false]
        );
        let version = logical.residency.version;
        control.lock().unwrap().calls.clear();
        let result = if asynchronous {
            runtime.write_async(buffer.clone(), 0, &[1, 2, 3, 4])
        } else {
            runtime.write(buffer.clone(), 0, &[1, 2, 3, 4])
        };
        assert_eq!(
            result.unwrap_err().code,
            HostError::internal("replica has no allocation").code
        );
        assert_eq!(
            runtime.logical(buffer.id).unwrap().residency.version,
            version
        );
        assert!(
            !control
                .lock()
                .unwrap()
                .calls
                .iter()
                .any(|(_, op)| *op == ErrorOp::Write)
        );
        assert_eq!(runtime.h2d_bytes, 0);
    }
}

#[test]
fn set_gpu_timing_forwards_to_all_span_children_before_and_after_open() {
    for enable_before_open in [false, true] {
        let mut runtime = SpanningRuntime::new(toy_factory()).expect("first child");
        if enable_before_open {
            runtime.set_gpu_timing(true);
        }
        runtime.discover().expect("discover");
        runtime.open_partitions(&partitions(2)).expect("open");
        if !enable_before_open {
            runtime.set_gpu_timing(true);
        }
        let module = runtime
            .compile(&ModuleSource::new("toy", vec!["k".to_owned()]))
            .expect("compile");
        let out = runtime.alloc(32).expect("out");
        let fault = runtime.alloc(4).expect("fault");
        let mut range = [0_u8; 8];
        range[4..8].copy_from_slice(&8_u32.to_le_bytes());
        runtime
            .launch_spanned(
                module,
                "k",
                &[
                    Arg::Buffer {
                        id: out.id,
                        offset_bytes: 0,
                        span_bytes: 32,
                    },
                    Arg::Bytes(&range),
                    Arg::Buffer {
                        id: fault.id,
                        offset_bytes: 0,
                        span_bytes: 4,
                    },
                ],
                LaunchGeometry::new([2, 1, 1], [4, 1, 1]),
                &LaunchSpan::Split {
                    lane_range_arg: InlineWord {
                        argument: 1,
                        offset_bytes: 0,
                    },
                    lanes: 8,
                    own_writes: vec![UnitWrite {
                        argument: 0,
                        base_bytes: 0,
                        bytes_per_unit: 4,
                        extent: UnitExtent::Whole,
                    }],
                    min_nonzero_u32: vec![2],
                    fault_records: Vec::new(),
                    slab_bindings: Vec::new(),
                },
            )
            .expect("launch");
        runtime.sync().expect("sync");
        let stats = runtime.stats();
        assert_eq!(
            stats.timed_launch_count, 2,
            "enable_before_open={enable_before_open}"
        );
        assert_eq!(
            stats.gpu_busy_ns, 2_000,
            "enable_before_open={enable_before_open}"
        );
        assert_eq!(
            stats.gpu_timer_available,
            Some(true),
            "enable_before_open={enable_before_open}"
        );
    }
}

#[test]
fn alloc_laid_out_zeroed_clears_slabs_and_replicas_on_device_without_host_writes() {
    let zeroed_allocs = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&zeroed_allocs);
    let mut runtime = SpanningRuntime::new(Box::new(move || {
        Ok(Box::new(Toy {
            snapshot: snapshot(),
            partition: None,
            budget_bytes: 0,
            allocated_bytes: 0,
            buffers: BTreeMap::new(),
            next: 0,
            launches: Arc::new(Mutex::new(Vec::new())),
            windows: Arc::new(Mutex::new(Vec::new())),
            faulting: Vec::new(),
            h2d_bytes: 0,
            launch_count: 0,
            gpu_timing: false,
            zeroed_allocs: Arc::clone(&recorded),
        }) as Box<dyn DeviceRuntime>)
    }))
    .expect("first child");
    runtime.discover().expect("discover");
    runtime.open_partitions(&partitions(2)).expect("open");

    let slab_layout = Layout::Slab(SlabSpec {
        row_bytes: 4,
        align_rows: 1,
        halo_bytes: 0,
    });
    let plain_slab = runtime
        .alloc_laid_out(64, &slab_layout)
        .expect("plain slab");
    assert!(
        zeroed_allocs.lock().expect("lock").is_empty(),
        "ordinary alloc_laid_out must not invoke alloc_zeroed"
    );
    runtime.release(plain_slab).expect("release plain slab");

    let slab = runtime
        .alloc_laid_out_zeroed(64, &slab_layout)
        .expect("slab zeroed");
    assert_eq!(*zeroed_allocs.lock().expect("lock"), vec![32, 32]);

    let forced = runtime
        .alloc_laid_out_zeroed(
            32,
            &Layout::Replica {
                forced_by: Some("test".into()),
            },
        )
        .expect("forced replica zeroed");
    assert_eq!(*zeroed_allocs.lock().expect("lock"), vec![32, 32, 32, 32]);

    let replica = runtime.alloc_zeroed(16).expect("replica zeroed");
    assert_eq!(
        *zeroed_allocs.lock().expect("lock"),
        vec![32, 32, 32, 32, 16, 16]
    );

    assert_eq!(runtime.read(slab, 0, 64).unwrap(), vec![0_u8; 64]);
    assert_eq!(runtime.read(forced, 0, 32).unwrap(), vec![0_u8; 32]);
    assert_eq!(runtime.read(replica, 0, 16).unwrap(), vec![0_u8; 16]);
    let stats = runtime.stats();
    assert_eq!(stats.host_to_device_bytes, 0);
    assert_eq!(stats.span.expect("span").replica_write_bytes, 0);
}

#[test]
fn shared_rank_two_rgb_slabs_accumulate_across_all_lanes() {
    const LANES: u64 = 96 * 96;
    const BYTES: u64 = LANES * 4;
    let layout = Layout::Slab(SlabSpec {
        row_bytes: 96 * 4,
        align_rows: 1,
        halo_bytes: 0,
    });
    let (mut single, _, _) = open_shared_runtime(1, &[]);
    for zeroed in [false, true] {
        let error = if zeroed {
            single.alloc_laid_out_zeroed(BYTES, &layout)
        } else {
            single.alloc_laid_out(BYTES, &layout)
        }
        .unwrap_err();
        assert!(error.has_arg("refusal", "slab_needs_partitions"));
    }
    let (mut shared, _, _) = open_shared_runtime(4, &[]);
    for zeroed in [false, true] {
        let error = if zeroed {
            shared.alloc_laid_out_zeroed(BYTES - 1, &layout)
        } else {
            shared.alloc_laid_out(BYTES - 1, &layout)
        }
        .unwrap_err();
        assert!(error.has_arg("refusal", "slab_len_not_whole_rows"));
    }
    let run = |count: u64| {
        let (mut runtime, module, launches) = open_shared_runtime(count, &[]);
        // A single partition retains the child's slab refusal; use its ordinary
        // allocation as the unsplit reference.
        let planes: Vec<_> = (0..3)
            .map(|plane| {
                if count == 1 {
                    runtime.alloc_zeroed(BYTES)
                } else if plane == 0 {
                    runtime.alloc_laid_out(BYTES, &layout)
                } else {
                    runtime.alloc_laid_out_zeroed(BYTES, &layout)
                }
                .unwrap()
            })
            .collect();
        let args = [
            buffer(&planes[0], BYTES),
            buffer(&planes[1], BYTES),
            buffer(&planes[2], BYTES),
            Arg::Bytes(&WHOLE),
        ];
        for _ in 0..2 {
            runtime
                .launch_spanned(
                    module,
                    "rgb",
                    &args,
                    LaunchGeometry::new([LANES as u32 / 32, 1, 1], [32, 1, 1]),
                    &LaunchSpan::Split {
                        lane_range_arg: crate::runtime::InlineWord {
                            argument: 3,
                            offset_bytes: 0,
                        },
                        lanes: LANES,
                        own_writes: Vec::new(),
                        min_nonzero_u32: Vec::new(),
                        fault_records: Vec::new(),
                        slab_bindings: Vec::new(),
                    },
                )
                .unwrap();
        }
        let output: Vec<_> = planes
            .into_iter()
            .map(|p| runtime.read(p, 0, BYTES).unwrap())
            .collect();
        let calls = launches.lock().unwrap().clone();
        (output, calls)
    };
    let (one, _) = run(1);
    let (split, calls) = run(4);
    assert_eq!(split, one);
    assert_eq!(
        calls,
        vec![
            (0, 2304),
            (2304, 2304),
            (4608, 2304),
            (6912, 2304),
            (0, 2304),
            (2304, 2304),
            (4608, 2304),
            (6912, 2304)
        ]
    );
    for (plane, bytes) in split.iter().enumerate() {
        for (lane, word) in bytes.chunks_exact(4).enumerate() {
            assert_eq!(
                f32::from_le_bytes(word.try_into().unwrap()),
                2.0 * (plane + 1) as f32,
                "plane {plane}, row {}, col {}",
                lane / 96,
                lane % 96
            );
        }
    }
}
