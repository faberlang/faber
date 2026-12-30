//! Owned slabs on the spanning runtime, over toy children
//! that enforce a byte budget, keep their own stores, and log every host
//! call. The proofs are by what each child was asked and what it holds, not by
//! what a kernel computed: a slab 1.5 times one child's budget allocates
//! across two children where the same buffer as a replica is refused; host
//! writes scatter and reads gather by owned range; the validity ranges follow
//! the write and transfer rules; capacity and placement are reported.
//!
//! Entry `k`: lane `l` (grid position plus the range's first lane) below the
//! range end writes `3 l + 1` at its own `u32` element of argument 0. Entry
//! `row4`: writes 55 into word 1 of argument 0's binding. Entry `noop`: reads
//! its bindings and writes nothing.

use super::*;
use crate::device_identity::PhysicalDeviceId;
use crate::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};
use crate::error::E_DEVICE_UNSUPPORTED_NOT_YET;
use crate::partition::{DeviceBinding, MemoryBudget, SafePhysicalLimit, VirtualDevicePartitionId};
use crate::runtime::LayoutKind;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

/// One call a child saw.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Call {
    Write { child: u32, offset: u64, len: u64 },
    Read { child: u32, offset: u64, len: u64 },
    Launch { child: u32 },
    PatchedInline { child: u32, bytes: Vec<u8> },
    Sync { child: u32 },
}

type Log = Arc<Mutex<Vec<Call>>>;

struct SlabToy {
    log: Log,
    index: u32,
    partition: Option<VirtualDevice>,
    budget_bytes: u64,
    allocated_bytes: u64,
    peak_bytes: u64,
    buffers: BTreeMap<u64, Vec<u8>>,
    next: u64,
    fail_sync: bool,
}

impl SlabToy {
    fn note(&self, call: Call) {
        self.log.lock().expect("log").push(call);
    }

    fn data(&mut self, handle: &DeviceHandle) -> HostResult<&mut Vec<u8>> {
        self.buffers
            .get_mut(&handle.id)
            .ok_or_else(|| HostError::device_invalid_handle("slab toy: unknown buffer"))
    }
}

impl DeviceRuntime for SlabToy {
    fn class(&self) -> DeviceClass {
        DeviceClass::Cpu
    }

    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        Ok(DeviceDiscoverySnapshot::from_enumerated(0, Vec::new()))
    }

    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        self.budget_bytes = partition.budget().bytes();
        self.partition = Some(partition.clone());
        Ok(())
    }

    fn open_partitions(&mut self, partitions: &[VirtualDevice]) -> HostResult<()> {
        let first = partitions
            .first()
            .ok_or_else(|| HostError::invalid_args("no partitions"))?;
        self.open_partition(first)?;
        self.budget_bytes = partitions.iter().map(|p| p.budget().bytes()).sum();
        Ok(())
    }

    fn compile(&mut self, _source: &ModuleSource) -> HostResult<ModuleId> {
        Ok(ModuleId::new(1))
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
        self.peak_bytes = self.peak_bytes.max(self.allocated_bytes);
        let partition = self.partition.as_ref().expect("open");
        Ok(DeviceHandle {
            class: DeviceClass::Cpu,
            kind: DeviceHandleKind::Buffer { len_bytes },
            id: self.next,
            device: partition.bound_device().cloned().expect("bound"),
            partition: partition.partition_id(),
        })
    }

    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        Err(HostError::device_unsupported("slab toy"))
    }

    fn write(&mut self, buffer: DeviceHandle, offset: u64, bytes: &[u8]) -> HostResult<()> {
        self.note(Call::Write {
            child: self.index,
            offset,
            len: bytes.len() as u64,
        });
        let data = self.data(&buffer)?;
        let end = offset as usize + bytes.len();
        if end > data.len() {
            return Err(HostError::invalid_args("slab toy: write out of range"));
        }
        data[offset as usize..end].copy_from_slice(bytes);
        Ok(())
    }

    fn read(&mut self, buffer: DeviceHandle, offset: u64, len: u64) -> HostResult<Vec<u8>> {
        self.note(Call::Read {
            child: self.index,
            offset,
            len,
        });
        let data = self.data(&buffer)?;
        let end = (offset + len) as usize;
        if end > data.len() {
            return Err(HostError::invalid_args("slab toy: read out of range"));
        }
        Ok(data[offset as usize..end].to_vec())
    }

    fn launch(
        &mut self,
        _module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        self.note(Call::Launch { child: self.index });
        let Some(Arg::Buffer {
            id, offset_bytes, ..
        }) = args.first()
        else {
            return Ok(LaunchId::new(1));
        };
        let base = *offset_bytes as usize;
        if entry == "combined" {
            let Some(Arg::Bytes(bytes)) = args.get(2) else {
                panic!("combined inline-word ABI");
            };
            self.note(Call::PatchedInline {
                child: self.index,
                bytes: bytes.to_vec(),
            });
            return Ok(LaunchId::new(1));
        }
        match entry {
            "copy" | "copy_local" => {
                let (Some(Arg::Buffer { id: dst_id, .. }), Some(Arg::Bytes(range))) =
                    (args.get(1), args.get(2))
                else {
                    panic!("slab toy copy ABI");
                };
                let dst_origin = match args.get(3) {
                    Some(Arg::Bytes(bytes)) if bytes.len() == 16 => {
                        u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize
                    }
                    _ => 0,
                };
                let first = u32::from_le_bytes([range[0], range[1], range[2], range[3]]);
                let end = u32::from_le_bytes([range[4], range[5], range[6], range[7]]);
                let threads = geometry.grid[0] * geometry.block[0];
                let src_origin = if entry == "copy_local" {
                    match args.get(4) {
                        Some(Arg::Bytes(bytes)) if bytes.len() == 16 => {
                            u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize
                        }
                        _ => 0,
                    }
                } else {
                    0
                };
                let src = self.buffers.get(id).expect("gathered source").clone();
                let dst = self.buffers.get_mut(dst_id).expect("copy destination");
                for thread in 0..threads {
                    let lane = (u64::from(first) + u64::from(thread)) as usize;
                    if lane >= end as usize {
                        continue;
                    }
                    let src_at = (lane - src_origin) * 4;
                    let dst_at = lane.checked_sub(dst_origin).expect("destination origin") * 4;
                    dst[dst_at..dst_at + 4].copy_from_slice(&src[src_at..src_at + 4]);
                }
            }
            "k" => {
                let Some(Arg::Bytes(range)) = args.get(1) else {
                    panic!("slab toy lane ABI");
                };
                let origin = match args.get(2) {
                    Some(Arg::Bytes(bytes)) if bytes.len() == 16 => {
                        u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize
                    }
                    _ => 0,
                };
                let first = u32::from_le_bytes([range[0], range[1], range[2], range[3]]);
                let end = u32::from_le_bytes([range[4], range[5], range[6], range[7]]);
                let threads = geometry.grid[0] * geometry.block[0];
                for thread in 0..threads {
                    let lane = u64::from(first) + u64::from(thread);
                    if lane >= u64::from(end) {
                        continue;
                    }
                    let value = (3 * lane + 1) as u32;
                    let local = (lane as usize).checked_sub(origin).expect("local index");
                    let at = base + local * 4;
                    self.buffers.get_mut(id).expect("lane buffer")[at..at + 4]
                        .copy_from_slice(&value.to_le_bytes());
                }
            }
            "halo_copy" | "halo_clamp" | "replica_wrap" => {
                let (Some(Arg::Buffer { id: dst_id, .. }), Some(Arg::Bytes(range))) =
                    (args.get(1), args.get(2))
                else {
                    panic!("slab toy halo_copy ABI");
                };
                let read_origin = |pos: usize| match args.get(pos) {
                    Some(Arg::Bytes(bytes)) if bytes.len() == 16 => {
                        u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize
                    }
                    _ => 0,
                };
                let src_origin = read_origin(3);
                let dst_origin = read_origin(4);
                let first = u32::from_le_bytes([range[0], range[1], range[2], range[3]]);
                let end = u32::from_le_bytes([range[4], range[5], range[6], range[7]]);
                let threads = geometry.grid[0] * geometry.block[0];
                let src_bytes = self.buffers.get(id).expect("src buffer").clone();
                let dst_buf = self.buffers.get_mut(dst_id).expect("dst buffer");
                let read_u32 = |global_idx: usize| -> u32 {
                    let local = global_idx.checked_sub(src_origin).expect("src local");
                    let at = local * 4;
                    u32::from_le_bytes([
                        src_bytes[at],
                        src_bytes[at + 1],
                        src_bytes[at + 2],
                        src_bytes[at + 3],
                    ])
                };
                for thread in 0..threads {
                    let lane = (u64::from(first) + u64::from(thread)) as usize;
                    if lane >= end as usize {
                        continue;
                    }
                    let curr = read_u32(lane);
                    let prev = if lane > 0 {
                        read_u32(lane - 1)
                    } else if entry == "halo_clamp" {
                        curr
                    } else if entry == "replica_wrap" {
                        read_u32(src_bytes.len() / 4 - 1)
                    } else {
                        0
                    };
                    let next = if entry == "halo_clamp" {
                        if lane + 1 < src_origin + src_bytes.len() / 4 {
                            read_u32(lane + 1)
                        } else {
                            curr
                        }
                    } else {
                        0
                    };
                    let sum = prev.wrapping_add(curr).wrapping_add(next);
                    let dst_local = lane.checked_sub(dst_origin).expect("dst local");
                    let at = dst_local * 4;
                    dst_buf[at..at + 4].copy_from_slice(&sum.to_le_bytes());
                }
            }
            "gather_first" => {
                let (Some(Arg::Buffer { id: dst_id, .. }), Some(Arg::Bytes(range))) =
                    (args.get(1), args.get(2))
                else {
                    panic!("slab toy gather_first ABI");
                };
                let read_origin = |pos: usize| match args.get(pos) {
                    Some(Arg::Bytes(bytes)) if bytes.len() == 16 => {
                        u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize
                    }
                    _ => 0,
                };
                let src_origin = read_origin(3);
                let dst_origin = read_origin(4);
                let first = u32::from_le_bytes([range[0], range[1], range[2], range[3]]);
                let end = u32::from_le_bytes([range[4], range[5], range[6], range[7]]);
                let threads = geometry.grid[0] * geometry.block[0];
                let src_bytes = self.buffers.get(id).expect("src buffer").clone();
                let dst_buf = self.buffers.get_mut(dst_id).expect("dst buffer");
                let at0 = 0usize.checked_sub(src_origin).expect("gather origin 0") * 4;
                let head = u32::from_le_bytes([
                    src_bytes[at0],
                    src_bytes[at0 + 1],
                    src_bytes[at0 + 2],
                    src_bytes[at0 + 3],
                ]);
                for thread in 0..threads {
                    let lane = (u64::from(first) + u64::from(thread)) as usize;
                    if lane >= end as usize {
                        continue;
                    }
                    let dst_local = lane.checked_sub(dst_origin).expect("dst local");
                    let at = dst_local * 4;
                    dst_buf[at..at + 4].copy_from_slice(&(head + lane as u32).to_le_bytes());
                }
            }
            "stride" => {
                let Some(Arg::Bytes(origin)) = args.get(2) else {
                    panic!("slab toy stride ABI");
                };
                let stride = u64::from_le_bytes(origin[8..16].try_into().unwrap()) as u32;
                self.buffers.get_mut(id).expect("stride buffer")[base..base + 4]
                    .copy_from_slice(&stride.to_le_bytes());
            }
            "row4" => {
                self.buffers.get_mut(id).expect("row buffer")[base + 4..base + 8]
                    .copy_from_slice(&55u32.to_le_bytes());
            }
            "gemv" => {
                // GEMV split over workgroups: args[0] is the [rows, 1] weight
                // read through its slab origin, args[1] the [rows] output
                // written through its own origin, args[2] the workgroup range
                // word. Workgroup w adds one to weight row w's word and stores
                // it at its local output row.
                let (weight_id, out_id) = (id, {
                    let Arg::Buffer { id, .. } = args.get(1).expect("gemv output") else {
                        panic!("gemv output is a buffer");
                    };
                    *id
                });
                let origin = |pos: usize| match args.get(pos) {
                    Some(Arg::Bytes(bytes)) if bytes.len() == 16 => {
                        u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize
                    }
                    _ => 0,
                };
                let weight_origin = origin(3);
                let out_origin = origin(4);
                let range = args.get(2).expect("gemv range");
                let Arg::Bytes(range) = range else {
                    panic!("gemv range word");
                };
                let first = u32::from_le_bytes([range[0], range[1], range[2], range[3]]);
                let end = u32::from_le_bytes([range[4], range[5], range[6], range[7]]);
                let weight = self.buffers.get(weight_id).expect("gemv weight").clone();
                let out = self.buffers.get_mut(&out_id).expect("gemv output");
                for workgroup in first..end.min(first + geometry.grid[0]) {
                    let weight_local = (workgroup as usize - weight_origin) * 4;
                    let word = u32::from_le_bytes([
                        weight[weight_local],
                        weight[weight_local + 1],
                        weight[weight_local + 2],
                        weight[weight_local + 3],
                    ])
                    .wrapping_add(1);
                    let out_local = (workgroup as usize - out_origin) * 4;
                    out[out_local..out_local + 4].copy_from_slice(&word.to_le_bytes());
                }
                // A fault-marker launch records `row + 1` in the partition's
                // own fault word for each designated row: rows 2 and 6, one
                // per partition at two partitions.
                if args
                    .get(6)
                    .map(|marker| matches!(marker, Arg::Bytes(bytes) if bytes.first() == Some(&1)))
                    .unwrap_or(false)
                {
                    let Arg::Buffer { id: fault_id, .. } = args.get(5).expect("gemv fault record")
                    else {
                        panic!("gemv fault record is a buffer");
                    };
                    let fault = self.buffers.get_mut(&fault_id).expect("gemv fault word");
                    for workgroup in first..end.min(first + geometry.grid[0]) {
                        if workgroup == 2 || workgroup == 6 {
                            fault[..4].copy_from_slice(&(workgroup.wrapping_add(1)).to_le_bytes());
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(LaunchId::new(1))
    }

    fn sync(&mut self) -> HostResult<()> {
        self.note(Call::Sync { child: self.index });
        if self.fail_sync {
            return Err(HostError::internal("injected pending child failure"));
        }
        Ok(())
    }

    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        if let Some(buffer) = self.buffers.remove(&handle.id) {
            self.allocated_bytes -= buffer.len() as u64;
        }
        Ok(())
    }

    fn stats(&self) -> RuntimeStats {
        RuntimeStats {
            allocated_bytes: self.allocated_bytes,
            peak_allocated_bytes: self.peak_bytes,
            live_buffers: self.buffers.len() as u64,
            ..RuntimeStats::default()
        }
    }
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

/// An open spanning runtime over `count` toy children of `budget` bytes each,
/// its module, and the log of every child call.
fn open_slab(count: u64, budget: u64) -> (SpanningRuntime, ModuleId, Log) {
    open_slab_with_sync_failure(count, budget, None)
}

fn open_slab_with_sync_failure(
    count: u64,
    budget: u64,
    fail_sync_child: Option<u32>,
) -> (SpanningRuntime, ModuleId, Log) {
    open_slab_budgets(&vec![budget; count as usize], fail_sync_child)
}

fn open_slab_budgets(
    budgets: &[u64],
    fail_sync_child: Option<u32>,
) -> (SpanningRuntime, ModuleId, Log) {
    let log: Log = Arc::new(Mutex::new(Vec::new()));
    let made = Arc::clone(&log);
    let index = Arc::new(AtomicU32::new(0));
    let mut runtime = SpanningRuntime::across_devices(Box::new(move || {
        let child_index = index.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(SlabToy {
            log: Arc::clone(&made),
            index: child_index,
            partition: None,
            budget_bytes: 0,
            allocated_bytes: 0,
            peak_bytes: 0,
            buffers: BTreeMap::new(),
            next: 0,
            fail_sync: fail_sync_child == Some(child_index),
        }) as Box<dyn DeviceRuntime>)
    }))
    .expect("first child");
    runtime.discover().expect("discover");
    let parts: Vec<_> = budgets
        .iter()
        .enumerate()
        .map(|(i, budget)| {
            VirtualDevice::implicit_local(
                VirtualDevicePartitionId::new(i as u64 + 1),
                DeviceClass::Cpu,
                DeviceBinding::Physical(PhysicalDeviceId::cpu(format!("toy-{i}"))),
                capabilities(),
                MemoryBudget::new(*budget),
                SafePhysicalLimit::new(*budget),
            )
            .expect("admitted")
        })
        .collect();
    runtime.open_partitions(&parts).expect("open");
    let module = runtime
        .compile(&ModuleSource::new(
            "toy",
            vec!["k".to_owned(), "row4".to_owned(), "noop".to_owned()],
        ))
        .expect("compile");
    (runtime, module, log)
}

fn rows_of(row_bytes: u64, align_rows: u64, halo_bytes: u64) -> Layout {
    Layout::Slab(SlabSpec {
        row_bytes,
        align_rows,
        halo_bytes,
    })
}

fn pattern(len: u64) -> Vec<u8> {
    (0..len).map(|i| (i % 251) as u8).collect()
}

fn bind(handle: &DeviceHandle, offset_bytes: u64, span_bytes: u64) -> Arg<'static> {
    Arg::Buffer {
        id: handle.id,
        offset_bytes,
        span_bytes,
    }
}

fn valid(runtime: &SpanningRuntime, handle: &DeviceHandle) -> Vec<Vec<(u64, u64)>> {
    runtime.machine.buffers.entries[&handle.id]
        .residency
        .valid
        .iter()
        .map(|set| set.ranges().to_vec())
        .collect()
}

fn calls(log: &Log) -> Vec<Call> {
    log.lock().expect("log").clone()
}

fn allocated(runtime: &SpanningRuntime) -> Vec<u64> {
    runtime
        .children
        .iter()
        .map(|child| child.stats().allocated_bytes)
        .collect()
}

const BUDGET: u64 = 1024;
/// 1.5 times one child's budget, as 384 four-byte rows.
const BIG: u64 = 1536;

#[test]
fn a_partial_slab_read_surfaces_a_pending_sibling_failure() {
    let (mut runtime, module, log) = open_slab_with_sync_failure(2, BUDGET, Some(1));
    let slab = runtime
        .alloc_laid_out(16, &rows_of(4, 1, 0))
        .expect("two-partition slab");
    runtime
        .write(slab.clone(), 0, &[0; 16])
        .expect("initialize");
    let sibling_module = runtime.child_module(module, 1).expect("sibling module");
    runtime.children[1]
        .launch(
            sibling_module,
            "noop",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .expect("pending sibling launch");

    let error = runtime
        .read(slab, 0, 4)
        .expect_err("reading child zero must observe the sibling's failure");
    assert_eq!(error.code, "E_INTERNAL");
    let calls = calls(&log);
    assert!(calls.contains(&Call::Sync { child: 0 }), "{calls:?}");
    assert!(calls.contains(&Call::Sync { child: 1 }), "{calls:?}");
    assert!(
        !calls.iter().any(|call| matches!(call, Call::Read { .. })),
        "do not return observed bytes after a sibling failure: {calls:?}"
    );
}

/// The first proof: a slab 1.5 times one child's budget allocates across two
/// children, each holding 0.75 of its budget; the same buffer as a replica is
/// refused naming the partition, the layout and the binding that forced it.
#[test]
fn a_slab_larger_than_one_budget_allocates_where_a_replica_is_refused() {
    let (mut runtime, _, _) = open_slab(2, BUDGET);
    let slab = runtime
        .alloc_laid_out(BIG, &rows_of(4, 1, 0))
        .expect("two shares of 768 fit two budgets of 1024");
    assert_eq!(allocated(&runtime), [768, 768]);

    let forced = Layout::Replica {
        forced_by: Some("gemv.weights".to_owned()),
    };
    let Err(refused) = runtime.alloc_laid_out(BIG, &forced) else {
        panic!("1536 B exceeds one 1024 B budget as a replica");
    };
    assert_eq!(refused.code, E_DEVICE_OUT_OF_MEMORY);
    assert!(refused.has_arg("partition", "0"), "{refused:?}");
    assert!(refused.has_arg("layout", "replica"), "{refused:?}");
    assert!(refused.has_arg("forced_by", "gemv.weights"), "{refused:?}");
    assert!(
        refused.has_arg("replica_rule", "full_replica_per_partition"),
        "{refused:?}"
    );
    assert!(refused.is_recoverable());

    // The default replica allocation is the same refusal.
    let Err(plain) = runtime.alloc(BIG) else {
        panic!("a plain alloc is a replica");
    };
    assert!(plain.has_arg("layout", "replica"), "{plain:?}");

    // The refusals left nothing behind: only the slab is live.
    assert_eq!(allocated(&runtime), [768, 768]);
    for child in &runtime.children {
        assert_eq!(child.stats().live_buffers, 1);
    }
    runtime.release(slab).expect("release");
    assert_eq!(allocated(&runtime), [0, 0]);
}

/// A slab whose share plus halo exceeds a partition's budget is refused at
/// that partition, naming the slab rule, and rolls back.
#[test]
fn a_slab_share_over_a_partition_budget_is_refused_naming_the_slab_rule() {
    let (mut runtime, _, _) = open_slab(2, BUDGET);
    // 513 rows: shares of 257 and 256 rows, 1028 B on partition 0.
    let Err(refused) = runtime.alloc_laid_out(2052, &rows_of(4, 1, 0)) else {
        panic!("a 1028 B share exceeds a 1024 B budget");
    };
    assert_eq!(refused.code, E_DEVICE_OUT_OF_MEMORY);
    assert!(refused.has_arg("partition", "0"), "{refused:?}");
    assert!(refused.has_arg("layout", "slab"), "{refused:?}");
    assert!(
        refused.has_arg("slab_rule", "share_plus_halo_per_partition"),
        "{refused:?}"
    );
    // The halo counts against the budget: 1536 B shares fit, but a halo that
    // pushes partition 0's extent past 1024 B does not.
    let Err(halo) = runtime.alloc_laid_out(BIG, &rows_of(4, 1, 400)) else {
        panic!("768 B share plus a 400 B halo exceeds 1024 B");
    };
    assert!(halo.has_arg("layout", "slab"), "{halo:?}");
    assert_eq!(allocated(&runtime), [0, 0]);
    // Both refusals were recoverable: a fitting slab still allocates.
    runtime
        .alloc_laid_out(BIG, &rows_of(4, 1, 0))
        .expect("the runtime is usable");
}

/// A whole write then a whole read returns the same bytes; each child's store
/// holds only its share; the host write is counted once and the read once.
#[test]
fn a_slab_round_trips_while_each_child_holds_only_its_share() {
    let (mut runtime, _, log) = open_slab(2, BUDGET);
    let slab = runtime
        .alloc_laid_out(BIG, &rows_of(4, 1, 0))
        .expect("slab");
    let data = pattern(BIG);
    runtime.write(slab.clone(), 0, &data).expect("scatter");
    assert_eq!(
        calls(&log),
        [
            Call::Write {
                child: 0,
                offset: 0,
                len: 768
            },
            Call::Write {
                child: 1,
                offset: 0,
                len: 768
            },
        ],
        "each owner is written its own share at its local offset"
    );
    assert_eq!(runtime.read(slab, 0, BIG).expect("gather"), data);
    assert_eq!(allocated(&runtime), [768, 768]);

    let stats = runtime.stats();
    assert_eq!(stats.host_to_device_bytes, BIG);
    assert_eq!(stats.device_to_host_bytes, BIG);
    let span = stats.span.expect("spanned");
    assert_eq!(span.host_scatters, 1);
    assert_eq!(span.host_gathers, 1);
    assert_eq!(span.replica_write_bytes, 0, "no halo, no extra copies");
    assert_eq!(
        span.moved_bytes, 0,
        "host scatter and gather are not transfers"
    );
    assert_eq!(span.syncs.len(), 1);
    assert_eq!(span.syncs[0].kind, SpanSyncKind::HostWaitAll);
    assert_eq!(span.syncs[0].count, 1);
    assert_eq!(span.syncs[0].bytes, 0);
}

/// A ranged read gathers bytes only from the children whose share meets the
/// range, but waits on every child to observe pending sibling failures.
#[test]
fn a_ranged_read_gathers_only_from_owners_and_waits_for_all_children() {
    let (mut runtime, _, log) = open_slab(2, BUDGET);
    let slab = runtime
        .alloc_laid_out(BIG, &rows_of(4, 1, 0))
        .expect("slab");
    let data = pattern(BIG);
    runtime.write(slab.clone(), 0, &data).expect("scatter");
    log.lock().expect("log").clear();

    assert_eq!(
        runtime.read(slab.clone(), 10, 10).expect("inside share 0"),
        data[10..20]
    );
    assert_eq!(
        calls(&log),
        [
            Call::Sync { child: 0 },
            Call::Sync { child: 1 },
            Call::Read {
                child: 0,
                offset: 10,
                len: 10
            }
        ]
    );
    log.lock().expect("log").clear();

    assert_eq!(
        runtime.read(slab.clone(), 800, 40).expect("inside share 1"),
        data[800..840]
    );
    assert_eq!(
        calls(&log),
        [
            Call::Sync { child: 0 },
            Call::Sync { child: 1 },
            Call::Read {
                child: 1,
                offset: 32,
                len: 40
            }
        ]
    );
    log.lock().expect("log").clear();

    assert_eq!(
        runtime
            .read(slab.clone(), 700, 100)
            .expect("across the cut"),
        data[700..800]
    );
    assert_eq!(
        calls(&log),
        [
            Call::Sync { child: 0 },
            Call::Sync { child: 1 },
            Call::Read {
                child: 0,
                offset: 700,
                len: 68
            },
            Call::Read {
                child: 1,
                offset: 0,
                len: 32
            },
        ]
    );
    let Err(past) = runtime.read(slab, 1500, 100) else {
        panic!("a read past the buffer is refused");
    };
    assert_eq!(past.code, "E_INVALID_ARGS");
}

/// A halo margin widens each allocation and each host write reaches the halo
/// copies; the validity of each partition is its extent; a read still takes
/// only owned bytes.
#[test]
fn a_halo_widens_the_extent_and_host_writes_reach_the_halo_copies() {
    let (mut runtime, _, log) = open_slab(2, BUDGET);
    let slab = runtime
        .alloc_laid_out(BIG, &rows_of(4, 1, 8))
        .expect("slab with a halo");
    assert_eq!(allocated(&runtime), [776, 776], "share 768 plus 8 B halo");
    assert_eq!(valid(&runtime, &slab), [[(0, 776)], [(760, 1536)]]);

    let data = pattern(BIG);
    runtime.write(slab.clone(), 0, &data).expect("scatter");
    assert_eq!(valid(&runtime, &slab), [[(0, 776)], [(760, 1536)]]);
    let span = runtime.stats().span.expect("spanned");
    assert_eq!(runtime.stats().host_to_device_bytes, BIG);
    assert_eq!(span.replica_write_bytes, 16, "two 8 B halo copies");

    log.lock().expect("log").clear();
    assert_eq!(
        runtime.read(slab.clone(), 764, 8).expect("read"),
        data[764..772]
    );
    assert_eq!(
        calls(&log),
        [
            Call::Sync { child: 0 },
            Call::Sync { child: 1 },
            Call::Read {
                child: 0,
                offset: 764,
                len: 4
            },
            Call::Read {
                child: 1,
                offset: 8,
                len: 4
            },
        ],
        "a read takes each owner's bytes, never a halo copy"
    );

    // A write wholly inside a halo reaches both holders of those bytes.
    log.lock().expect("log").clear();
    runtime.write(slab, 762, &[1, 2]).expect("write");
    assert_eq!(
        calls(&log),
        [
            Call::Write {
                child: 0,
                offset: 762,
                len: 2
            },
            Call::Write {
                child: 1,
                offset: 2,
                len: 2
            },
        ]
    );
}

/// The cut law: contiguous shares in alignment units, the first partitions one
/// unit longer, edges on multiples of the unit; a partition past the last unit
/// owns nothing and holds no allocation.
#[test]
fn the_cut_aligns_shares_to_units_and_leaves_extra_partitions_empty() {
    // 20 four-byte rows in units of 8 rows: three units (8, 8, 4 rows).
    let cut = |count: usize| {
        SpanningRuntime::place(80, &rows_of(4, 8, 0), count)
            .expect("place")
            .owned
    };
    assert_eq!(cut(1), [(0, 80)]);
    assert_eq!(cut(2), [(0, 64), (64, 80)]);
    assert_eq!(cut(3), [(0, 32), (32, 64), (64, 80)]);
    assert_eq!(cut(4), [(0, 32), (32, 64), (64, 80), (80, 80)]);

    let (mut runtime, _, _) = open_slab(4, BUDGET);
    let slab = runtime
        .alloc_laid_out(80, &rows_of(4, 8, 0))
        .expect("slab over four partitions");
    assert_eq!(allocated(&runtime), [32, 32, 16, 0]);
    assert!(runtime.machine.buffers.entries[&slab.id].handles.as_slice()[3].is_none());
    let data = pattern(80);
    runtime.write(slab.clone(), 0, &data).expect("scatter");
    assert_eq!(runtime.read(slab.clone(), 0, 80).expect("gather"), data);
    runtime.release(slab).expect("release");
    assert_eq!(allocated(&runtime), [0, 0, 0, 0]);

    for (len, spec) in [
        (80, rows_of(0, 1, 0)),
        (80, rows_of(4, 0, 0)),
        (81, rows_of(4, 1, 0)),
    ] {
        let Err(bad) = runtime.alloc_laid_out(len, &spec) else {
            panic!("a malformed slab is refused");
        };
        assert_eq!(bad.code, "E_INVALID_ARGS", "{bad:?}");
    }
}

/// Capacity: the sum and the smallest of the partition budgets, the live bytes
/// by layout, and each partition's peak; placement: one row per live buffer.
#[test]
fn stats_report_capacity_and_placement() {
    let (mut runtime, _, _) = open_slab(2, BUDGET);
    let slab = runtime
        .alloc_laid_out(BIG, &rows_of(4, 1, 8))
        .expect("slab");
    let replica = runtime
        .alloc_laid_out(
            100,
            &Layout::Replica {
                forced_by: Some("scan.carry".to_owned()),
            },
        )
        .expect("replica");

    let span = runtime.stats().span.expect("spanned");
    assert_eq!(
        span.capacity,
        Some(SpanCapacity {
            sum_budget: 2048,
            min_budget: 1024,
            replicated_bytes: 100,
            slab_bytes: BIG,
            peak_per_partition: vec![876, 876],
        })
    );
    assert_eq!(
        span.placement,
        [
            SpanPlacement {
                buffer: slab.id,
                bytes: BIG,
                layout: LayoutKind::Slab,
                axis: Some(0),
                align_rows: Some(1),
                shares: vec![768, 768],
                halo_bytes: 8,
                forced_by: None,
            },
            SpanPlacement {
                buffer: replica.id,
                bytes: 100,
                layout: LayoutKind::Replica,
                axis: None,
                align_rows: None,
                shares: vec![100, 100],
                halo_bytes: 0,
                forced_by: Some("scan.carry".to_owned()),
            },
        ]
    );

    runtime.release(slab).expect("release");
    let span = runtime.stats().span.expect("spanned");
    let capacity = span.capacity.expect("capacity");
    assert_eq!((capacity.slab_bytes, capacity.replicated_bytes), (0, 100));
    assert_eq!(capacity.peak_per_partition, [876, 876], "peaks persist");
    assert_eq!(span.placement.len(), 1);

    // Once teardown releases the final live buffer, stats fall back to peak
    // capacity and placement rather than zeroing them out.
    runtime.release(replica).expect("release replica");
    let after_teardown = runtime.stats().span.expect("spanned after teardown");
    let after_cap = after_teardown.capacity.expect("capacity after teardown");
    assert_eq!(
        (after_cap.slab_bytes, after_cap.replicated_bytes),
        (BIG, 100)
    );
    assert_eq!(after_cap.peak_per_partition, [876, 876]);
    assert_eq!(after_teardown.placement.len(), 2);
}

/// No launch form addresses a partition's share yet, so a launch binding a
/// slab is refused loudly, naming the buffer and the argument, before any
/// child runs: never a silent gather, never a wrong address.
#[test]
fn a_launch_that_binds_a_slab_is_refused_before_any_child_runs() {
    let (mut runtime, module, log) = open_slab(2, BUDGET);
    let slab = runtime
        .alloc_laid_out(BIG, &rows_of(4, 1, 0))
        .expect("slab");
    let args = [bind(&slab, 0, BIG)];
    let geometry = LaunchGeometry::new([1, 1, 1], [4, 1, 1]);
    for outcome in [
        runtime.launch(module, "noop", &args, geometry),
        runtime.launch_spanned(module, "noop", &args, geometry, &LaunchSpan::Replicate),
        runtime.launch_spanned(
            module,
            "noop",
            &args,
            geometry,
            &LaunchSpan::First {
                written: Vec::new(),
                local: vec![0],
                reason: SpanFallback::Recipe,
            },
        ),
    ] {
        let Err(refused) = outcome else {
            panic!("a launch cannot bind a slab");
        };
        assert_eq!(refused.code, E_DEVICE_UNSUPPORTED_NOT_YET);
        assert!(
            refused.has_arg("refusal", "slab_buffer_in_launch"),
            "{refused:?}"
        );
        assert!(
            refused.has_arg("buffer", &slab.id.to_string()),
            "{refused:?}"
        );
        assert!(refused.has_arg("argument", "0"), "{refused:?}");
    }
    assert!(
        calls(&log)
            .iter()
            .all(|call| !matches!(call, Call::Launch { .. })),
        "no child launched"
    );
}

/// A slab needs several partitions: one partition refuses it (typed, naming
/// the rule) and a replica is today's allocation unchanged.
#[test]
fn one_partition_refuses_a_slab_and_allocates_a_replica_as_before() {
    let (mut runtime, _, log) = open_slab(1, BUDGET);
    let Err(refused) = runtime.alloc_laid_out(64, &rows_of(4, 1, 0)) else {
        panic!("one partition has nothing to cut a slab over");
    };
    assert_eq!(refused.code, E_DEVICE_UNSUPPORTED_NOT_YET);
    assert!(
        refused.has_arg("refusal", "slab_needs_partitions"),
        "{refused:?}"
    );
    let replica = runtime
        .alloc_laid_out(64, &Layout::replica())
        .expect("replica");
    runtime
        .write(replica.clone(), 8, &[1, 2, 3])
        .expect("write");
    assert_eq!(runtime.read(replica, 8, 3).expect("read"), [1, 2, 3]);
    assert_eq!(
        calls(&log),
        [
            Call::Write {
                child: 0,
                offset: 8,
                len: 3
            },
            Call::Read {
                child: 0,
                offset: 8,
                len: 3
            },
        ]
    );
    assert!(
        runtime.stats().span.is_none(),
        "one partition is not spanned"
    );
}

fn replica_pair(len: u64) -> (SpanningRuntime, ModuleId, DeviceHandle, Log) {
    let (mut runtime, module, log) = open_slab(2, BUDGET);
    let buffer = runtime.alloc(len).expect("replica");
    (runtime, module, buffer, log)
}

const WHOLE_RANGE: [u8; 8] = [0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff];

/// The validity rules over replicas, for the existing span forms: an alloc
/// and a host write leave every partition valid; a split launch leaves each
/// partition valid over what it wrote and what the gather returned; a local
/// first write leaves the others without the binding until the next launch on
/// every partition fetches just the range it lacks, as a partial fetch.
#[test]
fn replica_validity_follows_the_write_and_transfer_rules() {
    let whole = |len: u64| vec![vec![(0, len)], vec![(0, len)]];
    let (mut runtime, module, buffer, _) = replica_pair(64);
    assert_eq!(valid(&runtime, &buffer), whole(64));

    // A split launch: each partition writes its lanes, the gather returns them.
    let range = WHOLE_RANGE;
    runtime
        .launch_spanned(
            module,
            "k",
            &[bind(&buffer, 0, 64), Arg::Bytes(&range)],
            LaunchGeometry::new([4, 1, 1], [4, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes: 16,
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
        .expect("split");
    assert_eq!(valid(&runtime, &buffer), whole(64));
    let span = runtime.stats().span.expect("spanned");
    let gather = span
        .syncs
        .iter()
        .find(|sync| sync.kind == SpanSyncKind::OwnWriteGather)
        .expect("own-write gather");
    assert_eq!(gather.bytes, 64, "32 B each way");
    let words = runtime.read(buffer.clone(), 0, 64).expect("read");
    assert_eq!(&words[60..64], 46u32.to_le_bytes(), "lane 15 wrote 3*15+1");

    // A local first write on the binding [16, 32): the other partition loses it.
    runtime
        .launch_spanned(
            module,
            "row4",
            &[bind(&buffer, 16, 16)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::First {
                written: Vec::new(),
                local: vec![0],
                reason: SpanFallback::Recipe,
            },
        )
        .expect("local first");
    assert_eq!(
        valid(&runtime, &buffer),
        [vec![(0, 64)], vec![(0, 16), (32, 64)]]
    );

    // A host write re-validates exactly its range on every partition.
    runtime.write(buffer.clone(), 16, &[9; 8]).expect("write");
    assert_eq!(
        valid(&runtime, &buffer),
        [vec![(0, 64)], vec![(0, 24), (32, 64)]]
    );

    // A launch on every partition fetches only the range the partition lacks
    // from the first partition: part of the read set, so a halo exchange.
    runtime
        .launch_spanned(
            module,
            "noop",
            &[bind(&buffer, 0, 64)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::Replicate,
        )
        .expect("replicate");
    assert_eq!(valid(&runtime, &buffer), whole(64));
    let span = runtime.stats().span.expect("spanned");
    let fetch = span
        .syncs
        .iter()
        .find(|sync| sync.kind == SpanSyncKind::HaloExchange)
        .expect("halo exchange");
    assert_eq!(fetch.bytes, 8, "[24, 32) only");
    assert!(
        span.syncs
            .iter()
            .all(|sync| sync.kind != SpanSyncKind::StaleCoherence)
    );
}

/// A first-partition launch with a declared write range broadcasts exactly it:
/// the writer holds it first, the broadcast returns it to the others.
#[test]
fn a_first_launch_broadcast_revalidates_the_declared_range() {
    let (mut runtime, module, buffer, _) = replica_pair(64);
    runtime
        .launch_spanned(
            module,
            "row4",
            &[bind(&buffer, 16, 16)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::First {
                written: vec![BindingWriteRange {
                    argument: 0,
                    offset_bytes: 4,
                    len_bytes: 4,
                }],
                local: Vec::new(),
                reason: SpanFallback::Recipe,
            },
        )
        .expect("first");
    assert_eq!(valid(&runtime, &buffer), [vec![(0, 64)], vec![(0, 64)]]);
    let span = runtime.stats().span.expect("spanned");
    let broadcast = span
        .syncs
        .iter()
        .find(|sync| sync.kind == SpanSyncKind::FirstBroadcast)
        .expect("first broadcast");
    assert_eq!(broadcast.bytes, 4);
}

/// Step 1 regression: a split lane launch with a reflected slab-origin binding
/// writes only each partition's owned slab rows, moves zero bytes in
/// `OwnWriteGather`, and host `read` gathers exact logical rows at 2, 4, and 8
/// partitions.
#[test]
fn lane_split_launch_writes_only_owned_slab_rows() {
    for partitions in [2u64, 4u64, 8u64] {
        let (mut runtime, module, _log) = open_slab(partitions, BUDGET);
        let lanes = 16u64;
        let len_bytes = lanes * 4;
        let slab = runtime
            .alloc_laid_out(len_bytes, &rows_of(4, 1, 0))
            .expect("slab output");
        let range = WHOLE_RANGE;
        let origin = [0u8; 16];
        runtime
            .launch_spanned(
                module,
                "k",
                &[
                    bind(&slab, 0, len_bytes),
                    Arg::Bytes(&range),
                    Arg::Bytes(&origin),
                ],
                LaunchGeometry::new([4, 1, 1], [4, 1, 1]),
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
                    min_nonzero_u32: Vec::new(),
                    fault_records: Vec::new(),
                    slab_bindings: vec![SlabBinding {
                        argument: 0,
                        origin_argument: crate::runtime::InlineWord {
                            argument: 2,
                            offset_bytes: 0,
                        },
                        element_bytes: 4,
                        local_stride: 0,
                        read_window: None,
                    }],
                },
            )
            .expect("slab split launch");
        let span = runtime.stats().span.expect("spanned");
        assert!(
            span.syncs
                .iter()
                .all(|sync| sync.kind != SpanSyncKind::OwnWriteGather),
            "slab output must not trigger OwnWriteGather: {:?}",
            span.syncs
        );
        let cut = lanes / partitions;
        for row in [cut - 1, cut] {
            let bytes = runtime.read(slab.clone(), row * 4, 4).expect("seam row");
            assert_eq!(
                u32::from_le_bytes(bytes.try_into().unwrap()),
                3 * row as u32 + 1
            );
        }
        let bytes = runtime.read(slab, 0, len_bytes).expect("gather read");
        let values: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let expected: Vec<u32> = (0..lanes as u32).map(|l| 3 * l + 1).collect();
        assert_eq!(values, expected, "partitions={partitions}");
    }
}

/// A binding that carries a nonzero local row stride reaches every partition's
/// `[origin, stride]` inline argument with that stride word intact.
#[test]
fn a_slab_binding_passes_its_nonzero_local_stride_to_each_partition() {
    let (mut runtime, module, _log) = open_slab(2, BUDGET);
    let lanes = 16u64;
    let len_bytes = lanes * 4;
    let slab = runtime
        .alloc_laid_out(len_bytes, &rows_of(4, 1, 0))
        .expect("slab output");
    let range = WHOLE_RANGE;
    let origin = [0u8; 16];
    runtime
        .launch_spanned(
            module,
            "stride",
            &[
                bind(&slab, 0, len_bytes),
                Arg::Bytes(&range),
                Arg::Bytes(&origin),
            ],
            LaunchGeometry::new([4, 1, 1], [4, 1, 1]),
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
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: vec![SlabBinding {
                    argument: 0,
                    origin_argument: crate::runtime::InlineWord {
                        argument: 2,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 7,
                    read_window: None,
                }],
            },
        )
        .expect("slab split launch");
    let bytes = runtime.read(slab, 0, len_bytes).expect("gather read");
    let values: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // Each partition writes its own local word 0; two partitions of 16 lanes
    // split into 8-lane shares whose global word origins are 0 and 8.
    let mut expected = vec![0u32; lanes as usize];
    expected[0] = 7;
    expected[8] = 7;
    assert_eq!(values, expected);
}

/// Repeated ping-pong writes invalidate only neighboring halo copies.
#[test]
fn slab_clamp_ping_pong_exchanges_only_stale_boundaries() {
    for partitions in [3, 4] {
        let (mut runtime, module, _) = open_slab(partitions, BUDGET);
        let lanes = 32u64;
        let len = lanes * 4;
        let a = runtime.alloc_laid_out(len, &rows_of(4, 1, 4)).unwrap();
        let b = runtime.alloc_laid_out(len, &rows_of(4, 1, 4)).unwrap();
        let mut expected: Vec<u32> = (1..=lanes as u32).collect();
        runtime
            .write(
                a.clone(),
                0,
                &expected
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let range = WHOLE_RANGE;
        let origin = [0u8; 16];
        let span = LaunchSpan::Split {
            lane_range_arg: crate::runtime::InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
            lanes,
            own_writes: vec![UnitWrite {
                argument: 1,
                base_bytes: 0,
                bytes_per_unit: 4,
                extent: UnitExtent::Whole,
            }],
            min_nonzero_u32: Vec::new(),
            fault_records: Vec::new(),
            slab_bindings: vec![
                SlabBinding {
                    argument: 0,
                    origin_argument: crate::runtime::InlineWord {
                        argument: 3,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: Some(SlabReadWindow::LocalHalo {
                        bytes_per_unit: 4,
                        before_bytes: 4,
                        after_bytes: 4,
                        align_units: 1,
                    }),
                },
                SlabBinding {
                    argument: 1,
                    origin_argument: crate::runtime::InlineWord {
                        argument: 4,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: None,
                },
            ],
        };
        for step in 0..5 {
            let (src, dst) = if step % 2 == 0 { (&a, &b) } else { (&b, &a) };
            let previous = expected.clone();
            expected = (0..lanes as usize)
                .map(|i| {
                    previous[i]
                        + previous[i.saturating_sub(1)]
                        + previous[(i + 1).min(lanes as usize - 1)]
                })
                .collect();
            runtime
                .launch_spanned(
                    module,
                    "halo_clamp",
                    &[
                        bind(src, 0, len),
                        bind(dst, 0, len),
                        Arg::Bytes(&range),
                        Arg::Bytes(&origin),
                        Arg::Bytes(&origin),
                    ],
                    LaunchGeometry::new([8, 1, 1], [4, 1, 1]),
                    &span,
                )
                .unwrap();
            let actual: Vec<u32> = runtime
                .read(dst.clone(), 0, len)
                .unwrap()
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(actual, expected, "step {step}");
        }
        let stats = runtime.stats().span.unwrap();
        let exchanged: u64 = stats
            .syncs
            .iter()
            .filter(|s| s.kind == SpanSyncKind::HaloExchange)
            .map(|s| s.bytes)
            .sum();
        assert_eq!(
            exchanged,
            4 * (partitions - 1) * 2 * 4,
            "four steps, both sides of each one-word seam"
        );
        assert!(
            stats
                .syncs
                .iter()
                .all(|s| s.kind != SpanSyncKind::OwnWriteGather)
        );
    }
}

/// Unproven wrap reads keep whole replicas coherent across ping-pong launches.
#[test]
fn replica_wrap_ping_pong_keeps_global_boundaries_current() {
    let (mut runtime, module, _) = open_slab(4, BUDGET);
    let lanes = 32u64;
    let len = lanes * 4;
    let a = runtime.alloc(len).unwrap();
    let b = runtime.alloc(len).unwrap();
    let mut expected: Vec<u32> = (1..=lanes as u32).collect();
    runtime
        .write(
            a.clone(),
            0,
            &expected
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let range = WHOLE_RANGE;
    let origin = [0u8; 16];
    let span = LaunchSpan::Split {
        lane_range_arg: crate::runtime::InlineWord {
            argument: 2,
            offset_bytes: 0,
        },
        lanes,
        own_writes: vec![UnitWrite {
            argument: 1,
            base_bytes: 0,
            bytes_per_unit: 4,
            extent: UnitExtent::Whole,
        }],
        min_nonzero_u32: Vec::new(),
        fault_records: Vec::new(),
        slab_bindings: Vec::new(),
    };
    for step in 0..5 {
        let (src, dst) = if step % 2 == 0 { (&a, &b) } else { (&b, &a) };
        let previous = expected.clone();
        expected = (0..lanes as usize)
            .map(|i| previous[i] + previous[(i + lanes as usize - 1) % lanes as usize])
            .collect();
        runtime
            .launch_spanned(
                module,
                "replica_wrap",
                &[
                    bind(src, 0, len),
                    bind(dst, 0, len),
                    Arg::Bytes(&range),
                    Arg::Bytes(&origin),
                    Arg::Bytes(&origin),
                ],
                LaunchGeometry::new([8, 1, 1], [4, 1, 1]),
                &span,
            )
            .unwrap();
        let actual: Vec<u32> = runtime
            .read(dst.clone(), 0, len)
            .unwrap()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(actual, expected, "step {step}");
    }
    assert!(
        runtime
            .stats()
            .span
            .unwrap()
            .syncs
            .iter()
            .any(|s| s.kind == SpanSyncKind::OwnWriteGather && s.bytes > 0)
    );
}

/// Valid local and halo reads move zero bytes; after a slab write invalidates
/// a neighbor's halo copy, the next halo read exchanges only the stale halo
/// bytes via `HaloExchange`.
#[test]
fn slab_local_and_halo_reads_move_no_data_when_valid_and_exchange_only_stale_halo() {
    let (mut runtime, module, _log) = open_slab(2, BUDGET);
    let lanes = 16u64;
    let len_bytes = lanes * 4;
    // 4-byte halo on each side lets partition 1 read lane 7 (index 7 = 28..32).
    let src = runtime
        .alloc_laid_out(len_bytes, &rows_of(4, 1, 4))
        .expect("src slab with halo");
    let dst = runtime
        .alloc_laid_out(len_bytes, &rows_of(4, 1, 0))
        .expect("dst slab");
    let initial: Vec<u8> = (1u32..=16).flat_map(u32::to_le_bytes).collect();
    runtime.write(src.clone(), 0, &initial).expect("scatter");

    let range = WHOLE_RANGE;
    let origin0 = [0u8; 16];
    let origin1 = [0u8; 16];
    let halo_span = LaunchSpan::Split {
        lane_range_arg: crate::runtime::InlineWord {
            argument: 2,
            offset_bytes: 0,
        },
        lanes,
        own_writes: vec![UnitWrite {
            argument: 1,
            base_bytes: 0,
            bytes_per_unit: 4,
            extent: UnitExtent::Whole,
        }],
        min_nonzero_u32: Vec::new(),
        fault_records: Vec::new(),
        slab_bindings: vec![
            SlabBinding {
                argument: 0,
                origin_argument: crate::runtime::InlineWord {
                    argument: 3,
                    offset_bytes: 0,
                },
                element_bytes: 4,
                local_stride: 0,
                read_window: Some(SlabReadWindow::LocalHalo {
                    bytes_per_unit: 4,
                    before_bytes: 4,
                    after_bytes: 0,
                    align_units: 1,
                }),
            },
            SlabBinding {
                argument: 1,
                origin_argument: crate::runtime::InlineWord {
                    argument: 4,
                    offset_bytes: 0,
                },
                element_bytes: 4,
                local_stride: 0,
                read_window: None,
            },
        ],
    };
    // First launch: host scatter already populated valid halos -> zero sync bytes.
    runtime
        .launch_spanned(
            module,
            "halo_copy",
            &[
                bind(&src, 0, len_bytes),
                bind(&dst, 0, len_bytes),
                Arg::Bytes(&range),
                Arg::Bytes(&origin0),
                Arg::Bytes(&origin1),
            ],
            LaunchGeometry::new([4, 1, 1], [4, 1, 1]),
            &halo_span,
        )
        .expect("valid halo launch");
    let span_after_first = runtime.stats().span.expect("spanned");
    assert!(
        span_after_first.syncs.iter().all(|s| s.bytes == 0
            && s.kind != SpanSyncKind::HaloExchange
            && s.kind != SpanSyncKind::SlabGather
            && s.kind != SpanSyncKind::OwnWriteGather),
        "valid local+halo read must move zero data: {:?}",
        span_after_first.syncs
    );
    let out1: Vec<u32> = runtime
        .read(dst.clone(), 0, len_bytes)
        .expect("read dst")
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let expected1: Vec<u32> = (1u32..=16).map(|v| v + (v - 1)).collect();
    assert_eq!(out1, expected1);

    // Overwrite `src` with a slab launch (`k` writes `3*l + 1`), invalidating
    // partition 1's halo copy of lane 7 ([28, 32)).
    runtime
        .launch_spanned(
            module,
            "k",
            &[
                bind(&src, 0, len_bytes),
                Arg::Bytes(&range),
                Arg::Bytes(&origin0),
            ],
            LaunchGeometry::new([4, 1, 1], [4, 1, 1]),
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
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: vec![SlabBinding {
                    argument: 0,
                    origin_argument: crate::runtime::InlineWord {
                        argument: 2,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: None,
                }],
            },
        )
        .expect("overwrite src");

    // Second halo_copy: partition 1's halo [28, 32) is stale -> HaloExchange of 4 bytes only.
    runtime
        .launch_spanned(
            module,
            "halo_copy",
            &[
                bind(&src, 0, len_bytes),
                bind(&dst, 0, len_bytes),
                Arg::Bytes(&range),
                Arg::Bytes(&origin0),
                Arg::Bytes(&origin1),
            ],
            LaunchGeometry::new([4, 1, 1], [4, 1, 1]),
            &halo_span,
        )
        .expect("stale halo launch");
    let span_after_second = runtime.stats().span.expect("spanned");
    let halo_sync = span_after_second
        .syncs
        .iter()
        .find(|s| s.kind == SpanSyncKind::HaloExchange)
        .expect("expected HaloExchange for stale halo");
    assert_eq!(halo_sync.bytes, 4, "only the 4-byte boundary halo moves");
    let out2: Vec<u32> = runtime
        .read(dst, 0, len_bytes)
        .expect("read dst 2")
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let expected2: Vec<u32> = (0..lanes as u32)
        .map(|l| (3 * l + 1) + if l > 0 { 3 * (l - 1) + 1 } else { 0 })
        .collect();
    assert_eq!(out2, expected2);
}

/// A workgroup split's read-only slab window is the buffer's own read bytes:
/// each unit reads `rows per workgroup × row bytes` of the weight, so a
/// split over a slab weight moves zero weight bytes when every partition's
/// rows are current, and a window borrowed from the output's unit bytes
/// (the round-one bug) sits below a later partition's extent and is refused
/// by name before any child launches.
#[test]
fn a_workgroup_split_reads_a_slab_weight_by_its_own_row_bytes() {
    let (mut runtime, module, log) = open_slab(2, BUDGET);
    // A [8, 4] f32 weight: 16-byte rows, one 4-byte output row each. Two
    // rows per workgroup: a unit reads 32 weight bytes and writes 8 output
    // bytes. Four workgroups over two partitions: partition 1 owns weight
    // rows 4..8, bytes [64, 128).
    let weight = runtime
        .alloc_laid_out(8 * 16, &rows_of(16, 1, 0))
        .expect("weight slab");
    let output = runtime
        .alloc_laid_out(8 * 4, &rows_of(4, 1, 0))
        .expect("output slab");
    runtime
        .write(weight.clone(), 0, &pattern(8 * 16))
        .expect("scatter weight");
    let range = WHOLE_RANGE;
    let weight_origin = [0u8; 16];
    let output_origin = [0u8; 16];
    let span_for = |weight_bytes_per_unit: u64| LaunchSpan::SplitWorkgroups {
        range_arg: crate::runtime::InlineWord {
            argument: 2,
            offset_bytes: 0,
        },
        workgroups_per_unit: 1,
        own_writes: vec![UnitWrite {
            argument: 1,
            base_bytes: 0,
            bytes_per_unit: 8,
            extent: UnitExtent::Clipped(32),
        }],
        min_nonzero_u32: Vec::new(),
        slab_bindings: vec![
            SlabBinding {
                argument: 0,
                origin_argument: crate::runtime::InlineWord {
                    argument: 3,
                    offset_bytes: 0,
                },
                element_bytes: 4,
                local_stride: 0,
                read_window: Some(SlabReadWindow::LocalHalo {
                    bytes_per_unit: weight_bytes_per_unit,
                    before_bytes: 0,
                    after_bytes: 0,
                    align_units: 1,
                }),
            },
            SlabBinding {
                argument: 1,
                origin_argument: crate::runtime::InlineWord {
                    argument: 4,
                    offset_bytes: 0,
                },
                element_bytes: 4,
                local_stride: 0,
                read_window: None,
            },
        ],
    };
    let launch = |runtime: &mut SpanningRuntime,
                  workgroups: u32,
                  span: &LaunchSpan|
     -> Result<LaunchId, HostError> {
        runtime.launch_spanned(
            module,
            "noop",
            &[
                bind(&weight, 0, 8 * 16),
                bind(&output, 0, 8 * 4),
                Arg::Bytes(&range),
                Arg::Bytes(&weight_origin),
                Arg::Bytes(&output_origin),
            ],
            LaunchGeometry::new([workgroups, 1, 1], [4, 1, 1]),
            span,
        )
    };

    // The weight's own row bytes: each partition's window is exactly its
    // owned rows, which the host scatter already made current, so the split
    // moves zero weight bytes and leaves the validity ranges alone.
    launch(&mut runtime, 4, &span_for(32)).expect("split over a slab weight");
    let stats = runtime.stats().span.expect("spanned stats");
    assert_eq!(stats.moved_bytes, 0, "every partition's rows are current");
    assert!(
        stats.syncs.iter().all(|sync| sync.bytes == 0
            && !matches!(
                sync.kind,
                SpanSyncKind::HaloExchange
                    | SpanSyncKind::SlabGather
                    | SpanSyncKind::OwnWriteGather
                    | SpanSyncKind::StaleCoherence
            )),
        "a split over a slab weight moves no weight bytes: {:?}",
        stats.syncs
    );
    assert_eq!(
        valid(&runtime, &weight),
        [vec![(0, 64)], vec![(64, 128)]],
        "each partition holds its own rows"
    );

    // The output's unit bytes (the round-one bug): partition 1's window
    // [16, 32) sits below its extent [64, 128), refused by name before any
    // child launches.
    log.lock().expect("log").clear();
    let wrong = launch(&mut runtime, 4, &span_for(8))
        .expect_err("the output's unit bytes under-covers the weight rows");
    assert!(
        wrong.has_arg("refusal", "slab_read_outside_extent"),
        "{wrong:?}"
    );
    assert!(
        !calls(&log)
            .iter()
            .any(|call| matches!(call, Call::Launch { .. })),
        "a refused window never launches a child"
    );
}

/// Whole-buffer inference for read-only slabs still rejects partial views
/// before any partition launches.
#[test]
fn a_spanned_reader_refuses_a_partial_slab_view_without_an_origin() {
    let (mut runtime, module, log) = open_slab(2, BUDGET);
    let lanes = 16u64;
    let len_bytes = lanes * 4;
    let source = runtime
        .alloc_laid_out(len_bytes, &rows_of(4, 1, 0))
        .expect("source slab");
    let err = runtime
        .launch_spanned(
            module,
            "noop",
            &[bind(&source, 0, len_bytes / 2), Arg::Bytes(&WHOLE_RANGE)],
            LaunchGeometry::new([4, 1, 1], [4, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes,
                own_writes: Vec::new(),
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect_err("partial slab view is not a whole-buffer reader");
    assert!(
        err.has_arg("refusal", "slab_partial_view_in_launch"),
        "{err:?}"
    );
    assert!(
        !calls(&log)
            .iter()
            .any(|call| matches!(call, Call::Launch { .. })),
        "malformed read is rejected before child launch"
    );
}

/// A read-only slab has no origin parameter in KIR. Before splitting the
/// reader, the spanning runtime gathers the producer's owned ranges into a
/// whole-buffer temporary on each participating partition.
#[test]
fn a_spanned_reader_gathers_a_produced_slab_without_an_origin_binding() {
    let (mut runtime, module, _log) = open_slab(2, BUDGET);
    let lanes = 16u64;
    let len_bytes = lanes * 4;
    let source = runtime
        .alloc_laid_out(len_bytes, &rows_of(4, 1, 0))
        .expect("producer slab");
    let output = runtime
        .alloc_laid_out(len_bytes, &rows_of(4, 1, 0))
        .expect("reader output slab");
    let range = WHOLE_RANGE;
    let origin = [0u8; 16];
    let producer_span = LaunchSpan::Split {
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
        min_nonzero_u32: Vec::new(),
        fault_records: Vec::new(),
        slab_bindings: vec![SlabBinding {
            argument: 0,
            origin_argument: crate::runtime::InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
            element_bytes: 4,
            local_stride: 0,
            read_window: None,
        }],
    };
    runtime
        .launch_spanned(
            module,
            "k",
            &[
                bind(&source, 0, len_bytes),
                Arg::Bytes(&range),
                Arg::Bytes(&origin),
            ],
            LaunchGeometry::new([4, 1, 1], [4, 1, 1]),
            &producer_span,
        )
        .expect("produce slab");

    // The source is deliberately absent from slab_bindings: the KIR reader
    // accesses it globally and has no Param::SlabOrigin to patch.
    let reader_span = LaunchSpan::Split {
        lane_range_arg: crate::runtime::InlineWord {
            argument: 2,
            offset_bytes: 0,
        },
        lanes,
        own_writes: vec![UnitWrite {
            argument: 1,
            base_bytes: 0,
            bytes_per_unit: 4,
            extent: UnitExtent::Whole,
        }],
        min_nonzero_u32: Vec::new(),
        fault_records: Vec::new(),
        slab_bindings: vec![SlabBinding {
            argument: 1,
            origin_argument: crate::runtime::InlineWord {
                argument: 3,
                offset_bytes: 0,
            },
            element_bytes: 4,
            local_stride: 0,
            read_window: None,
        }],
    };
    runtime
        .launch_spanned(
            module,
            "copy",
            &[
                bind(&source, 0, len_bytes),
                bind(&output, 0, len_bytes),
                Arg::Bytes(&range),
                Arg::Bytes(&origin),
            ],
            LaunchGeometry::new([4, 1, 1], [4, 1, 1]),
            &reader_span,
        )
        .expect("read gathered slab");
    let actual: Vec<u32> = runtime
        .read(output, 0, len_bytes)
        .expect("read output")
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect();
    assert_eq!(
        actual,
        (0..lanes as u32)
            .map(|lane| 3 * lane + 1)
            .collect::<Vec<_>>()
    );
    let span = runtime.stats().span.expect("spanned stats");
    assert!(
        span.syncs
            .iter()
            .any(|sync| sync.kind == SpanSyncKind::SlabGather && sync.bytes == len_bytes),
        "whole source buffer should be gathered before the reader: {:?}",
        span.syncs
    );
}

/// Explicit slab-origin metadata still requires a proven read window; the
/// untyped or unproven case remains pinned below.
#[test]
fn slab_out_of_extent_read_is_a_named_slab_gather() {
    let (mut runtime, module, _log) = open_slab(2, BUDGET);
    let lanes = 16u64;
    let len_bytes = lanes * 4;
    let src = runtime
        .alloc_laid_out(len_bytes, &rows_of(4, 1, 0))
        .expect("src slab");
    let dst = runtime
        .alloc_laid_out(len_bytes, &rows_of(4, 1, 0))
        .expect("dst slab");
    let initial: Vec<u8> = (100u32..116).flat_map(u32::to_le_bytes).collect();
    runtime.write(src.clone(), 0, &initial).expect("scatter");

    let range = WHOLE_RANGE;
    let origin0 = [0u8; 16];
    let origin1 = [0u8; 16];
    runtime
        .launch_spanned(
            module,
            "gather_first",
            &[
                bind(&src, 0, len_bytes),
                bind(&dst, 0, len_bytes),
                Arg::Bytes(&range),
                Arg::Bytes(&origin0),
                Arg::Bytes(&origin1),
            ],
            LaunchGeometry::new([4, 1, 1], [4, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 2,
                    offset_bytes: 0,
                },
                lanes,
                own_writes: vec![UnitWrite {
                    argument: 1,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: vec![
                    SlabBinding {
                        argument: 0,
                        origin_argument: crate::runtime::InlineWord {
                            argument: 3,
                            offset_bytes: 0,
                        },
                        element_bytes: 4,
                        local_stride: 0,
                        read_window: Some(SlabReadWindow::ExplicitGather {
                            offset_bytes: 0,
                            len_bytes,
                        }),
                    },
                    SlabBinding {
                        argument: 1,
                        origin_argument: crate::runtime::InlineWord {
                            argument: 4,
                            offset_bytes: 0,
                        },
                        element_bytes: 4,
                        local_stride: 0,
                        read_window: None,
                    },
                ],
            },
        )
        .expect("explicit gather launch");
    let span = runtime.stats().span.expect("spanned");
    assert!(
        span.syncs
            .iter()
            .any(|s| s.kind == SpanSyncKind::SlabGather && s.count > 0),
        "expected named SlabGather sync: {:?}",
        span.syncs
    );
    let out: Vec<u32> = runtime
        .read(dst, 0, len_bytes)
        .expect("read dst")
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let expected: Vec<u32> = (0..lanes as u32).map(|l| 100 + l).collect();
    assert_eq!(out, expected);
}

/// Malformed origin arguments, reads outside local extent, unproven reads, and
/// writes outside owned ranges all fail closed before any child launches.
#[test]
fn slab_split_refusals_fail_closed_before_any_child_launches() {
    let (mut runtime, module, log) = open_slab(2, BUDGET);
    let lanes = 16u64;
    let len_bytes = lanes * 4;
    let slab = runtime
        .alloc_laid_out(len_bytes, &rows_of(4, 1, 0))
        .expect("slab");
    let range = WHOLE_RANGE;
    let short_origin = [0u8; 4];
    let origin = [0u8; 16];
    let geom = LaunchGeometry::new([4, 1, 1], [4, 1, 1]);

    // 1. Malformed origin (4 bytes instead of 8).
    let err = runtime
        .launch_spanned(
            module,
            "k",
            &[
                bind(&slab, 0, len_bytes),
                Arg::Bytes(&range),
                Arg::Bytes(&short_origin),
            ],
            geom,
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
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: vec![SlabBinding {
                    argument: 0,
                    origin_argument: crate::runtime::InlineWord {
                        argument: 2,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: None,
                }],
            },
        )
        .expect_err("short origin must refuse");
    assert!(
        err.has_arg("refusal", "slab_origin_arg_malformed"),
        "{err:?}"
    );

    // 2. Unproven read (not written and read_window = None).
    let err = runtime
        .launch_spanned(
            module,
            "noop",
            &[
                bind(&slab, 0, len_bytes),
                Arg::Bytes(&range),
                Arg::Bytes(&origin),
            ],
            geom,
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes,
                own_writes: Vec::new(),
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: vec![SlabBinding {
                    argument: 0,
                    origin_argument: crate::runtime::InlineWord {
                        argument: 2,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: None,
                }],
            },
        )
        .expect_err("unproven read must refuse");
    assert!(err.has_arg("refusal", "slab_read_unproven"), "{err:?}");

    // 3. Halo read outside extent (slab has halo_bytes = 0, read asks before_bytes = 4).
    let err = runtime
        .launch_spanned(
            module,
            "noop",
            &[
                bind(&slab, 0, len_bytes),
                Arg::Bytes(&range),
                Arg::Bytes(&origin),
            ],
            geom,
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes,
                own_writes: Vec::new(),
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: vec![SlabBinding {
                    argument: 0,
                    origin_argument: crate::runtime::InlineWord {
                        argument: 2,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: Some(SlabReadWindow::LocalHalo {
                        bytes_per_unit: 4,
                        before_bytes: 4,
                        after_bytes: 0,
                        align_units: 1,
                    }),
                }],
            },
        )
        .expect_err("read outside extent must refuse");
    assert!(
        err.has_arg("refusal", "slab_read_outside_extent"),
        "{err:?}"
    );

    // 4. Write outside owned range (Mirrored reverses ownership across partitions).
    let err = runtime
        .launch_spanned(
            module,
            "k",
            &[
                bind(&slab, 0, len_bytes),
                Arg::Bytes(&range),
                Arg::Bytes(&origin),
            ],
            geom,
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
                    extent: UnitExtent::Mirrored(len_bytes),
                }],
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: vec![SlabBinding {
                    argument: 0,
                    origin_argument: crate::runtime::InlineWord {
                        argument: 2,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: None,
                }],
            },
        )
        .expect_err("write outside owned must refuse");
    assert!(
        err.has_arg("refusal", "slab_write_outside_owned"),
        "{err:?}"
    );

    assert!(
        calls(&log)
            .iter()
            .all(|call| !matches!(call, Call::Launch { .. })),
        "no child may launch on any refusal"
    );
}

#[test]
fn inline_words_in_one_argument_are_patched_per_child_without_clobbering_each_other() {
    let (mut runtime, module, log) = open_slab(2, BUDGET);
    let lanes = 16u64;
    let len_bytes = lanes * 4;
    let first = runtime
        .alloc_laid_out(len_bytes, &rows_of(4, 1, 0))
        .expect("first slab");
    let second = runtime
        .alloc_laid_out(len_bytes, &rows_of(4, 1, 0))
        .expect("second slab");
    let inline = [0u8; 40];
    runtime
        .launch_spanned(
            module,
            "combined",
            &[
                bind(&first, 0, len_bytes),
                bind(&second, 0, len_bytes),
                Arg::Bytes(&inline),
            ],
            LaunchGeometry::new([4, 1, 1], [4, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 2,
                    offset_bytes: 0,
                },
                lanes,
                own_writes: vec![
                    UnitWrite {
                        argument: 0,
                        base_bytes: 0,
                        bytes_per_unit: 4,
                        extent: UnitExtent::Whole,
                    },
                    UnitWrite {
                        argument: 1,
                        base_bytes: 0,
                        bytes_per_unit: 4,
                        extent: UnitExtent::Whole,
                    },
                ],
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: vec![
                    SlabBinding {
                        argument: 0,
                        origin_argument: crate::runtime::InlineWord {
                            argument: 2,
                            offset_bytes: 8,
                        },
                        element_bytes: 4,
                        local_stride: 0,
                        read_window: None,
                    },
                    SlabBinding {
                        argument: 1,
                        origin_argument: crate::runtime::InlineWord {
                            argument: 2,
                            offset_bytes: 24,
                        },
                        element_bytes: 4,
                        local_stride: 0,
                        read_window: None,
                    },
                ],
            },
        )
        .expect("split two inline origins in one byte argument");

    let patched: Vec<_> = calls(&log)
        .into_iter()
        .filter_map(|call| match call {
            Call::PatchedInline { child, bytes } => Some((child, bytes)),
            _ => None,
        })
        .collect();
    let block = |first: u32, end: u32, origin: u64| {
        [
            first.to_le_bytes().as_slice(),
            &end.to_le_bytes(),
            &slab_origin_bytes(origin, 0),
            &slab_origin_bytes(origin, 0),
        ]
        .concat()
    };
    assert_eq!(patched, [(0, block(0, 8, 0)), (1, block(8, 16, 8))]);
}

#[test]
fn overlapping_inline_origin_words_refuse_with_the_malformed_identity() {
    let (mut runtime, module, log) = open_slab(2, BUDGET);
    let len_bytes = 16 * 4;
    let first = runtime
        .alloc_laid_out(len_bytes, &rows_of(4, 1, 0))
        .expect("first slab");
    let second = runtime
        .alloc_laid_out(len_bytes, &rows_of(4, 1, 0))
        .expect("second slab");
    let inline = [0u8; 40];
    let err = runtime
        .launch_spanned(
            module,
            "combined",
            &[
                bind(&first, 0, len_bytes),
                bind(&second, 0, len_bytes),
                Arg::Bytes(&inline),
            ],
            LaunchGeometry::new([4, 1, 1], [4, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: crate::runtime::InlineWord {
                    argument: 2,
                    offset_bytes: 0,
                },
                lanes: 16,
                own_writes: vec![
                    UnitWrite {
                        argument: 0,
                        base_bytes: 0,
                        bytes_per_unit: 4,
                        extent: UnitExtent::Whole,
                    },
                    UnitWrite {
                        argument: 1,
                        base_bytes: 0,
                        bytes_per_unit: 4,
                        extent: UnitExtent::Whole,
                    },
                ],
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: vec![
                    SlabBinding {
                        argument: 0,
                        origin_argument: crate::runtime::InlineWord {
                            argument: 2,
                            offset_bytes: 8,
                        },
                        element_bytes: 4,
                        local_stride: 0,
                        read_window: None,
                    },
                    SlabBinding {
                        argument: 1,
                        origin_argument: crate::runtime::InlineWord {
                            argument: 2,
                            offset_bytes: 16,
                        },
                        element_bytes: 4,
                        local_stride: 0,
                        read_window: None,
                    },
                ],
            },
        )
        .expect_err("overlapping origins must refuse");
    assert!(
        err.has_arg("refusal", "slab_origin_arg_malformed"),
        "{err:?}"
    );
    assert!(
        calls(&log)
            .iter()
            .all(|call| !matches!(call, Call::Launch { .. } | Call::PatchedInline { .. })),
        "no child may launch after an overlapping origin refusal"
    );
}

fn assert_malformed_inline_origin_refuses(inline_len: usize, origin_offset: usize) {
    let (mut runtime, module, log) = open_slab(2, BUDGET);
    let lanes = 16u64;
    let len_bytes = lanes * 4;
    let slab = runtime
        .alloc_laid_out(len_bytes, &rows_of(4, 1, 0))
        .expect("slab");
    let inline = vec![0u8; inline_len];
    let err = runtime
        .launch_spanned(
            module,
            "k",
            &[bind(&slab, 0, len_bytes), Arg::Bytes(&inline)],
            LaunchGeometry::new([4, 1, 1], [4, 1, 1]),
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
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: vec![SlabBinding {
                    argument: 0,
                    origin_argument: crate::runtime::InlineWord {
                        argument: 1,
                        offset_bytes: origin_offset,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: None,
                }],
            },
        )
        .expect_err("malformed inline origin must refuse");
    assert!(
        err.has_arg("refusal", "slab_origin_arg_malformed"),
        "{err:?}"
    );
    assert!(
        calls(&log)
            .iter()
            .all(|call| !matches!(call, Call::Launch { .. } | Call::PatchedInline { .. })),
        "no child may launch after a malformed origin refusal"
    );
}

#[test]
fn a_misaligned_origin_word_refuses_with_the_malformed_identity() {
    assert_malformed_inline_origin_refuses(24, 12);
}

#[test]
fn an_origin_word_on_the_window_word_refuses_with_the_malformed_identity() {
    assert_malformed_inline_origin_refuses(24, 0);
}

#[test]
fn an_origin_word_past_the_end_of_its_argument_refuses_with_the_malformed_identity() {
    assert_malformed_inline_origin_refuses(16, 16);
}

/// A GEMV split over workgroups over slab origins: the weight is read from
/// each partition's own share (no weight bytes move across partitions), the
/// output is written slab-owned, and the min-nonzero fault record still
/// combines. A share that does not cover exactly the owned rows is refused by
/// name.
#[test]
fn a_workgroup_split_over_a_slab_weight_reads_its_own_share_and_refuses_a_misaligned_one() {
    let (mut runtime, module, log) = open_slab(2, BUDGET);
    let rows = 8u64;
    let row_bytes = 4u64;
    let len_bytes = rows * row_bytes;
    let weight = runtime
        .alloc_laid_out(len_bytes, &rows_of(row_bytes, 1, 0))
        .expect("weight slab");
    let out = runtime
        .alloc_laid_out(len_bytes, &rows_of(row_bytes, 1, 0))
        .expect("output slab");
    let weight_data = pattern(len_bytes);
    runtime
        .write(weight.clone(), 0, &weight_data)
        .expect("scatter weight");
    log.lock().expect("log").clear();

    // One workgroup per output row; each partition owns four whole rows.
    let range = WHOLE_RANGE;
    let zero_origin = [0u8; 16];
    let fault = runtime.alloc(4).expect("fault word");
    runtime
        .launch_spanned(
            module,
            "gemv",
            &[
                bind(&weight, 0, len_bytes),
                bind(&out, 0, len_bytes),
                Arg::Bytes(&range),
                Arg::Bytes(&zero_origin),
                Arg::Bytes(&zero_origin),
                bind(&fault, 0, 4),
            ],
            LaunchGeometry::new([rows as u32, 1, 1], [1, 1, 1]),
            &LaunchSpan::SplitWorkgroups {
                range_arg: crate::runtime::InlineWord {
                    argument: 2,
                    offset_bytes: 0,
                },
                workgroups_per_unit: 1,
                own_writes: vec![UnitWrite {
                    argument: 1,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: vec![5],
                slab_bindings: vec![
                    SlabBinding {
                        argument: 0,
                        origin_argument: crate::runtime::InlineWord {
                            argument: 3,
                            offset_bytes: 0,
                        },
                        element_bytes: 4,
                        local_stride: 0,
                        read_window: Some(SlabReadWindow::LocalHalo {
                            bytes_per_unit: 4,
                            before_bytes: 0,
                            after_bytes: 0,
                            align_units: 1,
                        }),
                    },
                    SlabBinding {
                        argument: 1,
                        origin_argument: crate::runtime::InlineWord {
                            argument: 4,
                            offset_bytes: 0,
                        },
                        element_bytes: 4,
                        local_stride: 0,
                        read_window: None,
                    },
                ],
            },
        )
        .expect("split gemv over slab origins");

    let span = runtime.stats().span.expect("spanned stats");
    assert_eq!(
        span.syncs
            .iter()
            .filter(|sync| sync.kind != SpanSyncKind::HostWaitAll)
            .count(),
        0,
        "no weight bytes move: every read stays in its partition's extent: {:?}",
        span.syncs
    );
    assert_eq!(span.moved_bytes, 0);
    assert_eq!(span.replica_write_bytes, 0);
    assert_eq!(
        allocated(&runtime),
        [36, 36],
        "each child holds its 16-byte weight share, its 16-byte output share, and the 4-byte fault word"
    );

    // The host read of the whole output gathers both owners' shares.
    let words: Vec<u32> = runtime
        .read(out, 0, len_bytes)
        .expect("gather output")
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect();
    let expected: Vec<u32> = weight_data
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]).wrapping_add(1))
        .collect();
    assert_eq!(words, expected);
    let reads: Vec<Call> = calls(&log)
        .into_iter()
        .filter(|call| matches!(call, Call::Read { .. }))
        .collect();
    assert_eq!(
        reads,
        [
            Call::Read {
                child: 0,
                offset: 0,
                len: 16
            },
            Call::Read {
                child: 1,
                offset: 0,
                len: 16
            },
        ],
        "the gather reads each owner's local share only"
    );
    // No faulting lane wrote a fault word: the combine keeps zero.
    assert_eq!(runtime.read(fault, 0, 4).expect("combined fault"), [0; 4]);
    // The whole read is one named gather: exactly one host gather covers it,
    // served by the per-owner share reads asserted above (the SlabGather sync
    // kind is a launch-time gather of a slab into a replica, not a host read).
    let span = runtime.stats().span.expect("spanned stats");
    assert_eq!(
        span.host_gathers, 1,
        "exactly one named host gather covers the whole output read: {span:?}"
    );

    // A share that does not cover the partition's owned rows is refused by
    // name: one workgroup claiming one row while the slab owns four rows per
    // partition leaves the owned rows half-written, so the launch is refused.
    let (mut runtime, module, _log) = open_slab(2, BUDGET);
    let weight = runtime
        .alloc_laid_out(len_bytes, &rows_of(row_bytes, 1, 0))
        .expect("weight slab");
    let out = runtime
        .alloc_laid_out(len_bytes, &rows_of(row_bytes, 1, 0))
        .expect("output slab");
    let error = runtime
        .launch_spanned(
            module,
            "gemv",
            &[
                bind(&weight, 0, len_bytes),
                bind(&out, 0, len_bytes),
                Arg::Bytes(&range),
                Arg::Bytes(&zero_origin),
                Arg::Bytes(&zero_origin),
            ],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::SplitWorkgroups {
                range_arg: crate::runtime::InlineWord {
                    argument: 2,
                    offset_bytes: 0,
                },
                workgroups_per_unit: 1,
                own_writes: vec![UnitWrite {
                    argument: 1,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                slab_bindings: vec![SlabBinding {
                    argument: 1,
                    origin_argument: crate::runtime::InlineWord {
                        argument: 4,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: None,
                }],
            },
        )
        .expect_err("a misaligned workgroup share is refused");
    assert_eq!(error.code, E_DEVICE_UNSUPPORTED_NOT_YET);
    assert_eq!(
        error.arg("refusal").as_deref(),
        Some("workgroup_share_rows_mismatch"),
        "{error:?}"
    );
}

/// The min-nonzero fault combine over a workgroup split: one designated row
/// per partition writes its row-plus-one fault word through the partition's
/// own fault record, and the lowest nonzero word wins the combine.
#[test]
fn a_faulting_row_per_partition_combines_to_the_lowest_nonzero_word() {
    let (mut runtime, module, _log) = open_slab(2, BUDGET);
    let rows = 8u64;
    let row_bytes = 4u64;
    let len_bytes = rows * row_bytes;
    let weight = runtime
        .alloc_laid_out(len_bytes, &rows_of(row_bytes, 1, 0))
        .expect("weight slab");
    let out = runtime
        .alloc_laid_out(len_bytes, &rows_of(row_bytes, 1, 0))
        .expect("output slab");
    runtime
        .write(weight.clone(), 0, &pattern(len_bytes))
        .expect("scatter weight");
    let range = WHOLE_RANGE;
    let zero_origin = [0u8; 16];
    let fault = runtime.alloc(4).expect("fault word");
    let fault_marker = [1u8, 0, 0, 0];
    runtime
        .launch_spanned(
            module,
            "gemv",
            &[
                bind(&weight, 0, len_bytes),
                bind(&out, 0, len_bytes),
                Arg::Bytes(&range),
                Arg::Bytes(&zero_origin),
                Arg::Bytes(&zero_origin),
                bind(&fault, 0, 4),
                Arg::Bytes(&fault_marker),
            ],
            LaunchGeometry::new([rows as u32, 1, 1], [1, 1, 1]),
            &LaunchSpan::SplitWorkgroups {
                range_arg: crate::runtime::InlineWord {
                    argument: 2,
                    offset_bytes: 0,
                },
                workgroups_per_unit: 1,
                own_writes: vec![UnitWrite {
                    argument: 1,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: vec![5],
                slab_bindings: vec![
                    SlabBinding {
                        argument: 0,
                        origin_argument: crate::runtime::InlineWord {
                            argument: 3,
                            offset_bytes: 0,
                        },
                        element_bytes: 4,
                        local_stride: 0,
                        read_window: Some(SlabReadWindow::LocalHalo {
                            bytes_per_unit: 4,
                            before_bytes: 0,
                            after_bytes: 0,
                            align_units: 1,
                        }),
                    },
                    SlabBinding {
                        argument: 1,
                        origin_argument: crate::runtime::InlineWord {
                            argument: 4,
                            offset_bytes: 0,
                        },
                        element_bytes: 4,
                        local_stride: 0,
                        read_window: None,
                    },
                ],
            },
        )
        .expect("faulting split gemv over slab origins");
    // Partition 0 owns rows 0..4 and faults on row 2 with 3; partition 1 owns
    // rows 4..8 and faults on row 6 with 7. The lowest nonzero word wins.
    assert_eq!(
        runtime.read(fault, 0, 4).expect("combined fault"),
        3u32.to_le_bytes()
    );
}

/// The widest-extent arithmetic a placement verdict reads is the one the runtime allocates
/// by: the aligned share of whole alignment units plus a halo on both edges, clamped to the
/// buffer. Alignment units wider than one row and interior partitions, whose share holds a
/// halo on each side, are covered because a plan that undercounts them leaves a later
/// binding a replica past the budget.
#[test]
fn the_widest_slab_extent_matches_the_placement() {
    for (len_bytes, spec, partitions) in [
        (
            8192u64,
            SlabSpec {
                row_bytes: 8,
                align_rows: 1,
                halo_bytes: 16,
            },
            2usize,
        ),
        (
            8184,
            SlabSpec {
                row_bytes: 8,
                align_rows: 1,
                halo_bytes: 16,
            },
            3,
        ),
        (
            1024,
            SlabSpec {
                row_bytes: 4,
                align_rows: 4,
                halo_bytes: 8,
            },
            3,
        ),
        (
            4096,
            SlabSpec {
                row_bytes: 4,
                align_rows: 8,
                halo_bytes: 32,
            },
            4,
        ),
        (
            96,
            SlabSpec {
                row_bytes: 4,
                align_rows: 3,
                halo_bytes: 8,
            },
            5,
        ),
    ] {
        let placement =
            SpanningRuntime::place(len_bytes, &Layout::Slab(spec), partitions).expect("places");
        let widest = placement
            .extent
            .iter()
            .map(|&(lo, hi)| hi - lo)
            .max()
            .unwrap_or(0);
        assert_eq!(
            slab_widest_extent_bytes(spec, len_bytes, partitions as u64),
            widest,
            "{len_bytes} B, {spec:?}, {partitions} partitions"
        );
    }
}

#[test]
fn explicit_gather_rejects_overflow_and_out_of_bounds_before_launch() {
    let (mut runtime, module, log) = open_slab(2, BUDGET);
    let len = 64;
    let slab = runtime.alloc_laid_out(len, &rows_of(4, 1, 0)).unwrap();
    runtime.write(slab.clone(), 0, &[7; 64]).unwrap();
    let range = WHOLE_RANGE;
    let origin = [0_u8; 16];
    let args = [bind(&slab, 0, len), Arg::Bytes(&range), Arg::Bytes(&origin)];
    for (offset_bytes, len_bytes) in [(u64::MAX, 2), (63, 2)] {
        let split = LaunchSpan::Split {
            lane_range_arg: InlineWord {
                argument: 1,
                offset_bytes: 0,
            },
            lanes: 16,
            own_writes: vec![],
            min_nonzero_u32: vec![],
            fault_records: vec![],
            slab_bindings: vec![SlabBinding {
                argument: 0,
                origin_argument: InlineWord {
                    argument: 2,
                    offset_bytes: 0,
                },
                element_bytes: 4,
                local_stride: 0,
                read_window: Some(SlabReadWindow::ExplicitGather {
                    offset_bytes,
                    len_bytes,
                }),
            }],
        };
        let error = runtime
            .launch_spanned(
                module,
                "noop",
                &args,
                LaunchGeometry::new([4, 1, 1], [4, 1, 1]),
                &split,
            )
            .unwrap_err();
        assert_eq!(error.code, crate::error::E_INVALID_ARGS);
    }
    assert!(
        calls(&log)
            .iter()
            .all(|call| !matches!(call, Call::Launch { .. }))
    );
}

#[test]
fn explicit_gather_whole_buffer_and_out_of_bounds_at_each_partition_count() {
    for partitions in [2, 4, 8] {
        let (mut runtime, module, log) = open_slab(partitions, BUDGET);
        let len = 64;
        let slab = runtime.alloc_laid_out(len, &rows_of(4, 1, 0)).unwrap();
        runtime.write(slab.clone(), 0, &[7; 64]).unwrap();
        let range = WHOLE_RANGE;
        let origin = [0_u8; 16];
        let args = [bind(&slab, 0, len), Arg::Bytes(&range), Arg::Bytes(&origin)];
        let span = |len_bytes| LaunchSpan::Split {
            lane_range_arg: InlineWord {
                argument: 1,
                offset_bytes: 0,
            },
            lanes: 16,
            own_writes: vec![],
            min_nonzero_u32: vec![],
            fault_records: vec![],
            slab_bindings: vec![SlabBinding {
                argument: 0,
                origin_argument: InlineWord {
                    argument: 2,
                    offset_bytes: 0,
                },
                element_bytes: 4,
                local_stride: 0,
                read_window: Some(SlabReadWindow::ExplicitGather {
                    offset_bytes: 0,
                    len_bytes,
                }),
            }],
        };
        let geometry = LaunchGeometry::new([4, 1, 1], [4, 1, 1]);
        let replica = runtime.alloc(len).expect("fitting replica");
        runtime.write(replica.clone(), 0, &[7; 64]).unwrap();
        let replica_args = [
            bind(&replica, 0, len),
            Arg::Bytes(&range),
            Arg::Bytes(&origin),
        ];
        runtime
            .launch_spanned(
                module,
                "noop",
                &replica_args,
                geometry,
                &span(8_589_934_592),
            )
            .expect("a replica needs no slab gather for the conservative bound");
        runtime
            .launch_spanned(module, "noop", &args, geometry, &span(len))
            .expect("whole-buffer gather is valid");
        let before = calls(&log)
            .iter()
            .filter(|call| matches!(call, Call::Launch { .. }))
            .count();
        for bad_len in [len + 1, 8_589_934_592] {
            let error = runtime
                .launch_spanned(module, "noop", &args, geometry, &span(bad_len))
                .expect_err("unproven oversized gather must not be truncated");
            assert_eq!(error.code, crate::error::E_INVALID_ARGS);
        }
        assert_eq!(
            calls(&log)
                .iter()
                .filter(|call| matches!(call, Call::Launch { .. }))
                .count(),
            before
        );
    }
}

#[test]
fn later_child_allocation_refusal_rolls_back_earlier_children() {
    let (mut runtime, _, _) = open_slab(3, BUDGET);
    let occupied = runtime.children[1]
        .alloc(BUDGET)
        .expect("fill second child");
    let error = runtime.alloc(16).expect_err("second child refuses");
    assert_eq!(error.code, E_DEVICE_OUT_OF_MEMORY);
    assert!(error.has_arg("partition", "1"), "{error:?}");
    assert_eq!(allocated(&runtime), [0, BUDGET, 0]);
    assert!(runtime.machine.buffers.entries.is_empty());
    runtime.children[1].release(occupied).expect("free child");
    let buffer = runtime.alloc(16).expect("retry succeeds");
    assert_eq!(allocated(&runtime), [16, 16, 16]);
    runtime.release(buffer).expect("release");
    assert_eq!(allocated(&runtime), [0, 0, 0]);
}

#[test]
fn asymmetric_budgets_compare_replica_owned_and_shared_allocations() {
    const SMALL: u64 = 64;
    let layout = rows_of(4, 8, 0);
    let data = pattern(BIG);
    // The same logical working set: one immutable input and two small buffers.
    let (mut replica, _, _) = open_slab_budgets(&[2000, 1500], None);
    for _ in 0..2 {
        replica.alloc(SMALL).unwrap();
    }
    let err = replica.alloc_laid_out(BIG, &Layout::replica()).unwrap_err();
    assert_eq!(err.code, E_DEVICE_OUT_OF_MEMORY);
    assert!(err.has_arg("partition", "1"), "{err:?}");
    assert_eq!(allocated(&replica), [128, 128]);

    let (mut owned, _, _) = open_slab_budgets(&[2000, 1500], None);
    for _ in 0..2 {
        owned.alloc(SMALL).unwrap();
    }
    let input = owned.alloc_laid_out(BIG, &layout).unwrap();
    owned.write(input.clone(), 0, &data).unwrap();
    assert_eq!(owned.read(input, 0, BIG).unwrap(), data);
    assert_eq!(allocated(&owned), [896, 896]);
    let stats = owned.stats();
    assert_eq!(stats.peak_allocated_bytes, 1792);
    let cap = stats.span.unwrap().capacity.unwrap();
    assert_eq!((cap.sum_budget, cap.min_budget), (3500, 1500));
    assert_eq!((cap.slab_bytes, cap.replicated_bytes), (BIG, 128));
    assert_eq!(cap.peak_per_partition, [896, 896]);
    let bad = owned.alloc_laid_out(BIG - 1, &layout).unwrap_err();
    assert!(bad.has_arg("refusal", "slab_len_not_whole_rows"), "{bad:?}");
    assert_eq!(allocated(&owned), [896, 896]);

    // Shared mode has one allocation owner and therefore one physical copy,
    // even though it exposes two virtual partition budgets.
    let log = Arc::new(Mutex::new(Vec::new()));
    let child = SlabToy {
        log,
        index: 0,
        partition: None,
        budget_bytes: 0,
        allocated_bytes: 0,
        peak_bytes: 0,
        buffers: BTreeMap::new(),
        next: 0,
        fail_sync: false,
    };
    let mut shared = SpanningRuntime::shared(Box::new(child));
    shared.discover().unwrap();
    let parts: Vec<_> = [2000, 1500]
        .into_iter()
        .enumerate()
        .map(|(i, budget)| {
            VirtualDevice::implicit_local(
                VirtualDevicePartitionId::new(i as u64 + 1),
                DeviceClass::Cpu,
                DeviceBinding::Physical(PhysicalDeviceId::cpu("shared")),
                capabilities(),
                MemoryBudget::new(budget),
                SafePhysicalLimit::new(3500),
            )
            .unwrap()
        })
        .collect();
    shared.open_partitions(&parts).unwrap();
    for _ in 0..2 {
        shared.alloc(SMALL).unwrap();
    }
    let input = shared.alloc_laid_out(BIG, &layout).unwrap();
    shared.write(input.clone(), 0, &data).unwrap();
    assert_eq!(shared.read(input, 0, BIG).unwrap(), data);
    let stats = shared.stats();
    assert_eq!(stats.allocated_bytes, BIG + 128);
    assert_eq!(stats.peak_allocated_bytes, BIG + 128);
    assert!(
        stats.span.unwrap().capacity.is_none(),
        "shared owner reports its physical peak directly"
    );
}

/// Compare observed toy launches on a single replica and a split slab.
#[test]
fn span_slab_producer_two_read_patterns() {
    fn run(count: u64) -> (Vec<u8>, Vec<u8>) {
        let (mut runtime, module, log) = open_slab(count, BUDGET);
        let layout = if count == 1 {
            Layout::replica()
        } else {
            rows_of(4, 1, 0)
        };
        let source = runtime.alloc_laid_out(64, &layout).unwrap();
        let output = runtime.alloc_laid_out(64, &layout).unwrap();
        let unrelated = runtime.alloc(16).unwrap();
        runtime.write(unrelated.clone(), 0, &[7; 16]).unwrap();
        let origin = [0u8; 16];
        let word = |argument| crate::runtime::InlineWord {
            argument,
            offset_bytes: 0,
        };
        let binding = |argument, origin_argument, read_window| SlabBinding {
            argument,
            origin_argument: word(origin_argument),
            element_bytes: 4,
            local_stride: 0,
            read_window,
        };
        let producer = LaunchSpan::Split {
            lane_range_arg: word(1),
            lanes: 16,
            own_writes: vec![UnitWrite {
                argument: 0,
                base_bytes: 0,
                bytes_per_unit: 4,
                extent: UnitExtent::Whole,
            }],
            min_nonzero_u32: vec![],
            fault_records: vec![],
            slab_bindings: vec![binding(0, 2, None)],
        };
        let geometry = LaunchGeometry::new([4, 1, 1], [4, 1, 1]);
        let producer_before = runtime.stats();
        log.lock().unwrap().clear();
        runtime
            .launch_spanned(
                module,
                "k",
                &[
                    bind(&source, 0, 64),
                    Arg::Bytes(&WHOLE_RANGE),
                    Arg::Bytes(&origin),
                ],
                geometry,
                &producer,
            )
            .unwrap();
        let producer_after = runtime.stats();
        assert_eq!(
            producer_before.host_to_device_bytes,
            producer_after.host_to_device_bytes
        );
        assert_eq!(
            producer_before.device_to_host_bytes,
            producer_after.device_to_host_bytes
        );
        assert!(
            calls(&log)
                .iter()
                .all(|c| !matches!(c, Call::Read { .. } | Call::Write { .. }))
        );
        if let (Some(a), Some(b)) = (&producer_before.span, &producer_after.span) {
            assert_eq!(b.moved_bytes - a.moved_bytes, 0);
            assert_eq!(b.peer_bytes - a.peer_bytes, 0);
            assert_eq!(b.host_staged_bytes - a.host_staged_bytes, 0);
            assert_eq!(b.replica_write_bytes - a.replica_write_bytes, 0);
        }
        if count == 1 {
            assert_eq!(runtime.children.len(), 1);
            let expected: Vec<u8> = (0u32..16).flat_map(|i| (3 * i + 1).to_le_bytes()).collect();
            assert_eq!(
                runtime.children[0].read(source.clone(), 0, 64).unwrap(),
                expected
            );
        } else {
            assert_eq!(
                runtime.machine.buffers.entries[&source.id].owned,
                [(0, 32), (32, 64)]
            );
        }
        let reader = |local: bool| LaunchSpan::Split {
            lane_range_arg: word(2),
            lanes: 16,
            own_writes: vec![UnitWrite {
                argument: 1,
                base_bytes: 0,
                bytes_per_unit: 4,
                extent: UnitExtent::Whole,
            }],
            min_nonzero_u32: vec![],
            fault_records: vec![],
            slab_bindings: if local {
                vec![
                    binding(1, 3, None),
                    binding(
                        0,
                        4,
                        Some(SlabReadWindow::LocalHalo {
                            bytes_per_unit: 4,
                            before_bytes: 0,
                            after_bytes: 0,
                            align_units: 1,
                        }),
                    ),
                ]
            } else {
                vec![binding(1, 3, None)]
            },
        };
        let launch = |runtime: &mut SpanningRuntime, local: bool| {
            runtime
                .launch_spanned(
                    module,
                    if local { "copy_local" } else { "copy" },
                    &[
                        bind(&source, 0, 64),
                        bind(&output, 0, 64),
                        Arg::Bytes(&WHOLE_RANGE),
                        Arg::Bytes(&origin),
                        Arg::Bytes(&origin),
                    ],
                    geometry,
                    &reader(local),
                )
                .unwrap();
        };
        if count == 2 {
            assert_eq!(valid(&runtime, &source), [vec![(0, 32)], vec![(32, 64)]]);
            let stats = runtime.stats().span.unwrap();
            let placement = stats
                .placement
                .iter()
                .find(|p| p.buffer == source.id)
                .unwrap();
            assert_eq!(placement.shares, [32, 32]);
        } else {
            assert_eq!(allocated(&runtime), [144]);
            assert!(runtime.stats().span.is_none());
        }
        let produced = runtime.stats();
        launch(&mut runtime, true);
        let first = runtime.stats();
        assert_eq!(produced.host_to_device_bytes, first.host_to_device_bytes);
        assert_eq!(produced.device_to_host_bytes, first.device_to_host_bytes);
        if let (Some(a), Some(b)) = (&produced.span, &first.span) {
            assert_eq!(a.moved_bytes, b.moved_bytes);
            assert_eq!(a.replica_write_bytes, b.replica_write_bytes);
        }
        let before = runtime.stats();
        log.lock().unwrap().clear();
        launch(&mut runtime, true);
        let after = runtime.stats();
        assert_eq!(before.host_to_device_bytes, after.host_to_device_bytes);
        assert_eq!(before.device_to_host_bytes, after.device_to_host_bytes);
        assert!(
            calls(&log)
                .iter()
                .all(|c| !matches!(c, Call::Read { .. } | Call::Write { .. }))
        );
        if let (Some(a), Some(b)) = (&before.span, &after.span) {
            assert_eq!(a.moved_bytes, b.moved_bytes);
            assert_eq!(a.replica_write_bytes, b.replica_write_bytes);
        }
        let local = runtime.read(output.clone(), 0, 64).unwrap();
        let gather_before = runtime.stats();
        log.lock().unwrap().clear();
        launch(&mut runtime, false);
        let gather_after = runtime.stats();
        assert_eq!(
            gather_before.host_to_device_bytes,
            gather_after.host_to_device_bytes
        );
        assert_eq!(
            gather_before.device_to_host_bytes,
            gather_after.device_to_host_bytes
        );
        if let (Some(a), Some(b)) = (&gather_before.span, &gather_after.span) {
            assert_eq!(b.moved_bytes - a.moved_bytes, 64);
            assert_eq!(b.host_staged_bytes - a.host_staged_bytes, 64);
            assert_eq!(b.peer_bytes - a.peer_bytes, 0);
            assert_eq!(b.replica_write_bytes - a.replica_write_bytes, 0);
            assert!(!b.syncs.iter().any(|s| s.kind == SpanSyncKind::Relayout));
        } else {
            assert!(
                calls(&log)
                    .iter()
                    .all(|c| !matches!(c, Call::Read { .. } | Call::Write { .. }))
            );
        }
        let whole = runtime.read(output.clone(), 0, 64).unwrap();
        let repeat_before = runtime.stats();
        launch(&mut runtime, false);
        let repeat_after = runtime.stats();
        assert_eq!(
            repeat_before.host_to_device_bytes,
            repeat_after.host_to_device_bytes
        );
        assert_eq!(
            repeat_before.device_to_host_bytes,
            repeat_after.device_to_host_bytes
        );
        if let (Some(a), Some(b)) = (&repeat_before.span, &repeat_after.span) {
            assert_eq!(b.host_staged_bytes - a.host_staged_bytes, 64);
            assert_eq!(b.peer_bytes - a.peer_bytes, 0);
            assert_eq!(b.replica_write_bytes - a.replica_write_bytes, 0);
        }
        assert_eq!(runtime.read(output.clone(), 0, 64).unwrap(), whole);
        runtime.release(source).unwrap();
        runtime.release(output).unwrap();
        assert_eq!(allocated(&runtime), vec![16; count as usize]);
        assert_eq!(runtime.read(unrelated.clone(), 0, 16).unwrap(), [7; 16]);
        runtime.release(unrelated).unwrap();
        (local, whole)
    }
    let baseline = run(1);
    let split = run(2);
    let expected: Vec<u8> = (0u32..16).flat_map(|i| (3 * i + 1).to_le_bytes()).collect();
    assert_eq!(baseline, (expected.clone(), expected.clone()));
    assert_eq!(split, baseline);
}
