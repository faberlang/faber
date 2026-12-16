use super::*;
use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::error::{E_DEVICE_OUT_OF_MEMORY, E_INVALID_ARGS};
use radix_device_core::partition::MemoryBudget;
use radix_device_core::policy::BudgetRequest;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use std::num::NonZeroU32;

const CUDA: DeviceClass = DeviceClass::Backend(DeviceBackend::Cuda);

fn device(ordinal: u32, uuid: &str, total_bytes: u64) -> CudaDeviceInfo {
    CudaDeviceInfo {
        ordinal,
        name: "NVIDIA GeForce RTX 5070".into(),
        uuid: uuid.into(),
        total_bytes,
        compute_capability: (12, 0),
        sm_count: 48,
        max_threads_per_block: 1024,
        shared_memory_min_bytes: 49_152,
        shared_memory_max_bytes: 101_376,
        warp_size: 32,
        integrated: false,
        driver_version: 13_030,
        degraded: None,
    }
}

/// Every child driver enumerates the same machine, as the real driver does.
fn spanning_over(devices: Vec<CudaDeviceInfo>, across_devices: bool) -> DeviceRegistry {
    let runtime = spanning(
        move || FakeCudaDriver::with_devices(devices.clone()),
        across_devices,
    )
    .expect("first child");
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(runtime));
    registry
}

fn open(
    registry: &mut DeviceRegistry,
    partitions: u32,
) -> Result<radix_device_core::registry::OpenedDevice, radix_device_core::HostError> {
    registry.open_partitioned(
        DeviceSelection::Class(CUDA),
        BudgetRequest::Derived,
        None,
        NonZeroU32::new(partitions).expect("nonzero"),
    )
}

fn two_devices() -> Vec<CudaDeviceInfo> {
    vec![
        device(0, "uuid-0", 10_000_000),
        device(1, "uuid-1", 20_000_000),
    ]
}

/// Two partitions on two fake devices: partition 0 binds ordinal 0 and
/// partition 1 ordinal 1, each with its own device's budget. The budgets are
/// enforced per child: a buffer one device's budget refuses is refused for the
/// whole logical allocation, and one both hold round-trips.
#[test]
fn two_partitions_bind_two_devices_with_each_devices_budget() {
    let mut registry = spanning_over(two_devices(), true);
    let Ok(mut opened) = open(&mut registry, 2) else {
        panic!("two partitions on two devices must admit");
    };
    let partitions: Vec<_> = opened.partitions().collect();
    let ordinals: Vec<u32> = partitions
        .iter()
        .map(|partition| {
            let identity = partition.bound_device().expect("physical binding");
            opened
                .snapshot
                .devices()
                .values()
                .find(|entry| &entry.identity == identity)
                .expect("a discovered device")
                .ordinal
                .get()
        })
        .collect();
    assert_eq!(ordinals, [0, 1]);
    assert_eq!(partitions[0].budget(), MemoryBudget::new(9_000_000));
    assert_eq!(partitions[1].budget(), MemoryBudget::new(18_000_000));

    let Err(refused) = opened.runtime.alloc(10_000_000) else {
        panic!("10 MB is over partition 0's 9 MB budget");
    };
    assert_eq!(refused.code, E_DEVICE_OUT_OF_MEMORY);
    assert!(refused.has_arg("partition", "0"), "{refused:?}");
    assert!(
        refused.has_arg("replica_rule", "full_replica_per_partition"),
        "{refused:?}"
    );
    // The logical capacity is the sum; a replica is bounded by the smaller
    // device's budget.
    assert_eq!(opened.budget_bytes(), 27_000_000);
    assert_eq!(opened.min_budget_bytes(), 9_000_000);
    // A buffer only the larger device could hold is refused at the smaller
    // partition too, and the refusal left no replica behind.
    let live = opened.runtime.stats().live_buffers;
    assert_eq!(opened.runtime.stats().live_buffers, live);
    let buffer = opened.runtime.alloc(8_000_000).expect("fits both budgets");
    opened
        .runtime
        .write(buffer.clone(), 0, &[1, 2, 3, 4])
        .expect("write");
    assert_eq!(
        opened.runtime.read(buffer, 0, 4).expect("read"),
        [1, 2, 3, 4]
    );
    assert_eq!(
        opened.runtime.stats().span.expect("span stats").partitions,
        2
    );
}

/// Owned slabs on two fake devices: a buffer 1.5 times the
/// smaller device's budget is held as a slab with a share on each device, and
/// the same buffer as a replica is refused at partition 0, naming the layout
/// and the binding that forced it. The logical capacity is the sum.
#[test]
fn a_slab_larger_than_one_device_spans_two_fake_devices_where_a_replica_is_refused() {
    use radix_device_core::runtime::{Layout, LayoutKind, SlabSpec};

    let mut registry = spanning_over(two_devices(), true);
    let Ok(mut opened) = open(&mut registry, 2) else {
        panic!("two partitions on two devices must admit");
    };
    // 1.5 times partition 0's 9 MB budget.
    let len = 13_500_000;
    let slab = Layout::Slab(SlabSpec {
        row_bytes: 4,
        align_rows: 1,
        halo_bytes: 0,
    });
    let buffer = opened
        .runtime
        .alloc_laid_out(len, &slab)
        .expect("two 6.75 MB shares fit 9 MB and 18 MB");

    let replica = Layout::Replica {
        forced_by: Some("weights".to_owned()),
    };
    let Err(refused) = opened.runtime.alloc_laid_out(len, &replica) else {
        panic!("13.5 MB as a replica exceeds partition 0's 9 MB");
    };
    assert_eq!(refused.code, E_DEVICE_OUT_OF_MEMORY);
    assert!(refused.has_arg("partition", "0"), "{refused:?}");
    assert!(refused.has_arg("layout", "replica"), "{refused:?}");
    assert!(refused.has_arg("forced_by", "weights"), "{refused:?}");

    let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
    opened
        .runtime
        .write(buffer.clone(), 0, &data)
        .expect("scatter");
    assert_eq!(
        opened
            .runtime
            .read(buffer.clone(), 6_700_000, 100)
            .expect("across the cut"),
        data[6_700_000..6_700_100]
    );
    assert_eq!(opened.runtime.read(buffer, 0, len).expect("gather"), data);

    let stats = opened.runtime.stats();
    assert_eq!(
        stats.allocated_bytes, len,
        "the two shares, nothing replicated"
    );
    let span = stats.span.expect("span stats");
    let capacity = span.capacity.expect("capacity");
    assert_eq!(capacity.sum_budget, 27_000_000);
    assert_eq!(capacity.min_budget, 9_000_000);
    assert_eq!(capacity.slab_bytes, len);
    assert!(capacity.slab_bytes > capacity.min_budget);
    assert_eq!(span.placement.len(), 1);
    assert_eq!(span.placement[0].layout, LayoutKind::Slab);
    assert_eq!(span.placement[0].shares, [6_750_000, 6_750_000]);
}

/// Three partitions on two devices fail closed, naming both numbers, and the
/// refusal leaves the runtime registered.
#[test]
fn more_partitions_than_devices_fails_closed_naming_both_counts() {
    let mut registry = spanning_over(two_devices(), true);
    let Err(error) = open(&mut registry, 3) else {
        panic!("three partitions on two devices must be refused");
    };
    assert_eq!(error.code, E_INVALID_ARGS);
    assert!(error.has_arg("partitions", "3"), "{error:?}");
    assert!(error.has_arg("healthy_devices", "2"), "{error:?}");
    assert!(
        open(&mut registry, 2).is_ok(),
        "the runtime stays registered"
    );
}

/// One partition is the unspanned admission: ordinal 0, the whole derived
/// budget, nothing spanned, and the runtime serves like a plain one.
#[test]
fn one_partition_is_the_single_device_admission() {
    let mut registry = spanning_over(two_devices(), true);
    let Ok(mut opened) = open(&mut registry, 1) else {
        panic!("one partition admits");
    };
    assert!(opened.spanned.is_empty());
    assert_eq!(opened.device.budget(), MemoryBudget::new(9_000_000));
    let identity = opened.device.bound_device().expect("physical binding");
    let entry = opened
        .snapshot
        .devices()
        .values()
        .find(|entry| &entry.identity == identity)
        .expect("a discovered device");
    assert_eq!(entry.ordinal.get(), 0);
    let buffer = opened.runtime.alloc(64).expect("alloc");
    opened
        .runtime
        .write(buffer.clone(), 0, &[7; 8])
        .expect("write");
    assert_eq!(opened.runtime.read(buffer, 0, 8).expect("read"), [7; 8]);
}

/// The private-copies mode keeps every partition on the one lowest-ordinal
/// device (the registry splits that device's budget) and does not ask for
/// distinct devices, so two partitions admit on a one-device machine.
#[test]
fn private_copies_put_every_partition_on_the_one_device() {
    let mut registry = spanning_over(vec![device(0, "uuid-0", 10_000_000)], false);
    let Ok(opened) = open(&mut registry, 2) else {
        panic!("private copies admit two partitions on one device");
    };
    let partitions: Vec<_> = opened.partitions().collect();
    assert_eq!(partitions[0].bound_device(), partitions[1].bound_device());
    assert_eq!(opened.budget_bytes(), 9_000_000);
}

/// Across devices on a one-device machine is refused by count: this is the
/// `--partitions 2` outcome on a single-GPU box.
#[test]
fn across_devices_on_one_device_is_refused_by_count() {
    let mut registry = spanning_over(vec![device(0, "uuid-0", 10_000_000)], true);
    let Err(error) = open(&mut registry, 2) else {
        panic!("two partitions on one device must be refused");
    };
    assert!(error.has_arg("partitions", "2"), "{error:?}");
    assert!(error.has_arg("healthy_devices", "1"), "{error:?}");
}

/// The larger device first: the refusal comes from partition 1, names it, and
/// the replica already made on partition 0 is released.
#[test]
fn a_later_smaller_partition_refuses_and_leaves_no_replica_behind() {
    let mut registry = spanning_over(
        vec![
            device(0, "uuid-0", 20_000_000),
            device(1, "uuid-1", 10_000_000),
        ],
        true,
    );
    let Ok(mut opened) = open(&mut registry, 2) else {
        panic!("two partitions on two devices must admit");
    };
    assert_eq!(opened.budget_bytes(), 27_000_000);
    assert_eq!(opened.min_budget_bytes(), 9_000_000);
    let Err(refused) = opened.runtime.alloc(10_000_000) else {
        panic!("10 MB is over partition 1's 9 MB budget");
    };
    assert_eq!(refused.code, E_DEVICE_OUT_OF_MEMORY);
    assert!(refused.has_arg("partition", "1"), "{refused:?}");
    assert_eq!(opened.runtime.stats().live_buffers, 0);
}

/// One buffer parameter, enough for the fake driver to load a module.
const SCALE_PTX: &str = r"
.version 8.7
.target sm_80
.address_size 64
.visible .entry scale(
	.param .u64 scale_param_0
)
{
	ret;
}
";

/// Every handle kind a spanned runtime releases reaches each child with that
/// child's own device and partition. The CUDA child refuses a handle that
/// names another device, so a spanned module release that forwarded the first
/// partition's device to partition 1 exits `E_DEVICE_INVALID_HANDLE` after
/// the program has already printed its output.
#[test]
fn spanned_module_and_buffer_release_succeed_across_two_devices() {
    let mut registry = spanning_over(two_devices(), true);
    let Ok(mut opened) = open(&mut registry, 2) else {
        panic!("two partitions on two devices must admit");
    };
    let (first_device, first_partition) = {
        let partitions: Vec<_> = opened.partitions().collect();
        assert_ne!(partitions[0].bound_device(), partitions[1].bound_device());
        (
            partitions[0].bound_device().cloned().expect("bound"),
            partitions[0].partition_id(),
        )
    };

    let module = opened
        .runtime
        .compile(&radix_device_core::runtime::ModuleSource::new(
            SCALE_PTX,
            vec!["scale".into()],
        ))
        .expect("compile on both devices");
    assert_eq!(opened.runtime.stats().live_modules, 1);
    let handle = radix_device_core::device_handle::DeviceHandle {
        class: CUDA,
        kind: radix_device_core::device_handle::DeviceHandleKind::Module,
        id: module.get(),
        device: first_device,
        partition: first_partition,
    };
    opened.runtime.release(handle).expect("module release");
    assert_eq!(opened.runtime.stats().live_modules, 0);

    let buffer = opened.runtime.alloc(64).expect("alloc");
    opened
        .runtime
        .write(buffer.clone(), 0, &[5; 8])
        .expect("write");
    assert_eq!(
        opened.runtime.read(buffer.clone(), 0, 8).expect("read"),
        [5; 8]
    );
    opened.runtime.release(buffer).expect("buffer release");
    assert_eq!(opened.runtime.stats().live_buffers, 0);
}

/// One lane-range kernel: the output buffer and the 8-byte `[first, end)`.
const LANE_PTX: &str = r"
.version 8.7
.target sm_80
.address_size 64
.visible .entry k(
	.param .u64 k_param_0,
	.param .align 4 .b8 k_param_1[8]
)
{
	ret;
}
";

/// A registry whose spanning runtime drives fake drivers that can, or cannot,
/// reach each other over a peer link.
fn spanning_with_links(devices: Vec<CudaDeviceInfo>, peer_links: bool) -> DeviceRegistry {
    let runtime = spanning(
        move || {
            let driver = FakeCudaDriver::with_devices(devices.clone());
            if peer_links {
                driver
            } else {
                driver.without_peer_links()
            }
        },
        true,
    )
    .expect("first child");
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(runtime));
    registry
}

/// Two split launches over two partitions, then one sync; returns the run's
/// stats.
fn two_split_launches(peer_links: bool) -> radix_device_core::runtime::RuntimeStats {
    use radix_device_core::runtime::{
        Arg, LaunchGeometry, LaunchSpan, ModuleSource, UnitExtent, UnitWrite,
    };
    let mut registry = spanning_with_links(two_devices(), peer_links);
    let Ok(mut opened) = open(&mut registry, 2) else {
        panic!("two partitions on two devices must admit");
    };
    let module = opened
        .runtime
        .compile(&ModuleSource::new(LANE_PTX, vec!["k".into()]))
        .expect("compile");
    let out = opened.runtime.alloc(64).expect("alloc");
    let range = [0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff];
    let span = LaunchSpan::Split {
        lane_range_arg: radix_device_core::runtime::InlineWord {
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
    };
    for _ in 0..2 {
        opened
            .runtime
            .launch_spanned(
                module,
                "k",
                &[
                    Arg::Buffer {
                        id: out.id,
                        offset_bytes: 0,
                        span_bytes: 64,
                    },
                    Arg::Bytes(&range),
                ],
                LaunchGeometry::new([4, 1, 1], [4, 1, 1]),
                &span,
            )
            .expect("split launch");
    }
    opened.runtime.sync().expect("sync");
    opened.runtime.stats()
}

/// Over two fake GPUs that reach each other, a spanned run moves its bytes by
/// peer copies ordered by events: the audit names every pair `peer`, counts
/// no host-staged byte, and the host waits once per GPU at the sync, not once
/// per launch.
#[test]
fn a_spanned_run_over_peer_linked_gpus_issues_peer_copies_and_no_host_waits() {
    use radix_device_core::runtime::{PeerLinkClass, SpanSyncKind};
    let stats = two_split_launches(true);
    let span = stats.span.expect("span stats");
    assert!(
        span.links
            .iter()
            .all(|link| link.class == PeerLinkClass::Peer),
        "{:?}",
        span.links
    );
    assert_eq!(span.links.len(), 2);
    // Two launches, each gathering two 32-byte halves.
    assert_eq!(span.moved_bytes, 2 * 2 * 32);
    assert_eq!(span.peer_bytes, span.moved_bytes);
    assert_eq!(span.host_staged_bytes, 0);
    assert!(
        span.syncs
            .iter()
            .all(|row| row.kind != SpanSyncKind::HostWaitAll),
        "{:?}",
        span.syncs
    );
    assert_eq!(stats.peer.copies, 4);
    assert_eq!(stats.peer.bytes, span.moved_bytes);
    assert_eq!(span.peer.copies, 4);
    // One retired batch per GPU, at the sync.
    assert_eq!(stats.blocking_wait_count, 2);
}

/// Without a peer link the same run takes the host-staged path, names it per
/// pair, counts the bytes as host-staged, and waits on the host before it
/// reads: the result of the fallback is the old transport, labelled.
#[test]
fn a_spanned_run_without_peer_links_falls_back_to_host_staged_and_says_so() {
    use radix_device_core::runtime::{PeerLinkClass, SpanSyncKind};
    let stats = two_split_launches(false);
    let span = stats.span.expect("span stats");
    assert!(
        span.links
            .iter()
            .all(|link| link.class == PeerLinkClass::HostStaged),
        "{:?}",
        span.links
    );
    assert_eq!(span.peer_bytes, 0);
    assert_eq!(span.host_staged_bytes, span.moved_bytes);
    assert_eq!(span.moved_bytes, 2 * 2 * 32);
    assert_eq!(stats.peer.copies, 0);
    let waits = span
        .syncs
        .iter()
        .find(|row| row.kind == SpanSyncKind::HostWaitAll)
        .expect("a host wait per split launch");
    assert_eq!(waits.count, 2);
}

/// A runtime bound to one ordinal of a fake machine.
fn runtime_on(
    ordinal: u32,
    peer_links: bool,
) -> (
    CudaRuntime<FakeCudaDriver>,
    radix_device_core::device_handle::DeviceHandle,
) {
    use radix_device_core::partition::{
        DeviceBinding, SafePhysicalLimit, VirtualDevicePartitionId,
    };
    use radix_device_core::runtime::DeviceRuntime;
    let driver = FakeCudaDriver::with_devices(two_devices());
    let driver = if peer_links {
        driver
    } else {
        driver.without_peer_links()
    };
    let mut runtime = CudaRuntime::new(driver);
    let snapshot = runtime.discover().expect("discover");
    let entry = snapshot
        .devices()
        .values()
        .find(|entry| entry.ordinal.get() == ordinal)
        .expect("device");
    let partition = radix_device_core::partition::VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(u64::from(ordinal) + 1),
        CUDA,
        DeviceBinding::Physical(entry.identity.clone()),
        entry.capabilities,
        MemoryBudget::new(1 << 20),
        SafePhysicalLimit::new(1 << 20),
    )
    .expect("partition");
    runtime.open_partition(&partition).expect("open");
    let buffer = runtime.alloc(64).expect("alloc");
    (runtime, buffer)
}

/// A peer copy delivers the source's bytes into the destination's buffer
/// through the driver, ordered by an event, with no host wait on either side;
/// the destination counts the copy and its bytes.
#[test]
fn a_peer_copy_moves_bytes_between_two_runtimes_without_a_host_wait() {
    use radix_device_core::runtime::{DeviceRuntime, PeerLinkClass};
    let (mut source, from) = runtime_on(0, true);
    let (mut target, to) = runtime_on(1, true);
    let bytes: Vec<u8> = (0..16).collect();
    source.write(from.clone(), 8, &bytes).expect("write");
    let endpoint = source.peer_endpoint().expect("endpoint");
    assert_eq!(
        target.link_to(endpoint).expect("link"),
        PeerLinkClass::Peer,
        "different devices of a peer-capable machine"
    );
    let named = source.peer_source(&from, 8, 16).expect("source");
    let event = source.record_event().expect("event");
    target
        .copy_from_peer(&to, 32, &named, Some(event))
        .expect("copy");
    source.release_event(event);
    assert_eq!(target.stats().blocking_wait_count, 0);
    assert_eq!(source.stats().blocking_wait_count, 0);
    assert_eq!(target.stats().peer.copies, 1);
    assert_eq!(target.stats().peer.bytes, 16);
    assert_eq!(target.read(to, 32, 16).expect("read"), bytes);
}

/// Two runtimes on one ordinal share a context: the link class is
/// `same-device`, and a copy between them is a device-internal copy.
#[test]
fn runtimes_on_one_device_link_as_same_device_and_still_copy() {
    use radix_device_core::runtime::{DeviceRuntime, PeerLinkClass};
    let (mut source, from) = runtime_on(0, true);
    let (mut target, to) = runtime_on(0, true);
    source.write(from.clone(), 0, &[9, 8, 7, 6]).expect("write");
    let endpoint = source.peer_endpoint().expect("endpoint");
    assert_eq!(
        target.link_to(endpoint).expect("link"),
        PeerLinkClass::SameDevice
    );
    let named = source.peer_source(&from, 0, 4).expect("source");
    target.copy_from_peer(&to, 0, &named, None).expect("copy");
    assert_eq!(target.read(to, 0, 4).expect("read"), [9, 8, 7, 6]);
}

/// A copy past either buffer's end is refused before anything is enqueued.
#[test]
fn a_peer_copy_outside_either_buffer_is_refused() {
    use radix_device_core::runtime::DeviceRuntime;
    let (mut source, from) = runtime_on(0, true);
    let (mut target, to) = runtime_on(1, true);
    assert!(source.peer_source(&from, 60, 8).is_err());
    let named = source.peer_source(&from, 0, 16).expect("source");
    assert!(target.copy_from_peer(&to, 56, &named, None).is_err());
    assert_eq!(target.stats().peer.copies, 0);
}

#[path = "replica_gather_test.rs"]
mod replica_gather_test;

#[path = "halo_copy_test.rs"]
mod halo_copy_test;
