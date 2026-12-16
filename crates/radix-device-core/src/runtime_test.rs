//! Runtime-surface tests: the compile cache key (source hash + entry
//! signature), id vocabulary, and the contract proofs over the in-crate
//! fake runtime — recoverable budget OOM, range-limited reads, released-id
//! fail-closed, invisible laziness, and the one-partition law.

use crate::backend::{DeviceBackend, DeviceClass};
use crate::device_handle::DeviceHandleKind;
use crate::error::HostError;
use crate::fake_runtime::{FakeRuntime, metal_snapshot};
use crate::partition::{
    DeviceBinding, MemoryBudget, SafePhysicalLimit, VirtualDevice, VirtualDevicePartitionId,
};
use crate::runtime::{
    Arg, AsyncReadback, DeviceRuntime, LaunchGeometry, LaunchId, ModuleId, ModuleSource,
    ShareLaunch,
};

const SOURCE: &[u8] = b"kernel void add(device const float* a, device float* out) {}";

fn module(entries: &[&str]) -> ModuleSource {
    ModuleSource::new(
        SOURCE,
        entries.iter().map(|entry| (*entry).to_owned()).collect(),
    )
}

#[test]
fn cache_key_is_source_hash_plus_entry_signature() {
    // Identical image → identical key; any change to source or signature
    // misses the cache.
    assert_eq!(module(&["add"]).cache_key(), module(&["add"]).cache_key());
    assert_ne!(module(&["add"]).cache_key(), module(&["mul"]).cache_key());
    assert_ne!(
        module(&["add"]).cache_key(),
        module(&["add", "mul"]).cache_key()
    );

    let other_source = ModuleSource::new(
        b"kernel void add(device const float* a) {}",
        vec!["add".to_owned()],
    );
    assert_ne!(module(&["add"]).cache_key(), other_source.cache_key());

    // The key is a stable 32-byte digest with a hex form.
    let key = module(&["add"]).cache_key();
    assert_eq!(key.as_bytes().len(), 32);
    assert_eq!(key.hex().len(), 64);
    assert_eq!(key.to_string(), key.hex());
}

#[test]
fn ids_carry_their_domains() {
    assert_eq!(ModuleId::new(4).get(), 4);
    assert_eq!(ModuleId::new(4).to_string(), "module:4");
    assert_eq!(crate::runtime::LaunchId::new(9).get(), 9);
    assert_eq!(crate::runtime::LaunchId::new(9).to_string(), "launch:9");
    assert_ne!(ModuleId::new(4), ModuleId::new(5));
}

/// `wrap_mapped` decides the interface now (rule 8) and fails closed with
/// the typed unsupported error until the core-norma fs leaf lands
/// (decision 1). The opaque `MappedRegion` has no public constructor in
/// this port — nothing in radix can construct one yet.
#[test]
fn wrap_mapped_error_is_typed_unsupported() {
    let error = HostError::device_unsupported(
        "wrap_mapped is unsupported until the core-norma fs leaf lands (decision 1)",
    );
    assert_eq!(error.code, "E_DEVICE_UNSUPPORTED");
    assert!(!error.retryable);
}

/// Test scaffold: a fake runtime with one admitted partition at `budget`.
fn opened_fake(budget: u64) -> (FakeRuntime, VirtualDevice) {
    let snapshot = metal_snapshot("registry-1");
    let entry = snapshot
        .devices()
        .values()
        .next()
        .expect("one device")
        .clone();
    let device = VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(1),
        DeviceClass::Backend(DeviceBackend::Metal),
        DeviceBinding::Physical(entry.identity.clone()),
        entry.capabilities,
        MemoryBudget::new(budget),
        SafePhysicalLimit::new(budget),
    )
    .expect("admits at its own ceiling");
    let mut runtime = FakeRuntime::new(DeviceBackend::Metal, snapshot);
    runtime.open_partition(&device).expect("partition opens");
    (runtime, device)
}

/// The one byte budget is enforced at the allocation with a **recoverable**
/// error (rule 13.3 / invariant 3): after an OOM the runtime stays usable —
/// a smaller allocation still succeeds. Never a panic.
#[test]
fn budget_enforcement_at_alloc_is_recoverable() {
    let (mut runtime, _device) = opened_fake(100);

    let first = runtime.alloc(60).expect("within budget");
    assert_eq!(first.len_bytes(), Some(60));
    assert_eq!(first.kind, DeviceHandleKind::Buffer { len_bytes: 60 });

    let oom = runtime.alloc(60).expect_err("exceeds the 100 B budget");
    assert_eq!(oom.code, "E_DEVICE_OUT_OF_MEMORY");
    assert!(oom.retryable);

    // Recoverable: the runtime is not poisoned — a fitting allocation works.
    let second = runtime.alloc(40).expect("fits the remaining budget");
    assert_eq!(second.len_bytes(), Some(40));

    // Releasing returns bytes to the budget.
    runtime.release(first).expect("release");
    runtime.alloc(60).expect("budget returned after release");
}

/// Reads are range-limited and are the sync point; writes are bounds
/// checked.
#[test]
fn reads_are_range_limited_and_sync_points() {
    let (mut runtime, _device) = opened_fake(64);
    let buffer = runtime.alloc(8).expect("buffer");
    runtime
        .write(buffer.clone(), 2, &[1, 2, 3])
        .expect("write within range");

    let read = runtime.read(buffer.clone(), 2, 3).expect("subrange read");
    assert_eq!(read, vec![1, 2, 3]);

    let over = runtime
        .read(buffer.clone(), 6, 3)
        .expect_err("read past the end is rejected");
    assert_eq!(over.code, "E_INVALID_ARGS");

    let bad_write = runtime
        .write(buffer.clone(), 7, &[9, 9])
        .expect_err("write past the end is rejected");
    assert_eq!(bad_write.code, "E_INVALID_ARGS");

    // The readback committed: one submit, one wait.
    let stats = runtime.stats();
    assert_eq!(stats.command_submit_count, 1);
    assert_eq!(stats.blocking_wait_count, 1);
}

/// Invisible laziness (rule 9 / invariant 4): encoding never commits — the
/// pending command buffer commits once at a sync or readback, not per
/// launch.
#[test]
fn encoding_never_commits_per_launch() {
    let (mut runtime, _device) = opened_fake(256);
    let module_id = runtime.compile(&module(&["add"])).expect("compile");
    let a = runtime.alloc(16).expect("a");
    let out = runtime.alloc(16).expect("out");

    let _launch1 = runtime
        .launch(
            module_id,
            "add",
            &[
                Arg::Buffer {
                    id: a.id,
                    offset_bytes: 0,
                    span_bytes: 16,
                },
                Arg::Buffer {
                    id: out.id,
                    offset_bytes: 0,
                    span_bytes: 16,
                },
            ],
            LaunchGeometry::new([1, 1, 1], [32, 1, 1]),
        )
        .expect("launch 1");
    let _launch2 = runtime
        .launch(
            module_id,
            "add",
            &[Arg::Bytes(&42u32.to_ne_bytes())],
            LaunchGeometry::new([2, 1, 1], [64, 1, 1]),
        )
        .expect("launch 2");

    let stats = runtime.stats();
    assert_eq!(stats.command_submit_count, 0, "encoding must not commit");
    assert_eq!(stats.blocking_wait_count, 0);

    runtime.sync().expect("sync");
    let stats = runtime.stats();
    assert_eq!(stats.command_submit_count, 1, "one commit per sync");
    assert_eq!(stats.blocking_wait_count, 1);
}

/// A released id can never launch or be read back (invariant 1); per-launch
/// ids attribute faults to the launching call.
#[test]
fn released_handles_never_launch_or_read_back() {
    let (mut runtime, _device) = opened_fake(256);
    let module_id = runtime.compile(&module(&["add"])).expect("compile");
    let module_handle = {
        // The session minted module handle shares the module id space.
        let mut h = runtime.alloc(8).expect("shape donor");
        h.id = module_id.get();
        h.kind = DeviceHandleKind::Module;
        h
    };
    let buffer = runtime.alloc(16).expect("buffer");

    let launch = runtime
        .launch(
            module_id,
            "add",
            &[Arg::Buffer {
                id: buffer.id,
                offset_bytes: 0,
                span_bytes: 16,
            }],
            LaunchGeometry::new([1, 1, 1], [32, 1, 1]),
        )
        .expect("launch over live handles");
    assert_eq!(launch.get(), 1);

    runtime.release(buffer.clone()).expect("release buffer");

    let after_release = runtime
        .launch(
            module_id,
            "add",
            &[Arg::Buffer {
                id: buffer.id,
                offset_bytes: 0,
                span_bytes: 16,
            }],
            LaunchGeometry::new([1, 1, 1], [32, 1, 1]),
        )
        .expect_err("a released id can never launch");
    assert_eq!(after_release.code, "E_DEVICE_INVALID_HANDLE");

    let read = runtime
        .read(buffer, 0, 1)
        .expect_err("a released id can never be read back");
    assert_eq!(read.code, "E_DEVICE_INVALID_HANDLE");

    runtime.release(module_handle).expect("release module");
    let module_launch = runtime
        .launch(
            module_id,
            "add",
            &[Arg::Bytes(&[])],
            LaunchGeometry::new([1, 1, 1], [32, 1, 1]),
        )
        .expect_err("a released module can never launch");
    assert_eq!(module_launch.code, "E_DEVICE_INVALID_HANDLE");
}

/// Compile caches by source hash + signature: the same image compiles once.
#[test]
fn compile_is_cached_by_source_hash_and_signature() {
    let (mut runtime, _device) = opened_fake(64);
    let first = runtime.compile(&module(&["add"])).expect("compile 1");
    let second = runtime
        .compile(&module(&["add"]))
        .expect("compile 2 (cached)");
    assert_eq!(first, second);
    let other = runtime
        .compile(&module(&["mul"]))
        .expect("different signature compiles");
    assert_ne!(first, other);
    assert_eq!(runtime.stats().live_modules, 2);
}

/// Rule 16 at the runtime boundary: discovery binds nothing, a partition
/// opens against an explicit identity only, and exactly one partition fits
/// one runtime (rule 18).
#[test]
fn open_partition_is_explicit_and_singular() {
    let snapshot = metal_snapshot("registry-1");
    let entry = snapshot.devices().values().next().cloned().expect("entry");
    let mut runtime = FakeRuntime::new(DeviceBackend::Metal, snapshot.clone());

    // An identity the runtime did not discover fails closed.
    let stranger = VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(2),
        DeviceClass::Backend(DeviceBackend::Metal),
        DeviceBinding::Physical(crate::device_identity::PhysicalDeviceId::metal("stranger")),
        entry.capabilities,
        MemoryBudget::new(10),
        SafePhysicalLimit::new(10),
    )
    .expect("admits");
    let unknown = runtime
        .open_partition(&stranger)
        .expect_err("unknown identity");
    assert_eq!(unknown.code, "E_INVALID_ARGS");

    // The explicit discovered identity opens — exactly once.
    let device = VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(1),
        DeviceClass::Backend(DeviceBackend::Metal),
        DeviceBinding::Physical(entry.identity.clone()),
        entry.capabilities,
        MemoryBudget::new(10),
        SafePhysicalLimit::new(10),
    )
    .expect("admits");
    runtime.open_partition(&device).expect("opens");
    let twice = runtime
        .open_partition(&device)
        .expect_err("exactly one partition per runtime");
    assert_eq!(twice.code, "E_INTERNAL");
}

/// The trait default binds exactly one partition: an empty or a spanned
/// request on a runtime that cannot span fails closed with the count named.
#[test]
fn a_non_spanning_runtime_refuses_zero_or_several_partitions() {
    let mut runtime = FakeRuntime::new(DeviceBackend::Metal, metal_snapshot("one-only"));
    let snapshot = runtime.discover().expect("discovers");
    let entry = snapshot.devices().values().next().expect("entry").clone();
    let partition = |seed| {
        VirtualDevice::implicit_local(
            VirtualDevicePartitionId::new(seed),
            DeviceClass::Backend(DeviceBackend::Metal),
            DeviceBinding::Physical(entry.identity.clone()),
            entry.capabilities,
            MemoryBudget::new(10),
            SafePhysicalLimit::new(10),
        )
        .expect("admits")
    };
    let empty = runtime.open_partitions(&[]).expect_err("zero partitions");
    assert_eq!(empty.code, "E_INVALID_ARGS");
    let two = runtime
        .open_partitions(&[partition(1), partition(2)])
        .expect_err("a metal runtime does not span");
    assert_eq!(two.code, "E_INVALID_ARGS");
    assert!(two.has_arg("partitions", "2"), "{two:?}");
    runtime
        .open_partitions(&[partition(1)])
        .expect("one partition delegates to open_partition");
    assert_eq!(runtime.alloc(10).expect("budget").id, 1);
}

fn range_bytes(first: u32, end: u32) -> [u8; 8] {
    let mut range = [0; 8];
    range[..4].copy_from_slice(&first.to_le_bytes());
    range[4..].copy_from_slice(&end.to_le_bytes());
    range
}

fn batch_shares() -> [ShareLaunch; 3] {
    [
        ShareLaunch {
            range: range_bytes(0, 4),
            grid: [1, 1, 1],
        },
        ShareLaunch {
            range: range_bytes(4, 7),
            grid: [2, 1, 1],
        },
        ShareLaunch {
            range: range_bytes(7, 9),
            grid: [3, 1, 1],
        },
    ]
}

fn batch_runtime() -> (FakeRuntime, ModuleId) {
    let (mut runtime, _) = opened_fake(64);
    let module = runtime.compile(&module(&["add"])).expect("compile");
    (runtime, module)
}

#[test]
fn default_launch_same_entry_preserves_order_grid_and_other_arguments() {
    let (mut runtime, module) = batch_runtime();
    let before = [9, 8, 7];
    let original_range = [0xff; 8];
    let after = [6, 5];
    let args = [
        Arg::Bytes(&before),
        Arg::Bytes(&original_range),
        Arg::Bytes(&after),
    ];
    let shares = batch_shares();
    let mut encoded = vec![LaunchId::new(99)];

    runtime
        .launch_same_entry(module, "add", &args, 1, [4, 1, 1], &shares, &mut encoded)
        .expect("batch");

    assert_eq!(
        encoded,
        vec![LaunchId::new(1), LaunchId::new(2), LaunchId::new(3)]
    );
    assert_eq!(runtime.launches.len(), shares.len());
    for ((geometry, byte_args), share) in runtime.launches.iter().zip(shares) {
        assert_eq!(*geometry, LaunchGeometry::new(share.grid, [4, 1, 1]));
        assert_eq!(
            *byte_args,
            vec![before.to_vec(), share.range.to_vec(), after.to_vec()]
        );
    }
}

#[test]
fn default_launch_same_entry_rejects_missing_range_argument_before_encoding() {
    let (mut runtime, module) = batch_runtime();
    let shares = batch_shares();
    let mut encoded = vec![LaunchId::new(99)];

    let error = runtime
        .launch_same_entry(module, "add", &[], 0, [4, 1, 1], &shares, &mut encoded)
        .expect_err("range argument is missing");

    assert_eq!(error.code, "E_INVALID_ARGS");
    assert!(error.has_arg("range_arg", "0"));
    assert!(error.has_arg("argument_count", "0"));
    assert!(
        encoded.is_empty(),
        "the output is cleared before validation"
    );
    assert!(
        runtime.launches.is_empty(),
        "no share can launch without its range"
    );
}

#[test]
fn default_launch_same_entry_empty_batch_clears_encoded_without_launching() {
    let (mut runtime, module) = batch_runtime();
    let mut encoded = vec![LaunchId::new(99)];

    runtime
        .launch_same_entry(module, "add", &[], 0, [4, 1, 1], &[], &mut encoded)
        .expect("empty batch");

    assert_eq!(encoded, Vec::new());
    assert_eq!(runtime.launches, Vec::new());
}

#[test]
fn two_pending_readbacks_have_distinct_process_unique_tokens() {
    let first = AsyncReadback::pending().unwrap();
    let second = AsyncReadback::pending().unwrap();
    assert!(first.token().is_some());
    assert!(second.token().is_some());
    assert_ne!(first.token(), second.token());
    assert!(AsyncReadback::completed(Vec::new()).token().is_none());
}

#[test]
fn default_launch_same_entry_failure_retains_only_the_successful_prefix() {
    let (mut runtime, module) = batch_runtime();
    runtime.fail_launch_at = Some(2);
    let original_range = [0xff; 8];
    let shares = batch_shares();
    let mut encoded = vec![LaunchId::new(99)];

    let error = runtime
        .launch_same_entry(
            module,
            "add",
            &[Arg::Bytes(&original_range)],
            0,
            [4, 1, 1],
            &shares,
            &mut encoded,
        )
        .expect_err("second share fails");

    assert_eq!(error.code, "E_INVALID_ARGS");
    assert_eq!(encoded, vec![LaunchId::new(1)]);
    assert_eq!(runtime.launches.len(), 1, "later shares are not attempted");
    assert_eq!(runtime.launches[0].0.grid, shares[0].grid);
    assert_eq!(runtime.launches[0].1, vec![shares[0].range.to_vec()]);
}
