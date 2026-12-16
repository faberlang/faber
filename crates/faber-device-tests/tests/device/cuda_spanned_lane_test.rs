//! A lane kernel on a spanned CUDA launch goes through KIR (operator decision 2026-11-20): the
//! admitted program carries no old emitter output, and the launch splits the lanes over the
//! partitions rather than running whole on the first. Everything here runs on the fake CUDA
//! driver over two fake GPUs; no GPU.

use super::*;
use crate::package::mir::{
    CpuDeviceShape, faber_mir_seams, open_device_session, session_dispatcher,
};
use faber_device_runtime::radix_device_core::registry::DeviceRegistry;
use faber_device_runtime::radix_device_core::runtime::DeviceRuntime;
use faber_device_runtime::radix_device_core::span::SpanningRuntime;
use faber_device_runtime::radix_device_cuda::{CudaDeviceInfo, CudaRuntime, FakeCudaDriver};
use std::path::Path;

fn fake_device_with_bytes(ordinal: u32, total_bytes: u64) -> CudaDeviceInfo {
    CudaDeviceInfo {
        ordinal,
        name: "fake".into(),
        uuid: format!("00000000-0000-0000-0000-{ordinal:012}"),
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

fn fake_device(ordinal: u32) -> CudaDeviceInfo {
    fake_device_with_bytes(ordinal, 1 << 26)
}

/// A registry whose CUDA runtime spans `devices` fake GPUs, each with `total_bytes`.
pub(super) fn multi_gpu_registry(devices: u32, total_bytes: u64) -> DeviceRegistry {
    let machine: Vec<CudaDeviceInfo> = (0..devices)
        .map(|ordinal| fake_device_with_bytes(ordinal, total_bytes))
        .collect();
    let spanning = SpanningRuntime::across_devices(Box::new(move || {
        Ok(Box::new(CudaRuntime::new(FakeCudaDriver::with_devices(
            machine.clone(),
        ))) as Box<dyn DeviceRuntime>)
    }))
    .expect("first child");
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(spanning));
    registry
}

/// A registry whose CUDA runtime spans the physical devices of a fake machine with two GPUs,
/// as `--device cuda --partitions 2` registers it.
fn two_gpu_registry() -> DeviceRegistry {
    multi_gpu_registry(2, 1 << 26)
}

fn host_tensor(values: &[f64], shape: Vec<i64>) -> Value {
    let data = values.iter().map(|v| Value::Float(*v)).collect();
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, shape).expect("tensor"),
    )))
}

fn config() -> radix::module::driver::Config {
    radix::module::driver::Config::default().with_target(radix::module::codegen::Target::MirClif)
}

/// Admit the corpus package `case` on a spanned fake CUDA session and launch its one kernel on
/// `inputs`; `check` sees the dispatcher afterwards.
fn spanned_launch(
    case: &str,
    args: &[&str],
    inputs: &mut [Value],
    check: impl FnOnce(&SessionKernelDispatcher),
) {
    let package = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join(case);
    let mut host = radix_mir_values::BufferHost::with_argumenta(
        args.iter().map(|arg| (*arg).to_owned()).collect(),
    );
    let mut registry = two_gpu_registry();
    radix::program::mir::with_interpreted_bound_package_mir(
        &config(),
        &package,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _, _| {
            let admitted = open_device_session(
                &package,
                radix::program::mir::DeviceSelection::Cuda,
                &mut registry,
                CpuDeviceShape {
                    workers: None,
                    partitions: std::num::NonZeroU32::new(2).expect("two"),
                },
            )?;
            let built = session_dispatcher(&package, admitted, lowered, validated)?;
            let dispatcher = built.dispatcher;
            {
                let dispatcher = dispatcher.borrow();
                assert!(dispatcher.refused.is_empty(), "{:?}", dispatcher.refused);
                assert!(!dispatcher.kir.is_empty(), "KIR printed the kernel");
                assert!(
                    dispatcher.module.is_none(),
                    "no old emitter module: every kernel launches through KIR"
                );
            }
            let function = *dispatcher
                .borrow()
                .kernels
                .keys()
                .next()
                .expect("the lane kernel");
            let hook: ResidencyHook = dispatcher.clone();
            hook.borrow_mut()
                .dispatch(function, inputs, Span::default())
                .expect("a spanned lane kernel launches through KIR");
            check(&dispatcher.borrow());
            Ok(())
        },
    )
    .expect("the package prepares and runs");
}

#[test]
fn a_spanned_lane_kernel_splits_its_lanes_through_kir() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    let values: Vec<f64> = (0..8).map(f64::from).collect();
    let mut inputs = [
        host_tensor(&values, vec![8]),
        host_tensor(&[0.0; 8], vec![8]),
    ];
    spanned_launch("c4-rank1-lane", &["8"], &mut inputs, |dispatcher| {
        let receipt = dispatcher.receipt();
        assert!(receipt.kir_stage_launches > 0, "{receipt:?}");
        assert!(receipt.old_path.is_empty(), "{:?}", receipt.old_path);
        let span = receipt.runtime.span.as_ref().expect("spanned");
        assert!(span.split_launches > 0, "the lanes split: {span:?}");
        assert_eq!(
            span.first_launches, 0,
            "no launch ran whole on the first partition"
        );
        assert!(
            span.entries.iter().all(|entry| entry.fallback.is_none()),
            "{:?}",
            span.entries
        );
    });
}

/// Fake-device proof at 2 and 4 partitions: when the output tensor would push
/// the live working set past each fake GPU's per-partition budget, budget-aware
/// placement promotes `LaneOutput` to an owned slab, launches the KIR spanned
/// kernel with reflected slab origins without `OwnWriteGather`, and matches the
/// 1-partition reference byte-for-byte.
#[test]
fn spanned_lane_slab_output_matches_one_partition_reference_at_two_and_four_partitions() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    use faber_device_runtime::radix_device_core::runtime::{LayoutKind, SpanSyncKind};

    let run = |partitions: u32,
               total_bytes: u64|
     -> (
        Vec<Value>,
        Option<faber_device_runtime::radix_device_core::runtime::SpanStats>,
    ) {
        let len = 2048usize;
        let values: Vec<f64> = (0..len).map(|i| i as f64).collect();
        let mut inputs = [
            host_tensor(&values, vec![len as i64]),
            host_tensor(&vec![0.0; len], vec![len as i64]),
        ];
        let package =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-rank1-lane");
        let mut host = radix_mir_values::BufferHost::with_argumenta(vec![len.to_string()]);
        let mut registry = multi_gpu_registry(partitions, total_bytes);
        let mut span_stats = None;
        radix::program::mir::with_interpreted_bound_package_mir(
            &config(),
            &package,
            &mut host,
            &faber_mir_seams(),
            |lowered, validated, _, _| {
                let admitted = open_device_session(
                    &package,
                    radix::program::mir::DeviceSelection::Cuda,
                    &mut registry,
                    CpuDeviceShape {
                        workers: None,
                        partitions: std::num::NonZeroU32::new(partitions).expect("nonzero"),
                    },
                )?;
                let built = session_dispatcher(&package, admitted, lowered, validated)?;
                let dispatcher = built.dispatcher;
                let function = *dispatcher
                    .borrow()
                    .kernels
                    .keys()
                    .next()
                    .expect("the lane kernel");
                let hook: ResidencyHook = dispatcher.clone();
                hook.borrow_mut()
                    .dispatch(function, &mut inputs, Span::default())
                    .expect("spanned lane launch");
                span_stats = dispatcher.borrow().receipt().runtime.span;
                Ok(())
            },
        )
        .expect("package runs");
        let Value::Tensor(out) = &inputs[1] else {
            panic!("output tensor");
        };
        let out_values = out.borrow().data.to_values();
        (out_values, span_stats)
    };

    let (reference, _) = run(1, 1 << 20);
    // Arithmetic from the code (the fake driver enforces it at allocation).
    // The case's kernel tensors are `tensor<f32, [size N]>`, so a replica of
    // len = 2048 is 2048 * 4 = 8192 B. The per-partition budget is
    // floor(total/10)*9 = floor(16384/10)*9 = 14742 B: one 8192-B replica fits
    // alone, but input + output replicas (16384 B) exceed it, so the placement
    // policy must promote the output to an owned slab — the launch's reserved
    // working set (the input replica, bound before the output in binding
    // order) is what pushes it over. The slab share (8192/partitions) plus
    // the fault arena must then fit the room left, and the arena halves from
    // FAULT_ARENA_BYTES by 16-byte-aligned steps until one step fits: at
    // 2 partitions 8192 + 4096 + 2048 = 14336 <= 14742, at 4 partitions
    // 8192 + 2048 + 4096 = 14336 <= 14742. With the output a replica, the
    // second 8192-B allocation would exceed the 14742-B budget and the run
    // would refuse.
    for partitions in [2u32, 4u32] {
        let (actual, span) = run(partitions, 16384);
        let span = span.expect("spanned stats");
        assert!(span.split_launches > 0, "partitions={partitions}: {span:?}");
        assert_eq!(span.first_launches, 0, "partitions={partitions}: {span:?}");
        assert!(
            span.placement
                .iter()
                .any(|row| row.layout == LayoutKind::Slab),
            "partitions={partitions}: expected owned slab output in {:?}",
            span.placement
        );
        assert!(
            span.syncs
                .iter()
                .all(|sync| sync.kind != SpanSyncKind::OwnWriteGather),
            "partitions={partitions}: slab output must not trigger OwnWriteGather: {:?}",
            span.syncs
        );
        assert_eq!(actual, reference, "partitions={partitions} output mismatch");
    }
}

/// The narrow rank-1 halo package: 2,048 lanes, `u` as `f32` (8,192 B) and the
/// consumer output as `i8` (2,048 B).
const HALO_NARROW: &str = "c4-rank1-halo-narrow";
const HALO_LANES: usize = 2048;

/// An `i8` tensor carried as bytes: the element kind decodes these as `Int`.
fn host_i8_tensor(values: &[i64], shape: Vec<i64>) -> Value {
    let bytes: Vec<u8> = values
        .iter()
        .map(|value| u8::try_from(*value).expect("i8 element in range"))
        .collect();
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(radix_mir_values::dense::DenseStorage::U8(bytes), shape)
            .expect("i8 tensor"),
    )))
}

/// The device token of a bound tensor.
fn device_token(value: &Value) -> radix_mir_values::kernel_dispatch::DeviceToken {
    let Value::Tensor(tensor) = value else {
        panic!("tensor argument");
    };
    tensor
        .borrow()
        .device_residency()
        .expect("device-resident tensor")
        .0
}

/// One fill→consumer sequence on the narrow package, with the run's span
/// snapshots taken after setup, after the consumer launch, and after the host
/// readback, so the consumer's own syncs can be measured apart from both.
/// Fake CUDA records launches but does not execute PTX, so byte equality here
/// checks transport consistency, not the numerical stencil result.
struct HaloSequence {
    bytes: Vec<u8>,
    u_row: Option<faber_device_runtime::radix_device_core::runtime::SpanPlacement>,
    output_row: Option<faber_device_runtime::radix_device_core::runtime::SpanPlacement>,
    after_setup: Option<faber_device_runtime::radix_device_core::runtime::SpanStats>,
    after_consumer: Option<faber_device_runtime::radix_device_core::runtime::SpanStats>,
    after_readback: Option<faber_device_runtime::radix_device_core::runtime::SpanStats>,
}

/// Run `fill` and then `consumer` (`smooth` or `pin`) on `partitions` fake GPUs of
/// `total_bytes`, reusing the filled device-resident `u`. `placement_budget` replaces
/// only the budget the package-derived placement plan reads.
fn run_halo_sequence(
    consumer: &str,
    partitions: u32,
    total_bytes: u64,
    placement_budget: Option<u64>,
) -> HaloSequence {
    let package = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join(HALO_NARROW);
    let mut host = radix_mir_values::BufferHost::with_argumenta(Vec::new());
    let mut registry = multi_gpu_registry(partitions, total_bytes);
    let mut result = None;
    radix::program::mir::with_interpreted_bound_package_mir(
        &config(),
        &package,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _, _| {
            let mut admitted = open_device_session(
                &package,
                radix::program::mir::DeviceSelection::Cuda,
                &mut registry,
                CpuDeviceShape {
                    workers: None,
                    partitions: std::num::NonZeroU32::new(partitions).expect("nonzero"),
                },
            )?;
            if let Some(bytes) = placement_budget {
                admitted = admitted.with_placement_budget(bytes);
            }
            let built = session_dispatcher(&package, admitted, lowered, validated)?;
            // Launched entries are mangled (`k4`), so map each back to its source name.
            let entry_sources = built.image_entry_sources.clone();
            let dispatcher = built.dispatcher;
            let function = |name: &str| {
                *dispatcher
                    .borrow()
                    .kernels
                    .iter()
                    .find(|(_, bindings)| {
                        bindings.iter().any(|binding| {
                            entry_sources
                                .get(&binding.unit.entry)
                                .is_some_and(|source| source == name)
                        })
                    })
                    .unwrap_or_else(|| panic!("the {name} kernel"))
                    .0
            };
            let fill = function("fill");
            let step = function(consumer);
            let u_values = vec![0.0; HALO_LANES];
            let mut inputs = [
                host_i8_tensor(&vec![0; HALO_LANES], vec![HALO_LANES as i64]),
                host_tensor(&u_values, vec![HALO_LANES as i64]),
                host_i8_tensor(&vec![0; HALO_LANES], vec![HALO_LANES as i64]),
            ];
            let hook: ResidencyHook = dispatcher.clone();
            hook.borrow_mut()
                .dispatch(fill, &mut inputs[..2], Span::default())
                .expect("fill launches");
            let after_setup = dispatcher.borrow().receipt().runtime.span;
            let u_token = device_token(&inputs[1]).0;
            // The fill seed is bound only by fill; releasing its host backing lets the
            // next dispatch sweep the allocation so the tight budget holds `u` and the
            // consumer output alone.
            inputs[0] = Value::Unit;
            hook.borrow_mut()
                .dispatch(step, &mut inputs[1..], Span::default())
                .expect("consumer launches through the halo or gather path");
            let after_consumer = dispatcher.borrow().receipt().runtime.span;
            let row_of = |token: u64| {
                after_consumer.as_ref().and_then(|span| {
                    span.placement
                        .iter()
                        .find(|row| row.buffer == token)
                        .cloned()
                })
            };
            let u_row = row_of(u_token);
            let output_token = device_token(&inputs[2]);
            let output_row = row_of(output_token.0);
            hook.borrow_mut()
                .make_host_current(
                    output_token,
                    ElementRange {
                        start: 0,
                        end: HALO_LANES,
                    },
                )
                .expect("host readback of the consumer output");
            let after_readback = dispatcher.borrow().receipt().runtime.span;
            let bytes = match &inputs[2] {
                Value::Tensor(tensor) => match tensor.borrow().data.clone_storage() {
                    radix_mir_values::dense::DenseStorage::U8(bytes) => bytes,
                    other => panic!("expected byte output, got {other:?}"),
                },
                _ => panic!("output tensor"),
            };
            result = Some(HaloSequence {
                bytes,
                u_row,
                output_row,
                after_setup,
                after_consumer,
                after_readback,
            });
            Ok(())
        },
    )
    .expect("package runs");
    result.expect("sequence ran")
}

/// The bytes and count of one sync kind, and the same for every kind, for comparing
/// two snapshots of a run.
fn sync_totals(
    stats: &faber_device_runtime::radix_device_core::runtime::SpanStats,
    kind: faber_device_runtime::radix_device_core::runtime::SpanSyncKind,
) -> (u64, u64) {
    stats
        .syncs
        .iter()
        .filter(|sync| sync.kind == kind)
        .fold((0, 0), |(count, bytes), sync| {
            (count + sync.count, bytes + sync.bytes)
        })
}

fn all_sync_totals(
    stats: Option<&faber_device_runtime::radix_device_core::runtime::SpanStats>,
) -> std::collections::BTreeMap<
    faber_device_runtime::radix_device_core::runtime::SpanSyncKind,
    (u64, u64),
> {
    use faber_device_runtime::radix_device_core::runtime::SpanSyncKind;
    SpanSyncKind::ALL
        .into_iter()
        .map(|kind| (kind, stats.map_or((0, 0), |stats| sync_totals(stats, kind))))
        .collect()
}

#[test]
fn rank1_halo_narrow_smooth_exchanges_halos_and_matches_one_partition_reference() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    use faber_device_runtime::radix_device_core::runtime::{LayoutKind, SpanSyncKind};

    let reference = run_halo_sequence("smooth", 1, 1 << 26, None);
    assert_eq!(reference.bytes.len(), HALO_LANES);
    // 8,192 B per fake GPU: floor(8192 / 10) * 9 = 7,371 B enforced per partition.
    // At two partitions the slab, halos, output replica and arena fit in
    // 4096 + 8 + 2048 + 1024 = 7176 B; a u replica alone needs at least 8196 B.
    for partitions in [2u32, 4u32] {
        let run = run_halo_sequence("smooth", partitions, 8192, None);
        let span = run
            .after_consumer
            .as_ref()
            .expect("spanned stats after smooth");
        let setup = run.after_setup.as_ref().expect("spanned stats after fill");
        assert!(
            span.split_launches > setup.split_launches,
            "partitions={partitions}: smooth must split: {span:?}"
        );
        assert_eq!(
            span.first_launches, 0,
            "partitions={partitions}: no launch ran whole on the first partition"
        );
        assert!(
            span.entries.iter().all(|entry| entry.fallback.is_none()),
            "partitions={partitions}: {:?}",
            span.entries
        );
        let u = run
            .u_row
            .as_ref()
            .expect("u is placed on the spanned device");
        assert_eq!(
            u.layout,
            LayoutKind::Slab,
            "partitions={partitions}: u must be a slab: {u:?}"
        );
        assert_eq!(
            u.bytes,
            (HALO_LANES * 4) as u64,
            "partitions={partitions}: the row is u's own backing: {u:?}"
        );
        assert_eq!(
            u.halo_bytes, 4,
            "partitions={partitions}: smooth reads 4 B each side: {u:?}"
        );
        let output = run
            .output_row
            .as_ref()
            .expect("the consumer output is placed");
        assert_eq!(
            output.layout,
            LayoutKind::Replica,
            "partitions={partitions}: the 2,048-B output must fit as a replica: {output:?}"
        );
        assert_eq!(output.bytes, HALO_LANES as u64, "output is the i8 buffer");
        // The consumer's own syncs are the difference from the snapshot taken
        // after fill, never the run total.
        let setup_syncs = all_sync_totals(Some(setup));
        let consumer_syncs = all_sync_totals(Some(span));
        let mut moved = std::collections::BTreeMap::new();
        for (kind, (count, bytes)) in &consumer_syncs {
            let (setup_count, setup_bytes) = setup_syncs[kind];
            if *count > setup_count || *bytes > setup_bytes {
                moved.insert(*kind, (count - setup_count, bytes - setup_bytes));
            }
        }
        assert_eq!(
            moved
                .get(&SpanSyncKind::HaloExchange)
                .map(|(_, bytes)| *bytes),
            Some(8 * u64::from(partitions - 1)),
            "partitions={partitions}: smooth exchanges halo bytes: {moved:?}"
        );
        assert!(
            !moved.contains_key(&SpanSyncKind::SlabGather),
            "partitions={partitions}: a local halo is not a gather: {moved:?}"
        );
        let (write_count, write_bytes) = moved
            .get(&SpanSyncKind::OwnWriteGather)
            .copied()
            .expect("split writes to the output replica must be gathered separately");
        assert!(write_count > 0 && write_bytes > 0);
        assert_eq!(
            moved.keys().copied().collect::<Vec<_>>(),
            vec![SpanSyncKind::OwnWriteGather, SpanSyncKind::HaloExchange],
            "partitions={partitions}: only the output replica's own writes accompany the halo: {moved:?}"
        );
        let (halo_count, halo_bytes) = *moved
            .get(&SpanSyncKind::HaloExchange)
            .unwrap_or_else(|| panic!("partitions={partitions}: no HaloExchange in {moved:?}"));
        assert!(halo_count > 0, "partitions={partitions}: {span:?}");
        let halo = 2 * u64::from(partitions - 1) * u.halo_bytes;
        assert!(
            halo_bytes <= halo,
            "partitions={partitions}: {halo_bytes} halo bytes exceed the {halo} bound"
        );
        assert_eq!(
            halo_bytes,
            8 * u64::from(partitions - 1),
            "partitions={partitions}: each interior edge moves both sides once"
        );
        let readback = run.after_readback.as_ref().expect("spanned stats");
        assert_eq!(
            sync_totals(readback, SpanSyncKind::SlabGather),
            sync_totals(span, SpanSyncKind::SlabGather),
            "partitions={partitions}: the host readback is outside the consumer dispatch"
        );
        assert_eq!(
            run.bytes, reference.bytes,
            "partitions={partitions}: smooth output differs from the one-partition run"
        );
    }
}

#[test]
fn rank1_halo_narrow_pin_gathers_u_and_matches_one_partition_reference() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    use faber_device_runtime::radix_device_core::runtime::{LayoutKind, SpanSyncKind};

    // The allocator holds every fake child roomy; only the plan's budget is tight.
    let tight = 8192;
    let reference = run_halo_sequence("pin", 1, 1 << 26, Some(tight));
    assert_eq!(reference.bytes.len(), HALO_LANES);
    for partitions in [2u32, 4u32] {
        let run = run_halo_sequence("pin", partitions, 1 << 26, Some(tight));
        let span = run
            .after_consumer
            .as_ref()
            .expect("spanned stats after pin");
        let setup = run.after_setup.as_ref().expect("spanned stats after fill");
        assert!(
            span.split_launches > setup.split_launches,
            "partitions={partitions}: pin must split: {span:?}"
        );
        assert_eq!(
            span.first_launches, 0,
            "partitions={partitions}: no launch ran whole on the first partition"
        );
        assert!(
            span.entries.iter().all(|entry| entry.fallback.is_none()),
            "partitions={partitions}: {:?}",
            span.entries
        );
        let u = run
            .u_row
            .as_ref()
            .expect("u is placed on the spanned device");
        assert_eq!(
            u.layout,
            LayoutKind::Slab,
            "partitions={partitions}: u must be a slab: {u:?}"
        );
        assert_eq!(
            u.bytes,
            (HALO_LANES * 4) as u64,
            "partitions={partitions}: the row is u's own backing: {u:?}"
        );
        assert_eq!(
            u.halo_bytes, 4,
            "partitions={partitions}: u keeps smooth's halo: {u:?}"
        );
        // Measured before the host readback, which gathers the same way.
        let (gathers_before, bytes_before) = sync_totals(setup, SpanSyncKind::SlabGather);
        let (gathers_after, bytes_after) = sync_totals(span, SpanSyncKind::SlabGather);
        assert!(
            gathers_after > gathers_before && bytes_after > bytes_before,
            "partitions={partitions}: pin's absolute u[0] read must gather: {span:?}"
        );
        assert_eq!(
            run.bytes, reference.bytes,
            "partitions={partitions}: pin output differs from the one-partition run"
        );
    }
}
