//! Fake-CUDA proof for `c4-gemv-slab`: a direct GEMV kernel whose weight
//! (`64 x 64 f32`, 16384 B) exceeds a single fake GPU's per-partition budget
//! (`total_bytes = 16384`), so `N=1` refuses while `N=2` and `N=4` hold the
//! weight as an owned row slab, split workgroups across partitions, and match
//! the `N=1` large-budget reference byte-for-byte.

use super::*;
use crate::package::mir::{
    CpuDeviceShape, faber_mir_seams, open_device_session, session_dispatcher,
};
use faber_device_runtime::radix_device_core::error::E_DEVICE_OUT_OF_MEMORY;
use faber_device_runtime::radix_device_core::registry::DeviceRegistry;
use faber_device_runtime::radix_device_core::runtime::{
    DeviceRuntime, LayoutKind, SpanStats, SpanSyncKind,
};
use faber_device_runtime::radix_device_core::span::SpanningRuntime;
use faber_device_runtime::radix_device_cuda::{CudaDeviceInfo, CudaRuntime, FakeCudaDriver};
use radix_mir_values::dense::DenseStorage;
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

/// A registry whose CUDA runtime spans `devices` fake GPUs, each with `total_bytes`.
fn multi_gpu_registry(devices: u32, total_bytes: u64) -> DeviceRegistry {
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

fn host_f32_tensor(values: Vec<f32>, shape: Vec<i64>) -> Value {
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(DenseStorage::F32(values), shape).expect("f32 tensor"),
    )))
}

fn config() -> radix::module::driver::Config {
    radix::module::driver::Config::default().with_target(radix::module::codegen::Target::MirClif)
}

fn gemv_inputs() -> [Value; 3] {
    let mut w = Vec::with_capacity(64 * 64);
    for r in 0..64i32 {
        for c in 0..64i32 {
            w.push(((r * 7 + c * 3) % 11 - 5) as f32);
        }
    }
    let mut x = Vec::with_capacity(64);
    for c in 0..64i32 {
        x.push((c % 7 - 3) as f32);
    }
    let y = vec![0.0f32; 64];
    [
        host_f32_tensor(w, vec![64, 64]),
        host_f32_tensor(x, vec![64]),
        host_f32_tensor(y, vec![64]),
    ]
}

fn f32_output_bytes(value: &Value) -> Vec<[u8; 4]> {
    let Value::Tensor(out) = value else {
        panic!("expected output tensor");
    };
    out.borrow()
        .data
        .to_values()
        .into_iter()
        .map(|v| match v {
            Value::Float(f) => (f as f32).to_le_bytes(),
            other => panic!("expected f32 float value, got {other:?}"),
        })
        .collect()
}

#[derive(Debug)]
struct GemvRun {
    output_bytes: Vec<[u8; 4]>,
    kir_stage_launches: u64,
    old_path_empty: bool,
    span: Option<SpanStats>,
}

#[derive(Debug)]
#[allow(dead_code)]
enum GemvError {
    Package(Vec<radix::module::diagnostics::Diagnostic>),
    Dispatch(RunnerError),
}

fn try_run_gemv(partitions: u32, total_bytes: u64) -> Result<GemvRun, GemvError> {
    let mut inputs = gemv_inputs();
    let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-gemv-slab");
    let mut host = radix_mir_values::BufferHost::with_argumenta(Vec::new());
    let mut registry = multi_gpu_registry(partitions, total_bytes);
    let mut result = None;
    let mut dispatch_err = None;
    let outcome = radix::program::mir::with_interpreted_bound_package_mir(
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
                .expect("the gemv kernel");
            let hook: ResidencyHook = dispatcher.clone();
            if let Err(err) = hook
                .borrow_mut()
                .dispatch(function, &mut inputs, Span::default())
            {
                dispatch_err = Some(err);
                return Ok(());
            }
            let receipt = dispatcher.borrow().receipt();
            result = Some((
                receipt.kir_stage_launches,
                receipt.old_path.is_empty(),
                receipt.runtime.span,
            ));
            Ok(())
        },
    );
    if let Err(err) = outcome {
        return Err(GemvError::Package(err));
    }
    if let Some(err) = dispatch_err {
        return Err(GemvError::Dispatch(err));
    }
    let (kir_stage_launches, old_path_empty, span) = result.expect("receipt captured");
    Ok(GemvRun {
        output_bytes: f32_output_bytes(&inputs[2]),
        kir_stage_launches,
        old_path_empty,
        span,
    })
}

/// Fake-CUDA proof for `c4-gemv-slab`:
/// - `N=1` under `total_bytes = 16384` refuses because the 16384 B weight exceeds
///   the single-partition budget.
/// - `N=2` and `N=4` under `total_bytes = 16384` succeed, split workgroups
///   across partitions through KIR, place the weight (`16384 B`) as
///   `LayoutKind::Slab` (axis 0, equal shares) and the small `256 B` vector and
///   output as `LayoutKind::Replica`, avoid `SlabGather`, and match the `N=1`
///   large-budget reference byte-for-byte.
#[test]
fn spanned_gemv_slab_matches_one_partition_reference_at_two_and_four_partitions() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    // Reference on N=1 with generous budget (1 MiB).
    let reference = try_run_gemv(1, 1 << 20).expect("N=1 large-budget reference succeeds");
    assert!(reference.kir_stage_launches > 0);
    assert!(reference.old_path_empty);

    // Weight is 64 * 64 * 4 = 16384 B. With total_bytes = 16384 B, the derived
    // per-partition budget (~14742 B) is smaller than the weight alone, so N=1
    // refuses while N=2 (sum ~29484 B) and N=4 (sum ~58968 B) hold the weight
    // and output as owned row slabs.
    let single_tight = try_run_gemv(1, 16_384);
    let err = match single_tight {
        Err(GemvError::Dispatch(err)) => err,
        other => panic!("N=1 under tight 16384 B budget must refuse at dispatch: got {other:?}"),
    };
    assert_eq!(err.issue, E_DEVICE_OUT_OF_MEMORY, "{err:?}");

    for partitions in [2u32, 4u32] {
        let run = try_run_gemv(partitions, 16_384)
            .unwrap_or_else(|err| panic!("partitions={partitions} failed: {err:?}"));
        assert!(
            run.kir_stage_launches > 0,
            "partitions={partitions}: expected KIR launches"
        );
        assert!(
            run.old_path_empty,
            "partitions={partitions}: expected no old-path launches"
        );

        let span = run.span.expect("spanned stats");
        assert!(
            span.split_launches > 0,
            "partitions={partitions}: expected split launches: {span:?}"
        );
        assert_eq!(
            span.first_launches, 0,
            "partitions={partitions}: expected no first-partition fallback launches: {span:?}"
        );
        assert!(
            span.entries.iter().all(|entry| entry.fallback.is_none()),
            "partitions={partitions}: unexpected fallback: {:?}",
            span.entries
        );

        // Placement verdicts: weight (16384 B) is an axis-0 Slab split evenly
        // across partitions; vector x (256 B) and output y (256 B, fitting the
        // per-partition budget) are Replicas.
        let expected_share = 16_384 / u64::from(partitions);
        assert!(
            span.placement.iter().any(|row| {
                row.bytes == 16_384
                    && row.layout == LayoutKind::Slab
                    && row.axis == Some(0)
                    && row.shares == vec![expected_share; partitions as usize]
            }),
            "partitions={partitions}: expected 16384 B weight to be equal-share axis-0 Slab in {:?}",
            span.placement
        );
        let replica_256_count = span
            .placement
            .iter()
            .filter(|row| row.bytes == 256 && row.layout == LayoutKind::Replica)
            .count();
        assert_eq!(
            replica_256_count, 2,
            "partitions={partitions}: expected vector x and output y (256 B each) to be Replica in {:?}",
            span.placement
        );

        // Weight slab is read directly by its owning partition without SlabGather;
        // split workgroup launch all-gathers the 256 B output via PartialsAllGather.
        assert!(
            span.syncs
                .iter()
                .all(|sync| sync.kind != SpanSyncKind::SlabGather),
            "partitions={partitions}: slab weight must not trigger SlabGather: {:?}",
            span.syncs
        );
        let expected_gather_bytes = 256 * u64::from(partitions - 1);
        assert!(
            span.syncs.iter().any(|sync| {
                sync.kind == SpanSyncKind::PartialsAllGather
                    && sync.count > 0
                    && sync.bytes == expected_gather_bytes
            }),
            "partitions={partitions}: expected PartialsAllGather ({expected_gather_bytes} B) for output y: {:?}",
            span.syncs
        );

        assert_eq!(
            run.output_bytes, reference.output_bytes,
            "partitions={partitions}: output bytes mismatch"
        );
    }
}
