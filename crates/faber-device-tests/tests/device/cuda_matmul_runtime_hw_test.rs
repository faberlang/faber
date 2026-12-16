//! Runtime-extent CUDA matmul against the in-process CPU oracle.
//!
//! Uses the acceptance package at several shapes that select the `OneRow`,
//! GEMV, and tiled launch paths. The numerical proof needs a device, so it
//! skips when CUDA is not enumerated; setting `FABER_REQUIRE_CUDA` turns that
//! skip into a failure, so a missing receipt cannot pass for a run.
//!
//! The launch ABI and the pre-launch shape rule need no device: the fake CUDA
//! driver parses the entry signatures from the committed PTX and validates
//! every launch argument against them, so
//! [`cuda_abi_binds_extents_by_buffer_and_refuses_malformed_shapes_before_launch`]
//! proves the production dispatcher setup and the zero-launch rejection on any
//! host.

use super::SessionKernelDispatcher;
use crate::package::clif_device::test_support::{
    ClifTestTarget, request, run_cpu_oracle, run_package,
};
use crate::package::device::{DeviceImageBackend, device_image_for_lowered};
use crate::package::mir::{faber_mir_seams, system_device_registry};
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use faber_device_runtime::radix_device_core::session::DeviceSession;
use faber_device_runtime::radix_device_cuda::{CudaDeviceInfo, CudaRuntime, FakeCudaDriver};
use radix::module::codegen::Target;
use radix::module::driver::Config;
use radix_mir::MirKernelShaderStage;
use radix_mir_values::BufferHost;
use radix_mir_values::Value;
use radix_mir_values::kernel_dispatch::KernelDispatcher;
use radix_mir_values::value::TensorValue;
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

fn acceptance_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/a1-matmul-runtime")
}

fn open_cuda_session() -> Option<DeviceSession> {
    let mut registry = system_device_registry();
    DeviceSession::open(
        &mut registry,
        DeviceSelection::from_spelling("cuda").expect("cuda selection"),
        MemoryBudget::new(1 << 30),
    )
    .ok()
}

/// Run the package at `input` on the physical CUDA device.
fn run_on_cuda(
    input: &Path,
    args: &[&str],
) -> (
    Vec<String>,
    faber_device_runtime::radix_device_core::runtime::RuntimeStats,
) {
    let run = run_package(request(input, ClifTestTarget::Cuda, args));
    assert_eq!(run.exit_status, 0, "CUDA run failed: {}", run.stderr);
    let stats = run
        .runtime_receipt
        .as_ref()
        .expect("CUDA run emitted runtime receipt")
        .to_runtime_stats();
    (run.stdout_lines, stats)
}

/// CPU device oracle.
fn run_on_cpu(input: &Path, args: &[&str]) -> Vec<String> {
    run_cpu_oracle(input, args)
}

fn zero_matrix(rows: usize, columns: usize) -> Value {
    let values = (0..rows * columns).map(|_| Value::Float(0.0)).collect();
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(values, vec![rows as i64, columns as i64])
            .expect("contiguous matrix"),
    )))
}

/// The same runtime-matmul package with a caller-supplied bad operand shape:
/// the dispatcher's rule-11 check must refuse it before encoding a launch.
fn assert_inner_dimension_mismatch_is_rejected(session: DeviceSession) {
    let package = acceptance_package();
    let config = Config::default().with_target(Target::MirClif);
    let mut host = BufferHost::with_argumenta(vec!["3".to_owned(), "5".to_owned(), "7".to_owned()]);
    radix::program::mir::with_interpreted_bound_package_mir(
        &config,
        &package,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _exit_code, _host| {
            let (image, omitted, _timing) =
                device_image_for_lowered(lowered, DeviceImageBackend::Cuda, None)?;
            assert!(
                !image.kernels.is_empty(),
                "runtime matmul must lower: {omitted:?}"
            );
            let function = image.kernels.first().expect("matmul kernel").0;
            assert!(
                validated
                    .program()
                    .functions
                    .iter()
                    .any(|item| item.id == function
                        && item.shader_stage == Some(MirKernelShaderStage::Compute))
            );
            let extents = image.extents;
            let genus_layouts = image.genus_layouts;
            let dispatcher = SessionKernelDispatcher::new(
                session,
                image.artifact,
                image.kernels.into_iter().map(|(_, unit)| unit).collect(),
                validated.validation().types.as_table(),
            )
            .expect("CUDA dispatcher");
            dispatcher.borrow_mut().set_scalars_by_buffer(true);
            dispatcher.borrow_mut().set_extents(extents);
            dispatcher.borrow_mut().set_genus_layouts(
                genus_layouts,
                validated
                    .validation()
                    .interner
                    .as_interner()
                    .expect("interner context")
                    .clone(),
            );

            let mut args = [zero_matrix(3, 5), zero_matrix(4, 7), zero_matrix(3, 7)];
            let error = dispatcher
                .borrow_mut()
                .dispatch(function, &mut args, radix::module::lexer::Span::default())
                .expect_err("a K-mismatched call must fail before launch");
            assert_eq!(error.issue, "E_INVALID_ARGS");
            assert_eq!(error.arg("code"), Some("E_INVALID_ARGS"));
            assert_eq!(
                error.arg("shape_issue"),
                Some("matmul_inner_dimension_mismatch")
            );
            assert_eq!(dispatcher.borrow().launch_log(), []);
            assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 0);
            Ok(())
        },
    )
    .unwrap_or_else(|diagnostics| panic!("lower: {diagnostics:?}"));
}

/// A CUDA session over the sequencing driver: no device is needed, and the
/// driver still validates each launch argument against the entry signature it
/// parsed out of the committed PTX image.
fn fake_cuda_session() -> DeviceSession {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CudaRuntime::new(FakeCudaDriver::with_devices(
        vec![CudaDeviceInfo {
            ordinal: 0,
            name: "fake".into(),
            uuid: "00000000-0000-0000-0000-000000000000".into(),
            total_bytes: 1 << 34,
            compute_capability: (12, 0),
            sm_count: 48,
            max_threads_per_block: 1024,
            shared_memory_min_bytes: 49_152,
            shared_memory_max_bytes: 101_376,
            warp_size: 32,
            integrated: false,
            driver_version: 13_030,
            degraded: None,
        }],
    ))));
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(1 << 34),
    )
    .expect("fake cuda session")
}

/// The device-free half of the hardware receipt: the production dispatcher
/// setup binds the run-time extents as count-one device buffers, so the
/// driver accepts the launch (its entry signature came from the committed
/// PTX), and a malformed operand pair is refused by rule 11 with zero
/// launches and no fallback.
#[test]
fn cuda_abi_binds_extents_by_buffer_and_refuses_malformed_shapes_before_launch() {
    let package = acceptance_package();
    let config = Config::default().with_target(Target::MirClif);
    let mut host = BufferHost::with_argumenta(vec!["3".to_owned(), "5".to_owned(), "7".to_owned()]);
    radix::program::mir::with_interpreted_bound_package_mir(
        &config,
        &package,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _exit_code, _host| {
            let (image, omitted, _timing) =
                device_image_for_lowered(lowered, DeviceImageBackend::Cuda, None)?;
            assert!(
                !image.kernels.is_empty(),
                "runtime matmul must lower: {omitted:?}"
            );
            let (function, entry) = image
                .kernels
                .first()
                .map(|(function, unit)| (*function, unit.entry.clone()))
                .expect("matmul kernel");
            let extents = image.extents;
            let genus_layouts = image.genus_layouts;
            let dispatcher = SessionKernelDispatcher::new(
                fake_cuda_session(),
                image.artifact,
                image.kernels.into_iter().map(|(_, unit)| unit).collect(),
                validated.validation().types.as_table(),
            )
            .expect("CUDA dispatcher");
            dispatcher.borrow_mut().set_scalars_by_buffer(true);
            dispatcher.borrow_mut().set_extents(extents);
            dispatcher.borrow_mut().set_genus_layouts(
                genus_layouts,
                validated
                    .validation()
                    .interner
                    .as_interner()
                    .expect("interner context")
                    .clone(),
            );

            // Malformed: left is `[3, 5]`, right `[4, 7]`, output `[3, 7]`.
            let mut malformed = [zero_matrix(3, 5), zero_matrix(4, 7), zero_matrix(3, 7)];
            let error = dispatcher
                .borrow_mut()
                .dispatch(
                    function,
                    &mut malformed,
                    radix::module::lexer::Span::default(),
                )
                .expect_err("a K-mismatched call must fail before launch");
            assert_eq!(error.issue, "E_INVALID_ARGS");
            assert_eq!(
                error.arg("shape_issue"),
                Some("matmul_inner_dimension_mismatch")
            );
            assert!(
                dispatcher.borrow().launch_log().is_empty(),
                "a malformed shape must not launch"
            );
            assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 0);

            // Well formed: `3x5` by `5x7`. The driver accepting the launch is
            // the ABI proof: the entry's extent parameters are pointers, so an
            // inline scalar would be refused by width. `n = 7` is not a
            // simdgroup multiple, so this is the scalar tiled class, whose
            // entry keeps the unit's own name.
            let mut well_formed = [zero_matrix(3, 5), zero_matrix(5, 7), zero_matrix(3, 7)];
            dispatcher
                .borrow_mut()
                .dispatch(
                    function,
                    &mut well_formed,
                    radix::module::lexer::Span::default(),
                )
                .expect("a well-formed runtime matmul launches");
            let launches = dispatcher.borrow().launch_log().to_vec();
            assert_eq!(launches.len(), 1, "one launch per call: {launches:?}");
            assert_eq!(launches[0].0, entry, "3x5x7 is the scalar tiled class");
            assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 1);
            Ok(())
        },
    )
    .unwrap_or_else(|diagnostics| panic!("lower: {diagnostics:?}"));
}

/// `FABER_REQUIRE_CUDA` makes a missing device a failure: an audit receipt
/// must come from a run, never from the skip.
fn cuda_required() -> bool {
    std::env::var_os("FABER_REQUIRE_CUDA").is_some()
}

#[test]
fn cuda_runtime_matmul_extents_match_the_cpu_oracle() {
    let Some(_probe) = open_cuda_session() else {
        assert!(
            !cuda_required(),
            "FABER_REQUIRE_CUDA is set but no CUDA device was enumerated"
        );
        eprintln!("no CUDA device: skipped");
        return;
    };
    drop(_probe);
    let package = acceptance_package();
    let shapes = [
        [1, 65, 33],
        [1, 960, 960],
        [16, 8, 1],
        [5, 7, 1],
        [3, 5, 7],
        [37, 65, 31],
        [36, 64, 52],
    ];
    for [m, k, n] in shapes {
        let (ms, ks, ns) = (m.to_string(), k.to_string(), n.to_string());
        let args = [ms.as_str(), ks.as_str(), ns.as_str()];
        let cpu = run_on_cpu(&package, &args);
        assert_eq!(cpu.len(), m * n, "cpu oracle output count for {m}x{k}x{n}");
        let (cuda, stats) = run_on_cuda(&package, &args);
        // A receipt has to show the device ran the call: a host-side fallback
        // would still match the oracle but record no launch.
        assert_eq!(
            stats.gpu_launch_count, 1,
            "one CUDA launch for {m}x{k}x{n}, no fallback"
        );
        assert_eq!(cuda.len(), cpu.len(), "CUDA output count for {m}x{k}x{n}");
        for (index, (got_line, want_line)) in cuda.iter().zip(&cpu).enumerate() {
            let got: f64 = got_line
                .parse()
                .unwrap_or_else(|_| panic!("line {index}: {got_line:?} is not a number"));
            let want: f64 = want_line
                .parse()
                .unwrap_or_else(|_| panic!("line {index}: {want_line:?} is not a number"));
            assert!(
                (got - want).abs() <= 1e-5 + 1e-4 * want.abs(),
                "line {index}: CUDA {got} vs CPU oracle {want} at {m}x{k}x{n}"
            );
        }
    }
    assert_inner_dimension_mismatch_is_rejected(
        open_cuda_session().expect("CUDA device remains available for malformed-shape check"),
    );
}
