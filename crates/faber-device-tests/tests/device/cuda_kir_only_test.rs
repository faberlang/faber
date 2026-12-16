//! CUDA launches only through KIR (operator decision 2026-11-20): a kernel KIR does not take is
//! refused by name with its reason, before any launch, instead of running an old NVVM body.
//! Everything here runs on the fake CUDA driver; no GPU.

use super::*;
use crate::package::mir::{
    CpuDeviceShape, faber_mir_seams, open_device_session, session_dispatcher,
};
use faber_device_runtime::radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use faber_device_runtime::radix_device_cuda::{CudaDeviceInfo, CudaRuntime, FakeCudaDriver};
use std::path::{Path, PathBuf};

/// A fake CUDA device of compute capability `cc`: KIR's CUDA target needs 8.0 or newer.
fn fake_cuda_registry(cc: (u32, u32)) -> DeviceRegistry {
    fake_cuda_registry_with_warp(cc, 32)
}

fn fake_cuda_registry_with_warp(cc: (u32, u32), warp_size: u32) -> DeviceRegistry {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CudaRuntime::new(FakeCudaDriver::with_devices(
        vec![CudaDeviceInfo {
            ordinal: 0,
            name: "fake cuda".into(),
            uuid: "00000000-0000-0000-0000-000000000000".into(),
            total_bytes: 1 << 26,
            compute_capability: cc,
            sm_count: 48,
            max_threads_per_block: 1024,
            shared_memory_min_bytes: 49_152,
            shared_memory_max_bytes: 101_376,
            warp_size,
            integrated: false,
            driver_version: 13_030,
            degraded: None,
        }],
    ))));
    registry
}

/// An sm_80 device whose subgroup width does not meet the KIR target.
fn unadmitted_cuda_registry() -> DeviceRegistry {
    fake_cuda_registry_with_warp((8, 0), 16)
}

/// The PTX the fake driver reads entry signatures from: one entry, `ka`, over two pointers.
const PTX: &str = r"
.version 8.0
.target sm_80
.address_size 64
.visible .entry ka(
    .param .u64 a,
    .param .u64 b
)
{
    ret;
}
";

fn session(cc: (u32, u32)) -> DeviceSession {
    let mut registry = fake_cuda_registry(cc);
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        faber_device_runtime::radix_device_core::partition::MemoryBudget::new(1 << 24),
    )
    .expect("fake cuda session")
}

fn host_tensor(values: &[f64], shape: Vec<i64>) -> Value {
    let data = values.iter().map(|v| Value::Float(*v)).collect();
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, shape).expect("tensor"),
    )))
}

const KA: MirFunctionId = MirFunctionId(1);

/// A dispatcher on a CUDA session holding one elementwise kernel, `ka`, that KIR is not given.
fn dispatcher_with_one_kernel() -> Rc<RefCell<SessionKernelDispatcher>> {
    let mut types = TypeTable::new();
    let kernels = vec![receipt_unit(KA, "ka", &mut types)];
    SessionKernelDispatcher::new(session((8, 0)), PTX.as_bytes().to_vec(), kernels, &types)
        .expect("dispatcher")
}

use super::session_dispatch_fixture_test::receipt_unit;

#[test]
fn a_kernel_kir_does_not_take_fails_by_name_on_cuda_and_launches_nothing() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    let dispatcher = dispatcher_with_one_kernel();
    // The run route installs KIR's units on every CUDA session; none took `ka`.
    dispatcher
        .borrow_mut()
        .set_kir_units(crate::package::device::KirRowUnits::default());
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor(&[1.0; 4], vec![4])];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("a kernel without a KIR program is refused");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert_eq!(error.arg("kernel"), Some("ka"));
    assert_eq!(error.arg("refusal"), Some("kir_only"));
    assert_eq!(error.arg("device_class"), Some("cuda"));
    assert!(
        error
            .arg("reason")
            .is_some_and(|reason| reason.contains("no KIR recipe took this")),
        "the reason the old-path row carried: {:?}",
        error.arg("reason")
    );
    assert_eq!(error.exit_status(), 65, "capability refusal is EX_DATAERR");
    let receipt = dispatcher.borrow().receipt();
    assert_eq!(receipt.runtime.launch_count, 0, "nothing launched");
    assert!(receipt.launch_log.is_empty());
    assert!(receipt.old_path.is_empty(), "no old-path row: it never ran");
}

#[test]
fn a_form_kir_declined_is_the_refusal_reason() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    let dispatcher = dispatcher_with_one_kernel();
    let mut units = crate::package::device::KirRowUnits::default();
    units.not_yet.push((
        "ka".to_owned(),
        "a fused input".to_owned(),
        super::DeviceRefusalClass::NotYet,
    ));
    dispatcher.borrow_mut().set_kir_units(units);
    assert!(dispatcher.borrow().refused_kernels().contains_key(&KA));
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor(&[1.0; 4], vec![4])];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("refused");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED_NOT_YET);
    assert_eq!(error.arg("kernel"), Some("ka"));
    assert_eq!(error.arg("reason"), Some("a fused input"));
    assert_eq!(error.arg("refusal"), Some("kir_only"));
    assert_eq!(error.exit_status(), 65, "capability refusal is EX_DATAERR");
    assert_eq!(dispatcher.borrow().receipt().runtime.launch_count, 0);
}

fn config() -> radix::module::driver::Config {
    radix::module::driver::Config::default().with_target(radix::module::codegen::Target::MirClif)
}

/// Prepare the package at `input` and admit it on a fake CUDA session, as the run route does;
/// `check` sees the outcome of `session_dispatcher`.
fn admit<R>(
    input: &Path,
    args: &[&str],
    registry: DeviceRegistry,
    check: impl FnOnce(
        Result<crate::package::mir::SessionDispatcher, Vec<radix::module::diagnostics::Diagnostic>>,
    ) -> R,
) -> R {
    let mut host = radix_mir_values::BufferHost::with_argumenta(
        args.iter().map(|arg| (*arg).to_owned()).collect(),
    );
    let mut registry = registry;
    radix::program::mir::with_interpreted_bound_package_mir(
        &config(),
        input,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _, _| {
            let admitted = open_device_session(
                input,
                radix::program::mir::DeviceSelection::Cuda,
                &mut registry,
                CpuDeviceShape::default(),
            )?;
            Ok(check(session_dispatcher(
                input, admitted, lowered, validated,
            )))
        },
    )
    .expect("the package prepares")
}

fn assert_package_kir_admitted(name: &str, args: &[&str]) {
    let package = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join(name);
    admit(&package, args, fake_cuda_registry((8, 0)), |built| {
        let built = built.unwrap_or_else(|diagnostics| panic!("{diagnostics:?}"));
        let dispatcher = built.dispatcher.borrow();
        assert!(dispatcher.refused.is_empty(), "{:?}", dispatcher.refused);
        assert!(dispatcher.module.is_none());
    });
}

#[test]
fn a1_rungs_admits_on_cuda_kir_only() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    assert_package_kir_admitted("a1-rungs", &[]);
}

#[test]
fn a1_matmul_runtime_return_admits_on_cuda_kir_only() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    assert_package_kir_admitted("a1-matmul-runtime-return", &["3", "5", "7"]);
}

#[test]
fn c4_naming_admits_on_cuda_kir_only() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    assert_package_kir_admitted("c4-naming", &[]);
}

#[test]
fn c4_rank1_lane_admits_on_cuda_kir_only() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    assert_package_kir_admitted("c4-rank1-lane", &["8"]);
}

#[test]
fn c4_vector_gather_fault_admits_on_cuda_kir_only() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    assert_package_kir_admitted("c4-vector-gather-fault", &["0"]);
}

/// The `lane-local-tensor` reference case: a lane kernel with a per-lane
/// `mut tensor<f32, [M]>` accumulator lowers to KIR `PrivateArray` and
/// `Place::Private`, and KIR's PTX target takes it (`.local` array).
#[test]
fn lane_local_tensor_admits_on_cuda_kir() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    let case = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/kernel/lane-local-tensor/lane-local-tensor.fab");
    admit(&case, &[], fake_cuda_registry((8, 0)), |built| {
        let built = built.unwrap_or_else(|diagnostics| panic!("{diagnostics:?}"));
        let dispatcher = built.dispatcher.borrow();
        assert!(dispatcher.refused.is_empty(), "{:?}", dispatcher.refused);
        assert!(dispatcher.module.is_none());
        assert!(!dispatcher.kir.is_empty(), "KIR took the kernel");
    });
}

fn entry_for(name: &str, source: &str) -> PathBuf {
    let root =
        std::env::temp_dir().join(format!("faber-cuda-kir-only-{name}-{}", std::process::id()));
    std::fs::create_dir_all(root.join("src")).expect("temp dir");
    let entry = root.join("src").join("main.fab");
    std::fs::write(&entry, source).expect("write source");
    entry
}

const ELEMENTWISE: &str = r#"@ kernel
@ public { }
fn quadratum(tf32[2] x) → tf32[2] {
    return x ⊙ x
}

main {
    let list<f32> data ← [1.0, 2.0]
    let tensor<f32, [2]> t0 ← data ↦ tensor<f32, [2]>
    let tensor<f32, [2]> t1 ← quadratum(t0)
    print t1
}
"#;

#[test]
fn a_kernel_kir_takes_admits_on_cuda_with_no_old_body() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    let entry = entry_for("elementwise-admitted", ELEMENTWISE);
    admit(&entry, &[], fake_cuda_registry((8, 0)), |built| {
        let built = built.unwrap_or_else(|diagnostics| panic!("{diagnostics:?}"));
        let dispatcher = built.dispatcher.borrow();
        assert!(dispatcher.refused.is_empty(), "{:?}", dispatcher.refused);
        assert!(!dispatcher.kir.is_empty(), "KIR printed the kernel");
        assert!(
            dispatcher.module.is_none(),
            "no old emitter module: every kernel launches through KIR"
        );
    });
}

#[test]
fn a_reachable_kernel_kir_does_not_take_refuses_the_run_at_admission() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    let entry = entry_for("elementwise", ELEMENTWISE);
    admit(&entry, &[], unadmitted_cuda_registry(), |built| {
        let diagnostics = built
            .err()
            .expect("the run is refused before the session is built");
        let [refusal] = diagnostics.as_slice() else {
            panic!("one refusal: {diagnostics:?}");
        };
        assert_eq!(
            refusal.diagnostic_id,
            Some(radix::module::diagnostics::DiagnosticId::DeviceUnsupported)
        );
        assert!(crate::package::test_support::diagnostic_has_arg(
            refusal,
            "kernel",
            "quadratum"
        ));
        assert!(crate::package::test_support::diagnostic_has_arg(
            refusal, "refusal", "kir_only"
        ));
        let reason = refusal
            .args
            .iter()
            .find(|arg| arg.name == "reason")
            .map(|arg| arg.value.as_str())
            .expect("the refusal carries its reason");
        assert!(
            reason.contains("subgroup width 16"),
            "the reason is the device's: {reason}"
        );
        assert_eq!(
            crate::exit_status::status_for_run_diagnostics(&diagnostics),
            crate::exit_status::DATA_ERROR
        );
    });
}

#[test]
fn a_kernel_nothing_calls_does_not_refuse_the_run() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    // `cubus` is declared but main never reaches it; the kernel main calls is refused, so only
    // the reachable one is named.
    let source = format!(
        "{}\n@ kernel\n@ public {{ }}\nfn cubus(tf32[2] x) → tf32[2] {{\n    return x ⊙ x ⊙ x\n}}\n",
        ELEMENTWISE
    );
    let entry = entry_for("unreached", &source);
    admit(&entry, &[], unadmitted_cuda_registry(), |built| {
        let diagnostics = built.err().expect("quadratum is reached and refused");
        assert_eq!(diagnostics.len(), 1, "{diagnostics:?}");
        // One refusal names the kernel main reaches; `cubus` is not in it.
        assert!(crate::package::test_support::diagnostic_has_arg(
            &diagnostics[0],
            "kernel",
            "quadratum"
        ));
    });
}

const STREAM_LANE: &str = r#"@ public
kernel copy_lanes(tensor<f32, [8192]> src, mut tensor<f32, [8192]> dst) → void {
    for from src at [i] thread lane let v {
        dst[[i]] ← v + 1.0
    }
}

main {
    mut tensor<f32, [8192]> src ← tf32[8192] {}
    mut tensor<f32, [8192]> dst ← tf32[8192] {}
    copy_lanes(src, mut dst)
}
"#;

/// A streamed call needs the class to state its lane window even when the
/// session has one partition; the plain CUDA image states none and the call
/// falls back with `lane_range_absent`.
#[test]
fn a_streamed_lane_call_on_cuda_states_its_lane_window() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    let entry = entry_for("stream-window", STREAM_LANE);
    let mut host = radix_mir_values::BufferHost::with_argumenta(Vec::new());
    let mut registry = fake_cuda_registry((8, 0));
    radix::program::mir::with_interpreted_bound_package_mir(
        &config(),
        &entry,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _, _| {
            let mut admitted = open_device_session(
                &entry,
                radix::program::mir::DeviceSelection::Cuda,
                &mut registry,
                CpuDeviceShape::default(),
            )?;
            admitted.stream_chunk_bytes = std::num::NonZeroU64::new(4096);
            let built = session_dispatcher(&entry, admitted, lowered, validated)?;
            let dispatcher = built.dispatcher;
            let function = *dispatcher
                .borrow()
                .kernels
                .keys()
                .next()
                .expect("the lane kernel");
            let hook: ResidencyHook = dispatcher.clone();
            let values: Vec<f32> = (0..8192).map(|v| v as f32).collect();
            let mut args = [
                Value::Tensor(Rc::new(RefCell::new(
                    TensorValue::try_contiguous_typed(
                        radix_mir_values::dense::DenseStorage::F32(values),
                        vec![8192],
                    )
                    .expect("source tensor"),
                ))),
                Value::Tensor(Rc::new(RefCell::new(
                    TensorValue::try_contiguous_typed(
                        radix_mir_values::dense::DenseStorage::F32(vec![0.0; 8192]),
                        vec![8192],
                    )
                    .expect("destination tensor"),
                ))),
            ];
            {
                let d = dispatcher.borrow();
                let binding = &d.kernels.get(&function).expect("lane kernel binding")[0];
                match d.stream_decision(&binding.unit, &binding.kinds, &args, &[], None) {
                    super::stream_dispatch::StreamDecision::Stream {
                        op: faber_device_runtime::radix_device_core::runtime::PartitionOperation::Lanes { bindings, .. },
                        ..
                    } => {
                        assert_eq!(bindings.len(), 2, "{bindings:?}");
                        assert!(
                            bindings
                                .iter()
                                .all(|binding| binding.origin_argument.is_some()),
                            "every windowed binding must carry a KIR SlabOrigin word: {bindings:?}"
                        );
                    }
                    other => panic!("expected Stream decision with SlabOrigin words: {other:?}"),
                }
            }
            hook.borrow_mut()
                .dispatch(function, &mut args, Span::default())
                .expect("a streamed lane call launches on CUDA");
            assert_eq!(dispatcher.borrow().transfers().uploads, 0);
            let Value::Tensor(dst) = &args[1] else {
                panic!("destination tensor");
            };
            let (token, current) = dst
                .borrow()
                .device_residency()
                .expect("streamed mut tensor carries residency token");
            assert!(!current, "streamed mut tensor stays host-authoritative");
            assert!(matches!(
                dispatcher.borrow().residency.get_resolved(token.0),
                Some((_, super::Residency::Streamed(_)))
            ));
            let receipt = dispatcher.borrow().receipt();
            assert!(receipt.stream.fallbacks.is_empty(), "{receipt:?}");
            assert!(receipt.stream.launches > 0, "{receipt:?}");
            assert!(receipt.stream.chunks > 1, "{receipt:?}");
            assert_eq!(receipt.stream.chunk_bytes, 4096, "{receipt:?}");
            Ok(())
        },
    )
    .expect("the package prepares");
}

#[test]
fn a_program_whose_kernels_are_all_kir_admits_and_launches_on_cuda() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-lane-copy");
    let mut host =
        radix_mir_values::BufferHost::with_argumenta(vec!["4".to_owned(), "6".to_owned()]);
    let mut registry = fake_cuda_registry((8, 0));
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
                CpuDeviceShape::default(),
            )?;
            let built = session_dispatcher(&package, admitted, lowered, validated)?;
            let dispatcher = built.dispatcher;
            assert!(dispatcher.borrow().refused.is_empty());
            let function = *dispatcher
                .borrow()
                .kernels
                .keys()
                .next()
                .expect("the lane copy kernel");
            let hook: ResidencyHook = dispatcher.clone();
            let values: Vec<f64> = (0..24).map(f64::from).collect();
            let mut args = [
                host_tensor(&values, vec![4, 6]),
                host_tensor(&[0.0; 24], vec![4, 6]),
            ];
            hook.borrow_mut()
                .dispatch(function, &mut args, Span::default())
                .expect("a KIR kernel launches on CUDA");
            {
                let d = dispatcher.borrow();
                assert!(d.kir.iter().any(|(entry, classes)| {
                    let Some(counts) = d.kir_launches.get(entry) else { return false };
                    classes.iter().zip(counts).any(|(class, count)| *count > 0 &&
                        class.record.stages.iter().flat_map(|stage| &stage.bindings)
                            .any(|binding| matches!(&binding.source, radix_kir::BindingSource::Constants(block) if block.size > 8)))
                }), "the launched class must bind a block wider than a pointer");
            }
            let receipt = dispatcher.borrow().receipt();
            assert!(receipt.kir_stage_launches > 0, "{receipt:?}");
            assert!(receipt.old_path.is_empty(), "{:?}", receipt.old_path);
            Ok(())
        },
    )
    .expect("the package prepares and runs");
}
