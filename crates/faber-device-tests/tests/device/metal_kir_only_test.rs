//! Metal launches only through KIR (operator decision 2026-11-20): a kernel KIR does not take
//! is refused by name with its reason, before any launch, instead of running an old Metal body.
//! Everything here runs on the fake Metal driver; no hardware.

use super::*;
use crate::package::mir::{
    CpuDeviceShape, faber_mir_seams, open_device_session, session_dispatcher,
};
use faber_device_runtime::radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use faber_device_runtime::radix_device_metal::{FakeMetalDriver, MetalDeviceInfo, MetalRuntime};
use std::path::{Path, PathBuf};

/// A fake Metal device with KIR's Metal target: Apple's subgroup width and workgroup memory.
fn fake_metal_registry() -> DeviceRegistry {
    fake_metal_registry_with_width(32)
}

fn fake_metal_registry_with_width(collective_width: u32) -> DeviceRegistry {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(MetalRuntime::new(FakeMetalDriver::with_devices(
        vec![MetalDeviceInfo {
            name: "fake metal".into(),
            registry_id: 77,
            api_total_bytes: 96_000_000,
            max_threads_per_workgroup: 768,
            workgroup_shared_memory_min_bytes: 32_768,
            workgroup_shared_memory_max_bytes: 32_768,
            collective_width,
            unified_memory: false,
            macos_major: 0,
            apple_gpu_family: 0,
        }],
    ))));
    registry
}

fn session() -> DeviceSession {
    let mut registry = fake_metal_registry();
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        faber_device_runtime::radix_device_core::partition::MemoryBudget::new(4096),
    )
    .expect("fake metal session")
}

fn host_tensor(values: &[f64], shape: Vec<i64>) -> Value {
    let data = values.iter().map(|v| Value::Float(*v)).collect();
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, shape).expect("tensor"),
    )))
}

const KA: MirFunctionId = MirFunctionId(1);

/// A dispatcher on a Metal session holding one elementwise kernel, `ka`, that KIR is not given.
fn dispatcher_with_one_kernel() -> Rc<RefCell<SessionKernelDispatcher>> {
    let mut types = TypeTable::new();
    let kernels = vec![receipt_unit(KA, "ka", &mut types)];
    SessionKernelDispatcher::new(session(), b"kernel void ka() {}".to_vec(), kernels, &types)
        .expect("dispatcher")
}

use super::session_dispatch_fixture_test::receipt_unit;

#[test]
fn a_kernel_kir_does_not_take_fails_by_name_on_metal_and_launches_nothing() {
    let dispatcher = dispatcher_with_one_kernel();
    // The run route installs KIR's units on every Metal session; none took `ka`.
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
    assert_eq!(error.arg("device_class"), Some("metal"));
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

#[test]
fn the_other_devices_keep_their_old_path() {
    // The same dispatcher without Metal's installation of KIR units still launches the old body:
    // the CPU, CUDA and AMD paths are unchanged.
    let dispatcher = dispatcher_with_one_kernel();
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor(&[1.0; 4], vec![4])];
    hook.borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("the old path still runs where it is not cut");
    assert_eq!(dispatcher.borrow().receipt().old_path.len(), 1);
}

fn config() -> radix::module::driver::Config {
    radix::module::driver::Config::default().with_target(radix::module::codegen::Target::MirClif)
}

/// Prepare the package at `input` and admit it on a fake Metal session, as the run route does;
/// `check` sees the outcome of `session_dispatcher`.
fn admit<R>(
    input: &Path,
    registry: DeviceRegistry,
    check: impl FnOnce(
        Result<crate::package::mir::SessionDispatcher, Vec<radix::module::diagnostics::Diagnostic>>,
    ) -> R,
) -> R {
    let mut host = radix_mir_values::BufferHost::default();
    let mut registry = registry;
    radix::program::mir::with_interpreted_bound_package_mir(
        &config(),
        input,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _, _| {
            let admitted = open_device_session(
                input,
                radix::program::mir::DeviceSelection::Metal,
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

fn entry_for(name: &str, source: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "faber-metal-kir-only-{name}-{}",
        std::process::id()
    ));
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

/// Thirty-two lane kernels in one image, none launched by `main`: the
/// session must compile only the class modules its calls select.
fn thirty_two_kernels() -> String {
    let mut source = String::from("+++ faber\n");
    for index in 0..32 {
        source.push_str(&format!(
            "@ public\nkernel copy{index}<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [H, W]> dst) → void {{\n    for from src at [i, j] thread lane let v {{\n        dst[[i, j]] ← v\n    }}\n}}\n\n"
        ));
    }
    source.push_str(
        "main {\n    let tensor<f32, [4, 6]> src ← tf32[4, 6] {}\n    mut tensor<f32, [4, 6]> dst ← tf32[4, 6] {}\n",
    );
    for index in 0..32 {
        source.push_str(&format!("    copy{index}(src, mut dst)\n"));
    }
    source.push_str("}\n");
    source
}

#[test]
fn a_class_module_compiles_only_at_its_first_selection() {
    let entry = entry_for("lazy-class-modules", &thirty_two_kernels());
    admit(&entry, fake_metal_registry(), |built| {
        let built = built.unwrap_or_else(|diagnostics| panic!("{diagnostics:?}"));
        let dispatcher = built.dispatcher;
        assert_eq!(
            dispatcher.borrow().runtime_stats().live_modules,
            0,
            "opening the session compiles no class module"
        );
        let mut functions: Vec<MirFunctionId> =
            dispatcher.borrow().kernels.keys().copied().collect();
        functions.sort();
        assert_eq!(
            functions.len(),
            32,
            "the image carries all thirty-two kernels"
        );
        let values: Vec<f64> = (0..24).map(f64::from).collect();
        for function in functions.iter().copied().take(3) {
            let hook: ResidencyHook = dispatcher.clone();
            let mut args = [
                host_tensor(&values, vec![4, 6]),
                host_tensor(&[0.0; 24], vec![4, 6]),
            ];
            hook.borrow_mut()
                .dispatch(function, &mut args, Span::default())
                .expect("a selected class launches");
        }
        assert_eq!(
            dispatcher.borrow().runtime_stats().live_modules,
            3,
            "three selected classes compiled three modules"
        );
        // Selecting a class already compiled reuses its module.
        let hook: ResidencyHook = dispatcher.clone();
        let mut args = [
            host_tensor(&values, vec![4, 6]),
            host_tensor(&[0.0; 24], vec![4, 6]),
        ];
        hook.borrow_mut()
            .dispatch(functions[0], &mut args, Span::default())
            .expect("the first class launches again");
        assert_eq!(dispatcher.borrow().runtime_stats().live_modules, 3);
        Ok::<(), Vec<radix::module::diagnostics::Diagnostic>>(())
    })
    .expect("the checks pass");
}

/// The subgroup width of a device KIR's Metal target does not admit (Apple GPUs are 32 wide).
///
/// The refusal is the device's, whatever the kernel: KIR has no target for it, so every kernel
/// is one KIR does not take, and none falls back to an old Metal body. Which kernel forms KIR
/// lowers changes as the lowering grows; the absence of a target does not.
const UNADMITTED_WIDTH: u32 = 16;

#[test]
fn a_kernel_kir_takes_admits_on_metal() {
    let entry = entry_for("elementwise-admitted", ELEMENTWISE);
    admit(&entry, fake_metal_registry(), |built| {
        let built = built.unwrap_or_else(|diagnostics| panic!("{diagnostics:?}"));
        assert!(built.dispatcher.borrow().refused.is_empty());
    });
}

/// The `lane-local-tensor` reference case: a lane kernel with a per-lane
/// `mut tensor<f32, [M]>` accumulator lowers to KIR `PrivateArray` and
/// `Place::Private`, and KIR's Metal target takes it (`thread`-scope array).
#[test]
fn lane_local_tensor_admits_on_metal_kir() {
    let case = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/kernel/lane-local-tensor/lane-local-tensor.fab");
    admit(&case, fake_metal_registry(), |built| {
        let built = built.unwrap_or_else(|diagnostics| panic!("{diagnostics:?}"));
        let dispatcher = built.dispatcher.borrow();
        assert!(dispatcher.refused.is_empty(), "{:?}", dispatcher.refused);
        assert_eq!(dispatcher.kernels.len(), 1, "one kernel");
        assert!(!dispatcher.kir.is_empty(), "KIR took the kernel");
    });
}

#[test]
fn a_reachable_kernel_kir_does_not_take_refuses_the_run_at_admission() {
    let entry = entry_for("elementwise", ELEMENTWISE);
    admit(
        &entry,
        fake_metal_registry_with_width(UNADMITTED_WIDTH),
        |built| {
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
            // A kernel the image already owns is refused as "cannot launch through KIR"; one KIR
            // never took is refused as "launches only through KIR". Either way it names KIR.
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
        },
    );
}

#[test]
fn a_kernel_nothing_calls_does_not_refuse_the_run() {
    // `cubus` is declared but main never reaches it; the kernel main calls is refused, so only
    // the reachable one is named.
    let source = format!(
        "{}\n@ kernel\n@ public {{ }}\nfn cubus(tf32[2] x) → tf32[2] {{\n    return x ⊙ x ⊙ x\n}}\n",
        ELEMENTWISE
    );
    let entry = entry_for("unreached", &source);
    admit(
        &entry,
        fake_metal_registry_with_width(UNADMITTED_WIDTH),
        |built| {
            let diagnostics = built.err().expect("quadratum is reached and refused");
            assert_eq!(diagnostics.len(), 1, "{diagnostics:?}");
            // One refusal names the kernel main reaches; `cubus` is not in it.
            assert!(crate::package::test_support::diagnostic_has_arg(
                &diagnostics[0],
                "kernel",
                "quadratum"
            ));
        },
    );
}

#[test]
fn a_program_whose_kernels_are_all_kir_admits_and_launches_on_metal() {
    let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-lane-copy");
    let mut host =
        radix_mir_values::BufferHost::with_argumenta(vec!["4".to_owned(), "6".to_owned()]);
    let mut registry = fake_metal_registry();
    radix::program::mir::with_interpreted_bound_package_mir(
        &config(),
        &package,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _, _| {
            let admitted = open_device_session(
                &package,
                radix::program::mir::DeviceSelection::Metal,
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
                .expect("a KIR kernel launches on Metal");
            let receipt = dispatcher.borrow().receipt();
            assert!(receipt.kir_stage_launches > 0, "{receipt:?}");
            assert!(receipt.old_path.is_empty(), "{:?}", receipt.old_path);
            Ok(())
        },
    )
    .expect("the package prepares and runs");
}
