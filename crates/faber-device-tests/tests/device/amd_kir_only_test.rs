//! AMD launches only through KIR (operator decision 2026-11-20): a kernel KIR does not take is
//! refused by name with its reason, before any launch, instead of running an old AMDGPU body.
//! No GPU is needed. Launch tests that compile a class program to a code object need
//! clang's AMDGPU target and `ld.lld` and are `#[ignore]`d toolchain tests.
//! The dry-sink test prints and records classes without compiling them.

#![cfg(all(feature = "run", feature = "kir-amdgcn", feature = "mir-clif"))]

use super::*;
use crate::package::mir::{
    CpuDeviceShape, faber_mir_seams, open_device_session, session_dispatcher,
};
use faber_device_runtime::radix_device_amd::{
    AmdDeviceInfo, AmdRuntime, FakeAmdDriver, stand_in_code_object,
};
use faber_device_runtime::radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use std::path::{Path, PathBuf};

/// A fake AMD device of architecture `arch`: KIR's AMD target is `gfx942` only.
fn fake_amd_registry(arch: &str) -> DeviceRegistry {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(AmdRuntime::new(FakeAmdDriver::with_devices(
        vec![AmdDeviceInfo {
            ordinal: 0,
            name: "fake amd".into(),
            uuid: "00000000-0000-0000-0000-000000000000".into(),
            pci_bus_id: "0000:c1:00.0".into(),
            gcn_arch: arch.into(),
            total_bytes: 1 << 30,
            compute_units: 304,
            max_threads_per_block: 1024,
            shared_memory_min_bytes: 65_536,
            shared_memory_max_bytes: 65_536,
            warp_size: 64,
            integrated: false,
            driver_version: 60_443_484,
            degraded: None,
        }],
    ))));
    registry
}

/// The architecture of a device below KIR's AMD target: no kernel can launch on it.
const UNADMITTED: &str = "gfx90a";

fn session(arch: &str) -> DeviceSession {
    let mut registry = fake_amd_registry(arch);
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        faber_device_runtime::radix_device_core::partition::MemoryBudget::new(1 << 24),
    )
    .expect("fake amd session")
}

fn host_tensor(values: &[f64], shape: Vec<i64>) -> Value {
    let data = values.iter().map(|v| Value::Float(*v)).collect();
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, shape).expect("tensor"),
    )))
}

const KA: MirFunctionId = MirFunctionId(1);

/// A dispatcher on an AMD session holding one elementwise kernel, `ka`, that KIR is not given.
fn dispatcher_with_one_kernel() -> Rc<RefCell<SessionKernelDispatcher>> {
    let mut types = TypeTable::new();
    let kernels = vec![receipt_unit(KA, "ka", &mut types)];
    SessionKernelDispatcher::new(
        session("gfx942"),
        stand_in_code_object(&[("ka", &[8, 8])]),
        kernels,
        &types,
    )
    .expect("dispatcher")
}

use super::session_dispatch_fixture_test::receipt_unit;

#[test]
fn a_kernel_kir_does_not_take_fails_by_name_on_amd_and_launches_nothing() {
    let dispatcher = dispatcher_with_one_kernel();
    // The run route installs KIR's units on every AMD session; none took `ka`.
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
    assert_eq!(error.arg("device_class"), Some("amd"));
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
        faber_device_runtime::radix_device_core::error::DeviceRefusalClass::NotYet,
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

/// Prepare the package at `input` and admit it on a fake AMD session of architecture `arch`, as
/// the run route does; `check` sees the outcome of `session_dispatcher`.
fn admit<R>(
    input: &Path,
    arch: &str,
    check: impl FnOnce(
        Result<crate::package::mir::SessionDispatcher, Vec<radix::module::diagnostics::Diagnostic>>,
    ) -> R,
) -> R {
    let mut host = radix_mir_values::BufferHost::default();
    let mut registry = fake_amd_registry(arch);
    radix::program::mir::with_interpreted_bound_package_mir(
        &config(),
        input,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _, _| {
            let admitted = open_device_session(
                input,
                radix::program::mir::DeviceSelection::Amd,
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
    let root =
        std::env::temp_dir().join(format!("faber-amd-kir-only-{name}-{}", std::process::id()));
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
fn a_reachable_kernel_kir_does_not_take_refuses_the_run_at_admission() {
    let entry = entry_for("elementwise", ELEMENTWISE);
    admit(&entry, UNADMITTED, |built| {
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
            reason.contains("gfx IP version 9.0 is not 9.4"),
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
    // `cubus` is declared but main never reaches it; the kernel main calls is refused, so only
    // the reachable one is named.
    let source = format!(
        "{}\n@ kernel\n@ public {{ }}\nfn cubus(tf32[2] x) → tf32[2] {{\n    return x ⊙ x ⊙ x\n}}\n",
        ELEMENTWISE
    );
    let entry = entry_for("unreached", &source);
    admit(&entry, UNADMITTED, |built| {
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

#[test]
fn the_amd_image_of_a_refused_program_carries_no_old_emitter_module() {
    // The image owns every kernel even where KIR refuses the device: nothing of the old AMDGPU
    // emitter reaches a run.
    let entry = entry_for("image", ELEMENTWISE);
    admit(&entry, UNADMITTED, |built| {
        assert!(built.is_err(), "the unadmitted device refuses the run");
    });
    let config = config();
    let (image, _, _) =
        crate::package::mir::with_check_lowered_package_mir(&config, &entry, |lowered| {
            crate::package::device::device_image_for_lowered(
                lowered,
                crate::package::device::DeviceImageBackend::Amd,
                None,
            )
            .expect("the AMD image builds")
        })
        .expect("the package lowers");
    assert!(image.artifact.is_empty(), "no old-emitter module");
    assert_eq!(
        image.kir_owned.len(),
        image.kernels.len(),
        "KIR owns every kernel"
    );
}

#[test]
#[ignore = "toolchain test: spawns clang and ld.lld (LLVM lld); run with --ignored"]
fn a_kernel_kir_takes_admits_on_amd_with_no_old_body() {
    let entry = entry_for("elementwise-admitted", ELEMENTWISE);
    admit(&entry, "gfx942", |built| {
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
fn a_program_whose_kernels_are_all_kir_binds_one_constants_block_on_amd() {
    let _emitter = crate::package::device_kernels_amd::replay::enter();
    use faber_device_runtime::radix_device_core::backend::{DeviceBackend, DeviceClass};
    use faber_device_runtime::radix_device_core::discovery::{
        ComputeCapability, DeviceCapabilities, DtypeSurface,
    };

    let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-lane-copy");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::package::mir::with_check_lowered_package_mir(&config, &package, |lowered| {
        let (program, _, _, emissions) = super::super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("device program")
        .expect("device kernels");
        let emissions = program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.clone(), emission))
            .collect();
        let mut sink = super::super::ModuleSink::dry();
        let printed = super::super::kir_session_units(
            super::super::KirProgram {
                units: &program.kernels,
                emissions: &emissions,
                functions: &lowered.validated.program().functions,
                validation: lowered.validated.validation(),
                metadata: &lowered.device_function_metadata,
            },
            super::super::KirSelection {
                providers_none: false,
                determinism: radix_kir::Determinism::Bounded,
                device: (
                    DeviceClass::Backend(DeviceBackend::Amd),
                    DeviceCapabilities {
                        compute_capability: ComputeCapability { major: 9, minor: 4 },
                        sm_count: 0,
                        dtype_surface: DtypeSurface::empty(),
                        max_threads_per_workgroup: 1024,
                        workgroup_shared_memory_min_bytes: 0,
                        workgroup_shared_memory_max_bytes: 64 * 1024,
                        collective_width: 64,
                        unified_memory: false,
                    },
                ),
                spanned: false,
                gpu_library: None,
            },
            &mut sink,
        )
        .expect("KIR session selection");
        assert!(printed.refused.is_empty(), "{:?}", printed.refused);
        assert!(printed.not_yet.is_empty(), "{:?}", printed.not_yet);
        assert_eq!(printed.units.len(), 1);
        let mut wide_block = false;
        for unit in printed.units.values() {
            assert!(!unit.classes.is_empty());
            for (record, _) in &unit.classes {
                assert_eq!(record.target, radix_kir::Target::amdgcn_gfx942().id);
                for stage in &record.stages {
                    let blocks: Vec<_> = stage
                        .bindings
                        .iter()
                        .filter_map(|binding| {
                            if let radix_kir::BindingSource::Constants(block) = &binding.source {
                                Some(block)
                            } else {
                                None
                            }
                        })
                        .collect();
                    assert!(blocks.len() <= 1, "one constants block per stage");
                    wide_block |= blocks.iter().any(|block| block.size > 8);
                }
            }
        }
        assert!(wide_block, "a class must bind a block wider than a pointer");
    })
    .expect("the package lowers");
}

#[test]
#[ignore = "toolchain test: spawns clang and ld.lld (LLVM lld); run with --ignored"]
fn a_program_whose_kernels_are_all_kir_admits_and_launches_on_amd() {
    let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-lane-copy");
    let mut host =
        radix_mir_values::BufferHost::with_argumenta(vec!["4".to_owned(), "6".to_owned()]);
    let mut registry = fake_amd_registry("gfx942");
    radix::program::mir::with_interpreted_bound_package_mir(
        &config(),
        &package,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _, _| {
            let admitted = open_device_session(
                &package,
                radix::program::mir::DeviceSelection::Amd,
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
                .expect("a KIR kernel launches on AMD");
            let receipt = dispatcher.borrow().receipt();
            assert!(receipt.kir_stage_launches > 0, "{receipt:?}");
            assert!(receipt.old_path.is_empty(), "{:?}", receipt.old_path);
            Ok(())
        },
    )
    .expect("the package prepares and runs");
}

/// Lane math (`exp`, `sin`, `cos`) prints from the `radix-kir-math` expansions: the program admits
/// on AMD with every kernel through KIR and no ROCm device library resolved or linked.
#[test]
#[ignore = "toolchain test: spawns clang and ld.lld (LLVM lld); run with --ignored"]
fn lane_math_admits_on_amd_with_no_device_library() {
    let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/a1-rungs");
    admit(&package, "gfx942", |built| {
        let built = built.unwrap_or_else(|diagnostics| panic!("{diagnostics:?}"));
        let dispatcher = built.dispatcher.borrow();
        assert!(dispatcher.refused.is_empty(), "{:?}", dispatcher.refused);
        assert!(dispatcher.module.is_none(), "no old emitter module");
    });
}
