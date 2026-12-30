//! Regression coverage for explicit Cranelift device admission.

use super::*;

#[cfg(target_os = "macos")]
#[test]
fn explicit_clif_jit_route_admits_a_non_cpu_device_and_names_an_unavailable_one() {
    use faber_device_runtime::radix_device_core::backend::{DeviceBackend, DeviceClass};
    use faber_device_runtime::radix_device_core::registry::DeviceRegistry;
    use faber_device_runtime::radix_device_metal::{
        FakeMetalDriver, MetalDeviceInfo, MetalRuntime,
    };
    let driver = FakeMetalDriver::with_devices(vec![MetalDeviceInfo {
        name: "fake metal".into(),
        registry_id: 77,
        api_total_bytes: 96_000_000,
        max_threads_per_workgroup: 768,
        workgroup_shared_memory_min_bytes: 24_576,
        workgroup_shared_memory_max_bytes: 24_576,
        collective_width: 16,
        unified_memory: false,
        macos_major: 0,
        apple_gpu_family: 0,
    }]);
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(MetalRuntime::new(driver)));
    let admitted = open_selected_device_session_from_registry(
        Path::new("explicit-metal.fab"),
        DeviceSelection::Metal,
        CpuDeviceShape::default(),
        &mut registry,
    )
    .expect("the explicit JIT route admits the selected Metal runtime");
    assert_eq!(
        admitted.device.0,
        DeviceClass::Backend(DeviceBackend::Metal)
    );
    assert!(
        admitted
            .receipt
            .starts_with("device: selected backend `metal`")
    );

    let mut unavailable = DeviceRegistry::new();
    let diagnostic = match open_selected_device_session_from_registry(
        Path::new("explicit-metal.fab"),
        DeviceSelection::Metal,
        CpuDeviceShape::default(),
        &mut unavailable,
    ) {
        Err(diagnostic) => diagnostic,
        Ok(_) => panic!("an unavailable explicit device must fail closed"),
    };
    assert_eq!(
        diagnostic[0].diagnostic_id,
        Some(radix::module::diagnostics::DiagnosticId::DeviceUnavailable)
    );
    assert!(
        diagnostic[0]
            .args
            .iter()
            .any(|arg| { arg.name == "device_class" && arg.value == "metal" })
    );
}

/// The JIT route reports the sources its image carries, so stats rows keep the origin
/// function rather than only the per-build entry ID.
#[test]
fn jit_device_stats_report_image_entry_sources() {
    let receipt = faber_device_runtime::device::DispatcherReceipt {
        runtime: Default::default(),
        transfers: Default::default(),
        transfer_timing: Default::default(),
        peak_host_transfer_staging_bytes: 0,
        host_transfer_memory_scope: Default::default(),
        host_fresh_output_bytes: 0,
        launch_log: Vec::new(),
        host_encode_ns: 0,
        launch_plan_ns: 0,
        launch_submit_ns: 0,
        host_blocked_ns: 0,
        driver_module_load_ns: 0,
        span_avoidable: Vec::new(),
        kir_launches: Vec::new(),
        kir_not_yet: Vec::new(),
        kir_stage_launches: 0,
        old_path: Vec::new(),
        stream: Default::default(),
    };
    let phases = JitBuildPhases {
        image_entry_sources: [("k17".to_owned(), "integra".to_owned())]
            .into_iter()
            .collect(),
        step_counts: [(2, ("step".to_owned(), 3)), (7, ("unused".to_owned(), 0))]
            .into_iter()
            .collect(),
        ..JitBuildPhases::default()
    };
    let reported = Rc::new(RefCell::new(None));
    let reporter: JitStatsReporter = {
        let reported = Rc::clone(&reported);
        Rc::new(move |receipt, _, _| *reported.borrow_mut() = Some(receipt))
    };
    emit_jit_device_stats(&reporter, &receipt, None, 0, &phases);
    let reported = reported.borrow().clone().expect("reported receipt");
    assert_eq!(
        reported.step_counts,
        vec![(2, "step".to_owned(), 3), (7, "unused".to_owned(), 0)]
    );
    assert_eq!(
        reported.image_entry_sources.get("k17").map(String::as_str),
        Some("integra")
    );
}

#[test]
fn clif_jit_runs_f16_kernel_gemv_on_cpu_without_refusal() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root");
    let input = root.join("corpus/behavior/device-f16/f16-kernel-gemv/main.fab");
    let mut host = radix_mir_values::BufferHost::default();
    let status = radix::program::mir::with_interpreted_bound_package_mir_with_timing(
        &radix::module::driver::Config::default(),
        &input,
        &mut host,
        &crate::package::mir::faber_mir_seams(),
        |lowered, validated, _exit_code, _host, _| {
            let interner = validated
                .validation()
                .interner
                .as_interner()
                .expect("interner");
            let admitted = open_selected_device_session(
                &input,
                DeviceSelection::Cpu,
                CpuDeviceShape::default(),
            )
            .expect("cpu device session");
            let dispatcher = crate::device_cli::mir_session::session_dispatcher(
                &input, admitted, lowered, validated,
            )
            .expect("session dispatcher");
            let targets = dispatcher
                .dispatcher
                .borrow()
                .dispatch_targets()
                .into_iter()
                .collect::<handroll::FxHashSet<_>>();
            let declined = dispatcher
                .dispatcher
                .borrow()
                .declined()
                .into_iter()
                .collect::<handroll::FxHashMap<_, _>>();
            let prelaunch_checks = dispatcher
                .dispatcher
                .borrow()
                .prelaunch_checks_map()
                .into_iter()
                .collect::<handroll::FxHashMap<_, _>>();
            let mut symbols = crate::faber_rt_clif::runtime_symbols();
            symbols.extend(bridge_symbols());
            let device_route = radix_mir_clif::capability::DeviceRoute {
                dispatch_targets: targets.clone(),
                counted_functions: Default::default(),
                prelaunch_checks,
                declined,
            };
            let program =
                radix_mir_clif::emit_jit_with_device(validated, interner, &symbols, &device_route)
                    .expect("f16 host+kernel program must not be declined by CLIF-JIT");
            let specs = build_dispatch_value_specs(validated, interner, &targets);
            install(
                Rc::clone(&dispatcher.dispatcher),
                Vec::new(),
                false,
                input.clone(),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
                None,
                specs,
                JitBuildPhases::default(),
            );
            let status =
                unsafe { crate::faber_rt_clif::run_program(Vec::new(), program.incipit()) };
            DEVICE_BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
            Ok(status)
        },
    )
    .expect("f16-kernel-gemv package execution");
    assert_eq!(status, 0);
}

/// Run one size-generic reduction case through the clif-jit host half and the CPU
/// device session, and return the host entry status without a reference fallback.
fn run_size_generic_reduction_on_cpu(input: &Path) -> i32 {
    let mut host = radix_mir_values::BufferHost::default();
    radix::program::mir::with_interpreted_bound_package_mir_with_timing(
        &radix::module::driver::Config::default(),
        input,
        &mut host,
        &crate::package::mir::faber_mir_seams(),
        |lowered, validated, _exit_code, _host, _| {
            let interner = validated
                .validation()
                .interner
                .as_interner()
                .expect("interner");
            let admitted = open_selected_device_session(
                input,
                DeviceSelection::Cpu,
                CpuDeviceShape::default(),
            )
            .expect("cpu device session");
            let dispatcher = crate::device_cli::mir_session::session_dispatcher(
                input, admitted, lowered, validated,
            )
            .expect("session dispatcher");
            let targets = dispatcher
                .dispatcher
                .borrow()
                .dispatch_targets()
                .into_iter()
                .collect::<handroll::FxHashSet<_>>();
            let declined = dispatcher
                .dispatcher
                .borrow()
                .declined()
                .into_iter()
                .collect::<handroll::FxHashMap<_, _>>();
            let prelaunch_checks = dispatcher
                .dispatcher
                .borrow()
                .prelaunch_checks_map()
                .into_iter()
                .collect::<handroll::FxHashMap<_, _>>();
            let mut symbols = crate::faber_rt_clif::runtime_symbols();
            symbols.extend(bridge_symbols());
            let device_route = radix_mir_clif::capability::DeviceRoute {
                dispatch_targets: targets.clone(),
                counted_functions: Default::default(),
                prelaunch_checks,
                declined,
            };
            let program =
                radix_mir_clif::emit_jit_with_device(validated, interner, &symbols, &device_route)
                    .expect("the reduction host+kernel program is emitted");
            let specs = build_dispatch_value_specs(validated, interner, &targets);
            install(
                Rc::clone(&dispatcher.dispatcher),
                Vec::new(),
                false,
                input.to_path_buf(),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
                None,
                specs,
                JitBuildPhases::default(),
            );
            let status =
                unsafe { crate::faber_rt_clif::run_program(Vec::new(), program.incipit()) };
            DEVICE_BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
            Ok(status)
        },
    )
    .expect("size-generic reduction package execution")
}

/// Re-run `test` in a child process and compare its captured program stdout with the case's
/// unchanged `+++ text stdout` section.
fn assert_reduction_stdout(test: &str, input: &Path) {
    const CHILD: &str = "FABER_SIZE_GENERIC_REDUCTION_CHILD";
    const BEGIN: &str = "FABER_REDUCTION_PROGRAM_STDOUT_BEGIN";
    const END: &str = "FABER_REDUCTION_PROGRAM_STDOUT_END";
    if std::env::var_os(CHILD).is_some() {
        use std::io::Write;
        println!("{BEGIN}");
        std::io::stdout().flush().expect("flush stdout marker");
        let status = run_size_generic_reduction_on_cpu(input);
        std::io::stdout().flush().expect("flush program stdout");
        println!("{END}");
        assert_eq!(status, 0);
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            &format!(
                "{}::{test}",
                module_path!().split_once("::").expect("crate module").1
            ),
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run size-generic reduction child");
    assert!(output.status.success(), "child run failed: {output:?}");
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 stdout");
    let program_stdout = stdout
        .split_once(&format!("{BEGIN}\n"))
        .expect("program stdout start marker")
        .1
        .split_once(&format!("{END}\n"))
        .expect("program stdout end marker")
        .0;
    let expected = {
        let source = std::fs::read_to_string(input)
            .unwrap_or_else(|error| panic!("read {}: {error}", input.display()));
        radix::module::driver::stream_section_text(
            &source,
            radix::module::driver::SectionStream::Stdout,
        )
        .unwrap_or_else(|| panic!("{} has no +++ stdout section", input.display()))
    };
    assert_eq!(program_stdout, expected, "program stdout: {stdout:?}");
}

/// The CPU clif-jit route runs all five call-instantiated axis reductions and prints the
/// case's unchanged stdout oracle for both concrete shapes.
#[test]
fn clif_jit_runs_the_size_generic_axis_reduction_on_cpu() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root");
    let input = root.join(
        "corpus/reference/kernel/size-generic-axis-reduction/size-generic-axis-reduction.fab",
    );
    assert_reduction_stdout(
        "clif_jit_runs_the_size_generic_axis_reduction_on_cpu",
        &input,
    );
}

/// The whole-tensor size-generic sibling remains admitted and prints its unchanged oracle.
#[test]
fn clif_jit_runs_the_size_generic_reduction_sibling_on_cpu() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root");
    let input =
        root.join("corpus/reference/kernel/size-generic-reduction/size-generic-reduction.fab");
    assert_reduction_stdout(
        "clif_jit_runs_the_size_generic_reduction_sibling_on_cpu",
        &input,
    );
}

/// The carried training source's loop length comes from a list at run time.
#[test]
fn cpu_carried_training_reports_observed_step_entries() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap();
    let input = root.join("corpus/device/training-sources/src/main.fab");
    let mut host = radix_mir_values::BufferHost::default();
    let counts = radix::program::mir::with_interpreted_bound_package_mir_with_timing(
        &radix::module::driver::Config::default(),
        &input,
        &mut host,
        &crate::package::mir::faber_mir_seams(),
        |lowered, validated, _exit_code, _host, _| {
            let interner = validated
                .validation()
                .interner
                .as_interner()
                .expect("interner");
            let admitted = open_selected_device_session(
                &input,
                DeviceSelection::Cpu,
                CpuDeviceShape::default(),
            )
            .expect("cpu");
            let dispatcher = crate::device_cli::mir_session::session_dispatcher(
                &input, admitted, lowered, validated,
            )
            .expect("dispatcher");
            assert!(
                !dispatcher.step_ids.is_empty(),
                "training step must be recognized"
            );
            let targets = dispatcher
                .dispatcher
                .borrow()
                .dispatch_targets()
                .into_iter()
                .collect::<handroll::FxHashSet<_>>();
            let route = radix_mir_clif::capability::DeviceRoute {
                dispatch_targets: targets.clone(),
                counted_functions: dispatcher.step_ids.iter().copied().collect(),
                prelaunch_checks: dispatcher
                    .dispatcher
                    .borrow()
                    .prelaunch_checks_map()
                    .into_iter()
                    .collect(),
                declined: dispatcher
                    .dispatcher
                    .borrow()
                    .declined()
                    .into_iter()
                    .collect(),
            };
            let mut symbols = crate::faber_rt_clif::runtime_symbols();
            symbols.extend(bridge_symbols());
            let program =
                radix_mir_clif::emit_jit_with_device(validated, interner, &symbols, &route)
                    .expect("host JIT");
            let reported = Rc::new(RefCell::new(None));
            let reporter: JitStatsReporter = {
                let reported = Rc::clone(&reported);
                Rc::new(move |receipt, _, _| *reported.borrow_mut() = Some(receipt))
            };
            let phases = JitBuildPhases {
                step_counts: initial_step_counts(&dispatcher.step_ids, validated, interner),
                ..Default::default()
            };
            install(
                Rc::clone(&dispatcher.dispatcher),
                Vec::new(),
                false,
                input.clone(),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
                Some(reporter),
                build_dispatch_value_specs(validated, interner, &targets),
                phases,
            );
            // SAFETY: the JIT entry and the bridge are live for the duration of the run.
            let status =
                unsafe { crate::faber_rt_clif::run_program(Vec::new(), program.incipit()) };
            assert_eq!(status, 0);
            DEVICE_BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
            let result = reported
                .borrow_mut()
                .take()
                .expect("session report")
                .step_counts;
            Ok(result)
        },
    )
    .expect("training package");
    assert!(!counts.is_empty());
    assert!(counts.iter().all(|(_, _, count)| *count == 3), "{counts:?}");
}

use crate::package::LIBRARY_CACHE_BUILDS;
use radix::module::driver::Config;
use radix_mir_values::BufferHost;
use std::cell::Cell;

fn diagnostic_has_arg(diag: &radix::module::Diagnostic, name: &str, value: &str) -> bool {
    diag.args
        .iter()
        .any(|arg| arg.name == name && arg.value == value)
}

/// A kernel program that checks its own result: it completes only if the kernel ran and the host
/// half read its output, and it aborts on a wrong value, so no output needs capturing.
/// The kernel is a lane kernel the native CPU lane compiler accepts, so the device session opens.
const PROGRAM: &str = r#"@ kernel
@ public
fn scale_into(tensor<f32, [4]> input, f32 factor, mut tensor<f32, [4]> output) → void {
    for from input at [i] thread lane let e {
        output[[i]] ← input[[i]] * factor
    }
}

fn checksum(tf32[4] values) → f32 {
    let f32 zero ← 0.0
    mut f32 total ← 0.0
    for range 0 ‥ 4 let i {
        total ← total + values[[i]] coalesce zero * ((i + 1) ↦ f32)
    }
    return total
}

main {
    let list<f32> data ← [1.0, 2.0, 4.0, 8.0]
    let tf32[4] input ← data ↦ tensor<f32, [4]>
    mut tf32[4] output ← tf32[4] {}
    scale_into(input, 2.0, mut output)
    assert checksum(output) ≅ 98.0
}
"#;

fn config() -> Config {
    Config::default().with_target(radix::module::codegen::Target::MirClif)
}

fn entry_for(source: &str) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().expect("temp dir");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, source).expect("write entry");
    (dir, entry)
}

#[test]
fn reference_kernel_device_unavailability_has_structured_diagnostic_identity() {
    let diagnostic = clif_jit_reference_kernel_device_unavailable();

    assert_eq!(
        diagnostic.diagnostic_id,
        Some(radix::module::diagnostics::DiagnosticId::PackageBuildFailed)
    );
    assert!(diagnostic_has_arg(
        &diagnostic,
        "issue",
        "clif_jit_reference_kernel_device_unavailable"
    ));
    for (name, value) in [
        (crate::exit_status::DEVICE_ARG, "interpreter"),
        ("target", "clif-jit"),
        ("exit_class", "usage"),
    ] {
        assert!(
            diagnostic
                .args
                .contains(&radix::module::diagnostics::DiagnosticArg::new(name, value)),
            "missing diagnostic argument {name}={value}: {diagnostic:?}"
        );
    }
    assert_eq!(
        crate::exit_status::status_for_diagnostic(&diagnostic),
        crate::exit_status::USAGE
    );
}

/// Library-cache builds made by `work` on this thread: one per package preparation.
fn preparations<R>(work: impl FnOnce() -> R) -> (R, usize) {
    LIBRARY_CACHE_BUILDS.with(|builds| builds.set(0));
    let result = work();
    (result, LIBRARY_CACHE_BUILDS.with(Cell::get))
}

/// A host-half emission that refuses, as a JIT that declines the program would.
fn refuse_host(
    _validated: &radix_mir::ValidatedMir<'_>,
    _interner: &radix::module::lexer::Interner,
    _runtime: &[(&str, *const u8)],
    _device: &radix_mir_clif::capability::DeviceRoute,
) -> Result<radix_mir_clif::JitProgram, radix_mir_clif::ClifError> {
    Err(radix_mir_clif::ClifError {
        message: "forced refusal".to_owned(),
        category: "test".to_owned(),
        shape: "forced refusal".to_owned(),
        detail: "forced refusal".to_owned(),
    })
}

#[test]
fn a_host_declined_kernel_package_is_prepared_exactly_once() {
    let (_dir, entry) = entry_for(PROGRAM);

    // One bound package preparation is the cost floor.
    let (prepared_floor, floor) = preparations(|| {
        radix::program::mir::with_interpreted_bound_package_mir(
            &config(),
            &entry,
            &mut BufferHost::default(),
            &crate::package::mir::faber_mir_seams(),
            |_lowered, _validated, _exit_code, _host| Ok(()),
        )
    });
    assert!(
        prepared_floor.is_ok(),
        "the package prepares cleanly: {prepared_floor:?}"
    );
    assert!(floor > 0, "the seam must observe a preparation");

    // The default route's JIT refuses the host half, and ENGINE001 refuses the run before any
    // program effects; nothing hands it to the interpreter.
    let (outcome, prepared) = preparations(|| {
        run_clif_jit_on_device_with(
            &config(),
            &entry,
            &[],
            DeviceSelection::Cpu,
            CpuDeviceShape::default(),
            Route::Default {
                debug_note: false,
                banner: crate::package::EngineBanner::Show,
                pre_exec_cleanup: None,
                rendering: &FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
                stats_reporter: None,
                cluster: None,
            },
            false,
            refuse_host,
        )
    });
    let DeviceJitOutcome::Refused(diagnostics) = outcome else {
        panic!("the default route must return the ENGINE001 refusal");
    };
    assert_eq!(
        diagnostics[0].diagnostic_id,
        Some(radix::module::diagnostics::DiagnosticId::EngineRefused)
    );
    assert_eq!(
        prepared, floor,
        "the package is prepared once before refusal, not prepared again by an interpreter retry"
    );
}

#[test]
fn test_partitions_propagate_to_admitted_cpu_session() {
    let path = std::path::Path::new("case.fab");
    let one = super::open_case_cpu_session(
        path,
        std::num::NonZeroU32::new(2),
        std::num::NonZeroU32::new(1).expect("nonzero"),
        false,
        false,
    )
    .expect("admit 1-partition CPU case session");
    assert_eq!(one.partition_count, 1);

    let two = super::open_case_cpu_session(
        path,
        std::num::NonZeroU32::new(2),
        std::num::NonZeroU32::new(2).expect("nonzero"),
        true,
        false,
    )
    .expect("admit 2-partition CPU case session");
    assert_eq!(two.partition_count, 2);
    assert!(two.deterministic_kernels);
}

#[test]
fn admitted_session_capability_provider_isolates_runs_and_failed_admission() {
    use faber_device_runtime::radix_device_core::registry::DeviceRegistry;
    use faber_leaf::Reply;

    fn cpu_device_count_and_reason() -> (usize, Option<String>) {
        let Reply::Map(fields) = faber_leaf::serve("faber:machine/capability", &[])
            .expect("route exists")
            .expect("serve succeeds")
        else {
            panic!("expected capability map");
        };
        let (_, backends) = fields
            .iter()
            .find(|(k, _)| k == "backends")
            .expect("backends field");
        let Reply::List(rows) = backends else {
            panic!("expected backends list");
        };
        let Reply::Map(cpu) = &rows[0] else {
            panic!("expected cpu row");
        };
        let (_, devices) = cpu
            .iter()
            .find(|(k, _)| k == "devices")
            .expect("devices field");
        let (_, unavailable) = cpu
            .iter()
            .find(|(k, _)| k == "unavailable")
            .expect("unavailable field");
        let count = match devices {
            Reply::List(items) => items.len(),
            _ => 0,
        };
        let reason = match unavailable {
            Reply::Str(s) => Some(s.clone()),
            _ => None,
        };
        (count, reason)
    }

    thread_local! {
        static OBSERVED: std::cell::RefCell<Option<(usize, Option<String>)>> =
            const { std::cell::RefCell::new(None) };
    }

    unsafe extern "C" fn capture_capability(_arena: *const std::ffi::c_void) -> i32 {
        OBSERVED.with(|slot| *slot.borrow_mut() = Some(cpu_device_count_and_reason()));
        0
    }

    let path = Path::new("capability-case.fab");
    let first = super::open_case_cpu_session(
        path,
        std::num::NonZeroU32::new(1),
        std::num::NonZeroU32::MIN,
        false,
        false,
    )
    .expect("first CPU admission succeeds");
    assert!(first.capability_provider.is_some());

    // First admitted run sees the CPU device and clears on exit.
    let status = unsafe {
        crate::faber_rt_clif::run_program_with_capability_provider(
            vec![],
            None,
            first.capability_provider,
            capture_capability,
        )
    };
    assert_eq!(status, 0);
    assert_eq!(
        OBSERVED.with(|slot| slot.borrow_mut().take()),
        Some((1, None))
    );
    assert_eq!(
        cpu_device_count_and_reason(),
        (0, Some("no capability provider installed".into()))
    );

    // Failed admission produces no provider and must not leave any stale facts behind.
    let mut empty = DeviceRegistry::new();
    let failed = open_selected_device_session_from_registry(
        path,
        DeviceSelection::Metal,
        CpuDeviceShape::default(),
        &mut empty,
    );
    assert!(failed.is_err());
    let status = unsafe {
        crate::faber_rt_clif::run_program_with_capability_provider(
            vec![],
            None,
            None,
            capture_capability,
        )
    };
    assert_eq!(status, 0);
    assert_eq!(
        OBSERVED.with(|slot| slot.borrow_mut().take()),
        Some((0, Some("no capability provider installed".into())))
    );
    assert_eq!(
        cpu_device_count_and_reason(),
        (0, Some("no capability provider installed".into()))
    );
}
