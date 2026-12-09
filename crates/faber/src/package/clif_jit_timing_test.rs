use super::combined_preparation_timing;
use radix::program::mir::MirPreparationTiming;

#[cfg(all(feature = "run", feature = "device-runtime"))]
#[test]
fn route_selection_timing_reaches_host_stats() {
    use super::{KernelEntry, try_kernel_route};
    let dir = tempfile::tempdir().expect("temp dir");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, "main { print \"hello\" }").expect("write source");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let route_timing = std::cell::Cell::new(None);
    let wall_started = std::time::Instant::now();
    let result = try_kernel_route(
        KernelEntry::Explicit {
            analysis: Some((config, None)),
            diagnostic_mode: radix::services::DiagnosticMode::Normal,
            selection: radix::program::mir::DeviceSelection::Cpu,
            shape: crate::package::mir::CpuDeviceShape::default(),
            package_prep: false,
            stats: true,
            route_timing: &route_timing,
        },
        &entry,
        &[],
    );
    assert!(result.is_ok());
    let route = route_timing.get().expect("route clocks");
    assert!(route.package_analysis_ns > 0);
    assert!(route.mir_lowering_ns > 0);
    let compile = MirPreparationTiming {
        package_analysis_ns: 31,
        mir_lowering_ns: 41,
    };
    let total = combined_preparation_timing(route_timing.get(), compile);
    assert_eq!(total.package_analysis_ns, route.package_analysis_ns + 31);
    assert_eq!(total.mir_lowering_ns, route.mir_lowering_ns + 41);
    assert!(
        wall_started.elapsed().as_nanos()
            >= u128::from(route.package_analysis_ns) + u128::from(route.mir_lowering_ns)
    );
}

#[test]
fn host_stats_include_route_and_compile_preparation() {
    let route = MirPreparationTiming {
        package_analysis_ns: 13,
        mir_lowering_ns: 23,
    };
    let compile = MirPreparationTiming {
        package_analysis_ns: 31,
        mir_lowering_ns: 41,
    };
    let total = combined_preparation_timing(Some(route), compile);
    assert_eq!(total.package_analysis_ns, 44);
    assert_eq!(total.mir_lowering_ns, 64);
    assert_eq!(combined_preparation_timing(None, compile), compile);
    assert_eq!(
        combined_preparation_timing(
            Some(route),
            MirPreparationTiming {
                package_analysis_ns: u64::MAX,
                mir_lowering_ns: u64::MAX,
            }
        ),
        MirPreparationTiming {
            package_analysis_ns: u64::MAX,
            mir_lowering_ns: u64::MAX,
        }
    );
}

#[cfg(all(feature = "run", feature = "device-runtime"))]
#[test]
fn default_stats_preserves_preparation_diagnostics() {
    use super::{DefaultDecline, FailureRendering, KernelEntry, KernelRouting, try_kernel_route};
    use crate::engine_route::HostFallback;
    use crate::package::mir::CpuDeviceShape;
    use radix::program::mir::DeviceSelection;

    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::create_dir(dir.path().join("src")).expect("source dir");
    std::fs::write(
        dir.path().join("faber.toml"),
        r#"[package]
name = "stats-fixture"
version = "0.1.0"
edition = "balbus"
[paths]
source = "src"
entry = "main.fab"
[build]
kind = "bin"
"#,
    )
    .expect("manifest");
    let entry = dir.path().join("src/main.fab");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let rendering = FailureRendering {
        mode: radix::services::DiagnosticMode::Normal,
        pack: None,
    };
    let route = |stats| KernelRouting {
        config: &config,
        selection: DeviceSelection::Cpu,
        shape: CpuDeviceShape::default(),
        package_prep: None,
        rendering: &rendering,
        stats,
        device: Default::default(),
    };
    // A kernel-free package, a kernel package, and a MIR validation failure must all preserve
    // their own preparation diagnostics on the stats route.
    for (source, expected_id, expected_issue) in [
        (
            "main { print missing }\n",
            radix::module::diagnostics::DiagnosticId::UndefinedName,
            None,
        ),
        (
            "@ kernel\n@ public\nfn broken() → i32 { return missing }\nmain { print 0 }\n",
            radix::module::diagnostics::DiagnosticId::UndefinedName,
            None,
        ),
        (
            r#"kernel pick(tensor<tuple<f32, i32>, [4]> t, i32 x) → f32 {
    return t[x][0]
}
@ public
kernel k(tensor<tuple<f32, i32>, [4]> t) → f32 {
    return pick(t, 1)
}
main { print 0 }
"#,
            radix::module::diagnostics::DiagnosticId::PackageBuildFailed,
            Some("invalid_mir_tensor_runtime_aggregate_has_no_device_view_projection_contract"),
        ),
    ] {
        std::fs::write(&entry, source).expect("source");
        let result = try_kernel_route(
            KernelEntry::Default {
                routing: &route(true),
                note: false,
                banner: super::EngineBanner::Show,
                pre_exec_cleanup: None,
            },
            &entry,
            &[],
        );
        let Err(DefaultDecline::Refused(diagnostics)) = result else {
            panic!("stats must preserve preparation failure");
        };
        assert!(
            diagnostics.iter().any(|d| {
                d.diagnostic_id == Some(expected_id)
                    && expected_issue.is_none_or(|issue| {
                        crate::package::test_support::diagnostic_has_arg(d, "issue", issue)
                    })
            }),
            "{diagnostics:?}"
        );
        assert!(
            try_kernel_route(
                KernelEntry::Default {
                    routing: &route(false),
                    note: false,
                    banner: super::EngineBanner::Show,
                    pre_exec_cleanup: None,
                },
                &entry,
                &[]
            )
            .is_ok()
        );
    }

    std::fs::write(&entry, "main { print 1 }\n").expect("source");
    assert!(matches!(
        try_kernel_route(
            KernelEntry::Default {
                routing: &route(true),
                note: false,
                banner: super::EngineBanner::Show,
                pre_exec_cleanup: None,
            },
            &entry,
            &[]
        ),
        Err(DefaultDecline::Announce(HostFallback::Stats))
    ));
}

#[cfg(feature = "mir-clif")]
#[test]
fn stored_promise_mir_refusal_stays_e1765_exit_65_across_run_and_clif_check() {
    use radix::module::codegen::Target;
    use radix::module::diagnostics::DiagnosticId;

    let dir = tempfile::tempdir().expect("temp dir");
    let source = r#"+++ toml
locale = "en"

+++ faber
fn fetch() async → int ⇥ string {
    throw "bad"
}

fn store() async → int ⇥ string {
    let promise<int ⇥ string> pending ← fetch()
    let _ value ↢ pending
    return value
}

main async {}
"#;
    let file = dir.path().join("stored_promise.fab");
    std::fs::write(&file, source).expect("write fixture");

    let check_config = crate::package::default_config_with_locale(Target::MirClif).expect("config");
    let session = radix::module::driver::Session::new(check_config);
    let check_result = radix::module::driver::compile(
        &session,
        &file.display().to_string(),
        source,
        radix::module::driver::ModuleCompileRequest::default(),
    );
    assert!(check_result.output.is_none());
    assert!(
        check_result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet)),
        "check -t clif expected E1765: {:?}",
        check_result.diagnostics
    );
    assert_eq!(
        crate::exit_status::status_for_compile_failure(&check_result.diagnostics),
        crate::exit_status::DATA_ERROR
    );

    let decline = super::run_default_engine_or_decline(
        &file,
        None,
        None,
        crate::package::KernelPolicy::default(),
        crate::package::HostRunRouting {
            package: false,
            no_package: true,
        },
        &[],
        false,
        super::EngineBanner::Quiet,
        None,
    );
    let super::DefaultDecline::Refused(run_diagnostics) = decline else {
        panic!("stored promise MIR refusal must not wrap as E0051 HostFallback: {decline:?}");
    };
    assert!(
        run_diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet)),
        "run expected E1765 matching check: {run_diagnostics:?}"
    );
    assert_eq!(
        crate::exit_status::status_for_run_diagnostics(&run_diagnostics),
        crate::exit_status::DATA_ERROR,
        "run MIR refusal must exit 65, not 69"
    );
}

#[cfg(feature = "mir-sexp")]
#[test]
fn sexp_fma_refusal_emits_e1765_with_exit_65() {
    use radix::module::codegen::Target;
    use radix::module::diagnostics::DiagnosticId;

    let source = r#"+++ toml
locale = "en"

+++ faber
fn fuse(f64 a, f64 b, f64 c) → f64 {
    return a.fma(b, c)
}
"#;
    let config = crate::package::default_config_with_locale(Target::MirSexp).expect("config");
    let session = radix::module::driver::Session::new(config);
    let result = radix::module::driver::compile(
        &session,
        "fma.fab",
        source,
        radix::module::driver::ModuleCompileRequest::default(),
    );
    assert!(result.output.is_none());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet)),
        "sexp fma must emit E1765 instead of E0002: {:?}",
        result.diagnostics
    );
    assert_eq!(
        crate::exit_status::status_for_compile_failure(&result.diagnostics),
        crate::exit_status::DATA_ERROR
    );
}
