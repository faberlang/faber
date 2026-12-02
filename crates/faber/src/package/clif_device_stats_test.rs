use super::*;

const PROGRAM: &str = r#"@ kernel
@ public
fn scale_into(tensor<f32, [4]> input, f32 factor, mut tensor<f32, [4]> output) → void {
    for from input at [i] thread lane let e {
        output[[i]] ← input[[i]] * factor
    }
}
main {
    let list<f32> data ← [1.0, 2.0, 4.0, 8.0]
    let tf32[4] input ← data ↦ tensor<f32, [4]>
    mut tf32[4] output ← tf32[4] {}
    scale_into(input, 2.0, mut output)
}
"#;

fn config() -> radix::module::driver::Config {
    radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirFmirBinary)
}

fn entry_for(source: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("temp dir");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, source).expect("write entry");
    (dir, entry)
}

fn refuse_host(
    _: &radix_mir::ValidatedMir<'_>,
    _: &radix::module::lexer::Interner,
    _: &[(&str, *const u8)],
    _: &radix_mir_clif::capability::DeviceRoute,
) -> Result<radix_mir_clif::JitProgram, radix_mir_clif::ClifError> {
    panic!("unmetered bridge emission must not run")
}

#[test]
fn explicit_stats_refuses_bridge_routes_before_emission() {
    let tensor_only = r#"main {
    let list<f32> data ← [1.0, 2.0, 4.0, 8.0]
    let tf32[4] input ← data ↦ tensor<f32, [4]>
    assert input[[0]] coalesce 0.0 ≅ 1.0
}
"#;
    for source in [PROGRAM, tensor_only, r#"main { print "hello" }"#] {
        let (_dir, entry) = entry_for(source);
        let rendering = FailureRendering {
            mode: radix::services::DiagnosticMode::Normal,
            pack: None,
        };
        let route_timing = std::cell::Cell::new(None);
        let outcome = run_clif_jit_on_device_with(
            &config(),
            &entry,
            &[],
            DeviceSelection::Cpu,
            CpuDeviceShape::default(),
            Route::Explicit {
                rendering: &rendering,
                stats: true,
                route_timing: &route_timing,
            },
            false,
            refuse_host,
        );
        let timing = route_timing.get().expect("route preparation was timed");
        assert!(timing.package_analysis_ns > 0);
        assert!(timing.mir_lowering_ns > 0);
        if source.contains("tensor") {
            let DeviceJitOutcome::Refused(diagnostics) = outcome else {
                panic!("bridge route must refuse stats before execution");
            };
            assert_eq!(
                diagnostics[0].diagnostic_id,
                Some(radix::module::diagnostics::DiagnosticId::EngineRefused)
            );
        } else {
            assert!(matches!(outcome, DeviceJitOutcome::KernelFree));
        }
    }
}

#[test]
fn explicit_stats_failed_preparation_has_no_route_timing() {
    let (_dir, entry) = entry_for("main { let");
    let rendering = FailureRendering {
        mode: radix::services::DiagnosticMode::Normal,
        pack: None,
    };
    let route_timing = std::cell::Cell::new(None);
    let outcome = run_clif_jit_on_device_with(
        &config(),
        &entry,
        &[],
        DeviceSelection::Cpu,
        CpuDeviceShape::default(),
        Route::Explicit {
            rendering: &rendering,
            stats: true,
            route_timing: &route_timing,
        },
        false,
        refuse_host,
    );
    assert!(matches!(outcome, DeviceJitOutcome::PrepareFailed(_)));
    assert_eq!(route_timing.get(), None);
}
