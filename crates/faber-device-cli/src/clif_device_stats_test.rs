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
    radix::module::driver::Config::default().with_target(radix::module::codegen::Target::MirClif)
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

#[test]
fn emit_jit_device_stats_forwards_span_avoidable_rows() {
    use faber_device_runtime::device::DispatcherReceipt;
    use faber_device_runtime::radix_device_core::runtime::SpanFallback;
    use faber_device_runtime::receipt::SpanAvoidable;
    use std::cell::RefCell;

    let captured: std::rc::Rc<RefCell<Option<(DeviceRunReceipt, i32)>>> =
        std::rc::Rc::new(RefCell::new(None));
    let slot = std::rc::Rc::clone(&captured);
    let reporter: JitStatsReporter = std::rc::Rc::new(move |receipt, _stats, exit| {
        *slot.borrow_mut() = Some((receipt, exit));
    });
    let receipt = DispatcherReceipt {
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
        span_avoidable: vec![(
            "k0".to_owned(),
            SessionKernelDispatcher::test_first_fallback_avoidable(SpanFallback::Recipe),
        )],
        kir_launches: Vec::new(),
        kir_not_yet: Vec::new(),
        kir_stage_launches: 0,
        old_path: Vec::new(),
        stream: Default::default(),
    };
    emit_jit_device_stats(&reporter, &receipt, None, 0, &JitBuildPhases::default());
    let (emitted, exit) = captured.borrow().clone().expect("reported");
    assert_eq!(exit, 0);
    assert_eq!(
        emitted.span_avoidable,
        vec![SpanAvoidable {
            entry: "k0".to_owned(),
            kind: "first-broadcast",
            avoidable: "first-fallback",
            detail: Some("recipe".to_owned()),
        }]
    );
}

#[test]
fn emit_jit_device_stats_forwards_kir_prepare_and_distinct_launched_entries() {
    use faber_device_runtime::device::DispatcherReceipt;
    use faber_device_runtime::receipt::KirSessionPrepareReceipt;
    use std::cell::RefCell;

    let captured: std::rc::Rc<RefCell<Option<(DeviceRunReceipt, i32)>>> =
        std::rc::Rc::new(RefCell::new(None));
    let slot = std::rc::Rc::clone(&captured);
    let reporter: JitStatsReporter = std::rc::Rc::new(move |receipt, _stats, exit| {
        *slot.borrow_mut() = Some((receipt, exit));
    });
    let receipt = DispatcherReceipt {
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
        kir_launches: vec![
            ("k0".to_owned(), "c0".to_owned(), "metal".to_owned(), 2),
            ("k0".to_owned(), "c1".to_owned(), "metal".to_owned(), 1),
            ("k_zero".to_owned(), "c0".to_owned(), "metal".to_owned(), 0),
        ],
        kir_not_yet: Vec::new(),
        kir_stage_launches: 3,
        old_path: vec![
            (
                "k0".to_owned(),
                "metal".to_owned(),
                "r".to_owned(),
                1,
                1,
                None,
            ),
            (
                "k1".to_owned(),
                "metal".to_owned(),
                "r".to_owned(),
                1,
                1,
                None,
            ),
            (
                "k_fused".to_owned(),
                "metal".to_owned(),
                "fused".to_owned(),
                2,
                0,
                None,
            ),
        ],
        stream: Default::default(),
    };
    let mut phases = JitBuildPhases::default();
    let mut batch_sizes = std::collections::BTreeMap::new();
    batch_sizes.insert(1, 2);
    phases.kir_prepare = Some(KirSessionPrepareReceipt {
        total_ns: 500,
        classification_lowering_ns: 100,
        input_serialize_ns: 20,
        discovery_capability_ns: 80,
        child_invoke_ns: 200,
        response_parse_validate_ns: 40,
        sink_finalize_ns: 30,
        residual_ns: 30,
        image_kernel_count: 4,
        prepared_class_programs: 2,
        emit_batch_sizes: batch_sizes,
        capability_processes: 2,
        emit_processes: 2,
        distinct_launched_entries: 0,
    });
    emit_jit_device_stats(&reporter, &receipt, None, 0, &phases);
    let (emitted, exit) = captured.borrow().clone().expect("reported");
    assert_eq!(exit, 0);
    let prep = emitted.kir_prepare.expect("kir_prepare forwarded");
    assert_eq!(prep.image_kernel_count, 4);
    assert_eq!(prep.prepared_class_programs, 2);
    // Distinct launched entries: {k0, k1} (k_zero has calls=0, k_fused has launches=0).
    assert_eq!(prep.distinct_launched_entries, 2);
}
