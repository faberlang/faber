use crate::driver::{Config, ModuleCompileRequest, Session, compile};

static OUTPUT: std::sync::Mutex<Vec<i64>> = std::sync::Mutex::new(Vec::new());
unsafe extern "C" fn print_int(_: *const std::ffi::c_void, _: i32, value: i64) {
    OUTPUT.lock().unwrap().push(value);
}

#[cfg(feature = "hir-rust")]
#[test]
fn width_constant_rust_emission() {
    let session = Session::new(
        Config::default()
            .with_target(crate::codegen::Target::HirRust)
            .with_dev_locale_root(),
    );
    let source = include_str!("../../../../corpus/behavior/width-constant/en-exec/main.fab");
    let result = compile(&session, "width-constant.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "{:?}", result.diagnostics);
    let Some(crate::Output::Rust(output)) = result.output else {
        panic!("no Rust output")
    };
    assert!(output.code.contains("2147483647"), "{}", output.code);
    assert!(!output.code.contains("I.MAX"), "{}", output.code);
}

#[test]
fn width_constant_clif_execution() {
    faber_cli::package::register_clif_runtime();
    let mut symbols = crate::installed_clif_runtime().unwrap().symbols();
    for (name, address) in &mut symbols {
        if *name == "__faber_clif_v1_print_i64" {
            *address = print_int as *const u8;
        }
    }
    let session = Session::new(
        Config::default()
            .with_target(crate::codegen::Target::MirClif)
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(symbols))),
    );
    let source = include_str!("../../../../corpus/behavior/width-constant/en-exec/main.fab");
    let result = compile(&session, "width-constant.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "{:?}", result.diagnostics);
    let Some(crate::Output::ClifJit(image)) = result.output else {
        panic!("no JIT image")
    };
    OUTPUT.lock().unwrap().clear();
    let mut status = None;
    // SAFETY: the host keeps the arena alive throughout the image call.
    unsafe {
        (crate::installed_clif_host_ops().unwrap().run_with_arena)(Vec::new(), &mut |arena| {
            status = Some((image.program.incipit())(arena.cast_mut()));
        });
    }
    assert_eq!(status, Some(0));
    assert_eq!(*OUTPUT.lock().unwrap(), [i32::MAX as i64, i32::MAX as i64, i64::MIN]);
}

#[test]
fn width_constant_narrow_clif_refusal() {
    let source = r#"+++
locale = "en"
+++
const signed[7] lo = i7.MIN
const signed[7] hi = i7.MAX
const unsigned[5] top = u5.MAX
main {
    assert lo ≡ -64
    assert hi ≡ 63
    assert top ≡ 31
}
"#;
    faber_cli::package::register_clif_runtime();
    let session = Session::new(
        Config::default()
            .with_target(crate::codegen::Target::MirClif)
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
    );
    let result = compile(&session, "width-narrow.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.code.as_deref() == Some("E1765")
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "issue" && arg.value == "non_native_int_width_target_unsupported_not_yet")
        }),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn width_constant_generic_kernel_lowers_to_mir() {
    let source = r#"+++
locale = "en"
+++
@ public
kernel fill<float F, size N>(tensor<F, [N]> src, mut tensor<F, [N]> dst) → void {
    const F limit = F.MAX
    for from src at [i] thread lane let value {
        dst[[i]] ← limit
    }
}
main {
    let size N ← 2
    let tensor<f32, [size N]> src ← tensor<f32, [size N]> {}
    mut tensor<f32, [size N]> dst ← tensor<f32, [size N]> {}
    fill(src, mut dst)
    assert dst[[0]] ≡ f32.MAX
}
"#;
    let config = Config::default().with_target(crate::codegen::Target::MirClif);
    let mut unit =
        crate::program::analyze_prepared_program_name(&Session::new(config.clone()), "width-kernel.fab", source)
            .expect("kernel analyzes");
    crate::driver::qualify_for_target(&mut unit, &config, "width-kernel.fab", source).expect("kernel specializes");
    let lowered = crate::mir::lower_analyzed_unit(unit.application_view(), crate::mir::MirLoweringOptions::default())
        .expect("device MIR lowers");
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program lowers");
    let (kernel, emission) = device
        .kernels
        .iter()
        .zip(&emissions)
        .next()
        .expect("specialized kernel reaches KIR planning");
    let radix_kir_lower::CollectionKernelPlan::LaneGrid { source_resource, rank, nested_workgroup, .. } = &kernel.plan
    else {
        panic!("expected lane grid: {:?}", kernel.plan);
    };
    let kir = radix_kir_lower::lane::lower_lane_kernel_with_prelaunch(
        &radix_kir_lower::lane::LaneKernel {
            name: &kernel.entry,
            function: &emission.function,
            signature: &emission.signature,
            context: lowered.validated.validation(),
            domain: *source_resource,
            rank: *rank,
            nested_workgroup: *nested_workgroup,
            functions: &lowered.validated.program().functions,
            recoverable: &[],
            checked_slots: &[],
        },
        None,
        &radix_kir::Target::cranelift(),
        radix_kir::KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .expect("specialized kernel lowers to KIR");
    assert!(!kir.stages.is_empty());

    faber_cli::package::register_clif_runtime();
    let session = Session::new(
        Config::default()
            .with_target(crate::codegen::Target::MirClif)
            .with_dev_locale_root()
            .with_host_kernels()
            .with_clif_engine(crate::ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
    );
    let result = compile(&session, "width-kernel.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "{:?}", result.diagnostics);
    let Some(crate::Output::ClifJit(image)) = result.output else {
        panic!("no JIT image")
    };
    let mut status = None;
    // SAFETY: the arena lives for the duration of the compiled entry call.
    unsafe {
        (crate::installed_clif_host_ops().unwrap().run_with_arena)(Vec::new(), &mut |arena| {
            status = Some((image.program.incipit())(arena.cast_mut()));
        });
    }
    assert_eq!(status, Some(0));
}
