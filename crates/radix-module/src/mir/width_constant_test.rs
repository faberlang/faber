use crate::driver::{Config, ModuleCompileRequest, Session, compile};

const HOST: &str = r#"+++
locale = "en"
+++
fn maximum<signed I>(I x) → I {
    const I limit = I.MAX
    return limit
}
fn endpoint_delta<signed I>(I x) → I {
    const I limit = I.MAX
    const I zero = limit - limit
    const I one = zero + 1
    return one
}
main {
    print i32.MAX
    print maximum(1 ↦ i32)
    print i64.MIN
    print endpoint_delta(1 ↦ i32)
}
"#;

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
    let result = compile(&session, "width-constant.fab", HOST, ModuleCompileRequest::default());
    assert!(result.success(), "{:?}", result.diagnostics);
    let Some(crate::Output::Rust(output)) = result.output else {
        panic!("no Rust output")
    };
    assert!(output.code.contains("2147483647"), "{}", output.code);
    assert!(!output.code.contains("I.MAX"), "{}", output.code);
    assert!(output.code.contains("let l_one: i32 = 1"), "{}", output.code);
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
    let result = compile(&session, "width-constant.fab", HOST, ModuleCompileRequest::default());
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
    // The last line is the deferred `limit - limit + 1` chain evaluated with
    // the `i32` witness before the instance was published.
    assert_eq!(*OUTPUT.lock().unwrap(), [i32::MAX as i64, i32::MAX as i64, i64::MIN, 1]);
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
    const F folded = limit - (limit - limit)
    for from src at [i] thread lane let value {
        dst[[i]] ← folded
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
    let max = f64::from(f32::MAX);
    assert!(emission.function.blocks.iter().flat_map(|block| &block.statements).any(|statement| {
        matches!(&statement.kind, radix_mir::MirStatementKind::Assign { value, .. }
            if matches!(value.kind, radix_mir::MirValueKind::Operand(radix_mir::MirOperand::Constant(radix_mir::MirConstant::Float(raw))) if raw.to_bits() == max.to_bits())
            && radix_types::effective_width(&unit.types, value.ty.semantic_id()) == Some(radix_types::NumericWidth::F32))
    }), "no typed f32.MAX in {:?}", emission.function);
    assert!(
        !emission
            .function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| {
                matches!(&statement.kind, radix_mir::MirStatementKind::Assign { value, .. }
                if matches!(value.kind, radix_mir::MirValueKind::Binary { op: radix_mir::MirBinOp::Sub, .. }))
            }),
        "the deferred initializer must not execute subtraction in the kernel"
    );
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
    let mut typed_max = false;
    for stage in &kir.stages {
        if let radix_kir::StageWork::Kernel(kernel) = &stage.work {
            radix_kir::for_each_expr_in_block(&kernel.body, &mut |expr| {
                typed_max |= matches!(expr,
                    radix_kir::Expr::Const(radix_kir::ir::Constant::Float { ty: radix_kir::ScalarType::F32, value })
                    if value.to_bits() == max.to_bits());
            });
        }
    }
    assert!(typed_max, "no typed f32.MAX in {kir:?}");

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

#[test]
fn width_constant_clif_executes_float_width_matrix_and_unsigned_endpoint() {
    faber_cli::package::register_clif_runtime();
    let session = Session::new(
        Config::default()
            .with_target(crate::codegen::Target::MirClif)
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
    );
    for (width, max) in [
        ("f16", "65504.0"),
        ("bf16", "3.3895313892515355e38"),
        ("f32", "3.4028234663852886e38"),
        ("f64", "1.7976931348623157e308"),
    ] {
        let source = format!(
            r#"+++
locale = "en"
+++
fn check<float F>(F hi, F lo) → bool {{
    const F upper = F.MAX
    const F lower = F.MIN
    const F positive = F.INFINITY
    const F negative = F.NEG_INFINITY
    const F quiet = F.NAN
    return (hi ≡ upper) and (lo ≡ lower) and (upper ≺ positive) and (negative ≺ lower) and not (quiet ≡ quiet)
}}
fn unsigned_max<unsigned U>(U x) → U {{
    const U top = U.MAX
    return top
}}
main {{
    let {width} hi ← {max}
    let {width} lo ← -{max}
    assert check(hi, lo)
    assert unsigned_max<u64>(0) ≡ 18446744073709551615
    assert int.MIN ≡ i64.MIN
    assert float.MAX ≡ f64.MAX
    assert float.MIN ≡ f64.MIN
    assert float.INFINITY ≡ f64.INFINITY
    assert float.NEG_INFINITY ≡ f64.NEG_INFINITY
    assert not (float.NAN ≡ float.NAN)
}}
"#
        );
        let result = compile(&session, "width-matrix.fab", &source, ModuleCompileRequest::default());
        assert!(result.success(), "{width}: {:?}", result.diagnostics);
        let Some(crate::Output::ClifJit(image)) = result.output else {
            panic!("no JIT image for {width}")
        };
        let mut status = None;
        // SAFETY: the arena lives for the duration of the compiled entry call.
        unsafe {
            (crate::installed_clif_host_ops().unwrap().run_with_arena)(Vec::new(), &mut |arena| {
                status = Some((image.program.incipit())(arena.cast_mut()));
            });
        }
        assert_eq!(status, Some(0), "{width}");
    }
}
