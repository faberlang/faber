//! MIR monomorphization and HIR legality tests for `kernel k<float F, size N>`.

use crate::codegen::Target;
use crate::driver::{Config, Session, qualify_for_target};
use crate::mir::{MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;
use radix_mir::{MirDeviceRole, MirFunction, MirType};
use radix_types::{NumericWidth, Primitive, Type};

fn english(source: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\n{source}")
}

fn with_device_mir(source: &str, check: impl FnOnce(&crate::mir::LoweredMirUnit<'_>)) {
    let config = Config::default().with_target(Target::MirClif);
    let session = Session::new(config.clone());
    let wrapped = english(source);
    let mut unit = analyze_prepared_program_name(&session, "float-generic-kernel.fab", &wrapped)
        .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"));
    qualify_for_target(&mut unit, &config, "float-generic-kernel.fab", &wrapped)
        .unwrap_or_else(|errors| panic!("qualify_for_target must succeed: {errors:?}"));
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("MIR lowering must succeed: {errors:?}"));
    check(&lowered);
}

fn has_float_width_param(func: &MirFunction, types: &radix_types::TypeTable, width: NumericWidth) -> bool {
    func.params.iter().any(|param| {
        matches!(
            types.get(param.ty.semantic_id()),
            Type::SizedNumeric(Primitive::Float, found) if *found == width
        )
    })
}

fn body_contains_type_param(func: &MirFunction, types: &radix_types::TypeTable) -> bool {
    let is_param = |mir_ty: MirType| radix_mir::generic::type_contains_param(types, mir_ty.semantic_id());
    func.params.iter().any(|p| is_param(p.ty))
        || func.locals.iter().any(|l| is_param(l.ty))
        || func.temps.iter().any(|t| is_param(t.ty))
        || is_param(func.return_ty)
}

#[test]
fn two_kernel_instances_f32_and_f64_substitute_literals_conversions_and_preserve_metadata() {
    with_device_mir(
        r"
@ public
kernel axpy<float F, size N>(
    F alpha,
    tensor<F, [N]> x,
    tensor<F, [N]> y,
    mut tensor<F, [N]> out
) → void {
    for from x at [i] thread lane let xi {
        let F bias ← 0.5
        let F idx_f ← i ↦ F
        out[[i]] ← alpha * xi + y[[i]] + bias + idx_f
    }
}

main {
    let size N ← 2
    let list<f32> xf32 ← [1.0, 2.0]
    let list<f32> yf32 ← [10.0, 20.0]
    let tensor<f32, [size N]> x32 ← xf32 ↦ tensor<f32, [size N]>
    let tensor<f32, [size N]> y32 ← yf32 ↦ tensor<f32, [size N]>
    mut tensor<f32, [size N]> out32 ← yf32 ↦ tensor<f32, [size N]>
    let f32 a32 ← 2.0
    axpy(a32, x32, y32, mut out32)

    let list<f64> xf64 ← [1.0, 2.0]
    let list<f64> yf64 ← [10.0, 20.0]
    let tensor<f64, [size N]> x64 ← xf64 ↦ tensor<f64, [size N]>
    let tensor<f64, [size N]> y64 ← yf64 ↦ tensor<f64, [size N]>
    mut tensor<f64, [size N]> out64 ← yf64 ↦ tensor<f64, [size N]>
    let f64 a64 ← 2.0
    axpy(a64, x64, y64, mut out64)
}
",
        |lowered| {
            let program = lowered.validated.program();
            let types = &*lowered.validated.validation().types;

            let kernel_instances: Vec<&MirFunction> = program
                .functions
                .iter()
                .filter(|func| {
                    lowered
                        .device_function_metadata
                        .get(&func.id)
                        .is_some_and(|meta| meta.role == MirDeviceRole::Kernel)
                })
                .collect();

            let f32_kernels: Vec<&&MirFunction> = kernel_instances
                .iter()
                .filter(|f| has_float_width_param(f, types, NumericWidth::F32))
                .collect();
            let f64_kernels: Vec<&&MirFunction> = kernel_instances
                .iter()
                .filter(|f| has_float_width_param(f, types, NumericWidth::F64))
                .collect();

            assert_eq!(
                f32_kernels.len(),
                1,
                "expected exactly 1 f32 kernel instance, got {}",
                f32_kernels.len()
            );
            assert_eq!(
                f64_kernels.len(),
                1,
                "expected exactly 1 f64 kernel instance, got {}",
                f64_kernels.len()
            );
            assert!(
                !body_contains_type_param(f32_kernels[0], types),
                "f32 kernel instance must have no remaining Type::Param"
            );
            assert!(
                !body_contains_type_param(f64_kernels[0], types),
                "f64 kernel instance must have no remaining Type::Param"
            );
        },
    );
}

#[test]
fn float_generic_kernel_calling_float_generic_helper_keeps_template_and_monomorphizes() {
    let source = r"
@ kernel
fn helper_scale<float F>(F x) → F {
    return x * 2.0
}

@ public
kernel scaled<float F, size N>(tensor<F, [N]> x, mut tensor<F, [N]> out) → void {
    for from x at [i] thread lane let xi {
        out[[i]] ← helper_scale(xi)
    }
}

main {
    let size N ← 2
    let list<f32> xf32 ← [1.0, 2.0]
    let tensor<f32, [size N]> x32 ← xf32 ↦ tensor<f32, [size N]>
    mut tensor<f32, [size N]> out32 ← xf32 ↦ tensor<f32, [size N]>
    scaled(x32, mut out32)

    let list<f64> xf64 ← [1.0, 2.0]
    let tensor<f64, [size N]> x64 ← xf64 ↦ tensor<f64, [size N]>
    mut tensor<f64, [size N]> out64 ← xf64 ↦ tensor<f64, [size N]>
    scaled(x64, mut out64)
}
";
    let config = Config::default().with_target(Target::MirClif);
    let session = Session::new(config.clone());
    let wrapped = english(source);
    let mut unit = analyze_prepared_program_name(&session, "float-generic-kernel.fab", &wrapped)
        .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"));
    qualify_for_target(&mut unit, &config, "float-generic-kernel.fab", &wrapped)
        .unwrap_or_else(|errors| panic!("qualify_for_target must succeed: {errors:?}"));

    // HIR numeric_specialize must keep the `helper_scale` template because `scaled` calls it
    // with symbolic `F`.
    let helper_def = unit
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(func)
                if unit.interner.resolve(func.name) == "helper_scale" && !func.type_params.is_empty() =>
            {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("helper_scale template must be kept in HIR for symbolic kernel caller");

    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("MIR lowering must succeed: {errors:?}"));

    let program = lowered.validated.program();
    let types = &*lowered.validated.validation().types;

    // Verify `helper_scale` was monomorphized to both `f32` and `f64` with no `Type::Param`.
    let helper_instances: Vec<&MirFunction> = lowered
        .monomorphizations
        .iter()
        .filter(|entry| entry.key.source == helper_def)
        .filter_map(|entry| program.functions.iter().find(|f| f.id == entry.function))
        .collect();
    assert_eq!(
        helper_instances.len(),
        2,
        "expected 2 monomorphized helper_scale instances (f32, f64), got {}",
        helper_instances.len()
    );
    assert!(
        helper_instances
            .iter()
            .any(|f| has_float_width_param(f, types, NumericWidth::F32)),
        "expected an f32 helper_scale instance"
    );
    assert!(
        helper_instances
            .iter()
            .any(|f| has_float_width_param(f, types, NumericWidth::F64)),
        "expected an f64 helper_scale instance"
    );
    for func in &helper_instances {
        assert!(!body_contains_type_param(func, types));
    }

    // The helpers are private kernels; their monomorphized instances copy the
    // Kernel role, so the launch-kernel census excludes the helper source.
    let kernel_instances: Vec<&MirFunction> = program
        .functions
        .iter()
        .filter(|func| {
            func.source != Some(helper_def)
                && lowered
                    .device_function_metadata
                    .get(&func.id)
                    .is_some_and(|meta| meta.role == MirDeviceRole::Kernel)
        })
        .collect();
    assert_eq!(kernel_instances.len(), 2);
    for func in &kernel_instances {
        assert!(!body_contains_type_param(func, types));
    }
}

#[test]
fn float_generic_kernel_with_math_methods_lowers_cleanly() {
    with_device_mir(
        r"
@ public
kernel abs_sqrt<float F, size N>(tensor<F, [N]> x, mut tensor<F, [N]> out) → void {
    for from x at [i] thread lane let xi {
        out[[i]] ← xi.abs().sqrt()
    }
}

main {
    let size N ← 2
    let list<f32> xf ← [-4.0, 9.0]
    let tensor<f32, [size N]> x ← xf ↦ tensor<f32, [size N]>
    mut tensor<f32, [size N]> out ← xf ↦ tensor<f32, [size N]>
    abs_sqrt(x, mut out)
}
",
        |lowered| {
            let kernel_instances: Vec<&MirFunction> = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter(|func| {
                    lowered
                        .device_function_metadata
                        .get(&func.id)
                        .is_some_and(|meta| meta.role == MirDeviceRole::Kernel)
                })
                .collect();
            assert_eq!(kernel_instances.len(), 1);
        },
    );
}

#[test]
fn float_generic_kernel_refuses_f_plus_f64() {
    let config = Config::default().with_target(Target::MirClif);
    let session = Session::new(config);
    let wrapped = english(
        r"
@ public
kernel mix<float F, size N>(tensor<F, [N]> x, mut tensor<F, [N]> out) → void {
    for from x at [i] thread lane let xi {
        let f64 c ← 1.0
        out[[i]] ← xi + c
    }
}

main {
    let size N ← 2
    let list<f32> xf ← [1.0, 2.0]
    let tensor<f32, [size N]> x ← xf ↦ tensor<f32, [size N]>
    mut tensor<f32, [size N]> out ← xf ↦ tensor<f32, [size N]>
    mix(x, mut out)
}
",
    );
    let Err(err) = analyze_prepared_program_name(&session, "mix.fab", &wrapped) else {
        panic!("F + f64 inside a generic kernel must be refused");
    };
    assert!(
        err.iter()
            .any(|diag| diag.issue() == Some("numeric_arithmetic_operands_identical")),
        "expected numeric_arithmetic_operands_identical, got: {err:?}"
    );
}

#[test]
fn hir_rust_target_specializes_float_generic_kernel() {
    let config = Config::default().with_target(Target::HirRust);
    let session = Session::new(config.clone());
    let wrapped = english(
        r"
@ public
kernel axpy<float F, size N>(
    F alpha,
    tensor<F, [N]> x,
    tensor<F, [N]> y,
    mut tensor<F, [N]> out
) → void {
    for from x at [i] thread lane let xi {
        out[[i]] ← alpha * xi + y[[i]]
    }
}

main {
    let size N ← 4
    let list<f32> xf ← [1.0, 2.0, 3.0, 4.0]
    let list<f32> yf ← [10.0, 20.0, 30.0, 40.0]
    let tensor<f32, [size N]> x ← xf ↦ tensor<f32, [size N]>
    let tensor<f32, [size N]> y ← yf ↦ tensor<f32, [size N]>
    mut tensor<f32, [size N]> out ← yf ↦ tensor<f32, [size N]>
    let f32 alpha ← 2.0
    axpy(alpha, x, y, mut out)
}
",
    );
    let mut unit = analyze_prepared_program_name(&session, "axpy-rust.fab", &wrapped)
        .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"));
    qualify_for_target(&mut unit, &config, "axpy-rust.fab", &wrapped)
        .unwrap_or_else(|errors| panic!("qualify_for_target must succeed: {errors:?}"));
    let names: Vec<String> = unit
        .hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(func) => Some(unit.interner.resolve(func.name).to_owned()),
            _ => None,
        })
        .collect();
    assert!(
        names.contains(&"axpy__f32".to_owned()),
        "expected axpy__f32 in HIR, got {names:?}"
    );
}

#[test]
fn policy_dispatch_generic_kernel_specializes_and_lowers_to_mir() {
    with_device_mir(
        r"
enum Layout {
    interleaved,
    half
}

@ public
kernel scale_layout<size N, via Layout ∈ Layout = interleaved>(
    tensor<f32, [N]> x,
    mut tensor<f32, [N]> out
) → void {
    for from x at [i] thread lane let v {
        let f32 factor ← Layout ≡ half ✓ 2.0 ✗ 3.0
        match Layout {
            case half {
                out[[i]] ← v * factor + 1.0
            }
            case interleaved {
                out[[i]] ← v * factor - 1.0
            }
        }
    }
}

main {
    let size N ← 2
    let list<f32> xf ← [1.0, 2.0]
    let tensor<f32, [size N]> x ← xf ↦ tensor<f32, [size N]>
    mut tensor<f32, [size N]> out ← xf ↦ tensor<f32, [size N]>
    scale_layout(x, mut out)
    scale_layout<via half>(x, mut out)
}
",
        |lowered| {
            let program = lowered.validated.program();
            let kernel_count = program
                .functions
                .iter()
                .filter(|func| {
                    lowered
                        .device_function_metadata
                        .get(&func.id)
                        .is_some_and(|meta| meta.role == MirDeviceRole::Kernel)
                })
                .count();
            assert_eq!(
                kernel_count, 2,
                "expected two specialized kernel instances (interleaved + half), got {kernel_count}"
            );
        },
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn policy_dispatch_behavior_corpus_cases_run_on_clif_jit() {
    use crate::Output;
    use crate::driver::{ModuleCompileRequest, compile};
    use std::ffi::c_void;
    use std::sync::Mutex;

    static TRAPS: Mutex<Vec<String>> = Mutex::new(Vec::new());
    extern "C" fn boundary(_: *const c_void) {}
    extern "C" fn tokens(
        _: *const c_void,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
    ) {
    }
    unsafe extern "C" fn trap(suffix: *const u8, length: i64) {
        let text = unsafe { std::slice::from_raw_parts(suffix, length.max(0) as usize) };
        TRAPS
            .lock()
            .unwrap()
            .push(String::from_utf8_lossy(text).into_owned());
    }
    unsafe extern "C" fn print_int(arena: *mut Vec<i64>, _: i32, value: i64) {
        unsafe { &mut *arena }.push(value);
    }
    extern "C" fn unexpected() {
        std::process::abort()
    }

    let cases = [
        "corpus/behavior/generic-params/policy-dispatch-both-members-and-default-en/main.fab",
        "corpus/behavior/generic-params/policy-dispatch-predicate-and-subset-forward-en/main.fab",
    ];
    for case in cases {
        let path = std::env::current_dir()
            .expect("current package directory")
            .join("../../")
            .join(case);
        let fixture = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {case}: {err}"));
        let (front_and_src, expected) = fixture
            .split_once("+++ text stdout\n")
            .expect("fixture has stdout section");
        let symbols = radix_mir_clif::abi::RUNTIME_SYMBOLS
            .iter()
            .map(|symbol| {
                (
                    symbol.name,
                    match symbol.name {
                        "__faber_clif_v1_call_enter" | "__faber_clif_v1_call_leave" => boundary as *const u8,
                        "__faber_clif_v1_set_display_tokens" => tokens as *const u8,
                        "__faber_clif_v1_print_i64" => print_int as *const u8,
                        "__faber_clif_v1_trap" => trap as *const u8,
                        _ => unexpected as *const u8,
                    },
                )
            })
            .collect();
        TRAPS.lock().unwrap().clear();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(symbols))),
        );
        let result = compile(&session, case, front_and_src, ModuleCompileRequest::default());
        assert!(result.success(), "clif compile failed for {case}: {:?}", result.diagnostics);
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("expected ClifJit output for {case}");
        };
        let mut printed = Vec::<i64>::new();
        let status = unsafe { (output.program.incipit())((&raw mut printed).cast()) };
        assert_eq!(status, 0, "non-zero status for {case}");
        assert!(
            TRAPS.lock().unwrap().is_empty(),
            "unexpected traps for {case}: {:?}",
            TRAPS.lock().unwrap()
        );
        let actual: Vec<String> = printed.iter().map(ToString::to_string).collect();
        let expected_lines: Vec<String> = expected.lines().map(str::to_owned).collect();
        assert_eq!(actual, expected_lines, "stdout mismatch for {case}");
    }
}

#[test]
fn policy_dispatch_reject_corpus_cases_emit_declared_diagnostics() {
    let cases = [
        (
            "corpus/behavior/generic-params/rejects-policy-dispatch-non-exhaustive-en/main.fab",
            "SEM040",
            "missing_cases",
        ),
        (
            "corpus/behavior/generic-params/rejects-policy-dispatch-foreign-member-en/main.fab",
            "SEM011",
            "policy_arg_outside_domain",
        ),
        (
            "corpus/behavior/generic-params/rejects-policy-predicate-foreign-member-en/main.fab",
            "SEM011",
            "policy_arg_outside_domain",
        ),
    ];
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root(),
    );
    for (case, expected_code, expected_issue) in cases {
        let path = std::env::current_dir()
            .expect("current package directory")
            .join("../../")
            .join(case);
        let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {case}: {err}"));
        let Err(errors) = analyze_prepared_program_name(&session, case, &source) else {
            panic!("reject case {case} must fail analysis");
        };
        assert!(
            errors.iter().any(|diag| {
                diag.code == Some(expected_code)
                    && diag
                        .args
                        .iter()
                        .any(|arg| arg.name == "issue" && arg.value == expected_issue)
            }),
            "expected {expected_code}:{expected_issue} for {case}, got {errors:?}"
        );
    }
}
