//! MIR monomorphization, HIR legality, and target-width checks for `signed I`, `unsigned U`, and `bits B` kernels.

use crate::codegen::Target;
use crate::driver::{Config, Session, qualify_for_target};
use crate::mir::{MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;
use radix_mir::device::{MirDeviceBackend, functions_refused_by};
use radix_mir::{MirDeviceRole, MirFunction, MirType};
use radix_types::{BitsWidth, NumericWidth, Primitive, Type};

fn english(source: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\n{source}")
}

fn with_device_mir_for_target(target: Target, source: &str, check: impl FnOnce(&crate::mir::LoweredMirUnit<'_>)) {
    let config = Config::default().with_target(target);
    let session = Session::new(config.clone());
    let wrapped = english(source);
    let mut unit = analyze_prepared_program_name(&session, "integer-generic-kernel.fab", &wrapped)
        .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"));
    qualify_for_target(&mut unit, &config, "integer-generic-kernel.fab", &wrapped)
        .unwrap_or_else(|errors| panic!("qualify_for_target must succeed: {errors:?}"));
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("MIR lowering must succeed: {errors:?}"));
    check(&lowered);
}

fn with_device_mir(source: &str, check: impl FnOnce(&crate::mir::LoweredMirUnit<'_>)) {
    with_device_mir_for_target(Target::MirClif, source, check);
}

fn has_int_width_param(func: &MirFunction, types: &radix_types::TypeTable, width: NumericWidth) -> bool {
    func.params
        .iter()
        .any(|param| match types.get(param.ty.semantic_id()) {
            Type::Tensor(elem, _) => matches!(
                types.get(*elem),
                Type::SizedNumeric(Primitive::Int, found) if *found == width
            ),
            _ => false,
        })
}

fn has_float_width_param(func: &MirFunction, types: &radix_types::TypeTable, width: NumericWidth) -> bool {
    func.params.iter().any(|param| {
        matches!(
            types.get(param.ty.semantic_id()),
            Type::SizedNumeric(Primitive::Float, found) if *found == width
        )
    })
}

fn has_bits_width_param(func: &MirFunction, types: &radix_types::TypeTable, width: BitsWidth) -> bool {
    func.params
        .iter()
        .any(|param| match types.get(param.ty.semantic_id()) {
            Type::Tensor(elem, _) => matches!(types.get(*elem), Type::Bits(found) if *found == width),
            _ => false,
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
fn signed_kernel_instances_i32_and_i64_substitute_literals_conversions_and_preserve_metadata() {
    with_device_mir(
        r"
@ public
kernel signed_axpy<signed I, size N>(
    I alpha,
    tensor<I, [N]> x,
    tensor<I, [N]> y,
    mut tensor<I, [N]> out
) → void {
    for from x at [i] thread lane let xi {
        let I bias ← 3
        let I neg ← -xi
        let I idx_i ← i ↦ I
        out[[i]] ← alpha * neg.abs() + y[[i]] + bias + idx_i
    }
}

main {
    let size N ← 2
    let list<i32> xi32 ← [-1, 2]
    let list<i32> yi32 ← [10, 20]
    let tensor<i32, [size N]> x32 ← xi32 ↦ tensor<i32, [size N]>
    let tensor<i32, [size N]> y32 ← yi32 ↦ tensor<i32, [size N]>
    mut tensor<i32, [size N]> out32 ← yi32 ↦ tensor<i32, [size N]>
    let i32 a32 ← 2
    signed_axpy(a32, x32, y32, mut out32)

    let list<i64> xi64 ← [1, 2]
    let list<i64> yi64 ← [10, 20]
    let tensor<i64, [size N]> x64 ← xi64 ↦ tensor<i64, [size N]>
    let tensor<i64, [size N]> y64 ← yi64 ↦ tensor<i64, [size N]>
    mut tensor<i64, [size N]> out64 ← yi64 ↦ tensor<i64, [size N]>
    let i64 a64 ← 2
    signed_axpy(a64, x64, y64, mut out64)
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

            let i32_kernels: Vec<&&MirFunction> = kernel_instances
                .iter()
                .filter(|f| has_int_width_param(f, types, NumericWidth::I32))
                .collect();
            let i64_kernels: Vec<&&MirFunction> = kernel_instances
                .iter()
                .filter(|f| has_int_width_param(f, types, NumericWidth::I64))
                .collect();

            assert_eq!(i32_kernels.len(), 1, "expected 1 i32 kernel instance");
            assert_eq!(i64_kernels.len(), 1, "expected 1 i64 kernel instance");
            assert!(!body_contains_type_param(i32_kernels[0], types));
            assert!(!body_contains_type_param(i64_kernels[0], types));
        },
    );
}

#[test]
fn unsigned_kernel_instances_u32_and_u64_including_above_i64_max_literal_lower_cleanly() {
    with_device_mir(
        r"
@ public
kernel unsigned_axpy<unsigned U, size N>(
    U alpha,
    tensor<U, [N]> x,
    tensor<U, [N]> y,
    mut tensor<U, [N]> out
) → void {
    for from x at [i] thread lane let xi {
        let U bias ← 3
        let U idx_u ← i ↦ U
        out[[i]] ← alpha * xi + y[[i]] + bias + idx_u
    }
}

@ public
kernel unsigned_hi_literal<unsigned U, size N>(
    tensor<U, [N]> x,
    mut tensor<U, [N]> out
) → void {
    for from x at [i] thread lane let xi {
        let U big ← 9223372036854775808
        out[[i]] ← xi + big
    }
}

main {
    let size N ← 2
    let list<u32> xu32 ← [1, 2]
    let list<u32> yu32 ← [10, 20]
    let tensor<u32, [size N]> x32 ← xu32 ↦ tensor<u32, [size N]>
    let tensor<u32, [size N]> y32 ← yu32 ↦ tensor<u32, [size N]>
    mut tensor<u32, [size N]> out32 ← yu32 ↦ tensor<u32, [size N]>
    let u32 a32 ← 2
    unsigned_axpy(a32, x32, y32, mut out32)

    let list<u64> xu64 ← [1, 2]
    let list<u64> yu64 ← [10, 20]
    let tensor<u64, [size N]> x64 ← xu64 ↦ tensor<u64, [size N]>
    let tensor<u64, [size N]> y64 ← yu64 ↦ tensor<u64, [size N]>
    mut tensor<u64, [size N]> out64 ← yu64 ↦ tensor<u64, [size N]>
    let u64 a64 ← 2
    unsigned_axpy(a64, x64, y64, mut out64)
    unsigned_hi_literal(x64, mut out64)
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

            let u32_kernels: Vec<&&MirFunction> = kernel_instances
                .iter()
                .filter(|f| has_int_width_param(f, types, NumericWidth::U32))
                .collect();
            let u64_kernels: Vec<&&MirFunction> = kernel_instances
                .iter()
                .filter(|f| has_int_width_param(f, types, NumericWidth::U64))
                .collect();

            assert_eq!(u32_kernels.len(), 1, "expected 1 u32 kernel instance");
            assert_eq!(u64_kernels.len(), 2, "expected 2 u64 kernel instances");
            for func in kernel_instances {
                assert!(!body_contains_type_param(func, types));
            }
        },
    );
}

#[test]
fn mixed_float_and_signed_kernel_monomorphizes_cleanly() {
    with_device_mir(
        r"
@ public
kernel mixed_scale<float F, signed I, size N>(
    F scale,
    tensor<I, [N]> x,
    mut tensor<F, [N]> out
) → void {
    for from x at [i] thread lane let xi {
        let F xf ← xi ↦ F
        out[[i]] ← xf * scale
    }
}

main {
    let size N ← 2
    let list<i32> xi32 ← [-1, 2]
    let tensor<i32, [size N]> x32 ← xi32 ↦ tensor<i32, [size N]>
    let list<f32> fl ← [0.0, 0.0]
    mut tensor<f32, [size N]> out32 ← fl ↦ tensor<f32, [size N]>
    let f32 scale ← 2.5
    mixed_scale(scale, x32, mut out32)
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
            assert_eq!(kernel_instances.len(), 1);
            assert!(has_float_width_param(kernel_instances[0], types, NumericWidth::F32));
            assert!(!body_contains_type_param(kernel_instances[0], types));
        },
    );
}

#[test]
fn signed_and_unsigned_kernels_calling_generic_helpers_monomorphize() {
    let source = r"
@ kernel
fn helper_signed<signed I>(I x) → I {
    return x + 1
}

@ kernel
fn helper_unsigned<unsigned U>(U x) → U {
    return x + 2
}

@ public
kernel k_signed<signed I, size N>(tensor<I, [N]> x, mut tensor<I, [N]> out) → void {
    for from x at [i] thread lane let xi {
        out[[i]] ← helper_signed(xi)
    }
}

@ public
kernel k_unsigned<unsigned U, size N>(tensor<U, [N]> x, mut tensor<U, [N]> out) → void {
    for from x at [i] thread lane let xi {
        out[[i]] ← helper_unsigned(xi)
    }
}

main {
    let size N ← 2
    let list<i32> xi ← [1, 2]
    let tensor<i32, [size N]> x32 ← xi ↦ tensor<i32, [size N]>
    mut tensor<i32, [size N]> out32 ← xi ↦ tensor<i32, [size N]>
    k_signed(x32, mut out32)

    let list<u32> xu ← [1, 2]
    let tensor<u32, [size N]> u32_in ← xu ↦ tensor<u32, [size N]>
    mut tensor<u32, [size N]> u32_out ← xu ↦ tensor<u32, [size N]>
    k_unsigned(u32_in, mut u32_out)
}
";
    let config = Config::default().with_target(Target::MirClif);
    let session = Session::new(config.clone());
    let wrapped = english(source);
    let mut unit = analyze_prepared_program_name(&session, "integer-generic-kernel.fab", &wrapped)
        .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"));
    qualify_for_target(&mut unit, &config, "integer-generic-kernel.fab", &wrapped)
        .unwrap_or_else(|errors| panic!("qualify_for_target must succeed: {errors:?}"));

    let helper_defs: Vec<_> = unit
        .hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(func)
                if matches!(unit.interner.resolve(func.name), "helper_signed" | "helper_unsigned")
                    && !func.type_params.is_empty() =>
            {
                Some(item.def_id)
            }
            _ => None,
        })
        .collect();
    assert_eq!(helper_defs.len(), 2, "helper templates must resolve in HIR");

    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("MIR lowering must succeed: {errors:?}"));

    let program = lowered.validated.program();
    let types = &*lowered.validated.validation().types;

    let kernel_role_instances: Vec<&MirFunction> = program
        .functions
        .iter()
        .filter(|func| {
            lowered
                .device_function_metadata
                .get(&func.id)
                .is_some_and(|meta| meta.role == MirDeviceRole::Kernel)
        })
        .collect();

    // The helpers are private kernels; their monomorphized instances copy the
    // Kernel role, so the launch-kernel census excludes the helper sources.
    let launch_kernels: Vec<&&MirFunction> = kernel_role_instances
        .iter()
        .filter(|func| !func.source.is_some_and(|src| helper_defs.contains(&src)))
        .collect();
    assert_eq!(launch_kernels.len(), 2);

    // Every Kernel-role instance, helper instances included, must have no
    // remaining Type::Param.
    for func in &kernel_role_instances {
        assert!(!body_contains_type_param(func, types));
    }
}

#[test]
fn metal_target_admits_32bit_and_64bit_integer_kernel_instances() {
    with_device_mir_for_target(
        Target::MirMetal,
        r"
@ public
kernel add_bias<signed I, size N>(tensor<I, [N]> x, mut tensor<I, [N]> out) → void {
    for from x at [i] thread lane let xi {
        let I bias ← 3
        out[[i]] ← xi + bias
    }
}

main {
    let size N ← 2
    let list<i32> xi32 ← [1, 2]
    let tensor<i32, [size N]> x32 ← xi32 ↦ tensor<i32, [size N]>
    mut tensor<i32, [size N]> out32 ← xi32 ↦ tensor<i32, [size N]>
    add_bias(x32, mut out32)

    let list<i64> xi64 ← [1, 2]
    let tensor<i64, [size N]> x64 ← xi64 ↦ tensor<i64, [size N]>
    mut tensor<i64, [size N]> out64 ← xi64 ↦ tensor<i64, [size N]>
    add_bias(x64, mut out64)
}
",
        |lowered| {
            let program = lowered.validated.program();
            let types = &*lowered.validated.validation().types;
            let refused = functions_refused_by(&lowered.device_function_metadata, MirDeviceBackend::Metal);

            let i32_func = program
                .functions
                .iter()
                .find(|f| {
                    lowered
                        .device_function_metadata
                        .get(&f.id)
                        .is_some_and(|m| m.role == MirDeviceRole::Kernel)
                        && has_int_width_param(f, types, NumericWidth::I32)
                })
                .expect("i32 kernel instance");
            let i64_func = program
                .functions
                .iter()
                .find(|f| {
                    lowered
                        .device_function_metadata
                        .get(&f.id)
                        .is_some_and(|m| m.role == MirDeviceRole::Kernel)
                        && has_int_width_param(f, types, NumericWidth::I64)
                })
                .expect("i64 kernel instance");

            assert!(!body_contains_type_param(i32_func, types));
            assert!(!body_contains_type_param(i64_func, types));
            assert!(!refused.contains(&i32_func.id), "i32 instance must be admitted on Metal");
            assert!(!refused.contains(&i64_func.id), "i64 instance must be admitted on Metal");
        },
    );
}

#[test]
fn device_view_gate_admits_i32_and_refuses_i8_integer_kernel_instance() {
    with_device_mir(
        r"
@ public
kernel add_bias<signed I, size N>(tensor<I, [N]> x, mut tensor<I, [N]> out) → void {
    for from x at [i] thread lane let xi {
        let I bias ← 3
        out[[i]] ← xi + bias
    }
}

main {
    let size N ← 2
    let list<i32> xi32 ← [1, 2]
    let tensor<i32, [size N]> x32 ← xi32 ↦ tensor<i32, [size N]>
    mut tensor<i32, [size N]> out32 ← xi32 ↦ tensor<i32, [size N]>
    add_bias(x32, mut out32)
}
",
        |lowered| {
            let roles = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter_map(|func| {
                    let def_id = func.source?;
                    let meta = lowered.device_function_metadata.get(&func.id)?;
                    Some((def_id, meta.role))
                })
                .collect();
            let mut context = radix_mir::device::MirDeviceContext::from_hir_roles(roles);
            context.attach_program(lowered.validated.program());
            if let radix_types::Lowerability::Rejected(gaps) =
                radix_mir::device::classify_device_safe(&lowered.validated, &context)
            {
                assert!(
                    !gaps.iter().any(|gap| gap.shape().contains("scalar layout")),
                    "i32 generic kernel instance must have no scalar layout gap, got: {gaps:?}"
                );
            }
        },
    );

    with_device_mir(
        r"
@ public
kernel add_bias<signed I, size N>(tensor<I, [N]> x, mut tensor<I, [N]> out) → void {
    for from x at [i] thread lane let xi {
        let I bias ← 3
        out[[i]] ← xi + bias
    }
}

main {
    let size N ← 2
    let list<i8> xi8 ← [1, 2]
    let tensor<i8, [size N]> x8 ← xi8 ↦ tensor<i8, [size N]>
    mut tensor<i8, [size N]> out8 ← xi8 ↦ tensor<i8, [size N]>
    add_bias(x8, mut out8)
}
",
        |lowered| {
            let roles = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter_map(|func| {
                    let def_id = func.source?;
                    let meta = lowered.device_function_metadata.get(&func.id)?;
                    Some((def_id, meta.role))
                })
                .collect();
            let mut context = radix_mir::device::MirDeviceContext::from_hir_roles(roles);
            context.attach_program(lowered.validated.program());
            let radix_types::Lowerability::Rejected(gaps) =
                radix_mir::device::classify_device_safe(&lowered.validated, &context)
            else {
                panic!("i8 generic kernel device view must be refused");
            };
            assert!(
                gaps.iter()
                    .any(|gap| gap.shape() == "kernel scalar layout i8"),
                "expected kernel scalar layout i8 gap, got: {gaps:?}"
            );
        },
    );
}

#[test]
fn integer_generic_kernel_refuses_concrete_mixing_unsigned_negation_and_true_division() {
    use crate::diagnostics::DiagnosticId;

    let cases = [
        (
            "mix.fab",
            DiagnosticId::SemanticNumericArithmeticOperandsIdentical011,
            r"
@ public
kernel mix<signed I, size N>(tensor<I, [N]> x, mut tensor<I, [N]> out) → void {
    for from x at [i] thread lane let xi {
        let i64 c ← 1
        out[[i]] ← xi + c
    }
}

main {
    let size N ← 2
    let list<i32> xi ← [1, 2]
    let tensor<i32, [size N]> x ← xi ↦ tensor<i32, [size N]>
    mut tensor<i32, [size N]> out ← xi ↦ tensor<i32, [size N]>
    mix(x, mut out)
}
",
        ),
        (
            "neg.fab",
            DiagnosticId::UnsignedParamNegationRefused,
            r"
@ public
kernel neg_u<unsigned U, size N>(tensor<U, [N]> x, mut tensor<U, [N]> out) → void {
    for from x at [i] thread lane let xi {
        out[[i]] ← -xi
    }
}

main {
    let size N ← 2
    let list<u32> xu ← [1, 2]
    let tensor<u32, [size N]> x ← xu ↦ tensor<u32, [size N]>
    mut tensor<u32, [size N]> out ← xu ↦ tensor<u32, [size N]>
    neg_u(x, mut out)
}
",
        ),
        (
            "div.fab",
            DiagnosticId::IntegerParamTrueDivisionRefused,
            r"
@ public
kernel div_i<signed I, size N>(tensor<I, [N]> x, mut tensor<f64, [N]> out) → void {
    for from x at [i] thread lane let xi {
        out[[i]] ← xi ÷ 2
    }
}

main {
    let size N ← 2
    let list<i32> xi ← [2, 4]
    let tensor<i32, [size N]> x ← xi ↦ tensor<i32, [size N]>
    let list<f64> fl ← [0.0, 0.0]
    mut tensor<f64, [size N]> out ← fl ↦ tensor<f64, [size N]>
    div_i(x, mut out)
}
",
        ),
        (
            "mix_generic.fab",
            DiagnosticId::SemanticNumericArithmeticOperandsIdentical011,
            r"
@ public
kernel mix_ij<signed I, signed J, size N>(J other, tensor<I, [N]> x, mut tensor<I, [N]> out) → void {
    for from x at [i] thread lane let xi {
        out[[i]] ← xi + other
    }
}

main {
    let size N ← 2
    let list<i32> xi ← [1, 2]
    let tensor<i32, [size N]> x ← xi ↦ tensor<i32, [size N]>
    mut tensor<i32, [size N]> out ← xi ↦ tensor<i32, [size N]>
    let i32 c ← 1
    mix_ij(c, x, mut out)
}
",
        ),
        (
            "bits_arith.fab",
            DiagnosticId::BitsArithmeticRefused,
            r"
@ public
kernel add_bits<bits B, size N>(tensor<B, [N]> x, mut tensor<B, [N]> out) → void {
    for from x at [i] thread lane let xi {
        out[[i]] ← xi + xi
    }
}

main {
    let size N ← 2
    let list<b32> xb ← [(1 ↦ u32) ↦ b32, (2 ↦ u32) ↦ b32]
    let tensor<b32, [size N]> x ← xb ↦ tensor<b32, [size N]>
    mut tensor<b32, [size N]> out ← xb ↦ tensor<b32, [size N]>
    add_bits(x, mut out)
}
",
        ),
    ];

    let config = Config::default().with_target(Target::MirClif);
    let session = Session::new(config);
    for (name, expected_id, source) in cases {
        let wrapped = english(source);
        let Err(err) = analyze_prepared_program_name(&session, name, &wrapped) else {
            panic!("{name} must be refused with {expected_id:?}");
        };
        assert!(
            err.iter()
                .any(|diag| diag.diagnostic_id == Some(expected_id)),
            "{name}: expected {expected_id:?} ({}), got: {err:?}",
            expected_id.code()
        );
    }
}

#[test]
fn bits_kernel_instances_b32_and_b64_substitute_literals_and_preserve_metadata() {
    with_device_mir(
        r"
@ public
kernel bit_mask<bits B, size N>(
    B mask,
    tensor<B, [N]> x,
    mut tensor<B, [N]> out
) → void {
    for from x at [i] thread lane let xi {
        let B lo ← xi ∧ 0xff
        out[[i]] ← (lo ⊻ mask) ∨ 1
    }
}

main {
    let size N ← 2
    let list<b32> xb32 ← [(0x112 ↦ u32) ↦ b32, (0x224 ↦ u32) ↦ b32]
    let tensor<b32, [size N]> x32 ← xb32 ↦ tensor<b32, [size N]>
    mut tensor<b32, [size N]> out32 ← xb32 ↦ tensor<b32, [size N]>
    let b32 m32 ← (0x0f ↦ u32) ↦ b32
    bit_mask(m32, x32, mut out32)

    let list<b64> xb64 ← [(0x112 ↦ u64) ↦ b64, (0x224 ↦ u64) ↦ b64]
    let tensor<b64, [size N]> x64 ← xb64 ↦ tensor<b64, [size N]>
    mut tensor<b64, [size N]> out64 ← xb64 ↦ tensor<b64, [size N]>
    let b64 m64 ← (0x0f ↦ u64) ↦ b64
    bit_mask(m64, x64, mut out64)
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

            let b32_kernels: Vec<&&MirFunction> = kernel_instances
                .iter()
                .filter(|f| has_bits_width_param(f, types, BitsWidth::B32))
                .collect();
            let b64_kernels: Vec<&&MirFunction> = kernel_instances
                .iter()
                .filter(|f| has_bits_width_param(f, types, BitsWidth::B64))
                .collect();

            assert_eq!(b32_kernels.len(), 1, "expected 1 b32 kernel instance");
            assert_eq!(b64_kernels.len(), 1, "expected 1 b64 kernel instance");
            assert!(!body_contains_type_param(b32_kernels[0], types));
            assert!(!body_contains_type_param(b64_kernels[0], types));
        },
    );
}

#[test]
fn bits_kernel_calling_bits_helper_and_mixed_unsigned_monomorphize() {
    let source = r"
@ kernel
fn helper_bits<bits B>(B x) → B {
    return ∼x ∧ 0xff
}

@ public
kernel k_bits_to_u<bits B, unsigned U, size N>(
    tensor<B, [N]> x,
    mut tensor<U, [N]> out
) → void {
    for from x at [i] thread lane let xi {
        out[[i]] ← helper_bits(xi) ↦ U
    }
}

main {
    let size N ← 2
    let list<b32> xb ← [(0x12 ↦ u32) ↦ b32, (0x34 ↦ u32) ↦ b32]
    let tensor<b32, [size N]> x32 ← xb ↦ tensor<b32, [size N]>
    let list<u32> xu ← [0, 0]
    mut tensor<u32, [size N]> out32 ← xu ↦ tensor<u32, [size N]>
    k_bits_to_u(x32, mut out32)
}
";
    let config = Config::default().with_target(Target::MirClif);
    let session = Session::new(config.clone());
    let wrapped = english(source);
    let mut unit = analyze_prepared_program_name(&session, "integer-generic-kernel.fab", &wrapped)
        .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"));
    qualify_for_target(&mut unit, &config, "integer-generic-kernel.fab", &wrapped)
        .unwrap_or_else(|errors| panic!("qualify_for_target must succeed: {errors:?}"));

    let helper_defs: Vec<_> = unit
        .hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(func)
                if unit.interner.resolve(func.name) == "helper_bits" && !func.type_params.is_empty() =>
            {
                Some(item.def_id)
            }
            _ => None,
        })
        .collect();
    assert_eq!(helper_defs.len(), 1, "helper template must resolve in HIR");

    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("MIR lowering must succeed: {errors:?}"));

    let program = lowered.validated.program();
    let types = &*lowered.validated.validation().types;

    let kernel_role_instances: Vec<&MirFunction> = program
        .functions
        .iter()
        .filter(|func| {
            lowered
                .device_function_metadata
                .get(&func.id)
                .is_some_and(|meta| meta.role == MirDeviceRole::Kernel)
        })
        .collect();

    // helper_bits is a private kernel; its monomorphized instance copies the
    // Kernel role, so the launch-kernel census excludes the helper source.
    let launch_kernels: Vec<&&MirFunction> = kernel_role_instances
        .iter()
        .filter(|func| !func.source.is_some_and(|src| helper_defs.contains(&src)))
        .collect();
    assert_eq!(launch_kernels.len(), 1);
    assert!(has_bits_width_param(launch_kernels[0], types, BitsWidth::B32));

    // Every Kernel-role instance, helper instances included, must have no
    // remaining Type::Param.
    for func in &kernel_role_instances {
        assert!(!body_contains_type_param(func, types));
    }
}
