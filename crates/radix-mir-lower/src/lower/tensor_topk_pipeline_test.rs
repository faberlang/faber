#![cfg(feature = "private-tests")]
//! MIR lowering tests for Tensor `.topk<size K[, via asc|desc]>([axis k])`,
//! including regression proof that explicit-axis Tensor calls never enter list
//! `MirCollectionOp::TopK` lowering while list `.topk(k)` keeps its own op.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
use super::*;

#[test]
fn tensor_topk_lowers_to_distinct_mir_op_and_never_enters_list_lowering() {
    let en_source = r#"
fn demo(tensor<f32, [4]> v, tensor<f32, [2, 5, 3]> t, list<signed> xs) → signed {
    let [v1, i1] ← v.topk<size 2>()
    let [v2, i2] ← t.topk<size 3, via asc>(axis 1)
    let [v3, i3] ← t.topk<size 0, via desc>(axis 0)
    let [lv, li] ← xs.topk(99)
    return lv.length() + i1.length() + i2.length() + i3.length()
}
"#;
    with_lowered_case_mode_and_interner(en_source, "en", false, false, |validated, _| {
        let mut tensor_calls = Vec::new();
        let mut list_calls = Vec::new();
        for function in &validated.program().functions {
            for block in &function.blocks {
                for statement in &block.statements {
                    let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                        continue;
                    };
                    match call.intrinsic {
                        MirIntrinsic::Collection(MirCollectionOp::TensorTopk) => {
                            let [
                                _,
                                MirOperand::Constant(MirConstant::Int(k)),
                                MirOperand::Constant(MirConstant::Int(axis)),
                                MirOperand::Constant(MirConstant::Bool(desc)),
                            ] = call.args.as_slice()
                            else {
                                panic!("unexpected TensorTopk operands: {:?}", call.args);
                            };
                            tensor_calls.push((*k, *axis, *desc));
                        }
                        MirIntrinsic::Collection(MirCollectionOp::TopK) => {
                            let [_, _, MirOperand::Constant(MirConstant::Bool(desc))] = call.args.as_slice() else {
                                panic!("unexpected list TopK operands: {:?}", call.args);
                            };
                            list_calls.push(*desc);
                        }
                        _ => {}
                    }
                }
            }
        }
        assert_eq!(tensor_calls, vec![(2, 0, true), (3, 1, false), (0, 0, true)]);
        assert_eq!(list_calls, vec![true]);
    });

    let la_source = r#"
functio demo(tensor<f32, [2, 4]> m) → signatus {
    sit [vals, idxs] ← m.topk<magnitudo 2, via ascendens>(axis 1)
    redde idxs.longitudo()
}
"#;
    with_lowered_case_mode_and_interner(la_source, "la", false, false, |validated, _| {
        let tensor_calls: Vec<(i64, i64, bool)> = validated
            .program()
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter_map(|stmt| {
                let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind else {
                    return None;
                };
                if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorTopk) {
                    return None;
                }
                let [
                    _,
                    MirOperand::Constant(MirConstant::Int(k)),
                    MirOperand::Constant(MirConstant::Int(axis)),
                    MirOperand::Constant(MirConstant::Bool(desc)),
                ] = call.args.as_slice()
                else {
                    return None;
                };
                Some((*k, *axis, *desc))
            })
            .collect();
        assert_eq!(tensor_calls, vec![(2, 1, false)]);
    });
}

fn standalone_case_body(source: &str, locale: &str) -> String {
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("behavior case has a Faber source section");
    let bind = if locale == "la" { "sit" } else { "let" };
    let mut out = String::new();
    for (idx, line) in body.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("import ") || trimmed.starts_with("importa ") {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("console.out ⇇ \"§\\n\"(") {
            let expr = rest.strip_suffix(')').expect("console.out format call");
            out.push_str(&format!("    {bind} _ _out_{idx} ← {expr}\n"));
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

#[test]
fn tensor_topk_behavior_corpus_cases_check_and_lower_to_validated_mir() {
    for (case, locale, expected) in [
        (
            include_str!("../../../../corpus/behavior/tensor-topk-en/main.fab"),
            "en",
            &[(3, 0, true), (2, 0, false), (2, 1, true), (0, 0, true)][..],
        ),
        (
            include_str!("../../../../corpus/behavior/tensor-topk-la/main.fab"),
            "la",
            &[(2, 0, true), (2, 1, false), (0, 0, true)][..],
        ),
    ] {
        let body = standalone_case_body(case, locale);
        with_lowered_case_mode_and_interner(&body, locale, false, false, |validated, _| {
            let calls: Vec<(i64, i64, bool)> = validated
                .program()
                .functions
                .iter()
                .flat_map(|f| &f.blocks)
                .flat_map(|b| &b.statements)
                .filter_map(|stmt| {
                    let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind else {
                        return None;
                    };
                    if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorTopk) {
                        return None;
                    }
                    let [
                        _,
                        MirOperand::Constant(MirConstant::Int(k)),
                        MirOperand::Constant(MirConstant::Int(axis)),
                        MirOperand::Constant(MirConstant::Bool(desc)),
                    ] = call.args.as_slice()
                    else {
                        return None;
                    };
                    Some((*k, *axis, *desc))
                })
                .collect();
            assert_eq!(calls, expected, "{locale}");
        });
    }
}

#[test]
fn tensor_argsort_lowers_to_full_extent_topk_indices() {
    let source = r#"
fn demo(tensor<f32, [2, 5]> x) → tensor<u32, [2, 5]> {
    return x.argsort<via desc>(axis 1)
}
"#;
    with_lowered_case_mode_and_interner(source, "en", false, false, |validated, _| {
        let calls: Vec<_> = validated
            .program()
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter_map(|s| match &s.kind {
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorTopk) =>
                {
                    Some(&call.args)
                }
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert!(matches!(
            calls[0].as_slice(),
            [
                _,
                MirOperand::Constant(MirConstant::Int(-1)),
                MirOperand::Constant(MirConstant::Int(1)),
                MirOperand::Constant(MirConstant::Bool(true))
            ]
        ));
    });

    for (case, locale, expected) in [
        (include_str!("../../../../corpus/behavior/tensor-argsort-en/main.fab"), "en", 6),
        (include_str!("../../../../corpus/behavior/tensor-argsort-la/main.fab"), "la", 3),
    ] {
        let source = standalone_case_body(case, locale);
        with_lowered_case_mode_and_interner(&source, locale, false, false, |validated, _| {
            let count = validated.program().functions.iter().flat_map(|f| &f.blocks)
                .flat_map(|b| &b.statements).filter(|s| matches!(&s.kind,
                    MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorTopk))).count();
            assert_eq!(count, expected);
        });
    }

    let case = include_str!("../../../../corpus/device/tensor-argsort/src/main.fab");
    let source = case
        .lines()
        .filter(|line| !line.contains("norma:console") && !line.contains("console.out"))
        .collect::<Vec<_>>()
        .join("\n");
    let (program, types, interner, metadata) = super::list_tensor_distinct_shapes_test::lower_device_case(&source);
    let validated = radix_mir::ValidatedMir::new(program, radix_mir::MirValidationContext::new(&types)).unwrap();
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("argsort device planning");
    assert_eq!(device.kernels.len(), 2);
    assert_eq!(emissions.len(), 2);
    for (index, (unit, emission)) in device.kernels.iter().zip(&emissions).enumerate() {
        let radix_kir_lower::CollectionKernelPlan::Topk(plan) = &unit.plan else {
            panic!("expected topk plan")
        };
        let elems = [(0, radix_kir::ScalarType::F32), (1, radix_kir::ScalarType::U32)]
            .into_iter()
            .collect();
        assert!(plan.indices_only);
        assert_eq!(plan.descending, index == 0);
        assert_eq!(emission.signature.extra_outputs.len(), 0);
        assert!(
            radix_kir_lower::device_program::launch_geometry::launch_stages_for_call(unit, &[vec![2, 3], vec![2, 3]],)
                .is_ok()
        );
        for target in [
            radix_kir::Target::cranelift(),
            radix_kir::Target::metal(),
            radix_kir::Target::nvptx_sm80(),
        ] {
            let kir = radix_kir_lower::tensor_topk_recipe::lower_kernel(
                "argsort",
                emission,
                plan,
                &elems,
                &target,
                radix_kir::KernelTier::Default,
                radix_kir::Determinism::Bounded,
            )
            .expect("argsort KIR")
            .expect("nonempty");
            radix_kir::validate(&kir, &target).expect("valid KIR");
        }
    }
}

#[test]
fn tensor_argsort_max_u32_coordinate_lowers_to_kir() {
    let source = r#"+++ toml
locale = "en"
+++ faber
@ public
kernel order(tensor<f32, [4294967296]> x) → tensor<u32, [4294967296]> {
    return x.argsort()
}
+++ text stdout
"#;
    let (program, types, interner, metadata) = super::list_tensor_distinct_shapes_test::lower_device_case(source);
    let validated = radix_mir::ValidatedMir::new(program, radix_mir::MirValidationContext::new(&types)).unwrap();
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("argsort device planning");
    assert_eq!(device.kernels.len(), 1);
    let radix_kir_lower::CollectionKernelPlan::Topk(plan) = &device.kernels[0].plan else {
        panic!("expected topk plan")
    };
    assert!(plan.indices_only);
    let elems = [(0, radix_kir::ScalarType::F32), (1, radix_kir::ScalarType::U32)]
        .into_iter()
        .collect();
    for target in [
        radix_kir::Target::cranelift(),
        radix_kir::Target::metal(),
        radix_kir::Target::nvptx_sm80(),
    ] {
        let kir = radix_kir_lower::tensor_topk_recipe::lower_kernel(
            "argsort_max",
            &emissions[0],
            plan,
            &elems,
            &target,
            radix_kir::KernelTier::Default,
            radix_kir::Determinism::Bounded,
        )
        .expect("lowering")
        .expect("nonempty");
        radix_kir::validate(&kir, &target).expect("valid KIR");
    }
}

#[test]
fn tensor_argsort_symbolic_selected_axis_lowers_to_full_axis() {
    let source = r#"
fn order<size M, size N, size P>(tensor<f32, [M, N, P]> x) → tensor<u32, [M, N, P]> {
    return x.argsort<via desc>(axis 1)
}
fn callorder(tensor<f32, [2, 3, 2]> x) → tensor<u32, [2, 3, 2]> {
    return order<size 2, size 3, size 2>(x)
}
"#;
    super::range_lockstep_pipeline_test::with_lowered_case_and_templates(
        source,
        "en",
        false,
        false,
        |validated, _, templates| {
            // Check the symbolic template and its validated concrete specialization.
            for functions in [templates, validated.program().functions.as_slice()] {
                let calls: Vec<_> = functions
                    .iter()
                    .flat_map(|f| &f.blocks)
                    .flat_map(|b| &b.statements)
                    .filter_map(|s| match &s.kind {
                        MirStatementKind::RuntimeCall { call, .. }
                            if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorTopk) =>
                        {
                            Some(call)
                        }
                        _ => None,
                    })
                    .collect();
                assert_eq!(calls.len(), 1);
                assert!(matches!(
                    calls[0].args.as_slice(),
                    [
                        _,
                        MirOperand::Constant(MirConstant::Int(-1)),
                        MirOperand::Constant(MirConstant::Int(1)),
                        MirOperand::Constant(MirConstant::Bool(true))
                    ]
                ));
            }
        },
    );
}

#[test]
fn tensor_argsort_symbolic_and_zero_slice_never_builds_kernel() {
    let source = r#"+++ toml
locale = "en"
+++ faber
@ public
kernel empty<size M, size P>(tensor<f32, [M, 0, P]> x) → tensor<u32, [M, 0, P]> {
    return x.argsort(axis 0)
}
+++ text stdout
"#;
    let (_, types, interner, metadata, templates) =
        super::list_tensor_distinct_shapes_test::lower_device_case_with_templates(source);
    let program = MirProgram { functions: templates };
    let validated = radix_mir::ValidatedMir::new(program, radix_mir::MirValidationContext::new(&types))
        .expect("validate generic template");
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("empty argsort device planning");
    assert_eq!(device.kernels.len(), 1);
    assert_eq!(emissions.len(), 1);
    let radix_kir_lower::CollectionKernelPlan::Topk(plan) = &device.kernels[0].plan else {
        panic!("expected topk plan")
    };
    assert_eq!(
        plan.dims,
        vec![
            radix_kir_lower::kernel_plan::PlanDim::Runtime,
            radix_kir_lower::kernel_plan::PlanDim::Literal(0),
            radix_kir_lower::kernel_plan::PlanDim::Runtime
        ]
    );
    assert_eq!(plan.axis, 0);
    assert_eq!(plan.selection, radix_mir::abi::recipe_shape::TopkSelection::FullAxis);
    let elems = [(0, radix_kir::ScalarType::F32), (1, radix_kir::ScalarType::U32)]
        .into_iter()
        .collect();
    let kir = radix_kir_lower::tensor_topk_recipe::lower_kernel(
        "empty_argsort_symbolic",
        &emissions[0],
        plan,
        &elems,
        &radix_kir::Target::cranelift(),
        radix_kir::KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .expect("empty argsort lowering");
    assert!(kir.is_none(), "empty argsort must not generate a dispatch");
}

#[test]
fn tensor_argsort_empty_outer_and_inner_never_build_kernels() {
    let source = r#"+++ toml
locale = "en"
+++ faber
@ public
kernel emptyouter(tensor<f32, [0, 2, 3]> x) → tensor<u32, [0, 2, 3]> {
    return x.argsort(axis 2)
}
@ public
kernel emptyinner(tensor<f32, [3, 0, 2]> x) → tensor<u32, [3, 0, 2]> {
    return x.argsort(axis 0)
}
@ public
kernel emptymiddle(tensor<f32, [2, 0, 3]> x) → tensor<u32, [2, 0, 3]> {
    return x.argsort(axis 2)
}
+++ text stdout
"#;
    let (program, types, interner, metadata) = super::list_tensor_distinct_shapes_test::lower_device_case(source);
    let validated = radix_mir::ValidatedMir::new(program, radix_mir::MirValidationContext::new(&types)).unwrap();
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("empty argsort device planning");
    assert_eq!(device.kernels.len(), 3);
    assert_eq!(emissions.len(), 3);
    let elems = [(0, radix_kir::ScalarType::F32), (1, radix_kir::ScalarType::U32)]
        .into_iter()
        .collect();
    for (unit, emission) in device.kernels.iter().zip(&emissions) {
        let radix_kir_lower::CollectionKernelPlan::Topk(plan) = &unit.plan else {
            panic!("expected topk plan")
        };
        assert!(plan.is_zero_volume());
        let kir = radix_kir_lower::tensor_topk_recipe::lower_kernel(
            "empty_argsort",
            emission,
            plan,
            &elems,
            &radix_kir::Target::cranelift(),
            radix_kir::KernelTier::Default,
            radix_kir::Determinism::Bounded,
        )
        .expect("empty argsort lowering");
        assert!(kir.is_none(), "empty argsort must not generate a dispatch");
    }
}
