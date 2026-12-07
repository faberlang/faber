use super::*;
use radix_hir::HirCallArg;

#[test]
fn window_scalar_value_and_copy_refuse_before_children_on_host_and_kernel() {
    let mut types = TypeTable::new();
    let integer = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let float = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let extent = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent, extent]));
    let tensor = types.tensor_with_shape(float, shape);
    let row = types.tensor_with_shape(float, extent);
    let span = Span::default();
    let base = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(DefId(1)), ty: Some(tensor), span };
    let index = HirExpression { id: HirId(2), kind: HirExpressionKind::Path(DefId(2)), ty: Some(integer), span };
    let window = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Index(Box::new(base), Box::new(index)),
        ty: Some(row),
        span,
    };
    let source = HirExpression { id: HirId(4), kind: HirExpressionKind::Path(DefId(4)), ty: Some(row), span };
    let copy = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::CopyInto { target: Box::new(window.clone()), value: Box::new(source) },
        ty: None,
        span,
    };
    for kernel in [false, true] {
        for (expr, host_issue) in [
            (&window, "unsupported_mir_lowering_tensor_slice_window_used_as_a_value_not_yet"),
            (
                &copy,
                "unsupported_mir_lowering_tensor_slice_window_as_a_copy_into_target_not_yet",
            ),
        ] {
            let mut builder = FunctionBuilder::new(&types);
            if kernel {
                builder.device.role = Some(MirDeviceRole::Kernel);
            }
            assert!(builder.lower_expr_value(expr).is_none());
            assert_eq!(builder.errors.len(), 1);
            assert_eq!(
                builder.errors[0].issue,
                if kernel {
                    "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value"
                } else {
                    host_issue
                }
            );
        }
    }
}

#[test]
fn window_classifier_does_not_confuse_array_or_range_indices() {
    let mut types = TypeTable::new();
    let integer = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let extent = types.intern_index(IndexExpr::Literal(4));
    let tensor = types.tensor_with_shape(integer, extent);
    let array = types.bounded_array(integer, extent);
    let span = Span::default();
    let base = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(DefId(1)), ty: Some(tensor), span };
    let index = HirExpression { id: HirId(2), kind: HirExpressionKind::Path(DefId(2)), ty: Some(array), span };
    let expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Index(Box::new(base), Box::new(index)),
        ty: Some(tensor),
        span,
    };
    let builder = FunctionBuilder::new(&types);
    assert!(!builder.is_tensor_window(&expr));
    let HirExpressionKind::Index(base, _) = expr.kind else {
        unreachable!()
    };
    let literal = || HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(integer),
        span,
    };
    let range = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Range {
            start: Box::new(literal()),
            end: Box::new(literal()),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
        },
        ty: None,
        span,
    };
    let range_expr = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::Index(base.clone(), Box::new(range)),
        ty: Some(tensor),
        span,
    };
    assert!(!builder.is_tensor_window(&range_expr));
    let slots = HirExpression {
        id: HirId(7),
        kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(literal())]),
        ty: None,
        span,
    };
    let slot_expr =
        HirExpression { id: HirId(8), kind: HirExpressionKind::Index(base, Box::new(slots)), ty: Some(tensor), span };
    assert!(!builder.is_tensor_window(&slot_expr));
}

#[test]
fn window_method_and_formata_destination_refuse_without_lowering_children() {
    let mut types = TypeTable::new();
    let integer = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let extent = types.intern_index(IndexExpr::Literal(4));
    let tensor = types.tensor_with_shape(integer, extent);
    let span = Span::default();
    let mut interner = Interner::new();
    let slice = interner.intern("sectio");
    let formata = interner.intern("formata");
    let base = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(DefId(1)), ty: Some(tensor), span };
    let offset = HirExpression { id: HirId(2), kind: HirExpressionKind::Path(DefId(2)), ty: Some(integer), span };
    let arg = HirCallArg { name: None, spread: false, marker: None, expr: offset, span };
    for (method, args) in [(slice, vec![arg]), (formata, vec![])] {
        let window = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::MethodCall(Box::new(base.clone()), method, vec![], args, None),
            ty: Some(tensor),
            span,
        };
        let copy = HirExpression {
            id: HirId(4),
            kind: HirExpressionKind::CopyInto { target: Box::new(window.clone()), value: Box::new(base.clone()) },
            ty: None,
            span,
        };
        for kernel in [false, true] {
            let mut builder = FunctionBuilder::new(&types);
            builder.context.interner = Some(&interner);
            if kernel {
                builder.device.role = Some(MirDeviceRole::Kernel);
                builder.context.kernel_lowering = KernelLowering::Host;
            }
            assert!(builder.lower_expr_value(&copy).is_none());
            assert_eq!(builder.errors.len(), 1);
            assert_eq!(
                builder.errors[0].issue,
                if kernel {
                    "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value"
                } else {
                    "unsupported_mir_lowering_tensor_slice_window_as_a_copy_into_target_not_yet"
                }
            );
            if method == slice {
                let mut builder = FunctionBuilder::new(&types);
                builder.context.interner = Some(&interner);
                if kernel {
                    builder.device.role = Some(MirDeviceRole::Kernel);
                }
                assert!(builder.lower_expr_value(&window).is_none());
                assert_eq!(builder.errors.len(), 1);
                assert_eq!(
                    builder.errors[0].issue,
                    if kernel {
                        "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value"
                    } else {
                        "unsupported_mir_lowering_tensor_slice_window_used_as_a_value_not_yet"
                    }
                );
            }
        }
    }
}

#[test]
fn window_projectable_place_refuses_before_base_on_host_and_kernel() {
    let mut types = TypeTable::new();
    let integer = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let extent = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent, extent]));
    let tensor = types.tensor_with_shape(integer, shape);
    let row = types.tensor_with_shape(integer, extent);
    let span = Span::default();
    let base = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(DefId(1)), ty: Some(tensor), span };
    let index =
        HirExpression { id: HirId(2), kind: HirExpressionKind::Literal(HirLiteral::Int(0)), ty: Some(integer), span };
    let window = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Index(Box::new(base), Box::new(index)),
        ty: Some(row),
        span,
    };
    let assignment = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Assign(Box::new(window.clone()), Box::new(window.clone())),
        ty: Some(row),
        span,
    };
    for kernel in [false, true] {
        let mut builder = FunctionBuilder::new(&types);
        if kernel {
            builder.device.role = Some(MirDeviceRole::Kernel);
        }
        assert!(builder.lower_assignment_expr(&assignment).is_none());
        assert_eq!(builder.errors.len(), 1);
        assert_eq!(
            builder.errors[0].issue,
            if kernel {
                "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value"
            } else {
                "unsupported_mir_lowering_tensor_slice_window_used_as_a_value_not_yet"
            }
        );
        let mut builder = FunctionBuilder::new(&types);
        if kernel {
            builder.device.role = Some(MirDeviceRole::Kernel);
        }
        assert!(builder.lower_projectable_place(&window).is_none());
        assert_eq!(builder.errors.len(), 1);
        assert_eq!(
            builder.errors[0].issue,
            if kernel {
                "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value"
            } else {
                "unsupported_mir_lowering_tensor_slice_window_used_as_a_value_not_yet"
            }
        );
        let mut builder = FunctionBuilder::new(&types);
        if kernel {
            builder.device.role = Some(MirDeviceRole::Kernel);
        }
        assert!(
            builder
                .lower_assignment_place_inner(&window, MirType::semantic(row))
                .is_none()
        );
        assert_eq!(builder.errors.len(), 1);
        assert_eq!(
            builder.errors[0].issue,
            if kernel {
                "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value"
            } else {
                "unsupported_mir_lowering_tensor_slice_window_used_as_a_value_not_yet"
            }
        );
    }
}

#[test]
fn window_kernel_composed_range_scalar_refuses_before_alias_lowering() {
    let mut types = TypeTable::new();
    let integer = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let extent = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent, extent]));
    let tensor = types.tensor_with_shape(integer, shape);
    let row = types.tensor_with_shape(integer, extent);
    let span = Span::default();
    let literal = || HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(integer),
        span,
    };
    let range = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            start: Box::new(literal()),
            end: Box::new(literal()),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
        },
        ty: None,
        span,
    };
    let slots = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(range)]),
        ty: None,
        span,
    };
    let base = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(DefId(1)), ty: Some(tensor), span };
    let sliced = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Index(Box::new(base), Box::new(slots)),
        ty: Some(tensor),
        span,
    };
    let window = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::Index(Box::new(sliced), Box::new(literal())),
        ty: Some(row),
        span,
    };
    for place in [false, true] {
        let mut builder = FunctionBuilder::new(&types);
        builder.device.role = Some(MirDeviceRole::Kernel);
        builder.device.kernel_slice_aliases_admitted = true;
        if place {
            assert!(builder.lower_projectable_place(&window).is_none());
        } else {
            assert!(builder.lower_expr_value(&window).is_none());
        }
        assert_eq!(builder.errors.len(), 1);
        assert_eq!(
            builder.errors[0].issue,
            "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value"
        );
    }
}

#[test]
fn tensor_windows_pass_analysis_before_named_mir_refusal() {
    let value = include_str!("../../../../corpus/behavior/tensor/tensor-window-value-mir-refusal/main.fab");
    let destination = include_str!("../../../../corpus/behavior/tensor/tensor-window-copy-mir-refusal/main.fab");
    let body = super::super::return_shape_test::corpus_body;
    let sized = body(value)
        .replace("src[i]", "src.slice<size 1>(i)")
        .replace("tf32[2] row", "tf32[1, 2] row")
        .replace("row[0]", "row[[0, 0]]");
    let mutable_argument = r"fn fill(mut tf32[2, 2] dst, tf32[2, 2] src) → void { dst ⇇ src }
fn run(mut tf32[4] dst, tf32[2, 2] src) → void {
    fill(mut dst.view<tf32[2, 2]>(), src)
}
main {}";
    let read_issue = "unsupported_mir_lowering_tensor_slice_window_used_as_a_value_not_yet";
    let write_issue = "unsupported_mir_lowering_tensor_slice_window_as_a_copy_into_target_not_yet";
    for (source, issue) in [
        (body(value), read_issue),
        (&sized, read_issue),
        (body(destination), write_issue),
        (mutable_argument, write_issue),
    ] {
        let errors = super::super::return_shape_test::lower_source_in("en", source, &[])
            .expect_err("MIR must refuse the admitted window");
        assert!(errors.iter().any(|error| error.issue == issue), "{source}\n{errors:?}");
    }
}
