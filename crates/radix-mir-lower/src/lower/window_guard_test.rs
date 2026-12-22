#![cfg(feature = "private-tests")]
use super::*;
use radix_hir::HirCallArg;

#[test]
fn window_scalar_value_and_copy_refuse_before_children_in_kernel() {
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
    let read_issue = "unsupported_mir_lowering_tensor_slice_window_used_as_a_value_not_yet";
    for kernel in [true] {
        // A host window copy-into lowers to `TensorSliceView`; only the kernel body refuses it.
        let refused = [(&window, read_issue)].into_iter().chain(kernel.then_some((
            &copy,
            "unsupported_mir_lowering_tensor_slice_window_as_a_copy_into_target_not_yet",
        )));
        for (expr, host_issue) in refused {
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
            descending: false,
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
            // Only a kernel body refuses a window copy-into by name; the host lowers it.
            if kernel {
                assert!(builder.lower_expr_value(&copy).is_none());
                assert_eq!(builder.errors.len(), 1);
                assert_eq!(
                    builder.errors[0].issue,
                    "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value"
                );
            }
            if method == slice && kernel {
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
        if kernel {
            let mut builder = FunctionBuilder::new(&types);
            builder.device.role = Some(MirDeviceRole::Kernel);
            assert!(builder.lower_projectable_place(&window).is_none());
            assert_eq!(
                builder.errors[0].issue,
                "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value"
            );
        }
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
            descending: false,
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
fn host_windows_lower_as_views() {
    let source = r"+++ faber
fn take(tf32[2] row, mut tf32[2] out) → void { out ⇇ row }
fn generic<size N>(tf32[4, 2] src, signed i) → void {
    let tf32[N, 2] part ← src.slice<size N>(i)
}
fn read(tf32[4, 2] src, mut tf32[4, 2] dst, signed i) → void {
    take(src[i], mut dst[3])
    let tf32[1, 2] part ← src.slice<size 1>(i)
}
fn reshape(mut tf32[4] dst, tf32[2, 2] src) → void {
    fill(mut dst.view<tf32[2, 2]>(), src)
}
fn fill(mut tf32[2, 2] dst, tf32[2, 2] src) → void { dst ⇇ src }
main {}";
    let lowered = super::super::failable_copy_test::lower_case(source);
    for case in [
        include_str!("../../../../corpus/behavior/tensor/tensor-window-value-mir-refusal/main.fab"),
        include_str!("../../../../corpus/behavior/tensor/tensor-window-copy-mir-refusal/main.fab"),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        let source = source
            .lines()
            .filter(|line| !line.starts_with("import from") && !line.contains("console.out"))
            .collect::<Vec<_>>()
            .join("\n");
        super::super::return_shape_test::lower_source_in("en", &source, &[]).expect("corpus window lowers");
    }
    let device = include_str!("../../../../corpus/device/c4-window-call/src/main.fab");
    let device = device
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    let device = device
        .lines()
        .filter(|line| !line.starts_with("import from") && !line.contains("console.out"))
        .collect::<Vec<_>>()
        .join("\n");
    super::super::return_shape_test::lower_source_in("en", &device, &[]).expect("device case lowers");
    let read = lowered
        .program
        .functions
        .iter()
        .find(|f| lowered.names.get(&f.id).is_some_and(|n| n == "read"))
        .unwrap();
    let calls: Vec<_> = read
        .blocks
        .iter()
        .flat_map(|b| &b.statements)
        .filter_map(|s| match &s.kind {
            MirStatementKind::RuntimeCall { call, .. } => Some(&call.intrinsic),
            _ => None,
        })
        .collect();
    assert_eq!(
        calls
            .iter()
            .filter(|op| matches!(op, MirIntrinsic::Collection(MirCollectionOp::TensorSliceNd)))
            .count(),
        2
    );
    assert!(
        calls
            .iter()
            .any(|op| matches!(op, MirIntrinsic::Collection(MirCollectionOp::TensorSlice)))
    );
    assert!(!calls.iter().any(|op| matches!(
        op,
        MirIntrinsic::Collection(MirCollectionOp::TensorGet | MirCollectionOp::TensorCopyInto)
    )));
    let call = read
        .blocks
        .iter()
        .flat_map(|b| &b.statements)
        .find_map(|s| match &s.kind {
            MirStatementKind::Call { args, .. } if args.len() == 2 => Some(args),
            _ => None,
        })
        .expect("call to take");
    assert!(matches!(call[1], MirOperand::Place(_)), "mutable view must be addressable");
    assert!(
        read.blocks
            .iter()
            .any(|b| matches!(b.terminator.kind, MirTerminatorKind::Unreachable)),
        "sized slice has a trapping bounds path"
    );
    let reshape = lowered
        .program
        .functions
        .iter()
        .find(|f| lowered.names.get(&f.id).is_some_and(|n| n == "reshape"))
        .unwrap();
    assert!(reshape.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind,
        MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::TensorReshape)))));
    assert!(
        reshape
            .blocks
            .iter()
            .flat_map(|b| &b.statements)
            .any(|s| matches!(&s.kind,
        MirStatementKind::Call { args, .. } if matches!(args.first(), Some(MirOperand::Place(_)))))
    );
}

/// The `TensorSliceView` runtime calls lowered into the named function.
fn slice_view_calls(lowered: &super::super::failable_copy_test::LoweredCase, name: &str) -> Vec<MirRuntimeCall> {
    let function = lowered
        .program
        .functions
        .iter()
        .find(|function| lowered.names.get(&function.id).is_some_and(|n| n == name))
        .unwrap_or_else(|| panic!("missing lowered function {name}"));
    function
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall {
                call: MirRuntimeCall { intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSliceView), .. },
                ..
            } => match &statement.kind {
                MirStatementKind::RuntimeCall { call, .. } => Some(call.clone()),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

#[test]
fn host_window_copy_into_lowers_to_the_fused_slice_view_op() {
    let case = include_str!("../../../../corpus/behavior/tensor/tensor-window-copy-into-writes-the-base/main.fab");
    // The unit harness has no Norma library, so the printed observations stay in the corpus run.
    let source = case
        .lines()
        .filter(|line| !line.starts_with("import from") && !line.contains("console.out"))
        .collect::<Vec<_>>()
        .join("\n");
    let lowered = super::super::failable_copy_test::lower_case(&source);
    let slice_view = |name: &str| slice_view_calls(&lowered, name);
    // `dst[i] ⇇ src`: one leading row at the lowered index `i`.
    let row = slice_view("fill_row");
    assert_eq!(row.len(), 1, "one fused call per window copy-into");
    assert_eq!(row[0].args.len(), 4);
    assert!(matches!(row[0].args[0], MirOperand::Place(_)), "the base is a place");
    assert!(matches!(row[0].args[1], MirOperand::Place(_)), "the index is read at run time");
    assert_eq!(row[0].args[2], MirOperand::Constant(MirConstant::Int(1)));
    // `out.view<tf32[2, 2]>() ⇇ src`: the whole base from index 0, four leading rows.
    let view = slice_view("fill_view");
    assert_eq!(view.len(), 1);
    assert_eq!(view[0].args[1], MirOperand::Constant(MirConstant::Int(0)));
    assert_eq!(view[0].args[2], MirOperand::Constant(MirConstant::Int(4)));
    // `out.slice<size 2>(i) ⇇ src`: two leading rows at the lowered offset `i`.
    let slice = slice_view("fill_slice");
    assert_eq!(slice.len(), 1);
    assert!(matches!(slice[0].args[0], MirOperand::Place(_)), "the base is a place");
    assert!(
        matches!(slice[0].args[1], MirOperand::Place(_)),
        "the offset is read at run time"
    );
    assert_eq!(slice[0].args[2], MirOperand::Constant(MirConstant::Int(2)));
    for function in &lowered.program.functions {
        assert!(
            !function.blocks.iter().any(block_copies_tensor),
            "a window copy-into never emits the whole-tensor TensorCopyInto"
        );
    }
}

#[test]
fn inferred_view_window_copy_into_lowers_like_the_explicit_window() {
    let case = include_str!("../../../../corpus/reference/operator/transfer/copy-into-view-window-accept.fab");
    let lowered = super::super::failable_copy_test::lower_case(case);
    // `out.view<_>() ⇇ src` spans the whole base from index 0 once the source
    // fixes the window shape: the same fused call as `out.view<tf32[2, 2]>() ⇇ src`.
    let explicit = slice_view_calls(&lowered, "fill");
    let inferred = slice_view_calls(&lowered, "fill_inferred");
    assert_eq!(explicit.len(), 1);
    assert_eq!(inferred.len(), 1);
    for call in [&explicit[0], &inferred[0]] {
        assert!(matches!(call.args[0], MirOperand::Place(_)), "the base is a place");
        assert_eq!(call.args[1], MirOperand::Constant(MirConstant::Int(0)));
        assert_eq!(call.args[2], MirOperand::Constant(MirConstant::Int(4)));
        assert!(matches!(call.args[3], MirOperand::Place(_)), "the source is read");
    }
    for function in &lowered.program.functions {
        assert!(
            !function.blocks.iter().any(block_copies_tensor),
            "a window copy-into never emits the whole-tensor TensorCopyInto"
        );
    }
}

fn block_copies_tensor(block: &MirBlock) -> bool {
    block.statements.iter().any(|statement| {
        matches!(
            &statement.kind,
            MirStatementKind::RuntimeCall {
                call: MirRuntimeCall { intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorCopyInto), .. },
                ..
            }
        )
    })
}
