use super::*;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem,
    HirItemKind, HirModule, HirParam, HirParamMode, HirUnOp,
};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

/// Prove that Promissum is rejected at the public `generate()` entry
/// point, not just by the `type_to_swift` type-conversion path.
///
/// The expression and control-flow modules in `expr/` and `stmt/` check
/// type kind directly (e.g. `Type::Option(_) | Type::Promissum(_)`)
/// without routing through `type_to_swift`, so a type-conversion-only
/// rejection is too late. This test constructs a minimal HIR with a
/// Promissum-typed expression in a function body and verifies that
/// `generate()` fails closed before any per-expression codegen runs.
#[test]
fn promissum_rejected_at_generate_entry_point() {
    let mut interner = Interner::new();
    let mut table = TypeTable::new();
    let numerus_id = table.primitive(Primitive::Int);
    let promissum_id = table.intern(Type::Promise(numerus_id));

    // Create a function whose body tail expression carries a Promissum
    // type annotation. The expression kind is Vacua — any kind suffices
    // because the pre-pass scans expression `.ty`, not `.kind`.
    let body = HirBlock {
        discipline: Default::default(),
        statements: vec![],
        expr: Some(Box::new(HirExpression {
            id: HirId(0),
            kind: HirExpressionKind::Empty,
            ty: Some(promissum_id),
            span: Span::default(),
        })),
        span: Span::default(),
        breakable: None,
        end: None,
    };

    let func_name = interner.intern("test");
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Function(Box::new(HirFunction {
                name: func_name,
                type_params: vec![],
                params: vec![],
                cli_args: None,
                ret_ty: Some(numerus_id),
                err_ty: None,
                body: Some(body),
                posture: radix_syntax::CallablePosture::SyncFinite,
                is_async: false,
                is_generator: false,
                is_kernel: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
            })),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let codegen = SwiftCodegen::new(&hir, &table, &interner);
    assert_eq!(codegen.callable_ret_tys.get(&DefId(1)), Some(&numerus_id));
    assert_eq!(codegen.callable_ret_tys.get(&DefId(999)), None);
    let result = codegen.generate(&hir, &table, &interner);
    assert!(
        result.is_err(),
        "generate() must reject Promissum at the public entry point"
    );
    let err = result.unwrap_err();
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "swift_promissum_unsupported_not_yet"),
        "expected swift_promissum_unsupported, got: {:?}",
        err.args
    );
}

#[test]
fn emitter_rejects_unsupported_tensor_fuzzy_equality_with_the_shared_issue() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let dimension = types.intern_index(radix_types::IndexExpr::Literal(2));
    let tensor = types.tensor_with_shape(element, dimension);
    let span = Span::default();
    let path = |id| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(DefId(id)),
        ty: Some(tensor),
        span,
    };
    let boolean = types.primitive(Primitive::Bool);
    let lift = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Binary(HirBinOp::FuzzyEq, Box::new(path(1)), Box::new(path(2))),
        ty: Some(boolean),
        span,
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(Vec::new(), Some(Box::new(lift)), span)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let error = codegen
        .generate(&hir, &types, &interner)
        .expect_err("Swift does not lower tensor-times-tensor");
    assert!(error.args.iter().any(|arg| {
        arg.name == "issue" && arg.value == "tensor_lift_unsupported_on_target_not_yet"
    }));
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "target" && arg.value == "swift")
    );
}

fn lift_path(id: u32, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(DefId(id)),
        ty: Some(ty),
        span: Span::default(),
    }
}

fn lift_binary(op: HirBinOp, lhs: HirExpression, rhs: HirExpression, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)),
        ty: Some(ty),
        span: Span::default(),
    }
}

#[test]
fn tensor_extremum_pair_uses_the_shared_gate_and_classifier() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let float = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let integer = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let dimension = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dimension]));
    let float_tensor = types.tensor_with_shape(float, shape);
    let integer_tensor = types.tensor_with_shape(integer, shape);
    let method = interner.intern("maximus");
    let minimum_method = interner.intern("minimus");
    let function_name = interner.intern("extremum_test");
    let receiver_name = interner.intern("receiver");
    let argument_name = interner.intern("argument");
    let make_call = |method: radix_lexer::Symbol,
                     argument_ty: radix_types::TypeId,
                     result_ty: radix_types::TypeId| HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::MethodCall(
            Box::new(HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Path(DefId(1)),
                ty: Some(float_tensor),
                span: Span::default(),
            }),
            method,
            Vec::new(),
            vec![radix_hir::HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: HirExpression {
                    id: HirId(2),
                    kind: HirExpressionKind::Path(DefId(2)),
                    ty: Some(argument_ty),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            None,
        ),
        ty: Some(result_ty),
        span: Span::default(),
    };
    let generate_module = |expr: HirExpression, argument_ty: radix_types::TypeId| {
        let span = Span::default();
        let function = HirFunction {
            name: function_name,
            type_params: Vec::new(),
            params: vec![
                HirParam {
                    def_id: DefId(1),
                    name: receiver_name,
                    ty: float_tensor,
                    mode: HirParamMode::Owned,
                    optional: false,
                    sponte: false,
                    default: None,
                    span,
                },
                HirParam {
                    def_id: DefId(2),
                    name: argument_name,
                    ty: argument_ty,
                    mode: HirParamMode::Owned,
                    optional: false,
                    sponte: false,
                    default: None,
                    span,
                },
            ],
            cli_args: None,
            ret_ty: expr.ty,
            err_ty: None,
            body: Some(HirBlock::simple(Vec::new(), Some(Box::new(expr)), span)),
            posture: radix_syntax::CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
        };
        let hir = HirModule {
            items: vec![HirItem {
                annotations: Vec::new(),
                id: HirId(4),
                def_id: DefId(4),
                kind: HirItemKind::Function(Box::new(function)),
                span,
            }],
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        let codegen = SwiftCodegen::new(&hir, &types, &interner);
        codegen.generate(&hir, &types, &interner)
    };

    let supported = generate_module(make_call(method, float_tensor, float_tensor), float_tensor)
        .expect("same-kind tensor maximus is admitted by the Swift gate");
    assert!(supported.code.contains("zipCells"), "{}", supported.code);

    let minimum = generate_module(
        make_call(minimum_method, float_tensor, float_tensor),
        float_tensor,
    )
    .expect("same-kind tensor minimus is admitted by the Swift gate");
    assert!(minimum.code.contains("zipCells"), "{}", minimum.code);
    assert!(minimum.code.contains("a < b"), "{}", minimum.code);

    let error = generate_module(
        make_call(method, integer_tensor, float_tensor),
        integer_tensor,
    )
    .expect_err("the gate rejects a tensor maximus with mismatched element kinds");
    assert!(error.args.iter().any(|arg| {
        arg.name == "issue" && arg.value == "tensor_lift_unsupported_on_target_not_yet"
    }));
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "target" && arg.value == "swift")
    );
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "op" && arg.value == "⊔ ⊓")
    );
}

fn emit_lift(
    types: &TypeTable,
    interner: &mut Interner,
    expr: HirExpression,
    bindings: &[(DefId, TypeId, &str)],
) -> String {
    let span = Span::default();
    let params = bindings
        .iter()
        .map(|(def_id, ty, name)| HirParam {
            def_id: *def_id,
            name: interner.intern(name),
            ty: *ty,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span,
        })
        .collect();
    let result_ty = expr.ty;
    let body = HirBlock::simple(Vec::new(), Some(Box::new(expr)), span);
    let function = HirFunction {
        name: interner.intern("lift_test"),
        type_params: Vec::new(),
        params,
        cli_args: None,
        ret_ty: result_ty,
        err_ty: None,
        body: Some(body),
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    };
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(90),
            def_id: DefId(91),
            kind: HirItemKind::Function(Box::new(function)),
            span,
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, types, interner);
    codegen
        .generate(&hir, types, interner)
        .expect("tensor lift should emit")
        .code
}

#[test]
fn integer_tensor_division_and_remainder_emit_floor_helpers_and_their_block() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let shape = types.intern_index(IndexExpr::Literal(2));
    let tensor = types.tensor_with_shape(i32_ty, shape);

    for (op, expected_call) in [
        (HirBinOp::Div, "faberXDiv(Int128(l), Int128(_fabr3))"),
        (HirBinOp::Mod, "faberXMod(Int128(l), Int128(_fabr3))"),
    ] {
        let expr = lift_binary(op, lift_path(1, tensor), lift_path(2, i32_ty), tensor);
        let swift = emit_lift(
            &types,
            &mut interner,
            expr,
            &[(DefId(1), tensor, "a"), (DefId(2), i32_ty, "b")],
        );

        assert!(swift.contains(expected_call), "{swift}");
        assert!(
            swift.contains("func faberXDiv(_ a: Int128, _ b: Int128) -> Int128 {"),
            "{swift}"
        );
        assert!(
            swift.contains("func faberXMod(_ a: Int128, _ b: Int128) -> Int128 {"),
            "{swift}"
        );
        assert!(
            swift.contains("if b == 0 { faberFail(\"integer division failed\", 70) }"),
            "{swift}"
        );
    }
}

#[test]
fn tensor_true_division_emits_at_the_result_width() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(2));
    let inputs = types.tensor_with_shape(u8_ty, shape);
    let result = types.tensor_with_shape(f32_ty, shape);
    let expr = lift_binary(
        HirBinOp::TrueDiv,
        lift_path(1, inputs),
        lift_path(2, inputs),
        result,
    );

    let swift = emit_lift(
        &types,
        &mut interner,
        expr,
        &[(DefId(1), inputs, "a"), (DefId(2), inputs, "b")],
    );

    assert!(
        swift.contains("faberXDivF(Int128(l), Int128(r), Float.self)"),
        "{swift}"
    );
}

#[test]
fn same_element_hadamard_pairs_pass_the_gate_and_zip_cells() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let shape = types.intern_index(IndexExpr::Literal(2));
    let floats = types.tensor_with_shape(f32_ty, shape);
    let integers = types.tensor_with_shape(i32_ty, shape);

    for (tensor, op, expected_cell) in [
        (floats, HirBinOp::Hadamard, "Float(l) * Float(r)"),
        (floats, HirBinOp::HadamardDiv, "Float(l) / Float(r)"),
        (
            integers,
            HirBinOp::Hadamard,
            "faberXMul(Int128(l), Int128(r))",
        ),
        (
            integers,
            HirBinOp::HadamardDiv,
            "faberXDiv(Int128(l), Int128(r))",
        ),
    ] {
        let expr = lift_binary(op, lift_path(1, tensor), lift_path(2, tensor), tensor);
        let swift = emit_lift(
            &types,
            &mut interner,
            expr,
            &[(DefId(1), tensor, "a"), (DefId(2), tensor, "b")],
        );

        assert!(swift.contains("zipCells"), "{swift}");
        assert!(swift.contains(expected_cell), "{swift}");
    }
}

#[test]
fn different_element_hadamard_pairs_are_refused_with_the_shared_issue() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64_ty = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(2));
    let f32_tensor = types.tensor_with_shape(f32_ty, shape);
    let f64_tensor = types.tensor_with_shape(f64_ty, shape);

    for op in [HirBinOp::Hadamard, HirBinOp::HadamardDiv] {
        let expr = lift_binary(
            op,
            lift_path(1, f32_tensor),
            lift_path(2, f64_tensor),
            f32_tensor,
        );
        let hir = HirModule {
            items: Vec::new(),
            entry: Some(HirBlock::simple(
                Vec::new(),
                Some(Box::new(expr)),
                Span::default(),
            )),
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        let error = SwiftCodegen::new(&hir, &types, &interner)
            .generate(&hir, &types, &interner)
            .expect_err("different-element Hadamard lifts are unsupported");

        assert!(error.args.iter().any(|arg| {
            arg.name == "issue" && arg.value == "tensor_lift_unsupported_on_target_not_yet"
        }));
        assert!(
            error
                .args
                .iter()
                .any(|arg| { arg.name == "target" && arg.value == "swift" })
        );
    }
}

#[test]
fn tensor_float_addition_broadcasts_scalar_with_map_cells() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let shape = types.intern_index(IndexExpr::Literal(2));
    let tensor = types.tensor_with_shape(f32_ty, shape);
    let left = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(tensor),
        span: Span::default(),
    };
    let scalar = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Float(1.0)),
        ty: Some(f32_ty),
        span: Span::default(),
    };
    let expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Binary(HirBinOp::Add, Box::new(left), Box::new(scalar)),
        ty: Some(tensor),
        span: Span::default(),
    };

    let swift = emit_lift(&types, &mut interner, expr, &[(DefId(1), tensor, "a")]);

    assert!(swift.contains("FaberTensor<Float>"));
    assert!(swift.contains("mapCells"));
}

#[test]
fn scalar_left_subtraction_preserves_operand_order_and_broadcasts() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let f64_ty = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(2));
    let tensor = types.tensor_with_shape(f64_ty, shape);
    let scalar = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Float(10.0)),
        ty: Some(f64_ty),
        span: Span::default(),
    };
    let right = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(tensor),
        span: Span::default(),
    };
    let expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Binary(HirBinOp::Sub, Box::new(scalar), Box::new(right)),
        ty: Some(tensor),
        span: Span::default(),
    };

    let swift = emit_lift(&types, &mut interner, expr, &[(DefId(1), tensor, "a")]);

    assert!(swift.contains("mapCells"));
    assert!(swift.contains("Double(_fabl3) - Double(r)"));
}

#[test]
fn wrapping_and_saturating_tensor_cells_land_with_their_element_policy() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let wrapping = types.intern(Type::ModularWord(NumericWidth::U8));
    let saturating = types.intern(Type::SaturatingWord(NumericWidth::U8));
    let shape = types.intern_index(IndexExpr::Literal(2));
    let wrapping_tensor = types.tensor_with_shape(wrapping, shape);
    let saturating_tensor = types.tensor_with_shape(saturating, shape);
    let make_expr = |tensor| {
        let left = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Path(DefId(1)),
            ty: Some(tensor),
            span: Span::default(),
        };
        let scalar = HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(1)),
            ty: None,
            span: Span::default(),
        };
        HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Binary(HirBinOp::Add, Box::new(left), Box::new(scalar)),
            ty: Some(tensor),
            span: Span::default(),
        }
    };

    let wrapping_swift = emit_lift(
        &types,
        &mut interner,
        make_expr(wrapping_tensor),
        &[(DefId(1), wrapping_tensor, "wrapping")],
    );
    let saturating_swift = emit_lift(
        &types,
        &mut interner,
        make_expr(saturating_tensor),
        &[(DefId(1), saturating_tensor, "saturating")],
    );

    assert!(wrapping_swift.contains("UInt8(truncatingIfNeeded: Int128(faberXAdd("));
    assert!(saturating_swift.contains("UInt8(clamping: Int128(faberXAdd("));
}

#[test]
fn unary_minus_on_u8_tensor_uses_exact_negation_and_element_store() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let u8_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let shape = types.intern_index(IndexExpr::Literal(2));
    let tensor = types.tensor_with_shape(u8_ty, shape);
    let operand = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(tensor),
        span: Span::default(),
    };
    let expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Unary(HirUnOp::Neg, Box::new(operand)),
        ty: Some(tensor),
        span: Span::default(),
    };

    let swift = emit_lift(&types, &mut interner, expr, &[(DefId(1), tensor, "t")]);

    assert!(swift.contains("FaberTensor<UInt8>"));
    assert!(swift.contains("faberXNeg(Int128(v))"));
    assert!(swift.contains("faberXStore(Int128(faberXNeg(Int128(v)))"));
}

#[test]
fn same_element_float_tensor_addition_emits_zip_cells() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let f64_ty = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(2));
    let tensor = types.tensor_with_shape(f64_ty, shape);
    let left = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(tensor),
        span: Span::default(),
    };
    let right = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(DefId(2)),
        ty: Some(tensor),
        span: Span::default(),
    };
    let expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Binary(HirBinOp::Add, Box::new(left), Box::new(right)),
        ty: Some(tensor),
        span: Span::default(),
    };

    let swift = emit_lift(
        &types,
        &mut interner,
        expr,
        &[(DefId(1), tensor, "a"), (DefId(2), tensor, "b")],
    );

    assert!(swift.contains("FaberTensor<Double>"));
    assert!(swift.contains("zipCells"));
    assert!(!swift.contains("not_yet"));
}

#[test]
fn tensor_multiply_evaluates_each_operand_once() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let i16_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I16));
    let shape = types.intern_index(IndexExpr::Literal(2));
    let tensor = types.tensor_with_shape(i16_ty, shape);
    let left = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(tensor),
        span: Span::default(),
    };
    let right = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(DefId(2)),
        ty: Some(tensor),
        span: Span::default(),
    };
    let expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Binary(HirBinOp::Mul, Box::new(left), Box::new(right)),
        ty: Some(tensor),
        span: Span::default(),
    };

    let swift = emit_lift(
        &types,
        &mut interner,
        expr,
        &[(DefId(1), tensor, "a"), (DefId(2), tensor, "b")],
    );

    assert_eq!(swift.matches("let _fabl3 = p_a").count(), 1);
    assert_eq!(swift.matches("let _fabr3 = p_b").count(), 1);
}

/// The pre-pass must find Promissum anywhere in expression type
/// annotations, not just at the top level of a function body.
#[test]
fn reject_hir_promissum_detects_in_expression_ty() {
    let mut interner = Interner::new();
    let mut table = TypeTable::new();
    let numerus_id = table.primitive(Primitive::Int);
    let promissum_id = table.intern(Type::Promise(numerus_id));

    let expr = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Empty,
        ty: Some(promissum_id),
        span: Span::default(),
    };
    let body = HirBlock {
        discipline: Default::default(),
        statements: vec![],
        expr: Some(Box::new(expr)),
        span: Span::default(),
        breakable: None,
        end: None,
    };
    let func_name = interner.intern("test");
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Function(Box::new(HirFunction {
                name: func_name,
                type_params: vec![],
                params: vec![],
                cli_args: None,
                ret_ty: None,
                err_ty: None,
                body: Some(body),
                posture: radix_syntax::CallablePosture::SyncFinite,
                is_async: false,
                is_generator: false,
                is_kernel: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
            })),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let codegen = SwiftCodegen::new(&hir, &table, &interner);
    let result = reject_hir_promissum(&codegen, &hir);
    assert!(
        result.is_err(),
        "reject_hir_promissum must detect Promissum in expression type annotations"
    );
}

/// An empty HIR program must pass Promissum rejection.
#[test]
fn empty_hir_passes_promissum_rejection() {
    let interner = Interner::new();
    let table = TypeTable::new();
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &table, &interner);
    let result = reject_hir_promissum(&codegen, &hir);
    assert!(result.is_ok(), "empty HIR must pass Promissum rejection");
}

/// F-055: `resolve_def` must panic for missing `DefId`, not silently emit
/// `/* unresolved_def */`.
#[test]
#[should_panic(expected = "F-055")]
fn resolve_def_panics_for_missing_def_id() {
    let interner = Interner::new();
    let table = TypeTable::new();
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &table, &interner);
    codegen.resolve_def(DefId(999));
}

#[test]
fn package_member_elides_imports_and_uses_static_top_level_functions() {
    let mut interner = Interner::new();
    let path = interner.intern("./position");
    let imported = interner.intern("position");
    let alias = interner.intern("rooms");
    let function_name = interner.intern("room_count");
    let const_name = interner.intern("room_limit");
    let table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(0),
                def_id: DefId(10),
                kind: HirItemKind::Import(radix_hir::HirImport {
                    path,
                    visibility: radix_syntax::Visibility::Private,
                    items: vec![radix_hir::HirImportItem {
                        def_id: DefId(11),
                        name: imported,
                        alias: Some(alias),
                    }],
                    selective: false,
                    target: None,
                }),
                span: Span::default(),
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(1),
                def_id: DefId(12),
                kind: HirItemKind::Function(Box::new(HirFunction {
                    name: function_name,
                    type_params: vec![],
                    params: vec![],
                    cli_args: None,
                    ret_ty: None,
                    err_ty: None,
                    body: Some(HirBlock::simple(vec![], None, Span::default())),
                    posture: radix_syntax::CallablePosture::SyncFinite,
                    is_async: false,
                    is_generator: false,
                    is_kernel: false,
                    test: None,
                    field_walk_template: false,
                    field_walk_instance: false,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                    is_arena: false,
                })),
                span: Span::default(),
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(2),
                def_id: DefId(13),
                kind: HirItemKind::Constant(radix_hir::HirConst {
                    name: const_name,
                    ty: Some(int_ty),
                    value: HirExpression {
                        id: HirId(3),
                        kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(8)),
                        ty: Some(int_ty),
                        span: Span::default(),
                    },
                    mutable: false,
                    is_await: false,
                    statica: None,
                }),
                span: Span::default(),
            },
        ],
        entry: Some(HirBlock::simple(vec![], None, Span::default())),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = SwiftCodegen::new(&hir, &table, &interner);
    codegen.set_output_mode(OutputMode::PackageMember, Some("Rooms"));
    let output = codegen.generate(&hir, &table, &interner).unwrap();
    assert!(output.code.contains("enum Rooms {"));
    assert!(output.code.contains("static func room_count()"));
    assert!(output.code.contains("static let room_limit: Int = 8"));
    assert!(!output.code.contains("import "));
    assert!(!output.code.contains("@main"));
}

#[test]
fn package_alias_qualified_method_routes_in_entry_mode() {
    let mut interner = Interner::new();
    let member = interner.intern("room");
    let another_member = interner.intern("shout");
    let mut imports = Vec::new();
    for (id, path, name, alias) in [
        (99, "./position", "position", "rooms"),
        (100, "./label", "label", "labels"),
    ] {
        imports.push(HirItem {
            annotations: Vec::new(),
            id: HirId(id),
            def_id: DefId(id + 10),
            kind: HirItemKind::Import(radix_hir::HirImport {
                path: interner.intern(path),
                visibility: radix_syntax::Visibility::Private,
                items: vec![radix_hir::HirImportItem {
                    def_id: DefId(id),
                    name: interner.intern(name),
                    alias: Some(interner.intern(alias)),
                }],
                selective: false,
                target: None,
            }),
            span: Span::default(),
        });
    }
    let table = TypeTable::new();
    let alias_ty = table.primitive(Primitive::Int);
    let hir = HirModule {
        items: imports,
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = SwiftCodegen::new(&hir, &table, &interner);
    codegen.set_output_mode(OutputMode::Application, None);
    codegen.set_package_imports_elided(true);
    codegen.set_alias_namespaces(&std::collections::HashMap::from([
        (DefId(99), "Position".to_owned()),
        (DefId(100), "Labels".to_owned()),
    ]));
    let mut writer = radix_codegen_shared::CodeWriter::new();
    for (id, method) in [(99, member), (100, another_member)] {
        let receiver = HirExpression {
            id: HirId(id + 1),
            kind: HirExpressionKind::Path(DefId(id)),
            ty: None,
            span: Span::default(),
        };
        let argument = radix_hir::HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr: HirExpression {
                id: HirId(id + 2),
                kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(8)),
                ty: None,
                span: Span::default(),
            },
            span: Span::default(),
        };
        let expression = HirExpression {
            id: HirId(id + 3),
            kind: HirExpressionKind::MethodCall(
                Box::new(receiver),
                method,
                vec![],
                vec![argument],
                None,
            ),
            ty: None,
            span: Span::default(),
        };
        crate::expr::generate_expr(&codegen, &expression, &mut writer).unwrap();
        writer.write(";");
    }
    let alias_field = HirExpression {
        id: HirId(104),
        kind: HirExpressionKind::Field(
            Box::new(HirExpression {
                id: HirId(105),
                kind: HirExpressionKind::Path(DefId(99)),
                ty: Some(alias_ty),
                span: Span::default(),
            }),
            member,
        ),
        ty: None,
        span: Span::default(),
    };
    crate::expr::generate_expr(&codegen, &alias_field, &mut writer).unwrap();
    writer.write(";");
    assert_eq!(
        writer.finish(),
        "Position.room(8);Labels.shout(8);Position.room;"
    );
}

#[test]
fn single_file_alias_reference_is_not_routed_without_a_namespace() {
    let mut interner = Interner::new();
    let binding = interner.intern("rooms");
    let function = interner.intern("position");
    let method = interner.intern("room");
    let path = interner.intern("./position");
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(10),
            kind: HirItemKind::Import(radix_hir::HirImport {
                path,
                visibility: radix_syntax::Visibility::Private,
                items: vec![radix_hir::HirImportItem {
                    def_id: DefId(11),
                    name: function,
                    alias: Some(binding),
                }],
                selective: false,
                target: None,
            }),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let table = TypeTable::new();
    let codegen = SwiftCodegen::new(&hir, &table, &interner);
    let expression = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::MethodCall(
            Box::new(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Path(DefId(11)),
                ty: None,
                span: Span::default(),
            }),
            method,
            vec![],
            vec![],
            None,
        ),
        ty: None,
        span: Span::default(),
    };
    let mut writer = radix_codegen_shared::CodeWriter::new();
    let result = crate::expr::generate_expr(&codegen, &expression, &mut writer);
    assert!(
        result.is_err(),
        "unrouted alias call must retain the normal unsupported-call refusal"
    );
    assert!(
        writer.finish().is_empty(),
        "an unresolved call must not emit a namespace-qualified name"
    );
}

#[test]
fn package_members_scope_same_private_nominal_name_independently() {
    let mut interner = Interner::new();
    let session = interner.intern("Session");
    let table = TypeTable::new();
    let mut outputs = Vec::new();
    for (namespace, def_id) in [("Position", DefId(31)), ("Label", DefId(41))] {
        let hir = HirModule {
            items: vec![HirItem {
                annotations: Vec::new(),
                id: HirId(def_id.0),
                def_id,
                kind: HirItemKind::Struct(radix_hir::HirStruct {
                    name: session,
                    type_params: vec![],
                    fields: vec![],
                    methods: vec![],
                    implements: vec![],
                }),
                span: Span::default(),
            }],
            entry: None,
            entry_annotations: vec![],
            entry_args_name: None,
            entry_is_async: false,
        };
        let mut codegen = SwiftCodegen::new(&hir, &table, &interner);
        codegen.set_output_mode(OutputMode::PackageMember, Some(namespace));
        let output = codegen.generate(&hir, &table, &interner).unwrap();
        let namespace_body = output
            .code
            .split_once(&format!("enum {namespace} {{"))
            .expect("namespace enum wrapper")
            .1;
        assert!(namespace_body.contains("class Session"), "{}", output.code);
        // Swift accepts an `extension` only at file scope, where a nested
        // private nominal can only be named through its namespace, so the
        // synthesized conformances are declared with the class instead.
        assert!(
            namespace_body.contains("class Session: CustomStringConvertible, Equatable"),
            "{}",
            output.code
        );
        assert!(!output.code.contains("extension "), "{}", output.code);
        let other = if namespace == "Position" {
            "Label"
        } else {
            "Position"
        };
        assert!(
            !output.code.contains(other),
            "a package member must not name another member's private nominal:\n{}",
            output.code
        );
        outputs.push(output.code);
    }
    assert_eq!(
        outputs[0].replace("enum Position {", "enum Namespace {"),
        outputs[1].replace("enum Label {", "enum Namespace {")
    );
}

#[test]
fn package_member_preserves_unicode_literal_bytes() {
    let mut interner = Interner::new();
    let function_name = interner.intern("glyphs");
    let literal = interner.intern_raw("…²½ﬁ");
    let table = TypeTable::new();
    let text_ty = table.primitive(Primitive::String);
    let body = HirBlock::simple(
        vec![],
        Some(Box::new(HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Literal(radix_hir::HirLiteral::String(literal)),
            ty: Some(text_ty),
            span: Span::default(),
        })),
        Span::default(),
    );
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Function(Box::new(HirFunction {
                name: function_name,
                type_params: vec![],
                params: vec![],
                cli_args: None,
                ret_ty: Some(text_ty),
                err_ty: None,
                body: Some(body),
                posture: radix_syntax::CallablePosture::SyncFinite,
                is_async: false,
                is_generator: false,
                is_kernel: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
            })),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = SwiftCodegen::new(&hir, &table, &interner);
    codegen.set_output_mode(OutputMode::PackageMember, Some("Glyphs"));
    let output = codegen.generate(&hir, &table, &interner).unwrap();
    assert!(
        output
            .code
            .as_bytes()
            .windows("…²½ﬁ".len())
            .any(|bytes| bytes == "…²½ﬁ".as_bytes()),
        "{}",
        output.code
    );
}

#[test]
fn seeded_runtime_helper_is_emitted_once_and_reported() {
    let interner = Interner::new();
    let table = TypeTable::new();
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = SwiftCodegen::new(&hir, &table, &interner);
    let mut helpers = RuntimeHelpers::default();
    helpers.formatting.uses_float_display = true;
    codegen.set_runtime_helper_seed(&SwiftNeeds::default(), helpers);
    let output = codegen.generate(&hir, &table, &interner).unwrap();
    assert_eq!(output.code.matches("func faberFractus64").count(), 1);
    assert!(output.runtime_helpers.formatting.uses_float_display);
}

// EOT-2W: Swift has no per-value import form; all imports fail closed with
// the structured `swift_import_unsupported` issue. Selective bindings hit
// the same gate — never a silent drop.
#[test]
fn selective_import_rejected_with_structured_issue() {
    let mut interner = Interner::new();
    let path = interner.intern("norma:consolum");
    let dic = interner.intern("dic");
    let output = interner.intern("output");

    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Import(radix_hir::HirImport {
                path,
                visibility: radix_syntax::Visibility::Private,
                items: vec![radix_hir::HirImportItem {
                    def_id: DefId(2),
                    name: dic,
                    alias: Some(output),
                }],
                selective: true,
                target: None,
            }),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let table = TypeTable::new();
    let mut codegen = SwiftCodegen::new(&hir, &table, &interner);
    let err = codegen
        .generate(&hir, &table, &interner)
        .expect_err("selective import must fail closed in the Swift backend");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "swift_import_unsupported_not_yet"),
        "expected swift_import_unsupported, got: {:?}",
        err.args
    );
    codegen.set_package_imports_elided(true);
    let linked_err = codegen
        .generate(&hir, &table, &interner)
        .expect_err("selective imports are not namespace links");
    assert!(
        linked_err
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "swift_import_unsupported_not_yet")
    );
    codegen.set_output_mode(OutputMode::PackageMember, Some("Caller"));
    let member_err = codegen
        .generate(&hir, &table, &interner)
        .expect_err("selective imports are not namespace links");
    assert!(
        member_err
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "swift_import_unsupported_not_yet"),
        "expected swift_import_unsupported, got: {:?}",
        member_err.args
    );
}

#[test]
fn json_valor_helper_seed_emits_the_trap_support_it_uses() {
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let types = TypeTable::new();
    let mut codegen = SwiftCodegen::new(&hir, &types, &interner);
    codegen.set_runtime_helper_seed(
        &SwiftNeeds::default(),
        RuntimeHelpers {
            support: RuntimeSupportHelpers {
                uses_valor: true,
                ..RuntimeSupportHelpers::default()
            },
            uses_json: true,
            ..RuntimeHelpers::default()
        },
    );

    let output = codegen.generate(&hir, &types, &interner).unwrap();
    assert!(output.runtime_helpers.support.uses_trap_helpers);
    assert!(output.runtime_helpers.uses_faber_runtime);
    assert!(output.code.contains("import FaberRuntime"));
    assert!(
        output
            .code
            .contains("faberFail(\"JSON number is outside the value range\", 65)")
    );
    assert!(output.code.contains("exit(faberAbortClass(message))"));
}

#[test]
fn format_helper_seed_imports_magnus_runtime_without_inf() {
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let types = TypeTable::new();
    let mut codegen = SwiftCodegen::new(&hir, &types, &interner);
    codegen.set_runtime_helper_seed(
        &SwiftNeeds::default(),
        RuntimeHelpers {
            uses_format_helper: true,
            ..RuntimeHelpers::default()
        },
    );
    let output = codegen.generate(&hir, &types, &interner).unwrap();
    assert!(output.runtime_helpers.uses_faber_runtime);
    assert!(output.code.contains("import FaberRuntime"));
}

#[test]
fn return_size_axis_matches_and_rejects_ambiguous_or_arithmetic_results() {
    let mut types = TypeTable::new();
    let n = radix_lexer::Symbol(1);
    let param = types.intern_index(IndexExpr::Param(n));
    let four = types.intern_index(IndexExpr::Literal(4));
    let three = types.intern_index(IndexExpr::Literal(3));
    let arithmetic = types.intern_index(IndexExpr::Affine {
        base: four,
        offset: 1,
    });
    let declared = types.intern_index(IndexExpr::Tuple(vec![param, param]));
    let same = types.intern_index(IndexExpr::Tuple(vec![four, four]));
    let conflicting = types.intern_index(IndexExpr::Tuple(vec![four, three]));
    let unsupported = types.intern_index(IndexExpr::Tuple(vec![four, arithmetic]));
    let wrong_rank = types.intern_index(IndexExpr::Tuple(vec![four]));
    let find = |actual, name| shape_boundary::return_size_axis(&types, declared, actual, name);
    assert_eq!(find(same, n), Some(four));
    assert_eq!(find(conflicting, n), None);
    assert_eq!(find(unsupported, n), None);
    assert_eq!(find(wrong_rank, n), None);
    assert_eq!(find(same, radix_lexer::Symbol(2)), None);

    let affine_param = types.intern_index(IndexExpr::Affine {
        base: param,
        offset: 1,
    });
    let divided_param = types.intern_index(IndexExpr::Divide {
        numerator: param,
        divisor: 2,
    });
    let declared_affine = types.intern_index(IndexExpr::Tuple(vec![param, affine_param]));
    let declared_divided = types.intern_index(IndexExpr::Tuple(vec![param, divided_param]));
    assert_eq!(
        shape_boundary::return_size_axis(&types, declared_affine, same, n),
        None
    );
    assert_eq!(
        shape_boundary::return_size_axis(&types, declared_divided, same, n),
        None
    );
    assert!(!shape_boundary::index_mentions_param(
        &types,
        declared_affine,
        radix_lexer::Symbol(2)
    ));
}

#[test]
fn set_inclusion_methods_emit_swift_strict_and_inclusive_members() {
    use radix_hir::{HirCallArg, HirLocal, HirStatement, HirStatementKind};

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let set_ty = types.intern(Type::Set(int_ty));
    let span = Span::default();

    let mut statements = vec![
        HirStatement {
            id: HirId(1),
            kind: HirStatementKind::Local(HirLocal {
                def_id: DefId(10),
                name: interner.intern("left"),
                ty: Some(set_ty),
                init: Some(HirExpression {
                    id: HirId(2),
                    kind: HirExpressionKind::Empty,
                    ty: Some(set_ty),
                    span,
                }),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span,
        },
        HirStatement {
            id: HirId(3),
            kind: HirStatementKind::Local(HirLocal {
                def_id: DefId(11),
                name: interner.intern("right"),
                ty: Some(set_ty),
                init: Some(HirExpression {
                    id: HirId(4),
                    kind: HirExpressionKind::Empty,
                    ty: Some(set_ty),
                    span,
                }),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span,
        },
    ];

    for (idx, name) in ["subset", "subseteq", "supset", "supseteq"]
        .iter()
        .enumerate()
    {
        let base = 10 + (idx as u32) * 5;
        statements.push(HirStatement {
            id: HirId(base),
            kind: HirStatementKind::Local(HirLocal {
                def_id: DefId(20 + idx as u32),
                name: interner.intern(&format!("res_{name}")),
                ty: Some(bool_ty),
                init: Some(HirExpression {
                    id: HirId(base + 1),
                    kind: HirExpressionKind::MethodCall(
                        Box::new(HirExpression {
                            id: HirId(base + 2),
                            kind: HirExpressionKind::Path(DefId(10)),
                            ty: Some(set_ty),
                            span,
                        }),
                        interner.intern(name),
                        Vec::new(),
                        vec![HirCallArg {
                            name: None,
                            expr: HirExpression {
                                id: HirId(base + 3),
                                kind: HirExpressionKind::Path(DefId(11)),
                                ty: Some(set_ty),
                                span,
                            },
                            spread: false,
                            marker: None,
                            span,
                        }],
                        None,
                    ),
                    ty: Some(bool_ty),
                    span,
                }),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span,
        });
    }

    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(statements, None, span)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("swift set relations emit");
    assert!(
        output.code.contains("l_left.isStrictSubset(of: l_right)"),
        "{}",
        output.code
    );
    assert!(
        output.code.contains("l_left.isSubset(of: l_right)"),
        "{}",
        output.code
    );
    assert!(
        output.code.contains("l_left.isStrictSuperset(of: l_right)"),
        "{}",
        output.code
    );
    assert!(
        output.code.contains("l_left.isSuperset(of: l_right)"),
        "{}",
        output.code
    );
}

#[test]
fn swift_emits_point_set_range_inclusion_closures() {
    use radix_hir::{HirCallArg, HirLiteral, HirRangeKind, HirStatement};

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = types.primitive(Primitive::Int);
    let range_ty = types.intervallum(int_ty);
    let bool_ty = types.primitive(Primitive::Bool);
    let span = Span::default();

    let left_def = DefId(21);
    let right_def = DefId(22);
    let make_range = |base: u32, s: u64, e: u64, kind: HirRangeKind| HirExpression {
        id: HirId(base),
        kind: HirExpressionKind::Range {
            start: Box::new(HirExpression {
                id: HirId(base + 1),
                kind: HirExpressionKind::Literal(HirLiteral::Int(s)),
                ty: Some(int_ty),
                span,
            }),
            end: Box::new(HirExpression {
                id: HirId(base + 2),
                kind: HirExpressionKind::Literal(HirLiteral::Int(e)),
                ty: Some(int_ty),
                span,
            }),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind,
            descending: false,
            implied_start: false,
        },
        ty: Some(range_ty),
        span,
    };

    let mut statements = vec![
        HirStatement {
            id: HirId(1),
            kind: HirStatementKind::Local(HirLocal {
                def_id: left_def,
                name: interner.intern("left"),
                ty: Some(range_ty),
                init: Some(make_range(2, 1, 5, HirRangeKind::Exclusive)),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span,
        },
        HirStatement {
            id: HirId(6),
            kind: HirStatementKind::Local(HirLocal {
                def_id: right_def,
                name: interner.intern("right"),
                ty: Some(range_ty),
                init: Some(make_range(7, 1, 4, HirRangeKind::Inclusive)),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span,
        },
    ];
    for (idx, method) in ["subset", "subseteq", "supset", "supseteq"]
        .into_iter()
        .enumerate()
    {
        let base = 20 + (idx as u32) * 10;
        statements.push(HirStatement {
            id: HirId(base),
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(base + 1),
                kind: HirExpressionKind::MethodCall(
                    Box::new(HirExpression {
                        id: HirId(base + 2),
                        kind: HirExpressionKind::Path(left_def),
                        ty: Some(range_ty),
                        span,
                    }),
                    interner.intern(method),
                    Vec::new(),
                    vec![HirCallArg {
                        expr: HirExpression {
                            id: HirId(base + 3),
                            kind: HirExpressionKind::Path(right_def),
                            ty: Some(range_ty),
                            span,
                        },
                        name: None,
                        marker: None,
                        spread: false,
                        span,
                    }],
                    None,
                ),
                ty: Some(bool_ty),
                span,
            }),
            span,
        });
    }

    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(statements, None, span)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("swift range relations emit");
    assert_eq!(
        output.code.matches("let iEmpty =").count(),
        4,
        "expected four range inclusion closures in:\n{}",
        output.code
    );
    assert!(output.code.contains("(l_left, l_right)"), "{}", output.code);
}
