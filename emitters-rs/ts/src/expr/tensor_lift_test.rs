//! Fail-closed tests for vector and matrix lift forms at the TS expression emitter.

use super::generate_expr;
use crate::module::TsCodegen;
use radix_codegen_shared::CodeWriter;
use radix_codegen_shared::tensor_lift_gate::{ISSUE, MATRIX_ISSUE};
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirId, HirModule, HirUnOp,
};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: span(),
    }
}

fn path(id: u32, ty: TypeId) -> HirExpression {
    expr(id, HirExpressionKind::Path(DefId(id)), ty)
}

fn program() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn assert_issue(codegen: &TsCodegen<'_>, expression: &HirExpression, issue: &str) {
    let mut writer = CodeWriter::new();
    let error = generate_expr(codegen, expression, &mut writer)
        .expect_err("unlowered shaped lifts must fail closed");
    let issue = radix_codegen_shared::not_yet_issue(issue);
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == issue),
        "unexpected diagnostic: {error:?}"
    );
    assert!(writer.finish().is_empty(), "refusal wrote partial output");
}

fn register_types(types: &mut TypeTable) -> (TypeId, TypeId, TypeId, TypeId) {
    let number = types.primitive(Primitive::Float);
    let boolean = types.primitive(Primitive::Bool);
    let extent = types.intern_index(IndexExpr::Literal(3));
    let vector = types.vector_with_width(number, extent);
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent, extent]));
    let matrix = types.matrix_with_shape(number, shape);
    (number, boolean, vector, matrix)
}

#[test]
fn matrix_lift_test_types_keep_unsupported_operations_fail_closed() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let (number, boolean, _vector, matrix) = register_types(&mut types);
    let program = program();
    let codegen = TsCodegen::new(&program, &types, &interner);
    let unsupported = [
        HirBinOp::Lt,
        HirBinOp::Gt,
        HirBinOp::LtEq,
        HirBinOp::GtEq,
        HirBinOp::ApproxEq,
        HirBinOp::ApproxNotEq,
        HirBinOp::And,
        HirBinOp::Or,
    ];

    for op in unsupported {
        for (lhs_ty, rhs_ty) in [(matrix, matrix), (matrix, number), (number, matrix)] {
            let expression = expr(
                210,
                HirExpressionKind::Binary(
                    op,
                    Box::new(path(211, lhs_ty)),
                    Box::new(path(212, rhs_ty)),
                ),
                boolean,
            );
            assert_issue(&codegen, &expression, MATRIX_ISSUE);
        }
    }

    for (op, lhs, rhs) in [
        (HirBinOp::Mul, matrix, matrix),
        (HirBinOp::Div, matrix, matrix),
        (HirBinOp::Mod, matrix, matrix),
        (HirBinOp::Hadamard, matrix, number),
        (HirBinOp::HadamardDiv, number, matrix),
    ] {
        assert_issue(
            &codegen,
            &expr(
                220,
                HirExpressionKind::Binary(op, Box::new(path(221, lhs)), Box::new(path(222, rhs))),
                matrix,
            ),
            MATRIX_ISSUE,
        );
    }
}

#[test]
fn unlowered_tensor_binary_forms_use_the_shared_issue() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Float);
    let boolean = types.primitive(Primitive::Bool);
    let shape = types.intern_index(IndexExpr::Literal(3));
    let tensor = types.tensor_with_shape(number, shape);
    let bool_tensor = types.tensor_with_shape(boolean, shape);
    let text = types.primitive(Primitive::String);
    let text_tensor = types.tensor_with_shape(text, shape);
    let option_number = types.option(number);
    let edge_tensor = types.tensor_with_shape(option_number, shape);
    let disloco = interner.intern("disloco");
    let program = program();
    let codegen = TsCodegen::new(&program, &types, &interner);
    let forms = [
        (HirBinOp::Mul, tensor, tensor, tensor),
        (HirBinOp::Div, tensor, tensor, tensor),
        (HirBinOp::Mod, tensor, tensor, tensor),
        (HirBinOp::FuzzyEq, tensor, tensor, bool_tensor),
        (HirBinOp::FuzzyNotEq, tensor, tensor, bool_tensor),
        (HirBinOp::Add, tensor, bool_tensor, tensor),
        (HirBinOp::Hadamard, tensor, bool_tensor, tensor),
    ];
    for (id, (op, lhs_ty, rhs_ty, result_ty)) in forms.into_iter().enumerate() {
        let offset = u32::try_from(id).expect("small test-case index") * 3;
        let expression = expr(
            20 + offset,
            HirExpressionKind::Binary(
                op,
                Box::new(path(21 + offset, lhs_ty)),
                Box::new(path(22 + offset, rhs_ty)),
            ),
            result_ty,
        );
        assert_issue(&codegen, &expression, ISSUE);
    }

    let shifted = expr(
        50,
        HirExpressionKind::MethodCall(
            Box::new(path(51, tensor)),
            disloco,
            Vec::new(),
            Vec::new(),
            None,
        ),
        edge_tensor,
    );
    let coalesce = expr(
        52,
        HirExpressionKind::Binary(
            HirBinOp::Coalesce,
            Box::new(shifted),
            Box::new(path(53, number)),
        ),
        tensor,
    );
    assert_issue(&codegen, &coalesce, ISSUE);

    let unary = expr(
        57,
        HirExpressionKind::Unary(HirUnOp::Neg, Box::new(path(58, text_tensor))),
        text_tensor,
    );
    assert_issue(&codegen, &unary, ISSUE);

    let select = expr(
        59,
        HirExpressionKind::If {
            cond: Box::new(path(60, bool_tensor)),
            then_block: HirBlock::simple(Vec::new(), Some(Box::new(path(61, number))), span()),
            then_catch: None,
            else_block: None,
        },
        tensor,
    );
    assert_issue(&codegen, &select, ISSUE);
}

#[test]
fn mixed_tensor_lift_admission_still_refuses_other_element_families() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let integer = types.sized_numeric(Primitive::Int, NumericWidth::U16);
    let other_elements = [
        types.intern(Type::ModularWord(NumericWidth::U8)),
        types.intern(Type::SaturatingWord(NumericWidth::U8)),
        types.primitive(Primitive::Bool),
        types.primitive(Primitive::String),
        types.sized_numeric(Primitive::Float, NumericWidth::F32),
        types.sized_numeric(Primitive::Int, NumericWidth::D64),
        types.sized_numeric(Primitive::Int, NumericWidth::Inf),
    ];
    let shape = types.intern_index(IndexExpr::Literal(2));
    let tensor = types.tensor_with_shape(integer, shape);
    let others = other_elements.map(|element| types.tensor_with_shape(element, shape));
    let program = program();
    let codegen = TsCodegen::new(&program, &types, &interner);
    for other in others {
        for (left, right) in [(tensor, other), (other, tensor)] {
            for op in [
                HirBinOp::Add,
                HirBinOp::Sub,
                HirBinOp::Hadamard,
                HirBinOp::HadamardDiv,
            ] {
                let expression = expr(
                    3,
                    HirExpressionKind::Binary(
                        op,
                        Box::new(path(1, left)),
                        Box::new(path(2, right)),
                    ),
                    tensor,
                );
                assert_issue(&codegen, &expression, ISSUE);
            }
        }
    }
}

#[test]
fn ts_tensor_elementary_math_emits_expected_js_calls() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let extent = types.intern_index(IndexExpr::Literal(3));
    let tensor = types.tensor_with_shape(f64_ty, extent);
    let program = program();

    for (method, expected_body) in [
        ("exp2", "Math.pow(2, __v)"),
        ("log2", "Math.log2(__v)"),
        ("expm1", "Math.expm1(__v)"),
        ("log1p", "Math.log1p(__v)"),
    ] {
        let sym = interner.intern(method);
        let codegen = TsCodegen::new(&program, &types, &interner);
        let call = expr(
            2,
            HirExpressionKind::MethodCall(
                Box::new(path(1, tensor)),
                sym,
                Vec::new(),
                Vec::new(),
                None,
            ),
            tensor,
        );
        let mut writer = CodeWriter::new();
        generate_expr(&codegen, &call, &mut writer).expect("tensor math emits");
        let code = writer.finish();
        assert!(
            code.contains(expected_body),
            "tensor {method} emitted `{code}`, expected `{expected_body}`"
        );
    }
}

#[test]
fn tensor_lift_logical_refusals_use_english_labels() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let (_, boolean, _, matrix) = register_types(&mut types);
    let program = program();
    let codegen = TsCodegen::new(&program, &types, &interner);
    for (op, label) in [(HirBinOp::And, "and"), (HirBinOp::Or, "or")] {
        let expression = expr(
            300,
            HirExpressionKind::Binary(op, Box::new(path(301, matrix)), Box::new(path(302, matrix))),
            boolean,
        );
        let mut writer = CodeWriter::new();
        let error = generate_expr(&codegen, &expression, &mut writer).unwrap_err();
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "op" && arg.value == label),
            "{error:?}"
        );
        assert!(error.args.iter().any(|arg| arg.name == "issue"
            && arg.value == radix_codegen_shared::not_yet_issue(MATRIX_ISSUE)));
        assert!(writer.finish().is_empty());
    }
}

#[test]
fn tensor_coalesce_and_not_refusals_use_english_labels() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(3));
    let tensor = types.tensor_with_shape(number, shape);
    let option_number = types.option(number);
    let edge_tensor = types.tensor_with_shape(option_number, shape);
    let disloco = interner.intern("disloco");
    let program = program();
    let codegen = TsCodegen::new(&program, &types, &interner);
    let shifted = expr(
        310,
        HirExpressionKind::MethodCall(
            Box::new(path(311, tensor)),
            disloco,
            Vec::new(),
            Vec::new(),
            None,
        ),
        edge_tensor,
    );
    let coalesce = expr(
        312,
        HirExpressionKind::Binary(
            HirBinOp::Coalesce,
            Box::new(shifted),
            Box::new(path(313, number)),
        ),
        tensor,
    );
    let not = expr(
        314,
        HirExpressionKind::Unary(HirUnOp::Not, Box::new(path(315, tensor))),
        tensor,
    );
    for (expression, label) in [(coalesce, "coalesce"), (not, "not")] {
        let mut writer = CodeWriter::new();
        let error = generate_expr(&codegen, &expression, &mut writer).unwrap_err();
        for (name, value) in [
            ("op", label.to_owned()),
            ("issue", radix_codegen_shared::not_yet_issue(ISSUE)),
            ("target", "ts".to_owned()),
        ] {
            assert!(
                error
                    .args
                    .iter()
                    .any(|arg| arg.name == name && arg.value == value),
                "{error:?}"
            );
        }
        assert!(writer.finish().is_empty());
    }
}
