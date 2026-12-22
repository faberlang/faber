#![allow(clippy::approx_constant)]

use super::*;
use crate::PythonCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn empty_program() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn method_call(
    interner: &mut Interner,
    recv_ty: TypeId,
    result_ty: TypeId,
    name: &str,
) -> HirExpression {
    let recv = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Float(2.0)),
        ty: Some(recv_ty),
        span: span(),
    };
    let sym = interner.intern(name);
    HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::MethodCall(Box::new(recv), sym, Vec::new(), Vec::new(), None),
        ty: Some(result_ty),
        span: span(),
    }
}

#[test]
fn python_elementary_math_emits_scalar_and_tensor_calls_and_helper_arms() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(3));
    let tensor_f64 = types.tensor_with_shape(f64_ty, shape);
    let program = empty_program();

    for name in ["exp2", "log2", "expm1", "log1p"] {
        let f64_call = method_call(&mut interner, f64_ty, f64_ty, name);
        let f32_call = method_call(&mut interner, f32_ty, f32_ty, name);
        let tensor_call = method_call(&mut interner, tensor_f64, tensor_f64, name);
        let codegen = PythonCodegen::new(&program, &types, &interner);

        let mut f64_writer = CodeWriter::new();
        generate_expr(&codegen, &f64_call, &mut f64_writer).expect("f64 math emits");
        let f64_out = f64_writer.finish();
        assert_eq!(f64_out, format!("_faber_math(\"{name}\", 2.0)"));

        let mut f32_writer = CodeWriter::new();
        generate_expr(&codegen, &f32_call, &mut f32_writer).expect("f32 math emits");
        let f32_out = f32_writer.finish();
        assert_eq!(f32_out, format!("_faber_f32(_faber_math(\"{name}\", 2.0))"));

        let mut tensor_writer = CodeWriter::new();
        generate_expr(&codegen, &tensor_call, &mut tensor_writer).expect("tensor math emits");
        let tensor_out = tensor_writer.finish();
        assert!(
            tensor_out.contains(&format!("_faber_math(\"{name}\", __v)")),
            "tensor {name} emitted `{tensor_out}`"
        );
    }

    let mut helper_writer = CodeWriter::new();
    write_helpers(&mut helper_writer);
    let helper = helper_writer.finish();
    for name in ["exp2", "log2", "expm1", "log1p"] {
        assert!(
            helper.contains(&format!("math.{name}(x)")),
            "helper missing math.{name}"
        );
    }
    assert!(helper.contains("(\"ln\", \"log10\", \"log2\")"));
    assert!(helper.contains("name == \"log1p\" and x == -1.0"));
}

#[test]
fn f32_literals_single_ops_and_conversions_round_through_f32() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let program = empty_program();
    let codegen = PythonCodegen::new(&program, &types, &interner);

    let f32_lit = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Float(1.414_213_5)),
        ty: Some(f32_ty),
        span: span(),
    };
    let mut lit_writer = CodeWriter::new();
    generate_expr(&codegen, &f32_lit, &mut lit_writer).expect("f32 literal emits");
    assert_eq!(lit_writer.finish(), "1.4142135381698608");

    let f32_mul = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Binary(
            radix_hir::HirBinOp::Mul,
            Box::new(f32_lit.clone()),
            Box::new(f32_lit),
        ),
        ty: Some(f32_ty),
        span: span(),
    };
    let mut mul_writer = CodeWriter::new();
    generate_expr(&codegen, &f32_mul, &mut mul_writer).expect("f32 mul emits");
    assert_eq!(
        mul_writer.finish(),
        "_faber_f32((1.4142135381698608 * 1.4142135381698608))"
    );

    let f64_lit = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Literal(HirLiteral::Float(1.414_213_562_373_095_1)),
        ty: Some(f64_ty),
        span: span(),
    };
    let f64_to_f32 = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Conversion {
            source: Box::new(f64_lit),
            target: radix_hir::HirConversionTarget::Type(f32_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        ty: Some(f32_ty),
        span: span(),
    };
    let mut conv_writer = CodeWriter::new();
    generate_expr(&codegen, &f64_to_f32, &mut conv_writer).expect("f64->f32 conv emits");
    assert_eq!(
        conv_writer.finish(),
        "_faber_f32(float(1.4142135623730951))"
    );

    let mul_module = HirModule {
        entry: Some(radix_hir::HirBlock {
            discipline: Default::default(),
            statements: Vec::new(),
            expr: Some(Box::new(f32_mul)),
            breakable: None,
            span: span(),
            end: None,
        }),
        ..empty_program()
    };
    let mut mul_helpers = CodeWriter::new();
    crate::arith::write_int_helpers(
        &mut mul_helpers,
        crate::arith::module_helpers(&codegen, &mul_module),
    );
    assert!(mul_helpers.finish().contains("def _faber_f32(value):"));

    let conv_module = HirModule {
        entry: Some(radix_hir::HirBlock {
            discipline: Default::default(),
            statements: Vec::new(),
            expr: Some(Box::new(f64_to_f32)),
            breakable: None,
            span: span(),
            end: None,
        }),
        ..empty_program()
    };
    let mut conv_helpers = CodeWriter::new();
    crate::arith::write_int_helpers(
        &mut conv_helpers,
        crate::arith::module_helpers(&codegen, &conv_module),
    );
    assert!(conv_helpers.finish().contains("def _faber_f32(value):"));
}
