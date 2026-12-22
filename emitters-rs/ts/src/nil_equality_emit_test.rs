use crate::expr::generate_expr;
use crate::module::TsCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBinOp, HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirLiteral,
    HirModule,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, Type, TypeId, TypeTable};

fn expr(kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(1),
        kind,
        ty: Some(ty),
        span: Span::new(0, 1),
    }
}

fn render(types: &TypeTable, value: &HirExpression) -> String {
    let program = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let codegen = TsCodegen::new(&program, types, &interner);
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, value, &mut writer).unwrap();
    writer.finish()
}

#[test]
fn nil_equality_probes_both_sides_and_operators() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let optional = types.intern(Type::Option(float));
    let unknown = types.primitive(Primitive::Unknown);
    let none = types.primitive(Primitive::None);
    let boolean = types.primitive(Primitive::Bool);
    for ty in [optional, unknown] {
        for (op, expected) in [
            (HirBinOp::Eq, " == null"),
            (HirBinOp::StrictEq, " == null"),
            (HirBinOp::NotEq, " != null"),
            (HirBinOp::StrictNotEq, " != null"),
        ] {
            for left in [false, true] {
                let value = expr(HirExpressionKind::Path(DefId(2)), ty);
                let nil = expr(HirExpressionKind::Literal(HirLiteral::Nil), none);
                let (lhs, rhs) = if left { (nil, value) } else { (value, nil) };
                let code = render(
                    &types,
                    &expr(
                        HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)),
                        boolean,
                    ),
                );
                assert!(code.contains(expected), "{code}");
            }
        }
    }
}

#[test]
fn nil_equality_nullable_conversion_normalizes() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let optional = types.intern(Type::Option(float));
    let unknown = types.primitive(Primitive::Unknown);
    let conversion = expr(
        HirExpressionKind::Conversion {
            source: Box::new(expr(HirExpressionKind::Path(DefId(2)), unknown)),
            target: HirConversionTarget::Type(optional),
            route: None,
            params: vec![],
            recovery: None,
            implicit: None,
        },
        optional,
    );
    let code = render(&types, &conversion);
    assert!(code.contains("v == null ? null : v"), "{code}");
    assert!(code.contains("as number | null"), "{code}");
}

#[test]
fn ordinary_comparison_remains_strict() {
    let types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let boolean = types.primitive(Primitive::Bool);
    let lhs = expr(HirExpressionKind::Path(DefId(2)), float);
    let rhs = expr(HirExpressionKind::Path(DefId(3)), float);
    let comparison = expr(
        HirExpressionKind::Binary(HirBinOp::StrictEq, Box::new(lhs), Box::new(rhs)),
        boolean,
    );
    let code = render(&types, &comparison);
    assert!(code.contains(" === "), "{code}");
}
