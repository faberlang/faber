use crate::expr::generate_expr;
use crate::module::TsCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

fn expr(kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(1),
        kind,
        ty: Some(ty),
        span: Span::new(0, 1),
    }
}

#[test]
fn conversion_assignment_preserves_radix() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let int = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let mut interner = Interner::new();
    let program = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    for (hint, input, digits, prefix) in [
        ("hex", "ff", "0-9a-fA-F", "0x"),
        ("bin", "101", "01", "0b"),
        ("oct", "17", "0-7", "0o"),
    ] {
        let param = interner.intern(hint);
        let value = interner.intern(input);
        let assignment = expr(
            HirExpressionKind::ConversionAssign {
                target: Box::new(expr(HirExpressionKind::Path(DefId(2)), int)),
                source: Box::new(expr(
                    HirExpressionKind::Literal(HirLiteral::String(value)),
                    text,
                )),
                recovery: None,
                params: vec![param],
            },
            int,
        );
        let codegen = TsCodegen::new(&program, &types, &interner);
        let mut writer = CodeWriter::new();
        generate_expr(&codegen, &assignment, &mut writer).unwrap();
        let code = writer.finish();
        assert!(code.contains(&format!("[{digits}]+")), "{hint}: {code}");
        assert!(
            code.contains(&format!("BigInt(\"{prefix}\" + __m[2])")),
            "{hint}: {code}"
        );
    }
}
