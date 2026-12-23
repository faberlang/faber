use super::*;
use crate::{expr::ExprEmitPolicy, module::RustCodegen};
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirBinOp, HirId, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{NumericWidth, TypeTable};

fn emit_receiver(width: NumericWidth, arithmetic: bool) -> String {
    let mut types = TypeTable::new();
    let ty = types.intern(Type::SizedNumeric(Primitive::Float, width));
    let literal = |id, value| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Float(value)),
        ty: Some(ty),
        span: Span::new(0, 0),
    };
    let receiver = if arithmetic {
        HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Binary(
                HirBinOp::Sub,
                Box::new(literal(1, 2.0)),
                Box::new(literal(2, 1.0)),
            ),
            ty: Some(ty),
            span: Span::new(0, 0),
        }
    } else {
        literal(1, 2.0)
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(false, false, false),
    );
    write_float_method_receiver(&mut emitter, &receiver, types.get(ty)).unwrap();
    writer.finish()
}

#[test]
fn float_method_receivers_keep_their_width() {
    for (width, spelling) in [(NumericWidth::F32, "f32"), (NumericWidth::F64, "f64")] {
        let literal = emit_receiver(width, false);
        assert!(literal.contains(&format!("as {spelling}")), "{literal}");
        let arithmetic = emit_receiver(width, true);
        assert!(
            arithmetic.contains(&format!(": {spelling} = ")),
            "{arithmetic}"
        );
        assert!(arithmetic.contains(" - "), "{arithmetic}");
    }
}
