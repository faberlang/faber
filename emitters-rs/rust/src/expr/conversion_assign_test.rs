use super::*;
use crate::expr::ExprEmitPolicy;
use radix_codegen_shared::CodeWriter;
use radix_hir::{DefId, HirId, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::NumericWidth;

#[test]
fn conversion_assignment_preserves_radix_hint() {
    let mut interner = Interner::new();
    let hex = interner.intern("hex");
    let mut types = TypeTable::new();
    let text_ty = types.primitive(Primitive::String);
    let int_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64));
    let place = |id, ty| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(DefId(id)),
        ty: Some(ty),
        span: Span::default(),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(false, false, false),
    );
    generate_conversion_assign_expr_with_emitter(
        &mut emitter,
        Some(int_ty),
        &place(1, int_ty),
        &place(2, text_ty),
        None,
        &[hex],
    )
    .unwrap();
    let code = writer.finish();
    assert!(code.contains("u64::from_str_radix("), "{code}");
    assert!(code.contains(", 16)"), "{code}");
}
