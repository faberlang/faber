//! Emit tests for the `¶` format operator: every subject calls one `rt.Format*`
//! renderer of the runtime package with a `rt.FormatSpec` literal; the
//! renderers themselves are pinned by `faber/runtime/go/format_test.go`.

use super::*;
use radix_hir::{
    DefId, HirBlock, HirExpressionKind, HirId, HirLocal, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::TypeId;

fn span() -> Span {
    Span::new(0, 1)
}

fn codegen<'a>(
    types: &'a radix_types::TypeTable,
    interner: &'a mut Interner,
    name: &str,
    ty: TypeId,
) -> GoCodegen<'a> {
    let local = HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(1),
            name: interner.intern(name),
            ty: Some(ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![local], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    GoCodegen::new(hir, types, interner)
}

fn emit_format(
    primitive: Primitive,
    spec: &str,
) -> (String, Vec<radix_codegen_shared::runtime_api::Namespace>) {
    let mut interner = Interner::new();
    let spec = interner.intern(spec);
    let types = radix_types::TypeTable::new();
    let ty = types.primitive(primitive);
    let text = types.primitive(Primitive::String);
    let cg = codegen(&types, &mut interner, "v", ty);
    let value = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(ty),
        span: span(),
    };
    let format = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Format {
            value: Box::new(value),
            spec,
        },
        ty: Some(text),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    generate_expr(&cg, &format, &mut writer).expect("format emits");
    (writer.finish(), cg.runtime_refs.used())
}

#[test]
fn no_per_file_format_helper_text_is_emitted() {
    let (code, _) = emit_format(Primitive::Int, "x");
    assert!(!code.contains("faberFmt"), "{code}");
    assert!(code.contains("Kind: 'x'"), "{code}");
}
