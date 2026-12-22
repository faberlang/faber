use super::*;
use radix_hir::{DefId, HirBlock, HirId, HirLocal, HirModule, HirStatement, HirStatementKind};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, Primitive};

fn emit_shrink(bounded: bool, method: &str) -> String {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let elem = types.primitive(Primitive::Int);
    let ty = if bounded {
        let capacity = types.intern_index(IndexExpr::Literal(4));
        types.bounded_array(elem, capacity)
    } else {
        types.array(elem)
    };
    let name = interner.intern("items");
    let def = DefId(1);
    let span = Span::new(0, 1);
    let local = HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Local(HirLocal {
            def_id: def,
            name,
            ty: Some(ty),
            init: None,
            mutable: true,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span,
    };
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![local], None, span)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    let method_symbol = interner.intern(method);
    let option = types.intern(Type::Option(elem));
    let codegen = GoCodegen::new(hir, &types, &interner);
    let receiver = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(def),
        ty: Some(ty),
        span,
    };
    let call = MethodCall {
        method: method_symbol,
        type_args: &[],
        args: &[],
        result_ty: Some(option),
    };
    let mut writer = CodeWriter::new();
    assert!(try_generate_translated_method_call(&codegen, &receiver, &call, &mut writer).unwrap());
    writer.finish()
}

#[test]
fn bounded_list_detrahe_zeroes_removed_tail_but_unbounded_does_not() {
    let bounded = emit_shrink(true, "detrahe");
    assert!(bounded.contains("l_items[i0] = 0;"), "{bounded}");
    let unbounded = emit_shrink(false, "detrahe");
    assert!(!unbounded.contains(" = 0;"), "{unbounded}");
}

#[test]
fn bounded_list_decapita_zeroes_vacated_tail_but_unbounded_does_not() {
    let bounded = emit_shrink(true, "decapita");
    assert!(
        bounded.contains("l_items[len(l_items)-1] = 0;"),
        "{bounded}"
    );
    let unbounded = emit_shrink(false, "decapita");
    assert!(!unbounded.contains(" = 0;"), "{unbounded}");
}
