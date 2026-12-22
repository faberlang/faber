//! Target-native list transfer on the Go backend: `↦ list<T>` from a
//! target-rooted or `ignotum` value is a reflect walk that applies the
//! element's scalar door, and an element family with no door fails closed by
//! issue identity.

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirImport,
    HirImportItem, HirItem, HirItemKind, HirLiteral, HirLocal, HirModule, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{NumericWidth, Primitive, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: Option<radix_types::TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: span(),
    }
}

/// `import go "path" let name` with one namespace binding.
fn target_import(path: &str, name: &str, binding: DefId, interner: &mut Interner) -> HirItem {
    let target = interner.intern("go");
    let path = interner.intern(path);
    let name = interner.intern(name);
    HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(1),
        kind: HirItemKind::Import(HirImport {
            path,
            visibility: radix_syntax::Visibility::Private,
            items: vec![HirImportItem {
                def_id: binding,
                name,
                alias: None,
            }],
            selective: false,
            target: Some(target),
        }),
        span: span(),
    }
}

/// A rooted method call `m.Method(arg)` typed `ignotum`, as the checker types
/// a target-native call.
fn target_method(
    binding: DefId,
    method: &str,
    arg: HirExpression,
    ignotum: radix_types::TypeId,
    interner: &mut Interner,
    id: u32,
) -> HirExpression {
    expr(
        id,
        HirExpressionKind::MethodCall(
            Box::new(expr(
                id - 1,
                HirExpressionKind::Path(binding),
                Some(ignotum),
            )),
            interner.intern(method),
            Vec::new(),
            vec![radix_hir::HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: arg,
                span: span(),
            }],
            None,
        ),
        Some(ignotum),
    )
}

/// `let name: ty ← source ↦ ty` (the authored transfer).
fn transfer_store(
    interner: &mut Interner,
    name: &str,
    def_id: DefId,
    ty: radix_types::TypeId,
    source: HirExpression,
    stmt_id: u32,
) -> HirStatement {
    let name = interner.intern(name);
    HirStatement {
        id: HirId(stmt_id),
        kind: HirStatementKind::Local(HirLocal {
            def_id,
            name,
            ty: Some(ty),
            init: Some(expr(
                stmt_id + 400,
                HirExpressionKind::Conversion {
                    route: None,
                    source: Box::new(source),
                    target: HirConversionTarget::Type(ty),
                    params: Vec::new(),
                    recovery: None,
                    implicit: None,
                },
                Some(ty),
            )),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    }
}

fn issue_of(err: &CodegenError) -> String {
    err.args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.clone())
        .unwrap_or_default()
}

/// A target-rooted `↦ list<string>` is the reflect door loop: `faberDoorList`
/// walks the runtime value by Len/Index and each element lands through
/// `faberDoorString`; the result is the ordinary Go list carrier.
#[test]
fn rooted_list_transfer_emits_the_reflect_door_loop() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let ignotum = types.primitive(Primitive::Unknown);
    let textus = types.primitive(Primitive::String);
    let list_text = types.array(textus);
    let binding = DefId(2);
    let import = target_import("strings", "s", binding, &mut interner);
    let arg = expr(
        39,
        HirExpressionKind::Literal(HirLiteral::String(interner.intern("a b"))),
        Some(textus),
    );
    let fields = target_method(binding, "Fields", arg, ignotum, &mut interner, 41);
    let words = transfer_store(&mut interner, "words", DefId(10), list_text, fields, 50);
    let hir = HirModule {
        items: vec![import],
        entry: Some(HirBlock::simple(vec![words], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("the go target transfers a rooted list")
        .code;
    assert!(
        code.contains("faberDoorList(s.Fields("),
        "the list door takes the verbatim rooted call: {code}"
    );
    assert!(
        code.contains("func(value any) string { return faberDoorString(value) })"),
        "each element lands through the text door: {code}"
    );
    assert!(
        code.contains("func faberDoorList[T any](value any, elem func(any) T) []T {"),
        "the reflect list door is emitted once through GoNeeds: {code}"
    );
    assert!(
        code.contains("for i := 0; i < rv.Len(); i++ {")
            && code.contains("out[i] = elem(rv.Index(i).Interface())"),
        "the loop walks Len and Index: {code}"
    );
    assert!(
        code.contains("\"reflect\""),
        "the list door needs reflect: {code}"
    );
}

/// The neighbour: an `ignotum` local (not rooted at an import) takes the same
/// door list, with the integer element shaped by the i64 door.
#[test]
fn ignotum_list_transfer_takes_the_door_list() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let ignotum = types.primitive(Primitive::Unknown);
    let numerus = types.primitive(Primitive::Int);
    let list_int = types.array(numerus);
    let local = interner.intern("v");
    let declare = HirStatement {
        id: HirId(90),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(20),
            name: local,
            ty: Some(ignotum),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let read = expr(92, HirExpressionKind::Path(DefId(20)), Some(ignotum));
    let counts = transfer_store(&mut interner, "counts", DefId(21), list_int, read, 93);
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![declare, counts], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("the go target transfers an ignotum list")
        .code;
    assert!(
        code.contains("faberDoorList(l_v, func(value any) int { return faberDoorInt(value) })"),
        "the integer element takes the i64 door at its carrier: {code}"
    );
}

/// An element family with no scalar door — a sized integer here — fails closed
/// by name instead of storing an untyped element.
#[test]
fn element_without_a_door_is_refused_by_name() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let ignotum = types.primitive(Primitive::Unknown);
    let bytes_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let list_bytes = types.array(bytes_ty);
    let binding = DefId(2);
    let import = target_import("strings", "s", binding, &mut interner);
    let arg = expr(
        39,
        HirExpressionKind::Literal(HirLiteral::String(interner.intern("a b"))),
        Some(types.primitive(Primitive::String)),
    );
    let fields = target_method(binding, "Fields", arg, ignotum, &mut interner, 41);
    let raw = transfer_store(&mut interner, "raw", DefId(10), list_bytes, fields, 50);
    let hir = HirModule {
        items: vec![import],
        entry: Some(HirBlock::simple(vec![raw], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let err = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect_err("a sized integer element has no door");
    assert_eq!(
        issue_of(&err),
        "go_target_list_element_door_unsupported_not_yet"
    );
}
