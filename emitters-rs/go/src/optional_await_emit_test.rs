//! Go emission for an await binding whose initializer is a promise.

use crate::GoCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirLocal, HirLocalSize, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

/// Emit `main { let <destination> value ↢ fetch() }`, where `fetch` is an
/// async function returning `awaited`.
fn emit_await_binding(awaited: TypeId, destination: TypeId, types: &mut TypeTable) -> String {
    let mut interner = Interner::new();
    let fetch_name = interner.intern("fetch");
    let value_name = interner.intern("value");
    let fetch_def = DefId(10);
    let value_def = DefId(20);

    let fetch = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: fetch_def,
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: fetch_name,
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: Some(awaited),
            err_ty: None,
            body: Some(HirBlock::simple(Vec::new(), None, span())),
            posture: CallablePosture::SyncFinite,
            is_async: true,
            is_generator: false,
            is_kernel: false,
            is_arena: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        })),
        span: span(),
    };
    let call = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Path(fetch_def),
                ty: None,
                span: span(),
            }),
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: Some(types.intern(Type::Promise(awaited))),
        span: span(),
    };
    let local = HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Local(HirLocal {
            def_id: value_def,
            name: value_name,
            ty: Some(destination),
            init: Some(call),
            mutable: false,
            is_await: true,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: span(),
    };
    let hir = HirModule {
        items: vec![fetch],
        entry: Some(HirBlock::simple(vec![local], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: true,
    };
    GoCodegen::new(&hir, types, &interner)
        .generate(&hir, types, &interner)
        .expect("await binding emits")
        .code
}

#[test]
fn awaited_optional_policy_store_keeps_one_pointer_carrier() {
    let mut types = TypeTable::new();
    let saturating = types.intern(Type::SaturatingWord(NumericWidth::U8));
    let awaited = types.intern(Type::Option(saturating));
    let plain = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let destination = types.intern(Type::Option(plain));

    let code = emit_await_binding(awaited, destination, &mut types);

    assert!(code.contains("l_value := fetch()"), "{code}");
    assert!(!code.contains("return &v"), "{code}");
}

#[test]
fn awaited_plain_integer_into_optional_slot_still_wraps_once() {
    let mut types = TypeTable::new();
    let awaited = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let destination = types.intern(Type::Option(awaited));

    let code = emit_await_binding(awaited, destination, &mut types);

    assert!(
        code.contains("l_value := func() *uint8 { var v uint8 = fetch(); return &v }()"),
        "{code}"
    );
}
