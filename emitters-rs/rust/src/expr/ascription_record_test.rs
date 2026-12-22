//! Labelled-record copy-with-changes emission on the Rust target.

use super::*;
use crate::RustCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirBlock, HirFunction, HirItem, HirItemKind, HirLocal, HirModule, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::CallablePosture;

const CTX: DefId = DefId(17);

fn fixture() -> (
    TypeTable,
    Interner,
    TypeId,
    Symbol,
    Symbol,
    Symbol,
    HirModule,
) {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let ctx = interner.intern("ctx");
    let fun = interner.intern("copia");
    let a = interner.intern("a");
    let xs = interner.intern("xs");
    let b = interner.intern("b");
    let int_ty = types.primitive(Primitive::Int);
    let list_ty = types.array(int_ty);
    let record_ty = types.record([(a, int_ty), (b, int_ty), (xs, list_ty)]);
    let span = Span::default();
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(30),
            def_id: DefId(7),
            kind: HirItemKind::Function(Box::new(HirFunction {
                cli_args: None,
                name: fun,
                type_params: Vec::new(),
                params: Vec::new(),
                ret_ty: None,
                err_ty: None,
                body: Some(HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(31),
                        kind: HirStatementKind::Local(HirLocal {
                            def_id: CTX,
                            name: ctx,
                            ty: Some(record_ty),
                            init: None,
                            mutable: false,
                            is_await: false,
                            runtime_provided: false,
                            await_store: None,
                            size: radix_hir::HirLocalSize::None,
                        }),
                        span,
                    }],
                    None,
                    span,
                )),
                posture: CallablePosture::SyncFinite,
                is_async: false,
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
            span,
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    (types, interner, record_ty, a, b, xs, hir)
}

#[test]
fn record_copy_with_changes_inherits_omitted_labels_from_the_source() {
    let (types, interner, record_ty, a, _b, _xs, hir) = fixture();
    let int_ty = types.primitive(Primitive::Int);
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    codegen.prepare_record_type_names(&hir, &types);
    let span = Span::default();
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(CTX),
        ty: Some(record_ty),
        span,
    };
    let override_value = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Int(9)),
        ty: Some(int_ty),
        span,
    };
    let entries = vec![
        HirObjectField {
            key: HirObjectKey::Ident(a),
            value: Some(override_value),
        },
        HirObjectField {
            key: HirObjectKey::Spread(source.clone()),
            value: None,
        },
    ];
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        super::super::ExprEmitPolicy::new(false, false, false),
    );
    generate_ascription_expr(&mut emitter, HirId(3), &source, record_ty, Some(&entries))
        .expect("record copy-with-changes emits on Rust");
    let code = writer.finish();
    assert!(code.contains("a: 9"), "names the override: {code}");
    assert!(
        code.contains(".b"),
        "inherits the omitted scalar label: {code}"
    );
    assert!(!code.contains(".b.clone()"), "scalars stay moves: {code}");
    assert!(
        code.contains(".xs.clone()"),
        "inherits the omitted collection label by value: {code}"
    );
}
