//! Focused proof that Rust consumes the shared radix-hir failable derivation
//! (F-034 law, derived once in `radix_hir::failable`).

use super::*;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirMethod, HirModule, HirReceiver, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{Type, TypeTable};

#[test]
fn new_derives_failable_defs_through_the_shared_home() {
    let mut interner = Interner::new();
    let span = Span::new(0, 0);
    let mut types = TypeTable::new();

    let struct_def = DefId(10);
    let method_def = DefId(11);
    let caller_def = DefId(12);
    let struct_ty = types.intern(Type::Struct(struct_def));

    let throw = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Throw(Box::new(HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Literal(radix_hir::HirLiteral::String(interner.intern("no"))),
            ty: None,
            span,
        })),
        ty: None,
        span,
    };
    let method = HirMethod {
        def_id: method_def,
        func: HirFunction {
            name: interner.intern("salte"),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: None,
            err_ty: None,
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(4),
                    kind: HirStatementKind::Expr(throw),
                    span,
                }],
                None,
                span,
            )),
            is_generator: false,
            is_kernel: false,
            is_arena: false,
            posture: CallablePosture::SyncFinite,
            is_async: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        },
        annotations: Vec::new(),
        receiver: HirReceiver::None,
        span,
    };
    let call = HirExpression {
        id: HirId(21),
        kind: HirExpressionKind::MethodCall(
            Box::new(HirExpression {
                id: HirId(20),
                kind: HirExpressionKind::Path(DefId(99)),
                ty: Some(struct_ty),
                span,
            }),
            interner.intern("salte"),
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: None,
        span,
    };
    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(30),
                def_id: struct_def,
                kind: HirItemKind::Struct(radix_hir::HirStruct {
                    name: interner.intern("Ponto"),
                    type_params: Vec::new(),
                    fields: Vec::new(),
                    methods: vec![method],
                    implements: Vec::new(),
                }),
                span,
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(31),
                def_id: caller_def,
                kind: HirItemKind::Function(Box::new(HirFunction {
                    name: interner.intern("caller"),
                    type_params: Vec::new(),
                    params: Vec::new(),
                    cli_args: None,
                    ret_ty: None,
                    err_ty: None,
                    body: Some(HirBlock::simple(
                        vec![HirStatement {
                            id: HirId(22),
                            kind: HirStatementKind::Expr(call),
                            span,
                        }],
                        None,
                        span,
                    )),
                    is_generator: false,
                    is_kernel: false,
                    is_arena: false,
                    posture: CallablePosture::SyncFinite,
                    is_async: false,
                    test: None,
                    field_walk_template: false,
                    field_walk_instance: false,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                })),
                span,
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    assert!(
        codegen.failable_defs.contains(&method_def),
        "the throwing method is failable"
    );
    assert!(
        codegen.failable_defs.contains(&caller_def),
        "F-034: method-call propagation reaches the caller through the shared derivation"
    );
}
