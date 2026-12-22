//! `⇇` copy-into posture for the Go target: a typed target fills its own carrier (the tensor's `Impone` or Go's `copy`); a target without type information refuses by name.

use crate::GoCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::TypeTable;

fn span() -> Span {
    Span::new(0, 0)
}

fn path(id: u32, def: u32) -> HirExpression {
    HirExpression {
        id: HirId(id),
        ty: None,
        kind: HirExpressionKind::Path(DefId(def)),
        span: span(),
    }
}

/// One function whose body is the single statement `dest ⇇ src`.
fn copy_into_hir(interner: &mut Interner) -> HirModule {
    let caller = interner.intern("caller");
    let copy = HirExpression {
        id: HirId(10),
        ty: None,
        kind: HirExpressionKind::CopyInto {
            target: Box::new(path(11, 1)),
            value: Box::new(path(12, 2)),
        },
        span: span(),
    };
    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(2),
            def_id: DefId(3),
            kind: HirItemKind::Function(Box::new(HirFunction {
                cli_args: None,
                name: caller,
                type_params: Vec::new(),
                params: Vec::new(),
                ret_ty: None,
                err_ty: None,
                body: Some(HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(13),
                        kind: HirStatementKind::Expr(copy),
                        span: span(),
                    }],
                    None,
                    span(),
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
            span: span(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn copy_into_fails_closed_by_name() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let hir = copy_into_hir(&mut interner);
    let result = GoCodegen::new(&hir, &types, &interner).generate(&hir, &types, &interner);
    let err = match result {
        Err(err) => err,
        Ok(output) => panic!(
            "an untyped copy-into target must refuse, got:\n{}",
            output.code
        ),
    };
    assert!(
        err.args
            .iter()
            .any(|arg| { arg.name == "issue" && arg.value == "go_copy_into_target_type_missing" })
    );
    assert!(
        err.args
            .iter()
            .any(|arg| { arg.name == "construct" && arg.value == "copy_into" })
    );
}

/// `fn assign(mut tf32[2] dst, tf32[2] src) → void ⇥ string { dst ⇇ src }`.
fn failable_tensor_copy_hir(interner: &mut Interner, types: &mut TypeTable) -> HirModule {
    use radix_types::{IndexExpr, NumericWidth, Primitive};

    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dimension = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dimension]));
    let tensor = types.tensor_with_shape(element, shape);
    let error = types.primitive(Primitive::String);

    let caller = interner.intern("assign");
    let copy = HirExpression {
        id: HirId(10),
        ty: None,
        kind: HirExpressionKind::CopyInto {
            target: Box::new(HirExpression {
                id: HirId(11),
                ty: Some(tensor),
                kind: HirExpressionKind::Path(DefId(11)),
                span: span(),
            }),
            value: Box::new(HirExpression {
                id: HirId(12),
                ty: Some(tensor),
                kind: HirExpressionKind::Path(DefId(12)),
                span: span(),
            }),
        },
        span: span(),
    };
    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(2),
            def_id: DefId(3),
            kind: HirItemKind::Function(Box::new(HirFunction {
                cli_args: None,
                name: caller,
                type_params: Vec::new(),
                params: vec![
                    radix_hir::HirParam {
                        def_id: DefId(11),
                        name: interner.intern("dst"),
                        ty: tensor,
                        mode: radix_hir::HirParamMode::Mut,
                        optional: false,
                        sponte: false,
                        default: None,
                        span: span(),
                    },
                    radix_hir::HirParam {
                        def_id: DefId(12),
                        name: interner.intern("src"),
                        ty: tensor,
                        mode: radix_hir::HirParamMode::Owned,
                        optional: false,
                        sponte: false,
                        default: None,
                        span: span(),
                    },
                ],
                ret_ty: None,
                err_ty: Some(error),
                body: Some(HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(13),
                        kind: HirStatementKind::Expr(copy),
                        span: span(),
                    }],
                    None,
                    span(),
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
            span: span(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn copy_into_traps_in_a_failable_function() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let hir = failable_tensor_copy_hir(&mut interner, &mut types);
    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("Go copy-into emits in a failable function");
    assert!(
        output.code.contains(".Impone("),
        "copy-into must call the carrier's trap-on-mismatch fill:\n{}",
        output.code
    );
    assert!(
        !output.code.contains("ImponeChecked"),
        "the failable frame must not route the copy-into failure into the error channel:\n{}",
        output.code
    );
}
