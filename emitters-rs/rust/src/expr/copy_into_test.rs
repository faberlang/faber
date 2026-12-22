//! Rust `⇇` copy-into lowering: the operator form dies through the trap seam.

use super::*;
use crate::module::RustCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirFunction, HirId, HirItem, HirItemKind, HirModule, HirParam,
    HirParamMode, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

fn span() -> Span {
    Span::new(0, 0)
}

fn path(def_id: u32, ty: radix_types::TypeId) -> HirExpression {
    HirExpression {
        id: HirId(def_id),
        ty: Some(ty),
        kind: HirExpressionKind::Path(DefId(def_id)),
        span: span(),
    }
}

/// `fn assign(mut tf32[2] dst, tf32[2] src) → void ⇥ string { dst ⇇ src }`.
///
/// The callee is failable, so a `?` or a handled-result label would route a
/// failed write into the `⇥` channel; the trap seam must be emitted instead.
fn copy_into_hir(interner: &mut Interner, types: &mut TypeTable) -> HirModule {
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dimension = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dimension]));
    let tensor = types.tensor_with_shape(element, shape);
    let error = types.primitive(Primitive::String);

    let assign = interner.intern("assign");
    let dst = interner.intern("dst");
    let src = interner.intern("src");

    let copy = HirExpression {
        id: HirId(10),
        ty: None,
        kind: HirExpressionKind::CopyInto {
            target: Box::new(path(11, tensor)),
            value: Box::new(path(12, tensor)),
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
                name: assign,
                type_params: Vec::new(),
                params: vec![
                    HirParam {
                        def_id: DefId(11),
                        name: dst,
                        ty: tensor,
                        mode: HirParamMode::Mut,
                        optional: false,
                        sponte: false,
                        default: None,
                        span: span(),
                    },
                    HirParam {
                        def_id: DefId(12),
                        name: src,
                        ty: tensor,
                        mode: HirParamMode::Owned,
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
fn copy_into_traps_instead_of_propagating_in_a_failable_function() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let hir = copy_into_hir(&mut interner, &mut types);
    let code = RustCodegen::new(&hir, &interner)
        .generate(&hir, &types, &interner)
        .expect("Rust copy-into emits in a failable function")
        .code;

    let call = code
        .find(".write_values(&(")
        .unwrap_or_else(|| panic!("copy-into must write through the carrier:\n{code}"));
    let before = &code[..call];
    let seam = before.rfind("faber::trap::ok_static(").unwrap_or_else(|| {
        panic!("the write must be wrapped in the trap seam, not a handled match:\n{code}")
    });
    assert!(
        !before[seam..].contains("match "),
        "the write must not open a handled-result match:\n{code}"
    );
    let after = &code[call..];
    let stmt_end = after.find(';').expect("write_values statement ends");
    let call_tail = &after[..stmt_end];
    assert!(
        call_tail.ends_with("))") && !call_tail.contains('?'),
        "a failable frame must not propagate the copy-into failure with `?`:\n{code}"
    );
    assert!(
        !after.contains(".map_err(|e| e.to_string())"),
        "the copy-into failure must not be rewrapped for the `⇥` channel:\n{code}"
    );
}
