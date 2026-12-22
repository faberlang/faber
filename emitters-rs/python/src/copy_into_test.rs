//! `⇇` copy-into lowering through the Python tensor carrier.

use crate::PythonCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirLiteral, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::TypeTable;

fn span() -> Span {
    Span::new(0, 0)
}

fn copy_into_hir(interner: &mut Interner) -> HirModule {
    let caller = interner.intern("caller");
    let alpha = interner.intern("alpha");

    let transfer = HirExpression {
        id: HirId(10),
        ty: None,
        kind: HirExpressionKind::CopyInto {
            target: Box::new(HirExpression {
                id: HirId(11),
                ty: None,
                kind: HirExpressionKind::Path(DefId(2)),
                span: span(),
            }),
            value: Box::new(HirExpression {
                id: HirId(12),
                ty: None,
                kind: HirExpressionKind::Literal(HirLiteral::String(alpha)),
                span: span(),
            }),
        },
        span: span(),
    };

    let function = HirFunction {
        cli_args: None,
        name: caller,
        type_params: Vec::new(),
        params: Vec::new(),
        ret_ty: None,
        err_ty: None,
        body: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(13),
                kind: HirStatementKind::Expr(transfer),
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
    };

    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(2),
            def_id: DefId(2),
            kind: HirItemKind::Function(Box::new(function)),
            span: span(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn copy_into_emits_the_carrier_write_values_call() {
    // The transfer writes the target's existing storage instead of rebinding
    // the name, so every alias of that storage sees the copied lanes.
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let hir = copy_into_hir(&mut interner);
    let result = PythonCodegen::new(&hir, &types, &interner).generate(&hir, &types, &interner);
    let output = match result {
        Ok(output) => output,
        Err(err) => panic!("copy-into must emit on Python, got: {err:?}"),
    };
    assert!(
        output.code.contains(".writeValues("),
        "copy-into must write through the tensor carrier:\n{}",
        output.code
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

    let assign = interner.intern("assign");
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
                name: assign,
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
    let output = PythonCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("Python copy-into emits in a failable function");
    let code = output.code;

    assert!(
        code.contains(r#"raise FaberTrap(self._error("copy_into")"#),
        "the runtime write must raise the trap, not return the error:\n{code}"
    );
    assert!(
        code.contains("tensor copy into shape mismatch"),
        "the trap text must be the contract constant:\n{code}"
    );
    let call = code
        .find(".writeValues(")
        .unwrap_or_else(|| panic!("copy-into must write through the carrier:\n{code}"));
    let before = &code[..call];
    assert!(
        !before[before.len().saturating_sub(200)..].contains("except FaberError"),
        "the failable frame must not catch the copy-into failure as a Faber error:\n{code}"
    );
}
