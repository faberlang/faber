//! Pins for failable `Type::Func` Rust spelling and call-through `?` (FF-1).

use super::*;
use crate::types::func_type_to_rust;
use radix_codegen_shared::Codegen;
use radix_hir::{
    HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem,
    HirItemKind, HirParam, HirParamMode, HirStatement, HirStatementKind, HirTypeAlias,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{FuncSig, ParamType, Primitive, SemanticParamMode, Type, TypeId, TypeTable};

/// `type Handler = (numerus) → numerus ⇥ textus` and
/// `functio apply(h: (numerus) → numerus ⇥ textus, x: numerus) → numerus ⇥ textus { redde h(x) }`.
fn failable_func_type_hir(interner: &mut Interner, types: &mut TypeTable) -> HirModule {
    let handler_name = interner.intern("Handler");
    let apply_name = interner.intern("apply");
    let h = interner.intern("h");
    let x = interner.intern("x");

    let handler_def = DefId(7001);
    let apply_def = DefId(7002);
    let h_def = DefId(7003);
    let x_def = DefId(7004);

    let span = Span::new(0, 0);
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let func_ty = types.intern(Type::Func(FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: number,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: number,
        err: Some(text),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));

    let path = |id, def_id, ty| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(def_id),
        ty: Some(ty),
        span,
    };

    let alias_item = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: handler_def,
        kind: HirItemKind::TypeAlias(HirTypeAlias {
            name: handler_name,
            type_params: Vec::new(),
            ty: func_ty,
        }),
        span,
    };

    let h_call = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Call(
            Box::new(path(3, h_def, func_ty)),
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: path(4, x_def, number),
                span,
            }],
            None,
        ),
        ty: Some(number),
        span,
    };

    let apply_fn = HirItem {
        annotations: Vec::new(),
        id: HirId(5),
        def_id: apply_def,
        kind: HirItemKind::Function(Box::new(HirFunction {
            cli_args: None,
            name: apply_name,
            type_params: Vec::new(),
            params: vec![
                HirParam {
                    def_id: h_def,
                    name: h,
                    ty: func_ty,
                    mode: HirParamMode::Owned,
                    optional: false,
                    sponte: false,
                    default: None,
                    span,
                },
                HirParam {
                    def_id: x_def,
                    name: x,
                    ty: number,
                    mode: HirParamMode::Owned,
                    optional: false,
                    sponte: false,
                    default: None,
                    span,
                },
            ],
            ret_ty: Some(number),
            err_ty: Some(text),
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(6),
                    kind: HirStatementKind::Return(Some(h_call)),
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
    };

    HirModule {
        items: vec![alias_item, apply_fn],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn failable_func_type_unsupported_err_rejects() {
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    // A list may carry an error, but its element must itself be supported.
    let unsupported_element = types.set(number);
    let bad_err = types.array(unsupported_element);
    let sig = FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: number,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: number,
        err: Some(bad_err),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let type_id = types.function(sig.clone());
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let err = func_type_to_rust(&codegen, type_id, &sig, &types)
        .expect_err("unsupported E must reject, not emit Fn(A) -> T");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "rust_failable_func_type_unsupported"),
        "unsupported E must carry a structured issue, got {err:?}"
    );
}

fn empty_hir() -> HirModule {
    HirModule {
        items: vec![],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

/// `(numerus) → numerus` async signature carrying `err`.
fn async_func_sig(types: &mut TypeTable, err: Option<TypeId>) -> FuncSig {
    let number = types.primitive(Primitive::Int);
    FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: number,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: number,
        err,
        is_async: true,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }
}

#[test]
fn async_func_type_with_unsupported_error_rejects() {
    let hir = empty_hir();
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let unsupported_element = types.set(number);
    let bad_err = types.array(unsupported_element);
    let sig = async_func_sig(&mut types, Some(bad_err));
    let type_id = types.function(sig.clone());
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let err = func_type_to_rust(&codegen, type_id, &sig, &types)
        .expect_err("unsupported E on an async signature must reject");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "rust_failable_func_type_unsupported"),
        "unsupported E must carry a structured issue, got {err:?}"
    );
}

#[test]
fn async_func_type_with_list_error_preserves_payload() {
    let hir = empty_hir();
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let errors = types.array(number);
    let sig = async_func_sig(&mut types, Some(errors));
    let type_id = types.function(sig.clone());
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    assert_eq!(
        func_type_to_rust(&codegen, type_id, &sig, &types).expect("list error must emit"),
        "impl Future<Output = Result<i64, Vec<i64>>>"
    );
}

// ── SCR-06: planned borrow boundaries refuse failable signatures too ────────

#[test]
fn planned_returned_borrow_boundary_refuses_result_signature() {
    use crate::representation_plan::{
        FunctionRepresentationPlan, ItemVisibility, RustRepresentationPlan, SignatureLifetimePlan,
    };
    use radix_types::ReturnedBorrowProvenance;

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let hir = failable_func_type_hir(&mut interner, &mut types);
    let mut plan = RustRepresentationPlan::default();
    plan.functions.insert(
        DefId(7002),
        FunctionRepresentationPlan {
            visibility: ItemVisibility::ModulePrivate,
            signature_lifetimes: SignatureLifetimePlan {
                returned_borrow: Ok(ReturnedBorrowProvenance::Parameter(DefId(7003))),
                required_relationships: Ok(Vec::new()),
            },
            parameter_forms: Vec::new(),
            parameter_access_reason: None,
        },
    );
    let mut codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    codegen.set_representation_plan(plan);
    let err = codegen
        .generate(&hir, &types, &interner)
        .expect_err("a borrow-returning failable boundary must fail closed");
    assert!(
        err.args.iter().any(|arg| arg.name == "issue"
            && arg.value == "rust_planned_borrow_boundary_unsupported_not_yet"),
        "expected structured rust_planned_borrow_boundary_unsupported issue, got: {err:?}"
    );
}
