//! Swift `⇇` lowering evaluates both tensor operands once and writes into the
//! target carrier without replacing its shared storage.

use crate::SwiftCodegen;
use crate::expr::generate_slot_expr;
use radix_codegen_shared::CodeWriter;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind, HirModule,
    HirParam, HirParamMode,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

fn path(def_id: u32, ty: radix_types::TypeId) -> HirExpression {
    HirExpression {
        id: HirId(def_id),
        ty: Some(ty),
        kind: HirExpressionKind::Path(DefId(def_id)),
        span: Span::new(0, 0),
    }
}

#[test]
fn tensor_copy_into_marks_a_throwing_operand_iife_and_invocation_as_throwing() {
    let mut types = TypeTable::new();
    let element = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let dimension = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dimension]));
    let tensor = types.tensor_with_shape(element, shape);
    let error = types.primitive(Primitive::String);
    let mut interner = Interner::new();
    let producer_name = interner.intern("produce");
    let caller_name = interner.intern("caller");
    let target_name = interner.intern("target");
    let producer = HirFunction {
        cli_args: None,
        name: producer_name,
        type_params: Vec::new(),
        params: Vec::new(),
        ret_ty: Some(tensor),
        err_ty: Some(error),
        body: None,
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    };
    let caller = HirFunction {
        cli_args: None,
        name: caller_name,
        type_params: Vec::new(),
        params: vec![HirParam {
            def_id: DefId(1),
            name: target_name,
            ty: tensor,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: Span::new(0, 0),
        }],
        ret_ty: None,
        err_ty: None,
        body: None,
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    };
    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(10),
                def_id: DefId(10),
                kind: HirItemKind::Function(Box::new(producer)),
                span: Span::new(0, 0),
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(4),
                def_id: DefId(4),
                kind: HirItemKind::Function(Box::new(caller)),
                span: Span::new(0, 0),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let target = path(1, tensor);
    let source = HirExpression {
        id: HirId(11),
        ty: Some(tensor),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(12),
                ty: None,
                kind: HirExpressionKind::Path(DefId(10)),
                span: Span::new(0, 0),
            }),
            Vec::new(),
            Vec::new(),
            None,
        ),
        span: Span::new(0, 0),
    };
    let expr = HirExpression {
        id: HirId(3),
        ty: None,
        kind: HirExpressionKind::CopyInto {
            target: Box::new(target),
            value: Box::new(source),
        },
        span: Span::new(0, 0),
    };

    for in_handler in [true, false] {
        let codegen = SwiftCodegen::new(&hir, &types, &interner);
        let mut writer = CodeWriter::new();
        if in_handler {
            codegen
                .within_handler(|| generate_slot_expr(&codegen, &expr, &mut writer))
                .expect("caught copy-into emits");
        } else {
            codegen.replace_in_failable_fn(true);
            generate_slot_expr(&codegen, &expr, &mut writer)
                .expect("failable-function copy-into emits");
        }
        let output = writer.finish();
        assert!(
            output.contains("try ({ () throws -> Void in"),
            "throwing copy-into IIFE and invocation need try in both contexts: {output}"
        );
        assert!(
            output.contains("let _fabsource = try produce()"),
            "{output}"
        );
        assert!(output.ends_with("})()"), "{output}");
    }
}

#[test]
fn copy_into_refuses_non_tensor_values_by_name() {
    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let target = path(1, text);
    let source = path(2, text);
    let expr = HirExpression {
        id: HirId(3),
        ty: None,
        kind: HirExpressionKind::CopyInto {
            target: Box::new(target),
            value: Box::new(source),
        },
        span: Span::new(0, 0),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let mut writer = CodeWriter::new();

    let error = generate_slot_expr(&codegen, &expr, &mut writer)
        .expect_err("copy-into only applies to tensor storage");
    assert_eq!(
        error
            .args
            .iter()
            .find(|arg| arg.name == "issue")
            .map(|arg| arg.value.as_str()),
        Some("swift_type_unsupported_not_yet"),
        "{error:?}"
    );
    assert_eq!(
        error
            .args
            .iter()
            .find(|arg| arg.name == "kind")
            .map(|arg| arg.value.as_str()),
        Some("Tensor"),
        "{error:?}"
    );
}

/// `fn assign(mut tf32[2] dst, tf32[2] src) → void ⇥ string { dst ⇇ src }`.
fn failable_copy_hir(interner: &mut Interner, types: &mut TypeTable) -> HirModule {
    let element = types.intern(radix_types::Type::SizedNumeric(
        Primitive::Float,
        NumericWidth::F32,
    ));
    let dimension = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dimension]));
    let tensor = types.tensor_with_shape(element, shape);
    let error = types.primitive(Primitive::String);

    let assign = interner.intern("assign");
    let copy = HirExpression {
        id: HirId(10),
        ty: None,
        kind: HirExpressionKind::CopyInto {
            target: Box::new(path(11, tensor)),
            value: Box::new(path(12, tensor)),
        },
        span: Span::new(0, 0),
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
                        name: interner.intern("dst"),
                        ty: tensor,
                        mode: HirParamMode::Mut,
                        optional: false,
                        sponte: false,
                        default: None,
                        span: Span::new(0, 0),
                    },
                    HirParam {
                        def_id: DefId(12),
                        name: interner.intern("src"),
                        ty: tensor,
                        mode: HirParamMode::Owned,
                        optional: false,
                        sponte: false,
                        default: None,
                        span: Span::new(0, 0),
                    },
                ],
                ret_ty: None,
                err_ty: Some(error),
                body: Some(radix_hir::HirBlock::simple(
                    vec![radix_hir::HirStatement {
                        id: HirId(13),
                        kind: radix_hir::HirStatementKind::Expr(copy),
                        span: Span::new(0, 0),
                    }],
                    None,
                    Span::new(0, 0),
                )),
                posture: CallablePosture::SyncFinite,
                is_async: false,
                is_generator: false,
                is_kernel: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
            })),
            span: Span::new(0, 0),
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
    let hir = failable_copy_hir(&mut interner, &mut types);
    let code = SwiftCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("Swift copy-into emits in a failable function")
        .code;
    assert!(
        code.contains("faberFail(_faberror, 70)"),
        "the write must die through the trap helper:\n{code}"
    );
    assert!(
        code.contains("func faberFail("),
        "a failable caller must still ship the trap helper:\n{code}"
    );
}
