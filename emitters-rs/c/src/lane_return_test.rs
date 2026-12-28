use crate::CCodegen;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind as E, HirFilum, HirFilumMode, HirForMode,
    HirId, HirLiteral, HirModule, HirStatement, HirStatementKind as S,
};
use radix_types::{Primitive, Type, TypeId, TypeTable};

fn expr(kind: E, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(1),
        kind,
        ty,
        span: Default::default(),
    }
}
fn stmt(kind: S) -> HirStatement {
    HirStatement {
        id: HirId(2),
        kind,
        span: Default::default(),
    }
}
fn block(statements: Vec<HirStatement>) -> HirBlock {
    HirBlock::simple(statements, None, Default::default())
}

#[test]
fn nested_loop_return_exits_only_the_lane() {
    let mut names = radix_lexer::Interner::new();
    let lane = names.intern("lane_value");
    let inner = names.intern("inner_value");
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let array = types.intern(Type::Array(int));
    let list = || {
        expr(
            E::Array(vec![radix_hir::HirArrayElement::Expr(expr(
                E::Literal(HirLiteral::Int(1)),
                Some(int),
            ))]),
            Some(array),
        )
    };
    let walk = |binding, binding_name, filum, body| {
        expr(
            E::For {
                mode: HirForMode::From,
                coordinates: vec![],
                filum,
                binding,
                binding_name,
                binding_ty: Some(int),
                iter: Box::new(list()),
                guard_prelude_len: 0,
                guard: None,
                filter: None,
                body,
                mutable: false,
            },
            None,
        )
    };
    let nested = walk(
        DefId(102),
        inner,
        None,
        block(vec![stmt(S::ReturnThread(None))]),
    );
    let lane_body = block(vec![stmt(S::Expr(nested)), stmt(S::ReturnThread(None))]);
    let outer = walk(
        DefId(101),
        lane,
        Some(HirFilum {
            mode: HirFilumMode::Lane,
            domain: 0,
        }),
        lane_body,
    );
    let module = HirModule {
        items: vec![],
        entry: Some(block(vec![stmt(S::Expr(outer))])),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = CCodegen::new(&module, &names)
        .generate_package_unit(&module, &types, true)
        .unwrap()
        .code;
    assert_eq!(code.matches("goto faber_lane_exit_0;").count(), 2, "{code}");
    assert_eq!(code.matches("faber_lane_exit_0: ;").count(), 1, "{code}");
    let jump = code.find("goto faber_lane_exit_0;").unwrap();
    let label = code.find("faber_lane_exit_0: ;").unwrap();
    assert!(
        code[jump..label].contains('}'),
        "nested loop must close before lane exit: {code}"
    );
}

#[test]
fn kernel_nested_loop_returns_continue_the_chunk() {
    use radix_hir::{
        HirFunction, HirItem, HirItemKind, HirParam, HirParamMode, HirRangeKind, HirRangeStepFact,
    };
    let mut names = radix_lexer::Interner::new();
    let function_name = names.intern("kernel_test");
    let source = names.intern("source");
    let lane = names.intern("value");
    let inner = names.intern("index");
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let float = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let shape = types.intern_index(radix_types::IndexExpr::Literal(3));
    let tensor = types.tensor_with_shape(float, shape);
    let void = types.primitive(Primitive::Void);
    let lit = |n| expr(E::Literal(HirLiteral::Int(n)), Some(int));
    let range = expr(
        E::Range {
            start: Box::new(lit(0)),
            end: Box::new(lit(2)),
            step: None,
            implied_start: false,
            descending: false,
            kind: HirRangeKind::Exclusive,
            step_fact: HirRangeStepFact::Absent,
        },
        None,
    );
    let nested = expr(
        E::For {
            mode: HirForMode::Range,
            coordinates: vec![],
            filum: None,
            binding: DefId(103),
            binding_name: inner,
            binding_ty: Some(int),
            iter: Box::new(range),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: block(vec![stmt(S::ReturnThread(None))]),
            mutable: false,
        },
        None,
    );
    let lane_loop = expr(
        E::For {
            mode: HirForMode::From,
            coordinates: vec![],
            filum: Some(HirFilum {
                mode: HirFilumMode::Lane,
                domain: 0,
            }),
            binding: DefId(102),
            binding_name: lane,
            binding_ty: Some(float),
            iter: Box::new(expr(E::Path(DefId(101)), Some(tensor))),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: block(vec![stmt(S::Expr(nested)), stmt(S::ReturnThread(None))]),
            mutable: false,
        },
        None,
    );
    let function = HirFunction {
        name: function_name,
        type_params: vec![],
        params: vec![HirParam {
            def_id: DefId(101),
            name: source,
            ty: tensor,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: Default::default(),
        }],
        cli_args: None,
        ret_ty: Some(void),
        err_ty: None,
        body: Some(block(vec![stmt(S::Expr(lane_loop))])),
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
        is_kernel: true,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
    };
    let module = HirModule {
        items: vec![HirItem {
            id: HirId(20),
            def_id: DefId(100),
            annotations: vec![],
            kind: HirItemKind::Function(Box::new(function)),
            span: Default::default(),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = CCodegen::new(&module, &names)
        .generate_package_unit(&module, &types, true)
        .unwrap()
        .code;
    assert_eq!(code.matches("goto faber_lane_exit_0;").count(), 2, "{code}");
    let label = code.find("faber_lane_exit_0: ;").unwrap();
    let chunk_end = code[label..].find("return 0;").unwrap();
    assert!(
        code[label..label + chunk_end].contains('}'),
        "lane loop must end before callback returns: {code}"
    );
}

#[test]
fn range_lane_nested_return_restores_outer_lane() {
    use radix_hir::{HirRangeKind, HirRangeStepFact};
    let mut names = radix_lexer::Interner::new();
    let outer_name = names.intern("outer");
    let lane_name = names.intern("lane");
    let inner_name = names.intern("inner");
    let types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let range = || {
        expr(
            E::Range {
                start: Box::new(expr(E::Literal(HirLiteral::Int(0)), Some(int))),
                end: Box::new(expr(E::Literal(HirLiteral::Int(2)), Some(int))),
                step: None,
                implied_start: false,
                descending: false,
                kind: HirRangeKind::Exclusive,
                step_fact: HirRangeStepFact::Absent,
            },
            None,
        )
    };
    let walk = |id, name, filum, body| {
        expr(
            E::For {
                mode: HirForMode::Range,
                coordinates: vec![],
                filum,
                binding: DefId(id),
                binding_name: name,
                binding_ty: Some(int),
                iter: Box::new(range()),
                guard_prelude_len: 0,
                guard: None,
                filter: None,
                body,
                mutable: false,
            },
            None,
        )
    };
    let lane = || {
        Some(HirFilum {
            mode: HirFilumMode::Lane,
            domain: 0,
        })
    };
    let inner = walk(
        103,
        inner_name,
        None,
        block(vec![stmt(S::ReturnThread(None))]),
    );
    let range_lane = walk(102, lane_name, lane(), block(vec![stmt(S::Expr(inner))]));
    let outer = walk(
        101,
        outer_name,
        lane(),
        block(vec![stmt(S::Expr(range_lane)), stmt(S::ReturnThread(None))]),
    );
    let module = HirModule {
        items: vec![],
        entry: Some(block(vec![stmt(S::Expr(outer))])),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = CCodegen::new(&module, &names)
        .generate_package_unit(&module, &types, true)
        .unwrap()
        .code;
    let inner_jump = code.find("goto faber_lane_exit_1;").unwrap();
    let inner_label = code.find("faber_lane_exit_1: ;").unwrap();
    let outer_jump = code.find("goto faber_lane_exit_0;").unwrap();
    let outer_label = code.find("faber_lane_exit_0: ;").unwrap();
    assert!(
        inner_jump < inner_label && inner_label < outer_jump && outer_jump < outer_label,
        "{code}"
    );
    assert!(
        code[inner_jump..inner_label].contains('}'),
        "nested loop must close before range lane exit: {code}"
    );
}
