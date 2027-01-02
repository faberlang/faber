use super::*;
use radix_hir::*;
use radix_lexer::Span;
use radix_types::TypeTable;

fn expr(id: u32, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: None,
        span: Span {
            start: id,
            end: id + 1,
        },
    }
}
fn block(statements: Vec<HirStatement>, tail: Option<HirExpression>) -> HirBlock {
    HirBlock {
        statements,
        expr: tail.map(Box::new),
        span: Span { start: 0, end: 100 },
        discipline: Default::default(),
        breakable: Some(HirBreakableKind::Do),
        end: Some(HirBlockEnd {
            id: HirSourceAnchorId(99),
            span: Span { start: 90, end: 91 },
        }),
    }
}
fn stmt(id: u32, kind: HirStatementKind) -> HirStatement {
    HirStatement {
        id: HirId(id),
        span: Span {
            start: id,
            end: id + 1,
        },
        kind,
    }
}
#[test]
fn expression_codec_nested_scopes_and_errors() {
    const { assert!(crate::artifact::SCHEMA_VERSION >= 163) };
    let mut symbols = Interner::new();
    let name = symbols.intern("counter");
    let local = HirLocal {
        def_id: DefId(USER_DEF_ID_BASE + 1),
        name,
        ty: None,
        init: Some(expr(3, HirExpressionKind::Literal(HirLiteral::Int(7)))),
        mutable: true,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: HirLocalSize::None,
    };
    let inner = block(
        vec![
            stmt(2, HirStatementKind::Local(local)),
            stmt(4, HirStatementKind::Break(None)),
        ],
        Some(expr(
            5,
            HirExpressionKind::Path(DefId(USER_DEF_ID_BASE + 1)),
        )),
    );
    let nested = expr(7, HirExpressionKind::Block(inner));
    let root = expr(
        1,
        HirExpressionKind::Block(block(vec![stmt(8, HirStatementKind::Expr(nested))], None)),
    );
    let types = TypeTable::new();
    let wire = encode_hir_expression(&root, &symbols).unwrap();
    assert_eq!(
        decode_hir_expression(&wire, &mut symbols, &types).unwrap(),
        root
    );
    let mut other = Interner::new();
    other.intern("unrelated");
    let decoded = decode_hir_expression(&wire, &mut other, &types).unwrap();
    assert_eq!(encode_hir_expression(&decoded, &other).unwrap(), wire);

    // A schema-163 expression cannot decode the removed standalone while or loop tags.
    let condition = encode_hir_expression(
        &expr(9, HirExpressionKind::Literal(HirLiteral::Bool(true))),
        &symbols,
    )
    .unwrap();
    let block_wire = encode_hir_expression(
        &expr(10, HirExpressionKind::Block(block(vec![], None))),
        &symbols,
    )
    .unwrap();
    let Sexp::List(ref base_parts) = block_wire else {
        panic!()
    };
    let Sexp::List(ref block_kind) = base_parts[4] else {
        panic!()
    };
    let block_payload = block_kind[1].clone();

    let mut removed_while = block_wire.clone();
    let Sexp::List(ref mut parts) = removed_while else {
        panic!()
    };
    parts[4] = node("while", [condition, block_payload.clone()]);
    assert!(matches!(
        decode_hir_expression(&removed_while, &mut symbols, &types),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));

    let mut removed_loop = block_wire;
    let Sexp::List(ref mut parts) = removed_loop else {
        panic!()
    };
    parts[4] = node("loop", [block_payload]);
    assert!(matches!(
        decode_hir_expression(&removed_loop, &mut symbols, &types),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));

    // Walk down to the nested block and independently corrupt its statement and local type.
    let Sexp::List(mut top) = wire.clone() else {
        panic!()
    };
    let Sexp::List(ref mut top_kind) = top[4] else {
        panic!()
    };
    let Sexp::List(ref mut outer_block) = top_kind[1] else {
        panic!()
    };
    let Sexp::List(ref mut outer_stmts) = outer_block[1] else {
        panic!()
    };
    let Sexp::List(ref mut outer_stmt) = outer_stmts[1] else {
        panic!()
    };
    let Sexp::List(ref mut stmt_kind) = outer_stmt[3] else {
        panic!()
    };
    let Sexp::List(ref mut inner_expr) = stmt_kind[1] else {
        panic!()
    };
    let Sexp::List(ref mut inner_kind) = inner_expr[4] else {
        panic!()
    };
    let Sexp::List(ref mut inner_block) = inner_kind[1] else {
        panic!()
    };
    let Sexp::List(ref mut inner_stmts) = inner_block[1] else {
        panic!()
    };
    let saved = inner_stmts[2].clone();
    inner_stmts[2] = node("statement", []);
    assert!(matches!(
        decode_hir_expression(&Sexp::List(top.clone()), &mut symbols, &types),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));
    // restore and corrupt the local's type; all enclosing expressions are untyped.
    let Sexp::List(ref mut top_kind) = top[4] else {
        panic!()
    };
    let Sexp::List(ref mut outer_block) = top_kind[1] else {
        panic!()
    };
    let Sexp::List(ref mut outer_stmts) = outer_block[1] else {
        panic!()
    };
    let Sexp::List(ref mut outer_stmt) = outer_stmts[1] else {
        panic!()
    };
    let Sexp::List(ref mut stmt_kind) = outer_stmt[3] else {
        panic!()
    };
    let Sexp::List(ref mut inner_expr) = stmt_kind[1] else {
        panic!()
    };
    let Sexp::List(ref mut inner_kind) = inner_expr[4] else {
        panic!()
    };
    let Sexp::List(ref mut inner_block) = inner_kind[1] else {
        panic!()
    };
    let Sexp::List(ref mut inner_stmts) = inner_block[1] else {
        panic!()
    };
    inner_stmts[2] = saved;
    let Sexp::List(ref mut local_stmt) = inner_stmts[1] else {
        panic!()
    };
    let Sexp::List(ref mut local_kind) = local_stmt[3] else {
        panic!()
    };
    let Sexp::List(ref mut local) = local_kind[1] else {
        panic!()
    };
    local[3] = encode_u64(types.type_count() as u64);
    assert!(matches!(
        decode_hir_expression(&Sexp::List(top), &mut symbols, &types),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));
    let mut invalid_block = wire;
    let Sexp::List(ref mut root) = invalid_block else {
        panic!()
    };
    let Sexp::List(ref mut kind) = root[4] else {
        panic!()
    };
    kind[1] = node("block", []);
    assert!(matches!(
        decode_hir_expression(&invalid_block, &mut symbols, &types),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));
}

#[test]
fn expression_codec_match_catch_and_operators() {
    let mut i = Interner::new();
    let name = i.intern("error");
    let types = TypeTable::new();
    let span = Span { start: 1, end: 8 };
    let e = expr(
        1,
        HirExpressionKind::If {
            cond: Box::new(expr(
                2,
                HirExpressionKind::Binary(
                    HirBinOp::NotEq,
                    Box::new(expr(3, HirExpressionKind::Literal(HirLiteral::Int(1)))),
                    Box::new(expr(4, HirExpressionKind::Literal(HirLiteral::Int(2)))),
                ),
            )),
            then_block: block(
                vec![],
                Some(expr(
                    5,
                    HirExpressionKind::Match {
                        scrutinees: vec![expr(6, HirExpressionKind::Empty)],
                        exhaustive: true,
                        arms: vec![HirMatchArm {
                            patterns: vec![HirPattern::Wildcard],
                            body: expr(
                                7,
                                HirExpressionKind::Block(block(
                                    vec![stmt(8, HirStatementKind::Break(None))],
                                    None,
                                )),
                            ),
                            span,
                        }],
                    },
                )),
            ),
            then_catch: Some(Box::new(HirCatch {
                binding_def_id: DefId(USER_DEF_ID_BASE + 5),
                binding_name: name,
                binding_ty: None,
                body: block(
                    vec![],
                    Some(expr(
                        9,
                        HirExpressionKind::Unary(
                            HirUnOp::Not,
                            Box::new(expr(
                                10,
                                HirExpressionKind::Literal(HirLiteral::Bool(false)),
                            )),
                        ),
                    )),
                ),
                span,
            })),
            else_block: Some(block(vec![stmt(11, HirStatementKind::Pass)], None)),
        },
    );
    let wire = encode_hir_expression(&e, &i).unwrap();
    assert_eq!(decode_hir_expression(&wire, &mut i, &types).unwrap(), e);
    let mut other = Interner::new();
    other.intern("other");
    let remapped = decode_hir_expression(&wire, &mut other, &types).unwrap();
    assert_eq!(encode_hir_expression(&remapped, &other).unwrap(), wire);
    let Sexp::List(mut root) = wire else { panic!() };
    let Sexp::List(ref mut payload) = root[4] else {
        panic!()
    };
    let Sexp::List(ref mut catch) = payload[3] else {
        panic!()
    };
    catch[3] = encode_u64(types.type_count() as u64);
    assert!(decode_hir_expression(&Sexp::List(root), &mut i, &types).is_err());
}

#[test]
fn expression_codec_for_family() {
    let mut i = Interner::new();
    let x = i.intern("x");
    let y = i.intern("y");
    let def = |n| DefId(USER_DEF_ID_BASE + n);
    let value = || expr(12, HirExpressionKind::Literal(HirLiteral::Int(2)));
    let body = || block(vec![stmt(13, HirStatementKind::Continue(None))], None);
    let guard = || {
        Some(HirLoopGuard {
            polarity: HirLoopGuardPolarity::Until,
            cond: Box::new(expr(
                14,
                HirExpressionKind::Literal(HirLiteral::Bool(false)),
            )),
        })
    };
    let types = TypeTable::new();
    let cases = vec![
        expr(
            1,
            HirExpressionKind::For {
                mode: HirForMode::Ref,
                coordinates: vec![(def(1), x)],
                filum: Some(HirFilum {
                    mode: HirFilumMode::Group,
                    domain: 44,
                }),
                binding: def(2),
                binding_name: y,
                binding_ty: None,
                iter: Box::new(value()),
                guard_prelude_len: 1,
                guard: guard(),
                filter: Some(Box::new(value())),
                body: body(),
                mutable: true,
            },
        ),
        expr(
            2,
            HirExpressionKind::ForLockstep {
                sources: vec![value(), value()],
                coordinates: vec![(def(1), x)],
                bindings: vec![(def(2), y), (def(3), x)],
                guard_prelude_len: 0,
                guard: guard(),
                filter: None,
                body: body(),
                mutable: false,
                thread: None,
            },
        ),
        expr(
            3,
            HirExpressionKind::ForRange {
                ranges: vec![value(), value()],
                bindings: vec![(def(2), x), (def(3), y)],
                body: body(),
                mutable: true,
            },
        ),
    ];
    for e in cases {
        let wire = encode_hir_expression(&e, &i).unwrap();
        assert_eq!(decode_hir_expression(&wire, &mut i, &types).unwrap(), e);
        let mut other = Interner::new();
        other.intern("other");
        let remapped = decode_hir_expression(&wire, &mut other, &types).unwrap();
        assert_eq!(encode_hir_expression(&remapped, &other).unwrap(), wire);
    }
    let invalid = expr(
        1,
        HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: vec![],
            filum: None,
            binding: def(1),
            binding_name: x,
            binding_ty: Some(TypeId(types.type_count() as u32)),
            iter: Box::new(value()),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: body(),
            mutable: false,
        },
    );
    let wire = encode_hir_expression(&invalid, &i).unwrap();
    assert!(decode_hir_expression(&wire, &mut i, &types).is_err());
}

#[test]
fn expression_codec_error_boundaries() {
    let mut i = Interner::new();
    let name = i.intern("err");
    let types = TypeTable::new();
    let span = Span { start: 2, end: 3 };
    let catch = HirCatch {
        binding_def_id: DefId(USER_DEF_ID_BASE + 1),
        binding_name: name,
        binding_ty: None,
        body: block(vec![stmt(3, HirStatementKind::Pass)], None),
        span,
    };
    let cases = vec![
        expr(
            1,
            HirExpressionKind::Handled {
                body: block(vec![], None),
                catch: Box::new(catch),
            },
        ),
        expr(2, HirExpressionKind::Trap(Box::new(block(vec![], None)))),
        expr(
            3,
            HirExpressionKind::CallDefault {
                body: Box::new(block(vec![], None)),
                default: Box::new(expr(4, HirExpressionKind::Empty)),
                err_ty: None,
            },
        ),
    ];
    for e in cases {
        let wire = encode_hir_expression(&e, &i).unwrap();
        assert_eq!(decode_hir_expression(&wire, &mut i, &types).unwrap(), e);
    }
    let e = expr(
        1,
        HirExpressionKind::CallDefault {
            body: Box::new(block(vec![], None)),
            default: Box::new(expr(2, HirExpressionKind::Empty)),
            err_ty: Some(TypeId(types.type_count() as u32)),
        },
    );
    assert!(
        decode_hir_expression(&encode_hir_expression(&e, &i).unwrap(), &mut i, &types).is_err()
    );
}

#[test]
fn expression_codec_policy_and_ranges() {
    let mut i = Interner::new();
    let param = i.intern("policy");
    let member = i.intern("fast");
    let span = Span { start: 1, end: 2 };
    let value = || expr(3, HirExpressionKind::Literal(HirLiteral::Int(9)));
    let range = expr(
        2,
        HirExpressionKind::Range {
            descending: false,
            start: Box::new(value()),
            end: Box::new(value()),
            step: Some(Box::new(value())),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            implied_start: true,
            kind: HirRangeKind::Inclusive,
        },
    );
    let policy = expr(
        1,
        HirExpressionKind::PolicyDispatch {
            param,
            param_span: span,
            exhaustive: false,
            arms: vec![HirPolicyDispatchArm {
                pattern: HirPolicyPattern::Or(vec![
                    HirPolicyPattern::Member(member),
                    HirPolicyPattern::Wildcard,
                ]),
                is_default: false,
                body: expr(
                    4,
                    HirExpressionKind::Block(block(
                        vec![stmt(5, HirStatementKind::Expr(range))],
                        Some(expr(
                            6,
                            HirExpressionKind::PolicyTest {
                                param,
                                member,
                                negated: true,
                                member_span: span,
                            },
                        )),
                    )),
                ),
                span,
            }],
        },
    );
    let types = TypeTable::new();
    let wire = encode_hir_expression(&policy, &i).unwrap();
    assert_eq!(
        decode_hir_expression(&wire, &mut i, &types).unwrap(),
        policy
    );
    let mut other = Interner::new();
    other.intern("other");
    let remapped = decode_hir_expression(&wire, &mut other, &types).unwrap();
    assert_eq!(encode_hir_expression(&remapped, &other).unwrap(), wire);
    let access = expr(
        10,
        HirExpressionKind::Assign(
            Box::new(expr(
                11,
                HirExpressionKind::Field(
                    Box::new(expr(
                        12,
                        HirExpressionKind::Index(Box::new(value()), Box::new(value())),
                    )),
                    member,
                ),
            )),
            Box::new(value()),
        ),
    );
    assert_eq!(
        decode_hir_expression(&encode_hir_expression(&access, &i).unwrap(), &mut i, &types)
            .unwrap(),
        access
    );
}

#[test]
fn expression_codec_closure_parameter_scope() {
    let mut i = Interner::new();
    let name = i.intern("argument");
    let types = TypeTable::new();
    let span = Span { start: 1, end: 2 };
    let def = DefId(USER_DEF_ID_BASE + 1);
    let param = HirParam {
        def_id: def,
        name,
        ty: TypeId(0),
        mode: HirParamMode::Mut,
        optional: true,
        sponte: false,
        default: Some(expr(2, HirExpressionKind::Literal(HirLiteral::Int(4)))),
        span,
    };
    let closure = expr(
        1,
        HirExpressionKind::Closure(
            vec![param],
            Some(TypeId(0)),
            None,
            Box::new(expr(
                3,
                HirExpressionKind::Block(block(
                    vec![],
                    Some(expr(4, HirExpressionKind::Path(def))),
                )),
            )),
        ),
    );
    let wire = encode_hir_expression(&closure, &i).unwrap();
    assert_eq!(
        decode_hir_expression(&wire, &mut i, &types).unwrap(),
        closure
    );
    let mut other = Interner::new();
    other.intern("other");
    let decoded = decode_hir_expression(&wire, &mut other, &types).unwrap();
    assert_eq!(encode_hir_expression(&decoded, &other).unwrap(), wire);
    let Sexp::List(mut root) = wire else { panic!() };
    let Sexp::List(ref mut closure) = root[4] else {
        panic!()
    };
    let Sexp::List(ref mut params) = closure[1] else {
        panic!()
    };
    let Sexp::List(ref mut param) = params[1] else {
        panic!()
    };
    param[3] = encode_u64(types.type_count() as u64);
    assert!(matches!(
        decode_hir_expression(&Sexp::List(root), &mut i, &types),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));
}

#[test]
fn expression_codec_call_arguments() {
    let mut i = Interner::new();
    let name = i.intern("value");
    let types = TypeTable::new();
    let def = DefId(USER_DEF_ID_BASE + 1);
    let span = Span { start: 1, end: 2 };
    let argument = HirCallArg {
        name: Some(name),
        spread: true,
        marker: Some(HirArgMarker::Copy),
        expr: expr(
            3,
            HirExpressionKind::Block(block(vec![stmt(4, HirStatementKind::Pass)], None)),
        ),
        span,
    };
    let target = || Box::new(expr(2, HirExpressionKind::Path(def)));
    let cases = vec![
        expr(
            1,
            HirExpressionKind::Call(target(), vec![TypeId(0)], vec![argument.clone()], Some(def)),
        ),
        expr(
            5,
            HirExpressionKind::MethodCall(target(), name, vec![], vec![argument], None),
        ),
    ];
    for e in cases {
        let wire = encode_hir_expression(&e, &i).unwrap();
        assert_eq!(decode_hir_expression(&wire, &mut i, &types).unwrap(), e);
        let mut other = Interner::new();
        other.intern("other");
        let remapped = decode_hir_expression(&wire, &mut other, &types).unwrap();
        assert_eq!(encode_hir_expression(&remapped, &other).unwrap(), wire);
    }
    let invalid = expr(
        1,
        HirExpressionKind::Call(
            target(),
            vec![TypeId(types.type_count() as u32)],
            vec![],
            None,
        ),
    );
    let wire = encode_hir_expression(&invalid, &i).unwrap();
    assert!(matches!(
        decode_hir_expression(&wire, &mut i, &types),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));
}

#[test]
fn expression_codec_sort_and_carried_reductions() {
    let mut i = Interner::new();
    let name = i.intern("item");
    let policy = i.intern("order");
    let types = TypeTable::new();
    let binding = (DefId(USER_DEF_ID_BASE + 1), name);
    let value = || expr(2, HirExpressionKind::Literal(HirLiteral::Int(1)));
    let sort = expr(
        3,
        HirExpressionKind::Sort {
            direction: HirSortDirection::Param(policy),
            source_mode: HirSortSource::Keys,
            source: Box::new(value()),
            binding: Some(binding),
            body: Some(block(
                vec![stmt(4, HirStatementKind::Pass)],
                Some(expr(5, HirExpressionKind::Path(binding.0))),
            )),
            mutable: true,
        },
    );
    let cases = vec![
        sort.clone(),
        expr(
            6,
            HirExpressionKind::CarriedReduction {
                init: Box::new(value()),
                carry: binding,
                walk: Box::new(sort.clone()),
            },
        ),
        expr(
            7,
            HirExpressionKind::CarriedReduce {
                init: Box::new(value()),
                carry: binding,
                state_ty: Some(TypeId(0)),
                levels: 2,
                nest: Box::new(sort),
            },
        ),
        expr(
            8,
            HirExpressionKind::SortKeys {
                source_mode: HirSortSource::Values,
                source: Box::new(value()),
                keys: vec![
                    HirSortKey {
                        name: i.intern("year"),
                        direction: HirSortKeyDirection::DescNullsLast,
                        ty: Some(TypeId(0)),
                        span: Span::new(0, 0),
                    },
                    HirSortKey {
                        name: i.intern("title"),
                        direction: HirSortKeyDirection::AscNullsFirst,
                        ty: None,
                        span: Span::new(0, 0),
                    },
                ],
                range: Some(HirSortRange {
                    mode: HirSortRangeMode::Exclusive,
                    expr: Box::new(expr(9, HirExpressionKind::Literal(HirLiteral::Int(20)))),
                    span: Span::new(0, 0),
                }),
            },
        ),
    ];
    for e in cases {
        let wire = encode_hir_expression(&e, &i).unwrap();
        assert_eq!(decode_hir_expression(&wire, &mut i, &types).unwrap(), e);
        let mut other = Interner::new();
        other.intern("other");
        let decoded = decode_hir_expression(&wire, &mut other, &types).unwrap();
        assert_eq!(encode_hir_expression(&decoded, &other).unwrap(), wire);
    }
    let e = expr(
        1,
        HirExpressionKind::CarriedReduce {
            init: Box::new(value()),
            carry: binding,
            state_ty: Some(TypeId(types.type_count() as u32)),
            levels: 1,
            nest: Box::new(value()),
        },
    );
    assert!(matches!(
        decode_hir_expression(&encode_hir_expression(&e, &i).unwrap(), &mut i, &types),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));
}

#[test]
fn expression_codec_reduction_and_scan() {
    let mut i = Interner::new();
    let item = i.intern("item");
    let lane = i.intern("lane");
    let policy = i.intern("order");
    let types = TypeTable::new();
    let binding = (DefId(USER_DEF_ID_BASE + 1), item);
    let raw = (DefId(USER_DEF_ID_BASE + 2), lane);
    let value = || expr(2, HirExpressionKind::Literal(HirLiteral::Int(1)));
    let reduction = expr(
        3,
        HirExpressionKind::Reduction {
            op: HirReductionOp::Param(policy),
            source: Box::new(value()),
            lockstep: vec![HirReductionLockstep {
                source: value(),
                binding: (DefId(USER_DEF_ID_BASE + 3), item),
                raw_binding: Some(raw),
            }],
            coordinates: vec![binding],
            walk_coordinates: vec![raw],
            group: Some(Box::new(value())),
            filum: Some(radix_hir::HirFilumDirective::Lane),
            binding: Some(binding),
            filter: Some(Box::new(value())),
            body: Some(block(
                vec![stmt(4, HirStatementKind::Pass)],
                Some(expr(5, HirExpressionKind::Path(binding.0))),
            )),
            identity: Some(Box::new(value())),
            mutable: true,
            prelude: vec![stmt(6, HirStatementKind::Continue(None))],
            raw_binding: Some(raw),
        },
    );
    let bare = expr(
        7,
        HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(value()),
            lockstep: vec![],
            coordinates: vec![],
            walk_coordinates: vec![],
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: vec![],
            raw_binding: None,
        },
    );
    let scan = expr(
        8,
        HirExpressionKind::Scan {
            op: HirReductionOp::First,
            total: HirScanTotal::Exclusive,
            source: Box::new(value()),
            coordinates: vec![binding],
            group: Some(Box::new(value())),
            directive: radix_hir::HirFilumDirective::Lane,
            group_domain: Some(HirScanGroupDomain {
                key_domains: vec![
                    HirScanKeyDomain::IntegerRange { min: -3, max: 7 },
                    HirScanKeyDomain::IntegerWidth(NumericWidth::I8),
                ],
            }),
            order: HirSortDirection::Descending,
            binding: raw,
            body: block(
                vec![stmt(9, HirStatementKind::Break(None))],
                Some(expr(10, HirExpressionKind::Literal(HirLiteral::Bool(true)))),
            ),
        },
    );
    let mut ordered_reduction = reduction.clone();
    let HirExpressionKind::Reduction { filum, .. } = &mut ordered_reduction.kind else {
        unreachable!()
    };
    *filum = Some(radix_hir::HirFilumDirective::Ordered);
    let mut ordered_scan = scan.clone();
    let HirExpressionKind::Scan { directive, .. } = &mut ordered_scan.kind else {
        unreachable!()
    };
    *directive = radix_hir::HirFilumDirective::Ordered;
    for e in [reduction, bare, scan, ordered_reduction, ordered_scan] {
        let wire = encode_hir_expression(&e, &i).unwrap();
        assert_eq!(decode_hir_expression(&wire, &mut i, &types).unwrap(), e);
        let mut other = Interner::new();
        other.intern("unrelated");
        let decoded = decode_hir_expression(&wire, &mut other, &types).unwrap();
        assert_eq!(encode_hir_expression(&decoded, &other).unwrap(), wire);
    }
}

#[test]
fn expression_codec_rejects_malformed_reduction_and_scan_nesting() {
    let mut i = Interner::new();
    let name = i.intern("item");
    let types = TypeTable::new();
    let binding = (DefId(USER_DEF_ID_BASE + 1), name);
    let value = || expr(2, HirExpressionKind::Literal(HirLiteral::Int(1)));
    let reduction = expr(
        3,
        HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(value()),
            lockstep: vec![],
            coordinates: vec![],
            walk_coordinates: vec![],
            group: None,
            filum: None,
            binding: Some(binding),
            filter: None,
            body: Some(block(
                vec![stmt(4, HirStatementKind::Pass)],
                Some(expr(5, HirExpressionKind::Path(binding.0))),
            )),
            identity: None,
            mutable: false,
            prelude: vec![stmt(6, HirStatementKind::Continue(None))],
            raw_binding: None,
        },
    );
    let scan = expr(
        7,
        HirExpressionKind::Scan {
            op: HirReductionOp::Count,
            total: HirScanTotal::Inclusive,
            source: Box::new(value()),
            coordinates: vec![],
            group: None,
            directive: radix_hir::HirFilumDirective::Lane,
            group_domain: None,
            order: HirSortDirection::Ascending,
            binding,
            body: block(
                vec![stmt(8, HirStatementKind::Pass)],
                Some(expr(9, HirExpressionKind::Literal(HirLiteral::Bool(true)))),
            ),
        },
    );
    // Corrupt the reduction's prelude statement: arity is checked structurally.
    let wire = encode_hir_expression(&reduction, &i).unwrap();
    let Sexp::List(mut top) = wire else { panic!() };
    let Sexp::List(ref mut kind) = top[4] else {
        panic!()
    };
    let Sexp::List(ref mut prelude) = kind[13] else {
        panic!()
    };
    prelude[1] = node("statement", []);
    assert!(matches!(
        decode_hir_expression(&Sexp::List(top.clone()), &mut i, &types),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));
    // Corrupt the scan body's inner block envelope.
    let wire = encode_hir_expression(&scan, &i).unwrap();
    let Sexp::List(mut top) = wire else { panic!() };
    let Sexp::List(ref mut kind) = top[4] else {
        panic!()
    };
    let mut missing_directive = kind.clone();
    missing_directive.remove(8);
    let mut missing = top.clone();
    missing[4] = Sexp::List(missing_directive);
    assert!(decode_hir_expression(&Sexp::List(missing), &mut i, &types).is_err());
    let Sexp::List(ref mut kind) = top[4] else {
        unreachable!()
    };
    kind[10] = node("block", []);
    assert!(matches!(
        decode_hir_expression(&Sexp::List(top), &mut i, &types),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));
    // A local with an out-of-table type inside a reduction body is rejected
    // even though the enclosing expression carries no type of its own.
    let local = HirLocal {
        def_id: DefId(USER_DEF_ID_BASE + 2),
        name,
        ty: Some(TypeId(types.type_count() as u32)),
        init: None,
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: HirLocalSize::None,
    };
    let reduction = expr(
        3,
        HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(value()),
            lockstep: vec![],
            coordinates: vec![],
            walk_coordinates: vec![],
            group: None,
            filum: None,
            binding: Some(binding),
            filter: None,
            body: Some(block(
                vec![stmt(4, HirStatementKind::Local(local))],
                Some(expr(5, HirExpressionKind::Path(binding.0))),
            )),
            identity: None,
            mutable: false,
            prelude: vec![],
            raw_binding: None,
        },
    );
    let wire = encode_hir_expression(&reduction, &i).unwrap();
    assert!(
        matches!(decode_hir_expression(&wire, &mut i, &types), Err(HirArtifactError::MalformedSnapshot { kind: "sexp", detail }) if detail == "local type outside table")
    );
}

#[test]
fn expression_codec_effect_operands() {
    let mut i = Interner::new();
    let types = TypeTable::new();
    let path = i.intern("file");
    let child = || {
        Box::new(expr(
            2,
            HirExpressionKind::Block(block(vec![stmt(3, HirStatementKind::Pass)], None)),
        ))
    };
    let values = vec![
        HirExpressionKind::Comptime(child()),
        HirExpressionKind::Panic(child()),
        HirExpressionKind::Throw(child()),
        HirExpressionKind::LegacySuspend(child()),
        HirExpressionKind::ReturnAwait(child()),
        HirExpressionKind::Await(child()),
        HirExpressionKind::Yield(child()),
        HirExpressionKind::Deref(child()),
        HirExpressionKind::ReadLine,
        HirExpressionKind::Embed(path),
    ];
    for kind in values {
        let e = expr(1, kind);
        let wire = encode_hir_expression(&e, &i).unwrap();
        assert_eq!(decode_hir_expression(&wire, &mut i, &types).unwrap(), e);
    }
}

#[test]
fn expression_codec_rejects_local_type_inside_guard_block() {
    let mut i = Interner::new();
    let name = i.intern("local");
    let types = TypeTable::new();
    let span = Span { start: 1, end: 2 };
    let local = HirLocal {
        def_id: DefId(USER_DEF_ID_BASE + 1),
        name,
        ty: Some(TypeId(types.type_count() as u32)),
        init: None,
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: HirLocalSize::None,
    };
    let guard = HirGuard {
        clauses: vec![HirGuardClause {
            cond: expr(2, HirExpressionKind::Literal(HirLiteral::Bool(true))),
            body: block(vec![stmt(3, HirStatementKind::Local(local))], None),
            span,
        }],
    };
    let e = expr(
        1,
        HirExpressionKind::Block(block(vec![stmt(4, HirStatementKind::Guard(guard))], None)),
    );
    let wire = encode_hir_expression(&e, &i).unwrap();
    assert!(
        matches!(decode_hir_expression(&wire, &mut i, &types), Err(HirArtifactError::MalformedSnapshot { kind: "sexp", detail }) if detail == "local type outside table")
    );
}

#[test]
fn expression_codec_aggregate_literals_and_malformed_children() {
    let mut symbols = Interner::new();
    let field = symbols.intern("field");
    let types = TypeTable::new();
    let value = expr(
        1,
        HirExpressionKind::Tuple(
            vec![
                expr(
                    2,
                    HirExpressionKind::Array(vec![
                        HirArrayElement::Expr(expr(3, HirExpressionKind::Empty)),
                        HirArrayElement::Spread(expr(4, HirExpressionKind::Empty)),
                        HirArrayElement::Infer(Span { start: 5, end: 6 }),
                    ]),
                ),
                expr(
                    5,
                    HirExpressionKind::Struct(
                        DefId(USER_DEF_ID_BASE + 1),
                        vec![(field, expr(6, HirExpressionKind::Empty))],
                    ),
                ),
            ],
            Some(vec![]),
        ),
    );
    let wire = encode_hir_expression(&value, &symbols).unwrap();
    assert_eq!(
        decode_hir_expression(&wire, &mut symbols, &types).unwrap(),
        value
    );
    let mut destination = Interner::new();
    destination.intern("unrelated");
    let decoded = decode_hir_expression(&wire, &mut destination, &types).unwrap();
    assert_eq!(encode_hir_expression(&decoded, &destination).unwrap(), wire);

    let bad_array = expr(
        7,
        HirExpressionKind::Array(vec![HirArrayElement::Expr(expr(
            8,
            HirExpressionKind::Empty,
        ))]),
    );
    let mut wire = encode_hir_expression(&bad_array, &symbols).unwrap();
    let Sexp::List(ref mut outer) = wire else {
        panic!()
    };
    let Sexp::List(ref mut array) = outer[4] else {
        panic!()
    };
    array[1] = node("spread", []);
    assert!(decode_hir_expression(&wire, &mut symbols, &types).is_err());

    let bad_type = expr(
        9,
        HirExpressionKind::Tuple(vec![], Some(vec![TypeId(u32::MAX)])),
    );
    let wire = encode_hir_expression(&bad_type, &symbols).unwrap();
    assert!(decode_hir_expression(&wire, &mut symbols, &types).is_err());
}

#[test]
fn sexp_sink_and_conversion_roundtrip_and_reject_bad_fields() {
    let mut symbols = Interner::new();
    let slot = symbols.intern_raw("slot");
    let hint = symbols.intern_raw("hex");
    let types = TypeTable::new();
    let converted = expr(
        2,
        HirExpressionKind::Conversion {
            source: Box::new(expr(3, HirExpressionKind::Literal(HirLiteral::Int(42)))),
            target: HirConversionTarget::Type(TypeId(0)),
            params: vec![hint],
            recovery: Some(Box::new(expr(
                4,
                HirExpressionKind::Literal(HirLiteral::Int(0)),
            ))),
            route: Some(HirConversionRoute::Function {
                def_id: DefId(USER_DEF_ID_BASE),
                failable: true,
            }),
            implicit: Some(HirStoreSite {
                kind: HirStoreKind::Assignment,
                slot: Some(slot),
                inferred_from: Some(Span { start: 2, end: 5 }),
                inferred_text: Some("expr".into()),
            }),
        },
    );
    let unit = crate::loaded::load_sexp(include_str!("../tests/lean-consumer/unit.fhir")).unwrap();
    let entry = unit.artifact.hir.entry.as_ref().expect("console entry");
    assert!(matches!(
        entry.statements[0].kind,
        HirStatementKind::Expr(HirExpression {
            kind: HirExpressionKind::SinkInto { .. },
            ..
        })
    ));
    let original = expr(
        1,
        HirExpressionKind::SinkInto {
            sink: Box::new(expr(
                5,
                HirExpressionKind::Path(DefId(USER_DEF_ID_BASE + 1)),
            )),
            item: Box::new(converted.clone()),
        },
    );
    let wire = encode_hir_expression(&original, &symbols).unwrap();
    assert_eq!(
        decode_hir_expression(&wire, &mut symbols, &types).unwrap(),
        original
    );
    let Sexp::List(mut outer) = wire else {
        panic!()
    };
    for kind in ["print", "debug", "warn", "write", "unknown"] {
        outer[4] = node(
            "output",
            [
                Sexp::Symbol(kind.into()),
                node(
                    "arguments",
                    [encode_hir_expression(&converted, &symbols).unwrap()],
                ),
            ],
        );
        assert!(decode_hir_expression(&Sexp::List(outer.clone()), &mut symbols, &types).is_err());
    }
    let mut wire = encode_hir_expression(&converted, &symbols).unwrap();
    let Sexp::List(ref mut outer) = wire else {
        panic!()
    };
    let Sexp::List(ref mut conversion) = outer[4] else {
        panic!()
    };
    conversion[2] = encode_u64(u32::MAX.into());
    assert!(decode_hir_expression(&wire, &mut symbols, &types).is_err());
}

#[test]
fn sexp_assert_and_format_call_roundtrip() {
    let mut symbols = Interner::new();
    let template = symbols.intern_raw("value: §");
    let types = TypeTable::new();
    let condition = expr(2, HirExpressionKind::Literal(HirLiteral::Bool(false)));
    let message = expr(
        3,
        HirExpressionKind::FormatCall(
            template,
            vec![expr(4, HirExpressionKind::Literal(HirLiteral::Int(4)))],
        ),
    );
    for msg in [None, Some(Box::new(message.clone()))] {
        let original = expr(
            1,
            HirExpressionKind::Assert(Box::new(condition.clone()), msg),
        );
        let wire = encode_hir_expression(&original, &symbols).unwrap();
        let parsed = parse_text(&wire.to_string_compact()).unwrap();
        assert_eq!(
            decode_hir_expression(&parsed, &mut symbols, &types).unwrap(),
            original
        );
    }
    let mut wire = encode_hir_expression(&message, &symbols).unwrap();
    let Sexp::List(ref mut outer) = wire else {
        panic!()
    };
    let Sexp::List(ref mut format) = outer[4] else {
        panic!()
    };
    format[2] = node("not-arguments", []);
    assert!(decode_hir_expression(&wire, &mut symbols, &types).is_err());
}

#[test]
fn sexp_widen_and_type_check_reject_invalid_types() {
    let mut symbols = Interner::new();
    let types = TypeTable::new();
    let value = expr(2, HirExpressionKind::Literal(HirLiteral::Int(1)));
    let widen = expr(
        1,
        HirExpressionKind::Widen {
            operand: Box::new(value.clone()),
            from: TypeId(0),
            to: TypeId(0),
        },
    );
    for original in [
        widen,
        expr(
            1,
            HirExpressionKind::TypeCheck {
                positive: false,
                expr: Box::new(value),
                ty: TypeId(0),
            },
        ),
    ] {
        let mut wire = encode_hir_expression(&original, &symbols).unwrap();
        assert_eq!(
            decode_hir_expression(&wire, &mut symbols, &types).unwrap(),
            original
        );
        let Sexp::List(ref mut outer) = wire else {
            panic!()
        };
        let Sexp::List(ref mut kind) = outer[4] else {
            panic!()
        };
        let last = kind.len() - 1;
        kind[last] = encode_u64(u32::MAX.into());
        assert!(decode_hir_expression(&wire, &mut symbols, &types).is_err());
    }
}

#[test]
fn sexp_access_and_compound_expressions_round_trip() {
    use HirExpressionKind as K;
    use radix_types::shaped_compare::{
        ShapedCompare, ShapedCompareOp, ShapedCompareOperands, ShapedCompareType, ShapedFamily,
    };

    let mut symbols = Interner::new();
    let name = symbols.intern("member");
    let mut types = TypeTable::new();
    let shape = types.intern_index(radix_types::IndexExpr::Param(name));
    let value = |id| Box::new(expr(id, K::Literal(HirLiteral::Int(u64::from(id)))));
    let args = vec![HirCallArg {
        name: Some(name),
        spread: true,
        marker: Some(HirArgMarker::Copy),
        expr: *value(2),
        span: Span { start: 2, end: 3 },
    }];
    for kind in [
        K::OptionalChain(value(1), HirOptionalChainKind::Member(name)),
        K::OptionalChain(value(1), HirOptionalChainKind::Index(value(2))),
        K::OptionalChain(value(1), HirOptionalChainKind::Call(args.clone())),
        K::NonNull(value(1), HirNonNullKind::Value),
        K::NonNull(value(1), HirNonNullKind::Member(name)),
        K::NonNull(value(1), HirNonNullKind::Index(value(2))),
        K::NonNull(value(1), HirNonNullKind::Call(args)),
        K::Ref(HirRefKind::Shared, value(1)),
        K::Ref(HirRefKind::Mutable, value(1)),
        K::Marked {
            marker: HirArgMarker::Copy,
            expr: value(1),
        },
        K::ConversionAssign {
            target: value(1),
            source: value(2),
            recovery: Some(value(3)),
            params: vec![name],
        },
        K::CopyInto {
            target: value(1),
            value: value(2),
        },
        K::SinkInto {
            sink: value(1),
            item: value(2),
        },
        K::Format {
            value: value(1),
            spec: name,
        },
        K::Route {
            route: name,
            opener: Some(value(1)),
        },
        K::Gradient {
            call: value(1),
            selected_arguments: vec![*value(2)],
        },
        K::ShapedCompare(ShapedCompare {
            op: ShapedCompareOp::AboveEq,
            ty: ShapedCompareType {
                family: ShapedFamily::Vector,
                element: TypeId(0),
                shape,
            },
            operands: ShapedCompareOperands::ScalarShape {
                left: value(1),
                right: value(2),
            },
        }),
    ] {
        let original = expr(0, kind);
        let wire = encode_hir_expression(&original, &symbols).expect("encode expression");
        let text = wire.to_string_pretty();
        let parsed = parse_text(&text).expect("parse expression text");
        assert_eq!(
            decode_hir_expression(&parsed, &mut symbols, &types).unwrap(),
            original
        );
    }
}

#[test]
fn space_map_bindings_and_marker_roundtrip_without_changing_field_map_wire() {
    let mut symbols = Interner::new();
    let source_name = symbols.intern("p");
    let row = symbols.intern("i");
    let column = symbols.intern("j");
    let types = TypeTable::new();
    let make = |space_map, coordinates| {
        expr(
            1,
            HirExpressionKind::MapFields {
                source: Box::new(expr(
                    2,
                    HirExpressionKind::Path(DefId(USER_DEF_ID_BASE + 1)),
                )),
                binder: DefId(USER_DEF_ID_BASE + 2),
                binder_name: source_name,
                additional: vec![],
                name_binding: Some((DefId(USER_DEF_ID_BASE + 3), row)),
                coordinates,
                space_map,
                conversion: None,
                authored_body: Box::new(block(vec![], None)),
                steps: vec![],
            },
        )
    };
    let field = make(false, vec![]);
    let wire = encode_hir_expression(&field, &symbols).unwrap();
    assert!(!wire.to_string_compact().contains("map-coordinates"));
    assert_eq!(
        decode_hir_expression(&wire, &mut symbols, &types).unwrap(),
        field
    );
    let space = make(true, vec![(DefId(USER_DEF_ID_BASE + 4), column)]);
    let wire = encode_hir_expression(&space, &symbols).unwrap();
    assert!(wire.to_string_compact().contains("space-map"));
    assert_eq!(
        decode_hir_expression(&wire, &mut symbols, &types).unwrap(),
        space
    );
}

#[test]
fn reverse_membership_binops_roundtrip_preserving_operand_order() {
    let mut symbols = Interner::new();
    let types = TypeTable::new();
    for (op, wire_name) in [
        (HirBinOp::Contains, "contains"),
        (HirBinOp::NotContains, "not-contains"),
    ] {
        let expr = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Binary(
                op,
                Box::new(HirExpression {
                    id: HirId(2),
                    kind: HirExpressionKind::Path(DefId(USER_DEF_ID_BASE + 1)),
                    ty: None,
                    span: Span::new(10, 12),
                }),
                Box::new(HirExpression {
                    id: HirId(3),
                    kind: HirExpressionKind::Path(DefId(USER_DEF_ID_BASE + 2)),
                    ty: None,
                    span: Span::new(15, 16),
                }),
            ),
            ty: None,
            span: Span::new(10, 16),
        };
        let wire = encode_hir_expression(&expr, &symbols).unwrap();
        assert!(
            wire.to_string_compact().contains(wire_name),
            "{wire_name} missing in {}",
            wire.to_string_compact()
        );
        let decoded = decode_hir_expression(&wire, &mut symbols, &types).unwrap();
        assert_eq!(decoded, expr);
    }
}

#[test]
fn power_glyph_marker_and_user_method_roundtrip_distinctly() {
    let mut source = Interner::new();
    let types = TypeTable::new();
    let direct_sym = source.intern("__faber_glyph_power:direct");
    let user_sym = source.intern("__faber_glyph_power");
    let mk_call = |id: u32, method: Symbol| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::MethodCall(
            Box::new(expr(
                id + 1,
                HirExpressionKind::Path(DefId(USER_DEF_ID_BASE)),
            )),
            method,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: expr(id + 2, HirExpressionKind::Literal(HirLiteral::Int(2))),
                span: Span::new(0, 1),
            }],
            None,
        ),
        ty: None,
        span: Span::new(0, 2),
    };
    let direct_wire = encode_hir_expression(&mk_call(1, direct_sym), &source).unwrap();
    let user_wire = encode_hir_expression(&mk_call(1, user_sym), &source).unwrap();
    assert_ne!(
        direct_wire.to_string_compact(),
        user_wire.to_string_compact()
    );

    let mut dest = Interner::new();
    let direct_decoded = decode_hir_expression(&direct_wire, &mut dest, &types).unwrap();
    let user_decoded = decode_hir_expression(&user_wire, &mut dest, &types).unwrap();
    let HirExpressionKind::MethodCall(_, direct_name, _, _, _) = &direct_decoded.kind else {
        panic!("expected MethodCall for direct power glyph");
    };
    let HirExpressionKind::MethodCall(_, user_name, _, _, _) = &user_decoded.kind else {
        panic!("expected MethodCall for user method");
    };
    assert_eq!(dest.resolve(*direct_name), "__faber_glyph_power:direct");
    assert_eq!(dest.resolve(*user_name), "__faber_glyph_power");
}
