use super::*;
use radix_hir::*;
use radix_lexer::Span;

fn expr(id: u32) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(u64::from(id))),
        ty: None,
        span: Span {
            start: id,
            end: id + 1,
        },
    }
}
fn encode_expr(v: &HirExpression) -> Result<Sexp, HirArtifactError> {
    match v.kind {
        HirExpressionKind::Literal(HirLiteral::Int(n)) => Ok(node(
            "test-expr",
            [
                encode_u64(v.id.0.into()),
                encode_i128(n.into()),
                encode_span(v.span),
            ],
        )),
        _ => Err(invalid("unsupported test expression")),
    }
}
fn decode_expr(v: &Sexp, _: &mut Interner) -> Result<HirExpression, HirArtifactError> {
    let a = children(v, "test-expr", 3)?;
    Ok(HirExpression {
        id: HirId(index_number(&a[0])?),
        kind: HirExpressionKind::Literal(HirLiteral::Int(
            u64::try_from(decode_i128(&a[1])?).map_err(|_| invalid("overflow"))?,
        )),
        ty: None,
        span: decode_span(&a[2])?,
    })
}
fn statement(id: u32, kind: HirStatementKind) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind,
        span: Span {
            start: id,
            end: id + 1,
        },
    }
}
#[test]
fn body_codec_round_trip_and_rejects_malformed_nested_nodes() {
    let mut symbols = Interner::new();
    let name = symbols.intern("counter");
    let span = Span { start: 0, end: 50 };
    let nested = HirBlock {
        statements: vec![
            statement(5, HirStatementKind::Return(Some(expr(6)))),
            statement(7, HirStatementKind::Continue(None)),
        ],
        expr: None,
        span,
        discipline: radix_syntax::DoDiscipline {
            pure: true,
            readonly: false,
            r#static: true,
        },
        breakable: Some(HirBreakableKind::DoBatch),
        end: Some(HirBlockEnd {
            id: HirSourceAnchorId(9),
            span,
        }),
    };
    let body = HirBlock {
        statements: vec![
            statement(
                1,
                HirStatementKind::Local(HirLocal {
                    def_id: DefId(USER_DEF_ID_BASE + 1),
                    name,
                    ty: Some(TypeId(3)),
                    init: Some(expr(2)),
                    mutable: true,
                    is_await: true,
                    runtime_provided: false,
                    await_store: Some(HirStoreSite {
                        kind: HirStoreKind::AwaitBinding,
                        slot: Some(name),
                        inferred_from: Some(span),
                        inferred_text: Some("source".into()),
                    }),
                    size: HirLocalSize::Runtime,
                }),
            ),
            statement(
                3,
                HirStatementKind::Guard(HirGuard {
                    clauses: vec![HirGuardClause {
                        cond: expr(4),
                        body: nested,
                        span,
                    }],
                }),
            ),
            statement(
                8,
                HirStatementKind::IncDec(HirIncDec {
                    target: expr(10),
                    op: HirIncDecOp::Dec,
                }),
            ),
        ],
        expr: Some(Box::new(expr(11))),
        span,
        discipline: Default::default(),
        breakable: Some(HirBreakableKind::Do),
        end: None,
    };
    let wire = encode_hir_block(&body, &symbols, &encode_expr).unwrap();
    let decoded = decode_hir_block(&wire, &mut symbols, &decode_expr).unwrap();
    assert_eq!(decoded, body);
    let mut other = Interner::new();
    other.intern("unrelated");
    let remapped = decode_hir_block(&wire, &mut other, &decode_expr).unwrap();
    assert_eq!(
        encode_hir_block(&remapped, &other, &encode_expr).unwrap(),
        wire
    );
    let Sexp::List(mut block) = wire.clone() else {
        panic!()
    };
    let Sexp::List(ref mut statements) = block[1] else {
        panic!()
    };
    let Sexp::List(ref mut guard_stmt) = statements[2] else {
        panic!()
    };
    let Sexp::List(ref mut guard) = guard_stmt[3] else {
        panic!()
    };
    let Sexp::List(ref mut clause) = guard[1] else {
        panic!()
    };
    clause[2] = node("block", []);
    assert!(matches!(
        decode_hir_block(&Sexp::List(block), &mut symbols, &decode_expr),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));
    let Sexp::List(mut block) = wire else {
        panic!()
    };
    let Sexp::List(ref mut statements) = block[1] else {
        panic!()
    };
    let Sexp::List(ref mut guard_stmt) = statements[2] else {
        panic!()
    };
    let Sexp::List(ref mut guard) = guard_stmt[3] else {
        panic!()
    };
    let Sexp::List(ref mut clause) = guard[1] else {
        panic!()
    };
    let Sexp::List(ref mut nested) = clause[2] else {
        panic!()
    };
    let Sexp::List(ref mut nested_statements) = nested[1] else {
        panic!()
    };
    nested_statements[1] = node("statement", []);
    assert!(matches!(
        decode_hir_block(&Sexp::List(block), &mut symbols, &decode_expr),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));
}

#[test]
fn body_codec_statement_variants_and_empty_blocks() {
    let mut symbols = Interner::new();
    let span = Span { start: 0, end: 1 };
    let kinds = vec![
        HirStatementKind::Expr(expr(1)),
        HirStatementKind::Return(None),
        HirStatementKind::ReturnThread(Some(expr(2))),
        HirStatementKind::ReturnThread(None),
        HirStatementKind::ReduceNext(expr(3)),
        HirStatementKind::ReduceStop,
        HirStatementKind::UnsupportedReduceStop,
        HirStatementKind::Break(None),
        HirStatementKind::Continue(None),
        HirStatementKind::Pass,
        HirStatementKind::IncDec(HirIncDec {
            target: expr(4),
            op: HirIncDecOp::Inc,
        }),
        HirStatementKind::Guard(HirGuard { clauses: vec![] }),
    ];
    let body = HirBlock::simple(
        kinds
            .into_iter()
            .enumerate()
            .map(|(id, kind)| statement(20 + id as u32, kind))
            .collect(),
        None,
        span,
    );
    let wire = encode_hir_block(&body, &symbols, &encode_expr).unwrap();
    assert_eq!(
        decode_hir_block(&wire, &mut symbols, &decode_expr).unwrap(),
        body
    );
    let empty = HirBlock::simple(vec![], None, span);
    let wire = encode_hir_block(&empty, &symbols, &encode_expr).unwrap();
    assert_eq!(
        decode_hir_block(&wire, &mut symbols, &decode_expr).unwrap(),
        empty
    );
}

#[test]
fn body_codec_rejects_retired_loop_breakable_tags() {
    let mut symbols = Interner::new();
    let span = Span { start: 0, end: 1 };
    let mut base = HirBlock::simple(vec![], None, span);
    base.breakable = Some(HirBreakableKind::DoBatch);
    let wire = encode_hir_block(&base, &symbols, &encode_expr).unwrap();

    for retired in ["all-loop", "batch-loop", "device-loop", "eligible-loop"] {
        let mut tampered = wire.clone();
        let Sexp::List(ref mut parts) = tampered else {
            panic!()
        };
        parts[5] = Sexp::Symbol(retired.into());
        assert!(matches!(
            decode_hir_block(&tampered, &mut symbols, &decode_expr),
            Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
        ));
    }
}

#[test]
fn body_codec_round_trips_targeted_jumps_and_rejects_empty_coords() {
    let mut symbols = Interner::new();
    let row = symbols.intern("row");
    let col = symbols.intern("col");
    let span = Span { start: 0, end: 1 };
    let targets = [
        HirControlTarget {
            coordinates: vec![
                (DefId(USER_DEF_ID_BASE + 1), row),
                (DefId(USER_DEF_ID_BASE + 2), col),
            ],
            target_id: Some(ControlTargetId::Sequential(HirId(7), 2)),
        },
        HirControlTarget {
            coordinates: vec![(DefId(USER_DEF_ID_BASE + 3), row)],
            target_id: Some(ControlTargetId::Lane(HirId(8))),
        },
        HirControlTarget {
            coordinates: vec![(DefId(USER_DEF_ID_BASE + 4), col)],
            target_id: Some(ControlTargetId::Breakable(HirId(9))),
        },
        HirControlTarget {
            coordinates: vec![(DefId(USER_DEF_ID_BASE + 5), row)],
            target_id: None,
        },
    ];
    let stmts = vec![
        statement(10, HirStatementKind::Break(None)),
        statement(11, HirStatementKind::Continue(None)),
        statement(12, HirStatementKind::Break(Some(targets[0].clone()))),
        statement(13, HirStatementKind::Continue(Some(targets[1].clone()))),
        statement(14, HirStatementKind::Break(Some(targets[2].clone()))),
        statement(15, HirStatementKind::Continue(Some(targets[3].clone()))),
    ];
    let body = HirBlock::simple(stmts, None, span);
    let wire = encode_hir_block(&body, &symbols, &encode_expr).expect("encode targeted jumps");
    let decoded =
        decode_hir_block(&wire, &mut symbols, &decode_expr).expect("decode targeted jumps");
    assert_eq!(decoded, body);

    let empty_target = HirBlock::simple(
        vec![statement(
            20,
            HirStatementKind::Break(Some(HirControlTarget {
                coordinates: vec![],
                target_id: None,
            })),
        )],
        None,
        span,
    );
    let empty_wire = encode_hir_block(&empty_target, &symbols, &encode_expr).expect("encode empty");
    assert!(matches!(
        decode_hir_block(&empty_wire, &mut symbols, &decode_expr),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));
}
