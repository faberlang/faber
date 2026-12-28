use super::*;

#[test]
fn via_slot_types_preserve_words_and_parameter_identity() {
    let ident = Ident {
        name: Symbol(7),
        span: Span::new(3, 8),
    };
    let reduction = ReductionOperator::Param(ident.clone());
    let sort = SortOrder::Param(ident);
    for name in [
        match reduction {
            ReductionOperator::Param(name) => name,
            _ => panic!(),
        },
        match sort {
            SortOrder::Param(name) => name,
            _ => panic!(),
        },
    ] {
        assert_eq!(name.name, Symbol(7));
        assert_eq!(name.span, Span::new(3, 8));
    }
    assert!(matches!(
        ReductionOperator::Word(ReduceOp::Sum),
        ReductionOperator::Word(ReduceOp::Sum)
    ));
    assert!(matches!(
        SortOrder::Word(SortDirection::Descending),
        SortOrder::Word(SortDirection::Descending)
    ));
}

#[test]
fn field_map_shape_retains_coordinate_clause_presence_and_binder_order() {
    let ident = |n| Ident {
        name: Symbol(n),
        span: Span::new(n, n + 1),
    };
    let mut map = MapExpr {
        sources: vec![],
        apud: None,
        binders: vec![ident(1), ident(2)],
        conversion: None,
        body: BlockStmt {
            statements: vec![],
            end_trivia: vec![],
            opener_comment: None,
            span: Span::new(4, 6),
        },
    };
    assert!(map.apud.is_none());
    map.apud = Some(vec![]);
    assert!(matches!(&map.apud, Some(names) if names.is_empty()));
    assert_eq!(map.binders[0].name, Symbol(1));
    assert_eq!(map.binders[1].name, Symbol(2));
}

#[test]
fn callable_posture_queries_cover_all_combinations() {
    const CASES: [(CallablePosture, bool, bool); 4] = [
        (CallablePosture::SyncFinite, false, false),
        (CallablePosture::AsyncFinite, true, false),
        (CallablePosture::SyncStream, false, true),
        (CallablePosture::AsyncStream, true, true),
    ];
    const ASYNC_STREAM: bool = CallablePosture::AsyncStream.is_async();
    const STREAM: bool = CallablePosture::AsyncStream.is_stream();
    assert!(ASYNC_STREAM && STREAM);
    for (posture, asynchronous, stream) in CASES {
        assert_eq!(posture.is_async(), asynchronous);
        assert_eq!(posture.is_stream(), stream);
    }
}

#[test]
fn break_and_continue_carry_optional_multi_coordinate_targets() {
    let row = Ident {
        name: Symbol(1),
        span: Span::new(10, 13),
    };
    let col = Ident {
        name: Symbol(2),
        span: Span::new(15, 18),
    };
    let unlabeled_break = BreakStmt {
        span: Span::new(0, 5),
        target: None,
    };
    let targeted_break = BreakStmt {
        span: Span::new(0, 20),
        target: Some(vec![row.clone(), col.clone()]),
    };
    assert_eq!(targeted_break.clone(), targeted_break);
    assert_ne!(unlabeled_break, targeted_break);

    let unlabeled_continue = ContinueStmt {
        span: Span::new(25, 33),
        target: None,
    };
    let targeted_continue = ContinueStmt {
        span: Span::new(25, 45),
        target: Some(vec![row, col]),
    };
    assert_eq!(targeted_continue.clone(), targeted_continue);
    assert_ne!(unlabeled_continue, targeted_continue);
}
