use super::program_needs_frame_types;
use radix_lexer::{Interner, Span};
use radix_syntax::{
    BinOp, BinaryExpr, EntryStmt, Expr, ExprKind, ExprStmt, Ident, IfBody, Literal,
    MAX_VISIT_DEPTH, MemberExpr, Program, Stmt, StmtKind,
};

/// Left-nested `1 + (1 + (…))` spine; its deepest leaf is `depth` nodes down.
fn deep_spine(depth: usize) -> Expr {
    let mut expr = Expr {
        id: 0,
        kind: ExprKind::Literal(Literal::Int(1)),
        span: Span::default(),
    };
    for i in 0..depth {
        let id = u32::try_from(i).unwrap_or(u32::MAX);
        expr = Expr {
            id,
            kind: ExprKind::Binary(BinaryExpr {
                op: BinOp::Add,
                lhs: Box::new(expr),
                rhs: Box::new(Expr {
                    id,
                    kind: ExprKind::Literal(Literal::Int(1)),
                    span: Span::default(),
                }),
            }),
            span: Span::default(),
        };
    }
    expr
}

fn program_with(expr: Expr) -> Program {
    Program {
        statements: vec![Stmt {
            id: 0,
            kind: StmtKind::Expr(ExprStmt {
                expr: Box::new(expr),
            }),
            span: Span::default(),
            annotations: Vec::new(),
            leading_trivia: Vec::new(),
            trailing_comment: None,
        }],
        span: Span::default(),
        shaped_operator_spans: Vec::new(),
        end_trivia: Vec::new(),
        region: None,
    }
}

#[test]
fn shallow_program_without_frame_use_registers_nothing() {
    let interner = Interner::new();
    let program = program_with(Expr {
        id: 0,
        kind: ExprKind::Literal(Literal::Int(1)),
        span: Span::default(),
    });
    assert!(!program_needs_frame_types(&program, &interner, None));
}

#[test]
fn scan_fails_closed_when_the_walker_stops() {
    let interner = Interner::new();
    let program = program_with(deep_spine(MAX_VISIT_DEPTH + 8));
    assert!(
        program_needs_frame_types(&program, &interner, None),
        "an incomplete scan must register the builtins rather than report no frame use"
    );
}

#[test]
fn frame_member_only_in_entrypoint_exit_is_a_use() {
    let mut interner = Interner::new();
    let exitus = Expr {
        id: 0,
        kind: ExprKind::Member(MemberExpr {
            size_projection: None,
            object: Box::new(Expr {
                id: 0,
                kind: ExprKind::Literal(Literal::Int(1)),
                span: Span::default(),
            }),
            member: Ident {
                name: interner.intern("meus"),
                span: Span::default(),
            },
        }),
        span: Span::default(),
    };
    let body = Stmt {
        id: 0,
        kind: StmtKind::Expr(ExprStmt {
            expr: Box::new(Expr {
                id: 0,
                kind: ExprKind::Literal(Literal::Int(1)),
                span: Span::default(),
            }),
        }),
        span: Span::default(),
        annotations: Vec::new(),
        leading_trivia: Vec::new(),
        trailing_comment: None,
    };
    let program = Program {
        statements: vec![Stmt {
            id: 0,
            kind: StmtKind::Entry(EntryStmt {
                is_async: false,
                body: IfBody::Then(Box::new(body)),
                args: None,
                exitus: Some(Box::new(exitus)),
            }),
            span: Span::default(),
            annotations: Vec::new(),
            leading_trivia: Vec::new(),
            trailing_comment: None,
        }],
        span: Span::default(),
        shaped_operator_spans: Vec::new(),
        end_trivia: Vec::new(),
        region: None,
    };
    assert!(
        program_needs_frame_types(&program, &interner, None),
        "a frame member reachable only through the entry exitus must register the builtins"
    );
}

#[test]
fn frame_type_annotation_registers_builtins_without_a_frame_member_call() {
    let source = "genus ResourceBox {\n    sit sermo lease\n}\n";
    let mut parsed = radix_parser::parse(crate::test_support::lex_latin(source));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.take().expect("program");
    assert!(
        program_needs_frame_types(&program, &parsed.interner, None),
        "a frame type annotation must register compiler-owned frame definitions"
    );
}

#[test]
fn registered_frame_identities_do_not_inject_an_unused_frame_preamble() {
    let mut parsed = radix_parser::parse(crate::test_support::lex_latin("print(1)\n"));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.take().expect("program");
    let mut types = crate::TypeTable::new();
    let mut resolver = crate::Resolver::new();
    let mut interner = parsed.interner;

    // Imported interfaces can register frame identities for remapping private
    // channel fields, without making those types a source-level dependency.
    super::register(&mut resolver, &mut types, &mut interner);
    let frame_defs = [
        super::scrinium_def_id(&resolver),
        super::status_def_id(&resolver),
        super::sermo_def_id(&resolver),
        super::meus_def_id(&resolver),
        super::tuus_def_id(&resolver),
    ];
    let mut items = Vec::new();

    crate::builtins::inject_hir_items(
        &mut items,
        &program,
        &mut resolver,
        &mut types,
        &mut interner,
        None,
    );

    assert!(
        frame_defs
            .into_iter()
            .flatten()
            .all(|def_id| items.iter().all(|item| item.def_id != def_id)),
        "interface-only frame registration must not inject frame HIR items"
    );
}

#[test]
fn norma_db_import_registers_frame_types_for_resource_ownership() {
    let mut parsed = radix_parser::parse(crate::test_support::lex_latin(
        "importa ex \"norma:db\" db\n",
    ));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.take().expect("program");
    assert_eq!(
        program.statements.iter().find_map(|stmt| match &stmt.kind {
            radix_syntax::StmtKind::Import(import) => Some(parsed.interner.resolve(import.path)),
            _ => None,
        }),
        Some("norma:db"),
        "the source import should be visible to the frame-use scanner"
    );
    assert!(
        program_needs_frame_types(&program, &parsed.interner, None),
        "the database API owns private frame leases even when source does not name `channel`"
    );
}

#[test]
fn status_variant_names_do_not_claim_import_bindings() {
    let mut types = crate::TypeTable::new();
    let mut resolver = crate::Resolver::new();
    let mut interner = Interner::new();
    let item = interner.intern("item");
    let import_def = resolver.fresh_def_id();
    resolver
        .define(crate::Symbol {
            def_id: import_def,
            name: item,
            kind: crate::SymbolKind::Module,
            ty: None,
            mutable: false,
            span: Span::default(),
        })
        .expect("module alias");

    super::register(&mut resolver, &mut types, &mut interner);

    assert_eq!(
        resolver.lookup(item),
        Some(import_def),
        "the built-in `status.item` variant must not shadow an imported module"
    );
}

#[test]
fn builtin_frame_symbols_are_defined_without_debug_assertions() {
    let mut types = crate::TypeTable::new();
    let mut resolver = crate::Resolver::new();
    let mut interner = Interner::new();

    super::register(&mut resolver, &mut types, &mut interner);

    for name in ["scrinium", "status", "sermo", "meus", "tuus"] {
        assert!(
            resolver.lookup_type(interner.intern(name)).is_some(),
            "builtin frame type must be resolvable after register"
        );
    }

    let sermo = super::sermo_def_id(&resolver);
    assert!(sermo.is_some(), "sermo builtin def id must be recorded");
    assert_eq!(
        resolver.lookup_type(interner.intern("sermo")),
        super::sermo_def_id(&resolver),
        "the sermo scope entry must agree with the recorded builtin def id"
    );
}
