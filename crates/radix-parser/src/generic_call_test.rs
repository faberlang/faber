//! Parser coverage for explicit call-site type arguments.

use crate::test_support::parse_ok_la;
use radix_syntax::{ExprKind, IfBody, StmtKind, TypeExprKind};

fn first_call_expr(result: &crate::ParseResult) -> &radix_syntax::CallExpr {
    let program = result.program.as_ref().expect("program");
    let stmt = program.statements.last().expect("statement");
    let StmtKind::Incipit(entry) = &stmt.kind else {
        panic!("expected incipit");
    };
    let IfBody::Block(block) = &entry.body else {
        panic!("expected block body");
    };
    let StmtKind::Var(var) = &block.statements[0].kind else {
        panic!("expected var decl");
    };
    let init = var.init.as_ref().expect("initializer");
    let ExprKind::Call(call) = &init.kind else {
        panic!("expected call expression, got {:?}", init.kind);
    };
    call
}

fn generic_arg_type(arg: &radix_syntax::GenericArgExpr) -> &radix_syntax::TypeExpr {
    match arg {
        radix_syntax::GenericArgExpr::Type(ty) => ty,
        other => panic!("expected type generic argument, got {other:?}"),
    }
}

#[test]
fn parses_explicit_type_args_on_direct_call() {
    let result = parse_ok_la(
        r#"incipit {
    sit textus x ← id<textus>("salve")
}"#,
    );
    let call = first_call_expr(&result);
    assert_eq!(call.type_args.len(), 1);
    assert!(matches!(
        generic_arg_type(&call.type_args[0]).kind,
        TypeExprKind::Named(_, _)
    ));
}

#[test]
fn parses_explicit_type_args_on_member_call() {
    let result = parse_ok_la(
        r#"incipit {
    sit textus x ← module.f<textus>("x")
}"#,
    );
    let call = first_call_expr(&result);
    assert_eq!(call.type_args.len(), 1);
    let ExprKind::Member(member) = &call.callee.kind else {
        panic!("expected member callee");
    };
    assert!(matches!(member.object.kind, ExprKind::Ident(_)));
}

#[test]
fn parses_explicit_type_args_on_keyword_import_alias_method_call() {
    let result = parse_ok_la(
        r#"incipit {
    sit textus x ← solum.lege<textus>("x")
}"#,
    );
    let call = first_call_expr(&result);
    assert_eq!(call.type_args.len(), 1);
    let ExprKind::Member(member) = &call.callee.kind else {
        panic!("expected member callee");
    };
    assert!(matches!(member.object.kind, ExprKind::Ident(_)));
}

#[test]
fn parses_explicit_type_args_on_receiver_method_call() {
    let result = parse_ok_la(
        r"incipit {
    sit lista<b8> frame ← receiver.method<lista<b8>>()
}",
    );
    let call = first_call_expr(&result);
    assert_eq!(call.type_args.len(), 1);
    let ExprKind::Member(member) = &call.callee.kind else {
        panic!("expected member callee");
    };
    assert!(matches!(member.object.kind, ExprKind::Ident(_)));
}

#[test]
fn comparison_expression_still_parses_as_binary() {
    let result = crate::test_support::parse_recovering_ascii_comparison_la(
        r"incipit {
    sit bivalens ok ← a < b
}",
    );
    let program = result.program.as_ref().expect("program");
    let stmt = program.statements.last().expect("statement");
    let StmtKind::Incipit(entry) = &stmt.kind else {
        panic!("expected incipit");
    };
    let IfBody::Block(block) = &entry.body else {
        panic!("expected block body");
    };
    let StmtKind::Var(var) = &block.statements[0].kind else {
        panic!("expected var decl");
    };
    let init = var.init.as_ref().expect("initializer");
    assert!(matches!(init.kind, ExprKind::Binary(_)));
}

#[test]
fn parses_multiple_type_args_on_direct_call() {
    let result = parse_ok_la(
        r"incipit {
    sit bivalens ok ← convert<numerus, textus>(42)
}",
    );
    let call = first_call_expr(&result);
    assert_eq!(call.type_args.len(), 2);
    assert!(matches!(
        generic_arg_type(&call.type_args[0]).kind,
        TypeExprKind::Named(_, _)
    ));
    assert!(matches!(
        generic_arg_type(&call.type_args[1]).kind,
        TypeExprKind::Named(_, _)
    ));
}

fn size_lift(arg: &radix_syntax::GenericArgExpr) -> &radix_syntax::LiftExtent {
    let radix_syntax::GenericArgExpr::Size(radix_syntax::FiguraExpr::Lift(lift)) = arg else {
        panic!("expected a marked size argument, got {arg:?}");
    };
    lift
}

#[test]
fn parses_natural_type_args_on_direct_call() {
    // gradus nn.fab: `return linear_from_raw<size 2, size 2, size 2>(raw_x, raw_w, raw_b)`
    // PARSE030.expected_expression when call-site typeArguments rejected NATURAL.
    let result = parse_ok_la(
        r"incipit {
    sit _ x ← linear_from_raw<magnitudo 2, magnitudo 2, magnitudo 2>(a, b, c)
}",
    );
    let call = first_call_expr(&result);
    assert_eq!(call.type_args.len(), 3);
    for arg in &call.type_args {
        assert!(matches!(
            size_lift(arg),
            radix_syntax::LiftExtent::Literal(2)
        ));
    }
}

#[test]
fn parses_whole_shape_after_the_size_marker() {
    let result = parse_ok_la(
        r"incipit {
    sit _ x ← construe<numerus, magnitudo [2, 3]>(data)
}",
    );
    let call = first_call_expr(&result);
    assert_eq!(call.type_args.len(), 2);
    assert!(matches!(
        generic_arg_type(&call.type_args[0]).kind,
        TypeExprKind::Named(_, _)
    ));
    let radix_syntax::LiftExtent::Shape(dims) = size_lift(&call.type_args[1]) else {
        panic!("expected a shape operand");
    };
    assert_eq!(dims.len(), 2);
    assert!(matches!(dims[0], radix_syntax::FiguraExpr::Literal(2)));
    assert!(matches!(dims[1], radix_syntax::FiguraExpr::Literal(3)));
}

#[test]
fn parses_the_empty_and_single_dimension_shapes() {
    let result = parse_ok_la(
        r"incipit {
    sit _ x ← construe<magnitudo [4]>(data)
}",
    );
    let call = first_call_expr(&result);
    let radix_syntax::LiftExtent::Shape(dims) = size_lift(&call.type_args[0]) else {
        panic!("expected a shape operand");
    };
    assert_eq!(dims.len(), 1);

    let result = parse_ok_la(
        r"incipit {
    sit _ x ← construe<magnitudo []>(data)
}",
    );
    let call = first_call_expr(&result);
    let radix_syntax::LiftExtent::Shape(dims) = size_lift(&call.type_args[0]) else {
        panic!("expected a shape operand");
    };
    assert!(dims.is_empty());
}

#[test]
fn parses_a_size_name_operand_beside_a_type() {
    let result = parse_ok_la(
        r"incipit {
    sit _ x ← mk<numerus, magnitudo n>(data)
}",
    );
    let call = first_call_expr(&result);
    assert!(matches!(
        size_lift(&call.type_args[1]),
        radix_syntax::LiftExtent::Name(_)
    ));
}

#[test]
fn parsers_call_without_type_args_has_empty_type_args() {
    let result = parse_ok_la(
        r#"incipit {
    sit textus x ← greet("salve")
}"#,
    );
    let call = first_call_expr(&result);
    assert!(call.type_args.is_empty());
}

#[test]
fn parses_double_less_than_as_comparison_not_broken_type_args() {
    // Regression: shift must not be parsed as call-site type arguments.
    let result = parse_ok_la(
        r"incipit {
    sit numerus x ← a ⇐ 2
}",
    );
    let program = result.program.as_ref().expect("program");
    let stmt = program.statements.last().expect("statement");
    let StmtKind::Incipit(entry) = &stmt.kind else {
        panic!("expected incipit")
    };
    let IfBody::Block(block) = &entry.body else {
        panic!("expected block body")
    };
    let StmtKind::Var(var) = &block.statements[0].kind else {
        panic!("expected var decl")
    };
    let init = var.init.as_ref().expect("initializer");
    assert!(matches!(init.kind, ExprKind::Binary(_)));
}

#[test]
fn contextual_via_name_remains_a_generic_argument() {
    let result = parse_ok_la(
        r"incipit {
    sit _ x ← receiver.method<via, magnitudo n>(data)
}",
    );
    let call = first_call_expr(&result);
    assert_eq!(call.type_args.len(), 2);
    assert!(matches!(
        generic_arg_type(&call.type_args[0]).kind,
        TypeExprKind::Named(_, _)
    ));
    assert!(matches!(
        size_lift(&call.type_args[1]),
        radix_syntax::LiftExtent::Name(_)
    ));
}

#[test]
fn generic_call_conversion_keeps_via_on_conversion() {
    let result = parse_ok_la("sit _ x ← f<numerus, magnitudo 2>(value) ↦ u32 via hex");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected var declaration");
    };
    let ExprKind::Conversio(conversion) = &var.init.as_ref().expect("initializer").kind else {
        panic!("expected conversion");
    };
    let ExprKind::Call(call) = &conversion.expr.kind else {
        panic!("expected generic call as conversion operand");
    };
    assert_eq!(call.type_args.len(), 2);
    let via = conversion.via.as_ref().expect("conversion hint");
    assert_eq!(result.interner.resolve(via.word.name), "hex");
}

#[test]
fn generic_call_conversion_assignment_keeps_via_on_assignment() {
    let result = parse_ok_la("sit u32 x ↤ f<numerus, magnitudo 2>(value) via hex");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected var declaration");
    };
    let ExprKind::Assign(assignment) = &var.init.as_ref().expect("initializer").kind else {
        panic!("expected conversion assignment");
    };
    let ExprKind::Call(call) = &assignment.value.kind else {
        panic!("expected generic call as conversion operand");
    };
    assert_eq!(call.type_args.len(), 2);
    let via = assignment.via.as_ref().expect("conversion hint");
    assert_eq!(result.interner.resolve(via.word.name), "hex");
}

#[test]
fn generic_call_shaped_conversion_arrows_remain_rejected() {
    // The shaped arrows are not admitted yet, including after generic calls.
    for source in [
        "sit _ x ← f<numerus, magnitudo 2>(value) ↠ u32 via hex",
        "sit u32 x ↞ f<numerus, magnitudo 2>(value) via hex",
        "x ↞ receiver.f<numerus>(value) via hex",
    ] {
        let result = crate::test_support::parse_program_la(source);
        assert!(!result.success(), "unexpectedly admitted: {source}");
    }
}

#[test]
fn generic_call_followed_by_via_on_next_line_is_a_separate_call() {
    let result = parse_ok_la("sit _ x ← f<via, magnitudo 2>(value)\nvia(x)");
    let program = result.program.as_ref().expect("program");
    assert_eq!(program.statements.len(), 2);
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected variable declaration");
    };
    let ExprKind::Call(call) = &var.init.as_ref().expect("initializer").kind else {
        panic!("expected generic call");
    };
    assert_eq!(call.type_args.len(), 2);
    assert!(matches!(
        generic_arg_type(&call.type_args[0]).kind,
        TypeExprKind::Named(_, _)
    ));
    let StmtKind::Expr(stmt) = &program.statements[1].kind else {
        panic!("expected separate expression statement");
    };
    let ExprKind::Call(next_call) = &stmt.expr.kind else {
        panic!("expected separate call");
    };
    let ExprKind::Ident(name) = &next_call.callee.kind else {
        panic!("expected identifier callee");
    };
    assert_eq!(result.interner.resolve(name.name), "via");
}
