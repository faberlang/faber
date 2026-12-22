//! Parser coverage for explicit call-site type arguments.

use crate::test_support::parse_ok_la;
use radix_syntax::{ExprKind, IfBody, StmtKind, TypeExprKind};

fn first_call_expr(result: &crate::ParseResult) -> &radix_syntax::CallExpr {
    let program = result.program.as_ref().expect("program");
    let stmt = program.statements.last().expect("statement");
    let StmtKind::Entry(entry) = &stmt.kind else {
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
    let StmtKind::Entry(entry) = &stmt.kind else {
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
    sit bivalens ok ← convert<signatus, textus>(42)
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
    let radix_syntax::GenericArgExpr::Size(radix_syntax::ShapeExpr::Lift(lift)) = arg else {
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
    sit _ x ← construe<signatus, magnitudo [2, 3]>(data)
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
    assert!(matches!(dims[0], radix_syntax::ShapeExpr::Literal(2)));
    assert!(matches!(dims[1], radix_syntax::ShapeExpr::Literal(3)));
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
    sit _ x ← mk<signatus, magnitudo n>(data)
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
    sit signatus x ← a ⇐ 2
}",
    );
    let program = result.program.as_ref().expect("program");
    let stmt = program.statements.last().expect("statement");
    let StmtKind::Entry(entry) = &stmt.kind else {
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
fn contextual_via_type_arguments_preserve_lookahead_boundaries() {
    for (args, expected_len) in [("via", 1), ("via, signatus", 2), ("via ∪ signatus", 1)] {
        let result = parse_ok_la(&format!("incipit {{ sit _ x ← f<{args}>(value) }}"));
        let call = first_call_expr(&result);
        assert_eq!(call.type_args.len(), expected_len, "{args}");
        let ty = generic_arg_type(&call.type_args[0]);
        let first = if args.contains('∪') {
            let TypeExprKind::Union(members) = &ty.kind else {
                panic!("expected union type in {args}");
            };
            assert_eq!(members.len(), 2);
            &members[0]
        } else {
            ty
        };
        let TypeExprKind::Named(name, _) = &first.kind else {
            panic!("expected contextual via type in {args}");
        };
        assert_eq!(result.interner.resolve(name.name), "via");
    }
}

#[test]
fn generic_call_conversion_keeps_via_on_conversion() {
    let result = parse_ok_la("sit _ x ← f<signatus, magnitudo 2>(value) ↦ u32 via hex");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected var declaration");
    };
    let ExprKind::Conversion(conversion) = &var.init.as_ref().expect("initializer").kind else {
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
    let result = parse_ok_la("sit u32 x ↤ f<signatus, magnitudo 2>(value) via hex");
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
fn shaped_conversion_preserves_generic_and_receiver_calls() {
    for (source, args, receiver) in [
        (
            "sit _ x ← f<signatus, magnitudo 2>(value) ↠ u32 via hex",
            2,
            false,
        ),
        (
            "sit u32 x ↞ f<signatus, magnitudo 2>(value) via hex",
            2,
            false,
        ),
        ("x ↞ receiver.f<signatus>(value) via hex ⊥ 0", 1, true),
    ] {
        let result = parse_ok_la(source);
        let program = result.program.unwrap();
        let expr = match &program.statements[0].kind {
            StmtKind::Var(decl) => decl.init.as_deref().unwrap(),
            StmtKind::Expr(stmt) => &stmt.expr,
            other => panic!("unexpected statement: {other:?}"),
        };
        let (operand, via, recovery, glyph) = match &expr.kind {
            ExprKind::ShapedConversion(conversion) => (
                &conversion.expr,
                &conversion.via,
                &conversion.recovery,
                conversion.operator_span,
            ),
            ExprKind::Assign(assignment) => {
                let radix_syntax::AssignOp::ShapedConversionAssign(span) = assignment.op else {
                    panic!("expected shaped assignment");
                };
                (
                    &assignment.value,
                    &assignment.via,
                    &assignment.recovery,
                    span,
                )
            }
            other => panic!("unexpected expression: {other:?}"),
        };
        let ExprKind::Call(call) = &operand.kind else {
            panic!("expected call operand");
        };
        assert_eq!(call.type_args.len(), args);
        assert_eq!(matches!(call.callee.kind, ExprKind::Member(_)), receiver);
        assert_eq!(
            result.interner.resolve(via.as_ref().unwrap().word.name),
            "hex"
        );
        assert_eq!(recovery.is_some(), receiver);
        let expected =
            crate::test_support::span_for(source, if source.contains('↠') { "↠" } else { "↞" });
        assert_eq!(glyph, expected);
        assert_eq!(program.shaped_operator_spans, [expected]);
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

#[test]
fn parses_policy_generic_params_and_ordering() {
    let result = parse_ok_la(
        r"functio a<via V>(signatus x) → signatus { redde x }
functio b<T, via V>(T x) → T { redde x }
functio c<magnitudo N, via V>(signatus x) → signatus { redde x }
functio d<T, magnitudo N, via V>(T x) → T { redde x }",
    );
    let program = result.program.as_ref().expect("program");
    assert_eq!(program.statements.len(), 4);
    let kinds_of = |index: usize| -> Vec<radix_syntax::GenericParamKind> {
        let StmtKind::Func(func) = &program.statements[index].kind else {
            panic!("expected function at {index}");
        };
        func.type_params.iter().map(|p| p.kind).collect()
    };
    assert_eq!(kinds_of(0), vec![radix_syntax::GenericParamKind::Policy]);
    assert_eq!(
        kinds_of(1),
        vec![
            radix_syntax::GenericParamKind::Type,
            radix_syntax::GenericParamKind::Policy,
        ]
    );
    assert_eq!(
        kinds_of(2),
        vec![
            radix_syntax::GenericParamKind::Size,
            radix_syntax::GenericParamKind::Policy,
        ]
    );
    assert_eq!(
        kinds_of(3),
        vec![
            radix_syntax::GenericParamKind::Type,
            radix_syntax::GenericParamKind::Size,
            radix_syntax::GenericParamKind::Policy,
        ]
    );
    let StmtKind::Func(func_a) = &program.statements[0].kind else {
        panic!("expected func a");
    };
    assert_eq!(
        func_a.type_params[0].kind,
        radix_syntax::GenericParamKind::Policy
    );
    assert!(
        func_a.type_params[0].span.start < func_a.type_params[0].span.end,
        "via param carries non-empty span"
    );
}

#[test]
fn contextual_bare_via_remains_a_type_parameter_in_declarations() {
    let result = parse_ok_la(
        r"functio a<via>(via x) → via { redde x }
functio b<via, T>(via x, T y) → via { redde x }
functio c<via = signatus>(via x) → via { redde x }",
    );
    let program = result.program.as_ref().expect("program");
    for index in 0..3 {
        let StmtKind::Func(func) = &program.statements[index].kind else {
            panic!("expected function at {index}");
        };
        assert_eq!(
            func.type_params[0].kind,
            radix_syntax::GenericParamKind::Type,
            "bare `<via>` stays an ordinary type parameter at {index}"
        );
        assert_eq!(
            result.interner.resolve(func.type_params[0].name.name),
            "via"
        );
    }
}

#[test]
fn parses_policy_generic_call_args_and_preserves_spans() {
    let result = parse_ok_la(
        r"incipit {
    sit signatus x ← f<signatus, magnitudo 4, via summa>(1)
}",
    );
    let call = first_call_expr(&result);
    assert_eq!(call.type_args.len(), 3);
    match &call.type_args[2] {
        radix_syntax::GenericArgExpr::Policy { name, span } => {
            assert_eq!(result.interner.resolve(name.name), "summa");
            assert!(
                span.start < name.span.start,
                "span covers `via` keyword and name"
            );
            assert_eq!(span.end, name.span.end);
        }
        other => panic!("expected Via call arg, got {other:?}"),
    }
}

#[test]
fn rejects_type_or_size_param_after_via_param() {
    for source in [
        "functio bad<via V, T>(T x) → T { redde x }",
        "functio bad<via V, magnitudo N>(signatus x) → signatus { redde x }",
        "functio bad<via V, fractus F>(F x) → F { redde x }",
    ] {
        crate::test_support::assert_parse_error_id_la(
            source,
            radix_diagnostics::DiagnosticId::GenericParamAfterVia,
        );
    }
}

#[test]
fn parses_via_param_default_as_bare_member() {
    for source in [
        "functio a<via V = summa>(signatus x) → signatus { redde x }",
        "functio b<T, via V = summa>(T x) → T { redde x }",
        "functio c<magnitudo N, via V = summa>(signatus x) → signatus { redde x }",
    ] {
        let result = parse_ok_la(source);
        let program = result.program.as_ref().expect("program");
        let radix_syntax::StmtKind::Func(func) = &program.statements[0].kind else {
            panic!("expected function declaration");
        };
        let param = func.type_params.last().expect("policy param");
        assert_eq!(param.kind, radix_syntax::GenericParamKind::Policy);
        match param.default.as_ref().expect("default") {
            radix_syntax::GenericParamDefault::Policy(member, span) => {
                assert_eq!(
                    crate::test_support::symbol_name(&result, member.name),
                    "summa"
                );
                assert_eq!(*span, member.span);
            }
            other => panic!("expected policy default, got {other:?}"),
        }
    }
}

#[test]
fn parses_via_param_domain_as_named_enum_or_member_list() {
    let named = parse_ok_la("functio a<via V ∈ Strategy>(signatus x) → signatus { redde x }");
    let program = named.program.as_ref().expect("program");
    let radix_syntax::StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function declaration");
    };
    let param = func.type_params.last().expect("policy param");
    match param.domain.as_ref().expect("domain") {
        radix_syntax::TypeParamDomain::Named(ident) => assert_eq!(
            crate::test_support::symbol_name(&named, ident.name),
            "Strategy"
        ),
        other => panic!("expected named domain, got {other:?}"),
    }

    let list = parse_ok_la("functio b<via V ∈ [par, impar]>(signatus x) → signatus { redde x }");
    let program = list.program.as_ref().expect("program");
    let radix_syntax::StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function declaration");
    };
    let param = func.type_params.last().expect("policy param");
    match param.domain.as_ref().expect("domain") {
        radix_syntax::TypeParamDomain::Members(members) => {
            let names: Vec<_> = members
                .iter()
                .map(|member| crate::test_support::symbol_name(&list, member.name))
                .collect();
            assert_eq!(names, vec!["par", "impar"]);
        }
        other => panic!("expected member-list domain, got {other:?}"),
    }

    let defaulted =
        parse_ok_la("functio c<via V ∈ [par, impar] = par>(signatus x) → signatus { redde x }");
    let program = defaulted.program.as_ref().expect("program");
    let radix_syntax::StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function declaration");
    };
    let param = func.type_params.last().expect("policy param");
    assert!(param.domain.is_some());
    match param.default.as_ref().expect("default") {
        radix_syntax::GenericParamDefault::Policy(member, _) => assert_eq!(
            crate::test_support::symbol_name(&defaulted, member.name),
            "par"
        ),
        other => panic!("expected policy default, got {other:?}"),
    }
}

#[test]
fn rejects_non_member_via_param_defaults() {
    crate::test_support::assert_parse_error_id_la(
        "functio bad<via V = 42>(signatus x) → signatus { redde x }",
        radix_diagnostics::DiagnosticId::GenericDefaultWrongClass,
    );
    crate::test_support::assert_parse_error_id_la(
        "functio bad<via V = >(signatus x) → signatus { redde x }",
        radix_diagnostics::DiagnosticId::GenericDefaultMissingValue,
    );
}

#[test]
fn rejects_non_trailing_default_after_via_default() {
    crate::test_support::assert_parse_error_id_la(
        "functio bad<T, via V = summa, via W>(T x) → T { redde x }",
        radix_diagnostics::DiagnosticId::GenericDefaultNotTrailing,
    );
}

#[test]
fn rejects_trailing_via_policy_after_call_while_preserving_conversion_and_next_line() {
    for source in [
        "incipit { sit signatus x ← f(1) via summa }",
        "incipit { sit signatus x ← receiver.method(1) via max }",
    ] {
        crate::test_support::assert_parse_error_id_la(
            source,
            radix_diagnostics::DiagnosticId::CallTrailingViaPolicy,
        );
    }
    // Conversion `via` clauses around policy-generic calls still parse cleanly.
    let conv = parse_ok_la("sit u32 x ↤ f<via summa>(v) via le");
    let program = conv.program.as_ref().expect("program");
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected var declaration");
    };
    let ExprKind::Assign(assign) = &var.init.as_ref().expect("init").kind else {
        panic!("expected conversion assignment");
    };
    let ExprKind::Call(call) = &assign.value.kind else {
        panic!("expected call");
    };
    assert!(matches!(
        call.type_args.as_slice(),
        [radix_syntax::GenericArgExpr::Policy { .. }]
    ));
    assert_eq!(
        conv.interner
            .resolve(assign.via.as_ref().expect("via").word.name),
        "le"
    );
    // Next-line `via` as an ordinary identifier statement is unaffected.
    let next_line = parse_ok_la("incipit {\n    f(1)\n    via ← 2\n}");
    assert!(next_line.success());
}

#[test]
fn indexed_method_policy_and_axis_are_preserved() {
    for policy in ["summa", "factum", "maxima", "minima", "V"] {
        let source = format!("incipit {{ sit _ x ← dst.scatter<via {policy}>(axis 1, ids, src) }}");
        let result = parse_ok_la(&source);
        let call = first_call_expr(&result);
        assert!(matches!(&call.callee.kind, ExprKind::Member(_)));
        assert!(
            matches!(call.type_args.as_slice(), [radix_syntax::GenericArgExpr::Policy { name, .. }] if result.interner.resolve(name.name) == policy)
        );
        assert_eq!(call.args.len(), 3);
        assert!(call.args[0].axis);
        assert!(!call.args[1].axis && !call.args[2].axis);
    }
}

#[test]
fn indexed_calls_parse_default_and_legacy_forms_without_policy() {
    for (expr, flags) in [
        ("dst.scatter(axis 1, ids, src)", vec![true, false, false]),
        ("src.gather(axis 1, ids)", vec![true, false]),
        ("src.gather(ids)", vec![false]),
    ] {
        let result = parse_ok_la(&format!("incipit {{ sit _ x ← {expr} }}"));
        let call = first_call_expr(&result);
        assert!(call.type_args.is_empty());
        assert_eq!(
            call.args.iter().map(|arg| arg.axis).collect::<Vec<_>>(),
            flags
        );
    }
}

#[test]
fn indexed_policy_glyph_is_not_a_generic_argument() {
    for glyph in ["∑", "∏"] {
        let source = format!("incipit {{ sit _ x ← dst.scatter<via {glyph}>(axis 1, ids, src) }}");
        let result = crate::test_support::parse_program_la(&source);
        assert!(
            !result.success(),
            "glyph {glyph} must not parse as a policy"
        );
    }
}

#[test]
fn indexed_calls_reject_trailing_policy_without_affecting_conversion() {
    for source in [
        "incipit { sit _ x ← dst.scatter(axis 1, ids, src) via summa }",
        "incipit { sit _ x ← src.gather(axis 1, ids) via summa }",
    ] {
        crate::test_support::assert_parse_error_id_la(
            source,
            radix_diagnostics::DiagnosticId::CallTrailingViaPolicy,
        );
    }
    let result = parse_ok_la("sit u32 x ↤ dst.scatter<via summa>(axis 1, ids, src) via le");
    assert!(result.success());
}

#[test]
fn via_infer_hole_parses_as_policy_generic_argument() {
    // `via _` in a call turbofish parses as a policy inference hole.
    let call = parse_ok_la("incipit { sit _ x ← f<via _>(v) }");
    let call_expr = first_call_expr(&call);
    assert!(matches!(
        call_expr.type_args.as_slice(),
        [radix_syntax::GenericArgExpr::PolicyInfer { .. }]
    ));
    // A named policy argument still parses with its name.
    let named = parse_ok_la("incipit { sit _ x ← f<via summa>(v) }");
    let named_call = first_call_expr(&named);
    assert!(matches!(
        named_call.type_args.as_slice(),
        [radix_syntax::GenericArgExpr::Policy { name, .. }] if named.interner.resolve(name.name) == "summa"
    ));
    // A `via _` hole in a type annotation parses the same way.
    let annotated = parse_ok_la("incipit { sit Capsa<via _> c ← vacua }");
    let program = annotated.program.as_ref().expect("program");
    let stmt = program.statements.last().expect("statement");
    let StmtKind::Entry(entry) = &stmt.kind else {
        panic!("expected entry");
    };
    let IfBody::Block(block) = &entry.body else {
        panic!("expected block body");
    };
    let StmtKind::Var(var) = &block.statements[0].kind else {
        panic!("expected var declaration");
    };
    let ty = var.ty.as_ref().expect("annotation");
    let TypeExprKind::Named(_, args) = &ty.kind else {
        panic!("expected named type application");
    };
    assert!(matches!(
        args.as_slice(),
        [radix_syntax::GenericArgExpr::PolicyInfer { .. }]
    ));
}
