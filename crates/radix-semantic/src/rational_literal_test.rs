use crate::test_support::analyze_source_la;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirLiteral};
use radix_types::Type;

#[test]
fn contextual_rational_literals_keep_exact_payloads() {
    let source = "functio take(rationalis x) → rationalis { redde x }\n\
        functio tenth() → rationalis { redde 0.1 }\n\
        functio exponent() → rationalis { redde 1.25e-3 }\n\
        functio zero() → rationalis { redde -0.0 }\n\
        functio large() → rationalis { redde -18446744073709551616 }\n\
        functio argument() → rationalis { redde take(0.1) }\n\
        functio small() → rationalis { redde -9223372036854775808 }\n\
        functio integer() → rationalis { redde 7 }";
    let fixture = analyze_source_la(source);
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    struct Collect<'a> {
        fixture: &'a crate::test_support::AnalyzedFixture,
        values: Vec<String>,
    }
    impl HirVisitor for Collect<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let Some(ty) = expr.ty
                && matches!(self.fixture.types.get(ty), Type::Rational)
            {
                match &expr.kind {
                    HirExpressionKind::Literal(HirLiteral::FloatText { text, .. }) => self
                        .values
                        .push(self.fixture.interner.resolve(*text).to_owned()),
                    HirExpressionKind::Literal(HirLiteral::BigInt(text)) => {
                        self.values.push(text.to_string())
                    }
                    _ => {}
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut collect = Collect {
        fixture: &fixture,
        values: vec![],
    };
    collect.visit_program(fixture.hir.as_ref().unwrap());
    for value in ["0.1", "1.25e-3", "0.0", "18446744073709551616"] {
        assert!(
            collect.values.iter().any(|v| v == value),
            "{value}: {:?}",
            collect.values
        );
    }
    assert!(collect.values.iter().filter(|v| *v == "0.1").count() >= 2);
    for token in ["∞", "NaN", "-∞", "-NaN"] {
        let fixture = analyze_source_la(&format!("functio bad() → rationalis {{ redde {token} }}"));
        assert!(!fixture.is_ok(), "accepted {token}");
    }
    // Without a rational context true division retains its binary-float result.
    let division = analyze_source_la("incipit { sit _ value ← 7 ÷ 2 }");
    assert!(division.is_ok(), "{:?}", division.diagnostics);
    let entry = division.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let radix_hir::HirStatementKind::Local(local) = &entry.statements[0].kind else {
        panic!("local")
    };
    let init = local.init.as_ref().unwrap();
    assert!(
        matches!(
            init.kind,
            HirExpressionKind::Binary(radix_hir::HirBinOp::TrueDiv, _, _)
        ),
        "{init:?}"
    );
    assert!(
        matches!(
            division.types.get(init.ty.unwrap()),
            Type::Primitive(radix_types::Primitive::Float)
        ),
        "{:?}",
        division.types.get(init.ty.unwrap())
    );

    // Existing inf/d64 comparisons remain valid in either operand order.
    for expression in ["x ≺ d", "d ≻ x", "x ≅ d", "d ≅ x"] {
        let source = format!("functio f(inf x, d64 d) → bivalens {{ redde {expression} }}");
        let fixture = analyze_source_la(&source);
        assert!(fixture.is_ok(), "{source}: {:?}", fixture.diagnostics);
        struct ComparisonType<'a> {
            types: &'a radix_types::TypeTable,
            count: usize,
        }
        impl HirVisitor for ComparisonType<'_> {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if matches!(expr.kind, HirExpressionKind::Binary(..)) {
                    assert_eq!(
                        self.types.get(expr.ty.unwrap()),
                        &Type::Primitive(radix_types::Primitive::Bool)
                    );
                    self.count += 1;
                }
                walk_expr(self, expr);
            }
        }
        let mut visitor = ComparisonType {
            types: &fixture.types,
            count: 0,
        };
        visitor.visit_program(fixture.hir.as_ref().unwrap());
        assert_eq!(visitor.count, 1, "{source}");
    }
    // Arithmetic in each existing numeric family must not acquire a rational type.
    for (expression, expected) in [
        (
            "x + x",
            Type::SizedNumeric(radix_types::Primitive::Int, radix_types::NumericWidth::Inf),
        ),
        (
            "d + d",
            Type::SizedNumeric(radix_types::Primitive::Int, radix_types::NumericWidth::D64),
        ),
    ] {
        let source = format!("functio f(inf x, d64 d) → vacuum {{ sit _ result ← {expression} }}");
        let fixture = analyze_source_la(&source);
        assert!(fixture.is_ok(), "{source}: {:?}", fixture.diagnostics);
        struct ArithmeticType<'a> {
            types: &'a radix_types::TypeTable,
            expected: &'a Type,
            count: usize,
        }
        impl HirVisitor for ArithmeticType<'_> {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if matches!(expr.kind, HirExpressionKind::Binary(..)) {
                    assert_eq!(self.types.get(expr.ty.unwrap()), self.expected);
                    self.count += 1;
                }
                walk_expr(self, expr);
            }
        }
        let mut visitor = ArithmeticType {
            types: &fixture.types,
            expected: &expected,
            count: 0,
        };
        visitor.visit_program(fixture.hir.as_ref().unwrap());
        assert_eq!(visitor.count, 1, "{source}");
    }
    let widening = analyze_source_la("incipit { sit bf16 value ← 1.0\n sit f32 widened ← value }");
    assert!(!widening.is_ok(), "implicit float widening accepted");
    let narrow = analyze_source_la(
        "incipit { sit f32 x ← 1.00000017881393421514957253748434595763683319091796875 + 0.0 }",
    );
    assert!(narrow.is_ok(), "{:?}", narrow.diagnostics);
    let entry = narrow.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let radix_hir::HirStatementKind::Local(local) = &entry.statements[0].kind else {
        panic!("local")
    };
    let HirExpressionKind::Literal(HirLiteral::Float(value)) = local.init.as_ref().unwrap().kind
    else {
        panic!("folded float")
    };
    assert_eq!((value as f32).to_bits(), 0x3f800001);
}

#[test]
fn rational_widening_pipeline() {
    for source in [
        "functio f(i64 x) → rationalis { redde x }",
        "functio f(u64 x) → rationalis { redde x }",
        "functio f() → rationalis { sit i64 x ← -9223372036854775808\n redde x }",
        "functio f() → rationalis { sit u64 x ← 18446744073709551615\n redde x }",
        "functio f(inf x) → rationalis { redde x }",
        "functio f(d64 x) → rationalis { redde x }",
        "functio f(modulus<u64> x) → rationalis { redde x }",
        "functio f(saturatus<i64> x) → rationalis { redde x }",
        "functio f(rationalis r, inf x) → rationalis { redde r ÷ x }",
        "functio f(rationalis r, d64 x) → rationalis { redde x + r }",
        "functio f() → rationalis { redde 7 ÷ 2 }",
        "functio f(rationalis r) → rationalis { redde r + 0.1 }",
        "functio f(rationalis r) → rationalis { redde 0.1 + r }",
        "functio f(rationalis r, i64 x) → rationalis { redde r + x }",
        "functio f(rationalis r, i64 x) → rationalis { redde x + r }",
        "functio f() → rationalis { redde 0.1 + 0.2 }",
        "functio f(bivalens c, rationalis r, i64 x) → rationalis { redde c ✓ r ✗ x }",
        "functio f(bivalens c, rationalis r, i64 x) → rationalis { redde c ✓ x ✗ r }",
        "functio f(rationalis r, i64 x) → vacuum { sit _ a ← [r, x] }",
        "functio f(rationalis r, i64 x) → vacuum { sit _ a ← [x, r] }",
    ] {
        let fixture = analyze_source_la(source);
        assert!(fixture.is_ok(), "{source}: {:?}", fixture.diagnostics);
    }
    struct Widens<'a> {
        types: &'a radix_types::TypeTable,
        count: usize,
    }
    impl HirVisitor for Widens<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Widen { operand, from, to } = &expr.kind
                && matches!(self.types.get(*to), Type::Rational)
            {
                assert_eq!(operand.ty, Some(*from));
                assert_eq!(expr.ty, Some(*to));
                self.count += 1;
            }
            walk_expr(self, expr);
        }
    }
    for source in [
        "functio f(i64 x) → rationalis { redde x }",
        "functio f(rationalis r, i64 x) → rationalis { redde r + x }",
        "functio f(bivalens c, rationalis r, i64 x) → vacuum { sit _ y ← c ✓ x ✗ r }",
        "functio f(bivalens c, rationalis r, i64 x) → vacuum { sit _ y ← c ✓ r ✗ x }",
        "functio f(rationalis r, i64 x) → vacuum { sit _ a ← [x, r] }",
        "functio f(rationalis r, i64 x) → vacuum { sit _ a ← [r, x] }",
    ] {
        let fixture = analyze_source_la(source);
        assert!(fixture.is_ok(), "{source}: {:?}", fixture.diagnostics);
        let mut visitor = Widens {
            types: &fixture.types,
            count: 0,
        };
        visitor.visit_program(fixture.hir.as_ref().unwrap());
        assert_eq!(visitor.count, 1, "{source}");
    }
    // Refusals must retain their diagnostic identity, not merely fail downstream.
    for (source, expected) in [
        (
            "functio f(f64 x) → rationalis { redde x }",
            radix_diagnostics::DiagnosticId::ReturnTypeMismatch,
        ),
        (
            "functio f(rationalis r, f64 x) → rationalis { redde r + x }",
            radix_diagnostics::DiagnosticId::SemanticNumericOperandsRequired011,
        ),
        (
            "functio f(rationalis r, f64 x) → rationalis { redde x + r }",
            radix_diagnostics::DiagnosticId::SemanticNumericOperandsRequired011,
        ),
        (
            "functio f(rationalis r) → rationalis { redde r % r }",
            radix_diagnostics::DiagnosticId::SemanticNumericOperandsRequired011,
        ),
        (
            "functio f(rationalis r, lista<i64> xs) → vacuum { sit _ a ← [r, sparge xs] }",
            radix_diagnostics::DiagnosticId::ArraySpreadElementTypeMismatch,
        ),
    ] {
        let fixture = analyze_source_la(source);
        assert!(
            fixture
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(expected)),
            "{source}: {:?}",
            fixture.diagnostics
        );
    }
    for source in [
        "functio f(f64 x) → rationalis { redde x }",
        "functio f(rationalis r, f64 x) → rationalis { redde r + x }",
        "functio f(rationalis r, f64 x) → rationalis { redde x + r }",
        "functio f(rationalis r) → rationalis { redde r % r }",
        "functio f(rationalis r, lista<i64> xs) → vacuum { sit _ a ← [r, sparge xs] }",
    ] {
        let fixture = analyze_source_la(source);
        assert!(!fixture.is_ok(), "accepted {source}");
    }
}
