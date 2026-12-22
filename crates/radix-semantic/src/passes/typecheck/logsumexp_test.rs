use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirExpression, HirExpressionKind, HirLiteral};

fn source(locale: &str, element: &str, result: &str, args: &str) -> String {
    let (function, integer, ret) = if locale == "en" {
        ("fn", "signed", "return")
    } else {
        ("functio", "signatus", "redde")
    };
    format!(
        "{function} reduced(tensor<{element}, [2, 3, 4]> x, {integer} k) → {result} {{ {ret} x.logsumexp({args}) }}"
    )
}

fn config(locale: &str) -> crate::PassConfig {
    let pack = crate::locale::LocalePack::from_toml_path(
        crate::locale::workspace_locale_pack_path(locale),
    )
    .unwrap();
    let mut config = crate::PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    config
}

#[test]
fn logsumexp_checks_shape_and_keeps_folded_axis() {
    #[derive(Default)]
    struct Axes(Vec<u64>);
    impl HirVisitor for Axes {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::MethodCall(_, _, _, args, _) = &expr.kind {
                let [axis] = args.as_slice() else {
                    panic!("expected one axis");
                };
                assert_eq!(axis.marker, Some(radix_hir::HirArgMarker::Axis));
                let HirExpressionKind::Literal(HirLiteral::Int(n)) = axis.expr.kind else {
                    panic!("checked axis is not a literal");
                };
                self.0.push(n);
            }
            walk_expr(self, expr);
        }
    }
    for locale in ["en", "la"] {
        for (axis, args, shape) in [
            (0, "axis 0", "tf32[3, 4]"),
            (1, "axis 2 - 1", "tf32[2, 4]"),
            (2, "axis 2", "tf32[2, 3]"),
        ] {
            let code = source(locale, "f32", shape, args);
            let fixture = crate::test_support::analyze_source_with_config(&code, config(locale));
            assert!(fixture.is_ok(), "{code}: {:?}", fixture.diagnostics);
            let mut axes = Axes::default();
            walk_program(&mut axes, fixture.hir.as_ref().unwrap());
            assert_eq!(axes.0, [axis]);
        }
    }
}

#[test]
fn logsumexp_rejects_non_static_axes_bad_arity_and_other_storage() {
    for locale in ["en", "la"] {
        for (ty, args, issue) in [
            ("f32", "axis k", DiagnosticId::AxisReductionNotConstant),
            ("f32", "axis -1", DiagnosticId::AxisReductionOutOfRange),
            ("f32", "axis 3", DiagnosticId::AxisReductionOutOfRange),
            ("f32", "1", DiagnosticId::AxisMarkerRequired),
            ("f32", "axis 1, 1", DiagnosticId::UnknownMethod),
            ("f64", "axis 1", DiagnosticId::LogSumExpRequiresF32),
            ("i32", "axis 1", DiagnosticId::LogSumExpRequiresF32),
        ] {
            let code = source(locale, ty, "tf32[2, 4]", args);
            let fixture = crate::test_support::analyze_source_with_config(&code, config(locale));
            assert!(
                fixture
                    .diagnostics
                    .iter()
                    .any(|d| d.diagnostic_id == Some(issue)),
                "{code}: {:?}",
                fixture.diagnostics
            );
        }
    }
}

#[test]
fn logsumexp_rank_one_becomes_rank_zero_and_requires_known_shape() {
    for locale in ["en", "la"] {
        let reduced = source(locale, "f32", "tensor<f32, []>", "axis 0");
        let rank_one = reduced.replace("tensor<f32, [2, 3, 4]>", "tf32[4]");
        let fixture = crate::test_support::analyze_source_with_config(&rank_one, config(locale));
        assert!(fixture.is_ok(), "{rank_one}: {:?}", fixture.diagnostics);

        let size = if locale == "en" { "size" } else { "magnitudo" };
        let unknown = reduced
            .replace("reduced(", &format!("reduced<{size} N>("))
            .replace("tensor<f32, [2, 3, 4]>", "tf32[N]");
        let fixture = crate::test_support::analyze_source_with_config(&unknown, config(locale));
        assert!(
            fixture
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::LogSumExpShapeNotStatic)),
            "{unknown}: {:?}",
            fixture.diagnostics
        );
    }
}
