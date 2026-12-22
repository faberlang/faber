//! design note: a registered `@ conversio` (source, destination) pair also serves an
//! explicit `a ↦ B`. Only direct pairs, never chained; failability follows the
//! function's signature (`⇥ E` makes `↦ B` failable, usable with `⊥` or
//! propagation). Typecheck records the function on the `Conversion` node.

use crate::test_support::{analyze_ok_la, analyze_source_la, assert_rejects_with_id_la};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirConversionRoute, HirExpression, HirExpressionKind};

#[derive(Default)]
struct RouteCollector {
    routes: Vec<HirConversionRoute>,
}

impl HirVisitor for RouteCollector {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Conversion {
            route: Some(route), ..
        } = &expr.kind
        {
            self.routes.push(route.clone());
        }
        walk_expr(self, expr);
    }
}

fn function_route_failable(source: &str) -> bool {
    let result = analyze_ok_la(source);
    let mut collector = RouteCollector::default();
    collector.visit_program(result.hir.as_ref().expect("hir"));
    let [HirConversionRoute::Function { failable, .. }] = collector.routes.as_slice() else {
        panic!("expected one function route, got {:?}", collector.routes);
    };
    *failable
}

const TEMPERATURES: &str = "
genus Celsius { varia fractus gradus }
genus Fahrenheit { varia fractus gradus }

@ conversio
functio adFahrenheit(Celsius c) → Fahrenheit {
    redde Fahrenheit { gradus = c.gradus * 9.0 / 5.0 + 32.0 }
}
";

const FAILABLE: &str = "
genus Mensura { varia signatus valor }
genus Positiva { varia signatus valor }

@ conversio
functio adPositivam(Mensura m) → Positiva ⇥ textus {
    si m.valor ≺ 0 { iace \"negativa\" }
    redde Positiva { valor = m.valor }
}
";

#[test]
fn registered_pair_serves_explicit_conversion() {
    let failable = function_route_failable(&format!(
        "{TEMPERATURES}incipit {{\n    sit Fahrenheit f ← Celsius {{ gradus = 100.0 }} ↦ Fahrenheit\n    nota f.gradus\n}}"
    ));
    assert!(!failable);
}

#[test]
fn conversion_function_used_through_arrow_is_not_unused() {
    let result = analyze_source_la(&format!(
        "{TEMPERATURES}incipit {{\n    sit Fahrenheit f ← Celsius {{ gradus = 100.0 }} ↦ Fahrenheit\n    nota f.gradus\n}}"
    ));
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    assert!(
        !result.diagnostics.iter().any(|diag| (diag).diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::WarnUnusedFunction003)),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn unused_private_conversion_still_warns() {
    let result = analyze_source_la(TEMPERATURES);
    assert!(
        result.diagnostics.iter().any(|diag| (diag).diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::WarnUnusedFunction003)),
        "an unreachable private conversion should retain WARN003: {:?}",
        result.diagnostics
    );
}

#[test]
fn failable_pair_takes_a_default() {
    let failable = function_route_failable(&format!(
        "{FAILABLE}incipit {{\n    sit Positiva p ← Mensura {{ valor = -1 }} ↦ Positiva ⊥ Positiva {{ valor = 0 }}\n    nota p.valor\n}}"
    ));
    assert!(failable);
}

#[test]
fn failable_pair_propagates_through_the_declared_channel() {
    let failable = function_route_failable(&format!(
        "{FAILABLE}functio lege(Mensura m) → Positiva ⇥ textus {{ redde m ↦ Positiva }}\nincipit {{ nota 1 }}"
    ));
    assert!(failable);
}

#[test]
fn failable_pair_without_default_or_channel_is_rejected() {
    // design note: one rule for every failable `↦`, so the issue is
    // `failable_conversion_requires_handler`; `incipit` (main) is exempt, so
    // the site lives in a helper.
    assert_rejects_with_id_la(
        &format!(
            "{FAILABLE}functio lege(Mensura m) → Positiva {{\n    redde m ↦ Positiva\n}}\nincipit {{ nota 1 }}"
        ),
        radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler,
    );
}

#[test]
fn failable_pair_in_main_is_exempt() {
    let _ = analyze_ok_la(&format!(
        "{FAILABLE}incipit {{\n    sit Positiva p ← Mensura {{ valor = 1 }} ↦ Positiva\n    nota p.valor\n}}"
    ));
}

#[test]
fn registered_pairs_never_chain() {
    assert_rejects_with_id_la(
        &format!(
            "{TEMPERATURES}genus Kelvin {{ varia fractus gradus }}
@ conversio
functio adKelvin(Fahrenheit f) → Kelvin {{ redde Kelvin {{ gradus = f.gradus }} }}
incipit {{
    sit Kelvin k ← Celsius {{ gradus = 1.0 }} ↦ Kelvin
    nota k.gradus
}}"
        ),
        radix_diagnostics::DiagnosticId::UnsupportedConversion,
    );
}
