//! design note: built-in `ordo` conversion rows.
//!
//! `Ordo ↦ numerus` (declared discriminant; infallible), `numerus ↦ Ordo`
//! (failable: no matching member) and `Ordo ↦ textus` (member name;
//! infallible). Typecheck records the row on the `Conversion` node so every
//! backend lowers the same decision.

use crate::test_support::{analyze_ok_la, assert_rejects_with_id_la};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirConversionRoute, HirEnumConversionRow, HirExpression, HirExpressionKind};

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

fn routes(source: &str) -> Vec<HirConversionRoute> {
    let result = analyze_ok_la(source);
    let mut collector = RouteCollector::default();
    collector.visit_program(result.hir.as_ref().expect("hir"));
    collector.routes
}

fn only_enum_route(source: &str) -> (HirEnumConversionRow, Vec<Option<i64>>) {
    let routes = routes(source);
    assert_eq!(routes.len(), 1, "routes: {routes:?}");
    let HirConversionRoute::Enum { row, members } = &routes[0] else {
        panic!("expected ordo route, got {routes:?}");
    };
    (*row, members.iter().map(|member| member.value).collect())
}

const COLOR: &str = "ordo Color { rubrum, viridis, caeruleum }\n";
const STATUS: &str = "ordo Status { pendens = 10, actum, finitum = -3, deletum }\n";

#[test]
fn enum_to_integer_records_implicit_discriminants() {
    let (row, values) = only_enum_route(&format!(
        "{COLOR}incipit {{ sit signatus n ← Color.viridis ↦ signatus\n nota n }}"
    ));
    assert_eq!(row, HirEnumConversionRow::ToInt);
    assert_eq!(values, vec![Some(0), Some(1), Some(2)]);
}

#[test]
fn enum_to_integer_continues_from_declared_discriminants() {
    let (row, values) = only_enum_route(&format!(
        "{STATUS}incipit {{ sit signatus n ← Status.actum ↦ signatus\n nota n }}"
    ));
    assert_eq!(row, HirEnumConversionRow::ToInt);
    assert_eq!(values, vec![Some(10), Some(11), Some(-3), Some(-2)]);
}

#[test]
fn enum_to_text_records_member_names() {
    let routes = routes(&format!(
        "{COLOR}incipit {{ sit textus s ← Color.caeruleum ↦ textus\n nota s }}"
    ));
    let [HirConversionRoute::Enum { row, members }] = routes.as_slice() else {
        panic!("expected one ordo route, got {routes:?}");
    };
    assert_eq!(*row, HirEnumConversionRow::ToString);
    assert_eq!(members.len(), 3);
}

#[test]
fn integer_to_enum_with_default_is_accepted() {
    let (row, _) = only_enum_route(&format!(
        "{COLOR}incipit {{ sit Color c ← 7 ↦ Color ⊥ Color.rubrum\n nota 1 }}"
    ));
    assert_eq!(row, HirEnumConversionRow::FromInt);
}

#[test]
fn integer_to_enum_propagates_through_a_text_channel() {
    let (row, _) = only_enum_route(&format!(
        "{COLOR}functio lege(signatus n) → Color ⇥ textus {{ redde n ↦ Color }}\nincipit {{ nota 1 }}"
    ));
    assert_eq!(row, HirEnumConversionRow::FromInt);
}

#[test]
fn integer_to_enum_propagation_requires_a_text_channel() {
    assert_rejects_with_id_la(
        &format!("{COLOR}functio lege(signatus n) → Color ⇥ signatus {{ redde n ↦ Color }}"),
        radix_diagnostics::DiagnosticId::ConversionFailureChannelFaultRequired,
    );
}

#[test]
fn infallible_enum_rows_reject_a_default() {
    assert_rejects_with_id_la(
        &format!("{COLOR}incipit {{ sit signatus n ← Color.viridis ↦ signatus ⊥ 0\n nota n }}"),
        radix_diagnostics::DiagnosticId::EnumConversionRecoveryUnsupported,
    );
    assert_rejects_with_id_la(
        &format!("{COLOR}incipit {{ sit textus s ← Color.viridis ↦ textus ⊥ \"x\"\n nota s }}"),
        radix_diagnostics::DiagnosticId::EnumConversionRecoveryUnsupported,
    );
}

#[test]
fn string_valued_enum_has_no_numeric_rows() {
    let source = "ordo Via { domus = \"home\", opus = \"work\" }\n";
    assert_rejects_with_id_la(
        &format!("{source}incipit {{ sit signatus n ← Via.opus ↦ signatus\n nota n }}"),
        radix_diagnostics::DiagnosticId::EnumConversionStringMember,
    );
    assert_rejects_with_id_la(
        &format!("{source}incipit {{ sit Via v ← 1 ↦ Via ⊥ Via.domus\n nota 1 }}"),
        radix_diagnostics::DiagnosticId::EnumConversionStringMember,
    );
    let (row, values) = only_enum_route(&format!(
        "{source}incipit {{ sit textus s ← Via.opus ↦ textus\n nota s }}"
    ));
    assert_eq!(row, HirEnumConversionRow::ToString);
    assert_eq!(values, vec![None, None]);
}

#[test]
fn other_enum_pairs_stay_unsupported() {
    assert_rejects_with_id_la(
        &format!("{COLOR}incipit {{ sit fractus f ← Color.viridis ↦ fractus\n nota f }}"),
        radix_diagnostics::DiagnosticId::UnsupportedConversion,
    );
    assert_rejects_with_id_la(
        &format!("{COLOR}incipit {{ sit Color c ← \"viridis\" ↦ Color ⊥ Color.rubrum\n nota 1 }}"),
        radix_diagnostics::DiagnosticId::UnsupportedConversion,
    );
}

#[test]
fn conversion_assign_through_an_enum_row_fails_closed() {
    assert_rejects_with_id_la(
        &format!("{COLOR}incipit {{ varia signatus n ← 0\n n ↤ Color.viridis\n nota n }}"),
        radix_diagnostics::DiagnosticId::ConversionAssignRouteUnsupported,
    );
}

#[test]
fn integer_to_enum_probes_only_the_first_member_with_a_value() {
    let (row, values) = only_enum_route(
        "ordo Gradus { primus = 1, alter = 1, tertius }\nincipit { sit Gradus g ← 1 ↦ Gradus ⊥ Gradus.primus\n nota 1 }",
    );
    assert_eq!(row, HirEnumConversionRow::FromInt);
    assert_eq!(values, vec![Some(1), None, Some(2)]);
}
