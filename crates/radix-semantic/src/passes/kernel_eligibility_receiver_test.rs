use super::*;
use crate::test_support::analyze_ok_la;

#[test]
fn pure_static_scan_refuses_unknown_calls_at_field_and_index_receivers() {
    let fixture = analyze_ok_la(
        r"
genus Capsa { sit f32 valor }
functio vec_id(vf32[4] v) purus generis → vf32[4] { redde v }
functio box_id(Capsa c) purus generis → Capsa { redde c }
functio index_call(vf32[4] v) purus generis → f32 { redde vec_id(v)[0] }
functio field_call(Capsa c) purus generis → f32 { redde box_id(c).valor }
functio index_path(vf32[4] v) purus generis → f32 { redde v[0] }
functio field_path(Capsa c) purus generis → f32 { redde c.valor }
",
    );
    let known = FxHashSet::default();
    let mut checked = 0;
    for item in &fixture.hir.as_ref().expect("hir").items {
        let HirItemKind::Function(function) = &item.kind else {
            continue;
        };
        let name = fixture.interner.resolve(function.name);
        if !["index_call", "field_call", "index_path", "field_path"].contains(&name) {
            continue;
        }
        checked += 1;
        let mut scan = PureStaticScan::for_function(&fixture.types, &known, function);
        scan.visit_block(function.body.as_ref().expect("body"));
        let unknown = scan
            .reasons
            .iter()
            .any(|reason| matches!(reason, EligibilityReason::UnknownCall(_)));
        assert_eq!(
            unknown,
            name.ends_with("_call"),
            "{name}: {:?}",
            scan.reasons
        );
        if name.ends_with("_path") {
            assert!(scan.reasons.is_empty(), "{name}: {:?}", scan.reasons);
        }
    }
    assert_eq!(checked, 4);
}

#[test]
fn pure_static_scan_checks_index_path_type() {
    let fixture = analyze_ok_la(
        r"
functio unsized_index(vf32[4] v, signatus i) purus generis → f32 { redde v[i] }
functio sized_index(vf32[4] v, i32 i) purus generis → f32 { redde v[i] }
functio computed_index(vf32[4] v, i32 i) purus generis → f32 { redde v[i + 1] }
",
    );
    let known = FxHashSet::default();
    let mut checked = 0;
    for item in &fixture.hir.as_ref().expect("hir").items {
        let HirItemKind::Function(function) = &item.kind else {
            continue;
        };
        let name = fixture.interner.resolve(function.name);
        let body = function.body.as_ref().expect("body");
        let mut scan = PureStaticScan::for_function(&fixture.types, &known, function);
        scan.visit_block(body);
        match name {
            "unsized_index" => {
                let [
                    HirStatement {
                        kind: HirStatementKind::Return(Some(result)),
                        ..
                    },
                ] = body.statements.as_slice()
                else {
                    panic!("expected return statement");
                };
                let HirExpressionKind::Index(_, index) = &result.kind else {
                    panic!("expected vector index");
                };
                assert!(matches!(index.kind, HirExpressionKind::Path(_)));
                assert_eq!(
                    scan.reasons,
                    [EligibilityReason::OutsideSupportedSubset(index.span)]
                );
            }
            "sized_index" => assert!(scan.reasons.is_empty(), "{name}: {:?}", scan.reasons),
            "computed_index" => assert!(
                scan.reasons
                    .iter()
                    .any(|reason| matches!(reason, EligibilityReason::OutsideSupportedSubset(_))),
                "{name}: {:?}",
                scan.reasons
            ),
            _ => continue,
        }
        checked += 1;
    }
    assert_eq!(checked, 3);
}
