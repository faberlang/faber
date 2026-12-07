//! A lockstep clause (`itera ex a cum b`) is one axis of a whole-head `filum
//! lane`: the lowering carries the lane on the node, and the independence proof
//! reads every aligned source at one shared coordinate and writes at the lane's
//! own tuple.

use crate::test_support::{AnalyzedFixture, analyze_source_la};
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirExpression, HirExpressionKind, HirModule};

const GRID: &str = "tensor<f32, [4]>";

/// A public kernel whose body is `body`; `out` is written, `src` and `other`
/// drive the loop, `a` and `b` are the aligned elements.
fn kernel(body: &str) -> String {
    format!(
        "@ nucleum\n@ publica\nfunctio k(in {GRID} out, de {GRID} src, de {GRID} other) → vacuum {{\n    {body}\n}}\n"
    )
}

fn accepted(source: &str) -> AnalyzedFixture {
    let fixture = analyze_source_la(source);
    assert!(fixture.success(), "{:?}", fixture.result.diagnostics);
    fixture
}

fn declined(source: &str, reason: &str) {
    let result = analyze_source_la(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(!errors.is_empty(), "body unexpectedly certified");
    assert!(
        errors.iter().any(|diagnostic| diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "reason" && arg.value == reason)),
        "missing reason {reason}: {errors:?}"
    );
}

/// `(node, domain)` for every lane loop in source order: `For` through its
/// `filum` field and a lockstep through its `thread` field.
fn lane_domains(hir: &HirModule) -> Vec<(&'static str, u32)> {
    struct Lanes(Vec<(&'static str, u32)>);
    impl HirVisitor for Lanes {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::For {
                    filum: Some(lane), ..
                } => self.0.push(("for", lane.domain)),
                HirExpressionKind::ForLockstep {
                    thread: Some(lane), ..
                } => self.0.push(("lockstep", lane.domain)),
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut lanes = Lanes(Vec::new());
    walk_program(&mut lanes, hir);
    lanes.0
}

#[test]
fn standalone_threaded_lockstep_is_one_proved_lane_axis() {
    let fixture = accepted(&kernel(
        "itera ex src cum other apud [i] filum lane sit a cum b { out[i] ← a + b }",
    ));
    let hir = fixture.result.hir.expect("hir");
    assert_eq!(lane_domains(&hir), vec![("lockstep", 0)]);
}

#[test]
fn lockstep_in_either_position_of_a_mixed_head_shares_the_head_domain() {
    for body in [
        "itera ex src, ex src cum other apud [i, j] filum lane sit value, a cum b { }",
        "itera ex src cum other, ex src apud [i, j] filum lane sit a cum b, value { }",
    ] {
        // Lowering shapes are read from the typed HIR even when a later
        // check declines the head; the shared domain is a lowering fact.
        let result = analyze_source_la(&kernel(body));
        let hir = result.hir.as_ref().expect("hir");
        let lanes = lane_domains(&hir);
        assert_eq!(lanes.len(), 2, "{body}: {lanes:?}");
        assert_eq!(lanes[0].1, lanes[1].1, "{body}: one domain per head");
    }
}

#[test]
fn distinct_heads_keep_distinct_domains() {
    let fixture = accepted(&kernel(
        "itera ex src apud [i] filum lane sit value { }\n        itera ex src cum other apud [j] filum lane sit a cum b { }",
    ));
    let hir = fixture.result.hir.expect("hir");
    let lanes = lane_domains(&hir);
    assert_eq!(lanes, vec![("for", 0), ("lockstep", 1)]);
}

#[test]
fn nested_lockstep_lane_writing_only_the_outer_coordinate_is_declined() {
    // The nested axis composes after the outer one: a write must name the
    // whole own tuple `[i, j]`, never the outer coordinate alone.
    for body in [
        "itera ex src apud [i] filum lane sit value {\n            itera ex src cum other apud [j] filum lane sit a cum b { out[i] ← a + b }\n        }",
        "itera ex src, ex src cum other apud [i, j] filum lane sit value, a cum b { out[i] ← a + b }",
    ] {
        declined(&kernel(body), "write_not_own_coordinate");
    }
}

#[test]
fn non_thread_lockstep_inside_a_lane_is_still_declined() {
    declined(
        &kernel(
            "itera ex src apud [i] filum lane sit value {\n                itera ex src cum other apud [j] sit a cum b { out[i] ← a + b }\n            }",
        ),
        "unproved_loop_form",
    );
}
