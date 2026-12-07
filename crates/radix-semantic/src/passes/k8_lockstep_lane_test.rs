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
fn lockstep_lane_guard_reads_must_use_the_complete_own_coordinate() {
    use crate::passes::thread_independence;
    use crate::test_support::{has_arg, has_id};
    use radix_diagnostics::DiagnosticId;
    use radix_hir::visit::{HirVisitorMut, walk_expr_mut};
    use radix_hir::{HirFilum, HirFilumMode};
    use radix_target::Target;

    // The reader refuses termination guards on threaded heads. Exercise the
    // dependence pass on actual typed guard expressions as carried by raw HIR.
    struct MarkLaneHead;
    impl HirVisitorMut for MarkLaneHead {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            let lane = Some(HirFilum {
                mode: HirFilumMode::Lane,
                domain: 0,
            });
            match &mut expr.kind {
                HirExpressionKind::For { filum, .. } => *filum = lane,
                HirExpressionKind::ForLockstep { thread, .. } => *thread = lane,
                _ => {}
            }
            walk_expr_mut(self, expr);
        }
    }

    for (head, guard, shape, own, neighbor) in [
        ("", "dum", "[4]", "i", "0"),
        (
            "itera ab 0 ‥ 4 sit r {",
            "donec",
            "[4, 4]",
            "[r, i]",
            "[i, r]",
        ),
    ] {
        for (index, rejected) in [(own, false), (neighbor, true)] {
            let close = if head.is_empty() { "" } else { "}" };
            let source = format!(
                "functio k(in tensor<f32, {shape}> out, de {GRID} src, de {GRID} other) → vacuum {{
    {head}
    itera ex src cum other apud [i] sit a cum b {guard} out[{index}] ≻ 0.0 {{ out[{own}] ← a + b }}
    {close}
}}"
            );
            let mut fixture = accepted(&source);
            let mut hir = fixture.result.hir.take().expect("hir");
            MarkLaneHead.visit_program_mut(&mut hir);
            let errors = thread_independence::check(
                &hir,
                &fixture.types,
                &fixture.interner,
                Target::HirRust,
            );
            if rejected {
                assert!(
                    errors.iter().any(|error| has_id(
                        error,
                        DiagnosticId::LaneIndependenceUnproven
                    ) && has_arg(
                        error,
                        "reason",
                        "written_storage_neighbor_read"
                    )),
                    "{source}: {errors:?}"
                );
            } else {
                assert!(errors.is_empty(), "{source}: {errors:?}");
            }
        }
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

#[test]
fn mixed_lockstep_lane_proves_the_complete_tuple_in_both_orders() {
    for (head, shape) in [
        (
            "ex src cum other, ab 0 ‥ 3 apud [i, j] filum lane sit a cum b, r",
            "[4, 4]",
        ),
        (
            "ab 0 ‥ 3, ex src cum other apud [i, j] filum lane sit r, a cum b",
            "[4, 4]",
        ),
    ] {
        let kernel = |index: &str| {
            format!(
                "@ nucleum\n@ publica\nfunctio k(in tensor<f32, {shape}> out, de {GRID} src, de {GRID} other) → vacuum {{\n itera {head} {{ out[{index}] ← a + b }}\n}}"
            )
        };
        accepted(&kernel("[i, j]"));
        declined(&kernel("[j, i]"), "write_not_own_coordinate");
    }
}

#[test]
fn lockstep_lane_without_a_named_axis_cannot_write_shared_storage() {
    accepted(&kernel("itera ex src cum other filum lane sit a cum b { }"));
    declined(
        &kernel("itera ex src cum other, ab 0 ‥ 4 filum lane sit a cum b, r { out[r] ← a + b }"),
        "write_not_own_coordinate",
    );
}

#[test]
fn lockstep_lane_rejects_unproved_and_unequal_extents() {
    for (first, other, reason) in [("4", "5", "extent_mismatch"), ("N", "M", "unproven_extent")] {
        declined(
            &format!(
                "@ nucleum\n@ publica\nfunctio k<magnitudo N, magnitudo M>(de tensor<f32, [{first}]> src, de tensor<f32, [{other}]> other) → vacuum {{\n itera ex src cum other apud [i] filum lane sit a cum b {{ }}\n}}"
            ),
            reason,
        );
    }
}

#[test]
fn mixed_lockstep_lane_keeps_thread_exit_rules() {
    use radix_diagnostics::DiagnosticId;
    let cases = [
        (
            "itera ex src cum other apud [i] filum lane sit a cum b { redde filum }",
            DiagnosticId::ReturnThreadLoweringPending,
        ),
        (
            "itera ab 0 ‥ 3, ex src cum other apud [i, j] filum lane sit r, a cum b { rumpe }",
            DiagnosticId::BreakInThreadBody,
        ),
    ];
    for (body, issue) in cases {
        let result = analyze_source_la(&kernel(body));
        assert!(
            result
                .diagnostics
                .iter()
                .any(|error| error.diagnostic_id == Some(issue)),
            "{body}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn a_threaded_lockstep_cannot_share_tensor_storage_between_sources() {
    declined(
        &kernel("itera ex src cum src apud [i] filum lane sit a cum b { out[i] ← a + b }"),
        "source_alias",
    );
}
