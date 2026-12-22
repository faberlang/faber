//! Echo rule for the `axis` marker: a parameter declared
//! `axis int a` is called `axis <expr>`; a bare argument is refused; `axis`
//! before an argument of a plain parameter is refused; inside the function
//! the parameter is an ordinary int and passing it on writes the word again.
//! Fixtures use latin spellings because the radix unit-test harness compiles
//! bare source without the en-locale lex pack.

use crate::test_support::{analyze_ok_la, assert_rejects_with_id_la};

const DEFS: &str = "functio rows(axis signatus a) → signatus { redde a + 1 }\n\
functio plain(signatus a) → signatus { redde a }\n\
functio pass(axis signatus a) → signatus { redde rows(axis a) }\n";

fn call(body: &str) -> String {
    format!("{DEFS}incipit {{\n    {body}\n}}")
}

#[test]
fn axis_marker_marked_call_is_accepted() {
    let source = "functio rows(axis signatus a) → signatus { redde a + 1 }\n\
functio plain(signatus a) → signatus { redde a }\n\
functio pass(axis signatus a) → signatus { redde rows(axis a) }\n\
incipit {\n    sit signatus x ← rows(axis 1)\n    sit signatus y ← plain(2)\n    sit signatus z ← pass(axis 3)\n}";
    let _ = analyze_ok_la(source);
}

#[test]
fn axis_marker_bare_argument_to_axis_parameter_is_required() {
    assert_rejects_with_id_la(
        &call("sit signatus x ← rows(1)"),
        radix_diagnostics::DiagnosticId::AxisMarkerRequired,
    );
}

#[test]
fn axis_marker_on_plain_parameter_is_unexpected() {
    assert_rejects_with_id_la(
        &call("sit signatus x ← plain(axis 1)"),
        radix_diagnostics::DiagnosticId::AxisMarkerUnexpected,
    );
}

#[test]
fn axis_builtin_rms_norm_axis_marker_accepted() {
    let source = r"functio norm(tf32[2, 8] x, tf32[8] gamma) → tf32[2, 8] {
    redde x.rms_norm(axis 1, 1e-5, gamma)
}";
    let _ = analyze_ok_la(source);
}

#[test]
fn axis_builtin_laminatio_axis_marker_accepted() {
    let source = r"functio norm(tf32[2, 8] x, tf32[8] gamma, tf32[8] beta) → tf32[2, 8] {
    redde x.layer_norm(axis 1, 1e-5, gamma, beta)
}";
    let _ = analyze_ok_la(source);
}

#[test]
fn axis_marker_parameter_is_a_plain_int_inside() {
    let source = "functio rows(axis signatus a) → signatus {\n    sit signatus b ← a * 2\n    redde b + a\n}\nincipit {\n    sit signatus x ← rows(axis 2)\n}";
    let _ = analyze_ok_la(source);
}

// --- SOFTAXIS: `softmax(axis n)` names the last axis only ---

/// Every method call's surface name and argument count in analyzed HIR.
struct MethodCallCollector {
    calls: Vec<(radix_lexer::Symbol, usize)>,
}

impl radix_hir::visit::HirVisitor for MethodCallCollector {
    fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
        if let radix_hir::HirExpressionKind::MethodCall(_, name, _, args, _) = &expr.kind {
            self.calls.push((*name, args.len()));
        }
        radix_hir::visit::walk_expr(self, expr);
    }
}

#[test]
fn softmax_axis_last_is_accepted_and_cleared() {
    let source = r"functio rows(tf32[2, 8] x) → tf32[2, 8] {
    redde x.softmax(axis 1)
}";
    let fixture = analyze_ok_la(source);
    let mut collector = MethodCallCollector { calls: Vec::new() };
    radix_hir::visit::walk_program(&mut collector, fixture.hir.as_ref().expect("hir"));
    assert!(
        collector
            .calls
            .iter()
            .any(|(name, arity)| { fixture.interner.resolve(*name) == "softmax" && *arity == 0 }),
        "the explicit last axis clears to the bare call: {:?}",
        collector.calls
    );
}

#[test]
fn softmax_axis_bare_call_stays_accepted() {
    let source = r"functio rows(tf32[2, 8] x) → tf32[2, 8] {
    redde x.softmax()
}";
    let _ = analyze_ok_la(source);
}

#[test]
fn softmax_axis_rank_one_last_is_accepted() {
    let source = r"functio vector(tf32[8] x) → tf32[8] {
    redde x.softmax(axis 0)
}";
    let _ = analyze_ok_la(source);
}

#[test]
fn axis_indexed_gather_scatter_checks() {
    let prefix = "functio f(tf32[2, 3] x, tensor<i32, [4]> ids, tf32[2, 4] updates, signatus k) → tf32[2, 3] {\n";
    let source = |body: &str| format!("{prefix} {body}\n}}");
    let _ = analyze_ok_la(&source(
        "sit tf32[2, 4] y ← x.gather(axis 1, ids)\n redde x.scatter<via summa>(axis 1, ids, updates)",
    ));
    for (body, expected) in [
        (
            "redde x.scatter(1, ids, updates)",
            radix_diagnostics::DiagnosticId::AxisMarkerRequired,
        ),
        (
            "redde x.scatter(axis 1, axis ids, updates)",
            radix_diagnostics::DiagnosticId::AxisMarkerUnexpected,
        ),
        (
            "redde x.scatter<via bogus>(axis 1, ids, updates)",
            radix_diagnostics::DiagnosticId::ScatterPolicyInvalid,
        ),
        (
            "redde x.scatter(axis k, ids, updates)",
            radix_diagnostics::DiagnosticId::IndexedAxisNotConstant,
        ),
    ] {
        assert_rejects_with_id_la(&source(body), expected);
    }
}

#[test]
fn axis_indexed_shape_and_range_rejections() {
    let _ = analyze_ok_la(
        "functio f(tf32[2, 3] x, tensor<i32, [4]> ids, tf32[4, 3] updates) → tf32[2, 3] { redde x.scatter(axis 0, ids, updates) }",
    );
    for (source, id) in [
        (
            "functio f(tf32[2, 3] x, tensor<u32, [4]> ids, tf32[3, 4] updates) → tf32[2, 3] { redde x.scatter(axis 1, ids, updates) }",
            radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
        ),
        (
            "functio f(tf32[2, 3] x, tensor<u32, [4]> ids, tf32[2, 4] updates) → tf32[2, 3] { redde x.scatter(axis 2, ids, updates) }",
            radix_diagnostics::DiagnosticId::AxisReductionOutOfRange,
        ),
        (
            "functio f(tf32[2, 3] x, tensor<i32, [4]> ids) → tf32[2, 4] { redde x.gather(axis 2, ids) }",
            radix_diagnostics::DiagnosticId::AxisReductionOutOfRange,
        ),
        (
            "functio f(tf32[2, 3] x, tensor<i32, [4]> ids, tf32[4, 2] updates) → tf32[2, 3] { redde x.scatter(axis 0, ids, updates) }",
            radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
        ),
        (
            "functio f(tf32[2, 3] x, tensor<i32, [4]> ids) → tf32[2, 4] { redde x.gather(axis -1, ids) }",
            radix_diagnostics::DiagnosticId::IndexedAxisNotConstant,
        ),
    ] {
        assert_rejects_with_id_la(source, id);
    }
}

#[test]
fn axis_indexed_gather_rejects_float_ids_and_old_gather_rejects_i32() {
    for source in [
        "functio f(tf32[2, 3] x, tensor<f32, [4]> ids) → tf32[2, 4] { redde x.gather(axis 1, ids) }",
        "functio f(tf32[2, 3] x, tensor<i32, [4]> ids) → tf32[4, 3] { redde x.gather(ids) }",
        "functio f(tf32[2, 3] x, tensor<i32, [2, 2]> ids) → tf32[2, 4] { redde x.gather(axis 1, ids) }",
        "functio f(tf32[2, 3] x, lista<i32> ids) → tf32[2, 4] { redde x.gather(axis 1, ids) }",
    ] {
        assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
        );
    }
}

#[test]
fn axis_indexed_scatter_policy_domain_forwarding() {
    let sig = "(tf32[2, 3] x, tensor<i32, [4]> ids, tf32[2, 4] updates) → tf32[2, 3]";
    for policy in ["summa", "factum", "maxima", "minima"] {
        let direct =
            format!("functio f{sig} {{ redde x.scatter<via {policy}>(axis 1, ids, updates) }}");
        let forwarded = format!(
            "functio f<via V ∈ [{policy}]>{sig} {{ redde x.scatter<via V>(axis 1, ids, updates) }}"
        );
        let _ = analyze_ok_la(&direct);
        let _ = analyze_ok_la(&forwarded);
    }
    let hole = format!("functio f{sig} {{ redde x.scatter<via _>(axis 1, ids, updates) }}");
    assert_rejects_with_id_la(&hole, radix_diagnostics::DiagnosticId::PolicyHoleUnsolved);
    let bad = format!(
        "functio f<via V ∈ [summa, bogus]>{sig} {{ redde x.scatter<via V>(axis 1, ids, updates) }}"
    );
    assert_rejects_with_id_la(&bad, radix_diagnostics::DiagnosticId::PolicyDomainNotSubset);
    let bad_direction = format!(
        "functio f<via V ∈ [ascendens]>{sig} {{ redde x.scatter<via V>(axis 1, ids, updates) }}"
    );
    assert_rejects_with_id_la(
        &bad_direction,
        radix_diagnostics::DiagnosticId::PolicyDomainNotSubset,
    );
    let direct_direction =
        format!("functio f{sig} {{ redde x.scatter<via ascendens>(axis 1, ids, updates) }}");
    assert_rejects_with_id_la(
        &direct_direction,
        radix_diagnostics::DiagnosticId::ScatterPolicyInvalid,
    );
    let bad_direct =
        format!("functio f{sig} {{ redde x.scatter<via bogus>(axis 1, ids, updates) }}");
    assert_rejects_with_id_la(
        &bad_direct,
        radix_diagnostics::DiagnosticId::ScatterPolicyInvalid,
    );
}

#[test]
fn axis_indexed_scatter_forwarded_policy_call_checks_substitution() {
    let source = r"functio inner<via V ∈ [summa]>(tf32[2, 3] x, tensor<i32, [4]> ids, tf32[2, 4] updates) → tf32[2, 3] {
    redde x.scatter<via V>(axis 1, ids, updates)
}
functio outer<via W ∈ [summa]>(tf32[2, 3] x, tensor<i32, [4]> ids, tf32[2, 4] updates) → tf32[2, 3] {
    redde inner<via W>(x, ids, updates)
}
functio caller(tf32[2, 3] x, tensor<i32, [4]> ids, tf32[2, 4] updates) → tf32[2, 3] {
    redde outer<via summa>(x, ids, updates)
}";
    let _ = analyze_ok_la(source);
    assert_rejects_with_id_la(
        &source.replace("outer<via summa>(x", "outer<via bogus>(x"),
        radix_diagnostics::DiagnosticId::PolicyArgOutsideDomain,
    );
}

#[test]
fn axis_indexed_english_surfaces_and_rejections() {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
    let check = |body: &str| {
        let source = format!(
            "fn f(tf32[2, 3] x, tensor<i32, [4]> ids, tf32[2, 4] updates, signed k) → tf32[2, 3] {{ {body} }}\nmain {{}}"
        );
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(pack.clone());
        crate::test_support::analyze_source_with_config(&source, config)
    };
    assert!(check("let tf32[2, 4] y ← x.gather(axis 1, ids)\n return x.scatter<via sum>(axis 1, ids, updates)").is_ok());
    for (body, expected) in [
        (
            "return x.scatter(1, ids, updates)",
            radix_diagnostics::DiagnosticId::AxisMarkerRequired,
        ),
        (
            "return x.scatter(axis 1, axis ids, updates)",
            radix_diagnostics::DiagnosticId::AxisMarkerUnexpected,
        ),
        (
            "return x.scatter<via bogus>(axis 1, ids, updates)",
            radix_diagnostics::DiagnosticId::ScatterPolicyInvalid,
        ),
        (
            "return x.scatter(axis k, ids, updates)",
            radix_diagnostics::DiagnosticId::IndexedAxisNotConstant,
        ),
        (
            "return x.scatter(axis 1, ids)",
            radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
        ),
    ] {
        let result = check(body);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(expected)),
            "{body}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn axis_indexed_scalar_form_rank_one_shape_checks() {
    // A bare extent such as `tensor<f32, 3>` is a rank-one shape, so the axis
    // and replaced/update extents are checked exactly as for `tensor<f32, [3]>`.
    let _ = analyze_ok_la(
        "functio f(tensor<f32, 3> x, tensor<u32, [4]> ids) → tensor<f32, 4> { redde x.gather(axis 0, ids) }",
    );
    // The updates shape keeps its authored tuple form while the receiver is a
    // bare one-axis extent: the extents agree, so the call is valid.
    let _ = analyze_ok_la(
        "functio f(tensor<f32, 3> x, tensor<u32, [4]> ids, tf32[4] updates) → tensor<f32, 3> { redde x.scatter(axis 0, ids, updates) }",
    );
    let _ = analyze_ok_la(
        "functio f(tensor<f32, 3> x, tensor<u32, [4]> ids, tensor<f32, 4> updates) → tensor<f32, 3> { redde x.scatter(axis 0, ids, updates) }",
    );
    // A tuple receiver and a bare updates extent are the same rank-one law.
    let _ = analyze_ok_la(
        "functio f(tf32[3] x, tensor<u32, [4]> ids, tensor<f32, 4> updates) → tf32[3] { redde x.scatter(axis 0, ids, updates) }",
    );
    for (source, id) in [
        (
            "functio f(tensor<f32, 3> x, tensor<u32, [4]> ids) → tensor<f32, 4> { redde x.gather(axis 1, ids) }",
            radix_diagnostics::DiagnosticId::AxisReductionOutOfRange,
        ),
        (
            "functio f(tensor<f32, 3> x, tensor<u32, [4]> ids, tensor<f32, 5> updates) → tensor<f32, 3> { redde x.scatter(axis 0, ids, updates) }",
            radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
        ),
        (
            "functio f(tensor<f32, 3> x, tensor<u32, [4]> ids, tf32[5] updates) → tensor<f32, 3> { redde x.scatter(axis 0, ids, updates) }",
            radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
        ),
        (
            "functio f(tf32[3] x, tensor<u32, [4]> ids, tensor<f32, 5> updates) → tf32[3] { redde x.scatter(axis 0, ids, updates) }",
            radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
        ),
    ] {
        assert_rejects_with_id_la(source, id);
    }
}
