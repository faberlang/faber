//! One user violation reports one primary diagnostic, not a cascading pair.
//!
//! Three store and capture sites used to announce the same violation twice:
//! an implicit integer-to-float store reported `E0905` and then `E0900` on the
//! same initializer, a capturing closure passed to a capture-free slot
//! reported `E0877` and then `E0825` on the same argument, and capturing a
//! bounded `ref` view reported `E1538` and then `E1664` on the same closure.
//! Each pair names one error; the secondary is suppressed. Independent errors
//! on other expressions keep reporting.

use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;

fn analyze(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn error_ids(source: &str) -> Vec<Option<DiagnosticId>> {
    analyze(source)
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .map(|diagnostic| diagnostic.diagnostic_id)
        .collect()
}

/// The annotated declaration and the assignment share the store funnel, so
/// both a declaration and a later assignment of one integer into a float slot
/// report the conversion refusal alone.
#[test]
fn typed_integer_into_float_store_reports_the_conversion_refusal_once() {
    for source in [
        "main {\n    let signed n ← 1\n    let f64 g ← n\n}\n",
        "main {\n    let signed n ← 1\n    mut f64 g ← 0.0\n    g ← n\n}\n",
        "fn half() → f64 {\n    let signed n ← 1\n    return n\n}\nmain {}\n",
    ] {
        assert_eq!(
            error_ids(source),
            vec![Some(DiagnosticId::IntegerToFloatRequiresConversion)],
            "{source}"
        );
    }
}

/// Two independent integer-into-float stores are two violations, each named
/// once; suppressing the cascade never merges them.
#[test]
fn independent_integer_into_float_stores_each_report_once() {
    let source = "main {\n    let signed n ← 1\n    let f64 g ← n\n    let signed m ← 2\n    let f64 h ← m\n}\n";
    assert_eq!(
        error_ids(source),
        vec![
            Some(DiagnosticId::IntegerToFloatRequiresConversion),
            Some(DiagnosticId::IntegerToFloatRequiresConversion),
        ]
    );
}

/// A capturing closure passed where a capture-free function type is expected
/// reports the argument's expected-type refusal, not that refusal plus the
/// generic argument mismatch.
#[test]
fn capturing_closure_argument_reports_the_expected_type_refusal_once() {
    let source = "fn apply((signed) → signed f, signed x) → signed {\n    return f(x)\n}\n\nmain {\n    let signed offset ← 10\n    let (signed) capture → signed add_offset ← fn (signed x) capture → signed ∴ x + offset\n    apply(add_offset, 5)\n}\n";
    assert_eq!(
        error_ids(source),
        vec![Some(DiagnosticId::ExpressionTypeMismatch)]
    );
}

/// A plain callable passed where a `static` function type is expected reports
/// the expected-type refusal once, without a cascading argument mismatch.
#[test]
fn plain_callable_to_static_slot_reports_expected_type_refusal_once() {
    let source = "fn apply((signed) static → signed f, signed x) → signed {\n    return f(x)\n}\n\nmain {\n    let (signed) → signed plain ← fn (signed x) → signed ∴ x + 1\n    apply(plain, 5)\n}\n";
    assert_eq!(
        error_ids(source),
        vec![Some(DiagnosticId::ExpressionTypeMismatch)]
    );
}

/// A `static` callable passed where a `static` function type is expected
/// compiles with zero diagnostics.
#[test]
fn static_callable_to_static_slot_compiles_with_zero_diagnostics() {
    let source = "fn apply((signed) static → signed f, signed x) → signed {\n    return f(x)\n}\n\nmain {\n    let (signed) static → signed static_fn ← fn (signed x) static → signed ∴ x + 1\n    apply(static_fn, 5)\n}\n";
    let fixture = analyze(source);
    assert!(
        fixture.diagnostics.is_empty(),
        "expected zero diagnostics, got: {:?}",
        fixture.diagnostics
    );
}

/// Two separate capture-passing calls are two violations, each named once.
#[test]
fn independent_capturing_closure_arguments_each_report_once() {
    let source = "fn apply((signed) → signed f, signed x) → signed {\n    return f(x)\n}\n\nmain {\n    let signed offset ← 10\n    let (signed) capture → signed add_one ← fn (signed x) capture → signed ∴ x + offset\n    let (signed) capture → signed add_two ← fn (signed x) capture → signed ∴ x + offset\n    apply(add_one, 5)\n    apply(add_two, 6)\n}\n";
    assert_eq!(
        error_ids(source),
        vec![
            Some(DiagnosticId::ExpressionTypeMismatch),
            Some(DiagnosticId::ExpressionTypeMismatch),
        ]
    );
}

/// A captured bounded `ref` view is the closure escape refusal alone; the
/// same view is not announced again as a bounded-buffer capture.
#[test]
fn captured_ref_view_reports_the_escape_refusal_once() {
    let source = "main {\n    let list<signed, size 4> a ← [1, 2, 3, 4]\n    ref list<signed, size 4> b ← a\n    let () capture → signed read ← fn () capture → signed ∴ b[0]\n}\n";
    assert_eq!(
        error_ids(source),
        vec![Some(DiagnosticId::RefViewEscapeClosure)]
    );
}

/// A closure that also captures a plain bounded buffer keeps that buffer's
/// own capture refusal beside the view escape.
#[test]
fn captured_ref_view_does_not_hide_a_plain_bounded_buffer_capture() {
    let source = "main {\n    let list<signed, size 4> a ← [1, 2, 3, 4]\n    ref list<signed, size 4> b ← a\n    let () capture → signed read ← fn () capture → signed ∴ b[0]\n    let list<signed, size 4> values ← [1, 2, 3, 4]\n    let () capture → signed plain ← fn () capture → signed ∴ values[0]\n}\n";
    assert_eq!(
        error_ids(source),
        vec![
            Some(DiagnosticId::RefViewEscapeClosure),
            Some(DiagnosticId::BoundedBufferCapture),
        ]
    );
}

#[test]
fn distinct_captured_ref_views_each_report_once_in_stable_order() {
    for expression in ["b[0] + d[0] + b[1]", "d[0] + b[0] + b[1]"] {
        for plain_buffer in [false, true] {
            let extra = if plain_buffer { " + values[0]" } else { "" };
            let source = format!(
                "main {{\n    let list<signed, size 4> a ← [1, 2, 3, 4]\n    let list<signed, size 4> c ← [5, 6, 7, 8]\n    ref list<signed, size 4> b ← a\n    ref list<signed, size 4> d ← c\n    let list<signed, size 4> values ← [1, 2, 3, 4]\n    let () capture → signed read ← fn () capture → signed ∴ {expression}{extra}\n}}\n"
            );
            let fixture = analyze(&source);
            let errors: Vec<_> = fixture
                .diagnostics
                .iter()
                .filter(|d| d.is_error())
                .collect();
            let expected = if plain_buffer {
                vec![
                    (DiagnosticId::RefViewEscapeClosure, "b"),
                    (DiagnosticId::RefViewEscapeClosure, "d"),
                    (DiagnosticId::BoundedBufferCapture, "values"),
                ]
            } else {
                vec![
                    (DiagnosticId::RefViewEscapeClosure, "b"),
                    (DiagnosticId::RefViewEscapeClosure, "d"),
                ]
            };
            let actual: Vec<_> = errors
                .iter()
                .map(|d| {
                    (
                        d.diagnostic_id.unwrap(),
                        d.args
                            .iter()
                            .find(|a| a.name == "name")
                            .unwrap()
                            .value
                            .as_str(),
                    )
                })
                .collect();
            assert_eq!(actual, expected, "{source}: {errors:?}");
        }
    }
}

#[test]
fn tensor_view_capture_query_still_distinguishes_views() {
    for (initializer, expected) in [("base.transpose()", 1), ("base", 0)] {
        let source = format!(
            r"
main {{
    let list<f32> data ← [1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [2, 2]> base ← data ↦ tensor<f32, [2, 2]>
    let tensor<f32, [2, 2]> view ← {initializer}
    let () capture → signed read ← fn () capture → signed ∴ view.length()
}}
"
        );
        let fixture = analyze(&source);
        assert_eq!(
            fixture
                .diagnostics
                .iter()
                .filter(|d| d.diagnostic_id == Some(DiagnosticId::TensorViewEscape))
                .count(),
            expected,
            "{source}: {:?}",
            fixture.diagnostics
        );
    }
}

#[test]
fn skill_diagnostic_examples_probe() {
    use DiagnosticId::*;
    for (name, source, expected) in [
        (
            "module let",
            "let signed N ← 5\nmain {}\n",
            vec![TopLevelBinding],
        ),
        (
            "module arrow const",
            "const signed N ← 5\nmain {}\n",
            vec![RuntimeConstRetired],
        ),
        ("module const", "const signed N = 5\nmain {}\n", vec![]),
        (
            "local const",
            "main { const signed n ← 5 }\n",
            vec![RuntimeConstRetired],
        ),
        (
            "direct mutation",
            "main { let list<signed> xs ← [1]\n xs.append(3) }\n",
            vec![ImperativusOperatorMethodRequiresMutReceiver],
        ),
        (
            "nested mutation",
            "class P { let list<signed> xs }\nmain { let P p ← P { xs ← [] }\n p.xs.append(3) }\n",
            vec![MutatingReceiverThroughConst],
        ),
        (
            "list length",
            "main { let list<signed> xs ← [1]\n let _ n ← xs.length }\n",
            vec![LengthIsMethod],
        ),
        (
            "set length",
            "main { let set<signed> xs ← empty\n let _ n ← xs.length }\n",
            vec![TypeHasNoField],
        ),
        (
            "closure arrow",
            "main { let list<signed> xs ← [1]\n let _ ys ← xs.map(fn (signed x) -> signed ∴ x + 1) }\n",
            vec![ClosureBodyStart],
        ),
        (
            "expression arrow",
            "main { let signed x -> 5 }\n",
            vec![AsciiOperatorRetired],
        ),
        (
            "assignment",
            "main { let signed n ← 1\n mut f64 f ← 0.0\n f ← n }\n",
            vec![IntegerToFloatRequiresConversion],
        ),
        (
            "conversion",
            "main { let signed n ← 1\n let f64 f ← n }\n",
            vec![IntegerToFloatRequiresConversion],
        ),
        (
            "mismatch",
            "main { let f64 f ← \"x\" }\n",
            vec![ExpressionTypeMismatch, InitializerAnnotationMismatch],
        ),
        (
            "fixed",
            "class P { mut list<signed> xs }\nconst signed N = 5\nmain { mut P p ← P { xs ← [] }\n p.xs.append(3)\n let list<signed> xs ← [1]\n let _ a ← xs.length()\n let set<signed> s ← empty\n let _ b ← s.length()\n let _ ys ← xs.map(fn (signed x) → signed ∴ x + 1)\n let signed n ← 1\n let f64 f ↤ n\n let f64 g ← n ↦ f64 }\n",
            vec![],
        ),
    ] {
        assert_eq!(
            error_ids(source),
            expected.into_iter().map(Some).collect::<Vec<_>>(),
            "{name}: {source}"
        );
    }
}
