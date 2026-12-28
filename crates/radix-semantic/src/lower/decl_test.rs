//! Purity gate for `@ conversion` function bodies (CTR-04).
//!
//! A marked row is a pure re-presentation, so a mutation anywhere in the body
//! fails closed with `conversion_impure_body`, however deeply the control flow
//! nests it. Each test hides one mutation inside one construct and nothing
//! else, so a gate that only inspects the top-level statement list (and plain
//! `Block` expressions) lets the program through.

use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

const IMPURE: DiagnosticId = DiagnosticId::ConversionImpureBody;

const PRELUDE: &str = "\
class Celsius {
    mut float degrees
}

class Fahrenheit {
    mut float degrees
}

class Reading {
    mut signed value
}

union Condicio {
    Agens,
    Iners
}

";

/// The fixtures are written in the English surface.
fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn assert_rejects_with_id_en(source: &str, expected: DiagnosticId) {
    let fixture = analyze_en(source);
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.is_error() && diagnostic.diagnostic_id == Some(expected)),
        "expected diagnostic {expected:?}, got: {:?}",
        fixture.diagnostics
    );
}

/// One conversion `Celsius → Fahrenheit` whose body is `BODY` followed by a
/// pure `return`.
fn celsius_conversion(body: &str) -> String {
    let template = "\
@ conversion
fn toFahrenheit(Celsius c) → Fahrenheit {
BODY
    return Fahrenheit { degrees = c.degrees * 9.0 / 5.0 + 32.0 }
}
";
    format!("{PRELUDE}{}", template.replace("BODY", body))
}

fn assert_body_is_impure(body: &str) {
    assert_rejects_with_id_en(&celsius_conversion(body), IMPURE);
}

#[test]
fn top_level_assignment_is_still_impure() {
    assert_body_is_impure("    c.degrees ← 1.0");
}

#[test]
fn mutation_inside_if_then_branch_is_impure() {
    assert_body_is_impure(
        "    if c.degrees ≻ 0.0 {
        c.degrees ← 1.0
    }",
    );
}

#[test]
fn mutation_inside_if_else_branch_is_impure() {
    assert_body_is_impure(
        "    if c.degrees ≻ 0.0 {
        print \"positive\"
    }
    else {
        c.degrees ← 1.0
    }",
    );
}

#[test]
fn mutable_local_inside_if_is_impure() {
    assert_body_is_impure(
        "    if c.degrees ≻ 0.0 {
        mut float d ← c.degrees
        print d
    }",
    );
}

#[test]
fn mutation_inside_guarded_iteration_is_impure() {
    assert_body_is_impure(
        "    for ∞ while c.degrees ≺ 1.0 {
        c.degrees ← c.degrees + 1.0
    }",
    );
}

#[test]
fn mutation_inside_iteration_is_impure() {
    assert_body_is_impure(
        "    for range 0‥3 {
        c.degrees ← 1.0
    }",
    );
}

#[test]
fn mutation_inside_do_in_iteration_is_impure() {
    assert_body_is_impure(
        "    for ∞ {
        do { c.degrees ← 1.0 }
        break
    }",
    );
}

#[test]
fn mutation_inside_custodi_clause_is_impure() {
    assert_body_is_impure(
        "    guard {
        if c.degrees ≺ 0.0 {
            c.degrees ← 0.0
            return Fahrenheit { degrees = 0.0 }
        }
    }",
    );
}

#[test]
fn increment_inside_nested_control_flow_is_impure() {
    let source = format!(
        "{PRELUDE}\
@ conversion
fn toFahrenheit(Reading r) → Fahrenheit {{
    for range 0‥3 {{
        if r.value ≻ 0 {{
            r.value ↑
        }}
    }}
    return Fahrenheit {{ degrees = 0.0 }}
}}
"
    );
    assert_rejects_with_id_en(&source, IMPURE);
}

#[test]
fn mutation_inside_match_arm_is_impure() {
    let source = format!(
        "{PRELUDE}\
@ conversion
fn toReading(Condicio s) → Reading {{
    let Reading out ← Reading {{ value = 0 }}
    match s {{
        case Agens {{
            out.value ← 1
        }}
        case Iners {{
            print \"iners\"
        }}
    }}
    return out
}}
"
    );
    assert_rejects_with_id_en(&source, IMPURE);
}

#[test]
fn control_flow_without_mutation_stays_pure() {
    let fixture = analyze_en(&celsius_conversion(
        "    if c.degrees ≺ 0.0 {
        return Fahrenheit { degrees = 0.0 }
    }
    else {
        print \"warm\"
    }
    for range 0‥3 {
        print c.degrees
    }",
    ));
    assert!(
        fixture
            .diagnostics
            .iter()
            .all(|diagnostic| diagnostic.diagnostic_id
                != Some(radix_diagnostics::DiagnosticId::ConversionImpureBody)),
        "pure control flow must not trip the purity gate: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn immutable_let_conversion_assign_stays_pure() {
    let fixture = analyze_en(
        "\
class Boxed {
    let string text
}

@ conversion
fn box_value(value raw) → Boxed {
    let string text ↤ raw ⊥ \"\"
    return Boxed { text ← text }
}
",
    );
    assert!(
        fixture
            .diagnostics
            .iter()
            .all(|diagnostic| diagnostic.diagnostic_id
                != Some(radix_diagnostics::DiagnosticId::ConversionImpureBody)),
        "immutable `let T x ↤ expr` initializer must stay pure: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn mutable_and_reassignment_conversion_assign_remain_impure() {
    assert_body_is_impure("    mut signed n ↤ c.degrees via trunc ⊥ 0\n    print n");
    assert_body_is_impure("    c.degrees ↤ 1");
}

#[test]
fn readonly_modifier_is_explicit_in_callable_qualifiers() {
    use radix_syntax::FuncModifier;

    let plain = super::callable_qualifiers_from_modifiers(&[]);
    assert!(!plain.is_readonly);
    let pure = super::callable_qualifiers_from_modifiers(&[FuncModifier::Pure]);
    assert!(pure.is_pure);
    assert!(!pure.is_readonly);
    let readonly = super::callable_qualifiers_from_modifiers(&[FuncModifier::Unchanged]);
    assert!(readonly.is_readonly);
    assert!(!readonly.is_pure);
    assert!(!readonly.is_capturing);
}

#[test]
fn readonly_qualifier_survives_closure_side_table() {
    let mut resolver = crate::Resolver::new();
    let id = radix_hir::HirId(1);
    let qualifiers =
        super::callable_qualifiers_from_modifiers(&[radix_syntax::FuncModifier::Unchanged]);
    resolver.record_clausura_qualifiers(id, qualifiers);
    assert_eq!(resolver.clausura_qualifiers(id), qualifiers);
    assert!(
        !resolver
            .clausura_qualifiers(radix_hir::HirId(2))
            .is_readonly
    );
}

#[test]
fn static_modifier_is_explicit_in_callable_qualifiers() {
    use radix_syntax::FuncModifier;

    let plain = super::callable_qualifiers_from_modifiers(&[]);
    assert!(!plain.is_static);
    let pure_static =
        super::callable_qualifiers_from_modifiers(&[FuncModifier::Pure, FuncModifier::Static]);
    assert!(pure_static.is_pure);
    assert!(pure_static.is_static);
    assert!(!pure_static.is_readonly);
    assert!(!pure_static.is_capturing);

    let mut resolver = crate::Resolver::new();
    let id = radix_hir::HirId(7);
    let static_only = super::callable_qualifiers_from_modifiers(&[FuncModifier::Static]);
    resolver.record_clausura_qualifiers(id, static_only);
    assert_eq!(resolver.clausura_qualifiers(id), static_only);
    assert!(!resolver.clausura_qualifiers(radix_hir::HirId(8)).is_static);
}

#[test]
fn arena_modifier_lowers_to_hir_function_flag() {
    let fixture = analyze_en(
        "\
fn scratch(ref string s) arena → signed {
    return 0
}

fn combo() pure arena → signed {
    return 1
}

class Worker {
    fn run() arena → signed {
        return 2
    }
}
",
    );
    let errors: Vec<_> = fixture
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    let hir = fixture.result.hir.as_ref().expect("expected HIR");
    let mut found_scratch = false;
    let mut found_combo = false;
    let mut found_run = false;
    for item in &hir.items {
        match &item.kind {
            radix_hir::HirItemKind::Function(func) => {
                let name = fixture.interner.resolve(func.name);
                if name == "scratch" {
                    assert!(func.is_arena);
                    assert!(!func.is_pure);
                    found_scratch = true;
                } else if name == "combo" {
                    assert!(func.is_arena);
                    assert!(func.is_pure);
                    found_combo = true;
                }
            }
            radix_hir::HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    let name = fixture.interner.resolve(method.func.name);
                    if name == "run" {
                        assert!(method.func.is_arena);
                        found_run = true;
                    }
                }
            }
            _ => {}
        }
    }
    assert!(found_scratch && found_combo && found_run);
}

#[test]
fn mutable_conversion_source_is_rejected() {
    let source = format!(
        "{PRELUDE}\n@ conversion\nfn toFahrenheit(mut Celsius c) → Fahrenheit {{\n    return Fahrenheit {{ degrees = c.degrees }}\n}}\n"
    );
    assert_rejects_with_id_en(&source, DiagnosticId::ConversionSignature);
}
