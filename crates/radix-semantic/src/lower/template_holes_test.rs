//! NTH-3: erasure, labeled-actual checking, and template arity at application.
//! NTH-4: semantic HIR and forma parity pins for named template holes.

use crate::test_support;
use radix_hir::{
    HirArrayElement, HirExpression, HirExpressionKind, HirLiteral, HirObjectKey, HirStatementKind,
};
use std::fmt::Write;

fn entry_init(unit: &test_support::AnalyzedFixture) -> &HirExpression {
    let hir = unit.hir.as_ref().expect("hir");
    let entry = hir.entry.as_ref().expect("entry");
    entry
        .statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => local.init.as_ref(),
            _ => None,
        })
        .expect("entry local initializer")
}

fn describe_arg(unit: &test_support::AnalyzedFixture, kind: &HirExpressionKind) -> String {
    match kind {
        HirExpressionKind::Literal(HirLiteral::String(symbol)) => {
            format!("str:{}", unit.interner.resolve(*symbol))
        }
        HirExpressionKind::Literal(HirLiteral::Int(value)) => format!("signed:{value}"),
        HirExpressionKind::Literal(HirLiteral::Bool(value)) => format!("bool:{value}"),
        _ => format!("{kind:?}"),
    }
}

fn format_application(source: &str) -> (String, Vec<String>) {
    let unit = test_support::analyze_ok_la(source);
    let init = entry_init(&unit);
    let HirExpressionKind::FormatCall(template, args) = &init.kind else {
        panic!("expected Scriptum, got {:?}", init.kind);
    };
    (
        unit.interner.resolve(*template).to_owned(),
        args.iter()
            .map(|arg| describe_arg(&unit, &arg.kind))
            .collect(),
    )
}

fn literal_text(source: &str) -> String {
    let unit = test_support::analyze_ok_la(source);
    let init = entry_init(&unit);
    let HirExpressionKind::Literal(HirLiteral::String(symbol)) = &init.kind else {
        panic!("expected string literal, got {:?}", init.kind);
    };
    unit.interner.resolve(*symbol).to_owned()
}

fn shape_template_text(source: &str) -> String {
    let unit = test_support::analyze_ok_la(source);
    let init = entry_init(&unit);
    let HirExpressionKind::Ascribe {
        entries: Some(entries),
        ..
    } = &init.kind
    else {
        panic!("expected forma Verte, got {:?}", init.kind);
    };
    for field in entries {
        let HirObjectKey::Ident(_) = &field.key else {
            continue;
        };
        let Some(value) = &field.value else {
            continue;
        };
        if let HirExpressionKind::Literal(HirLiteral::String(symbol)) = &value.kind {
            return unit.interner.resolve(*symbol).to_owned();
        }
    }
    panic!("forma capture missing template string, entries={entries:?}");
}

fn shape_capture(source: &str) -> (String, Vec<String>) {
    let unit = test_support::analyze_ok_la(source);
    let init = entry_init(&unit);
    let HirExpressionKind::Ascribe {
        entries: Some(entries),
        ..
    } = &init.kind
    else {
        panic!("expected forma Verte, got {:?}", init.kind);
    };
    let mut template = None;
    let mut params = None;
    for field in entries {
        let HirObjectKey::Ident(key) = &field.key else {
            continue;
        };
        let Some(value) = &field.value else {
            continue;
        };
        match unit.interner.resolve(*key) {
            "template" => {
                let HirExpressionKind::Literal(HirLiteral::String(symbol)) = &value.kind else {
                    panic!("forma template field is not a string: {value:?}");
                };
                template = Some(unit.interner.resolve(*symbol).to_owned());
            }
            "params" => {
                let HirExpressionKind::Array(elements) = &value.kind else {
                    panic!("forma params field is not an array: {value:?}");
                };
                params = Some(
                    elements
                        .iter()
                        .map(|element| match element {
                            HirArrayElement::Expr(expr) => describe_arg(&unit, &expr.kind),
                            HirArrayElement::Spread(expr) => {
                                format!("spread:{:?}", expr.kind)
                            }
                            HirArrayElement::Infer(_) => "shape-hole".to_owned(),
                        })
                        .collect(),
                );
            }
            _ => {}
        }
    }
    (
        template.expect("forma template field"),
        params.expect("forma params field"),
    )
}

#[test]
fn bare_named_hole_literal_stays_raw() {
    let text = literal_text(
        r#"
incipit {
    sit textus raw ← "§{greet} world"
    nota raw
}
"#,
    );
    assert_eq!(text, "§{greet} world");
}

#[test]
fn template_literal_text_keeps_fullwidth_punctuation() {
    let plain = literal_text(
        r#"
incipit {
    sit textus raw ← "a，b、c。é"
    nota raw
}
"#,
    );
    assert_eq!(plain, "a，b、c。é");
    let (template, args) = format_application(
        r#"
incipit {
    sit textus out ← "a，§，b、c。é"("salve")
    nota out
}
"#,
    );
    assert_eq!(template, "a，§，b、c。é");
    assert_eq!(args, vec!["str:salve".to_owned()]);
}

#[test]
fn positional_named_hole_application_erases_to_section_form() {
    let (template, args) = format_application(
        r#"
incipit {
    sit textus out ← "§{greet} world"("salve")
    nota out
}
"#,
    );
    assert_eq!(template, "§ world");
    assert_eq!(args, vec!["str:salve".to_owned()]);
}

#[test]
fn labeled_actual_erases_and_reorders_identically_to_positional() {
    let labeled = format_application(
        r#"
incipit {
    sit textus out ← "§{greet} world"(greet: "salve")
    nota out
}
"#,
    );
    let positional = format_application(
        r#"
incipit {
    sit textus out ← "§ world"("salve")
    nota out
}
"#,
    );
    assert_eq!(labeled, positional);
    assert_eq!(labeled.0, "§ world");
}

#[test]
fn labeled_actuals_reorder_to_hole_positions() {
    let labeled = format_application(
        r#"
incipit {
    sit textus out ← "§{a} §{b}"(b: "two", a: "one")
    nota out
}
"#,
    );
    let positional = format_application(
        r#"
incipit {
    sit textus out ← "§ §"("one", "two")
    nota out
}
"#,
    );
    assert_eq!(labeled, positional);
    assert_eq!(labeled.1, vec!["str:one".to_owned(), "str:two".to_owned()]);
}

#[test]
fn mixed_named_and_anonymous_holes_remain_positional() {
    let (template, args) = format_application(
        r#"
incipit {
    sit textus out ← "§{greet} §"("salve", "mundus")
    nota out
}
"#,
    );
    assert_eq!(template, "§ §");
    assert_eq!(args, vec!["str:salve".to_owned(), "str:mundus".to_owned()]);
}

#[test]
fn repeated_numbered_hole_takes_one_value() {
    let (template, args) = format_application(
        r#"
incipit {
    sit textus out ← "§0, §0, §0, and §1"("her", "me")
    nota out
}
"#,
    );
    assert_eq!(template, "§0, §0, §0, and §1");
    assert_eq!(args, vec!["str:her".to_owned(), "str:me".to_owned()]);
}

#[test]
fn repeated_label_application_takes_one_value() {
    let labeled = format_application(
        r#"
incipit {
    sit textus out ← "§{a} §{a}"(a: "x")
    nota out
}
"#,
    );
    let positional = format_application(
        r#"
incipit {
    sit textus out ← "§{a} §{a}"("x")
    nota out
}
"#,
    );
    assert_eq!(labeled.0, "§0 §0");
    assert_eq!(labeled.1, vec!["str:x".to_owned()]);
    assert_eq!(labeled, positional);
}

#[test]
fn shape_repeated_label_takes_one_value() {
    let template = shape_template_text(
        r#"
incipit {
    sit _ captured ← `§{a} or §{a}`(a: "v")
    nota captured
}
"#,
    );
    assert_eq!(template, "§0 or §0");
}

#[test]
fn labeled_shape_application_erases_template_text() {
    let labeled = shape_template_text(
        r"
incipit {
    sit _ captured ← `hello §{id}`(id: 1)
    nota captured
}
",
    );
    let positional = shape_template_text(
        r"
incipit {
    sit _ captured ← `hello §`(1)
    nota captured
}
",
    );
    assert_eq!(labeled, "hello §");
    assert_eq!(labeled, positional);
}

#[test]
fn labeled_shape_capture_parity_preserves_template_and_positional_params() {
    let labeled = shape_capture(
        r"
incipit {
    sit _ captured ← `hello §{first} §{second}`(second: 2, first: 1)
    nota captured
}
",
    );
    let positional = shape_capture(
        r"
incipit {
    sit _ captured ← `hello § §`(1, 2)
    nota captured
}
",
    );
    assert_eq!(
        labeled,
        (
            "hello § §".to_owned(),
            vec!["signed:1".to_owned(), "signed:2".to_owned()]
        )
    );
    assert_eq!(labeled, positional);
}

#[test]
fn shape_repeated_numbered_hole_takes_one_value() {
    let (template, params) = shape_capture(
        r#"
incipit {
    sit _ captured ← `x = §0 or y = §0`("v")
    nota captured
}
"#,
    );
    assert_eq!(template, "x = §0 or y = §0");
    assert_eq!(params, vec!["str:v".to_owned()]);
}

#[test]
fn bare_shape_literal_keeps_named_hole_text() {
    let text = shape_template_text(
        r"
incipit {
    sit _ captured ← `hello §{id}`
    nota captured
}
",
    );
    assert_eq!(text, "hello §{id}");
}

/// Produce the semantic equivalent of a `radix hir` dump for parity cases.
///
/// `test_support` analyzes every source as the same `test.fab` file. Each parity
/// fixture also pads the shorter call spelling so corresponding HIR spans have
/// equal offsets; only interner-assigned Symbol ids need canonicalization.
fn canonical_hir_dump(source: &str) -> String {
    let unit = test_support::analyze_ok_la(source);
    let hir = unit.hir.as_ref().expect("hir");
    canonicalize_symbol_ids(&format!("{hir:#?}"), &unit)
}

fn assert_hir_dump_eq(label: &str, left: &str, right: &str) {
    let left_dump = canonical_hir_dump(left);
    let right_dump = canonical_hir_dump(right);
    assert_eq!(left_dump, right_dump, "{label} HIR differs");
}

fn canonicalize_symbol_ids(dump: &str, unit: &test_support::AnalyzedFixture) -> String {
    let mut canonical = String::with_capacity(dump.len());
    let mut rest = dump;
    while let Some(start) = rest.find("Symbol(") {
        canonical.push_str(&rest[..start]);
        let after_prefix = &rest[start + "Symbol(".len()..];
        let digit_start = after_prefix
            .find(|character: char| character.is_ascii_digit())
            .expect("Symbol debug output has an integer id");
        let digits = &after_prefix[digit_start..];
        let digit_end = digits
            .find(|character: char| !character.is_ascii_digit())
            .unwrap_or(digits.len());
        let id = digits[..digit_end]
            .parse::<u32>()
            .expect("Symbol debug output has a valid integer id");
        let close = digits[digit_end..]
            .find(')')
            .expect("Symbol debug output closes");
        let end = digit_start + digit_end + close + 1;
        let symbol = radix_lexer::Symbol(id);
        canonical.push_str("Symbol(");
        write!(canonical, "{:?}", unit.interner.resolve(symbol))
            .expect("formatting into String cannot fail");
        canonical.push(')');
        rest = &after_prefix[end..];
    }
    canonical.push_str(rest);
    canonical
}

#[test]
fn labeled_positional_format_hir_parity_dumps_are_byte_identical() {
    let labeled = canonical_hir_dump(
        r#"
incipit {
    sit textus out ← "§{greet} world"(greet: "salve")
    nota out
}
"#,
    );
    let positional = canonical_hir_dump(
        r#"
incipit {
    sit textus out ← "§ world"              ("salve")
    nota out
}
"#,
    );
    let scriptum = canonical_hir_dump(
        r#"
incipit {
    sit textus out ← scriptum(    "§ world", "salve")
    nota out
}
"#,
    );
    assert_eq!(
        labeled, positional,
        "labeled HIR differs from positional HIR"
    );
    assert_eq!(
        positional, scriptum,
        "positional HIR differs from scriptum HIR"
    );
}

#[test]
fn mixed_named_and_anonymous_template_hir_parity_is_positional() {
    assert_hir_dump_eq(
        "§{a} § ≡ § §",
        r#"
incipit {
    sit textus out ← "§{a} §"("one", "two")
    nota out
}
"#,
        r#"
incipit {
    sit textus out ← "§ §"   ("one", "two")
    nota out
}
"#,
    );
}

#[test]
fn explicit_index_before_named_hole_has_positional_hir_parity() {
    assert_hir_dump_eq(
        "§1 §{greet} ≡ §1 §",
        r#"
incipit {
    sit textus out ← "§1 §{greet}"("one", "two")
    nota out
}
"#,
        r#"
incipit {
    sit textus out ← "§1 §"       ("one", "two")
    nota out
}
"#,
    );
}

#[test]
fn named_hole_before_repeated_explicit_index_has_positional_hir_parity() {
    assert_hir_dump_eq(
        "§{greet} §0 ≡ § §0",
        r#"
incipit {
    sit textus out ← "§{greet} §0"("one")
    nota out
}
"#,
        r#"
incipit {
    sit textus out ← "§ §0"       ("one")
    nota out
}
"#,
    );
}

fn mixed_hole_warnings(source: &str) -> Vec<String> {
    test_support::analyze_source_la(source)
        .diagnostics
        .iter()
        .filter(|err| {
            !err.is_error()
                && (err).diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::MixedPlainNumberedTemplateHoles)
        })
        .map(|err| {
            assert_eq!(crate::semantic_spec(err.kind).code, "WARN035");
            err.args
                .iter()
                .find(|arg| arg.name == "reads")
                .map(|arg| arg.value.clone())
                .unwrap_or_default()
        })
        .collect()
}

#[test]
fn mixed_plain_and_numbered_holes_warn_and_name_what_plain_holes_read() {
    let source = r#"
incipit {
    sit textus a ← "§0 and §"("a")
    sit textus b ← "§ § §0"("a", "b")
    nota a
    nota b
}
"#;
    assert_eq!(
        mixed_hole_warnings(source),
        vec!["§=§0".to_owned(), "§=§0, §=§1".to_owned()]
    );
    // The numbering is unchanged: the mixed literal still erases as built.
    let (template, args) = format_application(source);
    assert_eq!(template, "§0 and §");
    assert_eq!(args, vec!["str:a".to_owned()]);
}

#[test]
fn mixed_labeled_and_numbered_holes_warn() {
    let source = r#"
incipit {
    sit textus out ← "§{a} §0"("x")
    nota out
}
"#;
    assert_eq!(mixed_hole_warnings(source), vec!["§{a}=§0".to_owned()]);
}

#[test]
fn uniform_hole_literals_do_not_warn_about_mixing() {
    let source = r#"
incipit {
    sit textus a ← "§ §"("x", "y")
    sit textus b ← "§1 §0"("x", "y")
    sit textus c ← "§{p} §{q}"(p: "x", q: "y")
    nota a
    nota b
    nota c
}
"#;
    assert_eq!(mixed_hole_warnings(source), [] as [String; 0]);
}

fn format_arity_analyze(source: &str) -> test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale"),
    );
    test_support::analyze_source_with_config(source, config)
}

#[test]
fn scriptum_keyword_is_not_arity_checked() {
    let unit =
        test_support::analyze_source_la(r#"incipit { sit textus out ← scriptum("§ §", "x") }"#);
    assert!(unit.is_ok(), "{:?}", unit.diagnostics);
}

#[test]
fn format_arity_literal_calls() {
    use radix_diagnostics::DiagnosticId;
    for (expression, expected, actual) in [
        (r#"format("§ §", 1)"#, "2", "1"),
        (r#"format("§", 1, 2)"#, "1", "2"),
        (r#""§ §"(1)"#, "2", "1"),
        (r#""§"(1, 2)"#, "1", "2"),
    ] {
        let source = format!("main {{ let string result ← {expression} }}");
        let unit = format_arity_analyze(&source);
        let errors: Vec<_> = unit.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{source}: {errors:?}");
        let error = errors[0];
        assert_eq!(
            error.diagnostic_id,
            Some(DiagnosticId::TemplateApplicationArityMismatch),
            "{source}"
        );
        for (name, value) in [("expected", expected), ("actual", actual)] {
            assert!(
                error
                    .args
                    .iter()
                    .any(|arg| arg.name == name && arg.value == value),
                "{source}: {error:?}"
            );
        }
    }
    for expression in [r#"format("§1", 1, 2)"#, r#""§1"(1, 2)"#] {
        let source = format!("main {{ let string result ← {expression} }}");
        let unit = format_arity_analyze(&source);
        assert!(
            unit.diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::TemplateHoleIndexGap)),
            "{source}: {:?}",
            unit.diagnostics
        );
    }
    for expression in [
        r#"format("§ §", 1, 2)"#,
        r#""§ §"(1, 2)"#,
        r#"format("§0 §0", 1)"#,
        r#""§0 §0"(1)"#,
        r#"format("\u{a7}")"#,
        r#""\u{a7}"()"#,
    ] {
        let source = format!("main {{ let string result ← {expression} }}");
        let unit = format_arity_analyze(&source);
        assert!(unit.is_ok(), "{source}: {:?}", unit.diagnostics);
    }
}

#[test]
fn format_arity_shadowed_and_dynamic_calls() {
    let source = r#"fn format(string template, signed value) → string { return template }
main { let string result ← format("§ §", 1) }"#;
    let unit = format_arity_analyze(source);
    assert!(unit.is_ok(), "{source}: {:?}", unit.diagnostics);

    let source = r#"main { let string template ← "§ §"
 let string result ← format(template, 1) }"#;
    let unit = format_arity_analyze(source);
    assert!(
        unit.diagnostics.iter().any(
            |d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ExpectedStringLiteral)
        ),
        "{source}: {:?}",
        unit.diagnostics
    );
    assert!(
        !unit.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::TemplateApplicationArityMismatch)),
        "{source}: {:?}",
        unit.diagnostics
    );
}
