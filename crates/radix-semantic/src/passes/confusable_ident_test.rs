use crate::test_support::{analyze_source_la, has_arg};
use crate::{SemanticError, SemanticErrorKind, WarningKind};
use radix_diagnostics::DiagnosticId;

fn confusable_warnings(diagnostics: &[SemanticError]) -> Vec<&SemanticError> {
    diagnostics
        .iter()
        .filter(|diag| diag.diagnostic_id == Some(DiagnosticId::ConfusableIdentifier))
        .collect()
}

#[test]
fn same_scope_cross_script_confusable_locals_emit_warning_only() {
    // Pure-Latin `cope` vs pure-Cyrillic `соре` in the same block:
    // neither identifier is mixed-script, so W0003 does not fire, while W0067 does.
    let source = r#"
incipit {
    sit signatus cope ← 1
    sit signatus соре ← 2
    nota cope + соре
}
"#;
    let result = analyze_source_la(source);
    assert!(
        result.is_ok(),
        "advisory must not fail analysis: {:?}",
        result.diagnostics
    );
    let warnings = confusable_warnings(&result.diagnostics);
    assert_eq!(warnings.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(
        warnings[0].kind,
        SemanticErrorKind::Warning(WarningKind::ConfusableIdentifier)
    );
    assert!(!warnings[0].is_error());
    assert!(
        has_arg(warnings[0], "identifier", "соре"),
        "{:?}",
        warnings[0].args
    );
    assert!(
        has_arg(warnings[0], "existing", "cope"),
        "{:?}",
        warnings[0].args
    );
}

#[test]
fn same_scope_top_level_functions_with_confusable_skeletons_warn() {
    // Latin `pay` vs Cyrillic `рау` in module scope.
    let source = r#"
functio pay() → signatus {
    redde 1
}

functio рау() → signatus {
    redde 2
}

incipit {
    nota pay() + рау()
}
"#;
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let warnings = confusable_warnings(&result.diagnostics);
    assert_eq!(warnings.len(), 1, "{:?}", result.diagnostics);
    assert!(
        has_arg(warnings[0], "identifier", "рау"),
        "{:?}",
        warnings[0].args
    );
    assert!(
        has_arg(warnings[0], "existing", "pay"),
        "{:?}",
        warnings[0].args
    );
}

#[test]
fn same_scope_param_and_body_local_collide() {
    // Latin `alpha` parameter and Greek-alpha `αlpha` local in the same function scope.
    let source = r#"
functio computa(signatus alpha) → signatus {
    sit signatus αlpha ← alpha + 1
    redde αlpha
}

incipit {
    nota computa(3)
}
"#;
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let warnings = confusable_warnings(&result.diagnostics);
    assert_eq!(warnings.len(), 1, "{:?}", result.diagnostics);
    assert!(
        has_arg(warnings[0], "identifier", "αlpha"),
        "{:?}",
        warnings[0].args
    );
    assert!(
        has_arg(warnings[0], "existing", "alpha"),
        "{:?}",
        warnings[0].args
    );
}

#[test]
fn same_scope_ascii_and_arabic_confusables_warn() {
    // Same-script ASCII (`fool` vs `fooI`) and Arabic/Persian (`كلام` vs `کلام`).
    let source = r#"
incipit {
    sit signatus fool ← 1
    sit signatus fooI ← 2
    sit signatus كلام ← 3
    sit signatus کلام ← 4
    nota fool + fooI + كلام + کلام
}
"#;
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let warnings = confusable_warnings(&result.diagnostics);
    assert_eq!(warnings.len(), 2, "{:?}", result.diagnostics);
    assert!(
        has_arg(warnings[0], "identifier", "fooI"),
        "{:?}",
        warnings[0].args
    );
    assert!(
        has_arg(warnings[0], "existing", "fool"),
        "{:?}",
        warnings[0].args
    );
    assert!(
        has_arg(warnings[1], "identifier", "کلام"),
        "{:?}",
        warnings[1].args
    );
    assert!(
        has_arg(warnings[1], "existing", "كلام"),
        "{:?}",
        warnings[1].args
    );
}

#[test]
fn same_scope_class_fields_and_enum_variants_collide() {
    let source = r#"
genus Capsa {
    varia signatus cope
    varia signatus соре
}

ordo Signum {
    A,
    А
}
"#;
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let warnings = confusable_warnings(&result.diagnostics);
    assert_eq!(warnings.len(), 2, "{:?}", result.diagnostics);
    assert!(
        has_arg(warnings[0], "identifier", "соре"),
        "{:?}",
        warnings[0].args
    );
    assert!(
        has_arg(warnings[0], "existing", "cope"),
        "{:?}",
        warnings[0].args
    );
    assert!(
        has_arg(warnings[1], "identifier", "А"),
        "{:?}",
        warnings[1].args
    );
    assert!(
        has_arg(warnings[1], "existing", "A"),
        "{:?}",
        warnings[1].args
    );
}

#[test]
fn repeated_identical_spellings_do_not_warn() {
    let source = r#"
functio аdd(signatus n) → signatus {
    redde n + n
}

incipit {
    sit signatus x ← аdd(1)
    sit signatus y ← аdd(x)
    nota x + y
}
"#;
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let warnings = confusable_warnings(&result.diagnostics);
    assert!(
        warnings.is_empty(),
        "repeated spelling must not collide: {:?}",
        warnings
    );
}

#[test]
fn confusable_identifiers_in_separate_scopes_do_not_warn() {
    // Separate functions and separate sibling blocks must not collide.
    let source = r#"
functio prima() → signatus {
    sit signatus cope ← 1
    redde cope
}

functio secunda() → signatus {
    sit signatus соре ← 2
    redde соре
}

incipit {
    si verum {
        sit signatus pay ← 10
        nota pay
    } secus {
        sit signatus рау ← 20
        nota рау
    }
    nota prima() + secunda()
}
"#;
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let warnings = confusable_warnings(&result.diagnostics);
    assert!(
        warnings.is_empty(),
        "identifiers in separate scopes must not collide: {:?}",
        warnings
    );
}

#[test]
fn full_uts39_table_detects_cyrillic_ve_vs_small_cap_b_and_multichar_collisions() {
    // Cyrillic `в` (U+0432) vs Latin small-cap `ʙ` (U+0299), Thai `ข` vs `ฃ`,
    // and multi-char `rn` vs `m` — all non-NFKC collisions from full Unicode 16.0.0.
    let source = r#"
incipit {
    sit signatus в ← 1
    sit signatus ʙ ← 2
    sit signatus ข ← 3
    sit signatus ฃ ← 4
    sit signatus rn ← 5
    sit signatus m ← 6
    nota в + ʙ + ข + ฃ + rn + m
}
"#;
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let warnings = confusable_warnings(&result.diagnostics);
    assert_eq!(warnings.len(), 3, "{:?}", result.diagnostics);
    assert!(
        has_arg(warnings[0], "identifier", "ʙ") && has_arg(warnings[0], "existing", "в"),
        "{:?}",
        warnings[0].args
    );
    assert!(
        has_arg(warnings[1], "identifier", "ฃ") && has_arg(warnings[1], "existing", "ข"),
        "{:?}",
        warnings[1].args
    );
    assert!(
        has_arg(warnings[2], "identifier", "m") && has_arg(warnings[2], "existing", "rn"),
        "{:?}",
        warnings[2].args
    );
}
