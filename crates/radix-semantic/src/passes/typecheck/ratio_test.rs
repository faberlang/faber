//! RR-2 pins: ratio `Type::Record` lowering, uniqueness, access, fence closure.

use crate::test_support::{self, AnalyzedFixture};
use crate::{PassConfig, Type};
use radix_lexer::lex_with_locale_pack;
use radix_parser::parse;
use radix_target::Target;

fn latin_pack() -> crate::locale::LocalePack {
    crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
        .expect("load Latin locale pack")
}

fn analyze_cli(source: &str) -> AnalyzedFixture {
    let mut parsed = parse(lex_with_locale_pack(source, &latin_pack()));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.as_ref().expect("program");
    let cli = crate::cli::analyze(program, &parsed.interner);
    assert!(
        cli.errors.is_empty(),
        "cli analysis errors: {:?}",
        cli.errors
    );
    assert!(cli.program.is_some(), "expected CLI program metadata");
    let config = PassConfig::for_target(Target::HirRust);
    let result =
        crate::analyze_with_cli(program, &config, &mut parsed.interner, cli.program.as_ref());
    AnalyzedFixture {
        result,
        interner: parsed.interner,
    }
}

fn assert_cli_accepts(source: &str) {
    let result = analyze_cli(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn anonymous_record_lowers_to_record() {
    let result = test_support::analyze_ok_la(
        r"
incipit {
    sit ratio<g: f32> r ← ratio<g: f32> { g = 1.0 }
    nota r.g
}
",
    );
    let local_ty = test_support::entry_local_tys(&result)
        .into_iter()
        .next()
        .expect("r local");
    assert!(
        matches!(result.types.get(local_ty), Type::Record(_)),
        "expected Record, got {:?}",
        result.types.get(local_ty)
    );
}

#[test]
fn anonymous_to_named_record_conversion_accepts_same_fields() {
    test_support::assert_accepts_la(
        r"
genus P {
    varia f64 g
    varia numerus w
}

incipit {
    sit ratio<w: numerus, g: f64> r ← ratio<w: numerus, g: f64> { w = 2, g = 1.0 }
    sit P p ← r ↦ P
    nota p.g
}
",
    );
}

#[test]
fn named_to_anonymous_record_conversion_accepts_same_fields() {
    test_support::assert_accepts_la(
        r"
genus P {
    varia f64 g
    varia numerus w
}

incipit {
    sit P p ← P { g = 1.0, w = 2 }
    sit ratio<w: numerus, g: f64> r ← p ↦ ratio<w: numerus, g: f64>
    nota r.w
}
",
    );
}

#[test]
fn identical_record_conversion_stays() {
    test_support::assert_accepts_la(
        r"
typus R = ratio<g: f32>
incipit {
    sit ratio<g: f32> a ← ratio<g: f32> { g = 1.0 }
    sit ratio<g: f32> b ← a ↦ R
    nota b.g
}
",
    );
}

/// A CLI surface record converts to a genus field by field, like any record
/// with the same fields and exact types (operator ruling 2026-10-14).
#[test]
fn args_to_record_conversion_accepts_same_fields() {
    assert_cli_accepts(
        r#"
genus P {
    varia bivalens verbose
}

@ cli "tool"
@ optio verbose brevis "v" longum "verbose" typus bivalens
incipit argumenta args {
    sit P p ← args ↦ P
    nota p.verbose
}
"#,
    );
}

#[test]
fn cli_seam_field_access() {
    assert_cli_accepts(
        r#"
@ cli "tool"
@ optio verbose brevis "v" longum "verbose" typus bivalens
incipit argumenta args {
    nota args.verbose
}
"#,
    );
}

#[test]
fn cli_seam_object_pattern() {
    assert_cli_accepts(
        r#"
@ cli "tool"
@ optio verbose brevis "v" longum "verbose" typus bivalens
@ optio limen brevis "l" longum "limen" typus numerus
incipit argumenta args {
    sit { verbose, limen } ← args
    nota verbose
    nota limen
}
"#,
    );
}

#[test]
fn cli_seam_object_pattern_ceteri() {
    assert_cli_accepts(
        r#"
@ cli "tool"
@ optio verbose brevis "v" longum "verbose" typus bivalens
@ optio limen brevis "l" longum "limen" typus numerus
incipit argumenta args {
    sit { verbose, ceteri rest } ← args
    nota verbose
    nota rest.limen
}
"#,
    );
}

#[test]
fn cli_seam_reconstruction() {
    assert_cli_accepts(
        r#"
genus P {
    varia bivalens verbose
}

@ cli "tool"
@ optio verbose brevis "v" longum "verbose" typus bivalens
incipit argumenta args {
    sit P p ← P { verbose = args.verbose }
    nota p.verbose
}
"#,
    );
}
