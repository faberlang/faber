use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, FormatStyle, Session, reemit_faber};
use crate::locale::LocalePack;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_str(include_str!("../../../locale/en/pack.toml")).unwrap()
}

#[test]
fn text_bytes_view_roundtrips_idempotently_in_common_style() {
    let source = r#"+++ toml
locale = "en"

+++ faber
fn byte_sum(string digest, ascii tag) → signed {
    let ref list<b8> bs ← digest.bytes()
    let ref list<b8> ts ← tag.bytes()
    return bs.length() + ts.length()
}
"#;
    let pack = en_pack();
    let config = Config::default()
        .with_format_style(FormatStyle::Common)
        .with_resolved_locale_pack(pack.clone());

    let first = reemit_faber(
        &Session::new(config.clone()),
        &pack,
        "text_bytes_view.fab",
        source,
    );
    assert!(
        first.success(),
        "first pass failed: {:?}",
        first.diagnostics
    );
    let first_code = first.output.unwrap().code;
    assert!(
        first_code.contains("digest.bytes()"),
        "expected digest.bytes() to round-trip verbatim:\n{first_code}"
    );
    assert!(
        first_code.contains("tag.bytes()"),
        "expected tag.bytes() to round-trip verbatim:\n{first_code}"
    );

    let first_doc = format!("+++ toml\nlocale = \"en\"\n\n+++ faber\n{first_code}");
    let second = reemit_faber(
        &Session::new(config),
        &pack,
        "text_bytes_view.fab",
        &first_doc,
    );
    assert!(
        second.success(),
        "second pass failed: {:?}",
        second.diagnostics
    );
    assert_eq!(first_code, second.output.unwrap().code);
}

#[test]
fn text_bytes_view_mutation_while_borrowed_is_still_rejected() {
    let source = r#"+++ toml
locale = "en"

+++ faber
fn bad() → signed {
    mut string digest ← "abc"
    let ref list<b8> bs ← digest.bytes()
    digest[0] ← 'x'
    return bs.length()
}
"#;
    let pack = en_pack();
    let config = Config::default()
        .with_format_style(FormatStyle::Common)
        .with_resolved_locale_pack(pack.clone());

    let result = reemit_faber(
        &Session::new(config),
        &pack,
        "text_bytes_view_bad.fab",
        source,
    );
    assert!(
        !result.success(),
        "expected borrowed mutation to be rejected"
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::WriteWhileBorrowed)),
        "expected WriteWhileBorrowed, got: {:?}",
        result.diagnostics
    );
}
