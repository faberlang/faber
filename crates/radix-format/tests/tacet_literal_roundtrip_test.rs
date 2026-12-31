//! Formatting and locale-conversion round-trip coverage for `pass` (`tacet`)
//! in value positions (`Preserve`, `Canonical`, `Compact`, and `en` ↔ `la`).

use radix_format::reemit_faber;
use radix_module::driver::{Config, FormatStyle, Session};
use radix_module::locale::{LocalePack, workspace_locale_pack_path};

fn load_pack(locale: &str) -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("load locale pack")
}

fn reemit_once(source: &str, from_locale: &str, to_locale: &str, style: FormatStyle) -> String {
    let from_pack = load_pack(from_locale);
    let to_pack = load_pack(to_locale);
    let config = Config::default()
        .with_resolved_locale_pack(from_pack)
        .with_format_style(style);
    let session = Session::new(config);
    let result = reemit_faber(&session, &to_pack, "tacet-literal-probe.fab", source);
    assert!(
        result.success(),
        "reemit failed ({from_locale} -> {to_locale}, {style:?}): {:?}\n--- source ---\n{source}",
        result.diagnostics
    );
    result.output.expect("reemit output").code
}

#[test]
fn preserve_and_locale_conversion_roundtrip_void_pass_literals() {
    let en_source = r#"fn risky(bool fail) → void ⇥ string {
    if fail {
        throw "boom"
    }
}

fn run(bool flag) → void {
    let void unit ← pass
    risky(flag) ⊥ pass
    when flag then risky(false) ⊥ pass else pass
    let _ noop ← fn () → void ∴ pass
}
"#;

    let en_preserved = reemit_once(en_source, "en", "en", FormatStyle::Preserve);
    assert_eq!(en_preserved, en_source);

    let la_converted = reemit_once(en_source, "en", "la", FormatStyle::Preserve);
    assert!(
        la_converted.contains("sit vacuum unit ← tacet"),
        "{la_converted}"
    );
    assert!(
        la_converted.contains("risky(flag) ⊥ tacet"),
        "{la_converted}"
    );
    assert!(
        la_converted.contains("ubi flag ergo risky(falsum) ⊥ tacet secus tacet"),
        "{la_converted}"
    );
    assert!(
        la_converted.contains("functio () → vacuum ∴ tacet"),
        "{la_converted}"
    );

    let back_to_en = reemit_once(&la_converted, "la", "en", FormatStyle::Preserve);
    assert_eq!(back_to_en, en_source);
}

#[test]
fn canonical_and_compact_styles_are_idempotent_and_whitespace_invariant_for_void_pass() {
    let en_source = r#"fn risky(bool fail) → void ⇥ string {
    if fail {
        throw "boom"
    }
    else {
        pass
    }
}

fn run(bool flag) → void {
    let void unit ← pass
    risky(flag) ⊥ pass
    when flag then risky(false) ⊥ pass else pass
    let _ noop ← fn () → void ∴ pass
}
"#;

    let canonical = reemit_once(en_source, "en", "en", FormatStyle::Canonical);
    let canonical_twice = reemit_once(&canonical, "en", "en", FormatStyle::Canonical);
    assert_eq!(canonical, canonical_twice);
    assert!(canonical.contains("let void unit ← pass"), "{canonical}");
    assert!(canonical.contains("risky(flag) ⊥ pass"), "{canonical}");
    assert!(canonical.contains("return pass"), "{canonical}");

    let collapsed = canonical.split_whitespace().collect::<Vec<_>>().join(" ");
    let from_collapsed = reemit_once(&collapsed, "en", "en", FormatStyle::Canonical);
    assert_eq!(from_collapsed, canonical);

    let compact = reemit_once(&canonical, "en", "en", FormatStyle::Compact);
    let compact_twice = reemit_once(&compact, "en", "en", FormatStyle::Compact);
    assert_eq!(compact, compact_twice);
    assert!(compact.contains("else {}"), "{compact}");
    assert!(compact.contains("fn () → void ∴ pass"), "{compact}");
}
