//! Local compile-time constants survive Faber re-emission and reach the Rust
//! backend as ordinary immutable locals (DECISIONS design note).
//!
//! `fixum T x = e` re-emits with `=` (never `←`) in the target locale, and
//! the authored initializer is printed as written. The constant needs no new
//! backend code: Rust sees a plain `let` with the authored initializer.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session};
use crate::locale::LocalePack;
use crate::reemit_faber;

fn pack(locale: &str) -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
        .unwrap_or_else(|err| panic!("installed {locale} pack should load: {err:?}"))
}

fn reemit(source: &str, to: &str) -> String {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirFaber)
            .with_dev_locale_root(),
    );
    let result = reemit_faber(&session, &pack(to), "test.fab", source);
    assert!(
        result.success(),
        "source must re-emit to {to} and re-validate:\n{source}\n{:?}",
        result
            .diagnostics
            .iter()
            .map(|d| (d.diagnostic_id, d.args.clone()))
            .collect::<Vec<_>>()
    );
    result
        .output
        .expect("successful re-emit must carry output")
        .code
}

const BODY: &str = "fn f(signed p) → signed {\n    const signed k = 3 * 4\n    const _ m = 7\n    let signed r ← p + k\n    return r + m\n}\n\nmain {\n    print f(1)\n}\n";

fn en_source() -> String {
    format!("+++\nlocale = \"en\"\n+++\n{BODY}")
}

#[test]
fn en_format_keeps_the_equals_glyph_and_authored_initializer() {
    let formatted = reemit(&en_source(), "en");
    assert!(
        formatted.contains("    const signed k = 3 * 4\n"),
        "{formatted}"
    );
    assert!(formatted.contains("    const _ m = 7\n"), "{formatted}");
    assert!(
        formatted.contains("    let signed r ← p + k\n"),
        "{formatted}"
    );
}

#[test]
fn en_to_la_round_trip_keeps_the_equals_glyph() {
    let la = reemit(&en_source(), "la");
    assert!(la.contains("    fixum signatus k = 3 * 4\n"), "{la}");
    assert!(la.contains("    sit signatus r ← p + k\n"), "{la}");
    assert_eq!(reemit(&la, "en"), reemit(&en_source(), "en"));
}
