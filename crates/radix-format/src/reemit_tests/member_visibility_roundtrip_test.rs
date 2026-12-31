//! Genus member visibility survives Faber re-emission (DECISIONS design note).
//!
//! `@ privata` / `@ interna` on a field or method is a checked visibility, so
//! format and convert must keep it on every member in the target locale.

use crate::codegen::Target;
use crate::driver::{Config, Session};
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

const BODY: &str = "class Arca {\n    @ private\n    mut signed secretum\n    @ internal\n    mut signed domesticum\n\n    fn lege() → signed {\n        return self.occulta()\n    }\n\n    @ private\n    fn occulta() → signed {\n        return self.secretum\n    }\n}\n\nmain {\n    let Arca a ← Arca { secretum = 1, domesticum = 2 }\n    print a.lege()\n}\n";

#[test]
fn en_format_keeps_member_visibility() {
    let en = format!("+++\nlocale = \"en\"\n+++\n{BODY}");
    let formatted = reemit(&en, "en");
    assert!(
        formatted.contains("    @ private\n    mut signed secretum\n"),
        "{formatted}"
    );
    assert!(
        formatted.contains("    @ internal\n    mut signed domesticum\n"),
        "{formatted}"
    );
    assert!(
        formatted.contains("    @ private\n    fn occulta()"),
        "{formatted}"
    );
}

#[test]
fn en_to_la_round_trip_keeps_member_visibility() {
    let en = format!("+++\nlocale = \"en\"\n+++\n{BODY}");
    let la = reemit(&en, "la");
    assert!(
        la.contains("    @ privata\n    varia signatus secretum\n"),
        "{la}"
    );
    assert!(
        la.contains("    @ interna\n    varia signatus domesticum\n"),
        "{la}"
    );
    assert_eq!(reemit(&la, "en"), reemit(&en, "en"));
}
