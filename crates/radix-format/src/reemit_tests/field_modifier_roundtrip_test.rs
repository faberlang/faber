//! Genus field modifiers survive Faber re-emission (DECISIONS design note).
//!
//! `sit` / `varia` / `fixum` are recorded on the field and re-emitted in
//! the target locale (`const` / `var` / `static` in en). An unmarked field
//! is a parse error (D5c), so every re-emitted field carries its modifier.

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

const BODY: &str = "class Punctum {\n    let signed x\n    mut signed y\n    const signed Z = 3\n}\n\nmain {\n    let Punctum p ← Punctum { x = 1, y = 2 }\n    print p.x\n}\n";

#[test]
fn en_format_keeps_each_field_modifier() {
    let en = format!("+++\nlocale = \"en\"\n+++\n{BODY}");
    let formatted = reemit(&en, "en");
    assert!(formatted.contains("    let signed x\n"), "{formatted}");
    assert!(formatted.contains("    mut signed y\n"), "{formatted}");
    assert!(
        formatted.contains("    const signed Z = 3\n"),
        "{formatted}"
    );
}

#[test]
fn en_to_la_round_trip_keeps_field_modifiers() {
    let en = format!("+++\nlocale = \"en\"\n+++\n{BODY}");
    let la = reemit(&en, "la");
    assert!(la.contains("    sit signatus x\n"), "{la}");
    assert!(la.contains("    varia signatus y\n"), "{la}");
    assert!(la.contains("    fixum signatus Z = 3\n"), "{la}");
    assert_eq!(reemit(&la, "en"), reemit(&en, "en"));
}
