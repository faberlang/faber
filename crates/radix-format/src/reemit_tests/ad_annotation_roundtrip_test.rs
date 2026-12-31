//! Reader-locale round trip for the compiler-owned `@ ad '<route>'` handler
//! annotation (en `@ answer '<route>'`).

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

#[test]
fn ad_annotation_round_trips_between_en_and_la() {
    let en = "+++\nlocale = \"en\"\n[routes]\norders = \"@demo/orders\"\n+++\n@ answer 'orders:list'\nfn orders(signed n) → signed {\n    return n\n}\nmain {\n    let signed x ← call 'orders:list' (1) ↦ signed\n    assert x ≡ 1\n}\n";
    let la = reemit(en, "la");
    assert!(
        la.contains("@ ad 'orders:list'\nfunctio orders"),
        "la must preserve alias and spell @ ad:\n{la}"
    );
    assert!(
        la.contains("ad 'orders:list'"),
        "la call must preserve authored alias:\n{la}"
    );
    let la_with_fm =
        format!("+++\nlocale = \"la\"\n[routes]\norders = \"@demo/orders\"\n+++\n{la}");
    let back = reemit(&la_with_fm, "en");
    assert!(
        back.contains("@ answer 'orders:list'\nfn orders"),
        "en must preserve alias and spell @ answer:\n{back}"
    );
    assert!(
        back.contains("call 'orders:list'"),
        "en call must preserve authored alias:\n{back}"
    );
    assert_eq!(back, reemit(en, "en"), "en→la→en must agree with en format");
    assert_eq!(
        la,
        reemit(&la_with_fm, "la"),
        "la format must be a fixed point"
    );
}
