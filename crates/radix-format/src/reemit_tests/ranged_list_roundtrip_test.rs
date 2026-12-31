//! List size ranges rewrite from legacy `size` syntax to canonical `[...]` syntax
//! with canonical spacing under Faber re-emission.
//!
//! `list<int, size 4 ‥ 8>` rewrites to `list<int, [4 ‥ 8]>` keeping its half-open
//! glyph and bounds while padding the glyph, `[4 … 8]` keeps the inclusive one,
//! `[0 … ∞]` stays `[0 … ∞]` (it is not rewritten to the plain `list<int>`),
//! `[0 … 8]` is not rewritten to `[8]`, and `[N]` stays `[N]`. Re-emitting the
//! output is byte-identical.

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

const BODY: &str = "fn f(list<signed, size 4‥8> a, list<signed, size 4…8> b, list<signed, size 0…∞> c, list<signed, size 4> d, list<signed, size 0…8> e, list<signed, size 1…∞> g, list<signed, size 2‥3> h, list<signed> i, list<b8, size 0…8> j, list<b8, size 2‥6> m) → signed {\n    return a.length() + b.length() + c.length() + d.length() + e.length() + g.length() + h.length() + i.length() + j.length() + m.length()\n}\n\nfn k<size N>(list<signed, size N> xs) → signed {\n    return xs.length()\n}\n\nmain {\n    let list<signed, size 4‥8> a ← [1, 2, 3, 4]\n    let list<signed, size 0…∞> c ← [1]\n    let list<signed, size 4> d ← [1, 2, 3, 4]\n    print a\n    print c\n    print d\n}\n";

fn en_source() -> String {
    format!("+++\nlocale = \"en\"\n+++\n{BODY}")
}

#[test]
fn en_format_canonicalizes_range_spacing_and_keeps_authored_bounds() {
    let formatted = reemit(&en_source(), "en");
    for spelled in [
        "list<signed, [4 ‥ 8]> a,",
        "list<signed, [4 … 8]> b,",
        "list<signed, [0 … ∞]> c",
        "list<signed, [4]> d",
        "list<signed, [0 … 8]> e",
        "list<signed, [1 … ∞]> g",
        "list<signed, [2 ‥ 3]> h",
        "list<signed> i,",
        "list<b8, [0 … 8]> j,",
        "list<b8, [2 ‥ 6]> m)",
        "list<signed, [N]> xs",
        "let list<signed, [4 ‥ 8]> a ← [1, 2, 3, 4]",
        "let list<signed, [0 … ∞]> c ← [1]",
        "let list<signed, [4]> d ← [1, 2, 3, 4]",
    ] {
        assert!(
            formatted.contains(spelled),
            "missing `{spelled}` in:\n{formatted}"
        );
    }
    for rewritten in ["[4 … 7]", "[2 … 2]", "[8]>", "list<signed> c"] {
        assert!(
            !formatted.contains(rewritten),
            "`{rewritten}` appeared in:\n{formatted}"
        );
    }
}

#[test]
fn re_emission_is_a_fixed_point() {
    let first = reemit(&en_source(), "en");
    let second = reemit(&format!("+++\nlocale = \"en\"\n+++\n{first}"), "en");
    assert_eq!(first, second);
}

#[test]
fn en_to_la_round_trip_keeps_the_range_in_canonical_brackets() {
    let la = reemit(&en_source(), "la");
    assert!(la.contains("lista<signatus, [4 ‥ 8]> a"), "{la}");
    assert!(la.contains("lista<signatus, [4 … 8]> b"), "{la}");
    assert!(la.contains("lista<signatus, [0 … ∞]> c"), "{la}");
    assert!(la.contains("lista<signatus, [0 … 8]> e"), "{la}");
    assert_eq!(reemit(&la, "en"), reemit(&en_source(), "en"));
}
