//! Queue, stack, string and ascii capacities rewrite from legacy `size` forms
//! to canonical `[...]` syntax under Faber re-emission: `queue<int, [4]>`,
//! `stack<int, [N]>`, `string[8]`, `ascii[1]`, and `[_]` holes. Re-emitting
//! the canonical output is byte-identical across locales.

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

const BODY: &str = "fn f(queue<signed, size 4> q, stack<signed, size 2> s, string<size 8> t, ascii<size 1> c) → signed {\n    return q.length() + s.length() + t.length()\n}\n\nfn k<size N>(queue<signed, size N> q, stack<signed, size N> s, string<size N> t, ascii<size N> a) → signed {\n    return q.length()\n}\n\nmain {\n    mut queue<signed, size 4> q ← empty\n    mut stack<signed, size 2> s ← empty\n    let string<size 8> t ← \"ab\" ↦ string<size 8>\n    let ascii<size 1> c ← 'x'\n    mut queue<signed, size _> h ← empty\n    print q.length()\n    print s.length()\n    print t\n    print c\n    print h.length()\n}\n";

fn en_source() -> String {
    format!("+++\nlocale = \"en\"\n+++\n{BODY}")
}

#[test]
fn en_format_rewrites_legacy_size_to_brackets() {
    let formatted = reemit(&en_source(), "en");
    for spelled in [
        "queue<signed, [4]> q,",
        "stack<signed, [2]> s,",
        "string[8] t,",
        "ascii[1] c)",
        "queue<signed, [N]> q,",
        "stack<signed, [N]> s,",
        "string[N] t,",
        "ascii[N] a)",
        "mut queue<signed, [4]> q ← empty",
        "let string[8] t ←",
        "↦ string[8]",
        "let ascii[1] c ← 'x'",
        "mut queue<signed, [_]> h ← empty",
    ] {
        assert!(
            formatted.contains(spelled),
            "missing `{spelled}` in:\n{formatted}"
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
fn en_to_la_round_trip_emits_canonical_brackets() {
    let la = reemit(&en_source(), "la");
    assert!(la.contains("queue<signatus, [4]> q"), "{la}");
    assert!(la.contains("stack<signatus, [2]> s"), "{la}");
    assert!(la.contains("textus[8] t"), "{la}");
    assert!(la.contains("ascii[1] c"), "{la}");
    assert!(la.contains("queue<signatus, [_]> h"), "{la}");
    assert_eq!(reemit(&la, "en"), reemit(&en_source(), "en"));
}

#[test]
fn en_to_a_non_latin_locale_emits_canonical_brackets() {
    let zh = reemit(&en_source(), "zh-Hans");
    assert!(zh.contains("队列<整数, [4]> q"), "{zh}");
    assert!(zh.contains("栈<整数, [2]> s"), "{zh}");
    assert!(zh.contains("文本[8] t"), "{zh}");
    assert!(zh.contains("窄字串[1] c"), "{zh}");
    assert!(zh.contains("队列<整数, [_]> h"), "{zh}");
}
