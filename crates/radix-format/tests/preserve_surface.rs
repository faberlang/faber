use radix_format::reemit_faber;
use radix_module::driver::{Config, FormatStyle, Session};
use radix_module::locale::{LocalePack, workspace_locale_pack_path};

fn format(source: &str, style: FormatStyle) -> String {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let session = Session::new(
        Config::default()
            .with_resolved_locale_pack(pack.clone())
            .with_format_style(style),
    );
    let result = reemit_faber(&session, &pack, "surface.fab", source);
    assert!(result.success(), "{:?}\n{source}", result.diagnostics);
    result.output.unwrap().code
}

#[test]
fn preserve_authored_surface_forms() {
    let source = r#"fn divide(signed[32] dividend, signed[32] divisor) → signed[32] ⇥ string {
    if divisor ≡ 0 then throw "division by zero"
    return dividend / divisor
}
main {
    let u32 fact ← ∏ from 1 … 5
    let u32 sum ← ∑ from 1 … 5
    let bool all ← ∀ from 1 … 5 let x ∴ x ≻ 0
    let bool any ← ∃ from 1 … 5 let x ∴ x ≻ 0
    let u32 words ← reduce via product from 1 … 5
    let bool trig ← cos π ≈ -1.0
    let f64 angle ← 1.0
    let f64 bare ← cos angle
    let f64 grouped ← cos(π)
    let signed[32] fallback ← divide(10, 0) ⊥ -1
    let i32 short ← 1
    let unsigned[32] unsigned_value ← 1
    let vf32[4] v ← [0.5, 0.5, 0.5, 0.5] ↦ vf32[4]
    let vector<f32, [4]> w ← [0.5, 0.5, 0.5, 0.5] ↦ vector<f32, [4]>
}
"#;
    let once = format(source, FormatStyle::Preserve);
    for fragment in [
        "∏ from",
        "∑ from",
        "∀ from",
        "∃ from",
        "reduce via product",
        "cos π",
        "cos angle",
        "cos(π)",
        "signed[32]",
        "unsigned[32]",
        "i32 short",
        "⊥ -1",
        "↦ vf32[4]",
        "↦ vector<f32, [4]>",
    ] {
        assert!(once.contains(fragment), "missing {fragment}:\n{once}");
    }
    assert_eq!(once, format(&once, FormatStyle::Preserve));
    let canonical = format(source, FormatStyle::Canonical);
    assert!(canonical.contains("i32 dividend"), "{canonical}");
    assert!(canonical.contains("vector<f32, [4]> v"), "{canonical}");
    let compact = format(source, FormatStyle::Compact);
    assert!(compact.contains("i32 dividend"), "{compact}");
    assert!(compact.contains("vf32[4]"), "{compact}");
    let common = format(source, FormatStyle::Common);
    assert!(common.contains("i32 dividend"), "{common}");
    assert!(common.contains("vector<f32, [4]> v"), "{common}");
    assert!(
        common.contains("if divisor ≡ 0 then throw \"division by zero\""),
        "{common}"
    );
    assert!(common.contains("cos angle"), "{common}");
    assert!(common.contains("cos(π)"), "{common}");
    assert_eq!(common, format(&common, FormatStyle::Common));
}

#[test]
fn format_call_escaped_quote_reemits_across_all_styles() {
    let source = r#"@ public
fn render_issue(string n, string title) → string {
    let string open ← "<issue number=\"§\">"(n)
    let string pair ← "<entry id=\"§\" title=\"§\"/>"(n, title)
    return open + pair
}
"#;
    for style in [
        FormatStyle::Preserve,
        FormatStyle::Canonical,
        FormatStyle::Compact,
        FormatStyle::Common,
    ] {
        let once = format(source, style);
        if !style.is_preserve() {
            assert!(
                once.contains("«<issue number=\"§\">»(n)"),
                "{style:?}:\n{once}"
            );
            assert!(
                once.contains("«<entry id=\"§\" title=\"§\"/>»(n, title)"),
                "{style:?}:\n{once}"
            );
        }
        assert_eq!(once, format(&once, style), "{style:?} idempotence");
    }
}

#[test]
fn conversion_assign_call_source_with_default_reemits_across_all_styles() {
    let source = r#"class Box {
    mut signed count = 0
}

fn fetch() → string {
    return "42"
}

@ public
fn run(bool flag) → signed {
    mut signed status ← 0
    status ← fetch() ↦ signed ⊥ -1
    let signed local_status ← fetch() ↦ signed ⊥ 0
    let signed formatted ← "§"(fetch()) ↦ signed ⊥ 0
    let signed branched ← (flag ✓ "1" ✗ fetch()) ↦ signed ⊥ 0
    mut signed direct ← 0
    direct ↤ (fetch()) ⊥ -1
    let Box b ← Box { count ← fetch() ↦ signed ⊥ 0 }
    return status + local_status + formatted + branched + direct + b.count
}
"#;
    for style in [
        FormatStyle::Preserve,
        FormatStyle::Canonical,
        FormatStyle::Compact,
        FormatStyle::Common,
    ] {
        let once = format(source, style);
        assert!(
            once.contains("direct ↤ (fetch()) ⊥ -1"),
            "{style:?}:\n{once}"
        );
        if !style.is_preserve() {
            assert!(
                once.contains("status ↤ (fetch()) ⊥ -1"),
                "{style:?}:\n{once}"
            );
            assert!(
                once.contains("let signed local_status ↤ (fetch()) ⊥ 0"),
                "{style:?}:\n{once}"
            );
            assert!(
                once.contains("let signed formatted ↤ (\"§\"(fetch())) ⊥ 0"),
                "{style:?}:\n{once}"
            );
            assert!(
                once.contains("let signed branched ↤ (when flag then \"1\" else fetch()) ⊥ 0"),
                "{style:?}:\n{once}"
            );
            assert!(once.contains("count ↤ (fetch()) ⊥ 0"), "{style:?}:\n{once}");
        }
        assert_eq!(once, format(&once, style), "{style:?} idempotence");
    }
}
