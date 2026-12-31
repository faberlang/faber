//! End-to-end re-emission, revalidation, and idempotence tests for `FormatStyle::Common`.

use radix_format::reemit_faber;
use radix_module::driver::{Config, FormatStyle, Session};
use radix_module::locale::{LocalePack, workspace_locale_pack_path};

fn format_with_style_once(source: &str, locale: &str, style: FormatStyle) -> String {
    let pack =
        LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("load locale pack");
    let config = Config::default()
        .with_resolved_locale_pack(pack.clone())
        .with_format_style(style);
    let session = Session::new(config);
    let result = reemit_faber(&session, &pack, "common-style-probe.fab", source);
    assert!(
        result.success(),
        "{} format failed for {locale}: {:?}\n--- source ---\n{source}",
        style.as_str(),
        result.diagnostics
    );
    result.output.expect("formatted output").code
}

fn format_common_idempotent(source: &str, locale: &str) -> String {
    let once = format_with_style_once(source, locale, FormatStyle::Common);
    let twice = format_with_style_once(&once, locale, FormatStyle::Common);
    assert_eq!(
        once, twice,
        "common format must be idempotent\n--- once ---\n{once}\n--- twice ---\n{twice}"
    );
    once
}

#[test]
fn common_types_annotations_comments_and_shared_normalizations() {
    let source = r#"@ public {}
@ faber deprecated "1.0" "use MetricV2"
class Metric {
    mut f32 x

    mut f32 y # vertical axis

    fn length(lb8 raw) → signed ∴ raw.length()

    fn reset() → void {
        pass
    }
}

@ public {}
@ faber deprecated {}
fn empty_deprecated() → void {
}

@ public {}
@ kernel
fn score(tf32[4, 2] m, vf32[4] v, cf32 z, signed[32] n) → f32 {
    let tf32[2, 4] mt ← m.transpose()
    let f32 r ← (v[0].sqrt() + v[1].sin()).floor() ↦ f32 # keep inline
    let f32 c ← r.maximum(0.0).minimum(1.0)
    let _ ? ← z
    let _ ? ← n
    return c
}

fn greet(f32 c) → string {
    let string title ← "she said \"hi\""
    return format("§: §", title, c)
}
"#;
    let output = format_common_idempotent(source, "en");
    assert!(
        output.contains("@ public\n@ faber deprecated { since = \"1.0\", note = \"use MetricV2\" }\nclass Metric"),
        "got:\n{output}"
    );
    assert!(
        output.contains("mut f32 y # vertical axis\n"),
        "inline comment must stay inline:\n{output}"
    );
    assert!(
        output.contains("fn length(list<b8> raw) → signed {\n        return raw.length()\n    }\n"),
        "methods stay braced (even when authored with ∴) and expand lb8:\n{output}"
    );
    assert!(
        output.contains("fn reset() → void {}\n"),
        "pass-only empty block collapses to {{}}:\n{output}"
    );
    assert!(
        output.contains("@ public\n@ faber deprecated\nfn empty_deprecated() → void {}\n"),
        "valueless deprecated stays bare:\n{output}"
    );
    assert!(
        output.contains(
            "@ public\nkernel score(tensor<f32, [4, 2]> m, vector<f32, [4]> v, complex<f32> z, i32 n) → f32 {"
        ),
        "container/complex types expand, scalar widths stay short, kernel head normalizes:\n{output}"
    );
    assert!(
        output.contains("let tensor<f32, [2, 4]> mt ← m ⊺\n"),
        "got:\n{output}"
    );
    assert!(
        output.contains("let f32 r ↤ ⌊√ v[0] + v[1].sin()⌋ # keep inline\n"),
        "got:\n{output}"
    );
    assert!(
        output.contains("let f32 c ← r ⊔ 0.0 ⊓ 1.0\n"),
        "got:\n{output}"
    );
    assert!(
        output.contains("let string title ← «she said \"hi\"»\n"),
        "got:\n{output}"
    );
    assert!(
        output.contains("return \"§: §\"(title, c)\n"),
        "got:\n{output}"
    );
}

#[test]
fn common_control_flow_guards_chains_void_fns_and_inc_dec() {
    let source = r#"@ public
fn indent(mut signed depth, bool stop) → void then depth ← depth + 1

fn bump(mut signed depth, bool stop, bool skip) → void {
    if stop {
        return
    }
    if skip {
        depth ← depth - 1
    }
    if depth ≺ 0 {
        pass
    }
    depth ← depth + 1
}

fn guard_valued(signed n) → signed ∪ none {
    if n ≡ 0 ∴ null
    if n ≺ 0 {
        return -n
    }
    return n
}

fn classify(signed x, signed ∪ none fallback) → string {
    if x ≺ 0 ∴ "neg"
    elif x ≡ 0 then return "zero"
    else ∴ "§"(fallback coalesce x)
}

fn loop_exits(list<signed> xs) → signed {
    mut signed total ← 0
    for from xs let x {
        if x ≺ 0 {
            break
        }
        if x ≡ 0 {
            continue
        }
        total ← total + x
    }
    return total
}
"#;
    let output = format_common_idempotent(source, "en");
    assert!(
        output.contains(
            "@ public\nfn indent(mut signed depth, bool stop) → void {\n    depth ↑\n}\n"
        ),
        "void fn must stay braced and compress depth ← depth + 1 → depth ↑:\n{output}"
    );
    assert!(output.contains("if stop then return\n"), "got:\n{output}");
    assert!(
        output.contains("if skip {\n        depth ↓\n    }\n"),
        "mutating single-statement if stays braced in --common:\n{output}"
    );
    assert!(
        output.contains("if depth ≺ 0 {}\n"),
        "pass-only if collapses to {{}}:\n{output}"
    );
    assert!(output.contains("depth ↑\n"), "got:\n{output}");
    assert!(
        output.contains("if n ≡ 0 then return null\n"),
        "standalone if uses `then return` instead of `∴`:\n{output}"
    );
    assert!(
        output.contains("if n ≺ 0 then return -n\n"),
        "braced standalone if collapses to `then return`:\n{output}"
    );
    assert!(
        output.contains("if x ≺ 0 {\n        return \"neg\"\n    }\n    elif x ≡ 0 {\n        return \"zero\"\n    }\n    else {\n        return \"§\"(fallback ⁇ x)\n    }\n"),
        "multi-branch if/elif/else stays braced on every arm and coalesce emits ⁇:\n{output}"
    );
    assert!(output.contains("if x ≺ 0 then break\n"), "got:\n{output}");
    assert!(
        output.contains("if x ≡ 0 then continue\n"),
        "got:\n{output}"
    );
}

#[test]
fn common_match_switch_guard_and_union_shared_annotations() {
    let source = r#"union Token {
    @ shared {}
    signed pos
    @ faber deprecated "1.0" "old"
    Symbol { string text },
    Number { signed value }
}

fn token_text(Token tok) → string {
    match tok {
        case Symbol let ?, t ∴ t
        case Number let ?, n {
            return "§"(n)
        }
    }
}

fn switch_label(signed code) → string {
    switch code {
        case 0 {
            return "zero"
        }
        case 1 ∴ "one"
        default {
            return "other"
        }
    }
}

fn guarded(signed n) → signed {
    guard {
        if n ≺ 0 ∴ -1
        if n ≡ 0 {
            return 0
        }
    }
    return n
}
"#;
    let output = format_common_idempotent(source, "en");
    assert!(
        output.contains("@ shared\n"),
        "union shared annotation must be bare:\n{output}"
    );
    assert!(
        output.contains("@ faber deprecated { since = \"1.0\", note = \"old\" }\n    Symbol"),
        "variant deprecation with values must be braced:\n{output}"
    );
    assert!(
        output.contains("case Symbol let ?, t then return t\n"),
        "match arm uses `then <stmt>`, not `∴`:\n{output}"
    );
    assert!(
        output.contains("case Number let ?, n then return \"§\"(n)\n"),
        "got:\n{output}"
    );
    assert!(
        output.contains("case 0 then return \"zero\"\n"),
        "switch arm uses `then <stmt>`:\n{output}"
    );
    assert!(
        output.contains("case 1 then return \"one\"\n"),
        "got:\n{output}"
    );
    assert!(
        output.contains("default then return \"other\"\n"),
        "default arm uses `then <stmt>`:\n{output}"
    );
    assert!(
        output.contains("if n ≺ 0 then return -1\n"),
        "guard clause uses `then <stmt>`, not `∴`:\n{output}"
    );
    assert!(
        output.contains("if n ≡ 0 then return 0\n"),
        "got:\n{output}"
    );
}

#[test]
fn common_closures_and_reductions() {
    let source = r#"fn apply((signed) → signed f, signed x) → signed {
    return f(x)
}

fn run_void((signed) capture → void f, signed x) → void {
    f(x)
}

fn work(list<signed> xs, tensor<f32, [4]> t) → f32 {
    let signed a ← apply(fn (signed x) { return x + 1 }, 3)
    let signed b ← apply(fn (signed x) then return x + 2, 3)
    let signed c ← apply(fn (signed x) ∴ x + 3, 3)
    mut signed acc ← a + b + c
    run_void(fn (signed x) capture then acc ← acc + x, 1)
    let f32 total ← reduce via sum from t let v {
        return v * v
    }
    let _ ? ← xs
    return total + (acc ↦ f32)
}
"#;
    let output = format_common_idempotent(source, "en");
    assert!(
        output.contains("fn apply((signed) → signed f, signed x) → signed {\n    return f(x)\n}\n"),
        "single-return functions stay braced in --common:\n{output}"
    );
    assert!(
        output.contains("fn run_void((signed) capture → void f, signed x) → void {\n    f(x)\n}\n"),
        "void fn stays braced:\n{output}"
    );
    assert!(
        output.contains("apply(fn (signed x) ∴ x + 1, 3)"),
        "single-return block closure collapses to ∴:\n{output}"
    );
    assert!(
        output.contains("apply(fn (signed x) ∴ x + 2, 3)"),
        "then-return closure collapses to ∴:\n{output}"
    );
    assert!(
        output.contains("apply(fn (signed x) ∴ x + 3, 3)"),
        "expression closure keeps ∴:\n{output}"
    );
    assert!(
        output.contains("run_void(fn (signed x) capture {\n        acc ← acc + x\n    }, 1)"),
        "statement closure stays braced:\n{output}"
    );
    assert!(
        output.contains("let f32 total ← ∑ from t let v ∴ v * v\n"),
        "single-return reduction uses glyph head + ∴:\n{output}"
    );
}

#[test]
fn common_preserves_authored_await_and_math_prefix_spellings() {
    let source = r#"fn fetch() async → signed {
    return 7
}

fn math_and_await(f64 x) async → f64 {
    let signed a ← await fetch()
    let signed b ↢ fetch()
    let signed ? ← await fetch()
    let signed ? ↢ fetch()
    let f64 prefix_bare ← sin x
    let f64 prefix_paren ← cos(x)
    let f64 method_form ← x.sin()
    return (a + b ↦ f64) + prefix_bare + prefix_paren + method_form
}
"#;
    let output = format_common_idempotent(source, "en");
    assert!(
        output.contains("let signed a ← await fetch()\n"),
        "explicit ← await must be preserved:\n{output}"
    );
    assert!(
        output.contains("let signed b ↢ fetch()\n"),
        "shorthand ↢ must be preserved:\n{output}"
    );
    assert!(
        output.contains("let signed ? ← await fetch()\n"),
        "discard ← await must be preserved:\n{output}"
    );
    assert!(
        output.contains("let signed ? ↢ fetch()\n"),
        "discard ↢ must be preserved:\n{output}"
    );
    assert!(
        output.contains("let f64 prefix_bare ← sin x\n"),
        "prefix `sin x` must be preserved:\n{output}"
    );
    assert!(
        output.contains("let f64 prefix_paren ← cos(x)\n"),
        "prefix `cos(x)` must be preserved:\n{output}"
    );
    assert!(
        output.contains("let f64 method_form ← x.sin()\n"),
        "method `x.sin()` must be preserved:\n{output}"
    );
}

#[test]
fn common_latin_surface_is_idempotent() {
    let source = r#"@ publica {}
functio mensura(lb8 octeti) → signatus {
    si octeti.longitudo() ≡ 0 ∴ 0
    redde octeti.longitudo()
}

functio incrementa(varia signatus n, bivalens siste) → vacuum {
    si siste {
        redde
    }
    n ← n + 1
}
"#;
    let expected = r#"@ publica
functio mensura(lista<b8> octeti) → signatus {
    si octeti.longitudo() ≡ 0 ergo redde 0
    redde octeti.longitudo()
}

functio incrementa(varia signatus n, bivalens siste) → vacuum {
    si siste ergo redde
    n ↑
}
"#;
    assert_eq!(format_common_idempotent(source, "la"), expected);
}

#[test]
fn common_rewrites_string_concat_chains_to_template_sugar() {
    let source = r#"fn quoted(string escaped) → string {
    return «"» + escaped + «"»
}

fn csv_field(string field) → string {
    return «"» + field.replace(«"», «""») + «"»
}

fn identity(string name, string extra) → string {
    return "§:"(name.length()) + ":" + name + extra
}
"#;
    let output = format_common_idempotent(source, "en");
    assert!(
        output.contains("return «\"§\"»(escaped)"),
        "common must rewrite quote-wrap concat to template sugar:\n{output}"
    );
    assert!(
        output.contains("return «\"§\"»(field.replace(«\"», «\"\"»))"),
        "common must rewrite csv quote-wrap concat to template sugar:\n{output}"
    );
    assert!(
        output.contains("return \"§:§§\"(\"§:\"(name.length()), name, extra)"),
        "common must rewrite 3+ operand concat chains:\n{output}"
    );
    assert!(
        !output.contains(" + "),
        "eligible concat chains must not remain as `+` under --common:\n{output}"
    );
}

#[test]
fn common_restricts_inline_if_then_to_simple_exits() {
    let source = r#"fn early(signed limit, list<signed> empty) → list<signed> {
    if limit ≼ 0 then return empty
    return empty
}

fn mutate(mut signed meta_start, signed doc_len) → void {
    if meta_start ≺ doc_len and meta_start ≢ 0 then meta_start ↑
}

fn assign_one(mut signed depth, bool skip) → void {
    if skip then depth ← depth - 1
}

fn compound_throw(signed pads, signed remainder) → void ⇥ string {
    if pads ≻ 0 and (remainder ≡ 0 or pads + remainder ≢ 4) then throw "bad padding"
}

fn simple_throw(signed n) → void ⇥ string {
    if n ≺ 0 then throw "neg"
}

fn loop_exits(list<signed> xs) → signed {
    mut signed total ← 0
    for from xs let x {
        if x ≺ 0 then break
        if x ≡ 0 then continue
        total ← total + x
    }
    return total
}
"#;
    let output = format_common_idempotent(source, "en");
    assert!(
        output.contains("if limit ≼ 0 then return empty\n"),
        "short simple early-exit guards stay inline:\n{output}"
    );
    assert!(
        output.contains(
            "if meta_start ≺ doc_len and meta_start ≢ 0 {\n        meta_start ↑\n    }\n"
        ),
        "compound mutating ifs must brace:\n{output}"
    );
    assert!(
        output.contains("if skip {\n        depth ↓\n    }\n"),
        "assignment/update bodies must brace:\n{output}"
    );
    assert!(
        output.contains(
            "if pads ≻ 0 and (remainder ≡ 0 or pads + remainder ≢ 4) {\n        throw \"bad padding\"\n    }\n"
        ),
        "compound-condition throws must brace:\n{output}"
    );
    assert!(
        output.contains("if n ≺ 0 then throw \"neg\"\n"),
        "simple throw exits stay inline:\n{output}"
    );
    assert!(output.contains("if x ≺ 0 then break\n"), "got:\n{output}");
    assert!(
        output.contains("if x ≡ 0 then continue\n"),
        "got:\n{output}"
    );
}

#[test]
fn common_braces_inline_if_when_wrap_width_is_exceeded() {
    let source = r#"fn early(signed very_long_limit_name, list<signed> empty_result_value) → list<signed> {
    if very_long_limit_name ≼ 0 then return empty_result_value
    return empty_result_value
}
"#;
    let pack =
        LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load locale pack");
    let unbounded = format_common_idempotent(source, "en");
    assert!(
        unbounded.contains("if very_long_limit_name ≼ 0 then return empty_result_value\n"),
        "without wrap width, a fitting simple exit stays inline:\n{unbounded}"
    );

    let config = Config::default()
        .with_resolved_locale_pack(pack.clone())
        .with_format_style(FormatStyle::Common)
        .with_format_width(Some(40));
    let session = Session::new(config);
    let once = reemit_faber(&session, &pack, "common-style-probe.fab", source);
    assert!(
        once.success(),
        "width-limited common format failed: {:?}\n{source}",
        once.diagnostics
    );
    let once = once.output.expect("formatted output").code;
    let twice = reemit_faber(&session, &pack, "common-style-probe.fab", &once);
    assert!(
        twice.success(),
        "width-limited common re-format failed: {:?}",
        twice.diagnostics
    );
    let twice = twice.output.expect("formatted output").code;
    assert_eq!(
        once, twice,
        "width-limited common format must be idempotent\n{once}\n{twice}"
    );
    assert!(
        once.contains("if very_long_limit_name ≼ 0 {\n        return empty_result_value\n    }\n"),
        "common must brace an inline if that exceeds the wrap width:\n{once}"
    );
    assert!(
        !once.contains("then return empty_result_value"),
        "overflowing inline if must not stay on one line:\n{once}"
    );
}

#[test]
fn common_clears_norma_w0033_concat_chains() {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf();
    let files = [
        "native/norma/src/csv.fab",
        "native/norma/src/sexp.fab",
        "native/norma/src/emitter.fab",
        "native/norma/src/http/sse.fab",
        "native/norma/src/ir/package.fab",
    ];
    let pack =
        LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load locale pack");
    for rel in files {
        let source = std::fs::read_to_string(root.join(rel)).expect(rel);
        let config = Config::default()
            .with_resolved_locale_pack(pack.clone())
            .with_format_style(FormatStyle::Common);
        let session = Session::new(config);
        let name = root.join(rel).to_string_lossy().into_owned();
        let once = reemit_faber(&session, &pack, &name, &source);
        assert!(
            once.success(),
            "{rel} common format failed: {:?}",
            once.diagnostics
                .iter()
                .filter(|d| d.is_error())
                .map(|d| (d.code, &d.args))
                .collect::<Vec<_>>()
        );
        let once = once.output.expect("formatted output").code;
        let twice = reemit_faber(&session, &pack, &name, &once);
        assert!(
            twice.success(),
            "{rel} common re-format failed: {:?}",
            twice.diagnostics
        );
        assert_eq!(
            once,
            twice.output.expect("formatted output").code,
            "{rel} common format must be idempotent"
        );
        for leftover in [
            "«\"» + escaped + «\"»",
            "«\"» + field.replace(«\"», «\"\"») + «\"»",
            "«\"» + s.replace(",
            "\"id: a\" + nul + \"b\\ndata: hello\\n\\n\"",
            "\"§:\"(part.length()) + \":\" + part",
            "\"§:\"(name.length()) + \":\" + name + identity_key(identity)",
            "\"(error (code \" + code + \") (detail \" + quoted(detail) + \"))\\n\"",
        ] {
            assert!(
                !once.contains(leftover),
                "{rel} still has W0033 concat `{leftover}` under --common:\n{once}"
            );
        }
    }
}
