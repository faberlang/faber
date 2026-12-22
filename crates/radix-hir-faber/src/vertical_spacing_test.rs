//! Vertical spacing through the real parser, lowering and Faber emitter.
use crate::{FaberCodegen, KeywordSurface, TypeBindingKind};
use radix_lexer::{KeywordId, TokenKind, lex_with_locale_pack};
use radix_semantic::locale::{
    KeywordSurface as PackSurface, LocalePack, workspace_locale_pack_path,
};

struct Surface<'a>(PackSurface<'a>);
impl KeywordSurface for Surface<'_> {
    fn keyword(&self, kind: TokenKind) -> &str {
        self.0.keyword(kind)
    }
    fn contextual_keyword(&self, id: KeywordId) -> &str {
        self.0.contextual_keyword(id)
    }
    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        self.0.type_surface(kind)
    }
    fn intrinsic_surface(&self, canonical: &str) -> Option<String> {
        self.0.intrinsic_surface(canonical).map(str::to_owned)
    }
}
fn format(source: &str, locale: &str) -> String {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).unwrap();
    let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{locale}: {:?}\n{source}", parsed.errors);
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(pack);
    let mut interner = parsed.interner;
    let analysis = radix_semantic::analyze(&parsed.program.take().unwrap(), &config, &mut interner);
    assert!(
        analysis.success(),
        "{locale}: {:?}\n{source}",
        analysis.diagnostics
    );
    FaberCodegen::new(&analysis.types, &interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &Surface(PackSurface::locale(config.locale_pack.as_ref().unwrap())),
        )
        .unwrap()
        .code
}

#[test]
fn vertical_spacing_roundtrips() {
    for (locale, c, f, i, r, t) in [
        ("en", "const", "fn", "if", "return", "then"),
        ("la", "fixum", "functio", "si", "redde", "ergo"),
    ] {
        let source = format!(
            "{c} i32 A = 0\n{c} i32 B = 1\n\n\n{c} i32 C = 2\n# attached\n{c} i32 D = 3\n\n{f} check(i32 x) → i32 {{\n    {i} x ≡ 0 {t} {r} 0\n    {i} x ≡ 1 {t} {r} 1\n\n\n    {i} x ≡ 2 {t} {r} 2\n    # attached guard\n    {i} x ≡ 3 {t} {r} 3\n    {r} 4\n}}\n"
        );
        let output = format(&source, locale);
        let guards = format!(
            "    {i} x ≡ 0 {t} {r} 0\n    {i} x ≡ 1 {t} {r} 1\n\n    {i} x ≡ 2 {t} {r} 2\n\n    # attached guard\n    {i} x ≡ 3 {t} {r} 3\n    {r} 4"
        );
        assert!(output.contains(&guards), "{output}");
        assert_eq!(tokens(&source, locale), tokens(&output, locale));
        assert!(
            output.contains(&format!(
                "{c} i32 A = 0\n{c} i32 B = 1\n\n{c} i32 C = 2\n\n# attached\n{c} i32 D = 3"
            )),
            "{output}"
        );
        assert_eq!(output, format(&output, locale));
    }
}

#[test]
fn vertical_spacing_groups_type_aliases_and_separates_comments() {
    for (locale, ty, b) in [("en", "type", "bool"), ("la", "typus", "bivalens")] {
        let source = format!(
            "{ty} A = i32\n{ty} B = {b}\n# --- Group two ---\n\n{ty} C = i32\n{ty} D = {b}\n# Nullable\n{ty} E = i32\n"
        );
        let output = format(&source, locale);
        let expected = format!(
            "{ty} A = i32\n{ty} B = {b}\n\n# --- Group two ---\n{ty} C = i32\n{ty} D = {b}\n\n# Nullable\n{ty} E = i32\n"
        );
        assert_eq!(output, expected, "{locale}");
        assert_eq!(output, format(&output, locale));
    }
}

fn tokens(source: &str, locale: &str) -> Vec<String> {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).unwrap();
    lex_with_locale_pack(source, &pack)
        .tokens
        .iter()
        .filter(|token| !matches!(token.kind, TokenKind::Newline | TokenKind::Eof))
        .map(|token| source[token.span.start as usize..token.span.end as usize].to_owned())
        .collect()
}

#[test]
fn vertical_spacing_comments_and_boundaries() {
    for (locale, c, f, i, r, t) in [
        ("en", "const", "fn", "if", "return", "then"),
        ("la", "fixum", "functio", "si", "redde", "ergo"),
    ] {
        let source = format!(
            "# first\n#\n# paragraph\n{c} i32 A = 0\n\n\n# group\n#\n# details\n{c} i32 B = 1\n\n{f} check(i32 x) → i32 {{\n    {i} x ≡ 0 {t} {r} 0\n\n\n    # group\n    #\n    # details\n    {i} x ≡ 1 {t} {r} 1\n    {r} 2\n}}\n\n{c} i32 C = 2\n"
        );
        let output = format(&source, locale);
        assert!(
            output.contains(&format!(
                "# first\n#\n# paragraph\n{c} i32 A = 0\n\n# group\n#\n# details\n{c} i32 B = 1"
            )),
            "{output}"
        );
        assert!(
            output.contains(&format!(
                "{i} x ≡ 0 {t} {r} 0\n\n    # group\n    #\n    # details\n    {i} x ≡ 1 {t} {r} 1"
            )),
            "{output}"
        );
        assert!(
            output.contains(&format!("{c} i32 B = 1\n\n{f} check")),
            "{output}"
        );
        assert!(output.contains(&format!("}}\n\n{c} i32 C = 2")), "{output}");
        assert_eq!(tokens(&source, locale), tokens(&output, locale));
        assert_eq!(output, format(&output, locale));
    }
}

#[test]
fn vertical_spacing_comment_trailing_blank_runs_attach_to_code() {
    for (locale, c, f, i, r, t) in [
        ("en", "const", "fn", "if", "return", "then"),
        ("la", "fixum", "functio", "si", "redde", "ergo"),
    ] {
        let source = format!(
            "{c} i32 A = 0\n# note\n\n\n{c} i32 B = 1\n\n{f} check(i32 x) → i32 {{\n    {i} x ≡ 0 {t} {r} 0\n    # note\n\n\n    {i} x ≡ 1 {t} {r} 1\n    {r} 2\n}}\n"
        );
        let output = format(&source, locale);
        assert!(
            output.contains(&format!("{c} i32 A = 0\n\n# note\n{c} i32 B")),
            "{output}"
        );
        assert!(
            output.contains(&format!("{r} 0\n\n    # note\n    {i} x ≡ 1")),
            "{output}"
        );
        assert_eq!(tokens(&source, locale), tokens(&output, locale));
        assert_eq!(output, format(&output, locale));
    }
}

#[test]
fn vertical_spacing_preserves_authored_statement_breaks_without_forcing_block_gaps() {
    for (locale, c, f, i, r, t) in [
        ("en", "const", "fn", "if", "return", "then"),
        ("la", "fixum", "functio", "si", "redde", "ergo"),
    ] {
        let source = format!(
            "{c} i32 A = 0\n\n{c} i32 B = 1\n\n{f} check(i32 x) → i32 {{\n    {i} x ≡ 0 {t} {r} 0\n\n    {i} x ≡ 1 {t} {r} 1\n    {i} x ≡ 2 {{\n        {i} x ≡ 3 {t} {r} 3\n        {r} 4\n    }}\n    {i} x ≡ 5 {t} {r} 5\n    {r} 6\n}}\n"
        );
        let output = format(&source, locale);
        assert!(
            output.contains(&format!("{c} i32 A = 0\n\n{c} i32 B = 1")),
            "{output}"
        );
        assert!(
            output.contains(&format!(
                "{i} x ≡ 0 {t} {r} 0\n\n    {i} x ≡ 1 {t} {r} 1\n    {i} x ≡ 2 {{"
            )),
            "{output}"
        );
        assert!(
            output.contains(&format!("    }}\n    {i} x ≡ 5")),
            "{output}"
        );
        assert_eq!(tokens(&source, locale), tokens(&output, locale));
        assert_eq!(output, format(&output, locale));
    }
}

#[test]
fn vertical_spacing_compact_assignment_checks() {
    for (locale, f, i, v, r, t) in [
        ("en", "fn", "if", "mut", "return", "then"),
        ("la", "functio", "si", "varia", "redde", "ergo"),
    ] {
        let source = format!(
            "{f} clamp(i32 x) → i32 {{\n    {v} i32 y ← x\n    {i} y ≺ 0 {t} y ← 0\n    {i} y ≻ 10 {t} y ← 10\n    {r} y\n}}\n"
        );
        let output = format(&source, locale);
        assert!(
            output.contains(&format!(
                "{v} i32 y ← x\n    {i} y ≺ 0 {t} y ← 0\n    {i} y ≻ 10 {t} y ← 10\n    {r} y"
            )),
            "{output}"
        );
        assert_eq!(output, format(&output, locale));
    }
}

#[test]
fn vertical_spacing_comment_paragraphs() {
    for (locale, c) in [("en", "const"), ("la", "fixum")] {
        let source = format!("{c} i32 A = 0\n# first\n\n\n# second\n#\n# third\n{c} i32 B = 1\n");
        let output = format(&source, locale);
        assert!(
            output.contains(&format!(
                "{c} i32 A = 0\n\n# first\n\n# second\n#\n# third\n{c} i32 B"
            )),
            "{output}"
        );
        assert_eq!(tokens(&source, locale), tokens(&output, locale));
        assert_eq!(output, format(&output, locale));
    }
}

#[test]
fn vertical_spacing_therefore_guards() {
    for (locale, f, i, r, t) in [
        ("en", "fn", "if", "return", "then"),
        ("la", "functio", "si", "redde", "ergo"),
    ] {
        let source = format!(
            "{f} check(i32 x) → i32 {{\n    {i} x ≡ 0 ∴ 0\n    {i} x ≡ 1 ∴ 1\n    {r} 2\n}}\n"
        );
        let output = format(&source, locale);
        assert!(
            output.contains(&format!(
                "{i} x ≡ 0 {t} {r} 0\n    {i} x ≡ 1 {t} {r} 1\n    {r} 2"
            )),
            "{output}"
        );
        assert_eq!(output, format(&output, locale));
    }
}

#[test]
fn vertical_spacing_if_with_body_comment_stays_tight_unless_authored() {
    for (locale, f, i, r, t) in [
        ("en", "fn", "if", "return", "then"),
        ("la", "functio", "si", "redde", "ergo"),
    ] {
        let source = format!(
            "{f} check(i32 x) → i32 {{\n    {i} x ≡ 0 {t} {r} 0\n    {i} x ≡ 1 {{\n        # body note\n        {r} 1\n    }}\n    {i} x ≡ 2 {t} {r} 2\n    {r} 3\n}}\n"
        );
        let output = format(&source, locale);
        assert!(
            output.contains(&format!(
                "{r} 0\n    {i} x ≡ 1 {{\n        # body note\n        {r} 1\n    }}\n    {i} x ≡ 2"
            )),
            "{output}"
        );
        assert_eq!(tokens(&source, locale), tokens(&output, locale));
        assert_eq!(output, format(&output, locale));
    }
}

#[test]
fn thread_clause_emit_test_source_round_trip() {
    for (locale, reduce, scan, clause) in [
        (
            "en",
            "@ kernel\nfn total(tensor<f32, [4]> xs, f32 ordered) → f32 { return reduce via sum from xs at [i] thread MODE let x { return x + ordered } }",
            "@ kernel\nfn prefix(tensor<f32, [4]> xs, f32 ordered) → tensor<f32, [4]> { return scan via sum from xs at [i] thread MODE let x { return x + ordered } }",
            "thread",
        ),
        (
            "la",
            "@ nucleum\nfunctio total(tensor<f32, [4]> xs, f32 ordered) → f32 { redde reducta via summa ex xs apud [i] filum MODE sit x { redde x + ordered } }",
            "@ nucleum\nfunctio prefix(tensor<f32, [4]> xs, f32 ordered) → tensor<f32, [4]> { redde scan via summa ex xs apud [i] filum MODE sit x { redde x + ordered } }",
            "filum",
        ),
    ] {
        for source in [reduce, scan] {
            for directive in ["lane", "ordered"] {
                let output = format(&source.replace("MODE", directive), locale);
                assert!(
                    output.contains(&format!("{clause} {directive}")),
                    "{output}"
                );
                assert!(output.contains("x + ordered"), "{output}");
                assert_eq!(output, format(&output, locale));
            }
        }
    }
}

#[test]
fn preserves_single_line_if_then_and_braced_if_forms() {
    let source = "\
fn demo(i32 x, mut list<i32> xs) → i32 ⇥ string {
    if x ≺ 0 then throw \"negative\"
    if x ≡ 0 then return 0
    if x ≡ 1 then xs.append(x)
    if x ≡ 2 {
        return 2
    }
    for exclusive 4 let i {
        if i ≡ 2 then break
        if i ≡ 1 then continue
    }
    return x
}
";
    let output = format(source, "en");
    assert!(
        output.contains("    if x ≺ 0 then throw \"negative\"\n"),
        "single-line if-then-throw must stay single-line:\n{output}"
    );
    assert!(
        output.contains("    if x ≡ 0 then return 0\n"),
        "single-line if-then-return must stay single-line:\n{output}"
    );
    assert!(
        output.contains("    if x ≡ 1 then xs.append(x)\n"),
        "single-line if-then-call must stay single-line:\n{output}"
    );
    assert!(
        output.contains("    if x ≡ 2 {\n        return 2\n    }\n"),
        "braced if-return must stay braced:\n{output}"
    );
    assert!(
        output.contains("        if i ≡ 2 then break\n        if i ≡ 1 then continue\n"),
        "single-line if-then-break/continue must stay single-line:\n{output}"
    );
    assert_eq!(output, format(&output, "en"));
}

#[test]
fn preserves_hex_binary_octal_and_underscore_integer_literals() {
    let source = "\
const u32 HI = 0xD800
const u32 MASK = 0x7fffffff
const u32 BITS = 0b_0000_0101
const u32 MODE = 0o755
const i64 MILLION = 1_000_000
const inf BIG_DEC = 1_000_000_000_000_000_000_000
const inf BIG_HEX = 0XDEAD_BEEF_DEAD_BEEF_DEAD

fn combine(u32 a) → u32 {
    return (a ∧ 0x00FF) ∨ 0x10000
}
";
    let output = format(source, "en");
    for expected in [
        "0xD800",
        "0x7fffffff",
        "0b_0000_0101",
        "0o755",
        "1_000_000",
        "1_000_000_000_000_000_000_000",
        "0XDEAD_BEEF_DEAD_BEEF_DEAD",
        "0x00FF",
        "0x10000",
    ] {
        assert!(
            output.contains(expected),
            "expected literal {expected} to survive formatting:\n{output}"
        );
    }
    assert_eq!(output, format(&output, "en"));
}

#[test]
fn preserves_match_default_versus_explicit_case_wildcard() {
    let source = "\
union Kind {
    A,
    B,
    C
}

fn with_default(Kind k) → i32 {
    match k {
        case A {
            return 1
        }
        default {
            return 0
        }
    }
}

fn with_multi_default(bool a, bool b) → i32 {
    match a with b {
        case true with true {
            return 1
        }
        default {
            return 0
        }
    }
}

fn with_case_wildcard(Kind k) → i32 {
    match k {
        case A {
            return 1
        }
        case _ {
            return 0
        }
    }
}
";
    let output = format(source, "en");
    assert!(
        output.contains("fn with_default(Kind k) → i32 {\n    match k {\n        case A {\n            return 1\n        }\n        default {\n            return 0\n        }\n    }\n}"),
        "single-subject match default must stay default:\n{output}"
    );
    assert!(
        output.contains("fn with_multi_default(bool a, bool b) → i32 {\n    match a with b {\n        case true with true {\n            return 1\n        }\n        default {\n            return 0\n        }\n    }\n}"),
        "multi-subject match default must stay default:\n{output}"
    );
    assert!(
        output.contains("fn with_case_wildcard(Kind k) → i32 {\n    match k {\n        case A {\n            return 1\n        }\n        case _ {\n            return 0\n        }\n    }\n}"),
        "explicit case _ must stay case _:\n{output}"
    );
    assert_eq!(output, format(&output, "en"));
}

#[test]
fn keeps_clarity_parentheses_and_strips_redundant_ones() {
    let source = "\
fn exprs(signed a, signed b, signed c, signed shift, signed mask, signed ∪ none opt, bool x, bool y, bool z) → signed {
    let signed p1 ← (a + b) + c
    let signed p2 ← (a * b) + c
    let signed p3 ← (a ⇒ shift) ∧ mask
    let signed p4 ← 0x10000 + ((a - 0xD800) ⇐ 10)
    let signed p5 ← a ⇐ (32 - shift)
    let signed p6 ← a * (opt coalesce 1)
    let signed p7 ← (a % 2) * 4
    let bool p8 ← x or (y and z)
    if p8 then return p1 + p2 + p3 + p4 + p5 + p6 + p7
    return 0
}
";
    let output = format(source, "en");
    assert!(output.contains("let signed p1 ← a + b + c\n"), "{output}");
    assert!(output.contains("let signed p2 ← a * b + c\n"), "{output}");
    assert!(
        output.contains("let signed p3 ← (a ⇒ shift) ∧ mask\n"),
        "{output}"
    );
    assert!(
        output.contains("let signed p4 ← 0x10000 + ((a - 0xD800) ⇐ 10)\n"),
        "{output}"
    );
    assert!(
        output.contains("let signed p5 ← a ⇐ (32 - shift)\n"),
        "{output}"
    );
    assert!(
        output.contains("let signed p6 ← a * (opt ⁇ 1)\n"),
        "{output}"
    );
    assert!(output.contains("let signed p7 ← (a % 2) * 4\n"), "{output}");
    assert!(
        output.contains("let bool p8 ← x or (y and z)\n"),
        "{output}"
    );
    assert_eq!(output, format(&output, "en"));
}
