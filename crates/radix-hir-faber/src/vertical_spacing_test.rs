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
                "{v} i32 y ← x\n    {i} y ≺ 0 {{\n        y ← 0\n    }}\n    {i} y ≻ 10 {{\n        y ← 10\n    }}\n    {r} y"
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
