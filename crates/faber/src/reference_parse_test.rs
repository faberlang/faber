use crate::reference_parse::entry_from_exempla;
use radix::module::driver::split_frontmatter;

#[test]
fn missing_frontmatter_fails() {
    let source = r#"functio ping() → textus {
    redde "pong"
}
"#;
    let err = entry_from_exempla("bad.fab", source, "ping").expect_err("missing fm");
    assert!(err.message.contains("missing +++ frontmatter"));
}

#[test]
fn unterminated_frontmatter_fails() {
    let source = r#"+++
term = "x"
kind = "keyword"
category = "t"
summary = "S."
syntax = "x"

functio ping() → textus {
    redde "pong"
}
"#;
    let diagnostic = split_frontmatter(source).expect_err("unterminated frontmatter");
    assert_eq!(diagnostic.issue(), "unterminated_legacy_header");

    let err = entry_from_exempla("bad.fab", source, "x").expect_err("unterminated");
    assert!(err.message.starts_with("bad.fab:"));
}

#[test]
fn invalid_frontmatter_toml_fails() {
    let source = r#"+++
term = "x"
kind = [1, 2]
category = "t"
summary = "S."
syntax = "x"
+++

incipit {}
"#;
    let err = entry_from_exempla("bad.fab", source, "x").expect_err("invalid toml");
    assert!(err.message.contains("bad.fab"));
}

#[test]
fn unknown_frontmatter_keys_are_allowed() {
    let source = r#"+++
term = "x"
kind = "keyword"
category = "t"
summary = "Smoke entry."
syntax = "x"
surprise = "extra"
+++

incipit {}
"#;
    let entry = entry_from_exempla("ok.fab", source, "x").expect("extra keys ok");
    assert_eq!(entry.term, "x");
}

#[test]
fn entry_body_wraps_prose_and_fab_block() {
    let source = r#"+++
term = "x"
kind = "keyword"
category = "t"
summary = "S"
syntax = "x"
+++
# Prose line
incipit {}
"#;
    let entry = entry_from_exempla("ok.fab", source, "x").expect("entry");
    assert_eq!(entry.body, "Prose line\n\n```fab\nincipit {}\n```\n");
}

#[test]
fn non_en_locale_exemplum_prefixes_fab_block_with_source_frontmatter() {
    let source = r#"+++
term = "x"
kind = "keyword"
category = "t"
summary = "S"
syntax = "x"
locale = "la"
+++
# Prose line
incipit {}
"#;
    let entry = entry_from_exempla("ok.fab", source, "x").expect("entry");
    let block = fab_block(&entry.body).expect("fab block");
    assert!(
        block.starts_with("+++"),
        "la exemplum block must start with source frontmatter: {block}"
    );
    assert!(
        block.contains("locale = \"la\""),
        "la exemplum block must declare its locale: {block}"
    );
}

#[test]
fn en_locale_exemplum_keeps_bare_fab_block() {
    let source = r#"+++
term = "x"
kind = "keyword"
category = "t"
summary = "S"
syntax = "x"
locale = "en"
+++
incipit {}
"#;
    let entry = entry_from_exempla("ok.fab", source, "x").expect("entry");
    let block = fab_block(&entry.body).expect("fab block");
    assert!(
        !block.starts_with("+++"),
        "en exemplum block must stay bare: {block}"
    );
}

fn fab_block(body: &str) -> Option<String> {
    let start = body.find("```fab")?;
    let code_start = body[start..].find('\n')? + start + 1;
    let code_end = body[code_start..].find("```")? + code_start;
    Some(body[code_start..code_end].to_owned())
}

#[test]
fn latex_explain_section_populates_explain_latex_and_keeps_faber_body_pure() {
    let source = r#"+++ toml
term = "trapped"
kind = "type"
category = "error"
summary = "Reifies the error channel."
syntax = "trapped<R, T>"
locale = "en"

+++ latex explain
A capture boundary reifies exits into a disjoint sum:
\[
  (\to R \mid \text{⇥ } T) \;\leadsto\; \mathrm{returned}(R) \sqcup \mathrm{thrown}(T)
\]

+++ faber
# Inline code comment stays in EXAMPLE, not scraped as header prose.
fn half(signed n) → signed {
    if n > 0 {
        return n
    }
    return 0
}
"#;
    let entry = entry_from_exempla("trapped.fab", source, "trapped").expect("entry");
    let latex = entry
        .explain_latex
        .as_deref()
        .expect("explain_latex extracted");
    assert!(latex.contains("\\mathrm{returned}(R) \\sqcup \\mathrm{thrown}(T)"));
    assert!(entry.body.starts_with("```fab\n"));
    let block = fab_block(&entry.body).expect("fab block");
    assert!(block.contains("# Inline code comment stays in EXAMPLE"));

    let rendered = crate::explain::render_plain(&crate::explain::Lookup::Exact(&entry));
    assert!(rendered.contains("DESCRIPTION\n    A capture boundary"));
    assert!(rendered.contains("returned(R) ⊔ thrown(T)"));
    // Indentation after closing `}` must return to depth 1 (`    return 0`), not depth 0.
    assert!(
        rendered
            .contains("        if n > 0 {\n            return n\n        }\n        return 0\n"),
        "expected clean indentation in EXAMPLE:\n{rendered}"
    );
}

#[test]
fn reducta_glyph_explain_renders_bigvee() {
    let source =
        include_str!("../../../corpus/reference/concept/reducta-glyph-en/reducta-glyph-en.fab");
    let entry = entry_from_exempla("reducta-glyph-en.fab", source, "reducta-glyph-en")
        .expect("corpus reference entry");
    let rendered = crate::explain::render_plain(&crate::explain::Lookup::Exact(&entry));
    assert!(rendered.contains('⋁'), "missing bigvee glyph: {rendered}");
    assert!(!rendered.contains("bigvee"), "unmapped bigvee: {rendered}");
}
