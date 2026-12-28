//! Point-pattern reduction formatting and locale conversion.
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

fn emit(source: &str, from: &str, to: &str) -> String {
    let from = LocalePack::from_toml_path(workspace_locale_pack_path(from)).unwrap();
    let to = LocalePack::from_toml_path(workspace_locale_pack_path(to)).unwrap();
    let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &from));
    assert!(parsed.success(), "{:?}\n{source}", parsed.errors);
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(from);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "{:?}\n{source}", analysis.diagnostics);
    FaberCodegen::new(&analysis.types, &parsed.interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &Surface(PackSurface::locale(&to)),
        )
        .unwrap()
        .code
}

#[test]
fn point_reduction_roundtrips_across_core_locales() {
    let source = r#"
space Grid { axis size x ∈ [2, 4] axis size y ∈ [1, 2] }
fn glyph() → unsigned { return ∑ from Grid let [x, ?] ∴ x }
fn word() → unsigned { return reduce via sum from Grid let [x, y] if x ≻ 2 ∴ x * y }
fn grouped() → tensor<unsigned, [2]> { return ∑ from Grid at [i, j] per i let [x, y] ∴ x * y }
"#;
    let en = emit(source, "en", "en");
    assert!(en.contains("[x, ?]"), "{en}");
    assert!(en.contains("[x, y]"), "{en}");
    let la = emit(&en, "en", "la");
    let en_again = emit(&la, "la", "en");
    assert!(en_again.contains("[x, ?]"), "{en_again}");
    assert!(en_again.contains("[x, y]"), "{en_again}");
    assert_eq!(en_again, emit(&en_again, "en", "en"));
}
