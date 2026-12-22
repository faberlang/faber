//! Pattern integer literals keep authored non-plain spellings through format.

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
fn preserves_hex_binary_and_negated_pattern_integer_spellings() {
    // `switch` (`elige`) admits literal case values; `match` (`discerne`) does not.
    let source = "\
fn classify(signed n) → signed {
    switch n {
        case 0xFF {
            return 1
        }
        case -0b1 {
            return 2
        }
        case 0o755 {
            return 3
        }
        case 1_000 {
            return 4
        }
        default {
            return 0
        }
    }
}
";
    let output = format(source, "en");
    for expected in ["case 0xFF", "case -0b1", "case 0o755", "case 1_000"] {
        assert!(
            output.contains(expected),
            "expected pattern {expected} to survive formatting:\n{output}"
        );
    }
    assert!(
        !output.contains("case 255") && !output.contains("case -1 {"),
        "pattern integers must not collapse to decimal:\n{output}"
    );
    assert_eq!(output, format(&output, "en"));
}
