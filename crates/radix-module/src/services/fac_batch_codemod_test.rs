//! Span-based fac modifier codemod service tests.

use super::rewrite_fac_batch_modifiers;
use crate::locale::LocalePack;

fn pack(locale: &str) -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
        .unwrap_or_else(|err| panic!("installed {locale} pack should load: {err:?}"))
}

#[test]
fn english_rewrites_only_the_fac_modifier_span() {
    let source = "+++\nlocale = \"en\"\n+++\n# all stays in this comment\ndo all { nota \"all\" }\n";
    let expected = "+++\nlocale = \"en\"\n+++\n# all stays in this comment\ndo batch { nota \"all\" }\n";
    let result = rewrite_fac_batch_modifiers(&pack("en"), source).expect("codemod");
    assert_eq!(result.rewritten, 1);
    assert_eq!(result.source, expected);
}

#[test]
fn latin_rewrites_omnia_to_gregatim() {
    let source = "+++\nlocale = \"la\"\n+++\nfac omnia { nota \"omnia\" }\n";
    let expected = "+++\nlocale = \"la\"\n+++\nfac gregatim { nota \"omnia\" }\n";
    let result = rewrite_fac_batch_modifiers(&pack("la"), source).expect("codemod");
    assert_eq!(result.rewritten, 1);
    assert_eq!(result.source, expected);
}

#[test]
fn localized_reader_spellings_are_used_for_both_modifier_words() {
    let source = "+++\nlocale = \"zh-Hans\"\n+++\n执行 全部 {}\n";
    let expected = "+++\nlocale = \"zh-Hans\"\n+++\n执行 批量 {}\n";
    let result = rewrite_fac_batch_modifiers(&pack("zh-Hans"), source).expect("codemod");
    assert_eq!(result.rewritten, 1);
    assert_eq!(result.source, expected);
}

#[test]
fn matching_reduction_and_identifier_omnia_are_not_modifier_tokens() {
    let source = r"discretio Mandatum { Moveo, Tace }
functio probe(Mandatum m, tensor<numerus, [4]> xs, numerus omnia) → numerus {
    discerne omnia m {
        casu Moveo { redde reducta via omnia ex xs singula }
        casu Tace { redde omnia }
    }
}
fac omnia {}
";
    let expected = source.replace("fac omnia {}", "fac gregatim {}");
    let result = rewrite_fac_batch_modifiers(&pack("la"), source).expect("codemod");
    assert_eq!(result.rewritten, 1);
    assert_eq!(result.source, expected);
}

#[test]
fn codemod_is_idempotent_and_refuses_parse_errors() {
    let input = "fac omnia {}\n";
    let once = rewrite_fac_batch_modifiers(&pack("la"), input).expect("first rewrite");
    let twice = rewrite_fac_batch_modifiers(&pack("la"), &once.source).expect("second rewrite");
    assert_eq!(once.rewritten, 1);
    assert_eq!(twice.rewritten, 0);
    assert_eq!(twice.source, once.source);
    assert!(rewrite_fac_batch_modifiers(&pack("la"), "fac omnia {\n").is_err());
}

#[test]
fn english_keyword_slot_failure_still_refuses_the_rewrite() {
    let source = "do all { for ex xs let x {} }";
    assert!(rewrite_fac_batch_modifiers(&pack("en"), source).is_err());
}
