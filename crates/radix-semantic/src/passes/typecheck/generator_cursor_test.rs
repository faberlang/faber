//! A6c: a `fiunt` call is typed `cursor<T>`, not `lista<T>`.

use crate::PassConfig;
use radix_target::Target;

fn latin_pack() -> crate::locale::LocalePack {
    crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
        .expect("load Latin locale pack")
}

fn errors(source: &str) -> usize {
    let lex = radix_lexer::lex_with_locale_pack(source, &latin_pack());
    let mut parse = radix_parser::parse(lex);
    let program = parse.program.expect("parse");
    let config = PassConfig::for_target(Target::HirRust);
    let result = crate::analyze(&program, &config, &mut parse.interner);
    result
        .diagnostics
        .iter()
        .filter(|diagnostic| !matches!(diagnostic.kind, crate::SemanticErrorKind::Warning(_)))
        .count()
}

const GEN: &str = "functio gen() fiunt → signatus {\n    cede 1\n}\n";

fn program(body: &str) -> String {
    format!("{GEN}\nincipit {{\n    {body}\n}}\n")
}

#[test]
fn generator_call_binds_to_cursor() {
    assert_eq!(errors(&program("sit cursor<signatus> c ← gen()")), 0);
}

#[test]
fn generator_call_is_not_a_list() {
    assert!(errors(&program("sit lista<signatus> xs ← gen()")) > 0);
}

#[test]
fn generator_call_collects_to_list_by_conversion() {
    assert_eq!(
        errors(&program("sit lista<signatus> xs ← gen() ↦ lista<signatus>")),
        0
    );
}
