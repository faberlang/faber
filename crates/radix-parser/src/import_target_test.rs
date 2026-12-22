#![cfg(feature = "private-tests")]
//! Parser tests for target-native imports: `import python "math" m` (la
//! `importa python "math" m`). The target word sits in the slot where `from`
//! (la `ex`) or `{` stands, is never translated, and an unknown word is PARSE050
//! `import_target_unknown` with a did-you-mean (args `target`, `suggestion`).
//! Tests identify diagnostics by issue and args, never by message text.

use crate::test_support::{has_arg, parse_ok_la, parse_program_la};
use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{ImportDecl, ImportKind, StmtKind};

/// English surface for the import words these tests use.
struct EnImportPack;

impl KeywordPack for EnImportPack {
    fn pack_id(&self) -> &'static str {
        "en-import-test"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "import" => Some("importa"),
            "from" => Some("ex"),
            "as" => Some("ut"),
            "const" => Some("fixum"),
            "let" => Some("sit"),
            "rest" => Some("ceteri"),
            _ => None,
        }
    }

    fn type_latin_key(&self, _text: &str) -> Option<&str> {
        None
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &EnImportPack))
}

fn imports(result: &ParseResult) -> Vec<&ImportDecl> {
    result
        .program
        .as_ref()
        .expect("program")
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            StmtKind::Import(decl) => Some(decl),
            _ => None,
        })
        .collect()
}

fn target_word(result: &ParseResult, decl: &ImportDecl) -> Option<String> {
    decl.target
        .as_ref()
        .map(|word| result.interner.resolve(word.name).to_owned())
}

fn issue_error<'a>(
    result: &'a ParseResult,
    id: radix_diagnostics::DiagnosticId,
) -> &'a crate::ParseError {
    result
        .errors
        .iter()
        .find(|err| err.diagnostic_id == Some(id))
        .unwrap_or_else(|| panic!("expected {id:?}: {:?}", result.errors))
}

#[test]
fn en_target_import_records_target_specifier_and_binding() {
    let result = parse_en("import python \"math\" m");
    assert!(result.success(), "{:?}", result.errors);
    let [decl] = imports(&result)[..] else {
        panic!("one import")
    };
    assert_eq!(target_word(&result, decl).as_deref(), Some("python"));
    assert_eq!(result.interner.resolve(decl.path), "math");
    assert!(matches!(
        &decl.kind,
        ImportKind::Named {
            alias: None,
            inferred: false,
            ..
        }
    ));
}

#[test]
fn target_import_accepts_the_explicit_module_binding_marker() {
    let result = parse_en("import python \"math\" let m");
    assert!(result.success(), "{:?}", result.errors);
    let [decl] = imports(&result)[..] else {
        panic!("one import")
    };
    assert_eq!(target_word(&result, decl).as_deref(), Some("python"));
    assert!(matches!(
        &decl.kind,
        ImportKind::Named {
            alias: None,
            inferred: false,
            ..
        }
    ));
}

#[test]
fn target_import_accepts_an_explicit_selective_binding_pattern() {
    let result = parse_en("import python \"math\" let { sqrt, pi as half_pi }");
    assert!(result.success(), "{:?}", result.errors);
    let [decl] = imports(&result)[..] else {
        panic!("one import")
    };
    assert_eq!(target_word(&result, decl).as_deref(), Some("python"));
    let ImportKind::Selective { members } = &decl.kind else {
        panic!("expected target selective import")
    };
    assert_eq!(members.len(), 2);
    assert_eq!(result.interner.resolve(members[1].name.name), "pi");
    assert_eq!(
        result
            .interner
            .resolve(members[1].alias.as_ref().expect("alias").name),
        "half_pi"
    );
}

#[test]
fn en_go_target_import_resolves() {
    let result = parse_en("import go \"math\" m");
    assert!(result.success(), "{:?}", result.errors);
    let [decl] = imports(&result)[..] else {
        panic!("one import")
    };
    assert_eq!(target_word(&result, decl).as_deref(), Some("go"));
    assert_eq!(result.interner.resolve(decl.path), "math");
    assert!(matches!(
        &decl.kind,
        ImportKind::Named {
            alias: None,
            inferred: false,
            ..
        }
    ));
}

#[test]
fn la_target_import_uses_the_same_untranslated_word() {
    let result = parse_ok_la("importa python \"numpy\" np");
    let [decl] = imports(&result)[..] else {
        panic!("one import")
    };
    assert_eq!(target_word(&result, decl).as_deref(), Some("python"));
    assert_eq!(result.interner.resolve(decl.path), "numpy");
}

#[test]
fn specifier_is_copied_verbatim() {
    for specifier in ["node:fs", "@scope/pkg", "net/http", "os.path"] {
        let result = parse_en(&format!("import ts \"{specifier}\" x"));
        assert!(result.success(), "{specifier}: {:?}", result.errors);
        let [decl] = imports(&result)[..] else {
            panic!("one import")
        };
        assert_eq!(result.interner.resolve(decl.path), specifier);
    }
}

#[test]
fn canonical_import_binding_forms_match_the_migration_forms() {
    let old_module = parse_en("import from \"./sample\" chosen");
    let new_module = parse_en("import from \"./sample\" let chosen");
    assert!(old_module.success(), "{:?}", old_module.errors);
    assert!(new_module.success(), "{:?}", new_module.errors);
    let old_import = imports(&old_module)[0];
    let new_import = imports(&new_module)[0];
    let (
        ImportKind::Named {
            name: old_name,
            alias: old_alias,
            inferred: old_inferred,
        },
        ImportKind::Named {
            name: new_name,
            alias: new_alias,
            inferred: new_inferred,
        },
    ) = (&old_import.kind, &new_import.kind)
    else {
        panic!("both forms bind one module");
    };
    assert_eq!(old_module.interner.resolve(old_name.name), "chosen");
    assert_eq!(new_module.interner.resolve(new_name.name), "chosen");
    assert!(old_alias.is_none() && new_alias.is_none());
    assert!(!old_inferred && !new_inferred);

    let old_members = parse_en("import from \"./sample\" const a, b as c");
    let new_members = parse_en("import from \"./sample\" let { a, b as c }");
    assert!(old_members.success(), "{:?}", old_members.errors);
    assert!(new_members.success(), "{:?}", new_members.errors);
    let (ImportKind::Selective { members: old }, ImportKind::Selective { members: new }) = (
        &imports(&old_members)[0].kind,
        &imports(&new_members)[0].kind,
    ) else {
        panic!("both forms bind selective members");
    };
    let names = |result: &ParseResult, members: &[radix_syntax::ImportValueBinding]| {
        members
            .iter()
            .map(|member| {
                (
                    result.interner.resolve(member.name.name).to_owned(),
                    member
                        .alias
                        .as_ref()
                        .map(|alias| result.interner.resolve(alias.name).to_owned()),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(names(&old_members, old), names(&new_members, new));
}

#[test]
fn canonical_default_import_and_following_binding_declaration_stay_distinct() {
    let default = parse_en("import from \"./sample\"");
    assert!(default.success(), "{:?}", default.errors);
    assert!(matches!(
        imports(&default)[0].kind,
        ImportKind::Named { inferred: true, .. }
    ));

    let source = "import from \"./sample\"\nlet signed count ← 1";
    let result = parse_en(source);
    assert!(result.success(), "{:?}", result.errors);
    assert_eq!(result.program.expect("program").statements.len(), 2);

    let source = "import from \"./sample\" let chosen\nmain { }";
    let result = parse_en(source);
    assert!(result.success(), "{:?}", result.errors);
    let [import, _main] = &result.program.as_ref().expect("program").statements[..] else {
        panic!("expected import and main");
    };
    assert!(matches!(
        &import.kind,
        StmtKind::Import(ImportDecl {
            kind: ImportKind::Named {
                inferred: false,
                ..
            },
            ..
        })
    ));
}

#[test]
fn canonical_braced_import_pattern_rejects_empty_rest_and_trailing_comma() {
    for (source, id) in [
        (
            "import from \"./sample\" let {}",
            radix_diagnostics::DiagnosticId::ParseSelectiveImportMissingMember,
        ),
        (
            "import from \"./sample\" let { a, }",
            radix_diagnostics::DiagnosticId::SelectiveImportTrailingComma,
        ),
        (
            "import from \"./sample\" let { a, rest rest }",
            radix_diagnostics::DiagnosticId::SelectiveImportRestRefused,
        ),
    ] {
        let result = parse_en(source);
        assert!(
            result
                .errors
                .iter()
                .any(|error| error.diagnostic_id == Some(id)),
            "expected {id:?} for {source:?}, got {:?}",
            result.errors
        );
    }
}

#[test]
fn ordinary_binding_forms_follow_the_specifier() {
    let wildcard = parse_en("import python \"os\" * as osmod");
    assert!(wildcard.success(), "{:?}", wildcard.errors);
    assert!(matches!(
        imports(&wildcard)[0].kind,
        ImportKind::Wildcard { .. }
    ));

    let selective = parse_en("import python \"math\" const sqrt, pi as p");
    assert!(selective.success(), "{:?}", selective.errors);
    let ImportKind::Selective { members } = &imports(&selective)[0].kind else {
        panic!("selective")
    };
    assert_eq!(members.len(), 2);
    assert!(members[1].alias.is_some());
}

#[test]
fn target_imports_stack_and_ordinary_imports_keep_no_target() {
    let result =
        parse_en("import python \"math\" m\nimport python \"os\" os\nimport from \"./a\" a");
    assert!(result.success(), "{:?}", result.errors);
    let all = imports(&result);
    assert_eq!(all.len(), 3);
    assert!(all[0].target.is_some() && all[1].target.is_some());
    assert!(all[2].target.is_none());
}

#[test]
fn misspelled_target_is_named_with_a_did_you_mean() {
    let result = parse_en("import pyton \"math\" m");
    let error = issue_error(
        &result,
        radix_diagnostics::DiagnosticId::ImportTargetUnknown,
    );
    assert!(has_arg(error, "target", "pyton"));
    assert!(has_arg(error, "suggestion", "python"));
}

#[test]
fn unknown_target_far_from_every_name_has_no_suggestion() {
    let result = parse_en("import zzzzzzzz \"math\" m");
    let error = issue_error(
        &result,
        radix_diagnostics::DiagnosticId::ImportTargetUnknown,
    );
    assert!(!error.args.iter().any(|arg| arg.name == "suggestion"));
}

#[test]
fn target_import_requires_an_explicit_binding() {
    let result = parse_en("import python \"math\"");
    issue_error(
        &result,
        radix_diagnostics::DiagnosticId::ImportTargetBindingRequired,
    );
}

#[test]
fn target_word_is_contextual_to_the_slot() {
    // `python` is an ordinary identifier everywhere else.
    let result = parse_en("let _ python ← 1");
    assert!(
        !result.errors.iter().any(|err| crate::test_support::has_id(
            err,
            radix_diagnostics::DiagnosticId::ImportTargetUnknown
        )),
        "{:?}",
        result.errors
    );
}

#[test]
fn latin_misspelling_gets_the_same_diagnostic() {
    let result = parse_program_la("importa goo \"fmt\" f");
    let error = issue_error(
        &result,
        radix_diagnostics::DiagnosticId::ImportTargetUnknown,
    );
    assert!(has_arg(error, "suggestion", "go"));
}

#[test]
fn braced_selective_import_reports_missing_separator_and_wildcard() {
    use radix_diagnostics::DiagnosticId;
    for (source, id) in [
        (include_str!("../../../corpus/behavior/import-declaration/eot-selective-import-missing-separator-rejected/main.fab").split_once("+++ faber\n").unwrap().1, DiagnosticId::ItemListMissingSeparator),
        (include_str!("../../../corpus/behavior/import-declaration/eot-selective-import-wildcard-mixing-rejected-3/main.fab").split_once("+++ faber\n").unwrap().1, DiagnosticId::SelectiveImportWildcardMixing),
        ("importa ex \"norma:consolum\" sit { dic, * }", DiagnosticId::SelectiveImportWildcardMixing),
        ("importa ex \"norma:consolum\" sit { dic, }", DiagnosticId::SelectiveImportTrailingComma),
    ] {
        let result = parse_program_la(source);
        issue_error(&result, id);
    }
    for (source, id) in [
        (
            "import python \"os\" let { path name }",
            DiagnosticId::ItemListMissingSeparator,
        ),
        (
            "import python \"os\" let { path * }",
            DiagnosticId::SelectiveImportWildcardMixing,
        ),
    ] {
        issue_error(&parse_en(source), id);
    }
}

#[test]
fn unbraced_selective_import_requires_a_member_at_eof() {
    let (_, source) = include_str!("../../../corpus/behavior/import-declaration/eot-selective-import-empty-list-rejected-1/main.fab")
        .split_once("+++ faber\n")
        .unwrap();
    let result = parse_program_la(source);
    let error = issue_error(
        &result,
        radix_diagnostics::DiagnosticId::ParseSelectiveImportMissingMember,
    );
    assert_eq!(error.span.start as usize, source.len());

    issue_error(
        &parse_en("import from \"./sample\" let const"),
        radix_diagnostics::DiagnosticId::ParseSelectiveImportMissingMember,
    );

    // Nonterminal and explicitly exported keyword bindings are still valid.
    for source in [
        "importa ex \"./sample\" sit fixum\nincipit {}",
        "importa ex \"./sample\" publica sit fixum",
    ] {
        let result = parse_ok_la(source);
        let ImportKind::Named { name, .. } = &imports(&result)[0].kind else {
            panic!("expected named import");
        };
        assert_eq!(result.interner.resolve(name.name), "fixum");
    }
}

#[test]
fn en_selective_import_mistakes_name_braced_binding() {
    for source in [
        "import from \"./eval\" let eval, parse",
        "import from \"norma:console\" { print }",
    ] {
        let result = parse_en(source);
        issue_error(
            &result,
            radix_diagnostics::DiagnosticId::ImportSelectiveBracesRequired,
        );
    }
    assert!(parse_en("import from \"./eval\" let eval").success());
    assert!(parse_en("import from \"./eval\" const eval, parse").success());
    let next_line_block = parse_en("import from \"./eval\"\n{ let signed x ← 1 }\n");
    assert!(next_line_block.success(), "{:?}", next_line_block.errors);
    assert_eq!(imports(&next_line_block).len(), 1);
    let next_line_json = parse_en("import from \"./eval\"\n{\"key\": 1}\n");
    assert!(
        !next_line_json.errors.iter().any(|err| err.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ImportSelectiveBracesRequired)),
        "{:?}",
        next_line_json.errors
    );
    assert_eq!(imports(&next_line_json).len(), 1);
}
