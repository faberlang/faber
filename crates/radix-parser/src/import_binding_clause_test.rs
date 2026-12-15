//! Parser tests for the authored import binding clause: the canonical `let`
//! shapes (`let name`, `let { member [as alias], … }`, the omitted default
//! binding, and the braced record) against the retired migration-window tails
//! (bare `name`, `name as alias`, `* as alias`, `const` selector). The clause
//! is recorded on `ImportDecl` so lowering can name the retired form; these
//! tests assert the recorded clause, never message text.

use crate::test_support::parse_ok_la;
use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{ImportClause, ImportDecl, ImportKind, StmtKind};

/// English surface for the import words these tests use.
struct EnImportPack;

impl KeywordPack for EnImportPack {
    fn pack_id(&self) -> &'static str {
        "en-import-clause-test"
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
            "print" => Some("nota"),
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

fn import_of(result: &ParseResult) -> &ImportDecl {
    let [stmt] = &result.program.as_ref().expect("program").statements[..] else {
        panic!("expected exactly one import statement");
    };
    let StmtKind::Import(decl) = &stmt.kind else {
        panic!("expected an import statement, got {:?}", stmt.kind);
    };
    decl
}

#[test]
fn shared_line_import_declaration_spans() {
    for (source, expected) in [
        (
            "import from \"norma:console\" console.print(\"ok\")",
            "import from \"norma:console\"",
        ),
        (
            "print \"before\" import from \"norma:console\"\nconsole.print(\"ok\")",
            "import from \"norma:console\"",
        ),
        (
            "import from \"norma:console\" let { print } print \"ok\"",
            "import from \"norma:console\" let { print }",
        ),
        (
            "import from \"norma:console\" let c\nc.print(\"ok\")",
            "import from \"norma:console\" let c",
        ),
    ] {
        let result = parse_en(source);
        assert!(result.success(), "{source}: {:?}", result.errors);
        let program = result.program.unwrap();
        let imports: Vec<_> = program
            .statements
            .iter()
            .filter_map(|stmt| match &stmt.kind {
                StmtKind::Import(decl) => {
                    Some(&source[decl.span.start as usize..decl.span.end as usize])
                }
                _ => None,
            })
            .collect();
        assert_eq!(imports, [expected]);
    }
}

#[test]
fn omitted_clause_marks_the_inferred_default_binding() {
    let result = parse_en("import from \"./sample\"\n");
    let decl = import_of(&result);
    assert_eq!(decl.clause, ImportClause::Omitted);
    assert!(matches!(
        &decl.kind,
        ImportKind::Named { inferred: true, .. }
    ));
}

#[test]
fn sit_clause_marks_named_and_braced_pattern_forms() {
    let named = parse_en("import from \"./sample\" let chosen\n");
    let decl = import_of(&named);
    assert_eq!(decl.clause, ImportClause::Bind);
    assert!(matches!(
        &decl.kind,
        ImportKind::Named {
            inferred: false,
            ..
        }
    ));

    let selective = parse_en("import from \"./sample\" let { a, b as c }\n");
    let decl = import_of(&selective);
    assert_eq!(decl.clause, ImportClause::Bind);
    assert!(matches!(&decl.kind, ImportKind::Selective { .. }));
}

#[test]
fn bare_clause_marks_the_unmarked_name_and_alias_tails() {
    let plain = parse_en("import from \"./sample\" sample\n");
    let decl = import_of(&plain);
    assert_eq!(decl.clause, ImportClause::Bare);
    let ImportKind::Named {
        alias, inferred, ..
    } = &decl.kind
    else {
        panic!("expected a named import");
    };
    assert!(alias.is_none(), "a bare tail has no alias marker");
    assert!(!*inferred, "the name was spelled in source");

    let aliased = parse_en("import from \"./sample\" sample as sys\n");
    let decl = import_of(&aliased);
    assert_eq!(decl.clause, ImportClause::Bare);
    assert!(matches!(
        &decl.kind,
        ImportKind::Named { alias: Some(_), .. }
    ));
}

#[test]
fn wildcard_and_const_tails_mark_their_retired_clauses() {
    let wildcard = parse_en("import from \"./sample\" * as all\n");
    let decl = import_of(&wildcard);
    assert_eq!(decl.clause, ImportClause::Wildcard);
    assert!(matches!(&decl.kind, ImportKind::Wildcard { .. }));

    let selector = parse_en("import from \"./sample\" const a, b as c\n");
    let decl = import_of(&selector);
    assert_eq!(decl.clause, ImportClause::Const);
    assert!(matches!(&decl.kind, ImportKind::Selective { .. }));
}

#[test]
fn record_import_marks_the_record_clause() {
    let record = parse_en("import { from = \"./sample\" }\n");
    let decl = import_of(&record);
    assert_eq!(decl.clause, ImportClause::Record);
    assert!(matches!(&decl.kind, ImportKind::Named { .. }));
}

#[test]
fn targeted_import_records_its_authored_tail_clause() {
    // Target-native imports keep their tails for now: their canonical shape is
    // a separate decision, and the retirement warning never fires for them.
    let targeted = parse_en("import python \"math\" m\n");
    let decl = import_of(&targeted);
    assert_eq!(decl.clause, ImportClause::Bare);
    assert!(decl.target.is_some());

    let selector = parse_en("import python \"math\" const sqrt\n");
    let decl = import_of(&selector);
    assert_eq!(decl.clause, ImportClause::Const);
}

#[test]
fn latin_surface_records_the_same_clauses() {
    let bare = parse_ok_la("importa ex \"./sample\" sample\n");
    assert_eq!(import_of(&bare).clause, ImportClause::Bare);

    let sit = parse_ok_la("importa ex \"./sample\" sit chosen\n");
    assert_eq!(import_of(&sit).clause, ImportClause::Bind);

    let fixum = parse_ok_la("importa ex \"./sample\" fixum a, b\n");
    assert_eq!(import_of(&fixum).clause, ImportClause::Const);

    let wildcard = parse_ok_la("importa ex \"./sample\" * ut all\n");
    assert_eq!(import_of(&wildcard).clause, ImportClause::Wildcard);
}
