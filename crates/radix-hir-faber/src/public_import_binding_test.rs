//! Public module imports retain their named binding even when it matches the
//! path-derived default; private imports keep the existing binding elision.

use crate::{FaberCodegen, KeywordSurface, TypeBindingKind, empty_presentation};
use radix_hir::{DefId, HirId, HirImport, HirImportItem, HirItem, HirItemKind, HirModule};
use radix_lexer::{Interner, KeywordPack, Span, TokenKind};
use radix_syntax::{ImportClause, ImportKind, StmtKind, Visibility};
use radix_types::{TypeTable, USER_DEF_ID_BASE};

struct EnSurface;

impl KeywordPack for EnSurface {
    fn pack_id(&self) -> &str {
        "en"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "import" => Some("importa"),
            "from" => Some("ex"),
            "public" => Some("publica"),
            "let" => Some("sit"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

impl KeywordSurface for EnSurface {
    fn keyword(&self, kind: TokenKind) -> &str {
        match kind {
            TokenKind::Importa => "import",
            TokenKind::Ex => "from",
            TokenKind::Publica => "public",
            TokenKind::Sit => "let",
            other => panic!("unexpected keyword: {other:?}"),
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        panic!("unexpected type binding: {kind:?}")
    }
}

fn import_item(
    id: u32,
    path: radix_lexer::Symbol,
    name: radix_lexer::Symbol,
    visibility: Visibility,
) -> HirItem {
    let def_id = DefId(USER_DEF_ID_BASE + id);
    HirItem {
        id: HirId(id),
        def_id,
        annotations: Vec::new(),
        kind: HirItemKind::Import(HirImport {
            path,
            visibility,
            items: vec![HirImportItem {
                def_id,
                name,
                alias: None,
            }],
            selective: false,
            target: None,
        }),
        span: Span::default(),
    }
}

#[test]
fn public_import_round_trip_preserves_binding_and_private_elision() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let path = interner.intern("norma:text");
    let name = interner.intern("text");
    let hir = HirModule {
        items: vec![
            import_item(1, path, name, Visibility::Publica),
            import_item(2, path, name, Visibility::Privata),
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = FaberCodegen::new(&types, &interner);
    let output = codegen
        .generate(&hir, &empty_presentation(), &EnSurface)
        .expect("imports emit");

    assert!(
        output
            .code
            .contains("import from \"norma:text\" public let text"),
        "the public binding is part of the re-export form: {}",
        output.code
    );
    assert!(
        output.code.contains("import from \"norma:text\"\n"),
        "the private path-derived binding keeps canonical elision: {}",
        output.code
    );

    let parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&output.code, &EnSurface));
    assert!(
        parsed.success(),
        "emitted imports reparse: {:?}",
        parsed.errors
    );
    let program = parsed.program.expect("parsed import module");
    let [public_stmt, private_stmt] = program.statements.as_slice() else {
        panic!(
            "expected both import declarations in output: {}",
            output.code
        );
    };
    let StmtKind::Import(public_import) = &public_stmt.kind else {
        panic!("expected public import: {}", output.code);
    };
    assert_eq!(public_import.visibility, Visibility::Publica);
    assert_eq!(public_import.clause, ImportClause::Sit);
    let ImportKind::Named {
        name,
        inferred: false,
        ..
    } = &public_import.kind
    else {
        panic!("the public import name must be explicit");
    };
    assert_eq!(parsed.interner.resolve(name.name), "text");

    let StmtKind::Import(private_import) = &private_stmt.kind else {
        panic!("expected private import: {}", output.code);
    };
    assert_eq!(private_import.clause, ImportClause::Omitted);
    let ImportKind::Named {
        name,
        inferred: true,
        ..
    } = &private_import.kind
    else {
        panic!("the private path-derived name must remain inferred");
    };
    assert_eq!(parsed.interner.resolve(name.name), "text");
}

#[test]
fn target_native_import_re_emits_the_target_word_before_the_path() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let target = interner.intern("go");
    let path = interner.intern("math");
    let name = interner.intern("m");
    let def_id = DefId(USER_DEF_ID_BASE + 1);
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id,
            annotations: Vec::new(),
            kind: HirItemKind::Import(HirImport {
                path,
                visibility: Visibility::Privata,
                items: vec![HirImportItem {
                    def_id,
                    name,
                    alias: None,
                }],
                selective: false,
                target: Some(target),
            }),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = FaberCodegen::new(&types, &interner);
    let output = codegen
        .generate(&hir, &empty_presentation(), &EnSurface)
        .expect("target-native import emits");

    // Grammar `importa_sugar` arm 2: the target word sits after `importa`, before the
    // path, and replaces `ex`.
    assert!(
        output.code.contains("import go \"math\" let m\n"),
        "the target word precedes the path and no `from` remains: {}",
        output.code
    );

    let parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&output.code, &EnSurface));
    assert!(
        parsed.success(),
        "emitted target-native import reparse: {:?}",
        parsed.errors
    );
    let program = parsed.program.expect("parsed target-native import module");
    let [stmt] = program.statements.as_slice() else {
        panic!("expected one import declaration in output: {}", output.code);
    };
    let StmtKind::Import(import) = &stmt.kind else {
        panic!("expected an import declaration: {}", output.code);
    };
    let ImportKind::Named { name, .. } = &import.kind else {
        panic!("expected a named import: {}", output.code);
    };
    assert_eq!(parsed.interner.resolve(name.name), "m");
}
