use super::{
    LocalePack, LocalePackIssue, TypeBindingKind, validate_locale_pack, workspace_locale_pack_path,
};
use radix_lexer::{TokenKind, lex_with_locale_pack};

#[test]
fn norma_type_identities_match_reader_packs() {
    for locale in [
        "ar", "de", "en", "es", "fr", "he", "hi", "la", "pt-BR", "ru", "th-TH", "vi", "zh-Hans",
        "zh-Hant",
    ] {
        let reader_path = workspace_locale_pack_path(locale);
        let root = reader_path
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let fragment_path = root
            .join("native/norma/locale")
            .join(locale)
            .join("pack.toml");
        let reader = LocalePack::from_toml_path(reader_path).unwrap();
        let fragment = LocalePack::from_library_members_path(fragment_path).unwrap();
        for key in ["ratio", "complexus", "rationalis"] {
            assert_eq!(
                fragment.types.get(key).map(|entry| &entry.canonical),
                reader.types.get(key).map(|entry| &entry.canonical),
                "{locale}: {key}"
            );
            assert!(fragment.types.contains_key(key), "{locale}: {key}");
        }
    }
}

#[test]
fn rational_pack_roundtrip_and_lexer_all_locales() {
    for (locale, surface) in [
        ("ar", "نسبي"),
        ("de", "rational"),
        ("en", "rational"),
        ("es", "racional"),
        ("fr", "rationnel"),
        ("he", "רציונלי"),
        ("hi", "परिमेय"),
        ("la", "rationalis"),
        ("pt-BR", "racional"),
        ("ru", "рациональное"),
        ("th-TH", "ตรรกยะ"),
        ("vi", "hữu_tỉ"),
        ("zh-Hans", "有理数"),
        ("zh-Hant", "有理數"),
    ] {
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).unwrap();
        assert!(validate_locale_pack(&pack).is_empty(), "{locale}");
        assert_eq!(
            pack.type_surface(TypeBindingKind::Rational),
            surface,
            "{locale}"
        );
        assert_eq!(pack.type_latin_key(surface), Some("rationalis"), "{locale}");
        let record = pack.type_surface(TypeBindingKind::Ratio);
        assert_eq!(pack.type_latin_key(record), Some("ratio"), "{locale}");
        let longer = format!("{surface}_value");
        let lexed = lex_with_locale_pack(&format!("{surface} {longer} {record}"), &pack);
        assert!(lexed.errors.is_empty(), "{locale}: {:?}", lexed.errors);
        assert_eq!(
            lexed
                .reader_type_latin_keys
                .get(surface)
                .map(String::as_str),
            Some("rationalis"),
            "{locale}"
        );
        assert_eq!(
            lexed.reader_type_latin_keys.get(record).map(String::as_str),
            Some("ratio"),
            "{locale}"
        );
        assert!(
            !lexed.reader_type_latin_keys.contains_key(&longer),
            "{locale}"
        );
        assert_eq!(
            lexed
                .reader_type_surfaces
                .get("rationalis")
                .map(String::as_str),
            Some(surface),
            "{locale}"
        );
        assert!(
            lexed
                .tokens
                .iter()
                .filter(|t| matches!(t.kind, TokenKind::Ident(_)))
                .count()
                >= 3,
            "{locale}"
        );
        let function = pack.keyword_surface(TokenKind::Functio).unwrap();
        let unused_source = format!("{function} check() {{ }}");
        let mut unused = radix_parser::parse(lex_with_locale_pack(&unused_source, &pack));
        let mut unused_config = crate::PassConfig::base();
        unused_config.locale_pack = Some(pack.clone());
        let unused_result = crate::analyze(
            unused.program.as_ref().unwrap(),
            &unused_config,
            &mut unused.interner,
        );
        assert!(
            !(0..unused_result.types.type_count()).any(|index| {
                matches!(
                    unused_result.types.get(radix_types::TypeId(index as u32)),
                    radix_types::Type::Rational
                )
            }),
            "unused rational registered in {locale}"
        );
        let source = format!("{function} check({surface} value) {{ }}");
        let mut parsed = radix_parser::parse(lex_with_locale_pack(&source, &pack));
        assert!(parsed.success(), "{locale}: {:?}", parsed.errors);
        let radix_syntax::StmtKind::Func(func) =
            &parsed.program.as_ref().unwrap().statements[0].kind
        else {
            panic!("{locale}")
        };
        let radix_syntax::TypeExprKind::Named(name, _) = &func.params[0].ty.kind else {
            panic!("{locale}")
        };
        assert_eq!(parsed.interner.resolve(name.name), surface, "{locale}");
        assert_eq!(
            func.params[0].ty.builtin_head,
            Some(radix_syntax::SyntaxBuiltinTypeHead::Rational),
            "{locale}"
        );
        let mut config = crate::PassConfig::base();
        config.locale_pack = Some(pack.clone());
        let result = crate::analyze(
            parsed.program.as_ref().unwrap(),
            &config,
            &mut parsed.interner,
        );
        let name = parsed.interner.lookup("rationalis").unwrap();
        let def = result
            .resolver
            .lookup_type(name)
            .expect("rational type binding");
        assert!(result.resolver.get_symbol(def).unwrap().ty.is_none());
        let ty = result
            .hir
            .as_ref()
            .unwrap()
            .items
            .iter()
            .find_map(|item| {
                if let radix_hir::HirItemKind::Function(function) = &item.kind {
                    Some(function.params[0].ty)
                } else {
                    None
                }
            })
            .expect("rational function parameter");
        assert!(
            matches!(result.types.get(ty), radix_types::Type::Rational),
            "{locale}"
        );
        assert!(
            !result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownType)),
            "{locale}: {:?}",
            result.diagnostics
        );
        let mut collision = pack.clone();
        collision.types.get_mut("rationalis").unwrap().canonical = record.to_owned();
        assert!(
            validate_locale_pack(&collision).contains(&LocalePackIssue::DuplicateSpelling {
                spelling: record.to_owned()
            }),
            "{locale}"
        );
    }
}

#[test]
fn unused_rational_bindings_do_not_materialize() {
    rational_pack_roundtrip_and_lexer_all_locales();
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let mut parsed = radix_parser::parse(lex_with_locale_pack(
        "type Fraction = rational\nfn use_fraction(Fraction x) → Fraction { return x }",
        &pack,
    ));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = crate::PassConfig::base();
    config.locale_pack = Some(pack);
    let result = crate::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(result.success(), "{:?}", result.diagnostics);
    let def = result
        .resolver
        .lookup_type(parsed.interner.lookup("rational").unwrap())
        .unwrap();
    assert!(matches!(
        result
            .types
            .get(result.resolver.get_symbol(def).unwrap().ty.unwrap()),
        radix_types::Type::Rational
    ));
    for (locale, source) in [
        ("en", "fn ordinary(signed value) → signed { return value }"),
        (
            "la",
            "functio simplex(signatus valor) → signatus { redde valor }",
        ),
        (
            "la",
            "functio simplex(ratio<n: signatus> valor) → vacuum { }",
        ),
    ] {
        let mut pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).unwrap();
        pack.deprecated.types.insert(
            "oldrational".into(),
            super::DeprecatedSpelling {
                alias: "oldrational".into(),
                key: "rationalis".into(),
                retired: None,
            },
        );
        let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &pack));
        assert!(parsed.success(), "{locale}: {:?}", parsed.errors);
        let mut config = crate::PassConfig::base();
        config.locale_pack = Some(pack);
        let result = crate::analyze(
            parsed.program.as_ref().unwrap(),
            &config,
            &mut parsed.interner,
        );
        assert!(result.success(), "{locale}: {:?}", result.diagnostics);
        assert!(
            !(0..result.types.type_count()).any(|i| matches!(
                result.types.get(radix_types::TypeId(i as u32)),
                radix_types::Type::Rational
            )),
            "{locale}: {:?}",
            result.diagnostics
        );
    }
}
