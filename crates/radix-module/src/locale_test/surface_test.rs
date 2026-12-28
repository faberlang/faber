use super::*;

#[test]
fn deprecated_locale_spellings_emit_soft_info_before_retired_hard_error_at_retired_and_machine_applicable_fixes() {
    use crate::Target;
    use crate::diagnostics::{Edition, FixApplicability, Severity, apply_edits};
    use crate::driver::{Config, DiagnosticPolicy, ModuleCompileRequest, Session, compile};

    // Extend the live English pack with deprecated keyword (ASCII + non-ASCII),
    // type, and intrinsic aliases targeting `hyginus` retirement and warn-only.
    let mut en_source = include_str!("../../../../locale/en/pack.toml").to_owned();
    en_source.push_str(
        r#"

[deprecated.hyginus.keywords]
"旧词" = "itera"
yes_old = "verum"
or_else = "vel"

[deprecated.keywords]
each_kw = "itera"

[deprecated.hyginus.types]
str_old = "textus"

[deprecated.hyginus.intrinsics]
has_old = "continet"
"#,
    );
    let pack = LocalePack::from_toml_str(&en_source).expect("parse extended en schema v2 pack");

    let source = r#"@ public
fn check(list<str_old> xs, str_old needle, bool ∪ none fallback) → bool {
    mut bool found ← fallback or_else false
    旧词 from xs let x {
        if xs.has_old(x) {
            found ← yes_old
        }
    }
    each_kw from xs let y {
        if y ≡ needle {
            found ← true
        }
    }
    return found
}
"#;

    let run = |cfg: Config, name: &str, src: &str| {
        compile(
            &Session::new(cfg.with_target(Target::HirRust)),
            name,
            src,
            ModuleCompileRequest::default(),
        )
    };

    // 1. Before `retired` (`Edition::Balbus`): soft `Info` advisories, compilation succeeds,
    //    `--deny-warnings` still succeeds, `--deny-deprecated` promotes them to `Error`.
    let balbus_cfg = Config::default()
        .with_locale_pack(pack.clone())
        .with_explicit_edition(Edition::Balbus);
    let balbus_res = run(balbus_cfg.clone(), "dep.fab", source);
    assert!(
        balbus_res.success(),
        "expected Balbus soft deprecations to succeed: {:?}",
        balbus_res.diagnostics
    );

    let dep_diags: Vec<_> = balbus_res
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id() == Some(DiagnosticId::LocaleSpellingDeprecated))
        .collect();
    // 2x `str_old` + 1x `or_else` + 1x `旧词` + 1x `has_old` + 1x `yes_old` + 1x `each_kw` = 7
    assert_eq!(dep_diags.len(), 7, "expected 7 deprecated-spelling diagnostics: {dep_diags:?}");
    for diag in &dep_diags {
        assert_eq!(diag.severity, Severity::Info);
        assert_eq!(diag.code, Some(DiagnosticId::LocaleSpellingDeprecated.code()));
        assert_eq!(diag.fixes.len(), 1);
        assert_eq!(diag.fixes[0].applicability, FixApplicability::MachineApplicable);
    }

    // `--deny-warnings` does NOT fail on soft `Info` spelling deprecations.
    let deny_warn_res = run(
        balbus_cfg
            .clone()
            .with_diagnostic_policy(DiagnosticPolicy::deny_warnings()),
        "dep.fab",
        source,
    );
    assert!(
        deny_warn_res.success(),
        "--deny-warnings must not fail on soft deprecations: {:?}",
        deny_warn_res.diagnostics
    );

    // `--deny-deprecated` promotes them to `Error`.
    let deny_dep_res = run(
        balbus_cfg
            .clone()
            .with_diagnostic_policy(DiagnosticPolicy::deny_deprecated()),
        "dep.fab",
        source,
    );
    assert!(!deny_dep_res.success(), "--deny-deprecated must fail on deprecated spellings");
    assert!(
        deny_dep_res
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id() == Some(DiagnosticId::LocaleSpellingDeprecated))
            .all(|d| d.severity == Severity::Error)
    );

    // Applying all MachineApplicable TextEdits produces clean source that compiles with zero LOCALE005!
    let edits: Vec<_> = dep_diags
        .iter()
        .flat_map(|d| d.fixes.iter().flat_map(|f| f.edits.iter().cloned()))
        .collect();
    let rewritten = apply_edits(source, &edits).expect("apply deprecated spelling edits");
    assert!(rewritten.contains("list<string> xs"));
    assert!(rewritten.contains("string needle"));
    assert!(rewritten.contains("fallback coalesce false"));
    assert!(rewritten.contains("for from xs let x"));
    assert!(rewritten.contains("found ← true"));
    assert!(rewritten.contains("for from xs let y"));
    assert!(rewritten.contains("xs.contains(x)"));

    let clean_res = run(
        Config::default()
            .with_locale_pack(pack.clone())
            .with_explicit_edition(Edition::Hyginus),
        "dep.fab",
        &rewritten,
    );
    assert!(
        clean_res.success(),
        "rewritten source must compile cleanly in Hyginus: {:?}",
        clean_res.diagnostics
    );
    assert!(
        clean_res
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id() != Some(DiagnosticId::LocaleSpellingDeprecated)),
        "no deprecated spelling diagnostics should remain after applying edits: {:?}",
        clean_res.diagnostics
    );

    // 2. At `retired` (`Edition::Hyginus`): `retired = "hyginus"` entries become unsuppressible
    //    `Severity::Error` (even under `--allow deprecated`), while warn-only `each_kw` stays `Info`.
    let hyginus_cfg = Config::default()
        .with_locale_pack(pack.clone())
        .with_explicit_edition(Edition::Hyginus)
        .with_diagnostic_policy(DiagnosticPolicy::default().with_allow("deprecated"));
    let hyginus_res = run(hyginus_cfg, "dep.fab", source);
    assert!(
        !hyginus_res.success(),
        "retired spellings must fail in Hyginus even under --allow deprecated"
    );

    let hyginus_errors: Vec<_> = hyginus_res
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id() == Some(DiagnosticId::LocaleSpellingDeprecated) && d.severity == Severity::Error)
        .collect();
    // 2x `str_old` + 1x `or_else` + 1x `旧词` + 1x `has_old` + 1x `yes_old` = 6 retired errors
    // (`each_kw` is warn-only & allowed).
    assert_eq!(
        hyginus_errors.len(),
        6,
        "expected 6 unsuppressible retired errors: {hyginus_errors:?}"
    );
    for err in &hyginus_errors {
        assert_eq!(err.fixes.len(), 1);
        assert_eq!(err.fixes[0].applicability, FixApplicability::MachineApplicable);
    }

    // 3. Ordinary local variable sharing a deprecated keyword name does NOT trigger false positives.
    let var_source = "@ public\nfn ok() → signed {\n    let signed each_kw ← 42\n    return each_kw\n}\n";
    let var_res = run(balbus_cfg, "var.fab", var_source);
    assert!(
        var_res.success(),
        "ordinary variable named after deprecated keyword must compile: {:?}",
        var_res.diagnostics
    );
    assert!(
        var_res
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id() != Some(DiagnosticId::LocaleSpellingDeprecated)),
        "ordinary variable must not emit deprecated-keyword diagnostic: {:?}",
        var_res.diagnostics
    );
}

#[test]
fn annotation_foreign_functio_surfaces_match_installed_packs() {
    use radix_lexer::{FOREIGN_ANNOTATION_FUNCTIO_SURFACES, KeywordId, lookup_foreign_annotation_surface};
    let actual: BTreeSet<_> = crate::locale::installed_locale_registry()
        .all_ids()
        .into_iter()
        .filter(|locale| *locale != "la")
        .map(|locale| owned_pack(locale).keywords["functio"].canonical.clone())
        .collect();
    let expected: BTreeSet<_> = FOREIGN_ANNOTATION_FUNCTIO_SURFACES
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    assert_eq!(actual, expected);
    for surface in actual {
        assert_eq!(lookup_foreign_annotation_surface(&surface), Some(KeywordId::Functio));
    }
    assert_eq!(lookup_foreign_annotation_surface("functio"), None);
    assert_eq!(lookup_foreign_annotation_surface("field"), None);
}

#[test]
fn annotation_foreign_field_surfaces_match_installed_packs() {
    use radix_lexer::{FOREIGN_ANNOTATION_FIELD_SURFACES, lookup_foreign_annotation_field_surface};
    use radix_syntax::AnnotationFieldKey;

    let mut actual = BTreeSet::new();
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        for key in AnnotationFieldKey::ALL {
            if let Some(id) = key.keyword_id()
                && let Some(row) = pack.keywords.get(id.canonical_key())
                && row.canonical != id.canonical_key()
            {
                actual.insert((row.canonical.clone(), id.canonical_key()));
            }
        }
    }
    let expected: BTreeSet<_> = FOREIGN_ANNOTATION_FIELD_SURFACES
        .iter()
        .map(|&(surface, id)| (surface.to_owned(), id.canonical_key()))
        .collect();
    assert_eq!(actual, expected);
    for (surface, id) in actual {
        assert_eq!(
            lookup_foreign_annotation_field_surface(&surface).map(|id| id.canonical_key()),
            Some(id)
        );
    }
}

#[test]
fn annotation_foreign_family_and_value_surfaces_match_installed_packs() {
    use radix_lexer::{
        FOREIGN_ANNOTATION_FAMILY_SURFACES, FOREIGN_ANNOTATION_VALUE_SURFACES, KeywordId,
        lookup_foreign_annotation_family_surface, lookup_foreign_annotation_value_surface,
    };
    use radix_syntax::AnnotationFamily;
    let mut families: Vec<_> = AnnotationFamily::ALL
        .iter()
        .map(|f| {
            f.keyword_id()
                .expect("every annotation family has an identity")
        })
        .collect();
    families.extend([KeywordId::Obsoletum, KeywordId::Responsum]);
    let values = [
        KeywordId::Verum,
        KeywordId::Falsum,
        KeywordId::Nulla,
        KeywordId::Brevis,
        KeywordId::Longum,
        KeywordId::Descriptio,
        KeywordId::Ubique,
        KeywordId::Vel,
        KeywordId::Ceteri,
        KeywordId::Laxus,
        KeywordId::Intutus,
        KeywordId::Obsoletum,
        KeywordId::Permitte,
        KeywordId::Mone,
        KeywordId::Nega,
        KeywordId::Lane,
        KeywordId::Typus,
        KeywordId::Air,
        KeywordId::Mir,
        KeywordId::HirDirect,
        KeywordId::Backward,
        KeywordId::Contract,
        KeywordId::Ordering,
        KeywordId::Closing,
        KeywordId::Sinking,
        KeywordId::VertexLayout,
        KeywordId::Varying,
        KeywordId::FragmentOutput,
        KeywordId::Pipeline,
        KeywordId::ResourceBinding,
        KeywordId::BoundResourceBinding,
    ];
    for (ids, table) in [
        (families.into_iter().collect::<Vec<_>>(), FOREIGN_ANNOTATION_FAMILY_SURFACES),
        (values.to_vec(), FOREIGN_ANNOTATION_VALUE_SURFACES),
    ] {
        let mut actual = BTreeSet::new();
        for locale in crate::locale::installed_locale_registry().all_ids() {
            let pack = owned_pack(locale);
            for id in &ids {
                if locale == "la" && *id == KeywordId::Responsum {
                    assert_eq!(pack.keywords[KeywordId::Responsum.canonical_key()].canonical, "responsum");
                    continue;
                }
                let row = pack
                    .keywords
                    .get(id.canonical_key())
                    .unwrap_or_else(|| panic!("{locale} lacks {}", id.canonical_key()));
                if row.canonical != id.canonical_key() {
                    actual.insert((row.canonical.clone(), id.canonical_key()));
                }
            }
        }
        let expected: BTreeSet<_> = table
            .iter()
            .map(|(surface, id)| ((*surface).to_owned(), id.canonical_key()))
            .collect();
        assert_eq!(actual, expected);
        for (surface, key) in actual {
            let lookup = if ids.contains(&KeywordId::Verum) {
                lookup_foreign_annotation_value_surface(&surface)
            } else {
                lookup_foreign_annotation_family_surface(&surface)
            };
            assert_eq!(lookup.map(|id| id.canonical_key()), Some(key));
        }
    }
}

#[test]
fn foreign_keyword_type_and_import_field_surfaces_match_installed_packs() {
    use radix_lexer::{
        FOREIGN_IMPORT_FIELD_SURFACES, FOREIGN_KEYWORD_SURFACES, FOREIGN_TYPE_SURFACES, KeywordId,
        lookup_foreign_import_field_surfaces, lookup_foreign_keyword_surfaces, lookup_foreign_type_surfaces,
    };

    let import_keys: BTreeSet<&str> = [
        KeywordId::Ex,
        KeywordId::Visibilitas,
        KeywordId::Nomen,
        KeywordId::Ut,
        KeywordId::Omnia,
    ]
    .into_iter()
    .map(KeywordId::canonical_key)
    .collect();

    let mut actual_keywords = BTreeSet::new();
    let mut actual_types = BTreeSet::new();
    let mut actual_import_fields = BTreeSet::new();

    for locale in crate::locale::installed_locale_registry().all_ids() {
        if locale == "la" {
            continue;
        }
        let pack = owned_pack(locale);
        for (latin_key, row) in &pack.keywords {
            if row.canonical != *latin_key {
                actual_keywords.insert((row.canonical.clone(), latin_key.clone()));
                if import_keys.contains(latin_key.as_str()) {
                    actual_import_fields.insert((row.canonical.clone(), latin_key.clone()));
                }
            }
        }
        for (latin_key, row) in &pack.types {
            if row.canonical != *latin_key {
                actual_types.insert((row.canonical.clone(), latin_key.clone()));
            }
        }
    }

    let expected_keywords: BTreeSet<_> = FOREIGN_KEYWORD_SURFACES
        .iter()
        .map(|&(surface, id)| (surface.to_owned(), id.canonical_key().to_owned()))
        .collect();
    assert_eq!(actual_keywords, expected_keywords);
    for (surface, latin_key) in &actual_keywords {
        let found: Vec<_> = lookup_foreign_keyword_surfaces(surface)
            .map(KeywordId::canonical_key)
            .collect();
        assert!(
            found.contains(&latin_key.as_str()),
            "lookup_foreign_keyword_surfaces({surface:?}) missing {latin_key:?}: {found:?}"
        );
    }

    let expected_types: BTreeSet<_> = FOREIGN_TYPE_SURFACES
        .iter()
        .map(|&(surface, key)| (surface.to_owned(), key.to_owned()))
        .collect();
    assert_eq!(actual_types, expected_types);
    for (surface, latin_key) in &actual_types {
        let found: Vec<_> = lookup_foreign_type_surfaces(surface).collect();
        assert!(
            found.contains(&latin_key.as_str()),
            "lookup_foreign_type_surfaces({surface:?}) missing {latin_key:?}: {found:?}"
        );
    }

    let expected_import_fields: BTreeSet<_> = FOREIGN_IMPORT_FIELD_SURFACES
        .iter()
        .map(|&(surface, id)| (surface.to_owned(), id.canonical_key().to_owned()))
        .collect();
    assert_eq!(actual_import_fields, expected_import_fields);
    for (surface, latin_key) in &actual_import_fields {
        let found: Vec<_> = lookup_foreign_import_field_surfaces(surface)
            .map(KeywordId::canonical_key)
            .collect();
        assert!(
            found.contains(&latin_key.as_str()),
            "lookup_foreign_import_field_surfaces({surface:?}) missing {latin_key:?}: {found:?}"
        );
    }
}

#[test]
fn locale_pack_completeness_unknown_hint_help_renders_local_policy_words() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        let diagnostic = Diagnostic::from_id_bridged(DiagnosticId::ConversionViaUnknownHint)
            .with_args(vec![DiagnosticArg::new("hint", "UnknownPolicy")]);
        let rendered = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
        let help = rendered.help.as_deref().unwrap();
        for key in [
            "le",
            "be",
            "hex",
            "bin",
            "oct",
            "code",
            "floor",
            "ceil",
            "trunc",
            "half_even",
        ] {
            let surface = pack.keywords[key].canonical.as_str();
            assert!(
                help.contains(surface),
                "{locale}: `{key}` surface `{surface}` missing from {help:?}"
            );
        }
        assert!(help.contains(pack.keywords["via"].canonical.as_str()), "{locale}: {help:?}");
    }
}

#[test]
fn locale_pack_completeness_rounding_help_renders_local_policy_words() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        let diagnostic = Diagnostic::from_id_bridged(DiagnosticId::FloatToIntegerRequiresRounding);
        let rendered = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
        let help = rendered.help.as_deref().unwrap();
        for key in ["via", "floor", "ceil", "trunc", "half_even"] {
            let surface = pack.keywords[key].canonical.as_str();
            assert!(
                help.contains(surface),
                "{locale}: `{key}` surface `{surface}` missing from {help:?}"
            );
        }
    }
}

#[test]
fn annotation_purity_and_payload_reader_seals_reach_compiler() {
    for (locale, family, payload, valid) in [
        (
            "en",
            "@ purus\nfn probe() {}",
            "@ cli { name = falsum }\nfn probe() {}",
            "@ pure\nfn probe() {}",
        ),
        (
            "la",
            "@ pure\nfunctio probe() {}",
            "@ cli { nomen = false }\nfunctio probe() {}",
            "@ purus\nfunctio probe() {}",
        ),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(installed_pack(locale)));
        for (source, expected) in [
            (family, DiagnosticId::WrongLocaleAnnotation),
            (payload, DiagnosticId::WrongLocaleKeyword),
        ] {
            let result = compiler.compile_str("seal.fab", source);
            assert!(
                result
                    .diagnostics
                    .iter()
                    .any(|d| d.diagnostic_id == Some(expected)),
                "{locale}: {:?}",
                result.diagnostics
            );
        }
        let result = compiler.compile_str("seal.fab", valid);
        assert!(result.success(), "{locale}: {:?}", result.diagnostics);
    }
}

#[test]
fn annotation_shared_family_rows_dispatch_in_every_installed_pack() {
    use crate::syntax::{AnnotationFamily, AnnotationKind};
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        let function = &pack.keywords["functio"].canonical;
        for (key, family) in [
            ("alias", AnnotationFamily::Alias),
            ("contract", AnnotationFamily::Contract),
            ("shader_contract", AnnotationFamily::ShaderContract),
            ("meta", AnnotationFamily::Meta),
        ] {
            let source = format!("@ {} {{}}\n{function} probe() {{}}\n", pack.keywords[key].canonical);
            let result = parse(lex_with_locale_pack(&source, &pack));
            assert!(result.success(), "{locale}: {:?}", result.errors);
            let annotation = &result.program.as_ref().unwrap().statements[0].annotations[0];
            assert!(
                matches!(&annotation.kind, AnnotationKind::Braced(record) if record.family == Some(family)),
                "{locale}: {key}"
            );
        }
    }
}

#[test]
fn annotation_target_and_deprecation_sugar_seals_use_installed_packs() {
    for (locale, function, cases) in [
        (
            "en",
            "fn",
            [
                ("@ unstable verum \"later\"", "verum", "true", "@ unstable rs \"later\""),
                ("@ unstable \"later\" verum", "verum", "true", "@ unstable \"later\" rs"),
                ("@ unstable rs verum", "verum", "true", "@ unstable rs \"later\""),
                ("@ unstable { target = nulla }", "nulla", "null", "@ unstable { target = rs }"),
                ("@ rename verum \"name\"", "verum", "true", "@ rename rs \"name\""),
                (
                    "@ rename { target = falsum, methodus = \"name\" }",
                    "falsum",
                    "false",
                    "@ rename { target = rs, methodus = \"name\" }",
                ),
                ("@ faber deprecated verum", "verum", "true", "@ faber deprecated \"note\""),
            ],
        ),
        (
            "la",
            "functio",
            [
                ("@ nondum true \"later\"", "true", "verum", "@ nondum rs \"later\""),
                ("@ nondum \"later\" true", "true", "verum", "@ nondum \"later\" rs"),
                ("@ nondum rs false", "false", "falsum", "@ nondum rs \"later\""),
                ("@ nondum { target = null }", "null", "nulla", "@ nondum { target = rs }"),
                ("@ verte true \"name\"", "true", "verum", "@ verte rs \"name\""),
                (
                    "@ verte { target = false, methodus = \"name\" }",
                    "false",
                    "falsum",
                    "@ verte { target = rs, methodus = \"name\" }",
                ),
                ("@ faber obsoletum true", "true", "verum", "@ faber obsoletum \"note\""),
            ],
        ),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(installed_pack(locale)));
        for (wrong, authored, expected, valid) in cases {
            let source = format!("{wrong}\n{function} probe() {{}}\n");
            let result = compiler.compile_str("seal.fab", &source);
            let error = result
                .diagnostics
                .iter()
                .find(|d| d.diagnostic_id == Some(DiagnosticId::WrongLocaleKeyword))
                .unwrap_or_else(|| panic!("{source}: {:?}", result.diagnostics));
            for (key, value) in [("keyword", authored), ("expected", expected)] {
                assert!(
                    error
                        .args
                        .iter()
                        .any(|arg| arg.name == key && arg.value == value),
                    "{source}: {:?}",
                    error.args
                );
            }
            let source = format!("{valid}\n{function} probe() {{}}\n");
            let result = compiler.compile_str("seal.fab", &source);
            assert!(result.success(), "{source}: {:?}", result.diagnostics);
        }
    }
}

#[test]
fn shared_annotation_roles_reach_installed_pack_compilers() {
    for (locale, function, interface, int) in [
        ("en", "fn", "interface", "int"),
        ("la", "functio", "implendum", "numerus"),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(installed_pack(locale)));
        let source = format!(
            "@ faber contract \"ordering\"\n{interface} Orderable<T> {{ {function} compare(T other) → {int} }}\n@ shader_contract \"vertex_layout\"\n{function} vertex() {{}}\n"
        );
        let result = compiler.compile_str("roles.fab", &source);
        assert!(result.success(), "{locale}: {:?}", result.diagnostics);
        let source = if locale == "en" {
            "@ command \"greet\"\n@ alias \"g\"\nfn greet() {}\n@ json\nclass Payload { @ meta { name = \"field\" } let string value }\n"
        } else {
            "@ imperium \"greet\"\n@ alias \"g\"\nfunctio greet() {}\n@ json\ngenus Payload { @ meta { nomen = \"field\" } varia textus value }\n"
        };
        let result = compiler.compile_str("families.fab", source);
        assert!(result.success(), "{locale}: {:?}", result.diagnostics);
    }
}

#[test]
fn shared_annotation_roles_and_backward_corpus_sources_compile_on_mir_clif() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/annotation-locale-seal");
    for locale in ["en", "la"] {
        let compiler = crate::Compiler::new(
            crate::Config::default()
                .with_target(Target::MirClif)
                .with_locale_pack(installed_pack(locale)),
        );
        for case in ["accepts-shared-contract-roles", "accepts-shared-backward"] {
            let path = root.join(format!("{locale}-{case}/main.fab"));
            let contents = std::fs::read_to_string(&path).unwrap();
            let source = contents.split_once("+++ faber\n").unwrap().1;
            let result = compiler.compile_str("annotations.fab", source);
            assert!(result.success(), "{}: {:?}", path.display(), result.diagnostics);
        }
    }
}

#[test]
fn annotation_operand_rest_reader_seals_use_installed_packs() {
    for (locale, family, active, foreign, ty, entry, name) in [
        ("en", "operand", "rest", "ceteri", "list<string>", "main args args {}", "name"),
        (
            "la",
            "operandus",
            "ceteri",
            "rest",
            "lista<textus>",
            "incipit argumenta args {}",
            "nomen",
        ),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(installed_pack(locale)));
        for (word, expected) in [(active, None), (foreign, Some(active))] {
            let source = format!("@ cli {{ {name} = \"demo\" }}\n@ {family} {word} {ty} names\n{entry}\n");
            let result = compiler.compile_str("operand.fab", &source);
            if let Some(expected) = expected {
                let error = result
                    .diagnostics
                    .iter()
                    .find(|d| d.diagnostic_id == Some(DiagnosticId::WrongLocaleKeyword))
                    .unwrap_or_else(|| panic!("{source}: {:?}", result.diagnostics));
                for (key, value) in [("keyword", word), ("expected", expected)] {
                    assert!(
                        error
                            .args
                            .iter()
                            .any(|arg| arg.name == key && arg.value == value)
                    );
                }
            } else {
                assert!(result.success(), "{source}: {:?}", result.diagnostics);
            }
        }
    }
}

#[test]
fn annotation_cli_modifier_reader_seals_use_installed_packs() {
    for (locale, family, active, foreign, entry) in [
        ("en", "option", "short", "brevis", "main args args {}"),
        ("la", "optio", "brevis", "short", "incipit argumenta args {}"),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(installed_pack(locale)));
        for (word, expected) in [(active, None), (foreign, Some(active))] {
            let source = format!(
                "@ cli {{ {} = \"demo\" }}\n@ {family} verbose {word} \"v\"\n{entry}\n",
                if locale == "en" { "name" } else { "nomen" }
            );
            let result = compiler.compile_str("modifier.fab", &source);
            if let Some(expected) = expected {
                let error = result
                    .diagnostics
                    .iter()
                    .find(|d| d.diagnostic_id == Some(DiagnosticId::WrongLocaleKeyword))
                    .unwrap_or_else(|| panic!("{source}: {:?}", result.diagnostics));
                for (key, value) in [("keyword", word), ("expected", expected)] {
                    assert!(
                        error
                            .args
                            .iter()
                            .any(|arg| arg.name == key && arg.value == value),
                        "{source}: {:?}",
                        error.args
                    );
                }
            } else {
                assert!(result.success(), "{source}: {:?}", result.diagnostics);
            }
        }
    }
}

#[test]
fn purity_family_active_spelling_compiles_in_installed_packs() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        let pure = pack.keywords["purus"].canonical.clone();
        let function = pack.keywords["functio"].canonical.clone();
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(pack));
        for suffix in ["", " {}"] {
            let source = format!("@ {pure}{suffix}\n{function} probe() {{}}\n");
            let result = compiler.compile_str("pure.fab", &source);
            assert!(result.success(), "{locale}: {:?}", result.diagnostics);
        }
    }
}

#[test]
fn json_annotation_uses_installed_pack_family_spelling() {
    for (locale, active, foreign) in [("en", "json", "JSON"), ("zh-Hant", "JSON", "json")] {
        let pack = installed_pack(locale);
        let class = pack.keywords["genus"].canonical.clone();
        let function = pack.keywords["functio"].canonical.clone();
        let json_type = pack.types["json"].canonical.clone();
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(pack));
        let result = compiler.compile_str("json.fab", &format!("@ {active}\n{class} Probe {{}}\n"));
        assert!(result.success(), "{locale}: {:?}", result.diagnostics);
        let ordinary_type = compiler.compile_str("type.fab", &format!("{function} probe({json_type} value) {{}}\n"));
        assert!(ordinary_type.success(), "{locale}: {:?}", ordinary_type.diagnostics);
        let result = compiler.compile_str("json.fab", &format!("@ {foreign}\n{class} Probe {{}}\n"));
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::WrongLocaleAnnotation)),
            "{locale}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn kernel_annotation_tiers_seal_foreign_spellings() {
    for (locale, family, function, foreign, active) in [
        ("en", "kernel", "fn", ["laxus", "intutus"], ["relaxed", "unsafe"]),
        ("la", "nucleum", "functio", ["relaxed", "unsafe"], ["laxus", "intutus"]),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(installed_pack(locale)));
        let identifiers = compiler.compile_str("identifier.fab", &format!("{function} {}() {{}}\n", foreign[0]));
        assert!(identifiers.success(), "{locale}: {:?}", identifiers.diagnostics);
        for (wrong, right) in foreign.into_iter().zip(active) {
            let result = compiler.compile_str("tier.fab", &format!("@ {family} {wrong}\n{function} probe() {{}}\n"));
            let error = result
                .diagnostics
                .iter()
                .find(|d| d.diagnostic_id == Some(DiagnosticId::WrongLocaleKeyword))
                .unwrap_or_else(|| panic!("{locale}: {:?}", result.diagnostics));
            assert!(
                error
                    .args
                    .iter()
                    .any(|arg| arg.name == "expected" && arg.value == right)
            );
            let result = compiler.compile_str("tier.fab", &format!("@ {family} {right}\n{function} probe() {{}}\n"));
            assert!(result.success(), "{locale}: {:?}", result.diagnostics);
        }
    }
}

#[test]
fn json_annotation_active_family_spelling_compiles_in_all_packs() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        let annotation = pack.keywords["json"].canonical.clone();
        let class = pack.keywords["genus"].canonical.clone();
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(pack));
        let result = compiler.compile_str("json.fab", &format!("@ {annotation}\n{class} Probe {{}}\n"));
        assert!(result.success(), "{locale}: {:?}", result.diagnostics);
    }
}

#[test]
fn compiler_annotation_directive_words_are_locale_sealed() {
    for (locale, function, pairs) in [
        (
            "en",
            "fn",
            [
                ("obsoletum", "deprecated"),
                ("permitte", "allow"),
                ("mone", "warn"),
                ("nega", "deny"),
                ("typus", "type"),
            ],
        ),
        (
            "la",
            "functio",
            [
                ("deprecated", "obsoletum"),
                ("allow", "permitte"),
                ("warn", "mone"),
                ("deny", "nega"),
                ("type", "typus"),
            ],
        ),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(installed_pack(locale)));
        for (wrong, right) in pairs {
            for family in ["faber", "radix"] {
                let source = format!("@ {family} {wrong}\n{function} probe() {{}}\n");
                let result = compiler.compile_str("directive.fab", &source);
                let error = result
                    .diagnostics
                    .iter()
                    .find(|d| d.diagnostic_id == Some(DiagnosticId::WrongLocaleKeyword))
                    .unwrap_or_else(|| panic!("{source}: {:?}", result.diagnostics));
                assert!(
                    error
                        .args
                        .iter()
                        .any(|arg| arg.name == "expected" && arg.value == right),
                    "{source}: {:?}",
                    error.args
                );
            }
        }
        let source = format!("@ faber {}\n{function} probe() {{}}\n", pairs[0].1);
        let result = compiler.compile_str("directive.fab", &source);
        assert!(result.success(), "{source}: {:?}", result.diagnostics);
        let source = format!("@ faber {}(deprecated)\n{function} probe() {{}}\n", pairs[1].1);
        let result = compiler.compile_str("directive.fab", &source);
        assert!(result.success(), "{source}: {:?}", result.diagnostics);
    }
}

#[test]
fn spanish_lane_directives_use_installed_spelling() {
    let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(installed_pack("es")));
    for family in ["faber", "radix"] {
        let source = format!("@ {family} carril \"mir\"\nfunción probe() {{}}\n");
        let result = compiler.compile_str("lane.fab", &source);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::LaneRequiresMirBackedTarget)),
            "{source}: {:?}",
            result.diagnostics
        );
        let source = format!("@ {family} lane \"mir\"\nfunción probe() {{}}\n");
        let result = compiler.compile_str("lane.fab", &source);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::WrongLocaleKeyword)),
            "{source}: {:?}",
            result.diagnostics
        );
    }
}

/// E0181 spells the three loop heads from the pack's keyword rows, so the
/// English message names `from`/`ref`/`range` instead of the Latin registry keys
/// the parser used to carry as an `expected` argument.
#[test]
fn en_pack_for_loop_mode_names_keywords_in_english() {
    let pack = owned_pack("en");
    let diagnostic = diagnostic_with_id(DiagnosticId::ForLoopMode, Vec::new());
    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .expect("E0181 template should render")
        .expect("en pack owns E0181");

    let message = rendered.message;
    assert!(
        message.contains("`from`") && message.contains("`ref`") && message.contains("`range`"),
        "E0181 message should name the English loop heads: {message:?}"
    );
    assert!(
        !message.contains("'ex'") && !message.contains("'de'") && !message.contains("'ab'"),
        "E0181 message must not leak Latin registry keys: {message:?}"
    );
    let help = rendered.help.expect("E0181 help row");
    assert!(
        help.contains("`from`") && help.contains("`ref`") && help.contains("`range`"),
        "E0181 help should name the English loop heads: {help:?}"
    );
}

#[test]
fn ascii_operator_help_projects_negation_in_installed_packs() {
    for locale in ["en", "la", "es", "ar"] {
        let pack = installed_pack(locale);
        let diagnostic = diagnostic_with_id(
            DiagnosticId::AsciiOperatorRetired,
            vec![diagnostic_arg("operator", "!"), diagnostic_arg("glyph", "¬")],
        );
        let rendered = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
        assert!(rendered.message.contains("¬"), "{locale}: {:?}", rendered.message);
        let help = rendered.help.unwrap();
        assert!(help.contains("`¬`"), "{locale}: {help:?}");
        assert!(!help.contains("{non}"), "{locale}: {help:?}");
    }
}

#[test]
fn ascii_operator_help_uses_source_not_diagnostic_locale() {
    for (source_locale, output_locale, sources) in [
        (
            "la",
            "en",
            [
                "incipit { si !b { nulla } }",
                "incipit { sit signed x <- 5 }",
                "incipit { sit signed | none x ← 5 }",
            ],
        ),
        (
            "en",
            "la",
            [
                "main { if !b { null } }",
                "main { let signed x <- 5 }",
                "main { let signed | none x ← 5 }",
            ],
        ),
    ] {
        let reader = installed_pack(source_locale);
        let output = installed_pack(output_locale);
        for source in sources {
            let parsed = parse(lex_with_locale_pack(source, &reader));
            let error = parsed
                .errors
                .iter()
                .find(|error| error.diagnostic_id == Some(DiagnosticId::AsciiOperatorRetired))
                .unwrap_or_else(|| panic!("{source}: {:?}", parsed.errors));
            let diagnostic = Diagnostic::from_parse_error("test.fab", source, error);
            let rendered = output.render_diagnostic_text(&diagnostic).unwrap().unwrap();
            let help = rendered.help.unwrap();
            assert!(help.contains("`¬`"), "{source}: {help}");
        }
    }
}

#[test]
fn retired_sink_glyph_help_renders_replacement_in_en_and_la() {
    for locale in ["en", "la"] {
        let pack = owned_pack(locale);
        let source = "output ⇜ \"item\"";
        let parsed = parse(lex_with_locale_pack(source, &pack));
        let error = parsed
            .errors
            .iter()
            .find(|error| error.diagnostic_id == Some(DiagnosticId::SinkIntoGlyphRetired))
            .unwrap_or_else(|| panic!("{locale}: {:?}", parsed.errors));
        let diagnostic = Diagnostic::from_parse_error("sink.fab", source, error);
        let rendered = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
        let help = rendered.help.expect("migration help");
        assert!(help.contains("⇜") && help.contains("⇇"), "{locale}: {help}");
    }
}

#[test]
fn lane_values_use_pack_spelling_before_semantic_lane_selection() {
    let path = crate::locale::workspace_locale_pack_path("en");
    let source = std::fs::read_to_string(path)
        .unwrap()
        .replace("mir = \"mir\"", "mir = \"middle\"");
    let pack = LocalePack::from_toml_str(&source).unwrap();
    let compiler = crate::Compiler::new(
        crate::Config::default()
            .with_target(Target::HirRust)
            .with_locale_pack(pack),
    );
    for braced in [false, true] {
        let annotation = |word| {
            if braced {
                format!("@ faber {{ lane = \"{word}\" }}\nfn probe() {{}}\n")
            } else {
                format!("@ faber lane \"{word}\"\nfn probe() {{}}\n")
            }
        };
        let local = compiler.compile_str("lane.fab", &annotation("middle"));
        assert!(
            local
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::LaneRequiresMirBackedTarget)),
            "{:?}",
            local.diagnostics
        );
        let foreign = compiler.compile_str("lane.fab", &annotation("mir"));
        let error = foreign
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(DiagnosticId::WrongLocaleKeyword))
            .unwrap_or_else(|| panic!("{:?}", foreign.diagnostics));
        for (name, value) in [("keyword", "mir"), ("expected", "middle")] {
            assert!(
                error
                    .args
                    .iter()
                    .any(|arg| arg.name == name && arg.value == value)
            );
        }
    }
}

#[test]
fn shared_lane_values_and_identifiers_use_installed_packs() {
    for (locale, function) in [("en", "fn"), ("la", "functio")] {
        let compiler = crate::Compiler::new(
            crate::Config::default()
                .with_target(Target::HirRust)
                .with_locale_pack(installed_pack(locale)),
        );
        for lane in ["air", "mir", "hir-direct"] {
            for annotation in [
                format!("@ faber lane \"{lane}\""),
                format!("@ faber {{ lane = \"{lane}\" }}"),
            ] {
                let source = format!("{annotation}\n{function} probe() {{}}\n");
                let result = compiler.compile_str("lane.fab", &source);
                if lane == "hir-direct" {
                    assert!(result.success(), "{locale}: {:?}", result.diagnostics);
                } else {
                    assert!(
                        result
                            .diagnostics
                            .iter()
                            .any(|d| d.diagnostic_id == Some(DiagnosticId::LaneRequiresMirBackedTarget)),
                        "{locale}: {:?}",
                        result.diagnostics
                    );
                }
            }
        }
        for name in ["air", "mir"] {
            let result = compiler.compile_str("identifier.fab", &format!("{function} {name}() {{}}\n"));
            assert!(result.success(), "{locale}: {:?}", result.diagnostics);
        }
    }
}

#[test]
fn shared_lane_value_corpus_sources_compile_on_mir_clif() {
    for locale in ["en", "la"] {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/annotation-locale-seal");
        let path = root.join(format!("{locale}-accepts-shared-lane-values/main.fab"));
        let contents = std::fs::read_to_string(path).unwrap();
        let source = contents.split_once("+++ faber\n").unwrap().1;
        let compiler = crate::Compiler::new(
            crate::Config::default()
                .with_target(Target::MirClif)
                .with_locale_pack(installed_pack(locale)),
        );
        let result = compiler.compile_str("lane.fab", source);
        assert!(result.success(), "{locale}: {:?}", result.diagnostics);
    }
}

#[test]
fn shared_contract_family_corpus_sources_reach_target_gate() {
    for locale in ["en", "la"] {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/annotation-locale-seal");
        let path = root.join(format!("{locale}-contract-family-reaches-target-gate/main.fab"));
        let contents = std::fs::read_to_string(path).unwrap();
        let source = contents.split_once("+++ faber\n").unwrap().1;
        #[cfg(feature = "hir-faber")]
        {
            let compiler = crate::Compiler::new(
                crate::Config::default()
                    .with_target(Target::HirFaber)
                    .with_locale_pack(installed_pack(locale)),
            );
            let result = compiler.compile_str("contract.fab", source);
            assert!(result.success(), "{locale}: {:?}", result.diagnostics);
        }
        let compiler = crate::Compiler::new(
            crate::Config::default()
                .with_target(Target::MirClif)
                .with_locale_pack(installed_pack(locale)),
        );
        let result = compiler.compile_str("contract.fab", source);
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(DiagnosticId::ContractTargetMismatch))
            .unwrap_or_else(|| panic!("{locale}: {:?}", result.diagnostics));
        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| arg.name == "required" && arg.value == "evm")
        );
        assert_eq!(
            result.diagnostics.iter().filter(|d| d.is_error()).count(),
            1,
            "{locale}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn deprecated_api_metadata_renders_in_english() {
    let source = r#"
@ faber deprecated "1.28" "positional note"
fn positional() {}
@ faber deprecated { note = "partial note", replace = "better" }
fn partial() {}
@ faber deprecated { since = "1.29", note = "full note", replace = "best", retired = "hyginus" }
fn full() {}
@ faber deprecated
fn bare() {}
fn consumer() {
    positional()
    partial()
    full()
    bare()
}
"#;
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("English pack");
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_explicit_edition(crate::diagnostics::Edition::Balbus),
    );
    let result = compile(&session, "metadata.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "{:?}", result.diagnostics);
    let rendered: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse))
        .map(|d| pack.render_diagnostic_text(d).unwrap().unwrap())
        .collect();
    let expected = [
        (
            "use of deprecated function `positional` (since 1.28): positional note",
            "avoid using deprecated `positional`",
        ),
        (
            "use of deprecated function `partial`: partial note",
            "avoid using deprecated `partial`; use `better` instead",
        ),
        (
            "use of deprecated function `full` (since 1.29) (retired in edition hyginus): full note",
            "avoid using deprecated `full`; use `best` instead",
        ),
        ("use of deprecated function `bare`", "avoid using deprecated `bare`"),
    ];
    assert_eq!(rendered.len(), expected.len(), "{rendered:?}");
    for (message, help) in expected {
        assert!(
            rendered
                .iter()
                .any(|r| r.message == message && r.help.as_deref() == Some(help)),
            "missing {message:?}: {rendered:?}"
        );
    }
}

#[test]
fn deprecated_api_metadata_renders_in_every_installed_pack() {
    // Mirror the producer's `deprecation_*` args for the
    // all-fields and no-metadata variants; every pack must render each
    // supplied value exactly once and leak no raw template syntax when absent.
    let variants: [Vec<(&str, &str)>; 2] = [
        vec![
            ("kind", "function"),
            ("name", "old_name"),
            ("deprecation_since", "1.29"),
            ("deprecation_note", "full note"),
            ("deprecation_replacement", "best_name"),
            ("deprecation_retired", "hyginus"),
        ],
        vec![("kind", "function"), ("name", "old_name")],
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        for (index, args) in variants.iter().enumerate() {
            let diagnostic = diagnostic_with_id(
                DiagnosticId::DeprecatedApiUse,
                args.iter().map(|(n, v)| diagnostic_arg(n, *v)).collect(),
            );
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} variant {index} should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} variant {index} should have an I0009 row"));
            let help = rendered.help.as_deref().unwrap_or_default();
            for text in [rendered.message.as_str(), help] {
                assert!(!text.contains("{?"), "{locale} variant {index}: raw template in {text}");
                assert!(!text.contains("{replace}"), "{locale} variant {index}: raw token in {text}");
            }
            if index == 0 {
                for value in ["1.29", "full note", "hyginus"] {
                    assert_eq!(
                        rendered.message.matches(value).count(),
                        1,
                        "{locale}: {value:?} in {}",
                        rendered.message
                    );
                }
                assert_eq!(help.matches("best_name").count(), 1, "{locale}: replacement in {help}");
            } else {
                // Stripping optional fragments from the row gives the exact bare render,
                // including localized help, without relying on translated keywords.
                let mut bare_pack = pack.clone();
                let row = bare_pack
                    .diagnostics
                    .get_mut(DiagnosticId::DeprecatedApiUse.code())
                    .unwrap();
                for template in [&mut row.message, row.help.as_mut().unwrap()] {
                    while let Some(start) = template.find("{?") {
                        let end = start + template[start..].find('}').unwrap() + 1;
                        template.replace_range(start..end, "");
                    }
                }
                let expected = bare_pack
                    .render_diagnostic_text(&diagnostic)
                    .unwrap()
                    .unwrap();
                assert_eq!(rendered.message, expected.message, "{locale}: bare message");
                assert_eq!(rendered.help, expected.help, "{locale}: bare help");
                for value in ["1.29", "full note", "hyginus", "best_name"] {
                    assert!(
                        !rendered.message.contains(value),
                        "{locale}: fake {value:?} in {}",
                        rendered.message
                    );
                    assert!(!help.contains(value), "{locale}: fake {value:?} in {help}");
                }
            }
        }
    }
}

#[test]
fn locale_pack_completeness_associated_size_bounds_render_arguments() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        for id in [
            DiagnosticId::AssocSizeParamUnbounded,
            DiagnosticId::AssocSizeMemberUnknown,
        ] {
            let diagnostic =
                diagnostic_with_id(id, vec![diagnostic_arg("base", "BaseX"), diagnostic_arg("member", "MemberY")]);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .expect("render")
                .expect("owned row");
            assert!(rendered.message.contains("BaseX"), "{locale}.{id:?}");
            assert!(rendered.message.contains("MemberY"), "{locale}.{id:?}");
            assert!(rendered.help.is_some_and(|help| !help.is_empty()), "{locale}.{id:?}");
        }
    }
}
