use super::*;

#[test]
fn locale_pack_completeness_la_matches_generated_scaffold() {
    let scaffold = latin_locale_pack();
    let installed = installed_pack("la");

    assert!(validate_locale_pack(&installed).is_empty(), "installed la pack should validate");
    assert_pack_keys_match(
        "la",
        "keyword",
        pack_key_set(scaffold.keywords.keys()),
        pack_key_set(installed.keywords.keys()),
    );
    assert_pack_keys_match(
        "la",
        "type",
        pack_key_set(scaffold.types.keys()),
        pack_key_set(installed.types.keys()),
    );
    assert_pack_canonicals_match("la", &scaffold, &installed);
    let mut expected_diagnostics = pack_key_set(scaffold.diagnostics.keys());
    expected_diagnostics.extend(
        radix_runtime_contract::fault_codes::FAULT_CODES
            .iter()
            .map(|fault| fault.code.to_owned()),
    );
    assert_pack_keys_match(
        "la",
        "diagnostic",
        expected_diagnostics,
        pack_key_set(installed.diagnostics.keys()),
    );
}

/// Every installed pack owns the full scaffold `keyword` + `type` key sets
/// (coverage-gaps D1: `inherits`/`fallback` are not substitutes).
///
/// Compared on **owned** rows (`from_toml_str` on the raw file) — a merged-key
/// comparison would pass vacuously because `from_toml_path` folds `inherits =
/// "la"` rows into the non-`la` packs. Diagnostics stay `la`-scoped (the six
/// non-`la` packs legitimately miss LOCALE003 + PARSE060; that is
/// `reader-locale-coverage-gaps` territory, not this gate).
#[test]
fn locale_pack_completeness_all_installed_packs_own_scaffold_surface_keys() {
    let scaffold = latin_locale_pack();
    let registry = crate::locale::installed_locale_registry();
    for locale in registry.core_ids() {
        let installed = owned_pack(locale);
        assert!(
            validate_locale_pack(&installed).is_empty(),
            "installed {locale} pack should validate"
        );
        assert_pack_keys_match(
            locale,
            "keyword",
            pack_key_set(scaffold.keywords.keys()),
            pack_key_set(installed.keywords.keys()),
        );
        assert_pack_keys_match(
            locale,
            "type",
            pack_key_set(scaffold.types.keys()),
            pack_key_set(installed.types.keys()),
        );
    }
    // Translated packs defer newly added missing rows to the periodic
    // localization sweep (`locale_sweep_translated_packs_own_scaffold_surface_keys`),
    // while every owned row still validates and retired/unknown keys fail immediately.
    for locale in registry.translated_ids() {
        let installed = owned_pack(locale);
        assert!(
            validate_locale_pack(&installed).is_empty(),
            "installed {locale} pack should validate"
        );
        assert_pack_has_no_extra_keys(
            locale,
            "keyword",
            pack_key_set(scaffold.keywords.keys()),
            pack_key_set(installed.keywords.keys()),
        );
        assert_pack_has_no_extra_keys(
            locale,
            "type",
            pack_key_set(scaffold.types.keys()),
            pack_key_set(installed.types.keys()),
        );
    }
}

#[test]
#[ignore = "locale sweep gate; run with scripta/check-locale-sweep"]
fn locale_sweep_translated_packs_own_scaffold_surface_keys() {
    let scaffold = latin_locale_pack();
    for locale in crate::locale::installed_locale_registry().translated_ids() {
        let installed = owned_pack(locale);
        assert!(
            validate_locale_pack(&installed).is_empty(),
            "installed {locale} pack should validate"
        );
        assert_pack_keys_match(
            locale,
            "keyword",
            pack_key_set(scaffold.keywords.keys()),
            pack_key_set(installed.keywords.keys()),
        );
        assert_pack_keys_match(
            locale,
            "type",
            pack_key_set(scaffold.types.keys()),
            pack_key_set(installed.types.keys()),
        );
    }
}

/// The intended-omission list is a settled exception list, not a hiding place:
/// every entry names a scaffold keyword row its pack really omits, so a typo, a
/// retired keyword, or a row that later lands fails here.
#[test]
fn locale_pack_completeness_intended_omissions_are_sealed_scaffold_rows() {
    let scaffold = latin_locale_pack();
    let mut failures = Vec::new();
    for (locale, key) in sealed_keyword_row_omissions() {
        let installed = owned_pack(locale);
        if !scaffold.keywords.contains_key(key) {
            failures.push(format!("{locale}:{key} is not a scaffold keyword row"));
        } else if installed.keywords.contains_key(key) {
            failures.push(format!("{locale}:{key} is now owned by the pack: remove its baseline line"));
        }
    }
    assert!(failures.is_empty(), "locale/pack-parity-baseline.toml: {failures:?}");
}

#[test]
fn installed_batch_modifier_rows_are_contextual_in_all_six_locales() {
    for (locale, spelling) in [
        ("ar", "دفعة"),
        ("hi", "बैच"),
        ("th-TH", "เป็นชุด"),
        ("vi", "theo_lô"),
        ("zh-Hans", "批量"),
        ("zh-Hant", "批量"),
    ] {
        let pack = installed_pack(locale);
        assert_eq!(pack.keyword_latin_key(spelling), Some("gregatim"), "{locale}");
        let fac = pack.keyword_surface(TokenKind::Fac).expect("localized fac");
        let tacet = pack
            .keyword_surface(TokenKind::Tacet)
            .expect("localized tacet");
        let source = format!("{fac} {spelling} {{ {tacet} }}");
        let parsed = parse(lex_with_locale_pack(&source, &pack));
        assert!(parsed.success(), "{locale} modifier should parse: {:?}", parsed.errors);
        let program = parsed.program.as_ref().expect("fac program");
        let StmtKind::Do(fac_stmt) = &program.statements[0].kind else {
            panic!("{locale} should parse a fac statement");
        };
        assert_eq!(fac_stmt.modifier, DoModifier::Batch, "{locale}");

        let omnia = pack.contextual_keyword_surface("omnia");
        let legacy = format!("{fac} {omnia} {{ {tacet} }}");
        let parsed = parse(lex_with_locale_pack(&legacy, &pack));
        assert!(parsed.success(), "{locale} legacy omnia should parse: {:?}", parsed.errors);
        let program = parsed.program.as_ref().expect("legacy fac program");
        let StmtKind::Do(fac_stmt) = &program.statements[0].kind else {
            panic!("{locale} legacy spelling should parse a fac statement");
        };
        assert_eq!(fac_stmt.modifier, DoModifier::All, "{locale}");

        let sit = pack.keyword_surface(TokenKind::Sit).expect("localized sit");
        let numerus = pack.type_surface(TypeBindingKind::Primitive(Primitive::Int));
        let identifier = format!("{sit} {numerus} {spelling} ← 1");
        let parsed = parse(lex_with_locale_pack(&identifier, &pack));
        assert!(
            parsed.success(),
            "{locale} modifier spelling remains an identifier outside fac: {:?}",
            parsed.errors
        );
        let program = parsed.program.as_ref().expect("identifier program");
        let StmtKind::Var(var) = &program.statements[0].kind else {
            panic!("{locale} should parse an ordinary variable declaration");
        };
        assert!(matches!(var.binding, BindingPattern::Ident(_)), "{locale}");

        for (first, second) in [
            (spelling, omnia),
            (omnia, spelling),
            (spelling, spelling),
            (omnia, omnia),
        ] {
            let source = format!("{fac} {first} {second} {{ {tacet} }}");
            let parsed = parse(lex_with_locale_pack(&source, &pack));
            assert!(
                parsed
                    .errors
                    .iter()
                    .any(|error| error.diagnostic_id == Some(DiagnosticId::DoModifierRedundant)),
                "{locale} pair/repetition should be {} (DoModifierRedundant): {source:?}: {:?}",
                DiagnosticId::DoModifierRedundant.code(),
                parsed.errors
            );
        }
    }
}

#[test]
fn sort_direction_policy_diagnostic_renders_in_en_and_la() {
    for (locale, asc, desc) in [("en", "asc", "desc"), ("la", "ascendens", "descendens")] {
        let pack = owned_pack(locale);
        assert_diagnostic_template(&pack, DiagnosticId::OrdinaPolicyInvalid);
        let diagnostic = diagnostic_with_id(DiagnosticId::OrdinaPolicyInvalid, vec![]);
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("render")
            .expect("row");
        for text in [rendered.message.as_str(), rendered.help.as_deref().expect("help")] {
            assert!(text.contains(asc) && text.contains(desc), "{locale}: {text}");
        }
    }
}

#[test]
fn readonly_callable_diagnostic_rows_render_in_en_and_la() {
    for locale in ["en", "la"] {
        let pack = owned_pack(locale);
        for id in [
            DiagnosticId::ReadonlyMutParamForbidden,
            DiagnosticId::ReadonlyMutationForbidden,
        ] {
            assert_diagnostic_template(&pack, id);
            let diagnostic = diagnostic_with_id(id, vec![]);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .expect("render")
                .expect("row");
            let keyword = &pack.keywords["immutata"].canonical;
            assert!(rendered.message.contains(keyword), "{locale}.{id:?}");
            assert!(rendered.help.expect("help").contains(keyword), "{locale}.{id:?}");
        }
    }
}

/// `NominalAscriptionNotProvable` (`E0968`) is emitted with `{found}`,
/// `{expected}` and `{implet}`. A pack without its own row falls back to a
/// missing-row marker (or to `la` through `inherits`), so the row must exist
/// in every installed pack. Presence only is asserted here; the row text
/// belongs to translation review.
#[test]
fn locale_pack_completeness_nominal_ascription_row_in_every_pack() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        assert_diagnostic_template(&owned_pack(locale), DiagnosticId::NominalAscriptionNotProvable);
    }
}

#[test]
fn locale_pack_completeness_assoc_size_supply_invalid_renders_arguments() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        let diagnostic = diagnostic_with_id(
            DiagnosticId::AssocSizeSupplyInvalid,
            vec![diagnostic_arg("genus", "OwnerX"), diagnostic_arg("size", "SizeY")],
        );
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("render")
            .expect("owned row");
        assert!(rendered.message.contains("OwnerX"), "{locale}");
        assert!(rendered.message.contains("SizeY"), "{locale}");
        assert!(rendered.help.is_some_and(|help| !help.is_empty()), "{locale}");
    }
}

/// The thread-body exits are refused by their own flat diagnostic rows; every
/// pack carries a row for each.
#[test]
fn locale_pack_completeness_thread_body_exit_rows_in_every_pack() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        for id in [
            DiagnosticId::BreakInThreadBody,
            DiagnosticId::ReturnInThreadBody,
            DiagnosticId::ReturnThreadOutsideLane,
            DiagnosticId::ReturnThreadWithValue,
            DiagnosticId::ReturnThreadInNestedBody,
            DiagnosticId::ReturnThreadLoweringPending,
        ] {
            assert_diagnostic_template(&pack, id);
        }
    }
}

#[test]
fn locale_pack_completeness_sinking_contract_row_in_la() {
    assert_diagnostic_template(&owned_pack("la"), DiagnosticId::RadixContractSinkingShape);
}

#[test]
fn locale_pack_completeness_import_target_bound_row_in_la() {
    assert_diagnostic_template(&owned_pack("la"), DiagnosticId::ImportTargetBound);
}

#[test]
fn latin_pack_projects_existing_registries() {
    let pack = latin_locale_pack();

    assert_eq!(pack.metadata.id, "la");
    assert_eq!(pack.metadata.schema_version, LOCALE_PACK_SCHEMA_VERSION);
    assert_eq!(pack.keywords["functio"].canonical, "functio");
    assert_eq!(pack.keywords["si"].canonical, "si");
    assert_eq!(pack.types["textus"].canonical, "textus");
    assert_eq!(pack.types["lista"].canonical, "lista");
    assert!(
        pack.diagnostics
            .contains_key(crate::diagnostics::DiagnosticId::FunctionNameAbsent.code())
    );
    assert!(
        pack.diagnostics
            .contains_key(crate::diagnostics::DiagnosticId::TypeMismatch.code())
    );
    assert!(validate_locale_pack(&pack).is_empty());
}

#[test]
fn generated_latin_pack_templates_render_as_safe_code_fallbacks() {
    let pack = latin_locale_pack();
    let diagnostic = Diagnostic::from_id_bridged(DiagnosticId::TypeMismatch);

    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .expect("generated Latin template should render")
        .expect("known catalog code should have a template");

    assert_eq!(rendered.message, crate::diagnostics::DiagnosticId::TypeMismatch.code());
    assert_eq!(rendered.help, None);
}

#[test]
fn toml_pack_loads_surface_rows_aliases_and_llm_artifacts() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "th-TH"
fallback = ["la"]

[keywords]
functio = "ฟังก์ชัน"
si = "ถ้า"
sin = "ถ้าไม่"
secus = "มิฉะนั้น"

[keyword_aliases]
functio = ["ฟังก์ชั่น"]

[types]
textus = "ข้อความ"

[type_aliases]
textus = ["สายอักขระ"]

[diagnostics.E0326]
message = "MSG:{functio}"
help = "HELP:{textus}"

[llm]
system_prompt_snippet = "emit Thai reader-locale Faber"
exemplars = ["./exemplars/salve-munde.th-TH.fab"]
"#,
    )
    .expect("pack should validate");

    assert_eq!(pack.metadata.id, "th-TH");
    assert_eq!(pack.metadata.fallback, vec!["la"]);
    assert_eq!(pack.keywords["functio"].canonical, "ฟังก์ชัน");
    assert_eq!(pack.keywords["functio"].aliases, vec!["ฟังก์ชั่น"]);
    assert_eq!(pack.types["textus"].aliases, vec!["สายอักขระ"]);
    assert_eq!(
        pack.type_binding_kind("ข้อความ"),
        Some(TypeBindingKind::Primitive(Primitive::String))
    );
    assert_eq!(
        pack.type_binding_kind("สายอักขระ"),
        Some(TypeBindingKind::Primitive(Primitive::String))
    );
    assert_eq!(
        pack.diagnostics[DiagnosticId::FunctionNameAbsent.code()].message,
        "MSG:{functio}"
    );
    assert_eq!(pack.llm.exemplars, vec!["./exemplars/salve-munde.th-TH.fab"]);
}

#[test]
fn toml_pack_loads_scoped_library_member_rows() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "en"
fallback = ["la"]

[[library_members]]
provider = "package"
package = "demo"
module_path = ["math"]
kind = "function"
canonical = "summa"
surface = "sum"

[[library_members]]
provider = "package"
package = "demo"
module_path = ["math"]
owner = "Vector"
kind = "method"
canonical = "longitudo"
surface = "length"

[llm]
system_prompt_snippet = "emit English reader-locale Faber"
exemplars = ["./exemplars/salve-munde.en.fab"]
"#,
    )
    .expect("library-member rows should validate");

    let identity = InterfaceLibraryIdentity {
        provider: "package".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec!["math".to_owned()],
    };
    assert_eq!(
        pack.library_member_surface(&identity, None, InterfaceMemberKind::Function, "summa"),
        Some("sum")
    );
    assert_eq!(
        pack.library_member_canonical(&identity, None, InterfaceMemberKind::Function, "sum"),
        Some("summa")
    );
    assert_eq!(
        pack.library_member_surface(&identity, Some("Vector"), InterfaceMemberKind::Method, "longitudo"),
        Some("length")
    );
    assert!(pack.defines_library_identity(&identity));
    assert!(!pack.defines_library_identity(&InterfaceLibraryIdentity {
        provider: "package".to_owned(),
        package: Some("other".to_owned()),
        module_path: vec!["math".to_owned()],
    }));
}

#[test]
fn library_member_surface_collisions_are_rejected_per_owner_scope() {
    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "en"

[[library_members]]
provider = "package"
package = "demo"
module_path = ["math"]
owner = "Vector"
kind = "method"
canonical = "longitudo"
surface = "length"

[[library_members]]
provider = "package"
package = "demo"
module_path = ["math"]
owner = "Vector"
kind = "method"
canonical = "latitudo"
surface = "length"

[llm]
system_prompt_snippet = "emit English reader-locale Faber"
exemplars = ["salve-munde.en.fab"]
"#,
    )
    .expect_err("duplicate owner surface should fail validation");
    let super::super::LocalePackLoadError::Validation(issues) = err else {
        panic!("expected validation errors");
    };
    assert!(issues.iter().any(|issue| matches!(
        issue,
        LocalePackIssue::DuplicateLibraryMemberSurface { owner: Some(owner), surface, .. }
            if owner == "Vector" && surface == "length"
    )));
}

#[test]
fn toml_pack_loads_from_path_and_checks_exemplars() {
    let (_dir, path) = temp_pack_path("load");
    let exemplar_dir = path.parent().expect("temp path parent").join("exemplars");
    std::fs::create_dir_all(&exemplar_dir).expect("create exemplar dir");
    std::fs::write(exemplar_dir.join("salve-munde.fab"), "incipit { nota \"ok\" }").expect("write exemplar");
    std::fs::write(
        &path,
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[keywords]
functio = "functio"

[diagnostics.E0326]
message = "MSG:{functio}"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("write pack");

    let pack = LocalePack::from_toml_path(&path).expect("load pack");

    assert_eq!(pack.metadata.id, "la-test");
    assert_eq!(pack.keywords["functio"].canonical, "functio");
}

#[test]
fn toml_pack_from_path_rejects_missing_exemplar_artifacts() {
    let (_dir, path) = temp_pack_path("missing-exemplar");
    std::fs::write(
        &path,
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[keywords]
functio = "functio"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/missing.fab"]
"#,
    )
    .expect("write pack");

    let err = LocalePack::from_toml_path(&path).expect_err("missing exemplar should fail");
    let super::super::LocalePackLoadError::Validation(issues) = err else {
        panic!("expected validation error");
    };
    assert!(
        issues
            .iter()
            .any(|issue| matches!(issue, LocalePackIssue::MissingLlmExemplar { .. }))
    );
}

#[test]
fn path_loaded_pack_inherits_parent_rows() {
    let (_dir, pack_path) = temp_pack_path("inherit");
    let root = pack_path.parent().expect("temp path parent").to_path_buf();
    let parent_dir = root.join("parent");
    let child_dir = root.join("child");
    std::fs::create_dir_all(&parent_dir).expect("create parent");
    std::fs::create_dir_all(&child_dir).expect("create child");
    std::fs::write(
        parent_dir.join("pack.toml"),
        r#"
[pack]
id = "parent"
fallback = ["la"]

[keywords]
functio = "KW_PARENT"

[diagnostics.E0326]
message = "PARENT:{functio}"

[llm]
system_prompt_snippet = "emit parent"
exemplars = ["./salve.fab"]
"#,
    )
    .expect("write parent");
    std::fs::write(parent_dir.join("salve.fab"), "KW_PARENT salve {}").expect("write parent exemplar");
    std::fs::write(
        child_dir.join("pack.toml"),
        r#"
[pack]
id = "child"
inherits = "parent"
fallback = ["la"]

[keywords]
nota = "KW_NOTA"

[diagnostics.E0503]
message = "CHILD:{spelling}"

[llm]
system_prompt_snippet = "emit child"
exemplars = ["./salve.fab"]
"#,
    )
    .expect("write child");
    std::fs::write(child_dir.join("salve.fab"), "KW_NOTA \"ok\"").expect("write child exemplar");

    let pack = LocalePack::from_toml_path(child_dir.join("pack.toml")).expect("load child pack");

    assert_eq!(pack.keywords["functio"].canonical, "KW_PARENT");
    assert_eq!(pack.keywords["nota"].canonical, "KW_NOTA");
    assert!(
        pack.diagnostics
            .contains_key(DiagnosticId::FunctionNameAbsent.code())
    );
    assert!(
        pack.diagnostics
            .contains_key(DiagnosticId::VariableUndefined.code())
    );
}

#[test]
fn alias_tables_can_define_surface_rows() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keyword_aliases]
functio = ["函数", "函數"]

[type_aliases]
textus = ["文本", "文字"]

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");

    assert_eq!(pack.keywords["functio"].canonical, "函数");
    assert_eq!(pack.keywords["functio"].aliases, vec!["函數"]);
    assert_eq!(pack.types["textus"].canonical, "文本");
    assert_eq!(pack.types["textus"].aliases, vec!["文字"]);
}

#[test]
fn pack_keyword_lookup_resolves_canonical_alias_suggestions() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = { canonical = "函数", aliases = ["函數"] }
incipit = "入口"
si = "如果"
sin = "否则如果"
secus = "否则"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");

    assert_eq!(pack.keyword_token_kind("入口"), Some(TokenKind::Incipit));
    assert_eq!(pack.keyword_token_kind("函数"), Some(TokenKind::Functio));
    assert_eq!(pack.keyword_token_kind("functio"), None);
    assert_eq!(pack.keyword_suggestion("函教"), None);
}

#[test]
fn keyword_suggestion_matches_only_folded_spellings() {
    let pack = latin_locale_pack();
    assert_eq!(pack.keyword_suggestion("funct\u{ed}o"), Some("functio".to_string()));
    for ident in [
        "functiu",
        "ceterom",
        "functiio",
        "qq",
        "this_is_a_perfectly_ordinary_identifier_name",
    ] {
        assert_eq!(
            pack.keyword_suggestion(ident),
            None,
            "{ident:?} is not a folded keyword spelling"
        );
    }

    let english = installed_pack("en");
    for ident in ["n", "a", "i", "r", "f", "o", "s"] {
        assert_eq!(
            english.keyword_suggestion(ident),
            None,
            "one-character identifier {ident:?} must not be suggested as a keyword"
        );
    }
}

#[test]
fn translated_list_search_methods_resolve_through_compiler() {
    for (locale, source) in [
        (
            "fr",
            "principal { soit liste<entier> xs ← [1, 2]\n afficher xs.bissecter(2)\n afficher xs.position(fonction (entier v) ∴ v ≻ 1) }",
        ),
        (
            "ar",
            "بداية { ليكن قائمة<عدد> xs ← [1, 2]\n اعرض xs.اقسم_نصفين(2)\n اعرض xs.موضع(دالة (عدد v) ∴ v ≻ 1) }",
        ),
        (
            "la",
            "incipit { sit lista<signatus> xs ← [1, 2]\n nota xs.biseca(2)\n nota xs.positio(functio (signatus v) ∴ v ≻ 1) }",
        ),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_resolved_locale_pack(installed_pack(locale)));
        let result = compiler.compile_str("search.fab", source);
        assert!(
            !result.diagnostics.iter().any(Diagnostic::is_error),
            "{locale}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn await_keyword_is_checked_through_the_compiler() {
    for (locale, source) in [
        ("la", "functio f() fiet → vacuum {}\nincipit fiet { exspecta f() }"),
        ("en", "fn f() async → void {}\nmain async { await f() }"),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_resolved_locale_pack(installed_pack(locale)));
        let result = compiler.compile_str("await.fab", source);
        assert!(
            !result.diagnostics.iter().any(Diagnostic::is_error),
            "{locale}: {:?}",
            result.diagnostics
        );
    }
    let compiler = crate::Compiler::new(crate::Config::default().with_resolved_locale_pack(installed_pack("la")));
    for source in [
        "functio f() fiet → vacuum {}\nincipit fiet { tacebit f() }",
        "functio f() fiet → vacuum {}\nfunctio g() fiet → vacuum { redde tacebit f() }",
    ] {
        let result = compiler.compile_str("retired-await.fab", source);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::UnknownIdentifier)
                    && diagnostic
                        .source_line
                        .as_deref()
                        .is_some_and(|line| line.contains("tacebit"))),
            "{source}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn await_context_diagnostic_renders_the_active_keyword() {
    for (locale, spelling, source) in [
        ("la", "exspecta", "functio f() fiet → vacuum {}\nincipit { exspecta f() }"),
        ("en", "await", "fn f() async → void {}\nmain { await f() }"),
    ] {
        let pack = installed_pack(locale);
        let compiler = crate::Compiler::new(crate::Config::default().with_resolved_locale_pack(pack.clone()));
        let result = compiler.compile_str("await-context.fab", source);
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(DiagnosticId::ExspectaRequiresAsyncContext))
            .unwrap_or_else(|| panic!("{locale}: {:?}", result.diagnostics));
        assert_eq!(diagnostic.code, Some("E1073"));
        let rendered = pack.render_diagnostic_text(diagnostic).unwrap().unwrap();
        assert!(rendered.message.contains(spelling), "{locale}: {rendered:?}");
        assert!(rendered.help.as_deref().unwrap().contains(spelling), "{locale}: {rendered:?}");
    }
}

#[test]
fn pack_renders_diagnostic_templates_with_args_and_surface_placeholders() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[keywords]
functio = "KW_FUNCTIO"

[types]
textus = "TY_TEXTUS"

[diagnostics.E0326]
message = "MSG:{name}:{functio}"
help = "HELP:{textus}"

[llm]
system_prompt_snippet = "emit test Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("pack should validate");
    let diagnostic = diagnostic_with_id(DiagnosticId::FunctionNameAbsent, vec![diagnostic_arg("name", "salve")]);

    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .expect("template should render")
        .expect("template row should exist");

    assert_eq!(rendered.message, "MSG:salve:KW_FUNCTIO");
    assert_eq!(rendered.help.as_deref(), Some("HELP:TY_TEXTUS"));
}

#[test]
fn pack_renders_optional_template_fragments_by_arg_presence() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E1440]
message = "MSG:{method}{?reason|:|}"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("pack should validate");

    let with_reason = diagnostic_with_id(
        DiagnosticId::NondumMethodForTarget,
        vec![diagnostic_arg("method", "future"), diagnostic_arg("reason", "backend")],
    );
    let without_reason =
        diagnostic_with_id(DiagnosticId::NondumMethodForTarget, vec![diagnostic_arg("method", "future")]);

    assert_eq!(
        pack.render_diagnostic_text(&with_reason)
            .expect("template should render")
            .expect("template row should exist")
            .message,
        "MSG:future:backend"
    );
    assert_eq!(
        pack.render_diagnostic_text(&without_reason)
            .expect("template should render")
            .expect("template row should exist")
            .message,
        "MSG:future"
    );
}

#[test]
fn flat_templates_render_exact_row_report_missing_flat_row_and_reject_nested_issues() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0900]
message = "ISSUE:{expected}:{actual}"
help = "ISSUEHELP"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("pack should validate");

    let present = diagnostic_with_id(
        DiagnosticId::InitializerAnnotationMismatch,
        vec![
            diagnostic_arg("expected", "numerus"),
            diagnostic_arg("actual", "textus"),
        ],
    );
    let missing = Diagnostic::from_id_bridged_with_message(DiagnosticId::TypeMismatch, "BASE").with_help("BASEHELP");

    let present_render = pack
        .render_diagnostic_text(&present)
        .expect("flat template should render")
        .expect("flat row should exist");
    let missing_render = pack
        .render_diagnostic_text(&missing)
        .expect("missing flat row should fall back cleanly")
        .expect("missing-row marker should be returned");

    assert_eq!(present_render.message, "ISSUE:numerus:textus");
    assert_eq!(present_render.help.as_deref(), Some("ISSUEHELP"));
    assert_eq!(
        missing_render.message,
        format!("BASE [locale pack missing row: {}]", DiagnosticId::TypeMismatch.code())
    );
    assert_eq!(missing_render.help.as_deref(), Some("BASEHELP"));

    let nested_err = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0820]
message = "CODE"

[diagnostics.E0820.issues.initializer_annotation_mismatch]
message = "NESTED"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect_err("retired nested [diagnostics.<CODE>.issues.*] table must be rejected");
    assert!(
        matches!(nested_err, super::super::LocalePackLoadError::Toml(_)),
        "expected TOML parse rejection for nested issues table, got {nested_err:?}"
    );
}

#[test]
fn type_arguments_end_message_renders_in_english_and_hindi() {
    let diagnostic = diagnostic_with_id(DiagnosticId::TypeArgumentsEnd, vec![]);
    for (locale, expected) in [
        ("en", "expected `>` after type arguments"),
        ("hi", "प्रकार तर्कों के बाद `>` अपेक्षित"),
    ] {
        let rendered = installed_pack(locale)
            .render_diagnostic_text(&diagnostic)
            .expect("template should render")
            .expect("template row should exist");
        assert_eq!(rendered.message, expected, "{locale}.type_arguments_end");
    }
}

#[test]
fn type_issue_templates_render_their_exact_rows_in_all_installed_packs() {
    const IDS: [DiagnosticId; 9] = [
        DiagnosticId::TypeArgumentsEnd,
        DiagnosticId::FunctionTypeStart,
        DiagnosticId::FunctionTypeParametersEnd,
        DiagnosticId::FunctionTypeReturnArrow,
        DiagnosticId::NumericWrapperStart,
        DiagnosticId::TupleTypeLabelSeparator,
        DiagnosticId::RatioTypeLabelSeparator,
        DiagnosticId::ShapeDimensionsEnd,
        DiagnosticId::ShapeParenthesisEnd,
    ];

    let locales = crate::locale::installed_locale_registry().all_ids();
    let mut checked = 0;
    for locale in &locales {
        let pack = installed_pack(locale);
        for id in IDS {
            let row = pack
                .diagnostics
                .get(id.code())
                .expect("explicit type diagnostic row, not missing-row fallback");
            let diagnostic = diagnostic_with_id(id, vec![]);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .expect("type diagnostic template should render")
                .expect("type diagnostic row should exist");
            let expected_message = match id {
                DiagnosticId::RatioTypeLabelSeparator => row
                    .message
                    .replace("{ratio}", &pack.types["ratio"].canonical),
                _ => row.message.clone(),
            };
            assert_eq!(rendered.message, expected_message, "{locale}.{id:?}");
            checked += 1;
        }
    }
    assert_eq!(checked, locales.len() * IDS.len());
}

#[test]
fn declaration_issue_templates_render_their_exact_rows_in_all_installed_packs() {
    const IDS: [DiagnosticId; 35] = [
        DiagnosticId::AwaitedBindingAssignment,
        DiagnosticId::ArrayBindingPatternStart,
        DiagnosticId::ArrayBindingPatternEnd,
        DiagnosticId::ObjectBindingPatternStart,
        DiagnosticId::ObjectBindingPatternEnd,
        DiagnosticId::FunctionDeclarationParametersStart,
        DiagnosticId::FunctionDeclarationParametersEnd,
        DiagnosticId::ClassBodyEnd,
        DiagnosticId::InterfaceBodyStart,
        DiagnosticId::InterfaceMethodParametersStart,
        DiagnosticId::InterfaceMethodParametersEnd,
        DiagnosticId::InterfaceBodyEnd,
        DiagnosticId::TypeAliasValueSeparator,
        DiagnosticId::SchemaBodyStart,
        DiagnosticId::SchemaBodyEnd,
        DiagnosticId::EnumBodyStart,
        DiagnosticId::EnumBodyEnd,
        DiagnosticId::UnionBodyStart,
        DiagnosticId::UnionVariantFieldsEnd,
        DiagnosticId::UnionBodyEnd,
        DiagnosticId::ImportRecordStart,
        DiagnosticId::ImportFieldValueSeparator,
        DiagnosticId::ImportRecordEnd,
        DiagnosticId::ProbandumBodyStart,
        DiagnosticId::ProbandumBodyEnd,
        DiagnosticId::AnnotationFieldsStart,
        DiagnosticId::AnnotationFieldValueSeparator,
        DiagnosticId::AnnotationFieldsEnd,
        DiagnosticId::KernelAnnotationFieldsStart,
        DiagnosticId::KernelAnnotationFieldValueSeparator,
        DiagnosticId::KernelAnnotationFieldsEnd,
        DiagnosticId::BlockStart,
        DiagnosticId::BlockEnd,
        DiagnosticId::GenericParametersEnd,
        DiagnosticId::ContractTypeArgumentsEnd,
    ];

    let locales = crate::locale::installed_locale_registry().all_ids();
    let mut checked = 0;
    for locale in &locales {
        let pack = installed_pack(locale);
        for id in IDS {
            let row = pack
                .diagnostics
                .get(id.code())
                .expect("explicit declaration diagnostic row");
            let diagnostic = diagnostic_with_id(id, vec![]);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .expect("declaration diagnostic template should render")
                .expect("declaration diagnostic row should exist");
            let expected_message = match id {
                DiagnosticId::ProbandumBodyStart | DiagnosticId::ProbandumBodyEnd => row
                    .message
                    .replace("{probandum}", &pack.keywords["probandum"].canonical),
                DiagnosticId::KernelAnnotationFieldsStart
                | DiagnosticId::KernelAnnotationFieldValueSeparator
                | DiagnosticId::KernelAnnotationFieldsEnd => row
                    .message
                    .replace("{nucleum}", &pack.keywords["nucleum"].canonical),
                _ => row.message.clone(),
            };
            assert_eq!(rendered.message, expected_message, "{locale}.{id:?}");
            checked += 1;
        }
    }
    assert_eq!(checked, locales.len() * IDS.len());
}

/// The deferred-pattern-route row names the handler-annotation spelling each
/// pack actually dispatches: its `responsum` row where it owns one, and the
/// route-opener `ad` spelling in Latin, which owns no `responsum` row. The
/// other translated packs own no row and fall back to the missing-row message.
#[test]
fn answer_pattern_route_template_names_the_annotation_spelling_each_pack_dispatches() {
    for locale in ["en", "la", "vi"] {
        let pack = installed_pack(locale);
        let ad = pack.contextual_keyword_surface("ad");
        let responsum = pack.contextual_keyword_surface("responsum");
        let expected = if locale == "la" { ad } else { responsum };
        let diagnostic = diagnostic_with_id(
            DiagnosticId::AnswerPatternRouteDeferred,
            vec![diagnostic_arg("ad", ad), diagnostic_arg("responsum", responsum)],
        );
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .unwrap_or_else(|err| panic!("{locale} answer_pattern_route_deferred should render: {err:?}"))
            .unwrap_or_else(|| panic!("{locale} answer_pattern_route_deferred row should exist"));
        let help = rendered.help.unwrap_or_default();
        assert!(
            rendered.message.contains(&format!("`@ {expected}`")),
            "{locale} message should name the dispatched annotation spelling: {}",
            rendered.message
        );
        assert!(
            help.contains(&format!("`@ {expected} ")),
            "{locale} help should name the dispatched annotation spelling: {help}"
        );
    }
}

fn expected_gpu_builtin_markers(pack: &LocalePack, locale: &str) -> (String, String) {
    let raw_help = pack
        .diagnostics
        .get(DiagnosticId::GpuBuiltinDeviceFunctionRequired.code())
        .and_then(|d| d.help.as_deref())
        .unwrap_or_default();
    let kernel = if raw_help.contains("{nucleum}") {
        format!(
            "@ {}",
            pack.keywords
                .get("nucleum")
                .map(|binding| binding.canonical.as_str())
                .unwrap_or("nucleum")
        )
    } else if locale == "en" {
        "@ kernel".to_owned()
    } else {
        "@ nucleum".to_owned()
    };
    let fragment = if raw_help.contains("{fragment}") {
        format!(
            "@ {}",
            pack.keywords
                .get("fragment")
                .map(|binding| binding.canonical.as_str())
                .unwrap_or("fragment")
        )
    } else {
        "@ fragment".to_owned()
    };
    (kernel, fragment)
}

#[test]
fn installed_packs_render_gpu_builtin_device_function_help() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        let diagnostic = Diagnostic::from_id_bridged(DiagnosticId::GpuBuiltinDeviceFunctionRequired);
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .unwrap_or_else(|err| panic!("{locale} should render: {err:?}"))
            .unwrap_or_else(|| {
                panic!(
                    "{locale} {} row should exist",
                    DiagnosticId::GpuBuiltinDeviceFunctionRequired.code()
                )
            });
        let help = rendered.help.expect("GPU builtin help should exist");
        let (kernel, fragment) = expected_gpu_builtin_markers(&pack, locale);
        assert!(help.contains(&kernel), "{locale} missing {kernel}: {help}");
        assert!(help.contains(&fragment), "{locale} missing graphics stage {fragment}: {help}");
        assert!(!help.contains("nucleum fragment"), "{locale} teaches retired syntax: {help}");
        assert!(!help.contains("kernel fragment"), "{locale} teaches retired syntax: {help}");
    }
}

#[test]
fn host_gpu_builtin_rejection_renders_surviving_help() {
    let case = include_str!("../../../../corpus/behavior/kernel-legality/host-gpu-builtin-is-rejected/main.fab");
    let source = case.split_once("+++ faber\n").expect("corpus source").1;
    assert!(source.contains("global_invocation_x"), "corpus must exercise the x builtin");
    for source in [
        source.to_owned(),
        source.replace("global_invocation_x", "global_invocation_y"),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_latin_locale());
        let result = compiler.compile_str("host.fab", &source);
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|d| {
                d.diagnostic_id == Some(DiagnosticId::GpuBuiltinDeviceFunctionRequired)
                    && d.code == Some(DiagnosticId::GpuBuiltinDeviceFunctionRequired.code())
            })
            .expect("host GPU builtin must be rejected");
        for locale in crate::locale::installed_locale_registry().all_ids() {
            let pack = installed_pack(locale);
            let help = pack
                .render_diagnostic_text(diagnostic)
                .expect("help renders")
                .expect("GPU builtin row exists")
                .help
                .expect("help exists");
            let (kernel, fragment) = expected_gpu_builtin_markers(&pack, locale);
            assert!(help.contains(&kernel), "{locale}: {help}");
            assert!(help.contains(&fragment), "{locale}: {help}");
            assert!(
                !help.contains("nucleum fragment") && !help.contains("kernel fragment"),
                "{locale}: {help}"
            );
        }
    }
}

#[test]
fn pack_render_returns_none_when_code_has_no_template_row() {
    let pack = latin_locale_pack();
    let diagnostic = Diagnostic::error("uncoded").with_code("NOPE999");

    assert_eq!(pack.render_diagnostic_text(&diagnostic), Ok(None));
}

#[test]
fn parse022_body_keyword_uses_the_source_reader_surface_in_message_and_help() {
    let cases = [
        ("en", "main {\n    let signed a ← 1\n    if a ≡ 1 print a\n}", "then", "ergo"),
        (
            "la",
            "incipit {\n    sit signatus a ← 1\n    si a ≡ 1 nota a\n}",
            "ergo",
            "then",
        ),
    ];

    for (locale, source, expected_word, foreign_word) in cases {
        let pack = installed_pack(locale);
        let parsed = parse(lex_with_locale_pack(source, &pack));
        let error = parsed
            .errors
            .iter()
            .find(|error| error.kind == ParseErrorKind::BlockAbsent)
            .unwrap_or_else(|| panic!("{locale} source should raise PARSE022: {:?}", parsed.errors));
        let diagnostic = crate::diagnostics::from_parse_error("parse022.fab", source, error);
        assert_eq!(diagnostic.diagnostic_id, Some(DiagnosticId::BlockAbsent));
        assert_eq!(diagnostic.code, Some(DiagnosticId::BlockAbsent.code()));

        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("PARSE022 templates should render")
            .expect("the locale pack has a PARSE022 row");
        for (field_name, text) in [
            ("message", rendered.message.as_str()),
            (
                "help",
                rendered
                    .help
                    .as_deref()
                    .expect("PARSE022 has a help template"),
            ),
        ] {
            assert!(
                text.contains(expected_word),
                "{locale} {field_name} should name {expected_word}: {text}"
            );
            assert!(
                !text.contains(foreign_word),
                "{locale} {field_name} should not name {foreign_word}: {text}"
            );
        }
    }
}

#[test]
fn parse022_body_keyword_corpus_cases_pin_the_retired_ascii_equality() {
    // `==` in a condition is refused at the operator (E0381) and recovered as `≡`, so the
    // braced body still parses and PARSE022 never fires for these corpus sources.
    let retired = DiagnosticId::ComparisonAsciiRetired.code();
    for (locale, fixture) in [
        (
            "en",
            include_str!("../../../../corpus/reference/reject/si/parse022-body-keyword-en.fab"),
        ),
        (
            "la",
            include_str!("../../../../corpus/reference/reject/si/parse022-body-keyword-la.fab"),
        ),
    ] {
        let (header, source) = fixture.split_once("+++ faber").expect("faber body");
        assert!(
            header.contains(&format!("diagnostics = [\"{retired}\"]")),
            "{locale} fixture header must declare only {retired}"
        );

        let pack = installed_pack(locale);
        let parsed = parse(lex_with_locale_pack(source, &pack));
        assert_eq!(parsed.errors.len(), 1, "{locale}: {:?}", parsed.errors);
        let error = &parsed.errors[0];
        assert_eq!(error.diagnostic_id, Some(DiagnosticId::ComparisonAsciiRetired), "{locale}");
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "operator" && arg.value == "==")
        );
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "glyph" && arg.value == "≡")
        );
        assert!(
            parsed
                .errors
                .iter()
                .all(|error| error.kind != ParseErrorKind::BlockAbsent),
            "{locale}: the recovered condition must not report a missing body"
        );
    }
}

#[test]
fn normalized_diagnostics_render_against_installed_pack_rows_without_prose_assertions() {
    for locale in ["zh-Hans", "zh-Hant", "ar", "hi", "vi"] {
        let pack = installed_pack(locale);
        assert_diagnostic_template(&pack, DiagnosticId::UnexpectedCharacter);
        assert_diagnostic_template(&pack, DiagnosticId::UnknownIdentifier);
        assert_diagnostic_template(&pack, DiagnosticId::InitializerAnnotationMismatch);

        let diagnostics = [
            (
                DiagnosticId::UnexpectedCharacter,
                lex_diagnostic(
                    DiagnosticId::UnexpectedCharacter,
                    LexErrorKind::CharacterUnexpected,
                    vec![diagnostic_arg("char", "１")],
                ),
            ),
            (
                DiagnosticId::UnknownIdentifier,
                semantic_diagnostic(
                    DiagnosticId::UnknownIdentifier,
                    SemanticErrorKind::VariableUndefined,
                    vec![diagnostic_arg("spelling", "nomen")],
                ),
            ),
            (
                DiagnosticId::InitializerAnnotationMismatch,
                semantic_diagnostic(
                    DiagnosticId::InitializerAnnotationMismatch,
                    SemanticErrorKind::TypeMismatch,
                    vec![
                        diagnostic_arg("expected", "numerus"),
                        diagnostic_arg("actual", "textus"),
                    ],
                ),
            ),
        ];

        for (expected_id, diagnostic) in diagnostics {
            assert_eq!(
                diagnostic.diagnostic_id,
                Some(expected_id),
                "{locale} diagnostic should carry its registered DiagnosticId"
            );
            assert_eq!(
                diagnostic.code,
                Some(expected_id.code()),
                "{locale} diagnostic should emit its flat code"
            );
            assert!(
                diagnostic.issue().is_none(),
                "{locale} registered diagnostic must not retain legacy issue arg"
            );
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} template row should exist for {:?}", diagnostic.lookup_key()));
            assert!(!rendered.message.is_empty());
        }
    }
}

#[test]
fn write_callee_help_names_both_ways_out_in_every_installed_pack() {
    // `print (a + b) * 2` cannot be fixed by dropping the parentheses, so the
    // help must point at the imported console function and at the `let` binding.
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        let diagnostic = semantic_diagnostic(
            DiagnosticId::WriteCallee,
            SemanticErrorKind::VariableUndefined,
            vec![diagnostic_arg("spelling", "print")],
        );
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .unwrap_or_else(|err| panic!("{locale} scribe_callee should render: {err:?}"))
            .unwrap_or_else(|| panic!("{locale} scribe_callee row should exist"));
        let help = rendered.help.unwrap_or_default();
        assert!(
            help.contains("norma:console"),
            "{locale} help should name the console import: {help}"
        );
        assert!(help.contains("print(...)"), "{locale} help should show the call form: {help}");
        // The member-import example quotes the braced pattern through the `{{`
        // escape, so a literal `{` is legitimate here; an unfilled placeholder
        // would already have failed rendering above. Guard only the placeholder
        // shape: an identifier-like token braced without spaces.
        assert!(
            !has_placeholder_shape(&help),
            "{locale} help should leave no unfilled placeholder: {help}"
        );
    }
}

/// Whether `text` contains a `{identifier}`-shaped token, the rendered form of
/// an unfilled template placeholder. Literal braces from the `{{` escape are
/// spaced (`{ print }`) and never match.
fn has_placeholder_shape(text: &str) -> bool {
    let bytes = text.as_bytes();
    for (idx, byte) in bytes.iter().enumerate() {
        if *byte != b'{'
            || !bytes
                .get(idx + 1)
                .is_some_and(|next| next.is_ascii_lowercase() || *next == b'_' || next.is_ascii_digit())
        {
            continue;
        }
        if bytes[idx + 1..]
            .iter()
            .position(|byte| !byte.is_ascii_alphanumeric() && *byte != b'_')
            .is_some_and(|end| bytes.get(idx + 1 + end) == Some(&b'}'))
        {
            return true;
        }
    }
    false
}

#[test]
fn installed_latin_pack_has_structural_templates_for_catalog_codes() {
    let pack = latin_locale_pack();
    for diagnostic in [
        parse_diagnostic(
            DiagnosticId::FunctionNameAbsent,
            ParseErrorKind::FunctionNameAbsent,
            vec![diagnostic_arg("functio", "functio")],
        ),
        parse_diagnostic(
            DiagnosticId::ConstructorRequiresEmptyBraces,
            ParseErrorKind::ExpressionInvalid,
            vec![],
        ),
        semantic_diagnostic(
            DiagnosticId::InitializerAnnotationMismatch,
            SemanticErrorKind::TypeMismatch,
            vec![
                diagnostic_arg("expected", "numerus"),
                diagnostic_arg("actual", "textus"),
            ],
        ),
    ] {
        let flat_code = diagnostic
            .diagnostic_id()
            .expect("coded diagnostic should carry a DiagnosticId")
            .code();
        assert!(pack.diagnostics.contains_key(flat_code));
    }
}

#[test]
fn reader_suggestion_code_is_known_to_pack_templates() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = "函数"

[diagnostics.W0001]
message = "SUGGEST:{spelling}:{suggestion}:{pack}"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");
    let suggestion = Diagnostic::from_locale_suggestion(
        "reader.fab",
        "函教 salve {}",
        &LocaleSuggestion {
            span: Span { start: 0, end: 6 },
            spelling: "函教".to_string(),
            suggestion: "函数".to_string(),
            pack_id: "zh-Hans".to_string(),
        },
    );
    assert_eq!(suggestion.code, Some(DiagnosticId::LocaleKeywordSuggestion.code()));

    assert_eq!(
        pack.render_diagnostic_text(&suggestion)
            .expect("suggestion should render")
            .expect("suggestion row should exist")
            .message,
        "SUGGEST:函教:函数:zh-Hans"
    );
}

#[test]
fn installed_nonlatin_packs_keep_required_structural_rows() {
    for locale in crate::locale::installed_locale_registry().translated_ids() {
        let pack = installed_pack(locale);
        assert_eq!(pack.metadata.id, locale);
        assert!(validate_locale_pack(&pack).is_empty(), "{locale} pack should validate");
        assert!(
            pack.diagnostics
                .contains_key(crate::diagnostics::DiagnosticId::LocaleKeywordSuggestion.code())
        );
        assert_diagnostic_template(&pack, DiagnosticId::UnexpectedCharacter);
        assert_diagnostic_template(&pack, DiagnosticId::UnknownIdentifier);
    }
}

#[test]
fn installed_nonlatin_sem010_issue_rows_are_structural_smoke_not_prose_tables() {
    for locale in ["zh-Hans", "zh-Hant", "ar", "hi", "vi"] {
        let pack = installed_pack(locale);
        assert_diagnostic_template(&pack, DiagnosticId::InitializerAnnotationMismatch);
    }
}

#[test]
fn pack_render_reports_missing_template_placeholder() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0326]
message = "MSG:{missing}"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("pack should validate");
    let diagnostic = diagnostic_with_id(DiagnosticId::FunctionNameAbsent, vec![]);

    assert_eq!(
        pack.render_diagnostic_text(&diagnostic)
            .expect_err("missing placeholder should fail"),
        DiagnosticTemplateRenderError::MissingPlaceholder {
            code: DiagnosticId::FunctionNameAbsent.code().to_string(),
            field: TemplateField::Message,
            placeholder: "missing".to_string(),
        }
    );
}

#[test]
fn keyword_group_members_must_be_localized_together() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[keywords]
si = "IF"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect_err("partial keyword group should fail");
    let super::super::LocalePackLoadError::Validation(issues) = pack else {
        panic!("expected validation error");
    };

    assert!(
        issues.iter().any(
            |issue| matches!(issue, LocalePackIssue::MissingKeywordGroupMember { keyword, .. } if keyword == "sin")
        )
    );
    assert!(issues.iter().any(
        |issue| matches!(issue, LocalePackIssue::MissingKeywordGroupMember { keyword, .. } if keyword == "secus")
    ));
}

#[test]
fn diagnostic_templates_reject_positional_and_malformed_placeholders() {
    for (source, expected) in [
        (
            r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0326]
message = "MSG:{0}"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
            LocalePackIssue::PositionalTemplatePlaceholder {
                code: DiagnosticId::FunctionNameAbsent.code().to_string(),
                field: TemplateField::Message,
                placeholder: "0".to_string(),
            },
        ),
        (
            r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0326]
message = "MSG:{"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
            LocalePackIssue::UnclosedTemplatePlaceholder {
                code: DiagnosticId::FunctionNameAbsent.code().to_string(),
                field: TemplateField::Message,
            },
        ),
    ] {
        let err = LocalePack::from_toml_str(source).expect_err("template should fail validation");
        let super::super::LocalePackLoadError::Validation(issues) = err else {
            panic!("expected validation error");
        };
        assert!(issues.contains(&expected), "missing {expected:?} in {issues:?}");
    }
}

#[test]
fn unknown_registry_keys_are_reported_as_schema_issues() {
    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la-test"]

[keywords]
unknown_keyword = "KW"

[types]
unknown_type = "TY"

[diagnostics.NOPE999]
message = "MSG"

[llm]
system_prompt_snippet = ""
exemplars = []
"#,
    )
    .expect_err("unknown keys should fail");
    let super::super::LocalePackLoadError::Validation(issues) = err else {
        panic!("expected validation error");
    };

    assert!(issues.contains(&LocalePackIssue::SelfFallback { id: "la-test".to_string() }));
    assert!(issues.contains(&LocalePackIssue::UnknownKeyword { key: "unknown_keyword".to_string() }));
    assert!(issues.contains(&LocalePackIssue::UnknownType { key: "unknown_type".to_string() }));
    assert!(issues.contains(&LocalePackIssue::UnknownDiagnosticCode { code: "NOPE999".to_string() }));
    assert!(issues.contains(&LocalePackIssue::EmptyLlmPromptSnippet));
    assert!(issues.contains(&LocalePackIssue::EmptyLlmExemplars));
}

// === Phase 0: reverse-lookup surface accessors (reader-locale-emit goal) ===

#[test]
fn latin_pack_surfaces_resolve_to_latin_with_no_fallback() {
    let pack = latin_locale_pack();

    // Keyword kinds resolve to their Latin spelling (the default surface).
    assert_eq!(pack.keyword_surface(TokenKind::Incipit), Some("incipit"));
    // Batch E words are tokenless; their emit surface resolves by Latin key.
    for key in [
        "discretio",
        "fixum",
        "functio",
        "genus",
        "implendum",
        "ordo",
        "sit",
        "typus",
        "varia",
    ] {
        assert_eq!(pack.contextual_keyword_surface(key), key, "{key} surface should be {key}");
    }
    // Batch C words are tokenless; their emit surface resolves by Latin key.
    assert_eq!(pack.contextual_keyword_surface("nihil"), "nihil");
    assert_eq!(pack.contextual_keyword_surface("verum"), "verum");
    assert_eq!(pack.contextual_keyword_surface("falsum"), "falsum");
    // `vacua` is a tokenless contextual keyword; its emit surface resolves by
    // Latin key exactly like the batch C words.
    assert_eq!(pack.contextual_keyword_surface("vacua"), "vacua");

    // Type identities resolve to their canonical Latin spelling.
    assert_eq!(pack.type_surface(TypeBindingKind::Primitive(Primitive::String)), "textus");
    assert_eq!(pack.type_surface(TypeBindingKind::Primitive(Primitive::Int)), "numerus");
    assert_eq!(pack.type_surface(TypeBindingKind::Collection(CollectionKind::List)), "lista");
    assert_eq!(pack.type_surface(TypeBindingKind::Collection(CollectionKind::Map)), "tabula");

    // The tensor family resolves to its identity spellings on the Latin pack.
    assert_eq!(
        pack.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Tensor)),
        "tensor"
    );
    assert_eq!(
        pack.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Vector)),
        "vector"
    );
    assert_eq!(
        pack.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Matrix)),
        "matrix"
    );
    assert_eq!(
        pack.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Sparse)),
        "sparsa"
    );
    assert_eq!(
        pack.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Atomic)),
        "atomic"
    );
    assert_eq!(
        pack.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Range)),
        "intervallum"
    );

    // The Latin pack is the default surface; nothing falls back.
    assert_eq!(pack.fallback_count(), 0);
    assert!(pack.keyword_fallbacks().is_empty());
    assert!(pack.type_fallbacks().is_empty());
}

#[test]
fn localized_pack_keyword_surface_resolves_and_round_trips() {
    let pack = installed_pack("th-TH");

    // Localized surface spelling for `incipit`.
    let surface = pack
        .keyword_surface(TokenKind::Incipit)
        .expect("incipit has a localized row");
    assert_eq!(surface, "เริ่ม");

    // Round-trip invariant: the localized surface re-lexes to the same kind.
    // This is the reader-locale losslessness contract at the accessor level.
    assert_eq!(pack.keyword_token_kind(surface), Some(TokenKind::Incipit));

    // A non-keyword kind (literal) has no reader surface.
    assert_eq!(pack.keyword_surface(TokenKind::Integer(0)), None);
}

#[test]
fn localized_pack_type_surface_resolves_and_round_trips() {
    let pack = installed_pack("th-TH");

    let textus = TypeBindingKind::Primitive(Primitive::String);
    let surface = pack.type_surface(textus);
    assert_eq!(surface, "ข้อความ");

    // Round-trip: localized type surface re-lexes to the same type identity.
    assert_eq!(pack.type_binding_kind(surface), Some(textus));
}

#[test]
fn partial_pack_reports_keyword_and_type_fallbacks() {
    // A pack that localizes only a few rows and does NOT inherit `la`, so its
    // coverage gap is real and visible (req. #10). `from_toml_str` checks
    // structural validity (non-empty exemplars) but not exemplar path existence.
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "th-partial"
fallback = ["la"]

[keywords]
functio = "ฟังก์ชัน"

[types]
textus = "ข้อความ"

[llm]
system_prompt_snippet = "partial pack"
exemplars = ["./salve-munde.fab"]
"#,
    )
    .expect("partial pack should validate");

    // Localized rows resolve to the Thai surface (`functio` is tokenless, so
    // its emit surface resolves by Latin key).
    assert_eq!(pack.contextual_keyword_surface("functio"), "ฟังก์ชัน");
    assert_eq!(pack.type_surface(TypeBindingKind::Primitive(Primitive::String)), "ข้อความ");

    // A keyword with no localized row falls back to Latin visibly.
    assert_eq!(pack.keyword_surface(TokenKind::Incipit), Some("incipit"));
    assert!(pack.keyword_fallbacks().contains(&"incipit"));

    // A type with no localized row falls back to Latin visibly.
    assert_eq!(pack.type_surface(TypeBindingKind::Primitive(Primitive::Int)), "numerus");
    assert!(
        pack.type_fallbacks()
            .contains(&TypeBindingKind::Primitive(Primitive::Int))
    );

    // Coverage gap is reported, not silent.
    assert!(pack.fallback_count() > 0);
    assert!(!pack.keyword_fallbacks().is_empty());
    assert!(!pack.type_fallbacks().is_empty());
}

#[test]
fn render_extra_args_ignored_silently() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0326]
message = "MSG:{name}"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("pack should validate");
    let diagnostic = diagnostic_with_id(
        DiagnosticId::FunctionNameAbsent,
        vec![
            diagnostic_arg("name", "salve"),
            diagnostic_arg("extra_unused", "ignored"),
        ],
    );

    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .expect("template should render")
        .expect("template row should exist");

    assert_eq!(rendered.message, "MSG:salve");
}

#[test]
fn keyword_token_kind_and_type_binding_use_spelling_index() {
    let pack = latin_locale_pack();
    // Latin pack binds Latin spellings; map path must match linear path results.
    assert_eq!(pack.keyword_token_kind("incipit"), Some(crate::lexer::TokenKind::Incipit));
    assert_eq!(pack.keyword_token_kind("not_a_keyword_xyz"), None);
    assert!(pack.type_binding_kind("numerus").is_some());
    assert_eq!(pack.type_binding_kind("not_a_type_xyz"), None);
}

// ── design note: spelling uniqueness is per block, not across blocks ──────────────

#[test]
fn same_spelling_across_keywords_and_types_is_allowed() {
    // design note: one word may name both a keyword row and a type row. Latin
    // `modulus` is the live case (the modular-word keyword plus the
    // modulus type); before design note the shared-namespace rule (F-113) forced
    // the invented `nihil_t` / `null_ty` type spellings.
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[keywords]
modulus = "modulus"

[types]
modulus = "modulus"

[llm]
system_prompt_snippet = "emit Latin reader-locale Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("shared spelling across keyword and type sections must load");

    assert_eq!(pack.keywords["modulus"].canonical, "modulus");
    assert_eq!(pack.types["modulus"].canonical, "modulus");
}

#[test]
fn duplicate_spellings_within_keywords_are_rejected() {
    // A duplicate *within* `[keywords]` is still a pack bug.
    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[keywords]
functio = "dup"
nota = "dup"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect_err("duplicate spelling within [keywords] must fail");

    let super::super::LocalePackLoadError::Validation(issues) = err else {
        panic!("expected validation error");
    };

    assert!(
        issues.contains(&LocalePackIssue::DuplicateSpelling { spelling: "dup".to_string() }),
        "expected DuplicateSpelling for 'dup' in issues: {issues:?}"
    );
}

#[test]
fn duplicate_spellings_within_types_are_rejected() {
    // A duplicate *within* `[types]` is still a pack bug.
    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[types]
textus = "dup"
numerus = "dup"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect_err("duplicate spelling within [types] must fail");

    let super::super::LocalePackLoadError::Validation(issues) = err else {
        panic!("expected validation error");
    };

    assert!(
        issues.contains(&LocalePackIssue::DuplicateSpelling { spelling: "dup".to_string() }),
        "expected DuplicateSpelling for 'dup' in issues: {issues:?}"
    );
}

#[test]
fn llm_pack_resolves_morphology_keyword_latin_keys() {
    // The en pack must resolve the 7 new contextual keywords (token_kind: None)
    // to their Latin registry identity through the cache fix.
    let pack = installed_pack("en");

    // cede must resolve to "cede" (yield surface) not be dropped
    assert_eq!(pack.keyword_latin_key("yield"), Some("cede"));
    // exspecta = "await"
    assert_eq!(pack.keyword_latin_key("await"), Some("exspecta"));
    // fiet = "async"
    assert_eq!(pack.keyword_latin_key("async"), Some("fiet"));
    // fiunt = "generator"
    assert_eq!(pack.keyword_latin_key("generator"), Some("fiunt"));
    assert_eq!(pack.keyword_latin_key("stream"), Some("flumen"));
    // Glued English async aliases are deliberately absent from the reader pack.
    for retired in [
        "async_generator",
        "async_main",
        "await_const",
        "await_var",
        "return_await",
    ] {
        assert_eq!(pack.keyword_latin_key(retired), None, "{retired} is retired");
    }
}

#[test]
fn en_pack_spells_sparse_and_range_types() {
    let pack = installed_pack("en");
    assert_eq!(
        pack.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Sparse)),
        "sparse"
    );
    assert_eq!(
        pack.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Range)),
        "range"
    );
}

#[test]
fn en_pack_empty_marker_rejects_empty_alias() {
    // Goal en-pack-surface-fidelity V-5: en accepts only `empty` as the
    // empty-collection marker. The intrinsic row `vacua = "is_empty"` is a
    // separate concept and stays.
    let pack = installed_pack("en");
    assert!(
        validate_locale_pack(&pack).is_empty(),
        "en pack should validate: {:?}",
        validate_locale_pack(&pack)
    );
    assert_eq!(pack.keyword_latin_key("empty"), Some("vacua"));
    assert_eq!(
        pack.keyword_latin_key("vacua"),
        None,
        "en must not accept the Latin marker spelling after alias removal"
    );
    assert_eq!(pack.contextual_keyword_surface("vacua"), "empty");
    assert!(
        pack.contextual_keyword_aliases("vacua").is_empty(),
        "en marker row has no transition alias"
    );
    assert_eq!(pack.intrinsic_surface("vacua"), "is_empty");

    let la = installed_pack("la");
    assert_eq!(la.keyword_latin_key("vacua"), Some("vacua"));
    assert_eq!(la.keyword_latin_key("empty"), None, "la must not treat `empty` as the marker");
    assert!(
        la.contextual_keyword_aliases("vacua").is_empty(),
        "la identity row has no marker alias"
    );
}

#[test]
fn en_empty_named_binding_rhs_claims_as_marker() {
    // Parse pin: `mut list<int> empty ← empty` — the binding is legal; the
    // RHS spelling claims as the marker. The name is unreferenceable in
    // expression position (null-like shadowing).
    let pack = installed_pack("en");
    let result = parse(lex_with_locale_pack("mut list<signed> empty ← empty", &pack));
    assert!(
        result.success(),
        "en empty-named binding with marker RHS must parse: {:?}",
        result.errors
    );
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected variable declaration, got {:?}", program.statements[0].kind);
    };
    let BindingPattern::Ident(name) = &var.binding else {
        panic!("expected identifier binding, got {:?}", var.binding);
    };
    assert_eq!(result.interner.resolve(name.name), "empty", "binding name `empty` is legal");
    let init = var.init.as_deref().expect("initializer");
    assert!(
        matches!(init.kind, ExprKind::Empty(_)),
        "RHS `empty` must claim as the marker, got {:?}",
        init.kind
    );

    let reference = compile(
        &Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(Target::HirRust)
                .with_resolved_locale_pack(pack),
        ),
        "en-empty-reference.fab",
        "main { print empty }",
        ModuleCompileRequest::default(),
    );
    assert!(
        reference.diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::VacuaRequiresDeclaredType)
                && diagnostic.code == Some(DiagnosticId::VacuaRequiresDeclaredType.code())
        }),
        "bare en `empty` reference must require a declared collection type: {:?}",
        reference.diagnostics
    );
}

#[test]
fn en_empty_spelling_does_not_claim_marker() {
    let pack = installed_pack("en");
    let result = parse(lex_with_locale_pack("mut list<signed> xs ← vacua", &pack));
    assert!(
        result.success(),
        "en `vacua` must parse as an ordinary identifier: {:?}",
        result.errors
    );
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected variable declaration");
    };
    let init = var.init.as_deref().expect("initializer");
    assert!(
        matches!(init.kind, ExprKind::Ident(_)),
        "en `vacua` must not claim the empty-collection marker, got {:?}",
        init.kind
    );
}

#[test]
fn latin_pack_resolves_morphology_keyword_surfaces() {
    let pack = latin_locale_pack();

    // Latin pack carries the composed async/stream contextual keywords as identity rows.
    for key in &["fiet", "fiunt", "flumen", "exspecta"] {
        assert_eq!(pack.keyword_latin_key(key), Some(*key), "Latin pack should resolve {key}");
    }
    for retired in &["fient", "figendum", "variandum", "reddet", "incipiet"] {
        assert_eq!(
            pack.keyword_latin_key(retired),
            None,
            "retired glued keyword {retired} must not be in Latin pack"
        );
    }

    // The pack should validate cleanly.
    assert!(validate_locale_pack(&pack).is_empty());
}

#[test]
fn installed_packs_resolve_batch_a_keyword_surfaces() {
    // Batch A (`modulus`, `iuncta`) are tokenless; their `[keywords]` rows must
    // still resolve to Latin registry identities and localized emit surfaces.
    let zh = installed_pack("zh-Hans");
    assert_eq!(zh.keyword_latin_key("模数"), Some("modulus"));
    assert_eq!(zh.contextual_keyword_surface("modulus"), "模数");
    // zh-Hans carries an iuncta row → the emit surface is localized.
    assert_eq!(zh.contextual_keyword_surface("iuncta"), "元组");

    let llm = installed_pack("en");
    assert_eq!(llm.keyword_latin_key("wrapping"), Some("modulus"));
    assert_eq!(llm.keyword_latin_key("tuple"), Some("iuncta"));
    assert_eq!(llm.contextual_keyword_surface("modulus"), "wrapping");
    assert_eq!(llm.contextual_keyword_surface("iuncta"), "tuple");
}

#[test]
fn installed_packs_resolve_batch_b_keyword_surfaces() {
    // Batch B (`nota`, `mone`, `vide`, `lege`, `lineam`, `scriptum`) are
    // tokenless; their `[keywords]` rows must still resolve to Latin registry
    // identities and localized emit surfaces. The en pack localizes all six.
    let llm = installed_pack("en");
    for (surface, latin_key) in [
        ("print", "nota"),
        ("warn", "mone"),
        ("debug", "vide"),
        ("read", "lege"),
        ("line", "lineam"),
        ("format", "scriptum"),
    ] {
        assert_eq!(
            llm.keyword_latin_key(surface),
            Some(latin_key),
            "{surface} should resolve to {latin_key}"
        );
        assert_eq!(
            llm.contextual_keyword_surface(latin_key),
            surface,
            "{latin_key} surface should be {surface}"
        );
    }
}

#[test]
fn installed_packs_resolve_batch_d_keyword_surfaces() {
    // Batch D (`aut`, `est`, `et`, `non`, `vel`) are tokenless; their
    // `[keywords]` rows must still resolve to Latin registry identities and
    // localized emit surfaces. Every installed pack localizes all five; the
    // llm pack uses LLM-optimized English spellings.
    let llm = installed_pack("en");
    for (surface, latin_key) in [
        ("or", "aut"),
        ("is", "est"),
        ("and", "et"),
        ("not", "non"),
        ("coalesce", "vel"),
    ] {
        assert_eq!(
            llm.keyword_latin_key(surface),
            Some(latin_key),
            "{surface} should resolve to {latin_key}"
        );
        assert_eq!(
            llm.contextual_keyword_surface(latin_key),
            surface,
            "{latin_key} surface should be {surface}"
        );
    }
    // zh-Hans localizes all five too (或 / 是 / 且 / 非 / 兜底).
    let zh = installed_pack("zh-Hans");
    assert_eq!(zh.contextual_keyword_surface("vel"), "兜底");
    assert_eq!(zh.keyword_latin_key("兜底"), Some("vel"));
}

#[test]
fn installed_packs_resolve_batch_e_keyword_surfaces() {
    // Batch E (`functio`, `genus`, `ordo`, `implendum`, `typus`,
    // `discretio`, `fixum`, `varia`, `sit`) are tokenless; their
    // `[keywords]` rows must still resolve to Latin registry identities and
    // localized emit surfaces. Every installed pack localizes all nine; the
    // llm pack uses LLM-optimized English spellings.
    let llm = installed_pack("en");
    for (surface, latin_key) in [
        ("fn", "functio"),
        ("class", "genus"),
        ("enum", "ordo"),
        ("interface", "implendum"),
        ("type", "typus"),
        ("union", "discretio"),
        ("const", "fixum"),
        ("mut", "varia"),
        ("let", "sit"),
    ] {
        assert_eq!(
            llm.keyword_latin_key(surface),
            Some(latin_key),
            "{surface} should resolve to {latin_key}"
        );
        assert_eq!(
            llm.contextual_keyword_surface(latin_key),
            surface,
            "{latin_key} surface should be {surface}"
        );
    }
    // zh-Hans localizes all nine too (函数 / 类 / 枚举 / 契约 / 类型 / 判别 /
    // 常量 / 变量 / 设).
    let zh = installed_pack("zh-Hans");
    assert_eq!(zh.contextual_keyword_surface("functio"), "函数");
    assert_eq!(zh.keyword_latin_key("函数"), Some("functio"));
    assert_eq!(zh.contextual_keyword_surface("fixum"), "常量");
}

#[test]
fn installed_packs_resolve_batch_f_keyword_surfaces() {
    // Batch F (control flow: si/secus/sin/ergo/discerne/elige/dum/fac/casu/
    // ceterum/rumpe/perge/redde) are tokenless; their `[keywords]` rows must
    // still resolve to Latin registry identities and localized emit surfaces.
    // Every installed pack localizes all thirteen; the en pack uses
    // LLM-optimized English spellings.
    let llm = installed_pack("en");
    for (surface, latin_key) in [
        ("if", "si"),
        ("else", "secus"),
        ("elif", "sin"),
        ("then", "ergo"),
        ("match", "discerne"),
        ("switch", "elige"),
        ("while", "dum"),
        ("do", "fac"),
        ("case", "casu"),
        ("default", "ceterum"),
        ("break", "rumpe"),
        ("continue", "perge"),
        ("return", "redde"),
    ] {
        assert_eq!(
            llm.keyword_latin_key(surface),
            Some(latin_key),
            "{surface} should resolve to {latin_key}"
        );
        assert_eq!(
            llm.contextual_keyword_surface(latin_key),
            surface,
            "{latin_key} surface should be {surface}"
        );
    }
    // zh-Hans localizes them too (如果 / 否则 / 否则如果 / 则 / 匹配 / 选择 /
    // 当 / 执行 / 情况 / 默认 / 中断 / 继续 / 返回).
    let zh = installed_pack("zh-Hans");
    assert_eq!(zh.contextual_keyword_surface("si"), "如果");
    assert_eq!(zh.keyword_latin_key("如果"), Some("si"));
    assert_eq!(zh.contextual_keyword_surface("redde"), "返回");
}

#[test]
fn installed_packs_resolve_batch_g_keyword_surfaces() {
    // Batch G (the long tail: ego/finge/sub/implet/ad/omnia/inter/intra/
    // per/usque/ante/praefixum/clausura/sponte/tacet) are tokenless; their
    // `[keywords]` rows must still resolve to Latin registry identities and
    // localized emit surfaces. The en pack localizes the statement/expression
    // words; spot-check zh-Hans for the rest.
    let llm = installed_pack("en");
    for (surface, latin_key) in [
        ("self", "ego"),
        ("call", "ad"),
        ("all", "omnia"),
        ("within", "intra"),
        ("between", "inter"),
        ("step", "per"),
        ("inclusive", "usque"),
        ("exclusive", "ante"),
        ("pass", "tacet"),
    ] {
        assert_eq!(
            llm.keyword_latin_key(surface),
            Some(latin_key),
            "{surface} should resolve to {latin_key}"
        );
        assert_eq!(
            llm.contextual_keyword_surface(latin_key),
            surface,
            "{latin_key} surface should be {surface}"
        );
    }
    let zh = installed_pack("zh-Hans");
    assert_eq!(zh.contextual_keyword_surface("ego"), "自身");
    assert_eq!(zh.keyword_latin_key("自身"), Some("ego"));
    assert_eq!(zh.contextual_keyword_surface("clausura"), "闭包");
    assert_eq!(zh.contextual_keyword_surface("sponte"), "可选");
}

#[test]
fn installed_human_packs_resolve_morphology_keyword_surfaces() {
    let cases: &[(&str, &[(&str, &str)])] = &[
        (
            "ar",
            &[
                ("سلم", "cede"),
                ("غيرمتزامن", "fiet"),
                ("مولد", "fiunt"),
                ("انتظر", "exspecta"),
            ],
        ),
        (
            "hi",
            &[
                ("आगेबढ़ो", "cede"),
                ("async", "fiet"),
                ("जनक", "fiunt"),
                ("रुको", "exspecta"),
            ],
        ),
        (
            "th-TH",
            &[
                ("ให้", "cede"),
                ("อะซิงก์", "fiet"),
                ("สตรีม", "fiunt"),
                ("รอทิ้ง", "exspecta"),
            ],
        ),
        (
            "vi",
            &[
                ("nhường", "cede"),
                ("async", "fiet"),
                ("sinh", "fiunt"),
                ("đợi_bỏ", "exspecta"),
            ],
        ),
        (
            "zh-Hans",
            &[
                ("让出", "cede"),
                ("异步", "fiet"),
                ("流", "fiunt"),
                ("等弃", "exspecta"),
            ],
        ),
        (
            "zh-Hant",
            &[
                ("讓出", "cede"),
                ("異步", "fiet"),
                ("流", "fiunt"),
                ("等棄", "exspecta"),
            ],
        ),
    ];

    for (locale, spellings) in cases {
        let pack = installed_pack(locale);
        assert!(validate_locale_pack(&pack).is_empty(), "{locale} pack should validate cleanly");
        for (surface, latin) in *spellings {
            assert_eq!(
                pack.keyword_latin_key(surface),
                Some(*latin),
                "{locale} surface {surface} should resolve to {latin}"
            );
        }
    }
}

/// Census relational-view reader rows (census-types S2-U5): every installed
/// pack owns the two declaration-keyword rows and the three type-name rows.
/// Both keyword rows must be present together — the `relational_view`
/// keyword-group completeness validation (`validate_keyword_groups`) rejects
/// a pack that localizes only one of `schema`/`columna`, and the owned-rows
/// completeness gate requires the full scaffold key set in every pack.
#[test]
fn installed_packs_carry_census_reader_surface_rows() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        for key in ["schema", "columna"] {
            let binding = pack
                .keywords
                .get(key)
                .unwrap_or_else(|| panic!("{locale} pack is missing [keywords] {key}"));
            assert_eq!(binding.key, key, "{locale} {key} row must map to its canonical key");
        }
        for key in ["filtrum", "series", "census"] {
            let binding = pack
                .types
                .get(key)
                .unwrap_or_else(|| panic!("{locale} pack is missing [types] {key}"));
            assert_eq!(binding.key, key, "{locale} {key} row must map to its canonical key");
        }
    }
}

/// Census diagnostics rows (census-types S2-U5/S2-design note): each pinned
/// schema issue key has a `message`/`help` row in every pack under the
/// **family its raised code uses** — `schema_duplicate_visible`/`source` under
/// SEM005 (DuplicateDefinition), `schema_unknown_type` under SEM002
/// (UndefinedType), `schema_method`/`schema_inheritance` under PARSE010
/// (parse-time InvalidDeclaration), and `schema_nested_column` under SEM008
/// (LoweringError). The issue keys are the stable identity both the semantic
/// unit (catalog) and the locale packs cite; the family must match the raising
/// code so the family-scoped render lookup (`code` → family → issue key)
/// reaches the localized row.
#[test]
fn installed_packs_carry_census_diagnostic_issue_rows() {
    const IDS: &[DiagnosticId] = &[
        DiagnosticId::SchemaDuplicateVisible,
        DiagnosticId::SchemaDuplicateSource,
        DiagnosticId::SchemaUnknownType,
        DiagnosticId::SchemaMethod,
        DiagnosticId::SchemaInheritance,
        DiagnosticId::SchemaNestedColumn,
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        for &id in IDS {
            let flat_code = id.code();
            let template = pack
                .diagnostics
                .get(flat_code)
                .unwrap_or_else(|| panic!("{locale} pack is missing {flat_code} ({id:?})"));
            assert!(!template.message.is_empty(), "{locale} {flat_code} ({id:?}) needs a message");
        }
    }
}

/// Focused render proof (census S2-design note): each pinned schema issue key,
/// raised through the real compiler, resolves its **localized pack row** —
/// not the catalog fallback — because the row now lives under the family the
/// raised code carries. Before the re-home, five of the six rows sat under
/// SEM008 while their diagnostics carried SEM005/SEM002/PARSE010, so the
/// family-scoped lookup missed them and only the fallback text rendered.
#[test]
fn census_diagnostic_rows_render_from_their_raising_families() {
    // Raised DiagnosticId → a source that raises it. Mirrors the
    // assertions in schema_resolve_test.rs.
    let cases: &[(DiagnosticId, &str)] = &[
        (
            DiagnosticId::SchemaDuplicateVisible,
            "schema S {\n            columna signatus id\n            columna textus nomen\n            columna bivalens nomen\n        }",
        ),
        (
            DiagnosticId::SchemaDuplicateSource,
            "schema S {\n            columna textus nomen : plenum\n            columna textus plenum\n        }",
        ),
        (
            DiagnosticId::SchemaUnknownType,
            "schema S {\n            columna IgnotaRes nomen\n        }",
        ),
        (
            DiagnosticId::SchemaMethod,
            "schema S {\n            columna signatus id\n            functio f() → vacuum {}\n        }",
        ),
        (DiagnosticId::SchemaInheritance, "schema S sub T { }"),
        (
            DiagnosticId::SchemaNestedColumn,
            "schema A {\n            columna signatus id\n        }\n\n        schema B {\n            columna A interior\n        }",
        ),
    ];

    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        for (id, source) in cases {
            let flat_code = id.code();
            let compiler = crate::Compiler::new(crate::Config::default().with_latin_locale());
            let result = compiler.compile_str("render.fab", source);
            let diag = result
                .diagnostics
                .iter()
                .find(|d| d.diagnostic_id == Some(*id) && d.code == Some(flat_code))
                .unwrap_or_else(|| panic!("{locale} {flat_code} ({id:?}) should raise through the compiler"));

            let rendered = pack
                .render_diagnostic_text(diag)
                .unwrap_or_else(|err| panic!("{locale} {flat_code} ({id:?}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {flat_code} ({id:?}) raised diagnostic must resolve a pack row"));

            let row = pack
                .diagnostics
                .get(flat_code)
                .unwrap_or_else(|| panic!("{locale} pack is missing {flat_code} ({id:?})"));
            assert_eq!(
                rendered.message,
                pack_row_message(&pack, &diag.args, row),
                "{locale} {flat_code} ({id:?}) must render the localized pack row, not the fallback"
            );
        }
    }
}

/// A pack row's message with its placeholders resolved the way the renderer
/// resolves them: explicit diagnostic arguments first, then the pack's
/// keyword and type rows. En rows spell keyword names with pack placeholders
/// (`{implet}` renders the pack's own surface), so raw equality with the
/// template text no longer holds; an unresolvable placeholder is a defect,
/// not a pass.
fn pack_row_message(pack: &LocalePack, args: &[DiagnosticArg], row: &DiagnosticTemplate) -> String {
    let mut out = String::with_capacity(row.message.len());
    let mut rest = row.message.as_str();
    while let Some(start) = rest.find('{') {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 1..];
        // `{{` is the literal-brace escape, matching the renderer.
        if let Some(literal) = after_open.strip_prefix('{') {
            out.push('{');
            rest = literal;
            continue;
        }
        let Some(end) = after_open.find('}') else {
            panic!("row message has an unclosed placeholder: {:?}", row.message);
        };
        let name = &after_open[..end];
        let value = args
            .iter()
            .find(|arg| arg.name == name)
            .map(|arg| arg.value.clone())
            .or_else(|| {
                pack.keywords
                    .get(name)
                    .map(|binding| binding.canonical.clone())
            })
            .or_else(|| {
                pack.types
                    .get(name)
                    .map(|binding| binding.canonical.clone())
            })
            .unwrap_or_else(|| panic!("placeholder {name} resolves from no argument, keyword, or type row"));
        out.push_str(&value);
        rest = &after_open[end + 1..];
    }
    out.push_str(rest);
    out
}
