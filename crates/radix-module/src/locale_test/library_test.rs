use super::*;

const DEMO_LA_FRAGMENT: &str = r#"
[pack]
id = "la"
schema_version = 2

[[library_members]]
provider = "demo"
module_path = ["canvas"]
kind = "type"
canonical = "Point"
surface = "Punctum"

[[library_members]]
provider = "demo"
module_path = ["canvas"]
kind = "function"
canonical = "make_point"
surface = "fac_punctum"
"#;

fn demo_canvas_identity() -> InterfaceLibraryIdentity {
    InterfaceLibraryIdentity { provider: "demo".to_owned(), package: None, module_path: vec!["canvas".to_owned()] }
}

#[test]
fn language_packs_carry_no_library_members() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        assert!(
            pack.library_members.is_empty(),
            "{locale} language pack must not embed library members"
        );
    }
}

#[test]
fn library_member_fragment_loads_without_reader_pack_tables() {
    let (_dir, path) = temp_pack_path("library-fragment");
    std::fs::write(&path, DEMO_LA_FRAGMENT).expect("write fragment");

    let pack = LocalePack::from_library_members_path(&path).expect("member fragment should load");
    let identity = demo_canvas_identity();
    assert_eq!(pack.metadata.id, "la");
    assert!(pack.keywords.is_empty());
    assert_eq!(
        pack.library_member_surface(&identity, None, InterfaceMemberKind::Type, "Point"),
        Some("Punctum")
    );
    assert_eq!(
        pack.library_member_surface(&identity, None, InterfaceMemberKind::Function, "make_point"),
        Some("fac_punctum")
    );
}

#[test]
fn reader_pack_loader_rejects_member_only_fragment() {
    let err = LocalePack::from_toml_str(DEMO_LA_FRAGMENT).expect_err("full reader loader needs llm + groups");
    match err {
        super::super::LocalePackLoadError::Validation(issues) => {
            assert!(
                issues.iter().any(|issue| matches!(
                    issue,
                    LocalePackIssue::EmptyLlmPromptSnippet | LocalePackIssue::EmptyLlmExemplars
                )),
                "expected empty-llm issues, got {issues:?}"
            );
        }
        other => panic!("expected validation, got {other}"),
    }
}

#[test]
fn merge_library_members_replaces_same_key_and_keeps_other_libraries() {
    let (_consumer_dir, consumer_path) = temp_pack_path("consumer-overlay");
    std::fs::write(
        &consumer_path,
        r#"
[pack]
id = "la"
schema_version = 2

[[library_members]]
provider = "other"
module_path = ["math"]
kind = "function"
canonical = "summa"
surface = "sum"

[[library_members]]
provider = "demo"
module_path = ["canvas"]
kind = "type"
canonical = "Point"
surface = "Overlook"
"#,
    )
    .expect("write consumer fragment");
    let consumer = LocalePack::from_library_members_path(&consumer_path).expect("consumer fragment");

    let (_dir, path) = temp_pack_path("overlay");
    std::fs::write(&path, DEMO_LA_FRAGMENT).expect("write fragment");
    let fragment = LocalePack::from_library_members_path(&path).expect("fragment");

    let mut merged = latin_locale_pack();
    merged.merge_library_members_from(&consumer);
    merged.merge_library_members_from(&fragment);

    let canvas = demo_canvas_identity();
    let other =
        InterfaceLibraryIdentity { provider: "other".to_owned(), package: None, module_path: vec!["math".to_owned()] };
    assert_eq!(
        merged.library_member_surface(&canvas, None, InterfaceMemberKind::Type, "Point"),
        Some("Punctum")
    );
    assert_eq!(
        merged.library_member_surface(&other, None, InterfaceMemberKind::Function, "summa"),
        Some("sum")
    );
    assert_eq!(merged.keywords["functio"].canonical, "functio");
}

#[test]
fn load_library_locale_pack_skips_missing_and_loads_present() {
    let dir = crate::test_support::test_temp_dir("lib-locale-home");
    let root = dir.path();
    assert!(
        load_library_locale_pack(root, "la")
            .expect("missing is ok")
            .is_none()
    );

    let pack_dir = root.join("locale/la");
    std::fs::create_dir_all(&pack_dir).expect("locale dir");
    std::fs::write(pack_dir.join("pack.toml"), DEMO_LA_FRAGMENT).expect("write pack");

    let loaded = load_library_locale_pack(root, "la")
        .expect("present pack")
        .expect("Some");
    let identity = demo_canvas_identity();
    assert_eq!(
        loaded.library_member_surface(&identity, None, InterfaceMemberKind::Type, "Point"),
        Some("Punctum")
    );

    let mut pack = latin_locale_pack();
    merge_library_locale_packs(&mut pack, [root]).expect("merge");
    assert_eq!(
        pack.library_member_surface(&identity, None, InterfaceMemberKind::Type, "Point"),
        Some("Punctum")
    );
}

/// `locale/norma-digest-surface.toml`, the per-locale expected
/// `fs.digest_file` spelling.
fn norma_digest_surface_path() -> PathBuf {
    crate::locale::workspace_locale_root().join("norma-digest-surface.toml")
}

#[derive(serde::Deserialize)]
struct NormaDigestSurfaceFile {
    #[serde(default)]
    surface: Vec<NormaDigestSurfaceEntry>,
}

#[derive(serde::Deserialize)]
struct NormaDigestSurfaceEntry {
    locale: String,
    surface: String,
}

/// Load the fixture as one spelling per locale, refusing a repeated locale.
///
/// The fixture is data independent of the pack rows it asserts against: a
/// locale's own `native/norma/locale/<id>/pack.toml` row cannot supply both sides
/// of the assertion. Registering a new reader pack adds one entry here.
fn load_norma_digest_surfaces() -> BTreeMap<String, String> {
    let path = norma_digest_surface_path();
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err:?}", path.display()));
    let parsed: NormaDigestSurfaceFile =
        toml::from_str(&source).unwrap_or_else(|err| panic!("parse {}: {err:?}", path.display()));
    let mut surfaces = BTreeMap::new();
    for entry in parsed.surface {
        assert!(
            surfaces
                .insert(entry.locale.clone(), entry.surface)
                .is_none(),
            "{}: locale {:?} is listed more than once",
            path.display(),
            entry.locale
        );
    }
    surfaces
}

/// The norma member fragments must scope `digest_file` to the `fs` module:
/// the member lives in `fs.fab`, and a row still scoped to `crypto` names a
/// function that module no longer defines while leaving `fs.digest_file`
/// without a localized surface in that locale. A library-surface move updates
/// every pack in the same change, so each installed fragment must carry the
/// localized surface under `fs` (both the driver and package identities) and
/// keep no `crypto` row for it.
#[test]
fn locale_pack_completeness_norma_digest_file_rows_name_fs_in_every_pack() {
    let norma_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/norma");
    let fs_identities = [
        InterfaceLibraryIdentity { provider: "norma".to_owned(), package: None, module_path: vec!["fs".to_owned()] },
        InterfaceLibraryIdentity {
            provider: "package".to_owned(),
            package: Some("norma".to_owned()),
            module_path: vec!["fs".to_owned()],
        },
    ];
    let crypto_identity = InterfaceLibraryIdentity {
        provider: "norma".to_owned(),
        package: None,
        module_path: vec!["crypto".to_owned()],
    };
    let surfaces = load_norma_digest_surfaces();
    let installed = crate::locale::installed_locale_registry().all_ids();
    for locale in installed.iter().copied() {
        let Some(expected) = surfaces.get(locale) else {
            panic!(
                "{} has no `fs.digest_file` surface for installed locale {locale}; add one to its `surface` list",
                norma_digest_surface_path().display()
            );
        };
        let pack = load_library_locale_pack(&norma_root, locale)
            .expect("installed norma fragment should load")
            .unwrap_or_else(|| panic!("installed {locale} norma member fragment should exist"));
        for identity in &fs_identities {
            assert_eq!(
                pack.library_member_surface(identity, None, InterfaceMemberKind::Function, "digest_file"),
                Some(expected.as_str()),
                "{locale} must localize digest_file under fs for provider {:?}",
                identity.provider
            );
        }
        assert_eq!(
            pack.library_member_surface(&crypto_identity, None, InterfaceMemberKind::Function, "digest_file"),
            None,
            "{locale} must keep no digest_file row under crypto"
        );
    }
    for locale in surfaces.keys() {
        assert!(
            installed.contains(&locale.as_str()),
            "{} names locale {locale}, which locale/registry.toml does not install; delete the stale entry",
            norma_digest_surface_path().display()
        );
    }

    let la = load_library_locale_pack(&norma_root, "la")
        .expect("la fragment")
        .expect("Some");
    assert_eq!(
        la.library_member_canonical(&fs_identities[0], None, InterfaceMemberKind::Function, "digerere_archivum"),
        Some("digest_file"),
        "la surface for fs.digest_file must resolve back to the canonical"
    );
}

/// Strip source spans and rewrite interner-dependent symbol indices to their
/// resolved strings inside a serialized HIR JSON tree so programs written in
/// different reader locales can be compared for semantic/structural HIR parity.
fn strip_hir_spans(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(map) => {
            map.remove("span");
            for child in map.values_mut() {
                strip_hir_spans(child);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                strip_hir_spans(item);
            }
        }
        _ => {}
    }
}

/// Resolve a `Type` in `types` into a locale- and interner-independent shape string
/// (using `DefId` structural kind + resolved names where present, not raw `Symbol` ids).
fn normalize_type_table_shape(types: &crate::semantic::TypeTable, interner: &crate::lexer::Interner) -> Vec<String> {
    types
        .types()
        .iter()
        .map(|ty| match ty {
            crate::semantic::Type::Record(fields) => {
                let rendered: Vec<String> = fields
                    .iter()
                    .map(|(sym, tid)| format!("{}:{tid:?}", interner.resolve(*sym)))
                    .collect();
                format!("Record([{}])", rendered.join(", "))
            }
            crate::semantic::Type::Tuple(elems) => format!("Tuple({elems:?})"),
            other => format!("{other:?}"),
        })
        .collect()
}

/// Every translated Norma locale fragment (`native/norma/locale/<id>/pack.toml`)
/// triggers strict library projection for any module identity it mentions.
/// Verify three structural invariants across all translated packs:
/// 1. Every `provider = "norma"` row has an exact `provider = "package", package = "norma"` twin.
/// 2. Any module declaring `owner = T` method rows also declares `kind = "type", canonical = T`,
///    so strict projection never prunes the owning type or strips contract conformance.
/// 3. Installing the live `FileInterface` for every Norma module declared by a translated
///    pack produces zero `W0027` (`FileInterfaceExportSkipped`) skips.
#[test]
fn locale_pack_completeness_translated_norma_library_members_integrity() {
    let norma_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/norma");
    let library_home = crate::import_resolve::in_tree_library_home().expect("<repo>/native exists in the tree");
    struct LibraryHomeGuard(Option<PathBuf>);
    impl Drop for LibraryHomeGuard {
        fn drop(&mut self) {
            let _ = crate::import_resolve::library_home_test_support::set_thread_library_home(self.0.take());
        }
    }
    let _guard = LibraryHomeGuard(crate::import_resolve::library_home_test_support::set_thread_library_home(Some(
        library_home,
    )));

    // Cache live Norma FileInterface snapshots per module path (e.g. ["sink"], ["crypto"], ["fs"]).
    let probe_dir = crate::test_support::test_temp_dir("norma-declared-modules-interface-probe");
    let mut interface_cache = BTreeMap::new();
    let mut load_module_interfaces = |module_path: &[String]| {
        interface_cache
            .entry(module_path.to_vec())
            .or_insert_with(|| {
                let spec = format!("norma:{}", module_path.join("/"));
                let probe_name = format!("probe-{}.fab", module_path.join("-"));
                let probe_file = probe_dir.path().join(probe_name);
                let probe_source = format!("+++ toml\nlocale = \"en\"\n+++ faber\nimport from \"{spec}\"\nmain {{}}\n");
                std::fs::write(&probe_file, &probe_source).expect("write norma module probe");
                let contract =
                    crate::program::compile::import_contract_for_file(&probe_file, &probe_source, None, None);
                assert!(!contract.file_interfaces.is_empty(), "{spec} file interface should resolve");
                contract.file_interfaces
            })
            .clone()
    };

    let fs_identities = [
        InterfaceLibraryIdentity { provider: "norma".to_owned(), package: None, module_path: vec!["fs".to_owned()] },
        InterfaceLibraryIdentity {
            provider: "package".to_owned(),
            package: Some("norma".to_owned()),
            module_path: vec!["fs".to_owned()],
        },
    ];

    for locale in crate::locale::installed_locale_registry().translated_ids() {
        let fragment = load_library_locale_pack(&norma_root, locale)
            .unwrap_or_else(|err| panic!("load norma fragment for {locale}: {err:?}"))
            .unwrap_or_else(|| {
                panic!("installed translated locale {locale} must ship native/norma/locale/{locale}/pack.toml")
            });

        // 1. Provider parity and 2. Owner-type closure across every declared module identity.
        let mut by_module_provider: BTreeMap<
            Vec<String>,
            BTreeMap<(String, Option<String>), BTreeSet<(Option<String>, InterfaceMemberKind, String, String)>>,
        > = BTreeMap::new();
        for (identity, members) in &fragment.library_members {
            let mut declared_types: BTreeSet<&str> = BTreeSet::new();
            let mut method_owners: BTreeSet<&str> = BTreeSet::new();
            let pair_entry = by_module_provider
                .entry(identity.module_path.clone())
                .or_default()
                .entry((identity.provider.clone(), identity.package.clone()))
                .or_default();
            for (key, surface) in members {
                if key.owner.is_none() && key.kind == InterfaceMemberKind::Type {
                    declared_types.insert(key.canonical.as_str());
                }
                if let Some(owner) = key.owner.as_deref() {
                    method_owners.insert(owner);
                }
                pair_entry.insert((key.owner.clone(), key.kind, key.canonical.clone(), surface.clone()));
            }
            for owner in method_owners {
                assert!(
                    declared_types.contains(owner),
                    "native/norma/locale/{locale}/pack.toml declares methods for owner `{owner}` on {identity:?} \
                     without declaring a top-level `kind = \"type\"` row for `{owner}`"
                );
            }
        }
        for (module_path, providers) in &by_module_provider {
            let norma_rows = providers.get(&("norma".to_owned(), None));
            let pkg_rows = providers.get(&("package".to_owned(), Some("norma".to_owned())));
            assert_eq!(
                norma_rows, pkg_rows,
                "native/norma/locale/{locale}/pack.toml module {module_path:?} must keep identical rows for \
                 provider=\"norma\" and provider=\"package\" (package=\"norma\")"
            );
        }

        // 3. Every module identity declared by a translated pack must install its live
        //    FileInterface with zero `W0027` (`FileInterfaceExportSkipped`) omissions.
        let mut merged = installed_pack(locale);
        merge_library_locale_packs(&mut merged, [&norma_root])
            .unwrap_or_else(|err| panic!("merge norma fragment for {locale}: {err:?}"));
        let mut all_skipped = Vec::new();
        for module_path in by_module_provider.keys() {
            let interfaces = load_module_interfaces(module_path);
            let mut resolver = crate::semantic::Resolver::new();
            let mut interner = crate::lexer::Interner::new();
            let mut types = crate::semantic::TypeTable::new();
            let skipped = resolver
                .set_file_interfaces_from_snapshots_with_locale(&interfaces, &mut interner, &mut types, Some(&merged))
                .unwrap_or_else(|err| {
                    panic!("{locale} failed to install norma:{} interface: {err:?}", module_path.join("/"))
                });
            for item in skipped {
                all_skipped.push((module_path.join("/"), item.owner, item.kind, item.canonical_name));
            }
        }
        assert!(
            all_skipped.is_empty(),
            "native/norma/locale/{locale}/pack.toml skipped declared Norma exports under strict projection (W0027): \
             {all_skipped:#?}"
        );

        // 4. Keep filesystem round-trip rows consistent across all translated packs.
        for identity in &fs_identities {
            for canonical in [
                "append_bytes",
                "digest_file",
                "temp_dir",
                "write_file",
                "read_file",
                "read_file_async",
            ] {
                assert!(
                    fragment
                        .library_member_surface(identity, None, InterfaceMemberKind::Function, canonical)
                        .is_some(),
                    "native/norma/locale/{locale}/pack.toml missing norma:fs function `{canonical}` for {identity:?}"
                );
            }
        }
    }
}

#[test]
fn translated_norma_fs_append_bytes_is_projected_for_both_providers() {
    let norma_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/norma");
    for locale in crate::locale::installed_locale_registry().translated_ids() {
        let fragment = load_library_locale_pack(&norma_root, locale)
            .expect("load Norma fragment")
            .expect("translated Norma fragment");
        for (provider, package) in [("norma", None), ("package", Some("norma"))] {
            let identity = InterfaceLibraryIdentity {
                provider: provider.to_owned(),
                package: package.map(str::to_owned),
                module_path: vec!["fs".to_owned()],
            };
            assert_eq!(
                fragment.library_member_surface(&identity, None, InterfaceMemberKind::Function, "append_bytes"),
                Some("append_bytes"),
                "missing append_bytes for {locale}: {identity:?}"
            );
        }
    }
}

/// Every installed locale (all 14 packs) must compile `norma:console` with
/// `console.out ⇇ "§\n"(1)` with zero errors, zero `W0027` warnings (enforced
/// via `--deny-warnings`), and identical normalized HIR / type-table shape
/// (no dropped `Sink<string>` conformance or missing type-table entries).
#[test]
fn locale_pack_completeness_all_locales_compile_norma_console_sink_identically() {
    let library_home = crate::import_resolve::in_tree_library_home().expect("<repo>/native exists in the tree");
    struct LibraryHomeGuard(Option<PathBuf>);
    impl Drop for LibraryHomeGuard {
        fn drop(&mut self) {
            let _ = crate::import_resolve::library_home_test_support::set_thread_library_home(self.0.take());
        }
    }
    let _guard = LibraryHomeGuard(crate::import_resolve::library_home_test_support::set_thread_library_home(Some(
        library_home,
    )));

    let dir = crate::test_support::test_temp_dir("all-locales-norma-console-sink");
    let en_pack = installed_pack("en");

    let analyze_locale = |locale: &str| {
        let pack = installed_pack(locale);
        let import_kw = pack
            .keyword_surface(TokenKind::Importa)
            .expect("importa surface");
        let from_kw = pack.keyword_surface(TokenKind::Ex).expect("ex surface");
        let main_kw = pack
            .keyword_surface(TokenKind::Incipit)
            .expect("incipit surface");
        let source = format!(
            "+++ toml\nlocale = \"{locale}\"\n+++ faber\n{import_kw} {from_kw} \"norma:console\"\n\n{main_kw} {{\n    console.out ⇇ \"§\\n\"(1)\n}}\n"
        );
        let file = dir.path().join(format!("console-sink-{locale}.fab"));
        std::fs::write(&file, &source).expect("write localized console sink source");

        let config = Config::default()
            .with_target(Target::HirFaber)
            .with_diagnostic_policy(crate::driver::DiagnosticPolicy::deny_warnings());
        let session = Session::new(config);
        let (unit, _) = crate::program::compile::analyze_prepared_program_with_contract(
            &session,
            file.to_str().expect("utf8 path"),
            &source,
            true,
        )
        .unwrap_or_else(|diags| {
            let codes: Vec<_> = diags
                .iter()
                .map(|d| (d.diagnostic_id, d.code, &d.args))
                .collect();
            panic!("{locale} failed to compile norma:console sink under --deny-warnings: {codes:?}");
        });

        assert!(
            !unit
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::FileInterfaceExportSkipped)),
            "{locale} emitted W0027 (FileInterfaceExportSkipped): {:?}",
            unit.diagnostics
                .iter()
                .map(|d| (d.diagnostic_id, d.code, &d.args))
                .collect::<Vec<_>>()
        );
        assert!(
            unit.diagnostics.is_empty(),
            "{locale} emitted unexpected diagnostics: {:?}",
            unit.diagnostics
                .iter()
                .map(|d| (d.diagnostic_id, d.code, &d.args))
                .collect::<Vec<_>>()
        );

        let type_table_shape = normalize_type_table_shape(&unit.types, &unit.interner);
        let mut entry_json = serde_json::to_value(&unit.hir.entry).expect("serialize hir entry");
        strip_hir_spans(&mut entry_json);

        // Also verify canonical English re-emission agrees byte-for-byte.
        let reemit = crate::driver::reemit_faber(
            &Session::new(Config::default().with_target(Target::HirFaber)),
            &en_pack,
            file.to_str().expect("utf8 path"),
            &source,
        );
        assert!(
            reemit.success() && reemit.diagnostics.is_empty(),
            "{locale} → en reemit failed or warned: {:?}",
            reemit
                .diagnostics
                .iter()
                .map(|d| (d.diagnostic_id, d.code, &d.args))
                .collect::<Vec<_>>()
        );
        let canonical_en = reemit.output.expect("reemit output").code;

        (type_table_shape, entry_json, canonical_en)
    };

    let (en_types, en_entry, en_reemit) = analyze_locale("en");
    let all_locales = crate::locale::installed_locale_registry().all_ids();
    assert_eq!(all_locales.len(), 14, "expected all 14 installed locales");

    for locale in all_locales {
        if locale == "en" {
            continue;
        }
        let (types_shape, entry_json, reemit_code) = analyze_locale(locale);
        assert_eq!(
            types_shape.len(),
            en_types.len(),
            "{locale} HIR type-table length drifted from en ({} vs {}): dropped Sink conformance?",
            types_shape.len(),
            en_types.len()
        );
        assert_eq!(types_shape, en_types, "{locale} HIR type-table shape drifted from en");
        assert_eq!(entry_json, en_entry, "{locale} normalized HIR entry block drifted from en");
        assert_eq!(reemit_code, en_reemit, "{locale} canonical English re-emission drifted from en");
    }
}

#[test]
fn format_locale_pack_load_error_lists_validation_issues() {
    let err = LocalePack::from_toml_str(DEMO_LA_FRAGMENT).expect_err("full loader fails");
    let rendered = format_locale_pack_load_error(&err);
    assert!(rendered.contains("EmptyLlm"), "got {rendered}");
}

/// The parser's item-list separator issues (`ItemListMissingSeparator`,
/// `ItemListTrailingComma`) are live at every list site; a pack without a
/// row renders a missing-row marker. Every installed pack owns both rows and
/// renders without that marker.
#[test]
fn item_list_separator_issue_rows_exist_in_every_installed_pack() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for id in [
            DiagnosticId::ItemListMissingSeparator,
            DiagnosticId::ItemListTrailingComma,
        ] {
            let flat_code = id.code();
            assert!(
                owned.diagnostics.contains_key(flat_code),
                "{locale} must own {flat_code} ({id:?})"
            );
        }
        let diagnostic = parse_diagnostic(
            DiagnosticId::ItemListMissingSeparator,
            ParseErrorKind::Expected,
            vec![
                diagnostic_arg("family", "item_list"),
                diagnostic_arg("position", "call_arguments"),
            ],
        );
        let rendered = installed_pack(locale)
            .render_diagnostic_text(&diagnostic)
            .unwrap_or_else(|err| panic!("{locale} template should render: {err:?}"))
            .unwrap_or_else(|| panic!("{locale} ItemListMissingSeparator row should exist"));
        assert!(
            !rendered.message.contains("locale pack missing row"),
            "{locale}: {}",
            rendered.message
        );
    }
}

/// The 14 frontend review issue rows are owned and rendered by
/// every installed pack. The shrink-only absent-row budget gate counts missing
/// rows, so it would accept a pack that deletes one of these and adds an
/// unrelated row elsewhere; name each row here so a deletion fails by name.
#[test]
fn installed_packs_render_frontend_review_issue_rows() {
    const ROWS: &[DiagnosticId] = &[
        DiagnosticId::EmptyRegexLiteral,
        DiagnosticId::UnterminatedRegexLiteral,
        DiagnosticId::ConversionFailureChannelValueRequired,
        DiagnosticId::ExpectedIdentifier,
        DiagnosticId::ExpectedStringLiteral,
        DiagnosticId::ExpectedMutabilityKeyword,
        DiagnosticId::AwaitBindingRequiresName,
        DiagnosticId::ExpectedMethodDeclaration,
        DiagnosticId::ExpectedPraeparaHook,
        DiagnosticId::ExpectedLaneValue,
        DiagnosticId::ExpectedWriteKeyword,
        DiagnosticId::ExpectedMainKeyword,
        DiagnosticId::EnumMemberValueNumber,
        DiagnosticId::EnumMemberValue,
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for &id in ROWS {
            let code = id.code();
            let row = diagnostic_row(&owned, id).unwrap_or_else(|| panic!("{locale} must own {code} ({id:?})"));
            assert!(
                !row.message.trim().is_empty(),
                "{locale} {code} ({id:?}) message must not be empty"
            );
            assert!(
                row.help
                    .as_deref()
                    .is_some_and(|help| !help.trim().is_empty()),
                "{locale} {code} ({id:?}) help must not be empty"
            );
            let diagnostic = diagnostic_with_id(id, vec![]);
            let rendered = installed_pack(locale)
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {code} ({id:?}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {code} row should exist"));
            assert!(
                !rendered.message.contains("locale pack missing row"),
                "{locale} {code} ({id:?}): {}",
                rendered.message
            );
        }
    }
}

/// The float-overflow/underflow rows and the conversion-signature row
/// (corpus coverage I3, batch 1) are owned and rendered by every installed
/// pack. The absent-row budget gate counts missing rows, so it would accept a
/// pack that deletes one of these and adds an unrelated row elsewhere; name each
/// row here so a deletion fails by name.
#[test]
fn installed_packs_render_lex002_float_and_sem008_conversion_signature_rows() {
    const ROWS: &[DiagnosticId] = &[
        DiagnosticId::FloatOverflow,
        DiagnosticId::FloatUnderflow,
        DiagnosticId::ConversionSignature,
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for &id in ROWS {
            let code = id.code();
            let row = diagnostic_row(&owned, id).unwrap_or_else(|| panic!("{locale} must own {code} ({id:?})"));
            assert!(
                !row.message.trim().is_empty(),
                "{locale} {code} ({id:?}) message must not be empty"
            );
            assert!(
                row.help
                    .as_deref()
                    .is_some_and(|help| !help.trim().is_empty()),
                "{locale} {code} ({id:?}) help must not be empty"
            );
            let diagnostic = diagnostic_with_id(id, vec![]);
            let rendered = installed_pack(locale)
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {code} ({id:?}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {code} row should exist"));
            assert!(
                !rendered.message.contains("locale pack missing row"),
                "{locale} {code} ({id:?}): {}",
                rendered.message
            );
            assert!(
                !rendered
                    .message
                    .contains("locale pack template missing placeholder")
                    && !rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains("locale pack template missing placeholder")),
                "{locale} {code} ({id:?}) must not miss a template placeholder: {} / {:?}",
                rendered.message,
                rendered.help
            );
        }
    }
}

/// The four rows for the copy-in operator, duplicate tuple element labels,
/// named `implements` slots and imported field names (corpus coverage I3,
/// batch 2) are owned and rendered by every installed pack, with the
/// placeholders each template names. The absent-row budget gate counts missing
/// rows, so it would accept a pack that deletes one of these and adds an
/// unrelated row elsewhere; name each row here so a deletion fails by name.
#[test]
fn installed_packs_render_parse001_copy_duplicate_implements_import_rows() {
    const ROWS: &[(DiagnosticId, &[(&str, &str)])] = &[
        (DiagnosticId::CopyIntoValueExpected, &[("operator", "⇇")]),
        (DiagnosticId::DuplicateTupleElementLabel, &[("label", "a")]),
        (DiagnosticId::ImplementsSlotRequiresName, &[]),
        (DiagnosticId::ImportFieldName, &[("expected", "identifier")]),
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for &(id, args) in ROWS {
            let code = id.code();
            let row = diagnostic_row(&owned, id).unwrap_or_else(|| panic!("{locale} must own {code} ({id:?})"));
            assert!(
                !row.message.trim().is_empty(),
                "{locale} {code} ({id:?}) message must not be empty"
            );
            assert!(
                row.help
                    .as_deref()
                    .is_some_and(|help| !help.trim().is_empty()),
                "{locale} {code} ({id:?}) help must not be empty"
            );
            let diagnostic_args: Vec<_> = args
                .iter()
                .map(|(name, value)| diagnostic_arg(name, *value))
                .collect();
            let diagnostic = parse_diagnostic(id, ParseErrorKind::Expected, diagnostic_args);
            let rendered = installed_pack(locale)
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {code} ({id:?}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {code} row should exist"));
            assert!(
                !rendered.message.contains("locale pack missing row"),
                "{locale} {code} ({id:?}): {}",
                rendered.message
            );
            assert!(
                !rendered
                    .message
                    .contains("locale pack template missing placeholder")
                    && !rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains("locale pack template missing placeholder")),
                "{locale} {code} ({id:?}) must not miss a template placeholder: {} / {:?}",
                rendered.message,
                rendered.help
            );
        }
    }
}

/// The four rows for annotation field names, the label/bind-operator
/// distinction, labeled actuals at non-template calls and labeled spreads
/// (corpus coverage I3, batch 3) are owned and rendered by every installed
/// pack, with the placeholders each template names. The absent-row budget gate
/// counts missing rows, so it would accept a pack that deletes one of these and
/// adds an unrelated row elsewhere; name each row here so a deletion fails by
/// name.
#[test]
fn installed_packs_render_parse001_annotation_label_spread_rows() {
    const ROWS: &[(DiagnosticId, &[(&str, &str)])] = &[
        (DiagnosticId::AnnotationFieldName, &[("expected", "identifier")]),
        (
            DiagnosticId::LabelBindDistinction,
            &[("label", "key"), ("label_operator", ":"), ("binding_operator", "=")],
        ),
        (DiagnosticId::ParseLabeledActualNotTemplateCall, &[("label", "key")]),
        (DiagnosticId::LabeledActualSpreadUnsupported, &[]),
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for &(id, args) in ROWS {
            let code = id.code();
            let row = diagnostic_row(&owned, id).unwrap_or_else(|| panic!("{locale} must own {code} ({id:?})"));
            assert!(
                !row.message.trim().is_empty(),
                "{locale} {code} ({id:?}) message must not be empty"
            );
            assert!(
                row.help
                    .as_deref()
                    .is_some_and(|help| !help.trim().is_empty()),
                "{locale} {code} ({id:?}) help must not be empty"
            );
            let diagnostic_args: Vec<_> = args
                .iter()
                .map(|(name, value)| diagnostic_arg(name, *value))
                .collect();
            let diagnostic = parse_diagnostic(id, ParseErrorKind::Expected, diagnostic_args);
            let rendered = installed_pack(locale)
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {code} ({id:?}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {code} row should exist"));
            assert!(
                !rendered.message.contains("locale pack missing row"),
                "{locale} {code} ({id:?}): {}",
                rendered.message
            );
            assert!(
                !rendered
                    .message
                    .contains("locale pack template missing placeholder")
                    && !rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains("locale pack template missing placeholder")),
                "{locale} {code} ({id:?}) must not miss a template placeholder: {} / {:?}",
                rendered.message,
                rendered.help
            );
        }
    }
}

/// The five braced import record field names are reader-pack keyword rows in
/// every installed pack (`ex`, `visibilitas`, `nomen`, `ut`, `omnia`), the
/// parser resolves them through the pack, and every PARSE050 row that names a
/// field renders the pack's own words.
#[test]
fn installed_packs_own_the_import_record_field_words() {
    const FIELDS: [&str; 5] = ["ex", "visibilitas", "nomen", "ut", "omnia"];
    const EN: [&str; 5] = ["from", "visibility", "name", "as", "all"];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        let owned = owned_pack(locale);
        let words: Vec<&str> = FIELDS
            .iter()
            .map(|key| {
                owned
                    .keywords
                    .get(*key)
                    .unwrap_or_else(|| panic!("{locale} must own the [keywords] row {key}"))
                    .canonical
                    .as_str()
            })
            .collect();
        if locale == "en" {
            assert_eq!(words, EN);
        }
        if locale == "la" {
            assert_eq!(words, FIELDS);
        }

        let record = format!(
            "{import} {{ {ex} = \"norma:text\", {visibilitas} = {publica}, {nomen} = text, {ut} = t }}\n",
            import = owned.keywords["importa"].canonical,
            ex = words[0],
            visibilitas = words[1],
            publica = owned.keywords["publica"].canonical,
            nomen = words[2],
            ut = words[3],
        );
        let accepted = parse(lex_with_locale_pack(&record, &pack));
        assert!(accepted.errors.is_empty(), "{locale}: {record:?}: {:?}", accepted.errors);

        // Every import-record diagnostic row that names a field renders the pack's own words.
        for id in [
            DiagnosticId::UnknownImportField,
            DiagnosticId::MissingImportSource,
            DiagnosticId::MixedWildcardAndNamedImport,
            DiagnosticId::InvalidImportVisibility,
            DiagnosticId::ImportNameInferenceFailed,
        ] {
            let diagnostic = parse_diagnostic(id, ParseErrorKind::ImportInvalid, vec![diagnostic_arg("path", "p")]);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {} ({id:?}) should render: {err:?}", id.code()))
                .unwrap_or_else(|| panic!("{locale} {} ({id:?}) row should exist", id.code()));
            let text = format!("{} {}", rendered.message, rendered.help.unwrap_or_default());
            if locale == "en" {
                for latin in FIELDS.iter().chain(["publica", "privata"].iter()) {
                    assert!(
                        !text
                            .split(|c: char| !c.is_alphanumeric())
                            .any(|word| word == *latin),
                        "en {} ({id:?}) must not quote the Latin {latin}: {text}",
                        id.code()
                    );
                }
            }
        }
    }

    // A Latin field word in an en record is refused by name; the en word is not.
    let en = installed_pack("en");
    let refused = parse(lex_with_locale_pack("import { ex = \"norma:text\" }\n", &en));
    assert!(
        refused.errors.iter().any(|error| {
            error.kind == ParseErrorKind::ImportInvalid
                && error.diagnostic_id == Some(DiagnosticId::WrongLocaleImportField)
                && error
                    .args
                    .iter()
                    .any(|arg| arg.name == "expected" && arg.value == "from")
        }),
        "{:?}",
        refused.errors
    );
    let diagnostic = Diagnostic::from_parse_error("parser.fab", "import { ex = \"norma:text\" }\n", &refused.errors[0]);
    let rendered = en
        .render_diagnostic_text(&diagnostic)
        .expect("wrong_locale_import_field renders")
        .expect("wrong_locale_import_field row");
    assert_eq!(rendered.help.as_deref(), Some("use `from` for this file's reader locale"));
}

/// PARSE050 `import_privata_removed` names the removed marker and the
/// re-export keyword through the pack's own `[keywords]` rows: en says
/// `private`/`public`, la says `privata`/`publica`, and the packs that own
/// the row name their own words. The parser passes no `keyword` argument,
/// so the pack rows own the words.
#[test]
fn import_private_removed_names_the_pack_marker_words() {
    for locale in ["en", "la", "hi", "th-TH"] {
        let pack = installed_pack(locale);
        let owned = owned_pack(locale);
        let marker = owned
            .keywords
            .get("privata")
            .unwrap_or_else(|| panic!("{locale} must own the [keywords] row privata"))
            .canonical
            .clone();
        let reexport = owned
            .keywords
            .get("publica")
            .unwrap_or_else(|| panic!("{locale} must own the [keywords] row publica"))
            .canonical
            .clone();
        let diagnostic = parse_diagnostic(DiagnosticId::ImportPrivateRemoved, ParseErrorKind::ImportInvalid, vec![]);
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .unwrap_or_else(|err| panic!("{locale} ImportPrivateRemoved should render: {err:?}"))
            .unwrap_or_else(|| panic!("{locale} ImportPrivateRemoved row should exist"));
        let text = format!("{} {}", rendered.message, rendered.help.unwrap_or_default());
        assert!(text.contains(&marker), "{locale} must name the marker {marker}: {text}");
        assert!(text.contains(&reexport), "{locale} must name {reexport}: {text}");
        if locale == "en" {
            for latin in ["publica", "privata"] {
                assert!(
                    !text
                        .split(|c: char| !c.is_alphanumeric())
                        .any(|word| word == latin),
                    "en PARSE050.import_privata_removed must not quote the Latin {latin}: {text}"
                );
            }
        }
    }
}

/// The three `ratio`/`promissum` type-syntax rows and the PARSE002
/// declaration-block comma row (corpus coverage I3, batch 4) are owned and
/// rendered by every installed pack, with the placeholders each template names.
/// The absent-row budget gate counts missing rows, so it would accept a pack
/// that deletes one of these and adds an unrelated row elsewhere; name each row
/// here so a deletion fails by name.
///
/// `promissum_alternate_uses_exit_arrow` is emitted with
/// `ParseErrorKind::TypeInvalid` (`crates/radix-parser/src/types.rs:399`), which
/// `catalog_syntax::parse_spec` maps to PARSE040 — not PARSE001. The renderer
/// looks a row up by the diagnostic's code, so the row is owned under PARSE040.
#[test]
fn installed_packs_render_parse001_record_and_parse002_declaration_block_comma_rows() {
    const ROWS: &[(ParseErrorKind, DiagnosticId, &str, &[(&str, &str)])] = &[
        (
            ParseErrorKind::Expected,
            DiagnosticId::RatioFieldListHoleNotSole,
            "ratio_field_list_hole_not_sole",
            &[],
        ),
        (
            ParseErrorKind::Expected,
            DiagnosticId::RatioTypeArgLabelRequired,
            "ratio_type_arg_label_required",
            &[],
        ),
        (
            ParseErrorKind::TypeInvalid,
            DiagnosticId::PromiseAlternateUsesExitArrow,
            "promissum_alternate_uses_exit_arrow",
            &[],
        ),
        (
            ParseErrorKind::Unexpected,
            DiagnosticId::DeclarationBlockComma,
            "declaration_block_comma",
            &[("family", "declaration_block"), ("position", "field")],
        ),
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for &(kind, id, issue, args) in ROWS {
            let flat_code = id.code();
            let row = owned
                .diagnostics
                .get(flat_code)
                .unwrap_or_else(|| panic!("{locale} must own {flat_code} ({issue})"));
            assert!(
                !row.message.trim().is_empty(),
                "{locale} {flat_code} ({issue}) message must not be empty"
            );
            assert!(
                row.help
                    .as_deref()
                    .is_some_and(|help| !help.trim().is_empty()),
                "{locale} {flat_code} ({issue}) help must not be empty"
            );
            let diagnostic_args: Vec<_> = args
                .iter()
                .map(|(name, value)| diagnostic_arg(name, *value))
                .collect();
            let diagnostic = parse_diagnostic(id, kind, diagnostic_args);
            assert_eq!(
                diagnostic.diagnostic_id,
                Some(id),
                "{locale} {flat_code} ({issue}) emission DiagnosticId must match"
            );
            assert_eq!(
                diagnostic.code,
                Some(flat_code),
                "{locale} {flat_code} ({issue}) emission code must match the owned row"
            );
            let rendered = installed_pack(locale)
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {flat_code} ({issue}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {flat_code} row should exist"));
            assert!(
                !rendered.message.contains("locale pack missing row"),
                "{locale} {flat_code} ({issue}): {}",
                rendered.message
            );
            assert!(
                !rendered
                    .message
                    .contains("locale pack template missing placeholder")
                    && !rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains("locale pack template missing placeholder")),
                "{locale} {flat_code} ({issue}) must not miss a template placeholder: {} / {:?}",
                rendered.message,
                rendered.help
            );
        }
    }
}

/// The four PARSE002 range/overflow rows (corpus coverage I3, batch 5) are
/// owned and rendered by every installed pack, with the placeholders each
/// template names. The absent-row budget gate counts missing rows, so it would
/// accept a pack that deletes one of these and adds an unrelated row elsewhere;
/// name each row here so a deletion fails by name.
#[test]
fn installed_packs_render_parse002_range_and_json_rows() {
    const ROWS: &[(DiagnosticId, &str, &[(&str, &str)])] = &[
        (DiagnosticId::EnumValueOutOfRange, "enum_value_out_of_range", &[]),
        (DiagnosticId::ExitValueOutOfRange, "exitus_value_out_of_range", &[]),
        (DiagnosticId::JsonIntegerOverflow, "json_integer_overflow", &[]),
        (
            DiagnosticId::TestModifierIntegerOutOfRange,
            "test_modifier_integer_out_of_range",
            &[("modifier", "repete")],
        ),
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for &(id, issue, args) in ROWS {
            let flat_code = id.code();
            let row = owned
                .diagnostics
                .get(flat_code)
                .unwrap_or_else(|| panic!("{locale} must own {flat_code} ({issue})"));
            assert!(
                !row.message.trim().is_empty(),
                "{locale} {flat_code} ({issue}) message must not be empty"
            );
            assert!(
                row.help
                    .as_deref()
                    .is_some_and(|help| !help.trim().is_empty()),
                "{locale} {flat_code} ({issue}) help must not be empty"
            );
            let diagnostic_args: Vec<_> = args
                .iter()
                .map(|(name, value)| diagnostic_arg(name, *value))
                .collect();
            let diagnostic = parse_diagnostic(id, ParseErrorKind::Unexpected, diagnostic_args);
            assert_eq!(
                diagnostic.diagnostic_id,
                Some(id),
                "{locale} {flat_code} ({issue}) emission DiagnosticId must match"
            );
            assert_eq!(
                diagnostic.code,
                Some(flat_code),
                "{locale} {flat_code} ({issue}) emission code must match the owned row"
            );
            let rendered = installed_pack(locale)
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {flat_code} ({issue}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {flat_code} row should exist"));
            assert!(
                !rendered.message.contains("locale pack missing row"),
                "{locale} {flat_code} ({issue}): {}",
                rendered.message
            );
            assert!(
                !rendered
                    .message
                    .contains("locale pack template missing placeholder")
                    && !rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains("locale pack template missing placeholder")),
                "{locale} {flat_code} ({issue}) must not miss a template placeholder: {} / {:?}",
                rendered.message,
                rendered.help
            );
        }
    }
}

/// The two `@ nucleum` rows and the two parser-budget rows (corpus coverage I3,
/// batch 6) are owned and rendered by every installed pack, with the
/// placeholders each template names. The absent-row budget gate counts missing
/// rows, so it would accept a pack that deletes one of these and adds an
/// unrelated row elsewhere; name each row here so a deletion fails by name.
///
/// `nesting_too_deep` is emitted under the grammar area of the nesting site, so
/// the same slug is owned under PARSE020, PARSE030 and PARSE040; this test
/// names only the PARSE020 statement-area row.
#[test]
fn installed_packs_render_parse018_kernel_and_depth_rows() {
    const ROWS: &[(ParseErrorKind, DiagnosticId, &str, &[(&str, &str)])] = &[
        (
            ParseErrorKind::AnnotationInvalid,
            DiagnosticId::DuplicateKernel,
            "duplicate_nucleum",
            &[],
        ),
        (
            ParseErrorKind::AnnotationInvalid,
            DiagnosticId::KernelFragmentModeRetired,
            "nucleum_fragment_mode_retired",
            &[("keyword", "fragment")],
        ),
        (
            ParseErrorKind::StatementInvalid,
            DiagnosticId::ParseNestingTooDeep,
            "nesting_too_deep",
            &[("limit", "256")],
        ),
        (
            ParseErrorKind::ExpressionInvalid,
            DiagnosticId::ExpressionTooLong,
            "expression_too_long",
            &[("limit", "256")],
        ),
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for &(kind, id, issue, args) in ROWS {
            let flat_code = id.code();
            let row = owned
                .diagnostics
                .get(flat_code)
                .unwrap_or_else(|| panic!("{locale} must own {flat_code} ({issue})"));
            assert!(
                !row.message.trim().is_empty(),
                "{locale} {flat_code} ({issue}) message must not be empty"
            );
            assert!(
                row.help
                    .as_deref()
                    .is_some_and(|help| !help.trim().is_empty()),
                "{locale} {flat_code} ({issue}) help must not be empty"
            );
            let diagnostic_args: Vec<_> = args
                .iter()
                .map(|(name, value)| diagnostic_arg(name, *value))
                .collect();
            let diagnostic = parse_diagnostic(id, kind, diagnostic_args);
            assert_eq!(
                diagnostic.diagnostic_id,
                Some(id),
                "{locale} {flat_code} ({issue}) emission DiagnosticId must match"
            );
            assert_eq!(
                diagnostic.code,
                Some(flat_code),
                "{locale} {flat_code} ({issue}) emission code must match the owned row"
            );
            let rendered = installed_pack(locale)
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {flat_code} ({issue}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {flat_code} row should exist"));
            assert!(
                !rendered.message.contains("locale pack missing row"),
                "{locale} {flat_code} ({issue}): {}",
                rendered.message
            );
            assert!(
                !rendered
                    .message
                    .contains("locale pack template missing placeholder")
                    && !rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains("locale pack template missing placeholder")),
                "{locale} {flat_code} ({issue}) must not miss a template placeholder: {} / {:?}",
                rendered.message,
                rendered.help
            );
        }
    }
}

/// The PARSE030/PARSE040 depth rows and the two union-hole rows (corpus
/// coverage I3, batch 7) are owned and rendered by every installed pack, with
/// the placeholders each template names. The absent-row budget gate counts
/// missing rows, so it would accept a pack that deletes one of these and adds
/// an unrelated row elsewhere; name each row here so a deletion fails by name.
///
/// `nesting_too_deep` is emitted under the grammar area of the nesting site, so
/// the same slug is owned under PARSE020, PARSE030 and PARSE040; this test
/// names only the expression-area PARSE030 row and the type-area PARSE040 row.
#[test]
fn installed_packs_render_parse030_parse040_depth_and_union_hole_rows() {
    const ROWS: &[(ParseErrorKind, DiagnosticId, &str, &[(&str, &str)])] = &[
        (
            ParseErrorKind::ExpressionInvalid,
            DiagnosticId::ParseNestingTooDeep030,
            "nesting_too_deep",
            &[("limit", "256")],
        ),
        (
            ParseErrorKind::TypeInvalid,
            DiagnosticId::ParseNestingTooDeep040,
            "nesting_too_deep",
            &[("limit", "256")],
        ),
        (
            ParseErrorKind::TypeInvalid,
            DiagnosticId::UnexpectedCapAfterUnionHole,
            "unexpected_cap_after_union_hole",
            &[],
        ),
        (
            ParseErrorKind::TypeInvalid,
            DiagnosticId::UnexpectedCupAfterUnionHole,
            "unexpected_cup_after_union_hole",
            &[],
        ),
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for &(kind, id, issue, args) in ROWS {
            let flat_code = id.code();
            let row = owned
                .diagnostics
                .get(flat_code)
                .unwrap_or_else(|| panic!("{locale} must own {flat_code} ({issue})"));
            assert!(
                !row.message.trim().is_empty(),
                "{locale} {flat_code} ({issue}) message must not be empty"
            );
            assert!(
                row.help
                    .as_deref()
                    .is_some_and(|help| !help.trim().is_empty()),
                "{locale} {flat_code} ({issue}) help must not be empty"
            );
            let diagnostic_args: Vec<_> = args
                .iter()
                .map(|(name, value)| diagnostic_arg(name, *value))
                .collect();
            let diagnostic = parse_diagnostic(id, kind, diagnostic_args);
            assert_eq!(
                diagnostic.diagnostic_id,
                Some(id),
                "{locale} {flat_code} ({issue}) emission DiagnosticId must match"
            );
            assert_eq!(
                diagnostic.code,
                Some(flat_code),
                "{locale} {flat_code} ({issue}) emission code must match the owned row"
            );
            let rendered = installed_pack(locale)
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {flat_code} ({issue}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {flat_code} row should exist"));
            assert!(
                !rendered.message.contains("locale pack missing row"),
                "{locale} {flat_code} ({issue}): {}",
                rendered.message
            );
            assert!(
                !rendered
                    .message
                    .contains("locale pack template missing placeholder")
                    && !rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains("locale pack template missing placeholder")),
                "{locale} {flat_code} ({issue}) must not miss a template placeholder: {} / {:?}",
                rendered.message,
                rendered.help
            );
        }
    }
}

/// Assert every installed pack owns `id` and renders it with its own
/// spellings of the named keyword identities.
fn assert_every_installed_pack_renders_issue(kind: ParseErrorKind, id: DiagnosticId, keywords: &[&str]) {
    let code = id.code();
    for locale in crate::locale::installed_locale_registry().all_ids() {
        assert_diagnostic_template(&owned_pack(locale), id);
        let pack = installed_pack(locale);
        let diagnostic = parse_diagnostic(id, kind, vec![]);
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .unwrap_or_else(|err| panic!("{locale} template should render: {err:?}"))
            .unwrap_or_else(|| panic!("{locale} {code} ({id:?}) row should exist"));
        assert!(!rendered.message.contains("missing row"), "{locale}: {}", rendered.message);
        for keyword in keywords {
            let spelling = &pack.keywords.get(*keyword).expect("keyword row").canonical;
            assert!(
                rendered.message.contains(spelling.as_str())
                    || rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains(spelling.as_str())),
                "{locale} {code} ({id:?}) must name `{spelling}`: {}",
                rendered.message
            );
        }
    }
}

/// A comma between `discerne` subjects reports `MatchSubjectCommaRetired`
/// and names the pack's own `cum`.
#[test]
fn every_installed_pack_renders_match_subject_comma_retired() {
    assert_every_installed_pack_renders_issue(
        ParseErrorKind::StatementInvalid,
        DiagnosticId::MatchSubjectCommaRetired,
        &["discerne", "cum"],
    );
}

/// A `discerne` subject that is not a name or member path reports
/// `MatchSubjectNotPath` in every pack.
#[test]
fn every_installed_pack_renders_match_subject_not_path() {
    assert_every_installed_pack_renders_issue(
        ParseErrorKind::StatementInvalid,
        DiagnosticId::MatchSubjectNotPath,
        &["discerne"],
    );
}

/// A comma between arm patterns reports `MatchPatternCommaRetired` and names
/// the pack's own `cum`.
#[test]
fn every_installed_pack_renders_match_pattern_comma_retired() {
    assert_every_installed_pack_renders_issue(
        ParseErrorKind::PatternInvalid,
        DiagnosticId::MatchPatternCommaRetired,
        &["casu", "cum"],
    );
}

// ---------------------------------------------------------------------------
// Translated-pack rows must not ship English text (prior work, R12).
//
// The key-set completeness tests above prove a row EXISTS in each pack; they
// cannot see a row whose text was copied from `en` unchanged, and two rulings
// of 2026-10-13 lean on that distinction. The two tests below close the gap:
// every diagnostics text field of a translated pack that still equals the
// `en` text must carry an exemption in its pack's `locale/identical-to-en/<pack>.toml`, and
// every exemption must still be live. `la` is deliberately outside the gate:
// it is the canonical Latin pack whose issue rows were English before the R12
// range, so its rows are fallback data, not translation debt.
// ---------------------------------------------------------------------------
