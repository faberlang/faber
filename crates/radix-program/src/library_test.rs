use super::*;
use radix_module::program::program_declaration_surface;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

fn temp_root(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "radix-program-library-{label}-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    ));
    fs::create_dir_all(&path).expect("mkdir");
    path
}

// ── specifier shape ────────────────────────────────────────────────────────

#[test]
fn resolve_returns_none_for_non_provider_specifiers() {
    let resolver = LibraryResolver::with_optional_home(None);
    assert!(matches!(resolver.resolve("./lib"), Ok(None)));
    assert!(matches!(resolver.resolve("../lib"), Ok(None)));
    assert!(matches!(resolver.resolve("plain/module"), Ok(None)));
}

#[test]
fn resolve_rejects_old_builtin_norma_slash_forms() {
    let resolver = LibraryResolver::with_optional_home(None);
    let err = resolver
        .resolve("norma/json")
        .expect_err("norma slash must be rejected");
    assert!(matches!(
        err,
        LibraryResolveError::OldBuiltinNormaSpecifier { replacement, .. }
            if replacement == "norma:json"
    ));
}

#[test]
fn resolve_rejects_malformed_provider_specifiers() {
    let resolver = LibraryResolver::with_optional_home(None);
    for (specifier, reason) in [
        (":mod", "provider segment must not be empty"),
        (
            "bad provider:mod",
            "provider segment must contain only ASCII letters, numbers, underscore, or hyphen",
        ),
        ("prov:", "module path segment must not be empty"),
        (
            "prov:a:b",
            "library specifier must contain exactly one provider separator",
        ),
        (
            "prov:a/../b",
            "module path must not contain empty, dot, or dot-dot segments",
        ),
    ] {
        let err = resolver.resolve(specifier).expect_err(specifier);
        assert!(
            matches!(&err, LibraryResolveError::ProviderSpecifierInvalid { specifier: s, reason: r } if s == specifier && r == reason),
            "unexpected error for {specifier}: {err:?}"
        );
    }
}

// ── home / provider resolution ─────────────────────────────────────────────

#[test]
fn resolve_missing_library_home_when_no_home() {
    let resolver = LibraryResolver::with_optional_home(None);
    let err = resolver.resolve("prov:mod").expect_err("no home must fail");
    assert!(matches!(
        err,
        LibraryResolveError::LibraryHomeMissing {
            hint,
            embedded_cache_error: None,
            ..
        } if hint.contains("--library-home")
    ));
}

#[test]
fn resolve_norma_reports_embedded_cache_error_when_home_unset() {
    let cache_dir = PathBuf::from("/tmp/ro-home/.cache/faber");
    let resolver = LibraryResolver::with_optional_home(None)
        .without_in_tree_home()
        .with_embedded_cache_error(Some(EmbeddedCacheError {
            cache_dir: cache_dir.clone(),
            error: "Permission denied (os error 13)".to_owned(),
        }));
    let err = resolver
        .resolve("norma:console")
        .expect_err("unwritable embedded cache without fallback must fail");
    match err {
        LibraryResolveError::LibraryHomeMissing {
            specifier,
            hint,
            embedded_cache_error,
        } => {
            assert_eq!(specifier, "norma:console");
            assert_eq!(
                embedded_cache_error,
                Some(EmbeddedCacheError {
                    cache_dir,
                    error: "Permission denied (os error 13)".to_owned(),
                })
            );
            assert!(hint.contains("ro-home/.cache/faber"), "hint: {hint}");
            assert!(hint.contains("Permission denied"), "hint: {hint}");
            assert!(hint.contains("XDG_CACHE_HOME"), "hint: {hint}");
        }
        other => panic!("expected LibraryHomeMissing, got {other:?}"),
    }
}

#[test]
fn resolve_norma_reports_embedded_cache_error_when_primary_home_lacks_norma() {
    let root = temp_root("embedded-cache-error-primary");
    let cache_dir = root.join("ro-home/.cache/faber");
    let resolver = LibraryResolver::new(&root)
        .without_in_tree_home()
        .with_embedded_cache_error(Some(EmbeddedCacheError {
            cache_dir: cache_dir.clone(),
            error: "Permission denied (os error 13)".to_owned(),
        }));
    let norma_err = resolver
        .resolve("norma:console")
        .expect_err("missing norma with embedded cache error must report LibraryHomeMissing");
    assert!(matches!(
        norma_err,
        LibraryResolveError::LibraryHomeMissing {
            specifier,
            embedded_cache_error: Some(ref err),
            ..
        } if specifier == "norma:console" && err.cache_dir == cache_dir
    ));

    let other_err = resolver
        .resolve("other:mod")
        .expect_err("non-norma provider with configured home must still report ProviderUnknown");
    assert!(matches!(
        other_err,
        LibraryResolveError::ProviderUnknown { provider, .. } if provider == "other"
    ));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn configured_home_wins_after_embedded_cache_failure_for_norma_and_other_providers() {
    let root = temp_root("configured-cache-error");
    for provider in ["norma", "other"] {
        let source = root.join(provider).join("src");
        fs::create_dir_all(&source).expect("create source root");
        fs::write(source.join("console.fab"), "configured\n").expect("write module");
    }
    let resolver =
        LibraryResolver::new(&root).with_embedded_cache_error(Some(EmbeddedCacheError {
            cache_dir: root.join("unwritable"),
            error: "Permission denied".to_owned(),
        }));
    for provider in ["norma", "other"] {
        let module = resolver
            .resolve(&format!("{provider}:console"))
            .expect("resolve configured provider")
            .expect("provider module");
        assert_eq!(
            module.interface_path,
            root.join(provider).join("src/console.fab")
        );
    }
    fs::remove_dir_all(root).expect("remove test root");
}

#[test]
fn resolve_non_norma_ignores_embedded_cache_error() {
    // A recorded embedded-cache error must not suppress in-tree resolution or
    // mislabel a missing non-norma home: `gradus` is not in-tree here, so it
    // reports the plain --library-home hint with no cache error attached.
    let resolver = LibraryResolver::with_optional_home(None).with_embedded_cache_error(Some(
        EmbeddedCacheError {
            cache_dir: PathBuf::from("/tmp/ro-home/.cache/faber"),
            error: "Permission denied (os error 13)".to_owned(),
        },
    ));
    let err = resolver
        .resolve("gradus:tensor")
        .expect_err("missing non-norma provider must fail");
    match err {
        LibraryResolveError::LibraryHomeMissing {
            hint,
            embedded_cache_error,
            ..
        } => {
            assert_eq!(embedded_cache_error, None, "hint: {hint}");
            assert!(hint.contains("--library-home"), "hint: {hint}");
            assert!(!hint.contains("XDG_CACHE_HOME"), "hint: {hint}");
            assert!(!hint.contains(".cache/faber"), "hint: {hint}");
        }
        LibraryResolveError::ProviderUnknown { provider, .. } => {
            // In-tree home exists but lacks this provider: still no cache blame.
            assert_eq!(provider, "gradus");
        }
        other => panic!("expected LibraryHomeMissing/ProviderUnknown, got {other:?}"),
    }
}

#[test]
fn norma_fallback_home_is_searched_only_for_norma() {
    let root = temp_root("norma-fallback");
    let primary = root.join("primary");
    let fallback = root.join("fallback");
    let provider = format!("fallback_probe_{}", std::process::id());
    fs::create_dir_all(fallback.join("norma/src")).expect("create fallback norma");
    fs::write(fallback.join("norma/src/fs.fab"), "norma fallback\n").expect("write norma");
    fs::create_dir_all(fallback.join(&provider).join("src")).expect("create other provider");
    fs::write(
        fallback.join(&provider).join("src/mod.fab"),
        "other provider\n",
    )
    .expect("write other provider module");

    let resolver = LibraryResolver::new(&primary).with_norma_fallback_home(Some(fallback.clone()));
    let norma = resolver
        .resolve("norma:fs")
        .expect("resolve Norma fallback")
        .expect("Norma provider");
    assert_eq!(norma.interface_path, fallback.join("norma/src/fs.fab"));

    let error = resolver
        .resolve(&format!("{provider}:mod"))
        .expect_err("other providers must not search the Norma fallback");
    assert!(matches!(
        error,
        LibraryResolveError::ProviderUnknown { provider: found, .. } if found == provider
    ));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_unknown_provider_from_empty_home() {
    let root = temp_root("unknown-provider");
    let resolver = LibraryResolver::new(&root);
    let err = resolver
        .resolve("prov:mod")
        .expect_err("empty home must fail");
    assert!(matches!(
        err,
        LibraryResolveError::ProviderUnknown { provider, .. } if provider == "prov"
    ));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_undeclared_provider_when_declarations_exist() {
    let root = temp_root("undeclared-provider");
    let resolver = LibraryResolver::new(&root).with_package_lock(
        BTreeMap::from([("other".to_owned(), "1.0.0".to_owned())]),
        BTreeMap::new(),
    );
    let err = resolver
        .resolve("prov:mod")
        .expect_err("undeclared must fail");
    assert!(matches!(
        err,
        LibraryResolveError::ProviderUndeclared { provider, .. } if provider == "prov"
    ));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_installed_provider_from_home_manifest() {
    let root = temp_root("installed-provider");
    let provider_repo = root.join("prov");
    fs::create_dir_all(provider_repo.join("src")).expect("mkdir src");
    fs::write(
        provider_repo.join("faber.toml"),
        "[package]\nname = \"prov\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[library]\nprovider = \"prov\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"fhir\"]\n",
    )
    .expect("write manifest");
    fs::write(
        provider_repo.join("src/mod.fab"),
        "functio f() → vacuum { tacet }\n",
    )
    .unwrap();

    let resolver = LibraryResolver::new(&root);
    let resolved = resolver
        .resolve("prov:mod")
        .expect("resolve")
        .expect("provider must resolve");
    assert_eq!(resolved.package, "prov");
    assert_eq!(resolved.module_path, vec!["mod"]);
    assert!(resolved.interface_path.ends_with("prov/src/mod.fab"));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_installed_provider_falls_back_to_src_layout() {
    // A provider repo without a top-level faber.toml but with `src/` still
    // resolves (legacy library-home layout).
    let root = temp_root("src-fallback");
    fs::create_dir_all(root.join("prov/src")).expect("mkdir src");
    fs::write(
        root.join("prov/src/mod.fab"),
        "functio f() → vacuum { tacet }\n",
    )
    .unwrap();

    let resolver = LibraryResolver::new(&root);
    let resolved = resolver
        .resolve("prov:mod")
        .expect("resolve")
        .expect("provider must resolve");
    assert!(resolved.interface_path.ends_with("prov/src/mod.fab"));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_unknown_module_lists_known_modules() {
    let root = temp_root("unknown-module");
    let provider_repo = root.join("prov");
    fs::create_dir_all(provider_repo.join("src")).expect("mkdir src");
    fs::write(
        provider_repo.join("src/known.fab"),
        "functio f() → vacuum { tacet }\n",
    )
    .unwrap();

    let resolver = LibraryResolver::new(&root);
    let err = resolver
        .resolve("prov:missing")
        .expect_err("missing module must fail");
    assert!(matches!(
        err,
        LibraryResolveError::ModuleUnknown { package, known_modules, .. }
            if package == "prov" && known_modules == vec!["known".to_owned()]
    ));
    let _ = fs::remove_dir_all(&root);
}

// ── lock / declared resolution ─────────────────────────────────────────────

#[test]
fn resolve_locked_package_preferred_over_home() {
    let root = temp_root("locked-preferred");
    let interface_root = root.join("pkg/src");
    fs::create_dir_all(&interface_root).expect("mkdir interface");
    fs::write(
        interface_root.join("mod.fab"),
        "functio f() → vacuum { tacet }\n",
    )
    .unwrap();

    let locked = BTreeMap::from([(
        "pkg".to_owned(),
        LockedLibraryPackage {
            name: "pkg".to_owned(),
            version: "1.0.0".to_owned(),
            interface_root: interface_root.clone(),
        },
    )]);
    let resolver = LibraryResolver::new(&root).with_package_lock(BTreeMap::new(), locked);
    let resolved = resolver
        .resolve("pkg:mod")
        .expect("resolve")
        .expect("locked package must resolve");
    assert_eq!(resolved.package, "pkg");
    assert!(resolved.interface_path.ends_with("pkg/src/mod.fab"));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_unknown_module_for_locked_package() {
    let root = temp_root("locked-unknown");
    let interface_root = root.join("pkg/src");
    fs::create_dir_all(&interface_root).expect("mkdir interface");
    fs::write(
        interface_root.join("known.fab"),
        "functio f() → vacuum { tacet }\n",
    )
    .unwrap();

    let locked = BTreeMap::from([(
        "pkg".to_owned(),
        LockedLibraryPackage {
            name: "pkg".to_owned(),
            version: "1.0.0".to_owned(),
            interface_root: interface_root.clone(),
        },
    )]);
    let resolver =
        LibraryResolver::with_optional_home(None).with_package_lock(BTreeMap::new(), locked);
    let err = resolver
        .resolve("pkg:missing")
        .expect_err("missing locked module must fail");
    assert!(matches!(
        err,
        LibraryResolveError::ModuleUnknown { package, known_modules, .. }
            if package == "pkg" && known_modules == vec!["known".to_owned()]
    ));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_declared_but_unlocked_package_is_missing_locked_diagnostic() {
    let resolver = LibraryResolver::with_optional_home(None).with_package_lock(
        BTreeMap::from([("pkg".to_owned(), "2.0.0".to_owned())]),
        BTreeMap::new(),
    );
    let err = resolver
        .resolve("pkg:mod")
        .expect_err("declared without lock must fail");
    assert!(matches!(
        err,
        LibraryResolveError::LockedPackageMissing { provider, version, .. }
            if provider == "pkg" && version.as_deref() == Some("2.0.0")
    ));
}

// ── provider segment validation ────────────────────────────────────────────

#[test]
fn is_valid_provider_segment_accepts_alphanumeric_underscore_hyphen() {
    assert!(is_valid_provider_segment("norma"));
    assert!(is_valid_provider_segment("my-provider_2"));
    assert!(!is_valid_provider_segment(""));
    assert!(!is_valid_provider_segment("bad provider"));
    assert!(!is_valid_provider_segment("bad.provider"));
}

// ── export-visibility resolver (design note) ──────────────────────────────────────

fn library_surfaces_for(
    label: &str,
    source: &str,
) -> (
    BTreeMap<String, VisibilityTier>,
    BTreeMap<String, VisibilityTier>,
) {
    let root = temp_root(label);
    fs::create_dir_all(root.join("norma/src")).expect("mkdir norma");
    fs::write(root.join("norma/src/visibilis.fab"), source).expect("write visibilis.fab");
    let resolver = LibraryResolver::new(&root);
    let module = resolver
        .resolve("norma:visibilis")
        .expect("resolve")
        .expect("norma:visibilis must resolve");
    let import = crate::LibraryImportBinding {
        binding: "visibilis".to_owned(),
        selective: false,
        visibility: radix_module::syntax::Visibility::Public,
        import_span: radix_module::lexer::Span::new(0, 0),
        module,
    };
    let mut cache =
        LibraryInterfaceCache::default().with_locale_loader(crate::test_support::test_locale_pack);
    let exports =
        library_interface_export_surface(&import, &resolver, &mut cache).expect("export surface");
    let cached = load_cached_library_interface(&import.module, &mut cache).expect("cached");
    let declarations = program_declaration_surface(&cached.program, &cached.interner);
    let _ = fs::remove_dir_all(&root);
    (exports, declarations)
}

const VISIBILITY_TIERS_SOURCE: &str = "+++\nlocale = \"la\"\n+++
@ publica
functio aperta() → vacuum { }

@ interna
functio clausa() → vacuum { }

@ privata
functio secretum() → vacuum { }

functio occultum() → vacuum { }
";

#[test]
fn unmarked_library_declaration_is_module_private_in_export_surface() {
    let (exports, _) = library_surfaces_for("unmarked-export", VISIBILITY_TIERS_SOURCE);
    assert_eq!(
        exports,
        BTreeMap::from([
            ("aperta".to_owned(), VisibilityTier::Public),
            ("clausa".to_owned(), VisibilityTier::Internal),
        ]),
        "unmarked and `@ privata` declarations must be absent from the export surface"
    );
}

#[test]
fn unmarked_library_declaration_is_module_private_in_declaration_surface() {
    let (_, declarations) = library_surfaces_for("unmarked-declaration", VISIBILITY_TIERS_SOURCE);
    assert_eq!(
        declarations.get("occultum"),
        Some(&VisibilityTier::Private),
        "an unmarked declaration exists but is module-private"
    );
    assert_eq!(declarations.get("secretum"), Some(&VisibilityTier::Private));
    assert_eq!(declarations.get("aperta"), Some(&VisibilityTier::Public));
    assert_eq!(declarations.get("clausa"), Some(&VisibilityTier::Internal));
}

/// Bodyless binding declarations (bound by a target binding manifest) follow
/// the same design note rule as bodied ones: `@ publica` exports them, unmarked keeps
/// them module-private. There is no by-construction export exception.
const BODYLESS_BINDING_SOURCE: &str = "+++\nlocale = \"la\"\n+++
@ publica
functio ligata(textus via) → textus ⇥ textus

functio adiutrix(textus via) → textus
";

#[test]
fn bodyless_binding_declaration_exports_only_when_marked() {
    let (exports, declarations) = library_surfaces_for("bodyless-binding", BODYLESS_BINDING_SOURCE);
    assert_eq!(
        exports,
        BTreeMap::from([("ligata".to_owned(), VisibilityTier::Public)]),
        "a marked bodyless binding declaration is exported; an unmarked one is not"
    );
    assert_eq!(declarations.get("adiutrix"), Some(&VisibilityTier::Private));
}

#[test]
fn library_cache_compilation_mode_is_forwarded_and_prevents_reuse() {
    let explicit = LibraryInterfaceCache::with_config(&Config::default());
    let eligible = LibraryInterfaceCache::with_config(
        &Config::default().with_device_mode(radix_types::DeviceMode::Eligible),
    );
    assert_eq!(
        explicit.analysis_config.device_mode,
        radix_types::DeviceMode::Explicit
    );
    assert_eq!(
        eligible.analysis_config.device_mode,
        radix_types::DeviceMode::Eligible
    );
    assert!(!explicit.analyzes_like(&eligible));
    let safe = LibraryInterfaceCache::with_config(&Config::default().with_safe_kernels());
    assert!(!explicit.analyzes_like(&safe));
    assert!(safe.analysis_config.deny_kernel_tiers);
    assert!(!eligible.analyzes_like(&explicit));
    assert!(eligible.analyzes_like(&LibraryInterfaceCache::with_config(
        &Config::default().with_device_mode(radix_types::DeviceMode::Eligible)
    )));
}

#[test]
fn library_cache_numeric_specialization_policy_prevents_reuse() {
    use radix_module::driver::CrossModuleNumericSpecializePolicy::{
        DeferToPackage, RefuseAndKeepTemplates, RefuseAndPrune,
    };

    let policies = [RefuseAndPrune, RefuseAndKeepTemplates, DeferToPackage];
    for (i, policy) in policies.iter().enumerate() {
        let cache = LibraryInterfaceCache::with_config(
            &Config::default()
                .with_safe_kernels()
                .with_cross_module_numeric_specialize_policy(*policy),
        );
        assert_eq!(
            cache.analysis_config.cross_module_numeric_specialize,
            *policy
        );
        for (j, other_policy) in policies.iter().enumerate() {
            let other = LibraryInterfaceCache::with_config(
                &Config::default()
                    .with_safe_kernels()
                    .with_cross_module_numeric_specialize_policy(*other_policy),
            );
            assert_eq!(cache.analyzes_like(&other), i == j);
        }
    }
}

// ── undeclared reader on a library interface ───────────────────────────────

thread_local! {
    /// One count per product-callback invocation from the reader tests below.
    static PRODUCT_LOCALE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A `norma/` checkout whose interface declares no reader at all: no
/// frontmatter locale and no manifest locale. A shadowing local checkout is
/// exactly this shape.
fn undeclared_reader_import(label: &str) -> (PathBuf, crate::LibraryImportBinding) {
    let root = temp_root(label);
    fs::create_dir_all(root.join("norma/src")).expect("mkdir norma");
    fs::write(
        root.join("norma/src/nuda.fab"),
        "@ public\nfn marker() \u{2192} int {\n    return 1\n}\n",
    )
    .expect("write nuda.fab");
    let resolver = LibraryResolver::new(&root);
    let module = resolver
        .resolve("norma:nuda")
        .expect("resolve")
        .expect("norma:nuda must resolve");
    let import = crate::LibraryImportBinding {
        binding: "nuda".to_owned(),
        selective: false,
        visibility: radix_module::syntax::Visibility::Public,
        import_span: radix_module::lexer::Span::new(0, 0),
        module,
    };
    (root, import)
}

fn counting_locale_pack(
    input: &std::path::Path,
    cli_locale: Option<&str>,
) -> Result<Option<radix_module::locale::LocalePack>, Box<Diagnostic>> {
    PRODUCT_LOCALE_CALLS.with(|calls| calls.set(calls.get() + 1));
    crate::test_support::test_locale_pack(input, cli_locale)
}

fn no_pack_locale(
    _input: &std::path::Path,
    _cli_locale: Option<&str>,
) -> Result<Option<radix_module::locale::LocalePack>, Box<Diagnostic>> {
    Ok(None)
}

#[test]
fn interface_with_no_declared_locale_reads_the_product_default_pack() {
    // Its interface must read under `en` from the product callback's pack set:
    // an installed binary has no development `locale/` root beside it, so the
    // bare driver default fails there with LOCALE003:no_root.
    let (root, import) = undeclared_reader_import("undeclared-reader");
    let mut cache = LibraryInterfaceCache::default().with_locale_loader(counting_locale_pack);
    // The installed shape: no development language-pack root is discoverable.
    cache.analysis_config.locale_root = None;
    PRODUCT_LOCALE_CALLS.with(|calls| calls.set(0));
    let cached =
        load_cached_library_interface(&import.module, &mut cache).expect("interface loads");
    assert_eq!(
        cached
            .locale_pack
            .as_ref()
            .map(|pack| pack.metadata.id.as_str()),
        Some("en"),
        "an interface with no declared reader reads under `en`"
    );
    assert!(
        PRODUCT_LOCALE_CALLS.with(|calls| calls.get()) >= 1,
        "the product locale callback supplies that default pack; a bare driver config has no root"
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn interface_with_no_declared_locale_uses_the_driver_default_when_the_callback_supplies_none() {
    let (root, import) = undeclared_reader_import("undeclared-reader-no-pack");
    let mut cache = LibraryInterfaceCache::default().with_locale_loader(no_pack_locale);
    let cached =
        load_cached_library_interface(&import.module, &mut cache).expect("interface loads");
    assert_eq!(
        cached
            .locale_pack
            .as_ref()
            .map(|pack| pack.metadata.id.as_str()),
        Some("en"),
        "a callback that supplies no pack leaves the driver default lookup in place"
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn transitive_mixed_import_bindings_and_namespace_conflicts() {
    let root = temp_root("mixed-import-bindings");
    let src = root.join("probe/src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        src.join("x.fab"),
        "+++\nlocale = \"en\"\n+++\n@ public\nfn value() → int { return 1 }\n",
    )
    .unwrap();
    fs::write(src.join("a.fab"), "+++\nlocale = \"en\"\n+++\nimport from \"probe:x\" let { value }\nimport from \"probe:b\" let { other }\n@ public\nfn result() → int { return value() + other() }\n").unwrap();
    fs::write(src.join("b.fab"), "+++\nlocale = \"en\"\n+++\nimport from \"probe:x\" let x\n@ public\nfn other() → int { return x.value() }\n").unwrap();
    let resolver = LibraryResolver::new(&root);
    let make = |name: &str, binding: &str, selective: bool| crate::LibraryImportBinding {
        binding: binding.to_owned(),
        selective,
        visibility: radix_module::syntax::Visibility::Private,
        import_span: radix_module::lexer::Span::default(),
        module: resolver.resolve(&format!("probe:{name}")).unwrap().unwrap(),
    };
    for imports in [
        vec![make("a", "probe:a", true)],
        vec![make("b", "probe:b", true), make("a", "probe:a", true)],
        vec![
            make("x", "first", false),
            make("x", "probe:x", true),
            make("x", "first", false),
        ],
    ] {
        let mut cache = LibraryInterfaceCache::default()
            .with_locale_loader(crate::test_support::test_locale_pack);
        let mut diagnostics = Vec::new();
        let expanded = expand_library_imports(&imports, &resolver, &mut cache, &mut diagnostics);
        assert!(diagnostics.is_empty(), "{diagnostics:?}");
        assert_eq!(
            expanded
                .iter()
                .filter(|i| i.module.module_name() == Some("x"))
                .count(),
            1
        );
    }
    let mut cache =
        LibraryInterfaceCache::default().with_locale_loader(crate::test_support::test_locale_pack);
    let mut diagnostics = Vec::new();
    let expanded = expand_library_imports(
        &[
            make("x", "probe:x", true),
            make("x", "first", false),
            make("x", "second", false),
        ],
        &resolver,
        &mut cache,
        &mut diagnostics,
    );
    assert!(expanded.is_empty());
    assert!(diagnostics.iter().any(|d| {
        d.args
            .iter()
            .any(|a| a.name == "issue" && a.value == "library_conflicting_aliases")
    }));
    assert!(diagnostics.iter().any(|d| {
        d.args
            .iter()
            .any(|a| a.name == "existing_alias" && a.value == "first")
            && d.args
                .iter()
                .any(|a| a.name == "alias" && a.value == "second")
    }));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn resolve_scoped_provider_and_aliases_against_managed_home() {
    let root = temp_root("managed-scoped");
    let lib_root = root.join("@santiagorodruigez/faber-custom-code");
    fs::create_dir_all(lib_root.join("src")).expect("mkdir");
    fs::write(
        lib_root.join("faber.toml"),
        "[package]\nname = \"faber-custom-code\"\nversion = \"1.0.0\"\n\n[library]\nprovider = \"custom\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    )
    .expect("manifest");
    fs::write(
        lib_root.join("src/utils.fab"),
        "+++\nlocale = \"en\"\n+++\n@ public\nfn answer() → int { return 42 }\n",
    )
    .expect("utils");
    // A legacy flat checkout under managed home must NOT resolve unscoped.
    let flat = root.join("legacy");
    fs::create_dir_all(flat.join("src")).expect("mkdir flat");
    fs::write(flat.join("src/mod.fab"), "fn f() → void { }\n").expect("flat");

    let resolver = LibraryResolver::new(&root)
        .with_home_kind(LibraryHomeKind::Managed)
        .with_dependency_aliases(BTreeMap::from([(
            "mycode".to_owned(),
            "@santiagorodruigez/faber-custom-code".to_owned(),
        )]));

    let direct = resolver
        .resolve("@santiagorodruigez/faber-custom-code:utils")
        .expect("direct scoped resolve")
        .expect("resolved");
    let aliased = resolver
        .resolve("mycode:utils")
        .expect("aliased scoped resolve")
        .expect("resolved");
    assert_eq!(direct, aliased);
    assert_eq!(direct.package, "@santiagorodruigez/faber-custom-code");
    assert_eq!(direct.module_path, vec!["utils"]);

    let err = resolver
        .resolve("legacy:mod")
        .expect_err("unscoped non-norma must fail against managed home");
    assert!(matches!(
        err,
        LibraryResolveError::UnscopedManagedProvider {
            ref provider,
            ref module_path,
            ..
        } if provider == "legacy" && module_path == "mod"
    ));

    let missing = resolver
        .resolve("@faberlang/missing:mod")
        .expect_err("missing scoped library must fail");
    assert!(matches!(
        missing,
        LibraryResolveError::ProviderUnknown { ref provider, .. }
            if provider == "@faberlang/missing"
    ));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_scoped_provider_explicit_home_probes_at_owner_owner_and_matching_flat() {
    let root = temp_root("explicit-scoped");

    // 1. `<home>/<owner>/<pkg>`
    let owner_pkg = root.join("acme/tools");
    fs::create_dir_all(owner_pkg.join("src")).expect("mkdir");
    fs::write(
        owner_pkg.join("faber.toml"),
        "[package]\nname = \"tools\"\nversion = \"1.0.0\"\n\n[library]\nprovider = \"tools\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    )
    .expect("manifest");
    fs::write(owner_pkg.join("src/a.fab"), "fn f() → void { }\n").expect("a");

    // 2. `<home>/<pkg>` with matching `faber.toml` (e.g. `--library-home ~/repos/faberlang`)
    let flat_pkg = root.join("gradus");
    fs::create_dir_all(flat_pkg.join("src")).expect("mkdir");
    fs::write(
        flat_pkg.join("faber.toml"),
        "[package]\nname = \"gradus\"\nversion = \"1.0.0\"\n\n[library]\nprovider = \"gradus\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    )
    .expect("manifest");
    fs::write(flat_pkg.join("src/tensor.fab"), "fn f() → void { }\n").expect("tensor");

    // 3. `<home>/<pkg>` without `faber.toml` must NOT match scoped probe
    let bare_flat = root.join("bare");
    fs::create_dir_all(bare_flat.join("src")).expect("mkdir");
    fs::write(bare_flat.join("src/m.fab"), "fn f() → void { }\n").expect("m");

    let resolver = LibraryResolver::new(&root);
    let r1 = resolver
        .resolve("@acme/tools:a")
        .expect("owner/pkg")
        .expect("some");
    assert_eq!(r1.package, "@acme/tools");
    assert!(r1.interface_path.ends_with("acme/tools/src/a.fab"));

    let r2 = resolver
        .resolve("@faberlang/gradus:tensor")
        .expect("flat checkout")
        .expect("some");
    assert_eq!(r2.package, "@faberlang/gradus");
    assert!(r2.interface_path.ends_with("gradus/src/tensor.fab"));

    // Unscoped flat still works on explicit `--library-home`.
    let r3 = resolver
        .resolve("bare:m")
        .expect("unscoped explicit")
        .expect("some");
    assert_eq!(r3.package, "bare");

    assert!(
        resolver.resolve("@someone/bare:m").is_err(),
        "flat directory without matching faber.toml must not satisfy scoped import"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn scoped_package_module_segment_is_injective_and_identifier_safe() {
    let cases = [
        "@foo/util",
        "@bar/util",
        "@a-b/c",
        "@a_b/c",
        "@a.b/c",
        "@a/b_c",
        "@a_s/b",
        "@a/s_b",
    ];
    let mut seen = BTreeSet::new();
    for pkg in cases {
        let seg = scoped_package_module_segment(pkg).expect("scoped segment");
        assert!(
            seg.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'),
            "segment `{seg}` for `{pkg}` must be identifier-safe"
        );
        assert!(seen.insert(seg.clone()), "collision for `{pkg}` -> `{seg}`");
    }
    assert_eq!(scoped_package_module_segment("norma"), None);
    assert_eq!(scoped_package_module_segment("gradus"), None);
}

#[test]
fn resolve_norma_uses_in_tree_after_embedded_cache_failure() {
    let resolver = LibraryResolver::with_optional_home(None).with_embedded_cache_error(Some(
        EmbeddedCacheError {
            cache_dir: PathBuf::from("/tmp/ro-home/.cache/faber"),
            error: "Permission denied".to_owned(),
        },
    ));
    let module = resolver
        .resolve("norma:console")
        .expect("in-tree fallback")
        .expect("library");
    assert!(module.interface_path.exists());
}
