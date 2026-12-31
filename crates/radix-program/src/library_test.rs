use crate::LibraryImportBinding;
use crate::library::*;
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::Config;
use radix_module::hir::{LibraryIdentity, LibraryItemKind, LibraryProvider};
use radix_module::program::program_declaration_surface;
use radix_module::semantic::passes::visibility_annotation::VisibilityTier;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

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
fn provider_evidence_uses_library_reader_identity_and_rejects_stale_source() {
    let dir = crate::test_support::test_temp_dir("provider-evidence");
    let root = dir.path();
    let path = root.join("probe/src/value.fab");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let source = "+++ toml\nlocale = \"la\"\n\n+++ faber\n@ publica\nfunctio valor() → signatus {\n    redde 1\n}\n";
    fs::write(&path, source).unwrap();
    let resolver = LibraryResolver::new(root);
    let import = LibraryImportBinding {
        binding: "alias".to_owned(),
        selective: false,
        visibility: radix_module::syntax::Visibility::Public,
        import_span: radix_module::lexer::Span::default(),
        module: resolver.resolve("probe:value").unwrap().unwrap(),
    };
    // The default consumer config reads English; the library declares Latin.
    let mut cache =
        LibraryInterfaceCache::default().with_locale_loader(crate::test_support::test_locale_pack);
    let evidence = library_cached_provider_evidence(&import, &resolver, &mut cache).unwrap();
    assert_eq!(evidence.locale_pack.metadata.id, "la");
    assert_eq!(
        evidence.source_hash,
        handroll::sha256_hex(source.as_bytes())
    );
    assert_eq!(evidence.identity.package.as_deref(), Some("probe"));
    assert_eq!(evidence.identity.module_path, ["value"]);
    let mut alternate_spelling = import.clone();
    alternate_spelling.module.import_provider = "alternate".to_owned();
    let alias =
        library_cached_provider_evidence(&alternate_spelling, &resolver, &mut cache).unwrap();
    assert_eq!(alias.identity.package.as_deref(), Some("probe"));
    assert_eq!(alias.source_hash, handroll::sha256_hex(source.as_bytes()));
    let other_path = root.join("different.fab");
    fs::write(&other_path, source).unwrap();
    let mut remapped = import.clone();
    remapped.module.interface_path = other_path;
    assert!(library_cached_provider_evidence(&remapped, &resolver, &mut cache).is_err());
    fs::write(&path, source.replace("redde 1", "redde 2")).unwrap();
    assert!(library_cached_provider_evidence(&import, &resolver, &mut cache).is_err());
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
        "+++\nlocale = \"en\"\n+++\n@ public\nfn value() → signed { return 1 }\n",
    )
    .unwrap();
    fs::write(src.join("a.fab"), "+++\nlocale = \"en\"\n+++\nimport from \"probe:x\" let { value }\nimport from \"probe:b\" let { other }\n@ public\nfn result() → signed { return value() + other() }\n").unwrap();
    fs::write(src.join("b.fab"), "+++\nlocale = \"en\"\n+++\nimport from \"probe:x\" let x\n@ public\nfn other() → signed { return x.value() }\n").unwrap();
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
        "+++\nlocale = \"en\"\n+++\n@ public\nfn answer() → signed { return 42 }\n",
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

#[test]
fn in_tree_fallback_resolves_both_norma_spellings_but_not_native_siblings() {
    let resolver = LibraryResolver::with_optional_home(None);
    let norma = resolver.resolve("norma:console").unwrap().unwrap();
    let faber = resolver.resolve("faber:console").unwrap().unwrap();
    assert_eq!(norma.interface_path, faber.interface_path);
    assert!(
        norma
            .interface_path
            .ends_with("native/norma/src/console.fab")
    );
    assert!(resolver.resolve("radix-target:target").is_err());
    assert!(resolver.resolve("radix_target:target").is_err());
}

fn write_en_fab_file(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    fs::write(
        path,
        format!("+++ toml\nlocale = \"en\"\n\n+++ faber\n{body}\n"),
    )
    .expect("write fab file");
}

fn write_lib_fixture(home: &Path, provider: &str) -> PathBuf {
    let lib_root = home.join(provider);
    fs::create_dir_all(lib_root.join("src/adapters")).expect("mkdir lib");
    fs::write(
        lib_root.join("faber.toml"),
        format!(
            "[package]\nname = \"{provider}\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"{provider}\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n\n[locale]\nlocale = \"en\"\n"
        ),
    )
    .expect("write lib manifest");
    lib_root
}

#[test]
fn resolve_from_library_supports_relative_siblings_and_rejects_escapes() {
    let root = temp_root("relative-library-imports");
    let home = root.join("libhome");
    let lib_root = write_lib_fixture(&home, "my_lib");

    write_en_fab_file(
        &lib_root.join("src/adts.fab"),
        "@ public\ntype Tag { Ok, Err }\n",
    );
    write_en_fab_file(
        &lib_root.join("src/adapters/chars_cursor_adapter.fab"),
        "import from \"../adts\" let adts\n@ public\nfn step() → signed { return 1 }\n",
    );
    write_en_fab_file(
        &lib_root.join("src/generated.fab"),
        "import from \"./adts\" let adts\nimport from \"./adapters/chars_cursor_adapter\" let chars_cursor\n",
    );
    write_en_fab_file(
        &lib_root.join("outside.fab"),
        "@ public\nfn nope() → signed { return 0 }\n",
    );
    write_en_fab_file(&lib_root.join("src/helper.proba"), "fn t() → void { }\n");

    let resolver = LibraryResolver::new(&home);
    let generated = resolver
        .resolve("my_lib:generated")
        .expect("resolve generated")
        .expect("some");

    let adts = resolver
        .resolve_from_library(&generated, "./adts")
        .expect("resolve ./adts")
        .expect("some");
    assert_eq!(adts.package, "my_lib");
    assert_eq!(adts.module_path, vec!["adts"]);
    assert_eq!(adts.interface_path, lib_root.join("src/adts.fab"));

    let adapter = resolver
        .resolve_from_library(&generated, "./adapters/chars_cursor_adapter")
        .expect("resolve ./adapters/chars_cursor_adapter")
        .expect("some");
    assert_eq!(adapter.package, "my_lib");
    assert_eq!(
        adapter.module_path,
        vec!["adapters", "chars_cursor_adapter"]
    );

    let back_to_adts = resolver
        .resolve_from_library(&adapter, "../adts")
        .expect("resolve ../adts inside src root")
        .expect("some");
    assert_eq!(back_to_adts.package, "my_lib");
    assert_eq!(back_to_adts.module_path, vec!["adts"]);

    let missing = resolver
        .resolve_from_library(&generated, "./missing")
        .expect_err("missing sibling must error");
    assert!(matches!(missing, LibraryResolveError::ModuleUnknown { .. }));

    for escape in ["../outside", "../nonexistent", "../../outside"] {
        let err = resolver
            .resolve_from_library(&generated, escape)
            .expect_err("escaping relative import must be rejected");
        assert!(
            matches!(err, LibraryResolveError::ProviderSpecifierInvalid { .. }),
            "expected ProviderSpecifierInvalid for {escape}, got {err:?}"
        );
    }

    let proba = resolver
        .resolve_from_library(&generated, "./helper.proba")
        .expect_err(".proba import must be rejected");
    assert!(matches!(
        proba,
        LibraryResolveError::ProviderSpecifierInvalid { .. }
    ));

    #[cfg(unix)]
    {
        let link_path = lib_root.join("src/escape_link.fab");
        std::os::unix::fs::symlink(lib_root.join("outside.fab"), &link_path)
            .expect("create escape symlink");
        let err = resolver
            .resolve_from_library(&generated, "./escape_link")
            .expect_err("symlink escaping src root must be rejected");
        assert!(matches!(
            err,
            LibraryResolveError::ProviderSpecifierInvalid { .. }
        ));
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_from_library_manifestless_nested_checkout_stays_in_own_src() {
    let root = temp_root("manifestless-nested-lib");
    let consumer = root.join("consumer");
    let home = consumer.join("libhome");
    let lib_src = home.join("plain/src");
    fs::create_dir_all(consumer.join("src")).expect("mkdir consumer");
    fs::create_dir_all(&lib_src).expect("mkdir lib");
    fs::write(
        consumer.join("faber.toml"),
        "[package]\nname = \"consumer\"\nversion = \"0.1.0\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write consumer manifest");
    write_en_fab_file(
        &consumer.join("src/sibling.fab"),
        "@ public\nfn wrong() → signed { return 0 }\n",
    );
    write_en_fab_file(
        &lib_src.join("entry.fab"),
        "import from \"./sibling\" let sibling\n",
    );
    write_en_fab_file(
        &lib_src.join("sibling.fab"),
        "@ public\nfn right() → signed { return 1 }\n",
    );
    write_en_fab_file(
        &home.join("plain/outside.fab"),
        "@ public\nfn nope() → signed { return 0 }\n",
    );

    let resolver = LibraryResolver::new(&home);
    let entry = resolver
        .resolve("plain:entry")
        .expect("resolve plain:entry")
        .expect("some");
    let sibling = resolver
        .resolve_from_library(&entry, "./sibling")
        .expect("resolve ./sibling")
        .expect("some");
    assert_eq!(sibling.interface_path, lib_src.join("sibling.fab"));
    assert_eq!(sibling.module_path, vec!["sibling"]);

    let err = resolver
        .resolve_from_library(&entry, "../outside")
        .expect_err("escape from manifestless src root must fail");
    assert!(matches!(
        err,
        LibraryResolveError::ProviderSpecifierInvalid { .. }
    ));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn package_consumer_checks_and_lowers_multifile_library_home_package() {
    let root = temp_root("multifile-libhome-consumer");
    let home = root.join("libhome");
    let consumer = root.join("consumer");
    fs::create_dir_all(consumer.join("src")).expect("mkdir consumer");
    let lib_root = write_lib_fixture(&home, "my_lib");

    write_en_fab_file(
        &lib_root.join("src/adts.fab"),
        r#"
@ public
class Pair {
    let signed left
    let signed right
}

@ public
fn make_pair(signed a, signed b) → Pair {
    return Pair { left ← a, right ← b }
}
"#,
    );
    write_en_fab_file(
        &lib_root.join("src/adapters/helper.fab"),
        r#"
@ public
fn add_ints(signed x, signed y) → signed {
    return x + y
}
"#,
    );
    write_en_fab_file(
        &lib_root.join("src/adapters/chars_cursor_adapter.fab"),
        r#"
import from "./helper" let helper
import from "my_lib:adts" let adts

@ public
fn pair_sum(adts.Pair p) → signed {
    return helper.add_ints(p.left, p.right)
}
"#,
    );
    write_en_fab_file(
        &lib_root.join("src/generated.fab"),
        r#"
import from "./adts" let adts
import from "./adapters/chars_cursor_adapter" let chars_cursor

@ public
fn compute(signed a, signed b) → signed {
    let adts.Pair p ← adts.make_pair(a, b)
    return chars_cursor.pair_sum(p)
}
"#,
    );

    fs::write(
        consumer.join("faber.toml"),
        "[package]\nname = \"consumer\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\nlibrary_home = \"../libhome\"\n\n[build]\nkind = \"bin\"\ntarget = \"clif\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write consumer manifest");
    write_en_fab_file(
        &consumer.join("src/main.fab"),
        r#"
import from "my_lib:generated" let { compute }

main {
    let signed value ← compute(20, 22)
    print value
}
"#,
    );

    let config = Config::default()
        .with_target(radix_module::codegen::Target::MirClif)
        .with_library_home(home);
    let (package, cache) = crate::analyze::analyze_package_retaining_library_cache(
        &config,
        &consumer,
        &crate::test_support::test_analysis_seams(),
    )
    .unwrap_or_else(|diagnostics| panic!("analysis failed: {diagnostics:#?}"));
    crate::mir::prepare_external_mir_package(package, &config, cache)
        .unwrap_or_else(|diagnostics| panic!("MIR lowering failed: {diagnostics:#?}"));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn package_consumer_rejects_library_relative_path_escape() {
    let root = temp_root("multifile-libhome-escape");
    let home = root.join("libhome");
    let consumer = root.join("consumer");
    fs::create_dir_all(consumer.join("src")).expect("mkdir consumer");
    let lib_root = write_lib_fixture(&home, "escape_lib");

    write_en_fab_file(
        &lib_root.join("outside.fab"),
        "@ public\nfn secret() → signed { return 7 }\n",
    );
    write_en_fab_file(
        &lib_root.join("src/generated.fab"),
        "import from \"../outside\" let outside\n@ public\nfn run() → signed { return outside.secret() }\n",
    );

    fs::write(
        consumer.join("faber.toml"),
        "[package]\nname = \"consumer\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\nlibrary_home = \"../libhome\"\n\n[build]\nkind = \"bin\"\ntarget = \"clif\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write consumer manifest");
    write_en_fab_file(
        &consumer.join("src/main.fab"),
        "import from \"escape_lib:generated\" let { run }\nmain { print run() }\n",
    );

    let config = Config::default()
        .with_target(radix_module::codegen::Target::MirClif)
        .with_library_home(home);
    let diagnostics = match crate::analyze::analyze_package_retaining_library_cache(
        &config,
        &consumer,
        &crate::test_support::test_analysis_seams(),
    ) {
        Ok(_) => panic!("escaping import inside library_home package must fail"),
        Err(diagnostics) => diagnostics,
    };
    assert!(
        diagnostics.iter().any(|diag| {
            diag.code.as_deref() == Some("E0470")
                && diag.issue() == Some("invalid_library_specifier")
                && diag
                    .args
                    .iter()
                    .find(|arg| arg.name == "specifier")
                    .map(|arg| arg.value.as_str())
                    == Some("../outside")
        }),
        "expected E0470 invalid_library_specifier for ../outside, got {diagnostics:#?}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn canonical_library_provenance_omits_rust_mappings_and_reexport_syntax() {
    let root = temp_root("canonical-provenance-neutral");
    let home = root.join("libhome");
    let consumer = root.join("consumer");
    fs::create_dir_all(consumer.join("src")).expect("mkdir consumer");
    let lib_root = write_lib_fixture(&home, "my-lib");

    write_en_fab_file(
        &lib_root.join("src/child_mod.fab"),
        "@ public\nfn leaf_fn() → signed { return 1 }\n",
    );
    write_en_fab_file(
        &lib_root.join("src/facade.fab"),
        r#"
import from "./child_mod" public let child_mod

@ public
fn run() → signed {
    return child_mod.leaf_fn()
}

@ public
class Boxed {
    let signed value
}
"#,
    );

    fs::write(
        consumer.join("faber.toml"),
        "[package]\nname = \"consumer\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\nlibrary_home = \"../libhome\"\n\n[build]\nkind = \"bin\"\ntarget = \"clif\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write consumer manifest");
    write_en_fab_file(
        &consumer.join("src/main.fab"),
        r#"
import from "my-lib:facade" let facade

main {
    print facade.run()
}
"#,
    );

    let config = Config::default()
        .with_target(radix_module::codegen::Target::MirClif)
        .with_library_home(home);
    let (mut package, mut cache) = crate::analyze::analyze_package_retaining_library_cache(
        &config,
        &consumer,
        &crate::test_support::test_analysis_seams(),
    )
    .unwrap_or_else(|diagnostics| panic!("analysis failed: {diagnostics:#?}"));

    // Re-attach provenance with a linked Rust crate map to prove the HIR registry
    // remains target-neutral regardless of caller-supplied crate mappings.
    let linked = BTreeMap::from([("my-lib".to_owned(), "my-lib-rs".to_owned())]);
    let entry_id = package.entry.clone().expect("entry id");
    let entry_node = package.nodes.get_mut(&entry_id).expect("entry node");
    let resolver = LibraryResolver::new(root.join("libhome"));
    attach_library_provenance_with_links(
        &mut entry_node.analysis,
        &entry_node.expanded_library_imports,
        &resolver,
        &mut cache,
        Some(&linked),
    )
    .expect("attach provenance with links");

    let libs = &entry_node.analysis.libraries;
    assert!(!libs.bindings.is_empty());
    assert!(!libs.items.is_empty());
    assert!(!libs.reexports.is_empty());

    for binding in libs.bindings.values() {
        assert_eq!(binding.rust_runtime_module, None);
        assert!(binding.rust_runtime_methods.is_empty());
    }
    for item in libs.items.values() {
        assert_eq!(item.rust_runtime_type, None);
        assert!(!item.elide_rust_decl);
    }
    for target in libs.reexports.values() {
        assert!(
            !target.contains("::"),
            "canonical reexport must not use Rust `::` syntax: {target}"
        );
        assert!(
            parse_library_reexport_identity(target).is_some(),
            "canonical reexport must parse as neutral identity: {target}"
        );
    }

    let reexport_target = libs
        .reexports
        .iter()
        .find_map(|((_, name), target)| (name == "child_mod").then_some(target.as_str()))
        .expect("child_mod reexport");
    assert_eq!(reexport_target, "my-lib:child_mod");
    assert_eq!(
        rust_library_reexport_path(reexport_target, None).as_deref(),
        Some("crate::child_mod")
    );
    assert_eq!(
        rust_library_reexport_path(reexport_target, Some(&linked)).as_deref(),
        Some("my_lib_rs::child_mod")
    );

    let run_item = libs
        .items
        .values()
        .find(|item| item.exported_name == "run" && item.kind == LibraryItemKind::Function)
        .expect("run function item");
    assert_eq!(
        rust_library_item_path(run_item, None).as_deref(),
        Some("crate::facade::run")
    );
    assert_eq!(
        rust_library_item_path(run_item, Some("my-lib-rs")).as_deref(),
        Some("my_lib_rs::facade::run")
    );

    let boxed_item = libs
        .items
        .values()
        .find(|item| item.exported_name == "Boxed" && item.kind == LibraryItemKind::Struct)
        .expect("Boxed struct item");
    assert_eq!(rust_library_item_path(boxed_item, None), None);
    assert_eq!(rust_library_item_path(boxed_item, Some("my-lib-rs")), None);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn rust_library_path_helpers_derive_paths_from_neutral_identity_and_reject_rust_syntax() {
    let norma = LibraryIdentity {
        provider: LibraryProvider::Builtin("norma".to_owned()),
        module_path: vec!["http".to_owned(), "my-response".to_owned()],
    };
    assert_eq!(
        rust_library_module_path(&norma, None),
        "crate::http::my_response"
    );
    assert_eq!(
        rust_library_module_path(&norma, Some("norma-rt")),
        "norma_rt::http::my_response"
    );

    let scoped = LibraryIdentity {
        provider: LibraryProvider::Package("@foo/util".to_owned()),
        module_path: vec!["math".to_owned()],
    };
    let scoped_prefix = scoped_package_module_segment("@foo/util").expect("scoped prefix");
    assert_eq!(
        rust_library_module_path(&scoped, None),
        format!(
            "crate::{}::math",
            crate::modules::sanitize_rust_module_ident(&scoped_prefix)
        )
    );
    assert_eq!(
        rust_library_module_path(&scoped, Some("foo_util")),
        "foo_util::math"
    );

    assert_eq!(
        parse_library_reexport_identity("norma:http/response"),
        Some(LibraryIdentity {
            provider: LibraryProvider::Builtin("norma".to_owned()),
            module_path: vec!["http".to_owned(), "response".to_owned()],
        })
    );
    assert_eq!(
        parse_library_reexport_identity("@foo/util:math/vec"),
        Some(LibraryIdentity {
            provider: LibraryProvider::Package("@foo/util".to_owned()),
            module_path: vec!["math".to_owned(), "vec".to_owned()],
        })
    );
    assert_eq!(
        parse_library_reexport_identity("pkg:"),
        Some(LibraryIdentity {
            provider: LibraryProvider::Package("pkg".to_owned()),
            module_path: Vec::new(),
        })
    );

    for bad in [
        "crate::http::response",
        "norma_rt::http",
        "no_separator",
        ":missing_pkg",
        "pkg:a//b",
        "pkg:trailing/",
    ] {
        assert_eq!(
            parse_library_reexport_identity(bad),
            None,
            "expected None for {bad:?}"
        );
    }
}

#[test]
fn provider_resolution_reentry_reports_diagnostic_and_allows_retry() {
    let root = temp_root("provider-reentry");
    fs::create_dir_all(root.join("probe/src")).unwrap();
    for name in ["a", "b"] {
        fs::write(
            root.join(format!("probe/src/{name}.fab")),
            "+++\nlocale = \"en\"\n+++\nfn example() → void { }\n",
        )
        .unwrap();
    }
    let resolver = LibraryResolver::new(&root);
    let binding = |name: &str| LibraryImportBinding {
        binding: name.to_owned(),
        selective: false,
        visibility: radix_module::syntax::Visibility::Public,
        import_span: radix_module::lexer::Span::new(0, 0),
        module: resolver.resolve(&format!("probe:{name}")).unwrap().unwrap(),
    };
    let a = binding("a");
    let b = binding("b");
    let mut cache =
        LibraryInterfaceCache::default().with_locale_loader(crate::test_support::test_locale_pack);
    for import in [&a, &b] {
        library_cached_analysis(import, &resolver, &mut cache).unwrap();
    }
    let key_a = library_identity_key(&library_identity(&a.module));
    let key_b = library_identity_key(&library_identity(&b.module));
    cache.entries.get_mut(&key_a).unwrap().direct_imports = vec![("b".into(), b.clone())];
    cache.entries.get_mut(&key_b).unwrap().direct_imports = vec![("a".into(), a.clone())];
    for import in [&a, &b] {
        let error = library_cached_provider_unit(import, &resolver, &mut cache)
            .err()
            .expect("cycle must fail");
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == "library_analysis_reentry")
        );
        assert!(cache.resolving_provider.is_empty());
    }
    cache
        .entries
        .get_mut(&key_b)
        .unwrap()
        .direct_imports
        .clear();
    assert!(library_cached_provider_unit(&a, &resolver, &mut cache).is_ok());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn managed_scoped_library_resolves_aliased_transitive_self_imports_and_locked_root() {
    let root = temp_root("managed-scoped-self-imports");
    let managed_home = root.join("libraries");
    let versioned = managed_home.join("@acme/sample-1.0.0");
    let consumer = root.join("consumer");
    fs::create_dir_all(versioned.join("src/sub")).expect("mkdir library");
    fs::create_dir_all(consumer.join("src")).expect("mkdir consumer");

    fs::write(
        versioned.join("faber.toml"),
        "[package]\nname = \"sample\"\nversion = \"1.0.0\"\n\n[library]\nprovider = \"sample\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write lib manifest");
    #[cfg(unix)]
    std::os::unix::fs::symlink("sample-1.0.0", managed_home.join("@acme/sample"))
        .expect("symlink active library");
    #[cfg(not(unix))]
    let managed_target = versioned.clone();
    #[cfg(unix)]
    let managed_target = managed_home.join("@acme/sample");

    write_en_fab_file(
        &versioned.join("src/types.fab"),
        "@ public\nclass Pair {\n    let signed left\n    let signed right\n}\n\n@ public\nfn make_pair(signed a, signed b) → Pair {\n    return Pair { left ← a, right ← b }\n}\n",
    );
    write_en_fab_file(
        &versioned.join("src/sub/helper.fab"),
        "@ public\nfn offset(signed v) → signed {\n    return v + 1\n}\n",
    );
    write_en_fab_file(
        &versioned.join("src/sub/leaf.fab"),
        "import from \"sample:types\" let types\n\n@ public\nfn pair_sum(types.Pair p) → signed {\n    return p.left + p.right\n}\n",
    );
    write_en_fab_file(
        &versioned.join("src/sub/entry.fab"),
        "import from \"./helper\" let helper\nimport from \"sample:sub/leaf\" let sub_leaf\nimport from \"sample:types\" let types\n\n@ public\nfn compute(signed a, signed b) → signed {\n    let types.Pair p ← types.make_pair(a, b)\n    return helper.offset(sub_leaf.pair_sum(p))\n}\n",
    );

    let resolver = LibraryResolver::new(&managed_home)
        .with_home_kind(LibraryHomeKind::Managed)
        .with_dependency_aliases(BTreeMap::from([(
            "sample".to_owned(),
            "@acme/sample".to_owned(),
        )]));

    let direct = resolver
        .resolve("@acme/sample:sub/entry")
        .expect("direct scoped")
        .expect("some");
    let aliased = resolver
        .resolve("sample:sub/entry")
        .expect("aliased scoped")
        .expect("some");
    assert_eq!(direct.package, "@acme/sample");
    assert_eq!(aliased.package, "@acme/sample");
    assert_eq!(direct.interface_path, aliased.interface_path);
    assert!(direct.interface_path.starts_with(&managed_target));

    let self_mod = resolver
        .resolve_from_library(&direct, "sample:sub/leaf")
        .expect("nested self-import")
        .expect("some");
    assert_eq!(self_mod.package, "@acme/sample");
    assert_eq!(self_mod.module_path, vec!["sub", "leaf"]);

    // Verify locked resolution without a configured library_home (offline rebuild shape).
    let locked_resolver = LibraryResolver::with_optional_home(None)
        .with_dependency_aliases(BTreeMap::from([(
            "sample".to_owned(),
            "@acme/sample".to_owned(),
        )]))
        .with_package_lock(
            BTreeMap::new(),
            BTreeMap::from([(
                "@acme/sample".to_owned(),
                LockedLibraryPackage {
                    name: "@acme/sample".to_owned(),
                    version: "1.0.0".to_owned(),
                    interface_root: versioned.join("src"),
                },
            )]),
        );

    fs::write(
        consumer.join("faber.toml"),
        "[package]\nname = \"consumer\"\nversion = \"0.1.0\"\n\n[dependencies]\nsample = \"@acme/sample\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\ntarget = \"clif\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write consumer manifest");
    write_en_fab_file(
        &consumer.join("src/main.fab"),
        "import from \"sample:sub/entry\" let { compute }\n\nmain {\n    print compute(10, 11)\n}\n",
    );

    let config = Config::default().with_target(radix_module::codegen::Target::MirClif);
    thread_local! {
        static TEST_LOCKED_RESOLVER: std::cell::RefCell<Option<LibraryResolver>> =
            const { std::cell::RefCell::new(None) };
    }
    fn test_locked_resolver(
        _config: &Config,
        _package_root: &Path,
    ) -> Result<LibraryResolver, Vec<radix_module::diagnostics::Diagnostic>> {
        Ok(TEST_LOCKED_RESOLVER
            .with(|slot| slot.borrow().clone().expect("locked resolver installed")))
    }
    TEST_LOCKED_RESOLVER.with(|slot| *slot.borrow_mut() = Some(locked_resolver));
    let seams = crate::analyze::AnalysisSeams {
        locale_loader: crate::test_support::test_locale_pack,
        manifest_validator: |_| Ok(()),
        resolver_for_package: test_locked_resolver,
    };
    let (package, cache) =
        crate::analyze::analyze_package_retaining_library_cache(&config, &consumer, &seams)
            .unwrap_or_else(|diags| panic!("locked analysis failed: {diags:#?}"));
    TEST_LOCKED_RESOLVER.with(|slot| *slot.borrow_mut() = None);
    crate::mir::prepare_external_mir_package(package, &config, cache)
        .unwrap_or_else(|diags| panic!("locked MIR lowering failed: {diags:#?}"));

    let _ = fs::remove_dir_all(&root);
}
