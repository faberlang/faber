use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use tempfile::TempDir;

use super::{
    FileStateDigest, ImportBindingKind, InputCaptureContext, InputMismatchReason,
    InputRevalidationOutcome, NormaIdentity, ObservedImport, PackageInputFingerprint,
    STORE_SCHEMA_VERSION,
};
use crate::discovery::{PackageSpec, discover_package};
use crate::ir_cache::{PackageInstanceId, Sha256Hex, StoreContractError};
use crate::library::{LibraryHomeKind, LibraryResolver, LockedLibraryPackage};

fn app_package() -> PackageInstanceId {
    PackageInstanceId::new("sample_app", "0.1.0", "root").expect("valid package id")
}

fn default_norma() -> NormaIdentity {
    NormaIdentity::new("0.1.0", "embedded", Sha256Hex::of_bytes(b"norma-v0.1.0"))
        .expect("valid norma identity")
}

fn write_file(path: &Path, contents: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(path, contents).expect("write file");
}

fn make_package_dir() -> (TempDir, PathBuf) {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().to_path_buf();
    write_file(
        &root.join("faber.toml"),
        b"[package]\nname = \"sample_app\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    );
    write_file(
        &root.join("src/main.fab"),
        b"importa ex \"./util\" util\nmain {}\n",
    );
    write_file(
        &root.join("src/util.fab"),
        b"functio alpha() -> numerus { redde 1 }\n",
    );
    (dir, root)
}

fn make_root_layout_package_dir() -> (TempDir, PathBuf) {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().to_path_buf();
    write_file(
        &root.join("faber.toml"),
        b"[package]\nname = \"sample_app\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n",
    );
    write_file(&root.join("main.fab"), b"main {}\n");
    (dir, root)
}

fn make_library_provider(home: &Path, name: &str, module: &str, body: &[u8]) {
    let pkg_dir = home.join(name);
    write_file(
        &pkg_dir.join("faber.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n\n[library]\nprovider = \"{name}\"\n"
        )
        .as_bytes(),
    );
    write_file(&pkg_dir.join("src").join(format!("{module}.fab")), body);
}

#[test]
fn in_tree_norma_fallback_ignores_siblings_in_cache_probes_and_inventory() {
    let dir = TempDir::new().expect("tempdir");
    let home = dir.path();
    make_library_provider(home, "radix-target", "target", b"");
    let roots = vec![super::LibrarySearchRootSnapshot::InTreeHome {
        root_path: home.to_string_lossy().into_owned(),
        exists: true,
        provider_inventory: Default::default(),
    }];
    for provider in ["radix-target", "radix_target", "@owner/radix-target"] {
        let mut absent = BTreeMap::new();
        let (_, source, _, candidate) =
            super::locate_library_resolution_with_home(provider, &roots, &mut absent);
        assert_eq!(source, "unknown");
        assert!(candidate.is_none());
        assert!(absent.is_empty());
        super::record_all_library_absent_slots(provider, &roots, &mut absent);
        assert!(absent.is_empty());
    }

    let mut absent = BTreeMap::new();
    super::record_all_library_absent_slots("norma", &roots, &mut absent);
    assert_eq!(absent.len(), 1);
    make_library_provider(home, "norma", "console", b"");
    let mut absent = BTreeMap::new();
    let (_, _, _, candidate) =
        super::locate_library_resolution_with_home("norma", &roots, &mut absent);
    assert_eq!(candidate, Some(home.join("norma")));
    assert!(absent.is_empty());

    // Revalidation recaptures roots through the same capture function.
    let resolver = LibraryResolver::with_optional_home(None);
    let first = super::capture_search_roots(&resolver);
    let second = super::capture_search_roots(&resolver);
    assert_eq!(first, second);
    let in_tree = first
        .iter()
        .find_map(|root| match root {
            super::LibrarySearchRootSnapshot::InTreeHome {
                provider_inventory, ..
            } => Some(provider_inventory),
            _ => None,
        })
        .expect("in-tree fallback");
    assert_eq!(in_tree, &["norma".to_owned()].into_iter().collect());
}

fn capture_simple(
    pkg: &PackageInstanceId,
    spec: &PackageSpec,
    resolver: &LibraryResolver,
    norma: NormaIdentity,
    imports: &[ObservedImport],
) -> PackageInputFingerprint {
    let ctx = InputCaptureContext {
        package: pkg,
        spec,
        library_resolver: resolver,
        include_proba: false,
        norma_identity: norma,
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: imports,
    };
    PackageInputFingerprint::capture(&ctx).expect("capture input fingerprint")
}

#[test]
fn canonical_json_round_trip_and_digest_verification() {
    let (_dir, root) = make_package_dir();
    let spec = discover_package(&root).expect("discover package");
    let pkg = app_package();
    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();
    let imports = vec![ObservedImport {
        from_file: spec.entry.clone(),
        specifier: "./util".to_owned(),
        alias: "util".to_owned(),
        import_kind: ImportBindingKind::Named,
    }];

    let fp = capture_simple(&pkg, &spec, &resolver, default_norma(), &imports);
    fp.verify_digest().expect("digest verifies");
    assert_eq!(fp.schema_version, STORE_SCHEMA_VERSION);
    assert!(fp.source_files.contains_key("src/main.fab"));
    assert!(fp.source_files.contains_key("src/util.fab"));
    assert!(matches!(fp.manifest_file, FileStateDigest::Present { .. }));
    assert_eq!(fp.lock_file, FileStateDigest::Absent);

    let json = fp.to_canonical_json().expect("encode canonical json");
    let decoded = PackageInputFingerprint::from_canonical_json(&json).expect("decode json");
    assert_eq!(decoded, fp);
    decoded.verify_digest().expect("decoded digest verifies");

    // Revalidating immediately yields a Hit.
    let outcome = fp
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: default_norma(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &imports,
        })
        .expect("revalidate");
    assert_eq!(outcome, InputRevalidationOutcome::Hit);

    // Unsupported schema version is rejected cleanly.
    assert_eq!(
        PackageInputFingerprint::from_canonical_json(r#"{"schema_version":99}"#),
        Err(StoreContractError::UnsupportedSchemaVersion {
            found: 99,
            expected: STORE_SCHEMA_VERSION,
        })
    );
}

#[test]
fn detects_add_remove_and_rename_module() {
    let (_dir, root) = make_package_dir();
    let spec = discover_package(&root).expect("discover package");
    let pkg = app_package();
    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();
    let imports = vec![ObservedImport {
        from_file: spec.entry.clone(),
        specifier: "./util".to_owned(),
        alias: "util".to_owned(),
        import_kind: ImportBindingKind::Named,
    }];

    let baseline = capture_simple(&pkg, &spec, &resolver, default_norma(), &imports);

    // 1. Add module.
    let extra = root.join("src/extra.fab");
    write_file(&extra, b"functio beta() -> numerus { redde 2 }\n");
    let added = baseline
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: default_norma(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &imports,
        })
        .expect("revalidate after add");
    match added {
        InputRevalidationOutcome::Miss { reasons, .. } => {
            assert!(
                reasons.contains(&InputMismatchReason::AddedSourceFile {
                    path: "src/extra.fab".to_owned(),
                }),
                "expected AddedSourceFile, got {reasons:?}"
            );
        }
        InputRevalidationOutcome::Hit => panic!("adding a module must miss"),
    }

    // 2. Remove the added module -> back to Hit.
    fs::remove_file(&extra).expect("remove extra");
    let restored = baseline
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: default_norma(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &imports,
        })
        .expect("revalidate after restore");
    assert_eq!(restored, InputRevalidationOutcome::Hit);

    // 3. Remove imported module `src/util.fab`.
    let util_path = root.join("src/util.fab");
    let util_bytes = fs::read(&util_path).expect("read util");
    fs::remove_file(&util_path).expect("remove util");
    let removed = baseline
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: default_norma(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &imports,
        })
        .expect("revalidate after remove");
    match removed {
        InputRevalidationOutcome::Miss { reasons, .. } => {
            assert!(
                reasons.contains(&InputMismatchReason::RemovedSourceFile {
                    path: "src/util.fab".to_owned(),
                }),
                "expected RemovedSourceFile, got {reasons:?}"
            );
            assert!(
                reasons
                    .iter()
                    .any(|r| matches!(r, InputMismatchReason::ImportResolutionChanged { .. })),
                "expected ImportResolutionChanged, got {reasons:?}"
            );
        }
        InputRevalidationOutcome::Hit => panic!("removing a module must miss"),
    }

    // 4. Rename `src/util.fab` -> `src/renamed_util.fab`.
    write_file(&root.join("src/renamed_util.fab"), &util_bytes);
    let renamed = baseline
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: default_norma(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &imports,
        })
        .expect("revalidate after rename");
    match renamed {
        InputRevalidationOutcome::Miss { reasons, .. } => {
            assert!(reasons.contains(&InputMismatchReason::RemovedSourceFile {
                path: "src/util.fab".to_owned(),
            }));
            assert!(reasons.contains(&InputMismatchReason::AddedSourceFile {
                path: "src/renamed_util.fab".to_owned(),
            }));
        }
        InputRevalidationOutcome::Hit => panic!("renaming a module must miss"),
    }
}

#[test]
fn detects_import_alias_change_with_unchanged_target() {
    let (_dir, root) = make_package_dir();
    let spec = discover_package(&root).expect("discover package");
    let pkg = app_package();
    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();

    let imports_a = vec![ObservedImport {
        from_file: spec.entry.clone(),
        specifier: "./util".to_owned(),
        alias: "alpha_alias".to_owned(),
        import_kind: ImportBindingKind::Named,
    }];
    let imports_b = vec![ObservedImport {
        from_file: spec.entry.clone(),
        specifier: "./util".to_owned(),
        alias: "beta_alias".to_owned(),
        import_kind: ImportBindingKind::Named,
    }];

    let fp_a = capture_simple(&pkg, &spec, &resolver, default_norma(), &imports_a);
    let outcome = fp_a
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: default_norma(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &imports_b,
        })
        .expect("revalidate alias change");

    match outcome {
        InputRevalidationOutcome::Miss { reasons, .. } => {
            assert!(
                reasons.iter().any(|reason| matches!(
                    reason,
                    InputMismatchReason::ImportAliasChanged {
                        specifier,
                        expected_alias,
                        found_alias,
                        ..
                    } if specifier == "./util"
                        && expected_alias == "alpha_alias"
                        && found_alias == "beta_alias"
                )),
                "expected ImportAliasChanged, got {reasons:?}"
            );
            assert!(
                !reasons
                    .iter()
                    .any(|r| matches!(r, InputMismatchReason::ImportResolutionChanged { .. })),
                "alias change alone must not report ImportResolutionChanged: {reasons:?}"
            );
        }
        InputRevalidationOutcome::Hit => panic!("changing import alias must miss"),
    }
}

#[test]
fn detects_same_size_same_mtime_content_rewrite() {
    let (_dir, root) = make_package_dir();
    let spec = discover_package(&root).expect("discover package");
    let pkg = app_package();
    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();
    let util_path = root.join("src/util.fab");

    let original_bytes = b"functio alpha() -> numerus { redde 1 }\n";
    let rewritten_bytes = b"functio alpha() -> numerus { redde 9 }\n";
    assert_eq!(original_bytes.len(), rewritten_bytes.len());

    write_file(&util_path, original_bytes);
    let pinned_mtime = File::open(&util_path)
        .expect("open original")
        .metadata()
        .expect("metadata")
        .modified()
        .expect("mtime");

    let baseline = capture_simple(&pkg, &spec, &resolver, default_norma(), &[]);

    // Overwrite with identical byte length and explicitly restore the exact original mtime.
    write_file(&util_path, rewritten_bytes);
    let file = File::options()
        .write(true)
        .open(&util_path)
        .expect("open for set_modified");
    file.set_modified(pinned_mtime).expect("restore mtime");
    let after_meta = file.metadata().expect("metadata after rewrite");
    assert_eq!(after_meta.len(), original_bytes.len() as u64);
    assert_eq!(after_meta.modified().expect("mtime after"), pinned_mtime);
    drop(file);

    let outcome = baseline
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: default_norma(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &[],
        })
        .expect("revalidate after same-size same-mtime rewrite");

    match outcome {
        InputRevalidationOutcome::Miss { reasons, .. } => {
            assert!(
                reasons.iter().any(|reason| matches!(
                    reason,
                    InputMismatchReason::ModifiedSourceContent { path, .. }
                        if path == "src/util.fab"
                )),
                "expected ModifiedSourceContent for src/util.fab, got {reasons:?}"
            );
        }
        InputRevalidationOutcome::Hit => {
            panic!("same-size same-mtime content rewrite MUST miss");
        }
    }

    // Verify timestamp is also irrelevant when content is unchanged.
    write_file(&util_path, original_bytes);
    let file = File::options()
        .write(true)
        .open(&util_path)
        .expect("open to bump mtime");
    let bumped = pinned_mtime
        .checked_add(std::time::Duration::from_secs(60))
        .unwrap_or_else(SystemTime::now);
    file.set_modified(bumped).expect("bump mtime");
    drop(file);

    let hit_after_touch = baseline
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: default_norma(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &[],
        })
        .expect("revalidate after mtime touch");
    assert_eq!(hit_after_touch, InputRevalidationOutcome::Hit);
}

#[test]
fn detects_higher_priority_shadowing_library_and_shadowing_local_file() {
    // 1. Higher-priority library shadows norma_fallback_home.
    let (_pkg_dir, root) = make_package_dir();
    let spec = discover_package(&root).expect("discover package");
    let pkg = app_package();

    let primary_home = TempDir::new().expect("primary home");
    let fallback_home = TempDir::new().expect("fallback home");
    make_library_provider(
        fallback_home.path(),
        "norma",
        "io",
        b"functio print(textus s) {}\n",
    );

    let resolver = LibraryResolver::new(primary_home.path())
        .with_norma_fallback_home(Some(fallback_home.path().to_path_buf()))
        .without_in_tree_home();
    let imports = vec![ObservedImport {
        from_file: spec.entry.clone(),
        specifier: "norma:io".to_owned(),
        alias: "io".to_owned(),
        import_kind: ImportBindingKind::Named,
    }];

    let baseline = capture_simple(&pkg, &spec, &resolver, default_norma(), &imports);
    assert_eq!(baseline.selected_libraries["norma"].resolution_rank, 1);

    // Drop a shadowing `norma` provider into the higher-priority `primary_home`.
    make_library_provider(
        primary_home.path(),
        "norma",
        "io",
        b"functio print(textus s) { /* shadowed */ }\n",
    );

    let shadowed = baseline
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: default_norma(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &imports,
        })
        .expect("revalidate after shadowing library");

    match shadowed {
        InputRevalidationOutcome::Miss { reasons, .. } => {
            assert!(
                reasons.iter().any(|reason| matches!(
                    reason,
                    InputMismatchReason::ShadowingProviderAdded { provider, .. }
                        if provider == "norma"
                )),
                "expected ShadowingProviderAdded for norma, got {reasons:?}"
            );
            assert!(
                reasons
                    .iter()
                    .any(|r| matches!(r, InputMismatchReason::SearchPrecedenceChanged { .. })),
                "expected SearchPrecedenceChanged, got {reasons:?}"
            );
        }
        InputRevalidationOutcome::Hit => panic!("higher-priority shadowing library must miss"),
    }

    // 2. Scoped `@owner/pkg` checkout inside Explicit home shadows `owner/pkg`.
    let scoped_home = TempDir::new().expect("scoped home");
    let owner_pkg = scoped_home.path().join("acme/math");
    write_file(
        &owner_pkg.join("faber.toml"),
        b"[package]\nname = \"math\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n\n[library]\nprovider = \"math\"\n",
    );
    write_file(
        &owner_pkg.join("src/vec.fab"),
        b"functio v() -> numerus { redde 1 }\n",
    );

    let scoped_resolver = LibraryResolver::new(scoped_home.path())
        .with_home_kind(LibraryHomeKind::Explicit)
        .without_in_tree_home();
    let scoped_imports = vec![ObservedImport {
        from_file: spec.entry.clone(),
        specifier: "@acme/math:vec".to_owned(),
        alias: "vec".to_owned(),
        import_kind: ImportBindingKind::Named,
    }];
    let scoped_baseline = capture_simple(
        &pkg,
        &spec,
        &scoped_resolver,
        default_norma(),
        &scoped_imports,
    );

    let at_owner_pkg = scoped_home.path().join("@acme/math");
    write_file(
        &at_owner_pkg.join("faber.toml"),
        b"[package]\nname = \"math\"\nversion = \"0.2.0\"\nedition = \"balbus\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n\n[library]\nprovider = \"math\"\n",
    );
    write_file(
        &at_owner_pkg.join("src/vec.fab"),
        b"functio v() -> numerus { redde 2 }\n",
    );

    let scoped_shadowed = scoped_baseline
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &scoped_resolver,
            include_proba: false,
            norma_identity: default_norma(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &scoped_imports,
        })
        .expect("revalidate scoped shadow");
    match scoped_shadowed {
        InputRevalidationOutcome::Miss { reasons, .. } => {
            assert!(
                reasons.iter().any(|reason| matches!(
                    reason,
                    InputMismatchReason::ShadowingProviderAdded { provider, .. }
                        if provider == "@acme/math"
                )),
                "expected ShadowingProviderAdded for @acme/math, got {reasons:?}"
            );
        }
        InputRevalidationOutcome::Hit => panic!("scoped shadowing library must miss"),
    }

    // 3. Adding `src/helper.fab` shadows `src/helper/main.fab`.
    write_file(
        &root.join("src/helper/main.fab"),
        b"functio h() -> numerus { redde 1 }\n",
    );
    let helper_imports = vec![ObservedImport {
        from_file: spec.entry.clone(),
        specifier: "./helper".to_owned(),
        alias: "helper".to_owned(),
        import_kind: ImportBindingKind::Named,
    }];
    let local_baseline = capture_simple(
        &pkg,
        &spec,
        &LibraryResolver::with_optional_home(None).without_in_tree_home(),
        default_norma(),
        &helper_imports,
    );
    write_file(
        &root.join("src/helper.fab"),
        b"functio h() -> numerus { redde 99 }\n",
    );
    let local_shadowed = local_baseline
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &LibraryResolver::with_optional_home(None).without_in_tree_home(),
            include_proba: false,
            norma_identity: default_norma(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &helper_imports,
        })
        .expect("revalidate local shadow");
    match local_shadowed {
        InputRevalidationOutcome::Miss { reasons, .. } => {
            assert!(
                reasons.iter().any(|reason| matches!(
                    reason,
                    InputMismatchReason::ShadowingFileAdded {
                        specifier,
                        shadowed_path,
                        ..
                    } if specifier == "./helper" && shadowed_path == "src/helper.fab"
                )),
                "expected ShadowingFileAdded for src/helper.fab, got {reasons:?}"
            );
        }
        InputRevalidationOutcome::Hit => panic!("shadowing local file must miss"),
    }
}

#[test]
fn target_directory_writes_never_affect_discovery_or_fingerprint() {
    let (_dir, root) = make_root_layout_package_dir();
    let spec = discover_package(&root).expect("discover root layout package");
    let pkg = app_package();
    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();

    let baseline = capture_simple(&pkg, &spec, &resolver, default_norma(), &[]);
    assert_eq!(baseline.source_files.len(), 1);
    assert!(baseline.source_files.contains_key("main.fab"));

    // Write generated IR cache blobs, HIR bundles, and even stray `.fab` files inside `target/`.
    write_file(&root.join("target/faber/ir/v1/blobs/deadbeef"), b"cached");
    write_file(&root.join("target/faber-hir/main.fab"), b"emitted hir");
    write_file(
        &root.join("target/scratch/generated.fab"),
        b"do not discover",
    );
    write_file(&root.join("target/debug/sample_app"), b"binary bytes");

    let after = capture_simple(&pkg, &spec, &resolver, default_norma(), &[]);
    assert_eq!(after.source_files, baseline.source_files);
    assert_eq!(after.digest, baseline.digest);

    let outcome = baseline
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: default_norma(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &[],
        })
        .expect("revalidate after target writes");
    assert_eq!(outcome, InputRevalidationOutcome::Hit);
}

#[test]
fn detects_norma_identity_mutation() {
    let (_dir, root) = make_package_dir();
    let spec = discover_package(&root).expect("discover package");
    let pkg = app_package();
    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();

    let baseline = capture_simple(&pkg, &spec, &resolver, default_norma(), &[]);
    let mutated_norma =
        NormaIdentity::new("0.1.0", "embedded", Sha256Hex::of_bytes(b"norma-v0.1.1"))
            .expect("valid norma identity");

    let outcome = baseline
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: mutated_norma.clone(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &[],
        })
        .expect("revalidate after norma mutation");

    match outcome {
        InputRevalidationOutcome::Miss { reasons, .. } => {
            assert_eq!(
                reasons,
                vec![InputMismatchReason::NormaChanged {
                    expected: default_norma(),
                    found: mutated_norma,
                }]
            );
        }
        InputRevalidationOutcome::Hit => panic!("norma identity mutation must miss"),
    }

    // Also verify `NormaIdentity::from_directory` responds to edits in a Norma checkout.
    let norma_dir = TempDir::new().expect("norma dir");
    write_file(
        &norma_dir.path().join("faber.toml"),
        b"[package]\nname = \"norma\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n\n[library]\nprovider = \"norma\"\n",
    );
    write_file(
        &norma_dir.path().join("src/io.fab"),
        b"functio scribe(textus s) {}\n",
    );
    let n1 = NormaIdentity::from_directory("0.1.0", "dir", norma_dir.path()).expect("norma id 1");
    write_file(
        &norma_dir.path().join("src/io.fab"),
        b"functio scribe(textus t) {}\n",
    );
    let n2 = NormaIdentity::from_directory("0.1.0", "dir", norma_dir.path()).expect("norma id 2");
    assert_ne!(n1.digest, n2.digest);
}

#[test]
fn detects_manifest_lock_template_data_file_and_library_changes() {
    let (_dir, root) = make_package_dir();
    let tpl_dir = TempDir::new().expect("template dir");
    write_file(
        &tpl_dir.path().join("argv.fab"),
        b"functio args() -> numerus { redde 0 }\n",
    );
    write_file(
        &root.join("faber.toml"),
        b"[package]\nname = \"sample_app\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\npack = \"locales/custom.toml\"\n",
    );
    write_file(&root.join("locales/custom.toml"), b"id = \"custom\"\n");

    let mut spec = discover_package(&root).expect("discover package");
    spec.templates
        .insert("gnu".to_owned(), tpl_dir.path().to_path_buf());

    let lib_dir = TempDir::new().expect("locked lib dir");
    write_file(
        &lib_dir.path().join("src/tensor.fab"),
        b"functio t() -> numerus { redde 1 }\n",
    );
    let mut locked = BTreeMap::new();
    locked.insert(
        "gradus".to_owned(),
        LockedLibraryPackage {
            name: "gradus".to_owned(),
            version: "0.1.0".to_owned(),
            interface_root: lib_dir.path().join("src"),
        },
    );
    let resolver = LibraryResolver::with_optional_home(None)
        .without_in_tree_home()
        .with_package_lock(BTreeMap::new(), locked);
    let imports = vec![
        ObservedImport {
            from_file: spec.entry.clone(),
            specifier: "§gnu/argv".to_owned(),
            alias: "argv".to_owned(),
            import_kind: ImportBindingKind::Named,
        },
        ObservedImport {
            from_file: spec.entry.clone(),
            specifier: "gradus:tensor".to_owned(),
            alias: "tensor".to_owned(),
            import_kind: ImportBindingKind::Named,
        },
    ];
    let pkg = app_package();
    let baseline = capture_simple(&pkg, &spec, &resolver, default_norma(), &imports);
    assert_eq!(baseline.lock_file, FileStateDigest::Absent);
    assert!(baseline.templates.contains_key("gnu"));
    assert!(
        baseline
            .package_data_files
            .contains_key("locales/custom.toml")
    );
    assert!(baseline.selected_libraries.contains_key("gradus"));

    // Mutate manifest, add empty lockfile (absent != empty!), mutate locale pack, mutate template, mutate library.
    write_file(
        &root.join("faber.toml"),
        b"[package]\nname = \"sample_app\"\nversion = \"0.2.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\npack = \"locales/custom.toml\"\n",
    );
    write_file(&root.join("faber.lock"), b"");
    write_file(&root.join("locales/custom.toml"), b"id = \"custom2\"\n");
    write_file(
        &tpl_dir.path().join("argv.fab"),
        b"functio args() -> numerus { redde 42 }\n",
    );
    write_file(
        &lib_dir.path().join("src/tensor.fab"),
        b"functio t() -> numerus { redde 99 }\n",
    );

    let outcome = baseline
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: default_norma(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &imports,
        })
        .expect("revalidate after multi-input changes");

    match outcome {
        InputRevalidationOutcome::Miss { reasons, .. } => {
            assert!(
                reasons
                    .iter()
                    .any(|r| matches!(r, InputMismatchReason::ManifestChanged { .. })),
                "expected ManifestChanged: {reasons:?}"
            );
            assert!(
                reasons
                    .iter()
                    .any(|r| matches!(r, InputMismatchReason::LockChanged { .. })),
                "expected LockChanged (absent -> empty file): {reasons:?}"
            );
            assert!(
                reasons.iter().any(|r| matches!(
                    r,
                    InputMismatchReason::PackageDataFileChanged { path, .. }
                        if path == "locales/custom.toml"
                )),
                "expected PackageDataFileChanged: {reasons:?}"
            );
            assert!(
                reasons.iter().any(|r| matches!(
                    r,
                    InputMismatchReason::TemplateChanged { name, .. } if name == "gnu"
                )),
                "expected TemplateChanged: {reasons:?}"
            );
            assert!(
                reasons.iter().any(|r| matches!(
                    r,
                    InputMismatchReason::LibraryChanged { provider, .. } if provider == "gradus"
                )),
                "expected LibraryChanged: {reasons:?}"
            );
        }
        InputRevalidationOutcome::Hit => panic!("multi-input changes must miss"),
    }
}

#[test]
fn same_basename_modules_in_different_directories_stay_distinct() {
    let (_dir, root) = make_package_dir();
    write_file(
        &root.join("src/a/util.fab"),
        b"functio a() -> numerus { redde 1 }\n",
    );
    write_file(
        &root.join("src/b/util.fab"),
        b"functio b() -> numerus { redde 2 }\n",
    );
    let spec = discover_package(&root).expect("discover package");
    let pkg = app_package();
    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();

    let fp = capture_simple(&pkg, &spec, &resolver, default_norma(), &[]);
    assert!(fp.source_files.contains_key("src/a/util.fab"));
    assert!(fp.source_files.contains_key("src/b/util.fab"));
    assert_ne!(
        fp.source_files["src/a/util.fab"],
        fp.source_files["src/b/util.fab"]
    );
}

#[test]
fn embedded_norma_fallback_binds_to_norma_identity_without_full_tree_scan() {
    let (_dir, root) = make_package_dir();
    let embedded_home = TempDir::new().expect("embedded home");
    let norma_root = embedded_home.path().join("norma");
    write_file(
        &norma_root.join("faber.toml"),
        b"[package]\nname = \"norma\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n\n[library]\nprovider = \"norma\"\n",
    );
    write_file(
        &norma_root.join("src/console.fab"),
        b"functio print(textus s) {}\n",
    );
    // An unrelated file under norma/src should not be read when using the embedded fallback.
    write_file(&norma_root.join("src/unrelated.fab"), b"unrelated-v1");

    let spec = discover_package(&root).expect("discover package");
    let pkg = app_package();
    let resolver = LibraryResolver::with_optional_home(Some(embedded_home.path().to_path_buf()))
        .with_norma_fallback_home(Some(embedded_home.path().to_path_buf()))
        .without_in_tree_home();
    let imports = vec![ObservedImport {
        from_file: root.join("src/main.fab"),
        specifier: "norma:console".to_owned(),
        alias: "console".to_owned(),
        import_kind: ImportBindingKind::Named,
    }];
    let embedded_v1 = NormaIdentity::new(
        "1.40.0",
        "embedded:deadbeef",
        Sha256Hex::of_bytes(b"embedded-norma-v1"),
    )
    .expect("valid norma identity");

    let fp = capture_simple(&pkg, &spec, &resolver, embedded_v1.clone(), &imports);
    let norma_snap = fp
        .selected_libraries
        .get("norma")
        .expect("norma snapshot recorded");
    assert_eq!(norma_snap.source_files.len(), 1);
    assert_eq!(
        norma_snap.source_files.get("embedded-norma"),
        Some(&embedded_v1.digest)
    );

    // Changing the embedded norma identity invalidates the fingerprint.
    let embedded_v2 = NormaIdentity::new(
        "1.40.0",
        "embedded:cafebabe",
        Sha256Hex::of_bytes(b"embedded-norma-v2"),
    )
    .expect("valid norma identity");
    let outcome = fp
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: embedded_v2,
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &imports,
        })
        .expect("revalidate after embedded norma bump");
    assert!(
        matches!(outcome, InputRevalidationOutcome::Miss { .. }),
        "expected miss after embedded norma identity change: {outcome:?}"
    );

    // Mutating the actually imported interface file still invalidates via resolved_imports.
    write_file(
        &norma_root.join("src/console.fab"),
        b"functio print(textus s) { redde }\n",
    );
    let iface_outcome = fp
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: embedded_v1,
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &imports,
        })
        .expect("revalidate after interface mutation");
    assert!(
        matches!(iface_outcome, InputRevalidationOutcome::Miss { .. }),
        "expected miss after console.fab mutation: {iface_outcome:?}"
    );
}

#[test]
fn scan_library_specifiers_filters_comments_and_invalid_forms() {
    let sample = br#"
        # import from "ignored:comment" let x
        import from "sublib:token" let token
        importa ex "@org/pkg:deep/mod" mod
        let url = "https://example.com"
        let rel = "./local"
        let parent = "../up"
        let bad_double = "a:b:c"
        let bad_dot = "a:../escape"
        let escaped = "no\"sub:mod"
    "#;
    let found = super::scan_library_specifiers_in_bytes(sample);
    assert!(found.contains("sublib:token"), "{found:?}");
    assert!(found.contains("@org/pkg:deep/mod"), "{found:?}");
    assert!(!found.contains("ignored:comment"), "{found:?}");
    assert!(!found.contains("https://example.com"), "{found:?}");
    assert!(!found.contains("./local"), "{found:?}");
    assert!(!found.contains("../up"), "{found:?}");
    assert!(!found.contains("a:b:c"), "{found:?}");
    assert!(!found.contains("a:../escape"), "{found:?}");
    assert!(!found.contains("sub:mod"), "{found:?}");
}

#[test]
fn transitive_external_library_edit_invalidates_fingerprint() {
    let (_pkg_dir, root) = make_package_dir();
    let home_dir = TempDir::new().expect("home tempdir");
    let home = home_dir.path();

    make_library_provider(
        home,
        "extlib",
        "badge",
        b"import from \"sublib:token\" let token\n@ public\nfn badge() -> int { return token.val() }\n",
    );
    make_library_provider(
        home,
        "sublib",
        "token",
        b"importa ex \"deeplib:core\" core\n@ public\nfn val() -> int { return core.id() }\n",
    );
    make_library_provider(
        home,
        "deeplib",
        "core",
        b"@ public\nfn id() -> int { return 1 }\n",
    );

    let spec = discover_package(&root).expect("discover package");
    let resolver = LibraryResolver::new(home);
    let pkg = app_package();
    let imports = vec![ObservedImport {
        from_file: root.join("src/main.fab"),
        specifier: "extlib:badge".to_owned(),
        alias: "badge".to_owned(),
        import_kind: ImportBindingKind::Named,
    }];

    let baseline = capture_simple(&pkg, &spec, &resolver, default_norma(), &imports);
    assert!(baseline.selected_libraries.contains_key("extlib"));
    assert!(baseline.selected_libraries.contains_key("sublib"));
    assert!(baseline.selected_libraries.contains_key("deeplib"));

    let unchanged = baseline
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: default_norma(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &imports,
        })
        .expect("revalidate unchanged");
    assert_eq!(unchanged, InputRevalidationOutcome::Hit);

    // Editing a transitive external library source must invalidate the fingerprint.
    write_file(
        &home.join("sublib/src/token.fab"),
        b"importa ex \"deeplib:core\" core\n@ public\nfn val() -> int { return core.id() + 1 }\n",
    );
    let sub_miss = baseline
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: default_norma(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &imports,
        })
        .expect("revalidate after sublib edit");
    match sub_miss {
        InputRevalidationOutcome::Miss { reasons, .. } => {
            assert!(
                reasons.iter().any(|r| matches!(
                    r,
                    InputMismatchReason::LibraryChanged { provider, .. } if provider == "sublib"
                )),
                "expected LibraryChanged for sublib, got {reasons:?}"
            );
        }
        InputRevalidationOutcome::Hit => panic!("expected miss after transitive sublib edit"),
    }

    // Editing a second-hop transitive library manifest must also invalidate.
    let updated = capture_simple(&pkg, &spec, &resolver, default_norma(), &imports);
    write_file(
        &home.join("deeplib/faber.toml"),
        b"[package]\nname = \"deeplib\"\nversion = \"0.2.0\"\nedition = \"balbus\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n\n[library]\nprovider = \"deeplib\"\n",
    );
    let deep_miss = updated
        .revalidate(&InputCaptureContext {
            package: &pkg,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity: default_norma(),
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &imports,
        })
        .expect("revalidate after deeplib manifest edit");
    match deep_miss {
        InputRevalidationOutcome::Miss { reasons, .. } => {
            assert!(
                reasons.iter().any(|r| matches!(
                    r,
                    InputMismatchReason::LibraryChanged { provider, .. } if provider == "deeplib"
                )),
                "expected LibraryChanged for deeplib, got {reasons:?}"
            );
        }
        InputRevalidationOutcome::Hit => panic!("expected miss after deeplib manifest edit"),
    }
}

#[test]
fn transitive_library_cycle_terminates_cleanly() {
    let (_pkg_dir, root) = make_package_dir();
    let home_dir = TempDir::new().expect("home tempdir");
    let home = home_dir.path();

    make_library_provider(
        home,
        "extlib",
        "badge",
        b"import from \"sublib:token\" let token\n@ public\nfn badge() -> int { return 1 }\n",
    );
    make_library_provider(
        home,
        "sublib",
        "token",
        b"import from \"extlib:badge\" let badge\n@ public\nfn token() -> int { return 2 }\n",
    );

    let spec = discover_package(&root).expect("discover package");
    let resolver = LibraryResolver::new(home);
    let pkg = app_package();
    let imports = vec![ObservedImport {
        from_file: root.join("src/main.fab"),
        specifier: "extlib:badge".to_owned(),
        alias: "badge".to_owned(),
        import_kind: ImportBindingKind::Named,
    }];

    let fp = capture_simple(&pkg, &spec, &resolver, default_norma(), &imports);
    assert!(fp.selected_libraries.contains_key("extlib"));
    assert!(fp.selected_libraries.contains_key("sublib"));
}

#[allow(clippy::too_many_lines)]
fn build_portable_workspace(root: &Path) -> (PackageSpec, LibraryResolver, Vec<ObservedImport>) {
    let pkg_root = root.join("pkg");
    let ext_tpl = root.join("external_tpl");
    let locked_dep = root.join("locked_dep");
    let unused_locked = root.join("unused_locked");
    let home = root.join("home");
    let fallback = root.join("runtime");
    let in_tree = root.join("in_tree_lib");

    write_file(
        &pkg_root.join("faber.toml"),
        b"[package]\nname = \"sample_app\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    );
    write_file(
        &pkg_root.join("src/main.fab"),
        b"importa ex \"./util\" util\nimporta ex \"extlib:badge\" badge\nimporta ex \"norma:io\" io\nimporta ex \"gradus:tensor\" tensor\nmain {}\n",
    );
    write_file(
        &pkg_root.join("src/util.fab"),
        b"functio alpha() -> numerus { redde 1 }\n",
    );
    write_file(
        &pkg_root.join("templates/local_tpl/helper.fab"),
        b"functio h() -> numerus { redde 7 }\n",
    );
    write_file(
        &ext_tpl.join("argv.fab"),
        b"functio args() -> numerus { redde 0 }\n",
    );

    write_file(
        &locked_dep.join("faber.toml"),
        b"[package]\nname = \"gradus\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n\n[library]\nprovider = \"gradus\"\n",
    );
    write_file(
        &locked_dep.join("src/tensor.fab"),
        b"functio t() -> numerus { redde 1 }\n",
    );
    write_file(
        &unused_locked.join("faber.toml"),
        b"[package]\nname = \"extra_lock\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n\n[library]\nprovider = \"extra_lock\"\n",
    );
    write_file(
        &unused_locked.join("src/mod.fab"),
        b"functio u() -> numerus { redde 3 }\n",
    );

    make_library_provider(
        &home,
        "extlib",
        "badge",
        b"import from \"sublib:token\" let token\n@ public\nfn badge() -> int { return token.val() }\n",
    );
    make_library_provider(
        &home,
        "sublib",
        "token",
        b"@ public\nfn val() -> int { return 1 }\n",
    );
    make_library_provider(&fallback, "norma", "io", b"functio print(textus s) {}\n");
    fs::create_dir_all(&in_tree).expect("create in_tree dir");

    let mut spec = discover_package(&pkg_root).expect("discover package");
    spec.templates
        .insert("local".to_owned(), pkg_root.join("templates/local_tpl"));
    spec.templates.insert("ext".to_owned(), ext_tpl);

    let mut locked = BTreeMap::new();
    locked.insert(
        "gradus".to_owned(),
        LockedLibraryPackage {
            name: "gradus".to_owned(),
            version: "0.1.0".to_owned(),
            interface_root: locked_dep.join("src"),
        },
    );
    locked.insert(
        "extra_lock".to_owned(),
        LockedLibraryPackage {
            name: "extra_lock".to_owned(),
            version: "0.1.0".to_owned(),
            interface_root: unused_locked.join("src"),
        },
    );
    locked.insert(
        "sample_app".to_owned(),
        LockedLibraryPackage {
            name: "sample_app".to_owned(),
            version: "0.1.0".to_owned(),
            interface_root: pkg_root.join("src"),
        },
    );

    let resolver = LibraryResolver::new(&home)
        .with_norma_fallback_home(Some(fallback))
        .with_package_lock(BTreeMap::new(), locked);
    let imports = vec![
        ObservedImport {
            from_file: spec.entry.clone(),
            specifier: "./util".to_owned(),
            alias: "util".to_owned(),
            import_kind: ImportBindingKind::Named,
        },
        ObservedImport {
            from_file: spec.entry.clone(),
            specifier: "§local/helper".to_owned(),
            alias: "helper".to_owned(),
            import_kind: ImportBindingKind::Named,
        },
        ObservedImport {
            from_file: spec.entry.clone(),
            specifier: "§ext/argv".to_owned(),
            alias: "argv".to_owned(),
            import_kind: ImportBindingKind::Named,
        },
        ObservedImport {
            from_file: spec.entry.clone(),
            specifier: "extlib:badge".to_owned(),
            alias: "badge".to_owned(),
            import_kind: ImportBindingKind::Named,
        },
        ObservedImport {
            from_file: spec.entry.clone(),
            specifier: "norma:io".to_owned(),
            alias: "io".to_owned(),
            import_kind: ImportBindingKind::Named,
        },
        ObservedImport {
            from_file: spec.entry.clone(),
            specifier: "gradus:tensor".to_owned(),
            alias: "tensor".to_owned(),
            import_kind: ImportBindingKind::Named,
        },
        ObservedImport {
            from_file: spec.entry.clone(),
            specifier: "missing_lib:foo".to_owned(),
            alias: "foo".to_owned(),
            import_kind: ImportBindingKind::Named,
        },
    ];
    (spec, resolver, imports)
}

#[test]
fn identical_package_across_checkout_and_home_dirs_matches_digest_and_json() {
    let dir_a = TempDir::new().expect("tempdir a");
    let dir_b = TempDir::new().expect("tempdir b");
    let checkout_a = dir_a.path().join("checkout-alpha");
    let checkout_b = dir_b.path().join("checkout-beta");

    let (spec_a, resolver_a, imports_a) = build_portable_workspace(&checkout_a);
    let (spec_b, resolver_b, imports_b) = build_portable_workspace(&checkout_b);
    let pkg = app_package();

    let fp_a = capture_simple(&pkg, &spec_a, &resolver_a, default_norma(), &imports_a);
    let fp_b = capture_simple(&pkg, &spec_b, &resolver_b, default_norma(), &imports_b);

    assert_eq!(fp_a.digest, fp_b.digest);
    assert_eq!(fp_a.diff_against(&fp_b), InputRevalidationOutcome::Hit);

    let json_a = fp_a.to_canonical_json().expect("json a");
    let json_b = fp_b.to_canonical_json().expect("json b");
    assert_eq!(json_a, json_b);

    // Ensure no host checkout paths leak into canonical JSON.
    for forbidden in [
        "checkout-alpha",
        "checkout-beta",
        &dir_a.path().to_string_lossy().replace('\\', "/"),
        &dir_b.path().to_string_lossy().replace('\\', "/"),
    ] {
        assert!(
            !json_a.contains(forbidden),
            "canonical JSON leaked host path `{forbidden}`: {json_a}"
        );
    }
    assert_eq!(fp_a.templates["local"].root_path, "templates/local_tpl");
    assert_eq!(fp_a.templates["ext"].root_path, "<external>");
}

#[test]
fn cross_home_changes_in_library_manifest_lock_inventory_or_locked_dep_invalidate() {
    let dir_a = TempDir::new().expect("tempdir a");
    let dir_b = TempDir::new().expect("tempdir b");
    let checkout_a = dir_a.path().join("checkout-a");
    let checkout_b = dir_b.path().join("checkout-b");

    let (spec_a, resolver_a, imports_a) = build_portable_workspace(&checkout_a);
    let pkg = app_package();
    let baseline = capture_simple(&pkg, &spec_a, &resolver_a, default_norma(), &imports_a);

    // 1. Source edit under HOME_B in transitive external library.
    let (spec_b, resolver_b, imports_b) = build_portable_workspace(&checkout_b);
    write_file(
        &checkout_b.join("home/sublib/src/token.fab"),
        b"@ public\nfn val() -> int { return 99 }\n",
    );
    let fp_src = capture_simple(&pkg, &spec_b, &resolver_b, default_norma(), &imports_b);
    assert_ne!(baseline.digest, fp_src.digest);
    assert!(matches!(
        baseline.diff_against(&fp_src),
        InputRevalidationOutcome::Miss { .. }
    ));

    // 2. Manifest edit under HOME_B.
    let dir_c = TempDir::new().expect("tempdir c");
    let checkout_c = dir_c.path().join("checkout-c");
    let (spec_c, resolver_c, imports_c) = build_portable_workspace(&checkout_c);
    write_file(
        &checkout_c.join("home/extlib/faber.toml"),
        b"[package]\nname = \"extlib\"\nversion = \"0.9.0\"\nedition = \"balbus\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n\n[library]\nprovider = \"extlib\"\n",
    );
    let fp_manifest = capture_simple(&pkg, &spec_c, &resolver_c, default_norma(), &imports_c);
    assert_ne!(baseline.digest, fp_manifest.digest);

    // 3. Adding a lockfile inside resolved library under HOME_D.
    let dir_d = TempDir::new().expect("tempdir d");
    let checkout_d = dir_d.path().join("checkout-d");
    let (spec_d, resolver_d, imports_d) = build_portable_workspace(&checkout_d);
    write_file(&checkout_d.join("home/extlib/faber.lock"), b"");
    let fp_lock = capture_simple(&pkg, &spec_d, &resolver_d, default_norma(), &imports_d);
    assert_ne!(baseline.digest, fp_lock.digest);

    // 4. Adding an extra provider directory into HOME_E inventory.
    let dir_e = TempDir::new().expect("tempdir e");
    let checkout_e = dir_e.path().join("checkout-e");
    let (spec_e, resolver_e, imports_e) = build_portable_workspace(&checkout_e);
    fs::create_dir_all(checkout_e.join("home/shadow_pkg")).expect("create shadow dir");
    let fp_inv = capture_simple(&pkg, &spec_e, &resolver_e, default_norma(), &imports_e);
    assert_ne!(baseline.digest, fp_inv.digest);

    // 5. Editing an unimported external locked dependency still invalidates via content digest.
    let dir_f = TempDir::new().expect("tempdir f");
    let checkout_f = dir_f.path().join("checkout-f");
    let (spec_f, resolver_f, imports_f) = build_portable_workspace(&checkout_f);
    write_file(
        &checkout_f.join("unused_locked/src/mod.fab"),
        b"functio u() -> numerus { redde 42 }\n",
    );
    let fp_locked = capture_simple(&pkg, &spec_f, &resolver_f, default_norma(), &imports_f);
    assert_ne!(baseline.digest, fp_locked.digest);
    assert!(matches!(
        baseline.diff_against(&fp_locked),
        InputRevalidationOutcome::Miss { reasons, .. }
            if reasons.iter().any(|r| matches!(r, InputMismatchReason::SearchPrecedenceChanged { .. }))
    ));

    // 6. Changing LibraryHomePolicy (Explicit -> Managed) invalidates.
    let managed_resolver = resolver_a.clone().with_home_kind(LibraryHomeKind::Managed);
    let fp_managed = capture_simple(
        &pkg,
        &spec_a,
        &managed_resolver,
        default_norma(),
        &imports_a,
    );
    assert_ne!(baseline.digest, fp_managed.digest);

    // 7. Shadowing norma from fallback home in primary home invalidates.
    let dir_g = TempDir::new().expect("tempdir g");
    let checkout_g = dir_g.path().join("checkout-g");
    let (spec_g, resolver_g, imports_g) = build_portable_workspace(&checkout_g);
    make_library_provider(
        &checkout_g.join("home"),
        "norma",
        "io",
        b"functio print(textus s) {}\n",
    );
    let fp_shadow = capture_simple(&pkg, &spec_g, &resolver_g, default_norma(), &imports_g);
    assert_ne!(baseline.digest, fp_shadow.digest);
    assert!(matches!(
        baseline.diff_against(&fp_shadow),
        InputRevalidationOutcome::Miss { reasons, .. }
            if reasons.iter().any(|r| matches!(
                r,
                InputMismatchReason::ShadowingProviderAdded { provider, .. } if provider == "norma"
            ))
    ));
}
