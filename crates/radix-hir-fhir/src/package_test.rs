use super::*;
use crate::artifact::SCHEMA_VERSION;
use crate::test_support::stub_artifact;

// Exercise the manifest invariants shared by bundle and package readers.
fn stub_module(path: &str, is_entry: bool) -> FhirPackageModule {
    let artifact = stub_artifact();
    let unit = crate::encode(&artifact).expect("encode stub unit");
    FhirPackageModule {
        path: path.to_owned(),
        module_segments: vec![path.to_owned()],
        is_entry,
        export_names: vec![],
        local_links: vec![],
        library_imports: vec![],
        source_hash: artifact.source_identity.content_hash.clone(),
        unit_schema_version: SCHEMA_VERSION,
        unit,
    }
}

fn stub_package() -> FhirPackage {
    FhirPackage {
        package_schema_version: PACKAGE_SCHEMA_VERSION,
        identity: PackageIdentityWire {
            name: "exemplum".to_owned(),
            version: "1.0.0".to_owned(),
            edition: "balbus".to_owned(),
        },
        entry_path: "src/main.fab".to_owned(),
        entry_frontmatter: None,
        modules: vec![stub_module("src/main.fab", true)],
        dependencies: vec![PackageDependencyWire {
            name: "norma".to_owned(),
            version: "1.0.0".to_owned(),
            lock_identity: "path:/tmp/norma".to_owned(),
            checksum: None,
        }],
    }
}

#[test]
fn bundle_rejects_unsupported_schema_version() {
    let mut manifest = BundleManifest::from(&stub_package());
    manifest.bundle_schema_version = BUNDLE_SCHEMA_VERSION + 1;
    assert!(matches!(
        validate_bundle_manifest(&manifest),
        Err(FhirPackageError::UnsupportedPackageSchemaVersion { found, expected })
            if found == BUNDLE_SCHEMA_VERSION + 1 && expected == BUNDLE_SCHEMA_VERSION
    ));
}

#[test]
fn package_rejects_duplicate_module_paths() {
    let mut pkg = stub_package();
    pkg.modules.push(stub_module("src/main.fab", false));
    assert!(matches!(
        validate_bundle_manifest(&BundleManifest::from(&pkg)),
        Err(FhirPackageError::DuplicateModulePath { path }) if path == "src/main.fab"
    ));
}

#[test]
fn package_rejects_unsorted_module_table() {
    let mut pkg = stub_package();
    pkg.modules = vec![
        stub_module("src/zeta.fab", false),
        stub_module("src/main.fab", true),
    ];
    assert!(matches!(
        validate_bundle_manifest(&BundleManifest::from(&pkg)),
        Err(FhirPackageError::Unsorted { what }) if what == "module table"
    ));
}

#[test]
fn package_rejects_missing_entry() {
    let mut pkg = stub_package();
    pkg.entry_path = "src/absent.fab".to_owned();
    match validate_bundle_manifest(&BundleManifest::from(&pkg)) {
        Err(FhirPackageError::MissingEntry { entry }) => {
            assert_eq!(entry, "src/absent.fab");
        }
        other => panic!("expected MissingEntry, got {other:?}"),
    }
}

#[test]
fn package_rejects_entry_flag_inconsistent_with_entry_path() {
    let mut pkg = stub_package();
    pkg.modules[0].is_entry = false;
    assert!(matches!(
        validate_bundle_manifest(&BundleManifest::from(&pkg)),
        Err(FhirPackageError::MissingEntry { .. })
    ));
}

#[test]
fn package_rejects_duplicate_dependencies() {
    let mut pkg = stub_package();
    pkg.dependencies.push(PackageDependencyWire {
        name: "norma".to_owned(),
        version: "2.0.0".to_owned(),
        lock_identity: "path:/tmp/norma2".to_owned(),
        checksum: None,
    });
    assert!(matches!(
        validate_bundle_manifest(&BundleManifest::from(&pkg)),
        Err(FhirPackageError::MissingDependencyArtifact { name, .. }) if name == "norma"
    ));
}

#[test]
fn package_rejects_unsorted_dependencies() {
    let mut pkg = stub_package();
    pkg.dependencies.push(PackageDependencyWire {
        name: "triga".to_owned(),
        version: "1.0.0".to_owned(),
        lock_identity: "path:/tmp/triga".to_owned(),
        checksum: None,
    });
    pkg.dependencies.reverse();
    assert!(matches!(
        validate_bundle_manifest(&BundleManifest::from(&pkg)),
        Err(FhirPackageError::Unsorted { what }) if what == "dependencies"
    ));
}

#[test]
fn package_rejects_dangling_local_link() {
    let mut pkg = stub_package();
    pkg.modules[0].local_links = vec![LocalLinkWire {
        binding: "ut".to_owned(),
        target: "src/absent.fab".to_owned(),
    }];
    match validate_bundle_manifest(&BundleManifest::from(&pkg)) {
        Err(FhirPackageError::DanglingModuleRef { from, to }) => {
            assert_eq!(from, "src/main.fab");
            assert_eq!(to, "src/absent.fab");
        }
        other => panic!("expected DanglingModuleRef, got {other:?}"),
    }
}

#[test]
fn package_rejects_duplicate_local_link_binding() {
    let mut pkg = stub_package();
    pkg.modules = vec![
        stub_module("src/aux.fab", false),
        stub_module("src/main.fab", true),
    ];
    pkg.modules[1].local_links = vec![
        LocalLinkWire {
            binding: "ut".to_owned(),
            target: "src/aux.fab".to_owned(),
        },
        LocalLinkWire {
            binding: "ut".to_owned(),
            target: "src/aux.fab".to_owned(),
        },
    ];
    assert!(matches!(
        validate_bundle_manifest(&BundleManifest::from(&pkg)),
        Err(FhirPackageError::DanglingModuleRef { .. })
    ));
}

#[test]
fn package_accepts_valid_local_link() {
    let mut pkg = stub_package();
    pkg.modules = vec![
        stub_module("src/aux.fab", false),
        stub_module("src/main.fab", true),
    ];
    pkg.modules[1].local_links = vec![LocalLinkWire {
        binding: "ut".to_owned(),
        target: "src/aux.fab".to_owned(),
    }];
    validate_bundle_manifest(&BundleManifest::from(&pkg)).expect("valid link validates");
}

#[test]
fn package_validates_identity_edition_on_decode() {
    for valid in ["balbus", "hyginus"] {
        let mut pkg = stub_package();
        pkg.identity.edition = valid.to_owned();
        validate_bundle_manifest(&BundleManifest::from(&pkg)).expect("valid edition must validate");
    }

    for invalid in ["", "2026", "Balbus", " balbus ", "unknown"] {
        let mut pkg = stub_package();
        pkg.identity.edition = invalid.to_owned();
        match validate_bundle_manifest(&BundleManifest::from(&pkg)) {
            Err(FhirPackageError::UnsupportedEdition { found, accepted }) => {
                assert_eq!(found, invalid);
                assert_eq!(accepted, radix_lexer::Edition::accepted_names());
            }
            other => panic!("expected UnsupportedEdition for '{invalid}', got {other:?}"),
        }
    }
}
