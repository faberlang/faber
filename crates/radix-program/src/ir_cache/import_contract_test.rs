use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use radix_module::driver::Config;
use radix_module::program::{program_declaration_surface, program_export_surface};
use radix_module::semantic::deprecated_io::CONSOLE;
use radix_module::semantic::passes::visibility_annotation::VisibilityTier;
use tempfile::TempDir;

use super::{
    ContractAccessSeam, ContractEdgeOrigin, ContractTargetIdentity, ContractVisibilityTier,
    IMPORT_CONTRACT_SCHEMA_VERSION, ImportBindingForm, ImportContractCaptureContext,
    ImportContractEligibility, ImportContractError, ImportContractMismatchReason,
    ImportContractVerification, ImportReexportVisibility, ResolvedImportContract,
    UnsupportedSeamReason,
};
use crate::PackageFile;
use crate::analyze::load_package_with_config;
use crate::discovery::{PackageSpec, discover_package};
use crate::ir_cache::{LogicalModuleId, PackageInstanceId, Sha256Hex};
use crate::library::{LibraryInterfaceCache, LibraryResolver};
use crate::paths::normalize_path;
use crate::test_support::{test_analysis_seams, test_locale_pack};

const BASE_MANIFEST: &str = r#"[package]
name = "contract_sample"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[locale]
locale = "en"
"#;

fn app_package() -> PackageInstanceId {
    PackageInstanceId::new("contract_sample", "0.1.0", "root").expect("valid package id")
}

fn write_file(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(path, contents).expect("write file");
}

fn in_tree_lib_home() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native")
}

fn make_library_provider(home: &Path, name: &str, version: &str, module: &str, body: &str) {
    let pkg_dir = home.join(name);
    write_file(
        &pkg_dir.join("faber.toml"),
        &format!(
            "[package]\nname = \"{name}\"\nversion = \"{version}\"\nedition = \"balbus\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n\n[library]\nprovider = \"{name}\"\n\n[locale]\nlocale = \"en\"\n"
        ),
    );
    write_file(&pkg_dir.join("src").join(format!("{module}.fab")), body);
}

struct LoadedSurface {
    spec: PackageSpec,
    files: Vec<PackageFile>,
    export_surfaces: BTreeMap<PathBuf, BTreeMap<String, VisibilityTier>>,
    declaration_surfaces: BTreeMap<PathBuf, BTreeMap<String, VisibilityTier>>,
}

impl LoadedSurface {
    fn from_dir(root: &Path, resolver: &LibraryResolver, include_tests: bool) -> Self {
        let spec = discover_package(root).expect("discover package");
        let seams = test_analysis_seams();
        let files = load_package_with_config(
            &spec,
            resolver,
            &Config::default(),
            include_tests,
            None,
            &seams,
        )
        .expect("load package");
        let export_surfaces = files
            .iter()
            .map(|f| {
                (
                    f.path.clone(),
                    program_export_surface(&f.program, &f.interner),
                )
            })
            .collect();
        let declaration_surfaces = files
            .iter()
            .map(|f| {
                (
                    f.path.clone(),
                    program_declaration_surface(&f.program, &f.interner),
                )
            })
            .collect();
        Self {
            spec,
            files,
            export_surfaces,
            declaration_surfaces,
        }
    }

    fn capture_file(
        &self,
        package: &PackageInstanceId,
        file_path: &Path,
        resolver: &LibraryResolver,
        cache: &mut LibraryInterfaceCache,
    ) -> ResolvedImportContract {
        let target = normalize_path(file_path);
        let files_by_path: BTreeMap<PathBuf, &PackageFile> =
            self.files.iter().map(|f| (f.path.clone(), f)).collect();
        let file = files_by_path
            .get(&target)
            .copied()
            .unwrap_or_else(|| panic!("missing loaded file {}", target.display()));
        let mut ctx = ImportContractCaptureContext {
            package,
            spec: &self.spec,
            file,
            files_by_path: &files_by_path,
            export_surfaces_by_path: &self.export_surfaces,
            declaration_surfaces_by_path: &self.declaration_surfaces,
            library_resolver: resolver,
            library_cache: cache,
        };
        ResolvedImportContract::capture(&mut ctx).expect("capture import contract")
    }

    fn capture_file_strict(
        &self,
        package: &PackageInstanceId,
        file_path: &Path,
        resolver: &LibraryResolver,
        cache: &mut LibraryInterfaceCache,
    ) -> Result<ResolvedImportContract, ImportContractError> {
        let target = normalize_path(file_path);
        let files_by_path: BTreeMap<PathBuf, &PackageFile> =
            self.files.iter().map(|f| (f.path.clone(), f)).collect();
        let file = files_by_path
            .get(&target)
            .copied()
            .unwrap_or_else(|| panic!("missing loaded file {}", target.display()));
        let mut ctx = ImportContractCaptureContext {
            package,
            spec: &self.spec,
            file,
            files_by_path: &files_by_path,
            export_surfaces_by_path: &self.export_surfaces,
            declaration_surfaces_by_path: &self.declaration_surfaces,
            library_resolver: resolver,
            library_cache: cache,
        };
        ResolvedImportContract::capture_strict(&mut ctx)
    }
}

fn cache_with_en_locale() -> LibraryInterfaceCache {
    let config = Config::default().with_library_home(in_tree_lib_home());
    LibraryInterfaceCache::with_config(&config).with_locale_loader(test_locale_pack)
}

#[test]
fn canonical_json_round_trip_and_schema_version_rejection() {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();
    write_file(&root.join("faber.toml"), BASE_MANIFEST);
    write_file(
        &root.join("src/geometry.fab"),
        r#"+++ toml
locale = "en"

+++ faber
module geom

@ public
fn area(signed w, signed h) → signed {
    return w * h
}

@ internal
fn scale_factor() → signed {
    return 2
}

fn private_helper() → signed {
    return 42
}
"#,
    );
    write_file(
        &root.join("src/main.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "./geometry" public

import from "./geometry" let { area as rect_area }

main {
}
"#,
    );

    let resolver = LibraryResolver::with_optional_home(Some(in_tree_lib_home()));
    let loaded = LoadedSurface::from_dir(root, &resolver, false);
    let mut cache = cache_with_en_locale();
    let pkg = app_package();

    let contract = loaded.capture_file(&pkg, &loaded.spec.entry, &resolver, &mut cache);
    assert_eq!(contract.schema_version, IMPORT_CONTRACT_SCHEMA_VERSION);
    assert_eq!(contract.eligibility, ImportContractEligibility::Eligible);
    contract.verify_digest().expect("digest valid");
    contract.validate().expect("contract validates");

    // Re-exported default `regio` name binding recorded with visibility + full declaration inventory.
    let geom = contract
        .namespace_bindings
        .get("geom")
        .expect("geom default-name binding");
    assert_eq!(geom.visibility, ImportReexportVisibility::Public);
    assert!(contract.reexported_bindings.contains("geom"));
    assert_eq!(geom.access_seam, ContractAccessSeam::SamePackage);
    assert_eq!(
        contract
            .default_import_names
            .get("./geometry")
            .map(String::as_str),
        Some("geom")
    );
    assert!(matches!(
        &geom.binding_form,
        ImportBindingForm::Named {
            default_import_name: Some(name),
            ..
        } if name == "geom"
    ));
    assert_eq!(
        geom.exported_surface.get("area"),
        Some(&ContractVisibilityTier::Public)
    );
    assert_eq!(
        geom.exported_surface.get("scale_factor"),
        Some(&ContractVisibilityTier::Internal)
    );
    assert!(!geom.exported_surface.contains_key("private_helper"));
    assert_eq!(
        geom.declaration_inventory.get("private_helper"),
        Some(&ContractVisibilityTier::Private)
    );

    // Selective binding with alias preserved.
    assert_eq!(contract.selective_imports.len(), 1);
    let sel = &contract.selective_imports[0];
    assert_eq!(sel.specifier, "./geometry");
    assert_eq!(sel.members.len(), 1);
    assert_eq!(sel.members[0].exported_name, "area");
    assert_eq!(sel.members[0].local_binding, "rect_area");
    assert!(sel.members[0].aliased);

    // Canonical JSON round-trip and determinism across repeated capture.
    let json_a = contract.to_canonical_json().expect("encode json");
    let decoded = ResolvedImportContract::from_canonical_json(&json_a).expect("decode json");
    assert_eq!(decoded, contract);
    let contract_b = loaded.capture_file(&pkg, &loaded.spec.entry, &resolver, &mut cache);
    assert_eq!(contract_b.digest, contract.digest);
    assert_eq!(contract_b.to_canonical_json().expect("encode b"), json_a);

    // Unsupported/missing/invalid schema versions rejected with typed errors.
    let wrong_version = json_a.replace(
        &format!("\"schema_version\":{IMPORT_CONTRACT_SCHEMA_VERSION}"),
        "\"schema_version\":99",
    );
    assert_eq!(
        ResolvedImportContract::from_canonical_json(&wrong_version),
        Err(ImportContractError::UnsupportedSchemaVersion {
            found: 99,
            expected: IMPORT_CONTRACT_SCHEMA_VERSION,
        })
    );
    let missing_version = json_a.replace(
        &format!("\"schema_version\":{IMPORT_CONTRACT_SCHEMA_VERSION},"),
        "",
    );
    assert_eq!(
        ResolvedImportContract::from_canonical_json(&missing_version),
        Err(ImportContractError::MissingSchemaVersion)
    );
    let bad_version = json_a.replace(
        &format!("\"schema_version\":{IMPORT_CONTRACT_SCHEMA_VERSION}"),
        "\"schema_version\":\"1\"",
    );
    assert!(matches!(
        ResolvedImportContract::from_canonical_json(&bad_version),
        Err(ImportContractError::InvalidSchemaVersion { .. })
    ));

    // Tampered digest rejected.
    let mut tampered = contract.clone();
    tampered.digest = Sha256Hex::of_bytes(b"tampered");
    assert!(matches!(
        tampered.validate(),
        Err(ImportContractError::DigestMismatch { .. })
    ));
}

#[test]
fn diamond_package_reconstruction_and_live_contract_match() {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();
    write_file(&root.join("faber.toml"), BASE_MANIFEST);
    write_file(
        &root.join("src/shared.fab"),
        r#"+++ toml
locale = "en"

+++ faber
@ public
class Token {
    let signed id
}

fn secret() → signed {
    return 7
}
"#,
    );
    write_file(
        &root.join("src/left.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "./shared"

@ public
fn make_left() → shared.Token {
    return shared.Token { id ← 1 }
}
"#,
    );
    write_file(
        &root.join("src/right.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "./shared"

@ public
fn make_right() → shared.Token {
    return shared.Token { id ← 2 }
}
"#,
    );
    write_file(
        &root.join("src/main.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "./left"
import from "./right"

main {
    let signed ? ← left.make_left().id + right.make_right().id
}
"#,
    );

    let resolver = LibraryResolver::with_optional_home(Some(in_tree_lib_home()));
    let loaded = LoadedSurface::from_dir(root, &resolver, false);
    let mut cache = cache_with_en_locale();
    let pkg = app_package();

    let persisted = loaded.capture_file(&pkg, &loaded.spec.entry, &resolver, &mut cache);
    assert_eq!(persisted.eligibility, ImportContractEligibility::Eligible);
    assert!(persisted.file_interface_slots.contains_key("left"));
    assert!(persisted.file_interface_slots.contains_key("right"));
    assert!(persisted.file_interface_slots.contains_key("shared"));
    assert!(matches!(
        &persisted.file_interface_slots["shared"].origin,
        ContractEdgeOrigin::TransitiveLocalNominal { via_module, producer_binding }
            if via_module.source_path == "src/left.fab" && producer_binding == "shared"
    ));

    // Reconstruct freshly and confirm Match.
    let files_by_path: BTreeMap<PathBuf, &PackageFile> =
        loaded.files.iter().map(|f| (f.path.clone(), f)).collect();
    let entry_file = files_by_path[&normalize_path(&loaded.spec.entry)];
    let mut verify_ctx = ImportContractCaptureContext {
        package: &pkg,
        spec: &loaded.spec,
        file: entry_file,
        files_by_path: &files_by_path,
        export_surfaces_by_path: &loaded.export_surfaces,
        declaration_surfaces_by_path: &loaded.declaration_surfaces,
        library_resolver: &resolver,
        library_cache: &mut cache,
    };
    assert_eq!(
        persisted
            .verify_against_fresh(&mut verify_ctx)
            .expect("verify fresh"),
        ImportContractVerification::Match
    );

    // Confirm projection agrees with live `analyze_package` `ModuleImportContract`.
    let config = Config::default().with_library_home(in_tree_lib_home());
    let analyzed =
        crate::analyze::analyze_package(&config, root, &test_analysis_seams()).expect("analyze");
    let (_, entry_node) = analyzed
        .node_by_path(&analyzed.spec.entry)
        .expect("entry node");
    let live_contract = radix_module::driver::ModuleImportContract {
        namespace_exports: entry_node.namespace_exports.clone(),
        file_interfaces: entry_node
            .namespace_exports
            .keys()
            .map(|k| {
                (
                    k.clone(),
                    radix_module::file_interface::FileInterface::new(),
                )
            })
            .collect(),
        namespace_seams: entry_node
            .namespace_exports
            .keys()
            .map(|k| (k.clone(), true))
            .collect(),
        namespace_declarations: persisted
            .namespace_bindings
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    v.declaration_inventory
                        .iter()
                        .map(|(m, t)| (m.clone(), t.to_semantic()))
                        .collect(),
                )
            })
            .collect(),
        default_import_names: entry_file.default_import_names.clone(),
        self_test_import: None,
        is_test_section: false,
    };
    let mut check_persisted = persisted.clone();
    check_persisted.file_interface_slots.remove("shared");
    check_persisted
        .verify_against_module_contract(&live_contract)
        .expect("matches live module contract surfaces");

    // Mutate `shared.fab` export surface and verify mismatch is reported deterministically.
    write_file(
        &root.join("src/shared.fab"),
        r#"+++ toml
locale = "en"

+++ faber
@ public
class Token {
    let signed id
}

@ public
fn newly_exported() → signed {
    return 7
}
"#,
    );
    write_file(
        &root.join("src/left.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "./shared"

@ public
fn make_left() → signed {
    return shared.newly_exported()
}

@ public
fn extra_left() → signed {
    return 9
}
"#,
    );
    let mutated = LoadedSurface::from_dir(root, &resolver, false);
    let fresh = mutated.capture_file(&pkg, &mutated.spec.entry, &resolver, &mut cache);
    match persisted.verify_against(&fresh) {
        ImportContractVerification::Mismatch { reasons, .. } => {
            assert!(
                reasons.iter().any(|r| matches!(
                    r,
                    ImportContractMismatchReason::ExportSurfaceMismatch { binding, .. }
                        if binding == "left"
                )) || reasons.iter().any(|r| matches!(
                    r,
                    ImportContractMismatchReason::DeclarationInventoryMismatch { binding, .. }
                        if binding == "left"
                )) || reasons.iter().any(|r| matches!(
                    r,
                    ImportContractMismatchReason::FileInterfaceSlotMismatch { .. }
                ))
            );
        }
        ImportContractVerification::Match => panic!("expected mismatch after mutation"),
    }

    // Tampered persisted digest fails closed during verify_against.
    let mut corrupt = persisted.clone();
    corrupt.digest = Sha256Hex::of_bytes(b"corrupt");
    match corrupt.verify_against(&persisted) {
        ImportContractVerification::Mismatch { reasons, .. } => {
            assert!(reasons.iter().any(|r| matches!(
                r,
                ImportContractMismatchReason::InvalidDigest { source, .. }
                    if source == "persisted"
            )));
        }
        ImportContractVerification::Match => panic!("corrupt digest must fail closed"),
    }
}

#[test]
fn ambiguous_binding_and_missing_target_rejected_deterministically() {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();
    write_file(&root.join("faber.toml"), BASE_MANIFEST);
    write_file(
        &root.join("src/a/helper.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn one() → signed { return 1 }\n",
    );
    write_file(
        &root.join("src/b/helper.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn two() → signed { return 2 }\n",
    );
    write_file(
        &root.join("src/main.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "./a/helper"
import from "./b/helper"

main {
}
"#,
    );

    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();
    let loaded = LoadedSurface::from_dir(root, &resolver, false);
    let mut cache = LibraryInterfaceCache::default();
    let pkg = app_package();

    let contract = loaded.capture_file(&pkg, &loaded.spec.entry, &resolver, &mut cache);
    match &contract.eligibility {
        ImportContractEligibility::Unsupported { reasons } => {
            assert!(reasons.iter().any(|r| matches!(
                r,
                UnsupportedSeamReason::AmbiguousBinding { binding, first_target, second_target }
                    if binding == "helper"
                        && first_target.contains("src/a/helper.fab")
                        && second_target.contains("src/b/helper.fab")
            )));
        }
        ImportContractEligibility::Eligible => panic!("expected ambiguous binding to fail closed"),
    }
    assert!(matches!(
        loaded.capture_file_strict(&pkg, &loaded.spec.entry, &resolver, &mut cache),
        Err(ImportContractError::AmbiguousEdge { ref binding, .. }) if binding == "helper"
    ));
    match contract.verify_against(&contract) {
        ImportContractVerification::Mismatch { reasons, .. } => {
            assert!(reasons.iter().any(|r| matches!(
                r,
                ImportContractMismatchReason::AmbiguousEdge { binding, .. } if binding == "helper"
            )));
        }
        ImportContractVerification::Match => panic!("ambiguous contract must never match"),
    }

    // Missing target detected when resolved file disappears after capture.
    let dir2 = TempDir::new().expect("tempdir");
    let root2 = dir2.path();
    write_file(&root2.join("faber.toml"), BASE_MANIFEST);
    write_file(
        &root2.join("src/helper.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn ok() → signed { return 1 }\n",
    );
    write_file(
        &root2.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./helper\"\n\nmain {}\n",
    );
    let loaded_ok = LoadedSurface::from_dir(root2, &resolver, false);
    let persisted_ok = loaded_ok.capture_file(&pkg, &loaded_ok.spec.entry, &resolver, &mut cache);
    assert_eq!(
        persisted_ok.eligibility,
        ImportContractEligibility::Eligible
    );

    // Build a fresh contract context after removing `helper.fab` from files_by_path and disk.
    let files_by_path: BTreeMap<PathBuf, &PackageFile> = loaded_ok
        .files
        .iter()
        .filter(|f| f.path == normalize_path(&loaded_ok.spec.entry))
        .map(|f| (f.path.clone(), f))
        .collect();
    let entry_file = files_by_path[&normalize_path(&loaded_ok.spec.entry)];
    fs::rename(
        root2.join("src/helper.fab"),
        root2.join("src/helper.fab.moved"),
    )
    .expect("move helper away");
    let mut missing_ctx = ImportContractCaptureContext {
        package: &pkg,
        spec: &loaded_ok.spec,
        file: entry_file,
        files_by_path: &files_by_path,
        export_surfaces_by_path: &loaded_ok.export_surfaces,
        declaration_surfaces_by_path: &loaded_ok.declaration_surfaces,
        library_resolver: &resolver,
        library_cache: &mut cache,
    };
    match persisted_ok
        .verify_against_fresh(&mut missing_ctx)
        .expect("verify fresh")
    {
        ImportContractVerification::Mismatch { reasons, .. } => {
            assert!(reasons.iter().any(|r| matches!(
                r,
                ImportContractMismatchReason::MissingTarget { binding, .. }
                    if binding == "helper"
            )));
            assert!(reasons.iter().any(|r| matches!(
                r,
                ImportContractMismatchReason::UnsupportedSeam { source, .. }
                    if source == "fresh"
            )));
        }
        ImportContractVerification::Match => panic!("missing target must reject"),
    }
}

#[test]
fn template_aliases_and_relative_aliases_resolve_to_exact_identities() {
    let parent = TempDir::new().expect("parent tempdir");
    let root = parent.path().join("app");
    let ext_template_dir = parent.path().join("ext_shared");
    write_file(
        &ext_template_dir.join("util.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn from_tpl() → signed { return 9 }\n",
    );
    write_file(
        &root.join("faber.toml"),
        r#"[package]
name = "contract_sample"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "sub/main.fab"

[paths.templates]
shared = "../ext_shared"

[locale]
locale = "en"
"#,
    );
    write_file(
        &root.join("src/sub/helper.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn sub_fn() → signed { return 1 }\n",
    );
    write_file(
        &root.join("src/other/helper.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn other_fn() → signed { return 2 }\n",
    );
    write_file(
        &root.join("src/sub/main.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "§shared/util" let tpl_util
import from "./helper" let local_h
import from "../other/helper" let other_h

main {
}
"#,
    );

    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();
    let loaded = LoadedSurface::from_dir(&root, &resolver, false);
    let mut cache = LibraryInterfaceCache::default();
    let pkg = app_package();

    let contract = loaded.capture_file(&pkg, &loaded.spec.entry, &resolver, &mut cache);
    assert_eq!(contract.eligibility, ImportContractEligibility::Eligible);

    let tpl = contract
        .namespace_bindings
        .get("tpl_util")
        .expect("tpl_util binding");
    assert!(matches!(
        &tpl.target,
        ContractTargetIdentity::TemplateModule {
            alias,
            relative_path,
            module,
            ..
        } if alias == "shared"
            && relative_path == "util.fab"
            && module.package.name == "template:shared"
            && module.source_path == "util.fab"
    ));
    assert!(contract.template_mounts.contains_key("shared"));

    let local_h = contract
        .namespace_bindings
        .get("local_h")
        .expect("local_h binding");
    let other_h = contract
        .namespace_bindings
        .get("other_h")
        .expect("other_h binding");
    assert_eq!(
        local_h.target.logical_module(),
        &LogicalModuleId::new(pkg.clone(), "src/sub/helper.fab").expect("id")
    );
    assert_eq!(
        other_h.target.logical_module(),
        &LogicalModuleId::new(pkg, "src/other/helper.fab").expect("id")
    );
    assert_ne!(local_h.target, other_h.target);
}

#[test]
fn repeated_dot_helper_under_distinct_directories_never_collapses() {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();
    write_file(&root.join("faber.toml"), BASE_MANIFEST);
    write_file(
        &root.join("src/alpha/helper.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn who() → signed { return 1 }\n",
    );
    write_file(
        &root.join("src/alpha/use_helper.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./helper\"\n\n@ public\nfn call() → signed { return helper.who() }\n",
    );
    write_file(
        &root.join("src/beta/helper.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn who() → signed { return 2 }\n",
    );
    write_file(
        &root.join("src/beta/use_helper.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./helper\"\n\n@ public\nfn call() → signed { return helper.who() }\n",
    );
    write_file(
        &root.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./alpha/use_helper\" let a_use\nimport from \"./beta/use_helper\" let b_use\n\nmain {}\n",
    );

    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();
    let loaded = LoadedSurface::from_dir(root, &resolver, false);
    let mut cache = LibraryInterfaceCache::default();
    let pkg = app_package();

    let alpha_contract = loaded.capture_file(
        &pkg,
        &root.join("src/alpha/use_helper.fab"),
        &resolver,
        &mut cache,
    );
    let beta_contract = loaded.capture_file(
        &pkg,
        &root.join("src/beta/use_helper.fab"),
        &resolver,
        &mut cache,
    );

    assert_ne!(alpha_contract.importer, beta_contract.importer);
    assert_ne!(alpha_contract.digest, beta_contract.digest);

    let alpha_target = &alpha_contract.namespace_bindings["helper"].target;
    let beta_target = &beta_contract.namespace_bindings["helper"].target;
    assert_eq!(
        alpha_target.logical_module().source_path,
        "src/alpha/helper.fab"
    );
    assert_eq!(
        beta_target.logical_module().source_path,
        "src/beta/helper.fab"
    );
    assert_ne!(alpha_target, beta_target);
}

#[test]
fn local_versus_library_collision_preserves_both_identities_and_parked_slot() {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();
    write_file(&root.join("faber.toml"), BASE_MANIFEST);
    write_file(
        &root.join("src/client.fab"),
        r#"+++ toml
locale = "en"

+++ faber
@ public
fn ready() → bool {
    return true
}
"#,
    );
    // Consumer imports `norma:http` (whose closure carries `norma:http/client` with binding `client`)
    // alongside local `./client`. Local binding wins `"client"`, library leaf parks inertly.
    write_file(
        &root.join("src/main.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "norma:http"
import from "./client"

main {
    let bool ? ← client.ready()
}
"#,
    );

    let resolver = LibraryResolver::with_optional_home(Some(in_tree_lib_home()));
    let loaded = LoadedSurface::from_dir(root, &resolver, false);
    let mut cache = cache_with_en_locale();
    let pkg = app_package();

    let contract = loaded.capture_file(&pkg, &loaded.spec.entry, &resolver, &mut cache);
    assert_eq!(contract.eligibility, ImportContractEligibility::Eligible);

    let client_slot = contract
        .file_interface_slots
        .get("client")
        .expect("direct local client slot");
    assert!(!client_slot.parked_nonbinding);
    assert_eq!(client_slot.access_seam, ContractAccessSeam::SamePackage);
    assert!(matches!(
        &client_slot.target,
        ContractTargetIdentity::LocalModule { module } if module.source_path == "src/client.fab"
    ));

    let parked_lib = contract
        .file_interface_slots
        .get("norma/http/client")
        .expect("parked library leaf slot");
    assert!(parked_lib.parked_nonbinding);
    assert_eq!(parked_lib.access_seam, ContractAccessSeam::CrossPackage);
    assert!(matches!(
        &parked_lib.target,
        ContractTargetIdentity::LibraryModule { provider, module_path, .. }
            if provider == "norma" && module_path == &["http".to_owned(), "client".to_owned()]
    ));

    // Reverse: direct `norma:http/client` wins `"client"`, transitive local `./client` parks inertly.
    let dir2 = TempDir::new().expect("tempdir");
    let root2 = dir2.path();
    write_file(&root2.join("faber.toml"), BASE_MANIFEST);
    write_file(
        &root2.join("src/client.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nclass Seal { let signed n }\n",
    );
    write_file(
        &root2.join("src/commands.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./client\"\n\n@ public\nfn issue() → client.Seal { return client.Seal { n ← 1 } }\n",
    );
    write_file(
        &root2.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./commands\"\nimport from \"norma:http/client\"\n\nmain {}\n",
    );
    let loaded2 = LoadedSurface::from_dir(root2, &resolver, false);
    let contract2 = loaded2.capture_file(&pkg, &loaded2.spec.entry, &resolver, &mut cache);
    assert_eq!(contract2.eligibility, ImportContractEligibility::Eligible);
    let lib_slot = contract2
        .file_interface_slots
        .get("client")
        .expect("direct library client slot");
    assert!(!lib_slot.parked_nonbinding);
    assert_eq!(lib_slot.access_seam, ContractAccessSeam::CrossPackage);
    let parked_local = contract2
        .file_interface_slots
        .values()
        .find(|slot| slot.parked_nonbinding && slot.access_seam == ContractAccessSeam::SamePackage)
        .expect("parked transitive local slot");
    assert_eq!(
        parked_local.target.logical_module().source_path,
        "src/client.fab"
    );
}

#[test]
fn test_self_import_and_implicit_console_edges_are_captured() {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();
    write_file(&root.join("faber.toml"), BASE_MANIFEST);
    write_file(
        &root.join("src/calc.fab"),
        r#"+++ toml
locale = "en"

+++ faber
@ public
fn add_one(signed x) → signed {
    return x + 1
}

+++ faber test
test "adds one" {
    assert add_one(1) ≡ 2
}
"#,
    );
    write_file(
        &root.join("src/main.fab"),
        r#"+++ toml
locale = "en"

+++ faber
main {
    print "hello"
}
"#,
    );

    let resolver = LibraryResolver::with_optional_home(Some(in_tree_lib_home()));
    let loaded = LoadedSurface::from_dir(root, &resolver, true);
    let mut cache = cache_with_en_locale();
    let pkg = app_package();

    // Test section unit carries implicit self-import edge pointing at `src/calc.fab`.
    let test_unit_path = crate::test_sections::test_section_unit_path(&root.join("src/calc.fab"));
    let test_contract = loaded.capture_file(&pkg, &test_unit_path, &resolver, &mut cache);
    assert_eq!(
        test_contract.eligibility,
        ImportContractEligibility::Eligible
    );
    assert!(test_contract.is_test_section);
    let self_import = test_contract
        .test_self_import
        .as_ref()
        .expect("test self import captured");
    assert_eq!(self_import.specifier, "./calc");
    assert!(self_import.exported_names.contains("add_one"));
    assert_eq!(
        self_import
            .companion_target
            .as_ref()
            .expect("companion target")
            .logical_module()
            .source_path,
        "src/calc.fab"
    );
    assert!(
        test_contract.selective_imports.iter().any(|sel| sel.origin
            == ContractEdgeOrigin::TestSelfImport
            && sel.specifier == "./calc")
    );

    // Program unit using deprecated `print` captures implicit `norma:console`.
    let main_contract = loaded.capture_file(&pkg, &loaded.spec.entry, &resolver, &mut cache);
    assert_eq!(
        main_contract.eligibility,
        ImportContractEligibility::Eligible
    );
    let console = main_contract
        .implicit_console
        .as_ref()
        .expect("implicit console captured");
    assert_eq!(console.specifier, CONSOLE);
    assert!(matches!(
        &console.target,
        ContractTargetIdentity::LibraryModule { provider, module_path, .. }
            if provider == "norma" && module_path == &["console".to_owned()]
    ));
    let console_slot = main_contract
        .file_interface_slots
        .get(CONSOLE)
        .expect("console file interface slot");
    assert_eq!(console_slot.origin, ContractEdgeOrigin::ImplicitConsole);
    assert!(!console_slot.parked_nonbinding);
}

#[test]
fn newly_shadowed_library_is_detected_and_rejected() {
    let app_dir = TempDir::new().expect("app dir");
    let root = app_dir.path();
    let lower_home = TempDir::new().expect("lower home");
    let higher_home = TempDir::new().expect("higher home");

    // Provider initially exists only in `lower_home` (passed via norma fallback home).
    make_library_provider(
        lower_home.path(),
        "norma",
        "1.0.0",
        "shadow_probe",
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn val() → signed { return 1 }\n",
    );
    write_file(&root.join("faber.toml"), BASE_MANIFEST);
    write_file(
        &root.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:shadow_probe\"\n\nmain {}\n",
    );

    let resolver_before =
        LibraryResolver::with_optional_home(Some(higher_home.path().to_path_buf()))
            .with_norma_fallback_home(Some(lower_home.path().to_path_buf()))
            .without_in_tree_home();
    let loaded = LoadedSurface::from_dir(root, &resolver_before, false);
    let config_before = Config::default().with_library_home(higher_home.path().to_path_buf());
    let mut cache_before =
        LibraryInterfaceCache::with_config(&config_before).with_locale_loader(test_locale_pack);
    let pkg = app_package();

    let persisted = loaded.capture_file(
        &pkg,
        &loaded.spec.entry,
        &resolver_before,
        &mut cache_before,
    );
    assert_eq!(persisted.eligibility, ImportContractEligibility::Eligible);
    assert!(!persisted.shadow_probe_slots.is_empty());

    // Now place a shadowing `norma` with the EXACT same name and version into `higher_home`.
    make_library_provider(
        higher_home.path(),
        "norma",
        "1.0.0",
        "shadow_probe",
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn val() → signed { return 999 }\n",
    );
    let resolver_after =
        LibraryResolver::with_optional_home(Some(higher_home.path().to_path_buf()))
            .with_norma_fallback_home(Some(lower_home.path().to_path_buf()))
            .without_in_tree_home();
    let loaded_after = LoadedSurface::from_dir(root, &resolver_after, false);
    let mut cache_after =
        LibraryInterfaceCache::with_config(&config_before).with_locale_loader(test_locale_pack);
    let fresh = loaded_after.capture_file(
        &pkg,
        &loaded_after.spec.entry,
        &resolver_after,
        &mut cache_after,
    );

    assert_ne!(persisted.digest, fresh.digest);
    match persisted.verify_against(&fresh) {
        ImportContractVerification::Mismatch { reasons, .. } => {
            assert!(
                reasons.iter().any(|r| matches!(
                    r,
                    ImportContractMismatchReason::ShadowedLibraryDetected { provider, .. }
                        if provider == "norma"
                )),
                "expected ShadowedLibraryDetected, got {reasons:?}"
            );
            assert!(
                reasons
                    .iter()
                    .any(|r| matches!(r, ImportContractMismatchReason::ShadowProbeChanged { .. })),
                "expected ShadowProbeChanged, got {reasons:?}"
            );
        }
        ImportContractVerification::Match => panic!("newly shadowed library must be rejected"),
    }
}

#[test]
fn unsupported_resolution_seams_fail_closed_cleanly() {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();
    write_file(&root.join("faber.toml"), BASE_MANIFEST);
    write_file(
        &root.join("src/main.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import python "math" m

main {
}
"#,
    );

    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();
    let loaded = LoadedSurface::from_dir(root, &resolver, false);
    let mut cache = LibraryInterfaceCache::default();
    let pkg = app_package();

    let contract = loaded.capture_file(&pkg, &loaded.spec.entry, &resolver, &mut cache);
    assert!(!contract.eligibility.is_eligible());
    match &contract.eligibility {
        ImportContractEligibility::Unsupported { reasons } => {
            assert!(reasons.iter().any(|r| matches!(
                r,
                UnsupportedSeamReason::TargetNativeImport { target, specifier }
                    if target == "python" && specifier == "math"
            )));
        }
        ImportContractEligibility::Eligible => panic!("target-native import must fail closed"),
    }

    assert!(matches!(
        loaded.capture_file_strict(&pkg, &loaded.spec.entry, &resolver, &mut cache),
        Err(ImportContractError::UnsupportedSeam {
            reason: UnsupportedSeamReason::TargetNativeImport { .. }
        })
    ));

    match contract.verify_against(&contract) {
        ImportContractVerification::Mismatch { reasons, .. } => {
            assert!(
                reasons
                    .iter()
                    .any(|r| matches!(r, ImportContractMismatchReason::UnsupportedSeam { .. }))
            );
        }
        ImportContractVerification::Match => {
            panic!("unsupported seam must yield conservative miss")
        }
    }

    // Round-tripping an unsupported contract preserves fail-closed eligibility.
    let json = contract.to_canonical_json().expect("encode unsupported");
    let decoded = ResolvedImportContract::from_canonical_json(&json).expect("decode unsupported");
    assert_eq!(decoded, contract);
    assert!(!decoded.eligibility.is_eligible());
}
