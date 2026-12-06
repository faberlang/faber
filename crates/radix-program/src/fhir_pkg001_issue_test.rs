//! FHIR bundle layout, freshness, and stable artifact-write diagnostics.

use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::Config;

use crate::analyze::AnalysisSeams;
use crate::discovery::PackageSpec;
use crate::library::LibraryResolver;
use std::fs;
use std::path::{Path, PathBuf};

fn temp_root(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "radix-program-fhir-pkg001-{label}-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    ));
    fs::create_dir_all(&path).expect("mkdir");
    path
}

fn default_locale_pack(
    _input: &Path,
    _locale: Option<&str>,
) -> Result<Option<radix_module::locale::LocalePack>, Box<Diagnostic>> {
    let path = radix_module::locale::workspace_locale_pack_path("en");
    let pack = radix_module::locale::LocalePack::from_toml_path(path).map_err(|err| {
        Box::new(
            Diagnostic::error(format!("failed to load English locale pack: {err}"))
                .with_phase(radix_module::diagnostics::DiagnosticPhase::Lex),
        )
    })?;
    Ok(Some(pack))
}

fn accept_manifest(_spec: &PackageSpec) -> Result<(), Box<Diagnostic>> {
    Ok(())
}

fn empty_resolver_for_package(
    _config: &Config,
    _package_root: &Path,
) -> Result<LibraryResolver, Vec<Diagnostic>> {
    Ok(LibraryResolver::with_optional_home(None))
}

fn test_seams() -> AnalysisSeams {
    AnalysisSeams {
        locale_loader: default_locale_pack,
        manifest_validator: accept_manifest,
        resolver_for_package: empty_resolver_for_package,
    }
}

/// Minimal manifest-backed `bin` package with a single line-level entry.
fn write_package(label: &str) -> (PathBuf, PathBuf) {
    let dir = temp_root(label);
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "fhir-pkg001-fixture"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write faber.toml");
    fs::write(src.join("main.fab"), "main {\n    print \"salve\"\n}\n").expect("write main.fab");
    (dir, src.join("main.fab"))
}

fn has_issue(diagnostics: &[Diagnostic], id: DiagnosticId, issue: &str) -> bool {
    diagnostics
        .iter()
        .any(|diag| diag.diagnostic_id == Some(id) && diag.issue() == Some(issue))
}

/// A plain file where the artifact root directory must be created fails the
/// `create_dir_all` arm, which must name itself.
#[test]
fn fhir_artifact_dir_failed_names_the_arm() {
    let (dir, entry) = write_package("dir");
    // A plain FILE named `target` makes `target/faber-hir` uncreatable.
    fs::write(dir.join("target"), b"not a directory").expect("write blocking file");

    let result = crate::fhir::build_package_fhir(&Config::default(), &entry, &test_seams());
    let _ = fs::remove_dir_all(&dir);

    let diagnostics = result.expect_err("artifact dir creation must fail");
    assert!(
        has_issue(
            &diagnostics,
            DiagnosticId::PackageBuildFailed,
            "fhir_artifact_dir_failed"
        ),
        "the create_dir_all arm must carry its issue slug: {diagnostics:?}"
    );
}

#[cfg(unix)]
#[test]
fn fhir_bundle_reset_refuses_a_redirected_target_directory() {
    let (dir, entry) = write_package("redirected-target");
    let redirected_target = tempfile::tempdir().expect("redirected target directory");
    let old_bundle = redirected_target.path().join("faber-hir");
    fs::create_dir(&old_bundle).expect("create redirected output");
    let sentinel = old_bundle.join("keep");
    fs::write(&sentinel, "unchanged").expect("write redirected output");
    std::os::unix::fs::symlink(redirected_target.path(), dir.join("target"))
        .expect("redirect target");

    let result = super::build_package_fhir(&Config::default(), &entry, &test_seams());
    let _ = fs::remove_dir_all(&dir);
    let diagnostics = result.expect_err("redirected target must not be used");
    assert!(has_issue(
        &diagnostics,
        DiagnosticId::PackageBuildFailed,
        "fhir_artifact_dir_failed"
    ));
    assert_eq!(
        fs::read_to_string(sentinel).expect("retained output"),
        "unchanged"
    );
}

/// An already-created bundle may still hit a filesystem error while writing.
#[test]
fn fhir_artifact_write_failed_names_the_arm() {
    let dir = temp_root("write");
    let path = dir.join("target/faber-hir/src/main.fab");
    fs::create_dir_all(&path).expect("block document path during write phase");

    let result = super::write_bundle_file(&path, b"document contents");
    let _ = fs::remove_dir_all(&dir);

    let diagnostics = result.expect_err("artifact write must fail");
    assert!(
        has_issue(
            &diagnostics,
            DiagnosticId::PackageBuildFailed,
            "fhir_artifact_write_failed"
        ),
        "the fs::write arm must carry its issue slug: {diagnostics:?}"
    );
}

fn build(target: radix_module::codegen::Target, dir: &Path) -> super::PackageFhir {
    super::build_package_fhir(&Config::default().with_target(target), dir, &test_seams())
        .expect("write FHIR bundle")
}

fn read_bundle(root: &Path, artifact: &super::PackageFhir, paths: &[&str]) -> Vec<String> {
    assert_eq!(artifact.root, root.join("target/faber-hir"));
    assert_eq!(artifact.package_path, artifact.root.join("faber-hir.toml"));
    let original_manifest = fs::read(root.join("faber.toml")).expect("read authored manifest");
    assert_eq!(
        fs::read(artifact.root.join("faber.toml")).expect("copied faber.toml"),
        original_manifest
    );
    let index_text = fs::read_to_string(&artifact.package_path).expect("read bundle index");
    let index: super::BundleManifest = toml::from_str(&index_text).expect("parse bundle index");
    assert_eq!(index.bundle_schema_version, super::BUNDLE_SCHEMA_VERSION);
    assert_eq!(
        index
            .modules
            .iter()
            .map(|record| record.path.as_str())
            .collect::<Vec<_>>(),
        paths
    );
    assert!(!root.join("target/faber-fhir").exists());
    assert!(!artifact.root.join("package.fhirpkg").exists());
    assert!(!artifact.root.join("nucleum-fragments.bin").exists());

    let mut files = vec![index_text];
    for record in &index.modules {
        let source = fs::read_to_string(root.join(&record.path)).expect("authored module");
        let text = fs::read_to_string(artifact.root.join(&record.path)).expect("bundled module");
        assert!(text.starts_with(&source), "authored bytes were changed");
        assert_eq!(text.matches("+++ sexp hir sha256:").count(), 1);
        assert_eq!(
            record.source_hash,
            super::bundle_prefix_hash(&source).unwrap()
        );
        let split = radix_module::driver::split_frontmatter(&text).expect("parse bundled `.fab`");
        let section = split.hir_section().expect("HIR section");
        let stamp = section.digest.expect("freshness stamp");
        let unit = radix_hir_fhir::decode_sexp(section.content).expect("valid unit HIR");
        assert_eq!(unit.analysis_stamp, 0);
        assert_eq!(unit.source_identity.relative_path, record.path);
        assert_eq!(unit.source_identity.content_hash, record.source_hash);
        assert_eq!(Some(stamp), record.freshness_stamp.as_deref());
        assert_eq!(unit.schema_version, record.unit_schema_version);
        files.push(text);
    }
    files
}

#[test]
fn fhir_explicit_build_writes_fresh_bundle_at_authored_paths() {
    let (dir, entry) = write_package("explicit");
    let manifest_path = dir.join("faber.toml");
    let manifest = fs::read_to_string(&manifest_path).expect("authored manifest");
    fs::write(
        &manifest_path,
        format!("{manifest}\n[dependencies]\nprovider = \"1.2.3\"\n"),
    )
    .expect("declare an unlocked dependency");
    // Appending a marker forces a line ending here; freshness must use the body as written.
    fs::write(
        &entry,
        "+++ toml\r\nlocale = \"en\"\r\n+++ faber\r\nmain { print \"salve\" }",
    )
    .expect("write source without final newline");
    fs::create_dir_all(dir.join("target")).expect("create output parent");
    fs::write(dir.join("target/faber-hir"), "stale output file").expect("block bundle root");
    let target = radix_module::codegen::Target::HirFhir;
    let artifact = build(target, &dir);
    let files = read_bundle(&dir, &artifact, &["src/main.fab"]);
    let index: super::BundleManifest = toml::from_str(&files[0]).expect("parse index");
    assert_eq!(index.identity.name, "fhir-pkg001-fixture");
    assert_eq!(index.entry_path, "src/main.fab");
    assert!(
        index
            .entry_frontmatter
            .as_deref()
            .expect("entry frontmatter")
            .contains("locale")
    );
    assert!(index.modules[0].is_entry);
    assert_eq!(
        index.dependencies,
        [super::PackageDependencyWire {
            name: "provider".into(),
            version: "1.2.3".into(),
            lock_identity: "unlocked".into(),
            checksum: None,
        }]
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fhir_untargeted_library_bundle_is_deterministic_and_tracks_direct_interfaces() {
    let dir = tempfile::tempdir().expect("package directory");
    let root = dir.path();
    let manifest_path = root.join("faber.toml");
    fs::write(
        &manifest_path,
        concat!(
            "# authored manifest\n[package]\nname = \"bundle\"\n",
            "[paths]\nsource = \".\"\n[library]\nprovider = \"bundle\"\n",
            "[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
        ),
    )
    .expect("write library manifest");
    let consumer = "import from \"./nested/math\" * as math\n\n@ public\nfn value() → i32 { return math.one() }\n";
    fs::write(root.join("consumer.fab"), consumer).expect("write consumer");
    fs::create_dir(root.join("nested")).expect("create nested module directory");
    let provider_path = root.join("nested/math.fab");
    let provider = "@ public\nfn one() → i32 { return 1 }\n";
    fs::write(&provider_path, provider).expect("write provider");

    let manifest = crate::manifest::read_manifest(&manifest_path).expect("read manifest");
    let target =
        crate::manifest::manifest_build_target(manifest.build.target.as_deref(), &manifest_path)
            .expect("implicit target");
    assert_eq!(target, radix_module::codegen::Target::HirFhir);
    let paths = ["consumer.fab", "nested/math.fab"];
    let artifact = build(target, root);
    let first = read_bundle(root, &artifact, &paths);
    let index: super::BundleManifest = toml::from_str(&first[0]).expect("parse index");
    assert_eq!(
        index.modules[0].local_links,
        [super::LocalLinkWire {
            binding: "math".into(),
            target: paths[1].into()
        }]
    );
    assert_eq!(index.modules[1].module_segments, ["nested", "math"]);
    assert_eq!(index.modules[1].export_names, ["one"]);
    assert!(index.modules.iter().all(|record| !record.is_entry));
    let stamp = |text: &str| {
        let split = radix_module::driver::split_frontmatter(text).expect("split bundled module");
        split
            .hir_section()
            .expect("HIR section")
            .digest
            .expect("freshness stamp")
            .to_owned()
    };
    let analyzed = crate::analyze::analyze_package_forced_source(
        &Config::default().with_target(target),
        root,
        &test_seams(),
    )
    .expect("analyze provider interface");
    let (_, provider_node) = analyzed
        .node_by_path(&provider_path)
        .expect("provider node");
    let digest = radix_module::driver::portable_hir_interface_digest(
        "./nested/math",
        &provider_node.file_interface,
    );
    let split = radix_module::driver::split_frontmatter(&first[1]).unwrap();
    assert_eq!(
        stamp(&first[1]),
        radix_module::driver::portable_hir_freshness_stamp(split.body, &[digest])
    );
    super::load_bundle(&artifact.root).expect("load entryless library bundle");
    fs::write(
        artifact.root.join(paths[1]),
        first[2].replacen("fn one()", "fn changed()", 1),
    )
    .expect("modify bundled provider");
    assert!(matches!(
        super::load_bundle(&artifact.root),
        Err(super::BundleLoadError::Stale(_))
    ));

    fs::write(artifact.root.join("removed.fab"), "stale output").expect("add stale file");
    let second = build(target, root);
    assert_eq!(first, read_bundle(root, &second, &paths));
    assert!(!second.root.join("removed.fab").exists());

    // Changing the provider interface invalidates the consumer stamp.
    fs::write(
        &provider_path,
        format!("{provider}\n@ public\nfn two() → i32 {{ return 2 }}\n"),
    )
    .expect("change provider export surface");
    let changed = read_bundle(root, &build(target, root), &paths);
    let changed_index: super::BundleManifest =
        toml::from_str(&changed[0]).expect("parse changed index");
    assert_eq!(
        index.modules[0].source_hash,
        changed_index.modules[0].source_hash
    );
    assert_ne!(stamp(&first[1]), stamp(&changed[1]));
    assert_ne!(stamp(&first[2]), stamp(&changed[2]));
}

#[test]
fn fhir_library_with_native_import_writes_hir_that_falls_back_to_source() {
    let dir = tempfile::tempdir().expect("package directory");
    let root = dir.path();
    fs::write(
        root.join("faber.toml"),
        concat!(
            "[package]\nname = \"native-bundle\"\n",
            "[paths]\nsource = \".\"\n[library]\nprovider = \"native-bundle\"\n",
            "[build]\nkind = \"lib\"\ntargets = [\"go\"]\n",
        ),
    )
    .expect("write library manifest");
    let source = "import go \"math\" let m\n\n@ public\nfn value() → i32 { return 1 }\n";
    let entry = root.join("native.fab");
    fs::write(
        &entry,
        format!(
            "{source}\n+++ sexp hir sha256:{}\n(old-cache)\n",
            "0".repeat(64)
        ),
    )
    .expect("write native-import module with an existing HIR section");

    let target = radix_module::codegen::Target::HirFhir;
    let artifact = build(target, root);
    let index: super::BundleManifest =
        toml::from_str(&fs::read_to_string(&artifact.package_path).expect("read index"))
            .expect("parse bundle index");
    assert_eq!(index.modules.len(), 1);
    let record = &index.modules[0];
    assert_eq!(record.path, "native.fab");
    assert_eq!(record.export_names, ["value"]);
    let path = artifact.root.join(&record.path);
    let text = fs::read_to_string(&path).expect("read bundled module");
    let split = radix_module::driver::split_frontmatter(&text).expect("split bundled module");
    assert_eq!(split.body, source);
    let section = split.hir_section().expect("HIR section");
    assert_eq!(section.digest, None, "no unproven freshness claim");
    super::load_bundle(&artifact.root).expect("load freshly built unstamped bundle");
    let unit = radix_hir_fhir::decode_sexp(section.content).expect("valid unit HIR");
    assert_eq!(unit.analysis_stamp, 0);
    assert_eq!(unit.schema_version, record.unit_schema_version);
    assert_eq!(unit.source_identity.content_hash, record.source_hash);

    fs::write(&path, text.replacen("fn value()", "fn updated()", 1)).expect("edit bundled source");
    assert!(matches!(
        super::load_bundle(&artifact.root),
        Err(super::BundleLoadError::Stale(_))
    ));
    let analyzed = crate::analyze::analyze_package(
        &Config::default().with_target(target),
        &artifact.root,
        &test_seams(),
    )
    .expect("analyze the authored body rather than using the unstamped HIR");
    let (_, node) = analyzed.node_by_path(&path).expect("re-analyzed module");
    assert_eq!(node.export_names, ["updated"]);
    assert!(node.portable_hir_import_digests.is_none());
}

#[test]
fn fhir_synthesizes_manifest_and_replaces_existing_hir_section() {
    let dir = tempfile::Builder::new()
        .prefix("manifestless-")
        .tempdir()
        .expect("fixture directory");
    let entry = dir.path().join("main.fab");
    let source = "main { print \"salve\" }\n\n+++ sexp hir\n(stale-cache)\n";
    fs::write(&entry, source).expect("write stale dual source");
    let artifact = build(radix_module::codegen::Target::HirFhir, &entry);
    let manifest = crate::manifest::read_manifest(&artifact.root.join("faber.toml"))
        .expect("synthesized manifest");
    assert_eq!(
        manifest.package.name,
        dir.path().file_name().unwrap().to_str().unwrap()
    );
    assert_eq!(manifest.package.version, "0.1.0");
    assert_eq!(
        manifest.package.edition,
        radix_module::diagnostics::Edition::DEFAULT.name()
    );
    assert_eq!(manifest.paths.source, ".");
    assert_eq!(manifest.paths.entry.as_deref(), Some("main.fab"));
    let text = fs::read_to_string(artifact.root.join("main.fab")).expect("cached document");
    assert_eq!(text.matches("+++ sexp hir").count(), 1);
    assert!(text.starts_with("main { print \"salve\" }\n\n"));
    let split = radix_module::driver::split_frontmatter(&text).expect("split cached document");
    radix_hir_fhir::decode_sexp(split.hir_section().expect("HIR section").content)
        .expect("refreshed HIR");
    assert_eq!(fs::read_to_string(entry).expect("authored source"), source);
}

#[test]
fn fhir_bundle_manifest_validates_written_module_tables() {
    let (root, _) = write_package("manifest-validation");
    let artifact = build(radix_module::codegen::Target::HirFhir, &root);
    let text = fs::read_to_string(&artifact.package_path).expect("read index");
    let mut manifest: super::BundleManifest = toml::from_str(&text).expect("parse index");
    radix_hir_fhir::validate_bundle_manifest(&manifest).expect("valid written manifest");

    manifest.bundle_schema_version += 1;
    assert!(matches!(
        radix_hir_fhir::validate_bundle_manifest(&manifest),
        Err(radix_hir_fhir::FhirPackageError::UnsupportedPackageSchemaVersion { .. })
    ));
    manifest.bundle_schema_version = super::BUNDLE_SCHEMA_VERSION;

    manifest.modules[0].local_links.push(super::LocalLinkWire {
        binding: "missing".into(),
        target: "src/missing.fab".into(),
    });
    assert!(matches!(
        radix_hir_fhir::validate_bundle_manifest(&manifest),
        Err(radix_hir_fhir::FhirPackageError::DanglingModuleRef { .. })
    ));
    manifest.modules[0].local_links.clear();
    manifest.modules[0].is_entry = false;
    assert!(matches!(
        radix_hir_fhir::validate_bundle_manifest(&manifest),
        Err(radix_hir_fhir::FhirPackageError::MissingEntry { .. })
    ));
}

#[test]
fn fhir_bundle_load_checks_source_marker_and_schema() {
    let (root, _) = write_package("load-checks");
    let artifact = build(radix_module::codegen::Target::HirFhir, &root);
    let path = artifact.root.join("src/main.fab");
    let original = fs::read_to_string(&path).unwrap();
    let loaded = super::load_bundle(&artifact.root).expect("fresh bundle loads");
    assert_eq!(loaded.modules.len(), 1);
    assert_eq!(loaded.modules[0].relative_path, "src/main.fab");
    assert!(loaded.modules[0].is_entry);

    fs::write(&path, original.replacen("print", "xxxxx", 1)).unwrap();
    assert!(matches!(
        super::load_bundle(&artifact.root),
        Err(super::BundleLoadError::Stale(_))
    ));
    let source = original.split("+++ sexp hir").next().unwrap();
    fs::write(&path, source).unwrap();
    assert!(matches!(
        super::load_bundle(&artifact.root),
        Err(super::BundleLoadError::Stale(_))
    ));
    let split = radix_module::driver::split_frontmatter(&original).unwrap();
    let marker = split.hir_section().unwrap().digest.unwrap();
    fs::write(&path, original.replacen(marker, &"0".repeat(64), 1)).unwrap();
    assert!(matches!(
        super::load_bundle(&artifact.root),
        Err(super::BundleLoadError::Stale(_))
    ));
    fs::write(&path, &original).unwrap();
    let text = fs::read_to_string(&artifact.package_path).unwrap();
    let mut index: super::BundleManifest = toml::from_str(&text).unwrap();
    index.modules[0].unit_schema_version = super::SCHEMA_VERSION - 1;
    fs::write(&artifact.package_path, toml::to_string(&index).unwrap()).unwrap();
    assert!(matches!(
        super::load_bundle(&artifact.root),
        Err(super::BundleLoadError::Stale(_))
    ));
    index.modules[0].unit_schema_version = super::SCHEMA_VERSION + 1;
    fs::write(&artifact.package_path, toml::to_string(&index).unwrap()).unwrap();
    assert!(matches!(
        super::load_bundle(&artifact.root),
        Err(super::BundleLoadError::Invalid(_))
    ));
    index.modules[0].unit_schema_version = super::SCHEMA_VERSION;
    index.modules[0].path = "../outside.fab".into();
    index.entry_path = index.modules[0].path.clone();
    fs::write(&artifact.package_path, toml::to_string(&index).unwrap()).unwrap();
    assert!(matches!(
        super::load_bundle(&artifact.root),
        Err(super::BundleLoadError::Invalid(_))
    ));
    let _ = fs::remove_dir_all(root);
}
