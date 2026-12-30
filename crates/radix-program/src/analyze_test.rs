use super::*;
use crate::discovery::PackageSpec;
use crate::library::LibraryResolver;
use radix_module::diagnostics::DiagnosticId;
use radix_module::file_interface::FileExportKind;
use radix_module::semantic::passes::visibility_annotation::VisibilityTier;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn temp_root(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "radix-program-analyze-{label}-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    ));
    fs::create_dir_all(&path).expect("mkdir");
    path
}

// Test seams: no product manifest validation, no library home, no linked
// crates — the compiler-owned analysis path exercised standalone (faber
// supplies the real product seams in production). The locale seam mirrors the
// faber product default: the product-default English pack is loaded when the
// caller selects no locale (pack-less registry-direct lexing is not the
// package analysis route).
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

#[test]
fn package_test_analysis_deadline_fails_closed() {
    let dir = temp_root("analysis-deadline");
    let entry = dir.join("main.fab");
    fs::write(&entry, "functio value() → signatus { redde 1 }\n").expect("write source");
    let spec = discover_package(&entry).expect("discover package");
    let resolver = LibraryResolver::with_optional_home(None);
    let expired = Instant::now() - Duration::from_secs(1);
    let config = Config::default().with_locale_pack(radix_module::locale::latin_locale_pack());

    let diagnostics = analyze_package_spec_with_deadline(
        &config,
        spec,
        &resolver,
        true,
        None,
        Some(expired),
        &test_seams(),
        SourceSelection::Automatic,
    );
    let Err(diagnostics) = diagnostics else {
        panic!("expired package test analysis must fail closed");
    };
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::PackageBuildFailed)
                && diagnostic.issue() == Some("package_analysis_budget_exceeded")
        }),
        "unexpected diagnostics: {diagnostics:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// Moved from `crates/faber/src/package_test.rs`
/// (`package_analysis_api_exposes_multifile_units_without_rust_emit`): the
/// production analysis API exposes multi-unit shape (entry identity, module
/// segments, export surface, namespace exports) without any backend emit.
#[test]
fn analyze_package_exposes_multifile_units_without_rust_emit() {
    let dir = temp_root("analysis-api");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./thing" thing

main {
  print thing.label()
}
"#,
    )
    .expect("write entry");
    let module = dir.join("thing.fab");
    fs::write(
        &module,
        r#"
@ public
fn label() → string {
  return "ok"
}
"#,
    )
    .expect("write module");

    let package =
        analyze_package(&Config::default(), &entry, &test_seams()).expect("analyze package");

    assert!(
        !package
            .diagnostics
            .iter()
            .any(radix_module::Diagnostic::is_error),
        "expected no analysis errors, got {:?}",
        package
            .diagnostics
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.issue()))
            .collect::<Vec<_>>()
    );
    assert_eq!(package.nodes.len(), 2);
    assert_eq!(package.roots.len(), 1);
    assert!(package.entry.is_some());
    let entry_unit = package.entry_node().expect("entry unit");
    assert_eq!(entry_unit.path, entry);
    assert!(entry_unit.analysis.hir.entry.is_some());
    assert_eq!(
        entry_unit.namespace_exports.get("thing"),
        Some(&BTreeMap::from([(
            "label".to_owned(),
            VisibilityTier::Public
        )]))
    );

    let module_unit = package
        .nodes
        .values()
        .find(|unit| !unit.is_entry)
        .expect("module unit");
    assert_eq!(module_unit.path, module);
    assert_eq!(module_unit.module_segments, vec!["thing".to_owned()]);
    assert!(module_unit.analysis.hir.entry.is_none());
    assert_eq!(module_unit.export_names, vec!["label".to_owned()]);
    assert!(matches!(
        module_unit
            .file_interface
            .exports
            .get("label")
            .map(|export| &export.kind),
        Some(FileExportKind::Function(_))
    ));
    let _ = fs::remove_dir_all(&dir);
}

/// `main.fab` and `mod.fab` in the source root both derive the empty module
/// identity, and the graph keys nodes by that identity: without the refusal,
/// whichever file sorts later replaces the other's node and the entry's code
/// silently drops from every artifact. The package must be refused by name.
#[test]
fn analyze_package_refuses_entry_and_root_mod_identity_collision() {
    let dir = temp_root("entry-mod-collision");
    let entry = dir.join("main.fab");
    // `./mod` resolves to mod.fab, whose stem names its containing module: it
    // derives the same empty identity as the entry and would replace the
    // entry's node in the graph keyed by that identity.
    fs::write(
        &entry,
        "import from \"./mod\" thing\n\nmain {\n  print thing.label()\n}\n",
    )
    .expect("write entry");
    fs::write(
        dir.join("mod.fab"),
        "@ public\nfn label() → string { return \"ok\" }\n",
    )
    .expect("write module");
    let Err(diagnostics) = analyze_package(&Config::default(), &entry, &test_seams()) else {
        panic!(
            "entry main.fab and root mod.fab share one module identity; package must be refused"
        );
    };
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::PackageBuildFailed)
                && diagnostic.issue() == Some("package_module_name_collision")
                && diagnostic
                    .args
                    .contains(&radix_module::diagnostics::DiagnosticArg::new(
                        "module", "__init__",
                    ))
        }),
        "expected a package_module_name_collision on the empty identity, got {diagnostics:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// The loader mints provider carriage for every resolved import edge
/// (design note): the entry unit's view carries the local sibling under its
/// import-path spelling. The package declares its reader locale because the
/// provider re-analysis reads the target package's locale, not the session's
/// (see `provider_unit_for_target`).
#[test]
fn analyze_package_carries_provider_unit_for_local_import() {
    let dir = temp_root("provider-carriage");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "providercarriage"
version = "0.1.0"

[locale]
locale = "en"

[paths]
source = "."
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./thing" thing

main {
  print thing.label()
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("thing.fab"),
        r#"
@ public
fn label() → string {
  return "ok"
}
"#,
    )
    .expect("write module");

    let package =
        analyze_package(&Config::default(), &entry, &test_seams()).expect("analyze package");
    let entry_unit = package.entry_node().expect("entry unit");
    let carried = entry_unit
        .analysis
        .provider_units
        .get("./thing")
        .expect("local import edge carries its provider unit");
    match carried {
        CarriedProviderUnit::Unit(_) => {}
        CarriedProviderUnit::Failed { message } => panic!("provider carriage failed: {message}"),
    }
    let _ = fs::remove_dir_all(&dir);
}

/// Negative parity for the analysis diagnostics: a semantic error in a
/// sibling unit surfaces through multi-unit analysis as a package failure
/// (cross-file diagnostic propagation, not a silent skip).
#[test]
fn analyze_package_surfaces_sibling_unit_diagnostics() {
    let dir = temp_root("sibling-diag");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./lib" lib

main {
  print lib.broken()
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("lib.fab"),
        r"
@ public
fn broken() → signed {
  return nonexistent_value
}
",
    )
    .expect("write module");

    let entry = dir.join("main.fab");
    let Err(diagnostics) = analyze_package(&Config::default(), &entry, &test_seams()) else {
        panic!("sibling semantic error must fail multi-unit analysis");
    };
    assert!(
        diagnostics.iter().any(radix_module::Diagnostic::is_error),
        "expected the sibling error diagnostic, got {:?}",
        diagnostics
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.issue()))
            .collect::<Vec<_>>()
    );
    let _ = fs::remove_dir_all(&dir);
}

/// Binary programs expose one entry `ModuleId`, one root, and local import edges.
#[test]
fn analyze_package_records_entry_roots_and_local_import_edges() {
    let dir = temp_root("program-graph");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./thing" thing

main {
  print thing.label()
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("thing.fab"),
        r#"
@ public
fn label() → string {
  return "ok"
}
"#,
    )
    .expect("write module");

    let program =
        analyze_package(&Config::default(), &entry, &test_seams()).expect("analyze package");
    let entry_id = program.entry.clone().expect("binary entry");
    assert_eq!(program.roots, vec![entry_id.clone()]);
    assert!(program.nodes.get(&entry_id).expect("entry node").is_entry);
    let thing_id = program
        .nodes
        .iter()
        .find(|(_, node)| node.module_segments == ["thing".to_owned()])
        .map(|(id, _)| id.clone())
        .expect("thing node");
    let local = program.imports.local_edges(&entry_id);
    assert_eq!(local.len(), 1);
    assert_eq!(local[0].0, "thing");
    assert_eq!(local[0].1, thing_id);
    let _ = fs::remove_dir_all(&dir);
}

/// Entry-less library packages keep multiple roots and no executable entry.
#[test]
fn analyze_package_library_roots_have_no_entry() {
    let dir = temp_root("library-roots");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "libroots"
version = "0.1.0"

[library]
provider = "libroots"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["fhir"]
"#,
    )
    .expect("write manifest");
    fs::create_dir_all(dir.join("src")).expect("mkdir src");
    fs::write(
        dir.join("src/alpha.fab"),
        r"
@ public
fn alpha() → signed {
  return 1
}
",
    )
    .expect("write alpha");
    fs::write(
        dir.join("src/beta.fab"),
        r"
@ public
fn beta() → signed {
  return 2
}
",
    )
    .expect("write beta");

    let program =
        analyze_package(&Config::default(), &dir, &test_seams()).expect("analyze library");
    assert!(program.entry.is_none(), "library has no executable entry");
    assert!(
        program.roots.len() >= 2,
        "library keeps multiple roots, got {:?}",
        program.roots
    );
    assert!(program.nodes.values().all(|node| !node.is_entry));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn analyze_package_for_tests_named_proba_skips_sibling() {
    let dir = temp_root("named-proba");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "namedproba"
version = "0.1.0"

[library]
provider = "namedproba"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["fhir"]
"#,
    )
    .expect("write manifest");
    fs::create_dir_all(dir.join("src")).expect("mkdir src");
    fs::write(
        dir.join("src/lib.fab"),
        r"
@ public
fn n() → signed {
  return 1
}
",
    )
    .expect("write lib");
    fs::write(
        dir.join("src/cache.proba"),
        r#"
test "cache" {
  assert 1 ≡ 1
}
"#,
    )
    .expect("write cache.proba");
    fs::write(
        dir.join("src/decode.proba"),
        r#"
test "decode" {
  assert 1 ≡ 1
}
"#,
    )
    .expect("write decode.proba");

    let program = analyze_package_for_tests(
        &Config::default(),
        &dir.join("src/cache.proba"),
        None,
        &test_seams(),
    )
    .expect("analyze named proba");
    let proba_names: Vec<_> = program
        .nodes
        .values()
        .filter_map(|node| {
            node.path
                .extension()
                .and_then(|ext| ext.to_str())
                .filter(|ext| *ext == "proba")
                .and_then(|_| node.path.file_name())
                .and_then(|name| name.to_str())
                .map(str::to_owned)
        })
        .collect();
    assert_eq!(proba_names, vec!["cache.proba".to_owned()]);
    let _ = fs::remove_dir_all(&dir);
}

/// PKG-ADM green half: package analysis registers the unit's own publica
/// export surface as kernel-template admission before the per-unit orphan
/// check, so a package library module exporting a size-generic
/// `@ kernel @ public` template with no same-unit caller analyzes clean —
/// the package API is not mistaken for an orphan.
#[test]
fn analyze_package_admits_exported_generic_kernel_template() {
    let dir = temp_root("pkg-adm-admit");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "pkgadmadmit"
version = "0.1.0"

[library]
provider = "pkgadmadmit"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["fhir"]
"#,
    )
    .expect("write manifest");
    fs::create_dir_all(dir.join("src")).expect("mkdir src");
    fs::write(
        dir.join("src/math.fab"),
        r"
@ kernel
@ public
fn add<size M, size N>(tensor<f32, [M, N]> a, tensor<f32, [M, N]> b) → tensor<f32, [M, N]> {
  return a + b
}
",
    )
    .expect("write math");

    let program = analyze_package(
        &Config::default().with_target(radix_module::Target::MirMetal),
        &dir,
        &test_seams(),
    )
    .expect("exported generic kernel template is demand-admitted");

    assert!(
        !program
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::KernelOrphanedAnnotation)),
        "no ADM001 for the exported template: {:?}",
        program.diagnostics
    );
    let math_unit = program
        .nodes
        .values()
        .find(|unit| unit.path.ends_with("math.fab"))
        .expect("math unit analyzed");
    assert_eq!(math_unit.export_names, vec!["add".to_owned()]);
    assert!(math_unit.analysis.hir.entry.is_none());
    let _ = fs::remove_dir_all(&dir);
}

/// PKG-ADM converse: admission is the package export fact, not a blanket
/// public-annotation exemption — a `@ private` (module-private) size-generic
/// kernel with no same-unit caller is absent from the export surface and
/// stays an ADM001 orphan through package analysis.
#[test]
fn analyze_package_keeps_unexported_generic_kernel_orphaned() {
    let dir = temp_root("pkg-adm-orphan");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "pkgadmorphan"
version = "0.1.0"

[library]
provider = "pkgadmorphan"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["fhir"]
"#,
    )
    .expect("write manifest");
    fs::create_dir_all(dir.join("src")).expect("mkdir src");
    fs::write(
        dir.join("src/math.fab"),
        r"
@ kernel
@ private
fn add<size M, size N>(tensor<f32, [M, N]> a, tensor<f32, [M, N]> b) → tensor<f32, [M, N]> {
  return a + b
}
",
    )
    .expect("write math");

    let Err(diagnostics) = analyze_package(
        &Config::default().with_target(radix_module::Target::MirMetal),
        &dir,
        &test_seams(),
    ) else {
        panic!("unexported generic kernel stays an orphan");
    };
    assert!(
        diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::KernelOrphanedAnnotation)),
        "ADM001 must survive for the unexported template: {diagnostics:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// The reported local-import failure is a cascade from the provider's
/// intentional private-generic-kernel orphan rejection. Keep that source
/// diagnostic as the package's explanation. Its importer cannot be analyzed
/// without the missing interface, but a second PKG001 would misclassify the
/// provider rejection as an import-order defect.
#[test]
fn failed_private_kernel_provider_does_not_cascade_as_missing_local_interface() {
    let dir = temp_root("failed-private-kernel-provider");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./k" k
import from "./independent" independent

main {
  print k.fetch_cluster_scalar()
  print independent.independent_probe()
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("k.fab"),
        r"
@ public
fn fetch_cluster_scalar() → signed {
  return 1
}

@ kernel
@ private
fn helper<size H, size W>(tensor<f32, [H, W]> src) → tensor<f32, [H, W]> {
  return src
}
",
    )
    .expect("write provider");
    fs::write(
        dir.join("independent.fab"),
        r"
@ public
fn independent_probe() → signed {
  return missing_independent_symbol
}
",
    )
    .expect("write independent dependency");

    let Err(diagnostics) =
        analyze_package(&Config::default(), &dir.join("main.fab"), &test_seams())
    else {
        panic!("the unexported generic kernel must remain orphaned");
    };
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id
                == Some(DiagnosticId::KernelOrphanedAnnotation)),
        "the provider's ADM001 must remain authoritative: {diagnostics:?}"
    );
    assert!(
        !diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::PackageBuildFailed)),
        "the importer must not add a secondary missing-interface PKG001: {diagnostics:?}"
    );
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.file.ends_with("independent.fab")),
        "the package must still analyze independent modules: {diagnostics:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// Resolver whose only provider (`web`) is locked to an empty interface root,
/// so `web:nope` deterministically yields `PKG001:unknown_library_module`
/// without touching a library home.
fn locked_empty_provider_resolver(root: &Path) -> LibraryResolver {
    let interface_root = root.join("vendor");
    fs::create_dir_all(&interface_root).expect("mkdir vendor");
    let mut locked = BTreeMap::new();
    locked.insert(
        "web".to_owned(),
        crate::library::LockedLibraryPackage {
            name: "web".to_owned(),
            version: "0.1.0".to_owned(),
            interface_root,
        },
    );
    LibraryResolver::with_optional_home(None).with_package_lock(BTreeMap::new(), locked)
}

fn unknown_library_module_diagnostic(source: &str, label: &str) -> Diagnostic {
    let dir = temp_root(label);
    let entry = dir.join("main.fab");
    fs::write(&entry, source).expect("write entry");
    let spec = discover_package(&entry).expect("discover package");
    let resolver = locked_empty_provider_resolver(&dir);

    let Err(diagnostics) = analyze_package_spec_with_deadline(
        &Config::default(),
        spec,
        &resolver,
        false,
        None,
        None,
        &test_seams(),
        SourceSelection::Automatic,
    ) else {
        panic!("unknown library module must fail package analysis");
    };
    let _ = fs::remove_dir_all(&dir);
    diagnostics
        .into_iter()
        .find(|diag| diag.diagnostic_id == Some(DiagnosticId::UnknownLibraryModule))
        .expect("unknown_library_module diagnostic")
}

/// The compact renderer prints `file:line`; a bare byte span printed
/// `file:<byte offset>` (`main.fab:474` for a 100-line file).
#[test]
fn unknown_library_module_diagnostic_names_the_import_line() {
    let diagnostic = unknown_library_module_diagnostic(
        "\n\nimport from \"web:nope\" nope\nmain {}\n",
        "unknown-module-line",
    );

    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::UnknownLibraryModule)
    );
    assert_eq!(diagnostic.line, Some(3), "{diagnostic:?}");
    assert_eq!(
        diagnostic.display_location(),
        format!("{}:3", diagnostic.file)
    );
}

/// Spans are body-relative; frontmatter lines must be added back so the
/// reported line is the physical line in the file.
#[test]
fn unknown_library_module_diagnostic_line_counts_frontmatter() {
    let diagnostic = unknown_library_module_diagnostic(
        "+++\nlocale = \"en\"\n+++\n\nimport from \"web:nope\" nope\nmain {}\n",
        "unknown-module-frontmatter-line",
    );

    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::UnknownLibraryModule)
    );
    assert_eq!(diagnostic.line, Some(5), "{diagnostic:?}");
    assert_eq!(
        diagnostic.display_location(),
        format!("{}:5", diagnostic.file)
    );
}

#[test]
fn cross_module_pure_export_preserves_purity_and_rejects_impure() {
    let dir = temp_root("cross-module-pure");
    let module = dir.join("helper.fab");
    fs::write(
        &module,
        r#"
@ public
fn add_one(signed x) pure → signed {
    return x + 1
}

@ public
fn log_and_add(signed x) → signed {
    print x
    return x + 1
}
"#,
    )
    .expect("write helper");

    let good_entry = dir.join("good_main.fab");
    fs::write(
        &good_entry,
        r#"
import from "./helper" helper

fn caller(signed x) pure → signed {
    return helper.add_one(x)
}

main {
    print caller(1)
}
"#,
    )
    .expect("write good_main");

    let good = analyze_package(&Config::default(), &good_entry, &test_seams())
        .expect("pure caller calling imported pure fn must succeed");
    assert!(
        !good
            .diagnostics
            .iter()
            .any(radix_module::Diagnostic::is_error),
        "expected no errors calling imported pure fn, got {:?}",
        good.diagnostics
    );

    let bad_entry = dir.join("bad_main.fab");
    fs::write(
        &bad_entry,
        r#"
import from "./helper" helper

fn caller(signed x) pure → signed {
    return helper.log_and_add(x)
}

main {
    print caller(1)
}
"#,
    )
    .expect("write bad_main");

    let err = analyze_package(&Config::default(), &bad_entry, &test_seams())
        .err()
        .expect("pure caller calling imported impure fn must fail");
    assert!(
        err.iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::PureImpureCallForbidden)),
        "expected pure_impure_call_forbidden, got {err:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn colocated_faber_test_section_accesses_and_constructs_private_members_while_sibling_is_refused() {
    let dir = temp_root("colocated-private-test-section");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"colocated_priv\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(
        src.join("vault.fab"),
        r#"+++ toml
locale = "en"

+++ faber
@ public
class Vault {
    @ private
    mut signed secret
    mut signed open

    @ private
    fn bump() → void {
        self.secret ← self.secret + 1
    }

    fn value() → signed {
        return self.secret
    }
}

@ public
fn make(signed n) → Vault {
    return Vault { secret = n, open = 0 }
}

+++ faber test
test "co-located test reaches private members and constructs" {
    mut Vault v ← Vault { secret = 10, open = 1 }
    assert v.secret ≡ 10
    v.secret ← 20
    v.bump()
    assert v.value() ≡ 21
    let Vault copy_v ← Vault { open = 2 } from v
    assert copy_v.secret ≡ 21
}
"#,
    )
    .expect("write vault.fab");
    fs::write(
        src.join("main.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "./vault" vault

main {
    let vault.Vault v ← vault.make(5)
    print v.value()
}
"#,
    )
    .expect("write main.fab");

    let analyzed =
        crate::analyze::analyze_package_for_tests(&Config::default(), &dir, None, &test_seams())
            .expect("co-located test section should access private members and construct Vault");
    assert!(
        !analyzed
            .diagnostics
            .iter()
            .any(radix_module::Diagnostic::is_error),
        "expected no errors for co-located test section, got {:?}",
        analyzed.diagnostics
    );

    fs::write(
        src.join("main.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "./vault" vault

main {
    let vault.Vault v ← vault.Vault { secret = 1, open = 2 }
    print v.value()
}
"#,
    )
    .expect("write bad main.fab");

    let err =
        crate::analyze::analyze_package_for_tests(&Config::default(), &dir, None, &test_seams())
            .err()
            .expect("sibling module constructing Vault with private field must fail");
    assert!(
        err.iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::MemberPrivateConstruct)),
        "expected member_private_construct, got {err:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn package_analysis_explicit_target_bindings_do_not_inherit_inactive_stage_roles() {
    let dir = temp_root("explicit-target-bindings-package");
    let lib = dir.join("triga");
    fs::create_dir_all(lib.join("src")).expect("create library src");
    fs::write(
        lib.join("faber.toml"),
        "[package]\nname = \"triga\"\n[library]\nprovider = \"triga\"\n\
         [paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"wgsl-text\", \"rust\"]\n\
         [target.wgsl-text]\nbindings = \"wgsl-bindings.toml\"\n\
         [target.rust]\nbindings = \"rust-bindings.toml\"\n",
    )
    .expect("write manifest");
    fs::write(
        lib.join("wgsl-bindings.toml"),
        "[annotations.\"triga:shader.Vertex\"]\nsymbol = \"vertex\"\n",
    )
    .expect("write wgsl bindings");
    fs::write(
        lib.join("rust-bindings.toml"),
        "[annotations.\"triga:shader.Note\"]\nsymbol = \"marker\"\n",
    )
    .expect("write rust bindings");
    fs::write(
        lib.join("src/shader.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\n@ annotation { target = fn }\nclass Vertex {\n}\n\n\
         @ public\n@ annotation { target = fn }\nclass Note {\n}\n",
    )
    .expect("write shader contracts");

    let app = dir.join("app.fab");
    fs::write(
        &app,
        "+++\nlocale = \"en\"\n+++\n\nimport from \"triga:shader\"\n\n\
         @ Vertex\nfn unlit_vertex(signed x) → signed {\n    return x\n}\n",
    )
    .expect("write app");

    let spec = discover_package(&app).expect("discover package");
    let resolver = LibraryResolver::with_optional_home(Some(dir.clone()));

    // 1. Target-agnostic package analysis (no explicit target or bindings) discovers
    //    wgsl-text's `vertex` stage binding and suppresses WARN003.
    let agnostic = analyze_package_spec(
        &Config::default(),
        spec.clone(),
        &resolver,
        false,
        None,
        &test_seams(),
    )
    .expect("target-agnostic package analysis should succeed");
    assert!(
        !agnostic
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::WarnUnusedFunction003)),
        "target-agnostic package analysis should suppress WARN003: {:?}",
        agnostic.diagnostics
    );

    // 2. Explicit `Config::target_bindings` WITHOUT setting `target_explicit`:
    //    routes absent from explicit bindings must NOT inherit wgsl-text's
    //    `vertex` role and MUST emit WARN003.
    let mut explicit_bindings = radix_module::driver::TargetBindings::default();
    explicit_bindings
        .annotations
        .insert("triga:shader.Note".to_owned(), "marker".to_owned());
    let explicit_config = Config::default().with_target_bindings(explicit_bindings);
    assert!(!explicit_config.target_explicit);
    let explicit = analyze_package_spec(
        &explicit_config,
        spec,
        &resolver,
        false,
        None,
        &test_seams(),
    )
    .expect("package analysis with explicit target bindings should succeed");
    assert!(
        explicit
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::WarnUnusedFunction003)),
        "explicit target_bindings omitting Vertex must emit WARN003 in package analysis: {:?}",
        explicit.diagnostics
    );
    let _ = fs::remove_dir_all(&dir);
}

/// The co-located test section constructs the file's own `@ public` class
/// through the implicit self-import, and no retired `const`-form binding
/// warning (WARN037) fires for the synthesized line.
#[test]
fn colocated_test_constructs_own_public_class_without_retired_import_warning() {
    let dir = temp_root("own-class-constructs");
    let main = dir.join("main.fab");
    fs::write(
        &main,
        r#"+++ toml
locale = "en"

+++ faber
@ public
class Box {
    let signed v
}

@ public
fn make() → Box {
    return Box { v = 5 }
}

main {
    print make().v
}

+++ faber test
test "local class constructs in test scope" {
    let Box b ← Box { v = 1 }
    assert b.v ≡ 1
    assert make().v ≡ 5
}
"#,
    )
    .expect("write main");
    let analyzed =
        crate::analyze::analyze_package_for_tests(&Config::default(), &main, None, &test_seams())
            .expect("own public class must construct in the test section");
    assert!(
        !analyzed
            .diagnostics
            .iter()
            .any(radix_module::Diagnostic::is_error),
        "expected no errors for the co-located test section, got {:?}",
        analyzed.diagnostics
    );
    assert!(
        !analyzed
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ImportBindingRetired)),
        "the synthesized self-import must use the canonical let {{ … }} form, got {:?}",
        analyzed.diagnostics
    );
    let _ = fs::remove_dir_all(&dir);
}

/// A member import authored inside a test section binds sibling values and
/// types like the same import at module scope.
#[test]
fn colocated_test_member_import_binds_sibling_values_and_types() {
    let dir = temp_root("member-import-binds");
    let main = dir.join("main.fab");
    fs::write(
        &main,
        r#"+++ toml
locale = "en"

+++ faber
@ public
fn clamp(signed x) → signed {
    return x
}

main {
    print clamp(12)
}

+++ faber test
import from "./helpers" let { double, Box }

test "member import binds values and types" {
    assert double(4) ≡ 8
    let Box b ← Box { v = 2 }
    assert b.v ≡ 2
    assert clamp(3) ≡ 3
}
"#,
    )
    .expect("write main");
    fs::write(
        dir.join("helpers.fab"),
        r#"+++ toml
locale = "en"

+++ faber
@ public
fn double(signed x) → signed {
    return x * 2
}

@ public
class Box {
    let signed v
}
"#,
    )
    .expect("write helpers");
    let analyzed =
        crate::analyze::analyze_package_for_tests(&Config::default(), &main, None, &test_seams())
            .expect("a test-section member import must bind its sibling members");
    assert!(
        !analyzed
            .diagnostics
            .iter()
            .any(radix_module::Diagnostic::is_error),
        "expected no errors for the member-importing test section, got {:?}",
        analyzed.diagnostics
    );
    assert!(
        !analyzed
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ImportBindingRetired)),
        "the synthesized self-import must use the canonical let {{ … }} form, got {:?}",
        analyzed.diagnostics
    );
    let _ = fs::remove_dir_all(&dir);
}

/// An authored import inside the test section that overlaps an exported name
/// binds once: the self-import line leaves the authored binding's name out,
/// so no duplicate-definition (SEM005) fires and the test still runs.
#[test]
fn colocated_test_authored_import_overlapping_export_binds_once() {
    let dir = temp_root("authored-import-overlap");
    let main = dir.join("main.fab");
    fs::write(
        &main,
        r#"+++ toml
locale = "en"

+++ faber
@ public
fn clamp(signed x) → signed {
    return x
}

main {
    print clamp(12)
}

+++ faber test
import from "./main" let { clamp }

test "authored import overlaps the self-import" {
    assert clamp(2) ≡ 2
}
"#,
    )
    .expect("write main");
    let analyzed =
        crate::analyze::analyze_package_for_tests(&Config::default(), &main, None, &test_seams())
            .expect("an authored import overlapping an export must bind once");
    assert!(
        !analyzed
            .diagnostics
            .iter()
            .any(radix_module::Diagnostic::is_error),
        "expected no duplicate-definition error for the overlapping import, got {:?}",
        analyzed.diagnostics
    );
    assert!(
        !analyzed
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ImportBindingRetired)),
        "the synthesized self-import must use the canonical let {{ … }} form, got {:?}",
        analyzed.diagnostics
    );
    let _ = fs::remove_dir_all(&dir);
}

/// A test section reaching a module-private top-level item of its own program
/// section is refused with the dedicated `test_section_module_private` issue,
/// not a bare unknown identifier.
#[test]
fn colocated_test_reaching_module_private_fn_is_refused() {
    let dir = temp_root("test-section-private-reach");
    let main = dir.join("main.fab");
    fs::write(
        &main,
        r#"+++ toml
locale = "en"

+++ faber
@ public
fn value() → signed {
    return secret()
}

fn secret() → signed {
    return 7
}

main {
    print value()
}

+++ faber test
test "private reach is refused" {
    assert secret() ≡ 7
}
"#,
    )
    .expect("write main");
    let err =
        crate::analyze::analyze_package_for_tests(&Config::default(), &main, None, &test_seams())
            .err()
            .expect("a test section reaching a module-private fn must be refused");
    assert!(
        err.iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::TestSectionModulePrivate)),
        "expected test_section_module_private, got {err:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// prior work: with the real `norma:console`, `console.out "hi"` (a sink value and
/// a string, two statements that write nothing) checks with W0066, while the
/// forms W0064 recommends check clean.
#[test]
fn discarded_console_out_text_warns_with_real_norma_console() {
    let seams = crate::test_support::test_mir_seams();
    let library_home = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native");
    let analyze = |label: &str, body: &str| {
        let dir = temp_root(label);
        fs::write(
            dir.join("main.fab"),
            format!(
                "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {{\n    {body}\n}}\n"
            ),
        )
        .expect("write entry");
        let config = Config::default()
            .with_target((seams.executed_lane_target)(&Config::default(), &dir).unwrap())
            .with_library_home(library_home.clone());
        analyze_package(&config, &dir, &seams.analysis)
            .unwrap_or_else(|diagnostics| panic!("{body}: {diagnostics:?}"))
            .diagnostics
    };
    let discarded = |diagnostics: &[Diagnostic]| {
        diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(DiagnosticId::DiscardedPureExpression))
            .count()
    };

    let diagnostics = analyze("console-out-text", "console.out \"hi\"");
    assert!(
        !diagnostics.iter().any(Diagnostic::is_error),
        "{diagnostics:?}"
    );
    assert_eq!(discarded(&diagnostics), 1, "{diagnostics:?}");

    for (label, body) in [
        ("console-print", "console.print(\"hi\")"),
        ("console-out-sink", "console.out ⇇ \"hi\\n\""),
        ("console-warn-line", "console.warn_line(\"hi\")"),
    ] {
        let diagnostics = analyze(label, body);
        assert!(
            !diagnostics.iter().any(Diagnostic::is_error),
            "{body}: {diagnostics:?}"
        );
        assert_eq!(discarded(&diagnostics), 0, "{body}: {diagnostics:?}");
    }
}

#[test]
fn package_numeric_gate_preserves_manifest_stage_helper_rounding() {
    use radix_module::hir::visit::HirVisitor;
    use radix_module::hir::{HirExpression, HirExpressionKind, HirItemKind};
    let dir = temp_root("numeric-stage-demand");
    let lib = dir.join("triga");
    fs::create_dir_all(lib.join("src")).unwrap();
    fs::write(lib.join("faber.toml"), "[package]\nname = \"triga\"\n[library]\nprovider = \"triga\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n").unwrap();
    fs::write(
        lib.join("src/shader.fab"),
        "+++\nlocale = \"en\"\n+++\n@ public\n@ annotation { target = fn }\nclass Vertex {}\n",
    )
    .unwrap();
    let app = dir.join("app.fab");
    fs::write(&app, "+++\nlocale = \"en\"\n+++\nimport from \"triga:shader\"\n\nfn chain(f32 a, f32 b) → f32 { return a + b - a }\n@ Vertex\nfn stage(f32 a, f32 b) → f32 { return chain(a, b) }\nmain { print 0 }\n").unwrap();
    let resolver = LibraryResolver::with_optional_home(Some(dir.clone()));
    let spec = discover_package(&app).unwrap();
    for bound in [true, false] {
        let mut bindings = radix_module::driver::TargetBindings::default();
        if bound {
            bindings
                .annotations
                .insert("triga:shader.Vertex".into(), "vertex".into());
        }
        let config = Config::default()
            .with_target(radix_module::codegen::Target::HirRust)
            .with_target_bindings(bindings);
        let mut package =
            analyze_package_spec(&config, spec.clone(), &resolver, false, None, &test_seams())
                .expect("package analysis");
        let unit = &mut package
            .nodes
            .values_mut()
            .find(|node| node.path == app)
            .unwrap()
            .analysis;
        let id = unit
            .hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Function(f) if unit.interner.resolve(f.name) == "chain" => {
                    Some(item.def_id)
                }
                _ => None,
            })
            .unwrap();
        assert!(unit.kernel_eligibility.eligible_helpers().contains(&id));
        assert_eq!(!unit.graphics_stage_roots.is_empty(), bound);
        let mut errors = Vec::new();
        crate::specialize_support::run_numeric_concrete_gates(
            &app,
            unit,
            &radix_module::semantic::passes::air_specialize::AirSpecializationReport::default(),
            radix_types::DeviceMode::Explicit,
            false,
            &mut errors,
        );
        assert!(errors.is_empty(), "{errors:?}");
        #[derive(Default)]
        struct Count(usize);
        impl HirVisitor for Count {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if matches!(expr.kind, HirExpressionKind::Conversion { .. }) {
                    self.0 += 1;
                }
                radix_module::hir::visit::walk_expr(self, expr);
            }
        }
        let function = unit
            .hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Function(f) if item.def_id == id => Some(f),
                _ => None,
            })
            .unwrap();
        let mut count = Count::default();
        count.visit_function(function);
        if bound {
            assert_eq!(count.0, 0, "stage helper must remain narrow");
            let unbound = Config::default().with_target(radix_module::codegen::Target::HirRust);
            radix_module::driver::qualify_for_target(unit, &unbound, "app.fab", "")
                .expect("requalification without stage binding");
            assert!(
                unit.graphics_stage_roots.is_empty(),
                "requalification clears old roots"
            );
        } else {
            assert!(count.0 > 0, "unbound helper must widen");
        }
    }
    let _ = fs::remove_dir_all(dir);
}

#[path = "portable_hir_test.rs"]
mod portable_hir_tests;

#[path = "space_set_import_test.rs"]
mod space_set_import_test;

#[test]
fn retired_norma_math_package_import_reports_migration_diagnostic() {
    for import in [
        "import from \"norma:math\" let math",
        "import from \"norma:math\" let { sin }",
    ] {
        let dir = temp_root("retired-norma-math");
        let entry = dir.join("main.fab");
        fs::write(&entry, format!("{import}\nmain {{}}\n")).unwrap();
        let spec = discover_package(&entry).unwrap();
        let resolver = locked_empty_provider_resolver(&dir);
        let Err(diagnostics) = analyze_package_spec_with_deadline(
            &Config::default(),
            spec,
            &resolver,
            false,
            None,
            None,
            &test_seams(),
            SourceSelection::Automatic,
        ) else {
            panic!("retired module must fail package analysis");
        };
        assert!(
            diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::NormaMathRetired))
        );
        fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn check_package_surfaces_base64_section_warnings_once_per_file() {
    let dir = temp_root("package-base64-section-warnings");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"b64warn\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");

    let long_bytes = vec![b'x'; 60];
    let long_b64 = handroll::base64::encode_wrapped(&long_bytes).replace('\n', "");
    assert!(long_b64.len() > handroll::base64::MIME_LINE_WIDTH);
    let main_path = src.join("main.fab");
    fs::write(
        &main_path,
        format!(
            "import from \"./helper\" let helper\n\nmain {{\n    assert helper.compute_value() ≡ 42\n}}\n\n+++ base64 stdout sha256:{}\n{long_b64}\n",
            handroll::sha256_hex(&long_bytes),
        ),
    )
    .expect("write main.fab");

    let big_bytes = vec![0u8; radix_module::driver::BASE64_SECTION_CAP + 1];
    let helper_path = src.join("helper.fab");
    fs::write(
        &helper_path,
        format!(
            "+++ faber\n@ public\nfn compute_value() → signed {{\n    return 42\n}}\n\n+++ faber test\ntest \"compute_value returns 42\" {{\n    assert compute_value() ≡ 42\n}}\n\n+++ base64 stdout sha256:{}\n{}\n",
            handroll::sha256_hex(&big_bytes),
            handroll::base64::encode_wrapped(&big_bytes),
        ),
    )
    .expect("write helper.fab");

    let diagnostics = crate::analyze::check_package(&Config::default(), &dir, &test_seams());
    let w0005: Vec<_> = diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::Base64LineTooLong))
        .collect();
    let w0006: Vec<_> = diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::Base64SectionOverCap))
        .collect();
    assert_eq!(
        w0005.len(),
        1,
        "expected W0005 once in package check: {diagnostics:?}"
    );
    assert!(!w0005[0].is_error());
    assert_eq!(w0005[0].line, Some(7));
    assert_eq!(
        w0006.len(),
        1,
        "expected W0006 once in package check: {diagnostics:?}"
    );
    assert!(!w0006[0].is_error());
    assert_eq!(w0006[0].line, Some(12));

    // With co-located `+++ faber test` sections active, each file's section warning still appears once.
    let tested =
        crate::analyze::analyze_package_for_tests(&Config::default(), &dir, None, &test_seams())
            .expect("package test analysis must succeed with section warnings");
    assert_eq!(
        tested
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(DiagnosticId::Base64LineTooLong))
            .count(),
        1,
        "W0005 must not duplicate in test mode: {:?}",
        tested.diagnostics
    );
    assert_eq!(
        tested
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(DiagnosticId::Base64SectionOverCap))
            .count(),
        1,
        "W0006 must not duplicate across program + colocated test unit: {:?}",
        tested.diagnostics
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn scoped_deprecation_policy_on_analysis_error() {
    use radix_module::diagnostics::Severity;
    let dir = temp_root("scoped-deprecation-error");
    let entry = dir.join("main.fab");
    for (level, expected) in [
        ("allow", None),
        ("deny", Some(Severity::Error)),
        ("warn", Some(Severity::Warning)),
    ] {
        let source = format!(
            r#"
@ faber deprecated "use v2"
fn old_fn() → signed {{ return 1 }}

@ faber {level}(deprecated)
fn caller() → signed {{
    let signed x ← old_fn()
    return "not an int"
}}
"#
        );
        fs::write(&entry, source).expect("write source");
        let config = Config::default().with_locale_pack(
            radix_module::locale::LocalePack::from_toml_path(
                radix_module::locale::workspace_locale_pack_path("en"),
            )
            .expect("locale"),
        );
        let Err(diagnostics) = analyze_package(&config, &entry, &test_seams()) else {
            panic!("hard error must reject analysis");
        };
        assert!(
            diagnostics
                .iter()
                .any(|d| d.is_error() && d.diagnostic_id() != Some(DiagnosticId::DeprecatedApiUse)),
            "{diagnostics:?}"
        );
        let deprecations: Vec<_> = diagnostics
            .iter()
            .filter(|d| d.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse))
            .map(|d| d.severity)
            .collect();
        assert_eq!(
            deprecations,
            expected.into_iter().collect::<Vec<_>>(),
            "{level}: {diagnostics:?}"
        );
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn package_scoped_deprecation() {
    use radix_module::diagnostics::Severity;
    use radix_module::driver::DiagnosticPolicy;
    let dir = temp_root("scoped-deprecation-success");
    let entry = dir.join("main.fab");
    for (scope, policy, expected) in [
        ("allow", DiagnosticPolicy::default(), vec![Severity::Info]),
        (
            "warn",
            DiagnosticPolicy::default().with_allow("deprecated"),
            vec![Severity::Warning],
        ),
        (
            "deny",
            DiagnosticPolicy::default(),
            vec![Severity::Error, Severity::Info],
        ),
        (
            "allow",
            DiagnosticPolicy::deny_deprecated(),
            vec![Severity::Error],
        ),
    ] {
        fs::write(
            &entry,
            format!(
                r#"
@ public
@ faber deprecated "use v2"
fn old_fn() → signed {{ return 1 }}
@ public
@ faber {scope}(deprecated)
fn scoped() → signed {{ return old_fn() }}
@ public
fn sibling() → signed {{ return old_fn() }}
"#
            ),
        )
        .expect("write source");
        let config = Config::default().with_diagnostic_policy(policy.clone());
        let result = analyze_package(&config, &entry, &test_seams());
        assert_eq!(
            result.is_err(),
            expected.contains(&Severity::Error),
            "{scope}"
        );
        let mut diagnostics = match result {
            Ok(package) => package.diagnostics,
            Err(diags) => diags,
        };
        apply_remaining_diagnostic_policy(&mut diagnostics, &policy);
        let actual: Vec<_> = diagnostics
            .iter()
            .filter(|d| d.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse))
            .map(|d| d.severity)
            .collect();
        assert_eq!(actual, expected, "{scope}: {diagnostics:?}");
    }
    fs::write(
        &entry,
        r#"
@ public
@ faber deprecated "use v2"
fn old_fn() → signed { return 1 }
@ public
@ faber deny(deprecated)
fn caller() → signed {
    @ faber allow(deprecated)
    let signed x ← old_fn()
    return x
}
"#,
    )
    .expect("write nested scopes");
    let nested =
        analyze_package(&Config::default(), &entry, &test_seams()).expect("inner allow wins");
    assert!(
        !nested
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse))
    );
    fs::write(
        dir.join("helper.fab"),
        r#"
@ public
@ faber deprecated "use v2"
fn old_fn() → signed { return 1 }
@ public
@ faber allow(deprecated)
fn quiet() → signed { return old_fn() }
"#,
    )
    .expect("write helper");
    fs::write(
        &entry,
        r#"
import from "./helper" helper
@ public
@ faber deprecated "use v2"
fn old_fn() → signed { return 1 }
@ public
fn caller() → signed { return old_fn() }
main { print helper.quiet() }
"#,
    )
    .expect("write entry");
    let package =
        analyze_package(&Config::default(), &entry, &test_seams()).expect("analyze units");
    let actual: Vec<_> = package
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse))
        .map(|d| d.severity)
        .collect();
    assert_eq!(actual, vec![Severity::Info], "{:?}", package.diagnostics);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn external_emitter_preflight_scans_real_package_for_every_registry_plugin() {
    let dir = temp_root("external-inf-preflight");
    let entry = dir.join("main.fab");
    fs::write(&entry, "functio value(inf x) → inf { redde x }\n").unwrap();
    let config = Config::default().with_locale_pack(radix_module::locale::latin_locale_pack());
    let package = analyze_package(&config, &entry, &test_seams()).expect("analyze source");
    let routes: Vec<_> = radix_module::codegen::Target::ALL
        .iter()
        .filter_map(|target| {
            target
                .external_emitter_plugin()
                .map(|plugin| (target.as_str(), plugin))
        })
        .collect();
    assert!(!routes.is_empty());
    assert!(preflight_external_emitter(&package, "rust", "faber-emit-rust").is_ok());
    assert!(preflight_external_emitter(&package, "wasm-text", "faber-emit-wasm").is_ok());
    for (target, plugin) in routes
        .into_iter()
        .filter(|(target, _)| !matches!(*target, "rust" | "wasm-text"))
        .chain([
            ("haskell", "faber-emit-haskell"),
            ("future-plugin", "faber-emit-future-plugin"),
        ])
    {
        let diag = preflight_external_emitter(&package, target, plugin).unwrap_err();
        for (key, value) in [
            ("issue", "inf_target_unsupported_not_yet"),
            ("type", "inf"),
            ("target", target),
            ("plugin", plugin),
        ] {
            assert!(
                diag.args
                    .iter()
                    .any(|arg| arg.name == key && arg.value == value),
                "{diag:?}"
            );
        }
    }
    fs::write(&entry, "functio value(signatus x) → signatus { redde x }\n").unwrap();
    let bounded = analyze_package(&config, &entry, &test_seams()).expect("analyze bounded source");
    assert!(preflight_external_emitter(&bounded, "rust", "faber-emit-rust").is_ok());
    for name in ["llvm", "llvm-text", "llvm-host", "llvm-ir"] {
        assert!(radix_module::codegen::Target::from_spelling(name).is_none());
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn rust_external_preflight_refuses_reference_field_maps_and_family_patterns() {
    fn resolver(config: &Config, _: &Path) -> Result<LibraryResolver, Vec<Diagnostic>> {
        Ok(LibraryResolver::new(config.library_home.as_ref().unwrap()))
    }
    let seams = AnalysisSeams {
        resolver_for_package: resolver,
        ..test_seams()
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference");
    let config = Config::default()
        .with_target(radix_module::codegen::Target::HirFhir)
        .with_dev_locale_root()
        .with_library_home(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native"));
    for case in [
        "feature/field-map/identity.fab",
        "keyword/discerne/family-ratio.fab",
        "keyword/discerne/family-record-struct.fab",
        "keyword/discerne/family-record-variant.fab",
        "keyword/discerne/family-tensor.fab",
    ] {
        let package = analyze_package(&config, &root.join(case), &seams)
            .unwrap_or_else(|e| panic!("{case}: {e:?}"));
        let diagnostic =
            preflight_external_emitter(&package, "rust", "faber-emit-rust").unwrap_err();
        assert_eq!(
            diagnostic.diagnostic_id,
            Some(DiagnosticId::CodegenUnsupportedNotYet),
            "{case}"
        );
        assert!(
            preflight_external_emitter(&package, "go", "faber-emit-go").is_ok(),
            "{case}"
        );
        let clif = config
            .clone()
            .with_target(radix_module::codegen::Target::MirClif);
        analyze_package(&clif, &root.join(case), &seams)
            .unwrap_or_else(|e| panic!("{case} on clif: {e:?}"));
    }
    let dir = temp_root("rust-capabilities");
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { let signed x ← 1\n print x\n }\n").unwrap();
    let package = analyze_package(&config, &entry, &seams).unwrap();
    assert!(preflight_external_emitter(&package, "rust", "faber-emit-rust").is_ok());
    fs::remove_dir_all(dir).unwrap();
}

/// Regression guard for #892: local providers and library imports reuse their
/// single completed analysis for provider carriage instead of re-entering
/// `provider_unit_for_target` / `provider_unit_for_peeled_target`, while still
/// populating nested provider trees on carried units.
#[test]
fn analyze_package_reuses_single_pass_analyses_for_provider_carriage() {
    fn resolver(config: &Config, _: &Path) -> Result<LibraryResolver, Vec<Diagnostic>> {
        Ok(LibraryResolver::new(config.library_home.as_ref().unwrap()))
    }
    let dir = temp_root("single-pass-provider-carriage");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "singlepasscarriage"
version = "0.1.0"

[locale]
locale = "en"

[paths]
source = "."
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(
        dir.join("shared.fab"),
        r#"
@ public
fn tag() → string {
  return "ok"
}
"#,
    )
    .expect("write shared");
    fs::write(
        dir.join("left.fab"),
        r#"
import from "./shared" shared

@ public
fn left_tag() → string {
  return shared.tag()
}
"#,
    )
    .expect("write left");
    fs::write(
        dir.join("right.fab"),
        r#"
import from "./shared" shared

@ public
fn right_tag() → string {
  return shared.tag()
}
"#,
    )
    .expect("write right");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:json"
import from "./left" left
import from "./right" right

main {
  print left.left_tag()
  print right.right_tag()
  print json.try_parse("1") ≢ null
}
"#,
    )
    .expect("write entry");

    let config = Config::default()
        .with_dev_locale_root()
        .with_library_home(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native"));
    let seams = AnalysisSeams {
        resolver_for_package: resolver,
        ..test_seams()
    };
    let (result, counts) = phase_counts::measure(|| analyze_package(&config, &entry, &seams));
    let package = result.expect("analyze package");

    assert_eq!(counts.modules_analyzed, 4);
    assert_eq!(
        counts.provider_units_minted, 0,
        "local and library imports must reuse their single-pass analysis"
    );

    let entry_unit = package.entry_node().expect("entry node");
    for local_edge in ["./left", "./right"] {
        let carried = entry_unit
            .analysis
            .provider_units
            .get(local_edge)
            .unwrap_or_else(|| panic!("missing carried provider {local_edge}"));
        let guard = carried
            .lock_unit()
            .unwrap_or_else(|| panic!("provider {local_edge} failed"));
        assert!(
            matches!(
                guard.nested.get("./shared"),
                Some(CarriedProviderUnit::Unit(_))
            ),
            "{local_edge} must preserve nested ./shared provider"
        );
    }

    let json_carried = entry_unit
        .analysis
        .provider_units
        .get("norma:json")
        .expect("missing carried norma:json provider");
    let json_guard = json_carried
        .lock_unit()
        .expect("norma:json provider must be Unit");
    assert!(
        !json_guard.nested.is_empty(),
        "norma:json carried provider must preserve nested library dependencies"
    );
    for (_, nested) in json_guard.nested.iter() {
        assert!(matches!(nested, CarriedProviderUnit::Unit(_)));
    }

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn analyze_package_reuses_template_provider_analysis() {
    let dir = temp_root("template-provider-carriage");
    fs::create_dir_all(dir.join("templates")).expect("create templates directory");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "templatecarriage"
version = "0.1.0"

[locale]
locale = "en"

[paths]
source = "."
entry = "main.fab"

[paths.templates]
shared = "templates"
"#,
    )
    .expect("write manifest");
    fs::write(
        dir.join("templates/util.fab"),
        "@ public\nfn tag() → string { return \"ok\" }\n",
    )
    .expect("write template provider");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        "import from \"§shared/util\" util\n\nmain {\n  print util.tag()\n}\n",
    )
    .expect("write entry");

    let config = Config::default().with_dev_locale_root();
    let (result, counts) =
        phase_counts::measure(|| analyze_package(&config, &entry, &test_seams()));
    let package = result.expect("analyze template import package");
    assert_eq!(counts.modules_analyzed, 2);
    assert_eq!(
        counts.provider_units_minted, 0,
        "template imports must reuse their single-pass analysis"
    );
    assert!(
        package
            .entry_node()
            .expect("entry node")
            .analysis
            .provider_units
            .get("§shared/util")
            .is_some()
    );
}

#[test]
fn preflight_external_emitter_isolates_host_inf_for_device_only_routes() {
    let dir = temp_root("device-inf-preflight");
    let entry = dir.join("main.fab");
    let config = Config::default().with_locale_pack(radix_module::locale::latin_locale_pack());

    let assert_both = |package: &AnalyzedProgram, target: &str, plugin: &str, expect_ok: bool| {
        let pkg_res = preflight_external_emitter(package, target, plugin);
        assert_eq!(
            pkg_res.is_ok(),
            expect_ok,
            "package preflight {target}/{plugin}: {pkg_res:?}"
        );
        let node = package.entry_node().expect("entry node");
        let node_res =
            super::preflight_external_emitter_node(&node.path, &node.analysis, target, plugin);
        assert_eq!(
            node_res.is_ok(),
            expect_ok,
            "node preflight {target}/{plugin}: {node_res:?}"
        );
        if let Err(diag) = pkg_res {
            for (key, value) in [
                ("issue", "inf_target_unsupported_not_yet"),
                ("type", "inf"),
                ("target", target),
                ("plugin", plugin),
            ] {
                assert!(
                    diag.args
                        .iter()
                        .any(|arg| arg.name == key && arg.value == value),
                    "{diag:?}"
                );
            }
        }
    };

    // Host-only `inf` alongside a clean kernel and clean helper.
    fs::write(
        &entry,
        r#"
@ nucleum
functio clean_helper(i32 x) → i32 { redde x }
functio host_only(inf x) → inf { redde x }
@ nucleum
functio dev_kernel(i32 x) → i32 { redde clean_helper(x) }
"#,
    )
    .unwrap();
    let host_only = analyze_package(&config, &entry, &test_seams()).expect("analyze host-only");
    assert_both(&host_only, "cuda", "faber-emit-cuda", true);
    assert_both(&host_only, "wgsl", "faber-emit-wgsl", true);
    assert_both(&host_only, "go", "faber-emit-go", false);
    assert_both(&host_only, "c", "faber-emit-c", false);

    // Kernel-free module with host `inf`.
    fs::write(&entry, "functio host_only(inf x) → inf { redde x }\n").unwrap();
    let kernel_free = analyze_package(&config, &entry, &test_seams()).expect("analyze kernel-free");
    assert_both(&kernel_free, "cuda", "faber-emit-cuda", true);
    assert_both(&kernel_free, "wgsl", "faber-emit-wgsl", true);
    assert_both(&kernel_free, "go", "faber-emit-go", false);
    assert_both(&kernel_free, "c", "faber-emit-c", false);

    // Semantic analysis rejects `inf` authored directly inside `@ nucleum` (E0679), so exercise
    // the preflight boundary directly by wiring the analyzed `dev_kernel` to call `host_only`
    // (transitive callee) and separately marking `host_only` as a kernel (direct).
    let mut transitive_inf = host_only;
    let node = transitive_inf
        .nodes
        .values_mut()
        .next()
        .expect("entry node");
    let host_def = node
        .analysis
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_module::hir::HirItemKind::Function(func)
                if node.analysis.interner.resolve(func.name) == "host_only" =>
            {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("host_only def");
    let kernel_item = node
        .analysis
        .hir
        .items
        .iter_mut()
        .find(|item| match &item.kind {
            radix_module::hir::HirItemKind::Function(func) => func.is_kernel,
            _ => false,
        })
        .expect("kernel item");
    if let radix_module::hir::HirItemKind::Function(func) = &mut kernel_item.kind
        && let Some(body) = &mut func.body
    {
        body.statements.push(radix_module::hir::HirStatement {
            id: radix_module::hir::HirId(9000),
            kind: radix_module::hir::HirStatementKind::Expr(radix_module::hir::HirExpression {
                id: radix_module::hir::HirId(9001),
                kind: radix_module::hir::HirExpressionKind::Call(
                    Box::new(radix_module::hir::HirExpression {
                        id: radix_module::hir::HirId(9002),
                        kind: radix_module::hir::HirExpressionKind::Path(host_def),
                        ty: None,
                        span: radix_module::lexer::Span::default(),
                    }),
                    Vec::new(),
                    Vec::new(),
                    None,
                ),
                ty: None,
                span: radix_module::lexer::Span::default(),
            }),
            span: radix_module::lexer::Span::default(),
        });
    }
    assert_both(&transitive_inf, "cuda", "faber-emit-cuda", false);
    assert_both(&transitive_inf, "wgsl", "faber-emit-wgsl", false);
    assert_both(&transitive_inf, "go", "faber-emit-go", false);
    assert_both(&transitive_inf, "c", "faber-emit-c", false);

    let mut direct_inf = kernel_free;
    let node = direct_inf.nodes.values_mut().next().expect("entry node");
    for item in &mut node.analysis.hir.items {
        if let radix_module::hir::HirItemKind::Function(func) = &mut item.kind {
            func.is_kernel = true;
        }
    }
    assert_both(&direct_inf, "cuda", "faber-emit-cuda", false);
    assert_both(&direct_inf, "wgsl", "faber-emit-wgsl", false);
    assert_both(&direct_inf, "go", "faber-emit-go", false);
    assert_both(&direct_inf, "c", "faber-emit-c", false);

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn preflight_external_emitter_checks_imported_callees_for_device_only_routes() {
    let config = Config::default().with_locale_pack(radix_module::locale::latin_locale_pack());

    let assert_both = |package: &AnalyzedProgram, target: &str, plugin: &str, expect_ok: bool| {
        let pkg_res = preflight_external_emitter(package, target, plugin);
        assert_eq!(
            pkg_res.is_ok(),
            expect_ok,
            "package preflight {target}/{plugin}: {pkg_res:?}"
        );
        let node = package.entry_node().expect("entry node");
        let node_res =
            super::preflight_external_emitter_node(&node.path, &node.analysis, target, plugin);
        assert_eq!(
            node_res.is_ok(),
            expect_ok,
            "node preflight {target}/{plugin}: {node_res:?}"
        );
        if let Err(diag) = pkg_res {
            for (key, value) in [
                ("issue", "inf_target_unsupported_not_yet"),
                ("type", "inf"),
                ("target", target),
                ("plugin", plugin),
            ] {
                assert!(
                    diag.args
                        .iter()
                        .any(|arg| arg.name == key && arg.value == value),
                    "{diag:?}"
                );
            }
        }
    };

    let inject_inf_local = |provider: &radix_module::driver::CarriedProviderUnit,
                            struct_name: Option<&str>,
                            fn_name: &str| {
        let radix_module::driver::CarriedProviderUnit::Unit(arc) = provider else {
            panic!("expected provider unit");
        };
        let mut guard = arc.lock().expect("lock provider");
        let inf_ty = guard.types.sized_numeric(
            radix_module::semantic::Primitive::Int,
            radix_types::NumericWidth::Inf,
        );
        let target_sym = guard.interner.intern(fn_name);
        let struct_sym = struct_name.map(|name| guard.interner.intern(name));
        let local_name = guard.interner.intern("hidden_inf");
        let local_stmt = radix_module::hir::HirStatement {
            id: radix_module::hir::HirId(9500),
            kind: radix_module::hir::HirStatementKind::Local(radix_module::hir::HirLocal {
                def_id: radix_module::hir::DefId(9501),
                name: local_name,
                ty: Some(inf_ty),
                init: None,
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: Default::default(),
            }),
            span: radix_module::lexer::Span::default(),
        };
        let mut injected = false;
        for item in &mut guard.hir.items {
            match (&mut item.kind, struct_sym) {
                (radix_module::hir::HirItemKind::Function(func), None)
                    if func.name == target_sym =>
                {
                    func.body
                        .as_mut()
                        .expect("function body")
                        .statements
                        .push(local_stmt.clone());
                    injected = true;
                }
                (radix_module::hir::HirItemKind::Struct(strukt), Some(s_sym))
                    if strukt.name == s_sym =>
                {
                    for method in &mut strukt.methods {
                        if method.func.name == target_sym {
                            method
                                .func
                                .body
                                .as_mut()
                                .expect("method body")
                                .statements
                                .push(local_stmt.clone());
                            injected = true;
                        }
                    }
                }
                _ => {}
            }
        }
        assert!(
            injected,
            "failed to inject inf local into {struct_name:?}.{fn_name}"
        );
    };

    // 1. Producer with host-only `inf` + clean pure-static helper called by kernel.
    let dir_direct = temp_root("device-inf-imported-helper");
    let helper_direct = dir_direct.join("helper.fab");
    let entry_direct = dir_direct.join("main.fab");
    fs::write(
        &helper_direct,
        r#"
@ publica
functio clean_helper(i32 x) purus generis → i32 {
    redde x
}
@ publica
functio host_only(inf x) → inf {
    redde x
}
"#,
    )
    .unwrap();
    fs::write(
        &entry_direct,
        r#"
importa ex "./helper" helper
@ nucleum
functio dev_kernel(i32 x) → i32 {
    redde helper.clean_helper(x)
}
"#,
    )
    .unwrap();
    let clean_pkg =
        analyze_package(&config, &entry_direct, &test_seams()).expect("analyze clean helper pkg");
    assert_both(&clean_pkg, "cuda", "faber-emit-cuda", true);
    assert_both(&clean_pkg, "wgsl", "faber-emit-wgsl", true);
    assert_both(&clean_pkg, "wgsl-text", "faber-emit-wgsl", true);
    assert!(preflight_external_emitter(&clean_pkg, "go", "faber-emit-go").is_err());
    assert!(preflight_external_emitter(&clean_pkg, "c", "faber-emit-c").is_err());

    // Inject an `inf`-typed local into the imported non-kernel helper body (signature stays clean).
    {
        let entry = clean_pkg.entry_node().expect("entry node");
        let helper = entry
            .analysis
            .provider_units
            .get("./helper")
            .expect("carried helper");
        inject_inf_local(helper, None, "clean_helper");
    }
    assert_both(&clean_pkg, "cuda", "faber-emit-cuda", false);
    assert_both(&clean_pkg, "wgsl", "faber-emit-wgsl", false);
    assert_both(&clean_pkg, "wgsl-text", "faber-emit-wgsl", false);
    assert_both(&clean_pkg, "rust", "faber-emit-rust", true);
    assert_both(&clean_pkg, "wasm-text", "faber-emit-wasm", true);

    // Same case via selective import (`importa ex "./helper" sit { clean_helper }`).
    fs::write(
        &entry_direct,
        r#"
importa ex "./helper" sit { clean_helper }
@ nucleum
functio dev_kernel(i32 x) → i32 {
    redde clean_helper(x)
}
"#,
    )
    .unwrap();
    let selective_pkg = analyze_package(&config, &entry_direct, &test_seams())
        .expect("analyze selective helper pkg");
    assert_both(&selective_pkg, "cuda", "faber-emit-cuda", true);
    {
        let entry = selective_pkg.entry_node().expect("entry node");
        let helper = entry
            .analysis
            .provider_units
            .get("./helper")
            .expect("carried helper");
        inject_inf_local(helper, None, "clean_helper");
    }
    assert_both(&selective_pkg, "cuda", "faber-emit-cuda", false);
    assert_both(&selective_pkg, "wgsl", "faber-emit-wgsl", false);
    let _ = fs::remove_dir_all(dir_direct);

    // 2. Transitive imported helper (`main.dev_kernel -> mid.hop -> leaf.deep_helper`).
    let dir_trans = temp_root("device-inf-imported-transitive");
    let leaf = dir_trans.join("leaf.fab");
    let mid = dir_trans.join("mid.fab");
    let entry_trans = dir_trans.join("main.fab");
    fs::write(
        &leaf,
        r#"
@ publica
functio deep_helper(i32 x) purus generis → i32 {
    redde x
}
@ publica
functio host_only(inf x) → inf {
    redde x
}
"#,
    )
    .unwrap();
    fs::write(
        &mid,
        r#"
importa ex "./leaf" leaf
@ publica
functio hop(i32 x) purus generis → i32 {
    redde x
}
functio host_bridge(i32 x) → i32 {
    redde leaf.deep_helper(x)
}
"#,
    )
    .unwrap();
    fs::write(
        &entry_trans,
        r#"
importa ex "./mid" mid
@ nucleum
functio dev_kernel(i32 x) → i32 {
    redde mid.hop(x)
}
"#,
    )
    .unwrap();
    let trans_pkg = analyze_package(&config, &entry_trans, &test_seams())
        .expect("analyze transitive helper pkg");
    assert_both(&trans_pkg, "cuda", "faber-emit-cuda", true);
    assert_both(&trans_pkg, "wgsl", "faber-emit-wgsl", true);
    {
        let entry = trans_pkg.entry_node().expect("entry node");
        let mid_unit = entry
            .analysis
            .provider_units
            .get("./mid")
            .expect("carried mid");
        // Wire `mid.hop` to execute the real compiler-analyzed `leaf.deep_helper(x)` call
        // from `host_bridge`, and inject an `inf` local into `leaf.deep_helper`.
        let leaf_unit = {
            let radix_module::driver::CarriedProviderUnit::Unit(arc) = mid_unit else {
                panic!("expected mid provider unit");
            };
            let mut guard = arc.lock().expect("lock mid");
            let hop_sym = guard.interner.intern("hop");
            let bridge_sym = guard.interner.intern("host_bridge");
            let bridge_body = guard
                .hir
                .items
                .iter()
                .find_map(|item| match &item.kind {
                    radix_module::hir::HirItemKind::Function(func) if func.name == bridge_sym => {
                        func.body.clone()
                    }
                    _ => None,
                })
                .expect("host_bridge body");
            let hop = guard
                .hir
                .items
                .iter_mut()
                .find_map(|item| match &mut item.kind {
                    radix_module::hir::HirItemKind::Function(func) if func.name == hop_sym => {
                        Some(func)
                    }
                    _ => None,
                })
                .expect("hop");
            hop.body = Some(bridge_body);
            guard.nested.get("./leaf").expect("carried leaf").clone()
        };
        // Still clean before `leaf.deep_helper` carries `inf`.
        assert_both(&trans_pkg, "cuda", "faber-emit-cuda", true);
        inject_inf_local(&leaf_unit, None, "deep_helper");
    }
    assert_both(&trans_pkg, "cuda", "faber-emit-cuda", false);
    assert_both(&trans_pkg, "wgsl", "faber-emit-wgsl", false);
    let _ = fs::remove_dir_all(dir_trans);

    // 3. Imported struct method whose body names `inf` vs uncalled `inf` method on same struct.
    let dir_method = temp_root("device-inf-imported-method");
    let geom = dir_method.join("geom.fab");
    let entry_method = dir_method.join("main.fab");
    fs::write(
        &geom,
        r#"
@ publica
genus Boxed {
    varia i32 v

    functio clean_method() → i32 {
        redde ego.v
    }

    functio bad_method() → i32 {
        sit inf tmp ← 0
        redde ego.v
    }
}
@ publica
functio host_only(inf x) → inf {
    redde x
}
"#,
    )
    .unwrap();
    fs::write(
        &entry_method,
        r#"
importa ex "./geom" geom
@ nucleum
functio dev_kernel(i32 x) → i32 {
    redde x
}
"#,
    )
    .unwrap();
    let method_pkg =
        analyze_package(&config, &entry_method, &test_seams()).expect("analyze method pkg");
    // Wire `dev_kernel` to take `geom.Boxed` and call `clean_method` first, then `bad_method`.
    // Wait: first verify the clean module passes preflight.
    assert_both(&method_pkg, "cuda", "faber-emit-cuda", true);
    let mut method_pkg = method_pkg;
    {
        let entry = method_pkg
            .nodes
            .values_mut()
            .find(|n| n.is_entry)
            .expect("entry node");
        let geom_sym = entry.analysis.interner.intern("geom");
        let geom_id = entry
            .analysis
            .resolver
            .namespace_file_identity(geom_sym)
            .expect("geom identity")
            .clone();
        let boxed_def = entry
            .analysis
            .resolver
            .imported_nominal_def_id_by_name(
                radix_module::file_interface::InterfaceNominalKind::Struct,
                Some(&geom_id),
                "Boxed",
                &entry.analysis.interner,
            )
            .expect("Boxed def");
        let boxed_ty = entry
            .analysis
            .types
            .intern(radix_types::Type::Struct(boxed_def));
        let clean_sym = entry.analysis.interner.intern("clean_method");
        let call_expr = radix_module::hir::HirExpression {
            id: radix_module::hir::HirId(9600),
            kind: radix_module::hir::HirExpressionKind::MethodCall(
                Box::new(radix_module::hir::HirExpression {
                    id: radix_module::hir::HirId(9601),
                    kind: radix_module::hir::HirExpressionKind::Path(radix_module::hir::DefId(
                        9602,
                    )),
                    ty: Some(boxed_ty),
                    span: radix_module::lexer::Span::default(),
                }),
                clean_sym,
                Vec::new(),
                Vec::new(),
                None,
            ),
            ty: None,
            span: radix_module::lexer::Span::default(),
        };
        let kernel = entry
            .analysis
            .hir
            .items
            .iter_mut()
            .find_map(|item| match &mut item.kind {
                radix_module::hir::HirItemKind::Function(func) if func.is_kernel => Some(func),
                _ => None,
            })
            .expect("kernel");
        kernel
            .body
            .as_mut()
            .expect("body")
            .statements
            .push(radix_module::hir::HirStatement {
                id: radix_module::hir::HirId(9603),
                kind: radix_module::hir::HirStatementKind::Expr(call_expr),
                span: radix_module::lexer::Span::default(),
            });
    }
    // Calling `clean_method` ignores uncalled `bad_method` and producer `host_only`.
    assert_both(&method_pkg, "cuda", "faber-emit-cuda", true);
    assert_both(&method_pkg, "wgsl", "faber-emit-wgsl", true);

    // Calling `bad_method` on the same imported struct refuses for `cuda`/`wgsl`.
    {
        let entry = method_pkg
            .nodes
            .values_mut()
            .find(|n| n.is_entry)
            .expect("entry node");
        let bad_sym = entry.analysis.interner.intern("bad_method");
        let kernel = entry
            .analysis
            .hir
            .items
            .iter_mut()
            .find_map(|item| match &mut item.kind {
                radix_module::hir::HirItemKind::Function(func) if func.is_kernel => Some(func),
                _ => None,
            })
            .expect("kernel");
        let last_stmt = kernel
            .body
            .as_mut()
            .expect("body")
            .statements
            .last_mut()
            .expect("call stmt");
        if let radix_module::hir::HirStatementKind::Expr(expr) = &mut last_stmt.kind
            && let radix_module::hir::HirExpressionKind::MethodCall(_, method, ..) = &mut expr.kind
        {
            *method = bad_sym;
        }
    }
    assert_both(&method_pkg, "cuda", "faber-emit-cuda", false);
    assert_both(&method_pkg, "wgsl", "faber-emit-wgsl", false);
    let _ = fs::remove_dir_all(dir_method);
}

#[path = "read_observer_test.rs"]
mod read_observer_test;
