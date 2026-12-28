//! Package-level slice-view qualification across unrelated imports, carried providers, and targets.

use super::{AnalysisSeams, analyze_package, preflight_external_emitter};
use crate::discovery::PackageSpec;
use crate::library::LibraryResolver;
use radix_module::codegen::Target;
use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
use radix_module::hir::artifact::{load_canonical_snapshot, load_package_unit_artifact};
use radix_module::hir::serialize::from_analyzed;
use radix_module::locale::LocalePack;
use std::path::Path;
use tempfile::TempDir;

fn locale(_: &Path, _: Option<&str>) -> Result<Option<LocalePack>, Box<Diagnostic>> {
    LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path("en"))
        .map(Some)
        .map_err(|e| Box::new(Diagnostic::error(e.to_string())))
}

fn manifest(_: &PackageSpec) -> Result<(), Box<Diagnostic>> {
    Ok(())
}

fn resolver(config: &Config, _: &Path) -> Result<LibraryResolver, Vec<Diagnostic>> {
    let home = config.library_home.clone().unwrap_or_default();
    Ok(LibraryResolver::new(&home))
}

fn seams() -> AnalysisSeams {
    AnalysisSeams {
        locale_loader: locale,
        manifest_validator: manifest,
        resolver_for_package: resolver,
    }
}

fn config(target: Target) -> Config {
    Config::default()
        .with_dev_locale_root()
        .with_target(target)
        .with_locale_pack(
            LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path("en"))
                .expect("load English locale pack"),
        )
}

fn write_pkg(files: &[(&str, &str)]) -> (TempDir, std::path::PathBuf) {
    let dir = TempDir::new().expect("temp dir");
    for (name, content) in files {
        let path = dir.path().join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create parent");
        }
        std::fs::write(path, content).expect("write file");
    }
    let entry = dir.path().join("main.fab");
    (dir, entry)
}

#[test]
fn unrelated_imports_do_not_trigger_view_refusals() {
    let (_dir, entry) = write_pkg(&[
        (
            "helper.fab",
            "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn double_it(signed x) → signed {\n    return x * 2\n}\n",
        ),
        (
            "main.fab",
            "+++ toml\nlocale = \"en\"\n+++ faber\nimport from \"./helper\"\nmain {\n    let signed v ← helper.double_it(21)\n    if v ≡ 0 {}\n}\n",
        ),
    ]);
    let pkg = analyze_package(&config(Target::HirFhir), &entry, &seams()).expect("analyze");
    for (target, plugin) in [
        ("c", "faber-emit-c"),
        ("go", "faber-emit-go"),
        ("rust", "faber-emit-rust"),
    ] {
        assert!(
            preflight_external_emitter(&pkg, target, plugin).is_ok(),
            "{target} should allow unrelated imports"
        );
    }
}

#[test]
fn imported_byte_view_is_refused_on_c_and_go_with_owning_file_and_span() {
    let lib_src = "@ public\nfn first_byte<size N>(list<b8, [N]> raw, signed off) → u8 ⇥ string {\n    let ref list<b8, [N]> view ← raw.slice<size N>(off)\n    return view[0] ↦ u8\n}\n";
    let main_src = "import from \"./bytes_lib\"\nmain {\n    let list<b8, [2]> raw ← |2a 30| ↦ list<b8, [2]>\n    let u8 v ← bytes_lib.first_byte<size 2>(raw, 0) ⊥ 0\n    if v ≡ 0 {}\n}\n";
    let (_dir, entry) = write_pkg(&[
        (
            "bytes_lib.fab",
            &format!("+++ toml\nlocale = \"en\"\n+++ faber\n{lib_src}"),
        ),
        (
            "main.fab",
            &format!("+++ toml\nlocale = \"en\"\n+++ faber\n{main_src}"),
        ),
    ]);

    let standalone_err = analyze_source(
        &Session::new(config(Target::HirC)),
        "bytes_lib.fab",
        lib_src,
        AnalyzeRequest::default(),
    )
    .err()
    .expect("standalone C must refuse byte view");
    let expected_span = standalone_err
        .iter()
        .find(|d| d.diagnostic_id() == Some(DiagnosticId::SliceViewTargetUnsupported))
        .expect("E1256 in standalone")
        .span;

    let mut pkg = analyze_package(&config(Target::HirFhir), &entry, &seams()).expect("neutral pkg");
    for (target, plugin) in [("c", "faber-emit-c"), ("go", "faber-emit-go")] {
        let err = preflight_external_emitter(&pkg, target, plugin)
            .expect_err("external preflight must refuse imported byte view");
        assert_eq!(
            err.diagnostic_id(),
            Some(DiagnosticId::SliceViewTargetUnsupported)
        );
        assert!(
            err.file.ends_with("bytes_lib.fab"),
            "unexpected file: {}",
            err.file
        );
        assert_eq!(err.span, expected_span, "{target} span mismatch");
    }
    assert!(preflight_external_emitter(&pkg, "rust", "faber-emit-rust").is_ok());
    assert!(crate::qualify::qualify_program(&mut pkg, &config(Target::MirClif)).is_ok());

    // Reloaded carried-provider path keeps the exact diagnostic ID and span.
    let entry_id = pkg.entry.clone().expect("entry id");
    let entry_unit = &pkg.nodes[&entry_id].analysis;
    let mut artifact = from_analyzed(
        entry_unit,
        "0000000000000000000000000000000000000000000000000000000000000000",
        "main.fab",
    );
    artifact.analysis_stamp = 0;
    let compact = radix_hir_fhir::encode_canonical_sexp_compact(&artifact).expect("encode compact");
    let bfab = radix_hir_fhir::encode_canonical_bfab(&artifact).expect("encode bfab");
    for (label, reloaded) in [
        (
            "artifact",
            load_package_unit_artifact(artifact).expect("artifact"),
        ),
        (
            "compact",
            load_canonical_snapshot(
                radix_hir_fhir::decode_canonical_sexp(&compact).expect("compact"),
            )
            .expect("compact"),
        ),
        (
            "bfab",
            load_canonical_snapshot(radix_hir_fhir::decode_canonical_bfab(&bfab).expect("bfab"))
                .expect("bfab"),
        ),
    ] {
        let err = super::preflight_external_emitter_node(
            Path::new("main.fab"),
            &reloaded,
            "c",
            "faber-emit-c",
        )
        .expect_err("reloaded carried provider must refuse C");
        assert_eq!(
            err.diagnostic_id(),
            Some(DiagnosticId::SliceViewTargetUnsupported),
            "{label}"
        );
        assert_eq!(err.span, expected_span, "{label} span mismatch");
    }
}

#[test]
fn imported_tensor_view_is_refused_on_c_go_and_rust_and_allowed_on_clif() {
    let lib_src = "@ public\nfn slice_head<size D>(tf32[4, D] raw) → f32 {\n    let tf32[2, D] head ← raw.slice<size 2>(1)\n    return head[[0, 0]]\n}\n";
    let main_src = "import from \"./tensor_lib\"\nmain {\n    let tf32[4, 2] m ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] ↦ tensor<f32, [4, 2]>\n    let f32 x ← tensor_lib.slice_head<size 2>(m)\n    if x ≡ 0.0 {}\n}\n";
    let (_dir, entry) = write_pkg(&[
        (
            "tensor_lib.fab",
            &format!("+++ toml\nlocale = \"en\"\n+++ faber\n{lib_src}"),
        ),
        (
            "main.fab",
            &format!("+++ toml\nlocale = \"en\"\n+++ faber\n{main_src}"),
        ),
    ]);

    let standalone_err = analyze_source(
        &Session::new(config(Target::HirC)),
        "tensor_lib.fab",
        lib_src,
        AnalyzeRequest::default(),
    )
    .err()
    .expect("standalone C must refuse tensor view");
    let expected_span = standalone_err
        .iter()
        .find(|d| d.diagnostic_id() == Some(DiagnosticId::TensorSliceViewTargetUnsupported))
        .expect("E1847 in standalone")
        .span;

    let mut pkg = analyze_package(&config(Target::HirFhir), &entry, &seams()).expect("neutral pkg");
    for (target, plugin) in [
        ("c", "faber-emit-c"),
        ("go", "faber-emit-go"),
        ("rust", "faber-emit-rust"),
    ] {
        let err = preflight_external_emitter(&pkg, target, plugin)
            .expect_err("external preflight must refuse imported tensor view");
        assert_eq!(
            err.diagnostic_id(),
            Some(DiagnosticId::TensorSliceViewTargetUnsupported)
        );
        assert!(
            err.file.ends_with("tensor_lib.fab"),
            "unexpected file: {}",
            err.file
        );
        assert_eq!(err.span, expected_span, "{target} span mismatch");
    }
    assert!(crate::qualify::qualify_program(&mut pkg, &config(Target::MirClif)).is_ok());
}
