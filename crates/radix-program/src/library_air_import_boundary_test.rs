//! GT02: the AIR lane's import boundary, pinned at its first failing phase.
//!
//! A module-qualified call to an imported library function (`nn.scale_layer(x,
//! w)`) is admitted by the AIR purity pass only when the dependency's file
//! interface marks `scale_layer` in `air_callables` (`@ radix { lane = "air" }`).
//! An unmarked `@ public` layer declines with `SEM059.non_air_call`; when
//! `@ public @ radix { lane = "air" }` is present, the call passes semantic
//! analysis cleanly.
//!
//! This pins the phase that declines, not the message text: the assertion is on
//! the diagnostic code and issue name.

use crate::analyze::analyze_package;
use crate::library::*;
use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::Config;
use std::fs;
use std::path::Path;

const LIB_MANIFEST: &str = r#"
[package]
name = "libgt"
version = "1.0.0"
edition = "balbus"

[library]
provider = "libgt"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["clif"]

[reader]
locale = "en"
"#;

const NN_SOURCE: &str = r"
@ public
fn scale_layer(tensor<f32, [2, 2]> x, tensor<f32, [2, 2]> w) → tensor<f32, [2, 2]> {
    return x ⊙ w
}
";

const AIR_NN_SOURCE: &str = r#"
@ public
@ radix { lane = "air" }
fn scale_layer(tensor<f32, [2, 2]> x, tensor<f32, [2, 2]> w) → tensor<f32, [2, 2]> {
    return x ⊙ w
}
"#;

const MAIN_SOURCE: &str = r#"+++
locale = "en"
+++
import from "libgt:nn" nn

@ radix { lane = "air" }
fn probe(tensor<f32, [2, 2]> x, tensor<f32, [2, 2]> w) → f32 {
    let _ y ← nn.scale_layer(x, w)
    return (y ⊙ y).mean()
}

main {
    let list<f32> x_data ← [1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [2, 2]> x ← x_data ↦ tensor<f32, [2, 2]>
    let tensor<f32, [2, 2]> w ← x_data ↦ tensor<f32, [2, 2]>
    print probe(x, w)
}
"#;

/// The namespace-import spelling of a name that is a *module* inside the
/// package, not an exported function: `scale_layer` is bound leniently as an
/// untyped namespace, so no import-surface diagnostic is produced and the
/// first named failure is the call-site refusal that the namespace binding is
/// not callable.
const LEAF_SOURCE: &str = r#"+++
locale = "en"
+++
import from "libgt:nn" scale_layer

@ radix { lane = "air" }
fn probe(tensor<f32, [2, 2]> x, tensor<f32, [2, 2]> t) → f32 {
    let _ y ← scale_layer(x)
    let _ r ← y - t
    return (r ⊙ r).mean()
}

main {
    let list<f32> x_data ← [1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [2, 2]> x ← x_data ↦ tensor<f32, [2, 2]>
    let tensor<f32, [2, 2]> t ← x_data ↦ tensor<f32, [2, 2]>
    print probe(x, t)
}
"#;

/// Write the one-module library plus a consuming package; return the package
/// entry path.
fn write_fixture_with(dir: &Path, lib_source: &str, source: &str) -> std::path::PathBuf {
    let lib_root = dir.join("libhome").join("libgt");
    let lib_src = lib_root.join("src");
    fs::create_dir_all(&lib_src).expect("create libgt src");
    fs::write(lib_root.join("faber.toml"), LIB_MANIFEST).expect("write libgt manifest");
    fs::write(lib_src.join("nn.fab"), lib_source).expect("write nn.fab");
    let app = dir.join("app");
    fs::create_dir_all(&app).expect("create app");
    let entry = app.join("main.fab");
    fs::write(&entry, source).expect("write main.fab");
    entry
}

fn diagnostic_ids(dir: &Path) -> Vec<Option<DiagnosticId>> {
    diagnostic_ids_with_lib(dir, NN_SOURCE, MAIN_SOURCE, None)
}

fn diagnostic_ids_for(dir: &Path, source: &str) -> Vec<Option<DiagnosticId>> {
    diagnostic_ids_with_lib(dir, NN_SOURCE, source, None)
}

fn diagnostic_ids_with_lib(
    dir: &Path,
    lib_source: &str,
    source: &str,
    target: Option<radix_module::codegen::Target>,
) -> Vec<Option<DiagnosticId>> {
    let entry = write_fixture_with(dir, lib_source, source);
    let mut config = Config::default().with_library_home(dir.join("libhome"));
    if let Some(target) = target {
        config = config.with_target(target);
    }
    let seams = crate::test_support::test_analysis_seams();
    let diagnostics = match analyze_package(&config, &entry, &seams) {
        Ok(package) => package.diagnostics.clone(),
        Err(diagnostics) => diagnostics,
    };
    diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .map(|diag| diag.diagnostic_id)
        .collect()
}

#[test]
fn air_import_boundary_module_qualified_call_declines_non_air_call() {
    let dir = crate::test_support::test_temp_dir("gt02-module-qualified");
    let ids = diagnostic_ids(&dir);
    assert!(
        ids.contains(&Some(DiagnosticId::NotAirCall)),
        "a module-qualified call to a non-AIR imported layer in the air lane \
         must decline as NotAirCall: {ids:?}"
    );
}

#[test]
fn air_import_boundary_module_qualified_air_call_succeeds() {
    let dir = crate::test_support::test_temp_dir("gt02-module-qualified-air");
    let ids = diagnostic_ids_with_lib(
        &dir,
        AIR_NN_SOURCE,
        MAIN_SOURCE,
        Some(radix_module::codegen::Target::MirClif),
    );
    assert!(
        ids.is_empty(),
        "an exported @ radix {{ lane = \"air\" }} library layer must be admitted \
         in the caller AIR lane without errors: {ids:?}"
    );
}

#[test]
fn air_import_boundary_leaf_binding_declines_at_the_call_site() {
    let dir = crate::test_support::test_temp_dir("gt02-leaf-binding");
    let ids = diagnostic_ids_for(&dir, LEAF_SOURCE);
    assert!(
        ids.contains(&Some(DiagnosticId::NamespaceNotCallable)),
        "a namespace-imported name that is not an exported function must decline \
         at the call site as NamespaceNotCallable: {ids:?}"
    );
    assert!(
        !ids.iter().any(|id| matches!(
            id,
            Some(
                DiagnosticId::SelectiveImportMissingMember
                    | DiagnosticId::ParseSelectiveImportMissingMember
            )
        )),
        "the lenient namespace path must not emit an import-surface diagnostic: {ids:?}"
    );
}
