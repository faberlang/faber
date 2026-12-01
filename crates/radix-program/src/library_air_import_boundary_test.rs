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

use super::*;
use crate::analyze::analyze_package;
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
targets = ["fmir"]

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

fn diagnostic_pairs(dir: &Path) -> Vec<(Option<String>, Option<String>)> {
    diagnostic_pairs_with_lib(dir, NN_SOURCE, MAIN_SOURCE, None)
}

fn diagnostic_pairs_for(dir: &Path, source: &str) -> Vec<(Option<String>, Option<String>)> {
    diagnostic_pairs_with_lib(dir, NN_SOURCE, source, None)
}

fn diagnostic_pairs_with_lib(
    dir: &Path,
    lib_source: &str,
    source: &str,
    target: Option<radix_module::codegen::Target>,
) -> Vec<(Option<String>, Option<String>)> {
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
        .map(|diag| {
            (
                diag.code.map(str::to_owned),
                diag.issue().map(str::to_owned),
            )
        })
        .collect()
}

#[test]
fn air_import_boundary_module_qualified_call_declines_non_air_call() {
    let dir = crate::test_support::test_temp_dir("gt02-module-qualified");
    let pairs = diagnostic_pairs(&dir);
    assert!(
        pairs
            .iter()
            .any(|(code, issue)| code.as_deref() == Some("SEM059")
                && issue.as_deref() == Some("non_air_call")),
        "a module-qualified call to a non-AIR imported layer in the air lane \
         must decline as SEM059.non_air_call: {pairs:?}"
    );
}

#[test]
fn air_import_boundary_module_qualified_air_call_succeeds() {
    let dir = crate::test_support::test_temp_dir("gt02-module-qualified-air");
    let pairs = diagnostic_pairs_with_lib(
        &dir,
        AIR_NN_SOURCE,
        MAIN_SOURCE,
        Some(radix_module::codegen::Target::MirClif),
    );
    assert!(
        pairs.is_empty(),
        "an exported @ radix {{ lane = \"air\" }} library layer must be admitted \
         in the caller AIR lane without errors: {pairs:?}"
    );
}

#[test]
fn air_import_boundary_leaf_binding_declines_at_the_call_site() {
    let dir = crate::test_support::test_temp_dir("gt02-leaf-binding");
    let pairs = diagnostic_pairs_for(&dir, LEAF_SOURCE);
    assert!(
        pairs
            .iter()
            .any(|(code, issue)| code.as_deref() == Some("SEM012")
                && issue.as_deref() == Some("namespace_not_callable")),
        "a namespace-imported name that is not an exported function must decline \
         at the call site as SEM012.namespace_not_callable: {pairs:?}"
    );
    assert!(
        !pairs
            .iter()
            .any(|(_, issue)| issue.as_deref() == Some("selective_import_missing_member")),
        "the lenient namespace path must not emit an import-surface diagnostic: {pairs:?}"
    );
}
