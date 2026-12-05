//! The KIR document route's own library-home override, proven apart from dispatch.
//!
//! Dispatch installs the same `--library-home` value in the process-wide ambient
//! setting, so process-level runs cannot tell the route's config override from that
//! ambient fallback. These cases call the route's config builder directly with the
//! ambient setting pointing somewhere else: provider imports resolve only when the
//! override reaches the package config.

#![cfg(all(feature = "run", feature = "device", feature = "device-runtime"))]

use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use radix::module::codegen::{OutputMode, Target};
use radix::services::{DiagnosticMode, EmitCommand};

use super::emit;

static AMBIENT_LOCK: Mutex<()> = Mutex::new(());

/// Hold the process-wide library setting for one case and clear it afterwards.
struct AmbientHomeReset {
    _guard: MutexGuard<'static, ()>,
}

impl AmbientHomeReset {
    fn set(path: &Path) -> Self {
        let guard = AMBIENT_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        radix::program::set_configured_library_home(Some(path.to_path_buf()));
        radix::program::set_norma_fallback_library_home(None);
        Self { _guard: guard }
    }
}

impl Drop for AmbientHomeReset {
    fn drop(&mut self) {
        radix::program::set_configured_library_home(None);
        radix::program::set_norma_fallback_library_home(None);
    }
}

#[test]
fn kir_config_override_resolves_providers_instead_of_the_ambient_home() {
    let work = tempfile::tempdir().expect("temporary workspace");
    // The ambient home has no `gradus` checkout, so a config that silently fell
    // back to it cannot resolve the consumer's import.
    let ambient = work.path().join("ambient");
    std::fs::create_dir_all(&ambient).expect("ambient home");
    let home = work.path().join("vendor");
    write_provider(&home);
    let consumer = work.path().join("consumer");
    write_consumer(&consumer);
    let entry = consumer.join("src/main.fab");
    let _ambient = AmbientHomeReset::set(&ambient);

    let command = emit_command(&entry);
    let config = emit::kir_emit_config(&command, Some(&home));
    assert_eq!(
        config.library_home.as_deref(),
        Some(faber_cli::package::absolutize_path(&home).as_path()),
        "the KIR config must carry the override, not leave the ambient home to decide"
    );
    let documents =
        faber_cli::package::device_kernels::emit_documents(&config, &entry, "cranelift")
            .expect("the override home must resolve the provider import");
    assert!(
        documents
            .strip_prefix("+++ toml\n\n+++ sexp kir\n")
            .is_some_and(|section| !section.is_empty()),
        "the emitted document must carry the lowered programs"
    );

    // Control: without the override the ambient home is the only source, and it
    // has no provider checkout, so the same consumer must refuse. The success
    // above therefore came from the config override.
    let config = emit::kir_emit_config(&command, None);
    assert!(
        config.library_home.is_none(),
        "no override must leave the config slot unset"
    );
    assert!(
        faber_cli::package::device_kernels::emit_documents(&config, &entry, "cranelift").is_err(),
        "an unset config slot must fall back to the provider-less ambient home"
    );
}

fn emit_command(entry: &Path) -> EmitCommand {
    EmitCommand {
        input: vec![entry.display().to_string()],
        package: false,
        target: Target::MirStepper,
        reflection: false,
        output: None,
        diagnostic_mode: DiagnosticMode::Normal,
        diagnostics_locale_pack: None,
        locale: None,
        diagnostics_locale: None,
        output_mode: OutputMode::Application,
        module_name: None,
    }
}

fn write(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create parent");
    }
    std::fs::write(path, contents).expect("write file");
}

/// A provider checkout named by the `gradus` specifier under `home`.
fn write_provider(home: &Path) {
    write(
        &home.join("gradus/faber.toml"),
        "[package]\nname = \"gradus\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"gradus\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    );
    write(
        &home.join("gradus/src/gradient.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn marker() \u{2192} int {\n    return 1\n}\n",
    );
}

/// A package importing the provider, with one device kernel so the route emits
/// a non-empty document.
fn write_consumer(root: &Path) {
    write(
        &root.join("faber.toml"),
        "[package]\nname = \"consumer\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    );
    write(
        &root.join("src/main.fab"),
        concat!(
            "+++\nlocale = \"en\"\n+++\n\n",
            "import from \"gradus:gradient\" let gradient\n\n",
            "@ public\n",
            "kernel fill<size N>(mut tensor<i32, [N]> out) \u{2192} void {\n",
            "    for from out at [i] thread lane let old {\n",
            "        out[[i]] \u{2190} (13 * i + 7) % 1000 \u{21a6} i32\n",
            "    }\n",
            "}\n\n",
            "main {\n",
            "    let size N \u{2190} 4\n",
            "    mut tensor<i32, [size N]> out \u{2190} ti32[size N] {}\n",
            "    fill(mut out)\n",
            "    print out[[0]]\n",
            "}\n",
        ),
    );
}
