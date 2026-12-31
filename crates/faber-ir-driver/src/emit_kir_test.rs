//! The KIR document route's own library-home override, proven apart from dispatch.
//!
//! Dispatch installs the same `--library-home` value in the process-wide ambient
//! setting, so process-level runs cannot tell the route's config override from that
//! ambient fallback. These cases call the route's config builder directly with the
//! ambient setting pointing somewhere else: provider imports resolve only when the
//! override reaches the package config.

#![cfg(all(feature = "run", feature = "kir"))]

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
    for profile in ["metal", "cranelift"] {
        let documents = faber_cli::package::kir_document::emit_documents(&config, &entry, profile)
            .unwrap_or_else(|diagnostics| panic!("{profile}: {diagnostics:?}"));
        let body = documents
            .strip_prefix("+++ toml\n\n+++ sexp kir\n")
            .and_then(|body| body.strip_suffix('\n'))
            .expect("the emitted document must have an IR-only header and a final newline");
        let programs =
            radix_kir::program_codec::decode_programs(body).expect("decode KIR collection");
        let expected = radix_kir::Target::builtin(&radix_kir::target::TargetId::new(profile))
            .expect("a built-in profile");
        assert!(programs.iter().all(|(_, target)| target == &expected));
        assert!(
            programs
                .iter()
                .any(|(program, _)| !program.stages.is_empty())
        );
        assert_eq!(
            radix_kir::program_codec::encode_programs(&programs).unwrap(),
            body
        );
        let bundled =
            super::emitter_plugin::bundle(&[(super::emitter_plugin::Tier::Kir, documents.clone())])
                .expect("the plugin bundler must accept the builtin document");
        assert_eq!(
            bundled.split_once("+++ sexp kir\n").map(|(_, body)| body),
            documents.split_once("+++ sexp kir\n").map(|(_, body)| body),
            "plugin preparation must preserve the canonical program collection"
        );
    }

    // Control: without the override the ambient home is the only source, and it
    // has no provider checkout, so the same consumer must refuse. The success
    // above therefore came from the config override.
    let config = emit::kir_emit_config(&command, None);
    assert!(
        config.library_home.is_none(),
        "no override must leave the config slot unset"
    );
    assert!(
        faber_cli::package::kir_document::emit_documents(&config, &entry, "cranelift").is_err(),
        "an unset config slot must fall back to the provider-less ambient home"
    );
}

#[test]
fn kir_documents_refuse_an_unknown_target_profile() {
    let diagnostics = faber_cli::package::kir_document::emit_documents(
        &radix::module::Config::default(),
        Path::new("unused.fab"),
        "no-such-profile",
    )
    .expect_err("an unknown profile must be refused before reading the source");
    let [diagnostic] = diagnostics.as_slice() else {
        panic!("one refusal: {diagnostics:?}");
    };
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(radix::module::diagnostics::DiagnosticId::DeviceUnsupported)
    );
}

#[test]
fn kir_emit_renders_descriptive_message_for_unsupported_capability_and_abi() {
    let work = tempfile::tempdir().expect("temporary workspace");

    let f64_entry = work.path().join("f64_case.fab");
    write(
        &f64_entry,
        concat!(
            "+++\nlocale = \"en\"\n+++\n\n",
            "@ public\n",
            "kernel k_f64(tensor<f64, [2]> a, mut tensor<f64, [2]> o) \u{2192} void {\n",
            "    for from a at [i] thread lane let x {\n",
            "        o[[i]] \u{2190} x\n",
            "    }\n",
            "}\n",
        ),
    );
    let command = emit_command(&f64_entry);
    let (config, pack) = emit::kir_emit_config_and_pack(&command, None);
    let pack = pack.expect("kir emit must resolve a diagnostic locale pack");

    for profile in ["metal", "wgsl"] {
        let diagnostics =
            faber_cli::package::kir_document::emit_documents(&config, &f64_entry, profile)
                .expect_err("f64 kernel must be refused on float64-less target");
        let [diagnostic] = diagnostics.as_slice() else {
            panic!("{profile}: expected one E0478 diagnostic, got {diagnostics:?}");
        };
        assert_eq!(
            diagnostic.diagnostic_id,
            Some(radix::module::diagnostics::DiagnosticId::DeviceUnsupported)
        );
        assert_eq!(diagnostic.effective_code(), Some("E0478"));
        assert_eq!(
            faber_cli::exit_status::status_for_diagnostics(&diagnostics),
            faber_cli::exit_status::DATA_ERROR,
            "{profile}: KIR capability refusal must exit 65, not generic 1"
        );
        let expanded =
            radix::module::diagnostics::render_expanded_diagnostics_with_pack(&diagnostics, &pack)
                .expect("expanded render");
        assert!(
            expanded.contains("\nmessage: "),
            "{profile}: missing message line:\n{expanded}"
        );
        assert!(
            expanded.contains("k_f64") && expanded.to_ascii_lowercase().contains("float64"),
            "{profile}: message must name kernel and offending capability:\n{expanded}"
        );
        let normal = radix::module::diagnostics::render_plain_with_pack(diagnostic, &pack)
            .expect("plain render");
        assert!(
            normal.contains("k_f64") && normal.to_ascii_lowercase().contains("float64"),
            "{profile}: normal render must name kernel and offending capability:\n{normal}"
        );
    }

    let i128_entry = work.path().join("i128_case.fab");
    write(
        &i128_entry,
        concat!(
            "+++\nlocale = \"en\"\n+++\n\n",
            "@ public\n",
            "kernel k_i128(tensor<i128, [2]> a, mut tensor<i128, [2]> o) \u{2192} void {\n",
            "    for from a at [i] thread lane let x {\n",
            "        o[[i]] \u{2190} x\n",
            "    }\n",
            "}\n",
        ),
    );
    let command = emit_command(&i128_entry);
    let (config, pack) = emit::kir_emit_config_and_pack(&command, None);
    let pack = pack.expect("kir emit must resolve a diagnostic locale pack");
    let diagnostics =
        faber_cli::package::kir_document::emit_documents(&config, &i128_entry, "cranelift")
            .expect_err("i128 tensor kernel must be refused by ABI synthesis");
    let [diagnostic] = diagnostics.as_slice() else {
        panic!("expected one E1747 diagnostic, got {diagnostics:?}");
    };
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(radix::module::diagnostics::DiagnosticId::DeviceDescriptorInvalid)
    );
    assert_eq!(diagnostic.effective_code(), Some("E1747"));
    assert_eq!(
        faber_cli::exit_status::status_for_diagnostics(&diagnostics),
        faber_cli::exit_status::DATA_ERROR,
        "KIR ABI descriptor refusal must exit 65, not generic 1"
    );
    let expanded =
        radix::module::diagnostics::render_expanded_diagnostics_with_pack(&diagnostics, &pack)
            .expect("expanded render");
    assert!(
        expanded.contains("\nmessage: "),
        "E1747 missing message line:\n{expanded}"
    );
    assert!(
        expanded.contains("kernel `k_i128`") && expanded.contains("i128"),
        "E1747 message must name source kernel and offending type:\n{expanded}"
    );
    assert!(
        !expanded.contains("kernel 0"),
        "E1747 must not leak numeric kernel id:\n{expanded}"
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
