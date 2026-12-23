//! The two `⇇` reference cases reach the Rust emitter's input. `--target rust` is served by
//! the external `faber-emit-rust` plugin: the corpus Rust lane runs `faber emit -t rust <case>`,
//! which prepares the case file's canonical `+++ sexp hir` document beside the norma library
//! and hands it to the plugin. This drives both tracked case files through that preparation.

use radix_module::codegen::Target;
use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::Config;
use radix_module::driver::LocalePackLoader;
use radix_module::locale::LocalePack;
use radix_module::services::emit_portable_hir_document_with_host_float_widen;
use std::fs;
use std::path::PathBuf;

/// A tracked corpus case file and its path, read whole (its `+++ toml`, LaTeX, `+++ faber`
/// and stdout sections), as the corpus Rust lane hands it to `faber emit -t rust`.
fn corpus_case(case: &str) -> (PathBuf, String) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/operator/sink-into")
        .join(case);
    let source = fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path:?}: {error}"));
    (path, source)
}

/// The first corpus sweep at `a88e327b97` refused both cases with `I0010` (deprecated
/// `@ radix`); the repaired exempla must carry every `⇇` into the HIR tier the Rust plugin
/// consumes, with no retained refusal.
#[test]
fn sink_into_reference_cases_emit_the_rust_plugin_hir_document() {
    let library_home = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native");
    let english =
        LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path("en"))
            .expect("workspace `en` locale pack");
    let config = Config::default()
        .with_target(Target::HirFhir)
        .with_resolved_locale_pack(english)
        .with_locale_pack_loader(LocalePackLoader::new(|locale_id| {
            LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path(locale_id))
                .map_err(|error| error.to_string())
        }))
        .with_library_home(library_home);
    for (case, sink_into_writes) in [
        ("sink-into.fab", 3usize),
        ("stateless-constant-sink.fab", 2),
    ] {
        let (path, source) = corpus_case(case);
        let output = emit_portable_hir_document_with_host_float_widen(
            &config.clone().without_locale_root(),
            &path.display().to_string(),
            &source,
            false,
        )
        .unwrap_or_else(|diagnostics| {
            panic!("{case} must emit its HIR document, got {diagnostics:?}")
        });
        let deprecated: Vec<_> = output
            .diagnostics
            .iter()
            .filter(|diag| diag.diagnostic_id == Some(DiagnosticId::RadixAnnotationDeprecated))
            .collect();
        assert!(
            deprecated.is_empty(),
            "{case}: no deprecated `@ radix` advisory may remain, got {deprecated:?}"
        );
        assert!(
            !output.diagnostics.iter().any(Diagnostic::is_error),
            "{case}: no error diagnostic may remain, got {:?}",
            output.diagnostics
        );
        let nodes = output
            .text
            .lines()
            .filter(|line| line.trim() == "sink-into")
            .count();
        assert_eq!(
            nodes, sink_into_writes,
            "{case}: every `sink ⇇ item` statement reaches the plugin's HIR document"
        );
    }
}
