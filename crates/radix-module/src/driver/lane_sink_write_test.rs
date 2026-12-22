//! Lane independence of host writes once `norma:console` is linked.
//!
//! A deprecated print lowers to a sink write (`console.out ⇇ …`) when the
//! console interface is available, which is the shape the product's single-file
//! route always has. The lane-body proof must refuse it as it refuses the
//! console-less form.

use super::analyze_source;
use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticId};
use crate::driver::{AnalyzeRequest, Config, LocalePackLoader, Session};

const REJECT_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/reference/reject/");

/// Analyze `source` as the product's single-file route does: prepare the
/// ordinary module contract (which links the implicit console), then analyze.
fn analyze_with_linked_console(name: &str, source: &str) -> Result<crate::driver::AnalyzedModule, Vec<Diagnostic>> {
    let mut config = Config::default().with_target(Target::MirClif);
    config.locale_root = None;
    config.locale_pack = None;
    let config = config.with_locale_pack_loader(LocalePackLoader::new(|id| {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../locale")
            .join(id)
            .join("pack.toml");
        crate::locale::LocalePack::from_toml_path(path).map_err(|error| error.to_string())
    }));
    let session = Session::new(config);
    let prepared = crate::program::prepare_program_module(std::path::Path::new(name), source, &session)
        .map_err(|diagnostic| vec![*diagnostic])?;
    analyze_source(
        &prepared.session,
        name,
        source,
        AnalyzeRequest { cli_program: None, contract: prepared.contract },
    )
}

/// The E0884 refusals of `diagnostics`, each with its `reason` argument.
fn lane_refusals(diagnostics: &[Diagnostic]) -> Vec<&str> {
    diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::LaneIndependenceUnproven))
        .map(|diagnostic| {
            diagnostic
                .args
                .iter()
                .find(|arg| arg.name == "reason")
                .map_or("", |arg| arg.value.as_str())
        })
        .collect()
}

#[test]
fn deprecated_print_in_filum_lane_is_refused_with_the_console_linked() {
    for case in [
        "itera-filum-print-reject/filum-print-reject.fab",
        "itera-filum-unproved-call-effect-reject/filum-unproved-call-effect-reject.fab",
    ] {
        let path = format!("{REJECT_ROOT}{case}");
        let source = std::fs::read_to_string(&path).expect("corpus case exists");
        let Err(diagnostics) = analyze_with_linked_console(&path, &source) else {
            panic!("{case}: compiled although the lane writes to the host console");
        };
        let reasons = lane_refusals(&diagnostics);
        assert_eq!(reasons, ["unproved_call_effect"], "{case}: diagnostics {diagnostics:?}");
    }
}

#[test]
fn host_writes_outside_the_filum_lane_stay_admitted_with_the_console_linked() {
    let source = concat!(
        "+++ toml\nlocale = \"la\"\n\n+++ faber\n\n",
        "functio log_value(signatus x) → vacuum { nota x }\n",
        "incipit {\n",
        "    varia tensor<signatus, [4]> grid ← vacua\n",
        "    itera ex grid apud [i] filum lane sit value { grid[i] ← value }\n",
        "    nota 1\n",
        "    itera ex grid apud [j] sit value { nota value }\n",
        "    log_value(2)\n",
        "}\n"
    );
    let unit = analyze_with_linked_console("filum-host-writes.fab", source)
        .expect("writes outside the lane are not lane effects");
    assert!(lane_refusals(&unit.diagnostics).is_empty(), "{:?}", unit.diagnostics);
}
