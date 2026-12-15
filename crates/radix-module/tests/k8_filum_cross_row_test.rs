#![cfg(feature = "private-tests")]
//! Driver-path regression for the corpus lane ownership refusal.

use radix_module::Target;
use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

#[test]
fn k8_filum_cross_row_driver_diagnostic() {
    let fixture = include_str!("../../../corpus/behavior/k8-filum-independence/cross-row-shift-read-rejected/main.fab");
    let source = fixture.split_once("+++ faber\n").unwrap().1;
    assert!(source.contains("itera ante 3"));
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale(),
    );
    for source in [source.to_owned(), source.replace("itera ante 3", "itera ab 0 ‥ 3")] {
        let errors = match analyze_source(&session, "cross-row.fab", &source, AnalyzeRequest::default()) {
            Ok(_) => panic!("cross-row read accepted"),
            Err(errors) => errors,
        };
        let errors: Vec<_> = errors.iter().filter(|d| d.is_error()).collect();
        assert!(!errors.is_empty());
        assert!(
            errors
                .iter()
                .all(|d| d.diagnostic_id == Some(DiagnosticId::LaneIndependenceUnproven)),
            "{errors:?}"
        );
        assert!(
            errors.iter().any(|d| d
                .args
                .iter()
                .any(|a| a.name == "reason" && a.value.clone() == "written_storage_neighbor_read")),
            "{errors:?}"
        );
    }
}
