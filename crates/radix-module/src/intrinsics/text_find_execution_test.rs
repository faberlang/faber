//! Exercise the checked-source to MIR interpreter path using the shared corpus cases.

use crate::driver::{Config, Session};
use crate::mir::{MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;
use radix_mir_values::BufferHost;

#[test]
fn text_find_interpreter_executes_corpus_cases() {
    for (name, source) in [
        (
            "english",
            include_str!("../../../../corpus/behavior/text-find/english/main.fab"),
        ),
        ("latin", include_str!("../../../../corpus/behavior/text-find/latin/main.fab")),
    ] {
        let source = source
            .split_once("\n+++ text stdout")
            .expect("corpus stdout section")
            .0;
        let session = Session::new(Config::default());
        let analysis = analyze_prepared_program_name(&session, name, source)
            .unwrap_or_else(|errors| panic!("{name} analysis: {errors:?}"));
        let lowered = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
            .unwrap_or_else(|errors| panic!("{name} lowering: {errors:?}"));
        let mut host = BufferHost::default();
        let outcome = radix_mir_interpreter::run_entry_with_stats(&lowered.validated, &mut host)
            .unwrap_or_else(|errors| panic!("{name} startup: {errors:?}"));
        assert!(outcome.result.is_ok(), "{name}: {:?}", outcome.result);
        assert_eq!(
            host.stdout_lines,
            ["0", "1", "3", "2", "-1", "4", "-1", "-1", "-1", "0", "2"],
            "{name}"
        );
    }
}
