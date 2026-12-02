//! The removed `@ nucleum lane` binding (gpu-reset rule 12 point 5).
//!
//! Every spelling of the old surface must fail with the migration diagnostic,
//! never parse as its former meaning.

use crate::test_support::analyze_source_la;
use radix_diagnostics::DiagnosticId;

fn diagnostic_ids(source: &str) -> Vec<DiagnosticId> {
    analyze_source_la(source)
        .diagnostics
        .iter()
        .filter_map(|diagnostic| diagnostic.diagnostic_id)
        .collect()
}

fn removed_name(source: &str) -> Option<String> {
    analyze_source_la(source)
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::KernelLaneRemoved))
        .and_then(|diagnostic| {
            diagnostic
                .args
                .iter()
                .find(|arg| arg.name == "name")
                .map(|arg| arg.value.clone())
        })
}

#[test]
fn sugar_lane_binding_is_removed() {
    let source = "@ nucleum lane \"id\"\nfunctio k() → vacuum { redde }\n";
    assert!(diagnostic_ids(source).contains(&DiagnosticId::KernelLaneRemoved));
    assert_eq!(removed_name(source).as_deref(), Some("id"));
}

#[test]
fn fragment_sugar_is_refused_before_lane_binding() {
    let source = "@ nucleum fragment lane \"pos\"\nfunctio k() → vacuum { redde }\n";
    assert!(diagnostic_ids(source).contains(&DiagnosticId::KernelFragmentModeRetired));
    assert_eq!(removed_name(source), None);
}

#[test]
fn braced_lane_binding_is_removed() {
    let source = "@ nucleum { lane = \"id\" }\nfunctio k() → vacuum { redde }\n";
    assert_eq!(removed_name(source).as_deref(), Some("id"));
}

#[test]
fn braced_fragment_is_refused_before_lane_binding() {
    let source = "@ nucleum { fragment = verum, lane = \"pos\" }\nfunctio k() → vacuum { redde }\n";
    assert!(diagnostic_ids(source).contains(&DiagnosticId::KernelFragmentModeRetired));
    assert_eq!(removed_name(source), None);
}

#[test]
fn a_kernel_without_a_lane_binding_parses() {
    assert!(
        !diagnostic_ids("@ nucleum\nfunctio k() → vacuum { redde }\n")
            .contains(&DiagnosticId::KernelLaneRemoved)
    );
}

#[test]
fn graphics_stage_names_require_annotation_contracts() {
    let ids = diagnostic_ids("@ vertex\n@ fragment\nfunctio both() → vacuum { redde }\n");
    assert_eq!(
        ids.iter()
            .filter(|&&id| id == DiagnosticId::AnnotatioUnknownContract)
            .count(),
        2,
        "both graphics annotation names must fail closed: {ids:?}"
    );
}
