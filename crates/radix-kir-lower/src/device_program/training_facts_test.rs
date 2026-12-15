use super::{RecordSelection, TrainingPlanFacts, admit_training};
use radix_diagnostics::{Diagnostic, DiagnosticId, parse_arg_value};
use radix_types::DefId;

fn facts(step_function: u32) -> TrainingPlanFacts {
    TrainingPlanFacts {
        trainable: Vec::new(),
        gradients: Vec::new(),
        sources: Vec::new(),
        range: None,
        traces: Vec::new(),
        record_selections: vec![RecordSelection {
            companion: DefId(step_function),
            param: DefId(0),
            slot: 0,
        }],
    }
}

fn id(diagnostic: &Diagnostic) -> Option<DiagnosticId> {
    diagnostic.diagnostic_id
}

#[test]
fn mixed_record_and_tensor_identities_are_refused_by_name() {
    let diagnostics =
        admit_training(Ok(Some(facts(1))), Ok(Some(facts(2)))).expect_err("mixed entry");
    assert_eq!(diagnostics.len(), 1);
    assert_eq!(
        id(&diagnostics[0]),
        Some(DiagnosticId::DeviceDescriptorInvalid)
    );
    assert_eq!(
        parse_arg_value(&diagnostics[0].args, "issue"),
        Some("mixed_record_tensor_training".to_string())
    );
}

#[test]
fn single_route_facts_and_route_refusals_pass_through() {
    let record = admit_training(Ok(Some(facts(1))), Ok(None))
        .expect("record alone")
        .unwrap();
    assert_eq!(record.record_selections[0].companion, DefId(1));

    let tensor = admit_training(Ok(None), Ok(Some(facts(2))))
        .expect("tensor alone")
        .unwrap();
    assert_eq!(tensor.record_selections[0].companion, DefId(2));

    assert!(
        admit_training(Ok(None), Ok(None))
            .expect("no identity")
            .is_none()
    );

    let selection = RecordSelection {
        companion: DefId(1),
        param: DefId(2),
        slot: 0,
    };
    let diagnostics = admit_training(Err(selection.diagnostic()), Ok(Some(facts(2))))
        .expect_err("record refusal");
    assert_eq!(
        id(&diagnostics[0]),
        Some(DiagnosticId::TrainingRecordGradientSlotNotYet)
    );
    assert_eq!(
        parse_arg_value(&diagnostics[0].args, "companion"),
        Some("1".to_string())
    );

    let tensor_refusal = Diagnostic::from_id_bridged_with_message(
        DiagnosticId::DeviceDescriptorInvalid,
        "device program training identity: reused tuple call destination",
    );
    let diagnostics =
        admit_training(Ok(Some(facts(1))), Err(vec![tensor_refusal])).expect_err("tensor refusal");
    assert_eq!(diagnostics.len(), 1);
    assert_eq!(
        id(&diagnostics[0]),
        Some(DiagnosticId::DeviceDescriptorInvalid)
    );
    assert_eq!(parse_arg_value(&diagnostics[0].args, "issue"), None);
}
