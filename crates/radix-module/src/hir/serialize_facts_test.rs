use super::function_fact_table_to_wire;
use crate::semantic::{CaptureFact, CaptureMode, FunctionFact, FunctionFactTable};
use radix_types::{DefId, SemanticParamMode};

#[test]
fn function_fact_wire_orders_map_and_set_rows() {
    let mut table = FunctionFactTable::default();
    let mut fact = FunctionFact::default();
    for id in [DefId(90), DefId(10), DefId(50)] {
        fact.call_edges.insert(id);
        fact.param_modes.insert(id, SemanticParamMode::Ref);
        fact.captures
            .push(CaptureFact { def_id: id, mode: CaptureMode::Read });
        table.by_def.insert(id, FunctionFact::default());
    }
    table.entry = Some(fact.clone());
    table.by_def.insert(DefId(50), fact);
    let wire = function_fact_table_to_wire(&table);
    let ids = [DefId(10), DefId(50), DefId(90)];
    assert_eq!(wire.entries.iter().map(|(id, _)| *id).collect::<Vec<_>>(), ids);
    for row in [&wire.entries[1].1, wire.entry.as_ref().unwrap()] {
        assert_eq!(row.call_edges, ids);
        assert_eq!(
            row.param_modes
                .iter()
                .map(|(id, _)| *id)
                .collect::<Vec<_>>(),
            ids
        );
        assert_eq!(row.captures.iter().map(|c| c.def_id).collect::<Vec<_>>(), ids);
    }
}

#[test]
fn tensor_edge_requirement_catalog_has_canonical_wire_order() {
    use super::tensor_edge_policies_wire;
    use radix_hir::{TensorEdgePolicyRequirement, TensorEdgePolicyTable};
    use radix_types::TypeId;

    let rows = [
        TensorEdgePolicyRequirement { policy_type: TypeId(8), element_type: TypeId(1), rank: 0 },
        TensorEdgePolicyRequirement { policy_type: TypeId(2), element_type: TypeId(4), rank: 2 },
        TensorEdgePolicyRequirement { policy_type: TypeId(2), element_type: TypeId(4), rank: 0 },
        TensorEdgePolicyRequirement { policy_type: TypeId(2), element_type: TypeId(1), rank: 3 },
    ];
    let mut first = TensorEdgePolicyTable::default();
    first.function_requirements.insert(DefId(30), rows.to_vec());
    first.function_requirements.insert(DefId(10), Vec::new());
    let mut second = TensorEdgePolicyTable::default();
    second.function_requirements.insert(DefId(10), Vec::new());
    second
        .function_requirements
        .insert(DefId(30), rows.into_iter().rev().collect());

    let wire = tensor_edge_policies_wire(&first);
    assert_eq!(wire, tensor_edge_policies_wire(&second));
    assert_eq!(wire.function_requirements[0].function, DefId(10));
    assert!(wire.function_requirements[0].requirements.is_empty());
    let sorted = &wire.function_requirements[1].requirements;
    assert_eq!(
        sorted
            .iter()
            .map(|r| (r.policy_type.0, r.element_type.0, r.rank))
            .collect::<Vec<_>>(),
        vec![(2, 1, 3), (2, 4, 0), (2, 4, 2), (8, 1, 0)]
    );
}
