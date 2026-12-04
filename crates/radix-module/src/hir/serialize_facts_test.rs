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
