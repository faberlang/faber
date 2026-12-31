use crate::Resolver;
use crate::test_support::analyze_source_for_target_la;
use radix_hir::{HirExpressionKind, HirItemKind};
use radix_target::Target;

#[test]
fn literal_and_forwarded_sizes_survive_nominal_reconstruction() {
    let source = "implendum Forma { fixum magnitudo D }\ngenus Fixed implet Forma { fixum magnitudo D = 3 }\ngenus Box<magnitudo N> implet Forma { fixum magnitudo D = N }";
    let fixture = analyze_source_for_target_la(source, Target::HirFhir);
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().unwrap();
    let mut restored = Resolver::new();
    restored
        .restore_artifact_sizes(hir, &fixture.presentation, &fixture.types)
        .unwrap();
    let mut checked = 0;
    for item in &hir.items {
        if let HirItemKind::Struct(def) = &item.kind {
            let original = fixture.resolver.assoc_size_supplies(item.def_id).unwrap();
            assert_eq!(original.len(), 1);
            assert_eq!(restored.assoc_size_supplies(item.def_id), Some(original));
            assert_eq!(
                restored
                    .generic_param_descriptors(item.def_id)
                    .unwrap()
                    .len(),
                def.type_params.len()
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 2);
}

#[test]
fn no_witness_from_an_unmarked_constant_or_unrelated_reference() {
    let fixture =
        analyze_source_for_target_la("genus Fixed { fixum magnitudo D = 3 }", Target::HirFhir);
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let mut hir = fixture.hir.clone().unwrap();
    let mut unmarked = fixture.presentation.clone();
    unmarked.decls.marks.clear();
    let mut restored = Resolver::new();
    restored
        .restore_artifact_sizes(&hir, &unmarked, &fixture.types)
        .unwrap();
    assert!(restored.has_no_assoc_size_supplies());
    let owner = hir
        .items
        .iter_mut()
        .find(|i| matches!(i.kind, HirItemKind::Struct(_)))
        .unwrap();
    let HirItemKind::Struct(def) = &mut owner.kind else {
        unreachable!()
    };
    let field = &mut def.fields[0];
    field.init.as_mut().unwrap().kind = HirExpressionKind::Path(owner.def_id);
    let bad = field.def_id;
    assert_eq!(
        restored.restore_artifact_sizes(&hir, &fixture.presentation, &fixture.types),
        Err(bad)
    );
}
