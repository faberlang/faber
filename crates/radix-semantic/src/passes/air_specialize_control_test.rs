use super::*;
use radix_hir::{ControlBoundary, ControlDestinations, ControlTargetId};

#[test]
fn specialized_control_destinations_are_instance_local() {
    let source = r#"
@ radix lane "air"
functio generic_sum<magnitudo N>(tensor<f32, [N]> x, tensor<f32, [2, 3]> grid) → f32 {
    itera ex x apud [i] sit value { tacet }
    itera ex grid apud [r, c] sit cell { tacet }
    fac { rumpe }
    redde 0.0
}
incipit {
    sit tensor<f32, [8]> x8 ← vacua
    sit tensor<f32, [64]> x64 ← vacua
    sit tensor<f32, [2, 3]> grid ← vacua
    sit f32 a ← generic_sum(x8, grid)
    sit f32 b ← generic_sum(x8, grid)
    sit f32 c ← generic_sum(x64, grid)
}
"#;
    let mut fixture = crate::test_support::analyze_source_la(source);
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let mut hir = fixture.result.hir.take().unwrap();
    let mut loops = fixture.result.presentation.loops.clone();
    let original = loops.control_destinations.clone();
    assert_eq!(original.len(), 3);
    assert!(original.iter().any(
        |(_, fact)| matches!(fact, ControlDestinations::Targetable(groups) if groups.len() == 2)
    ));
    let mut lanes = fixture.result.radix_lanes.clone();
    let mut types = fixture.result.types;
    let report = specialize(&mut hir, &mut lanes, &mut types, &mut fixture.interner);
    assert_eq!(report.cloned_expr_ids.len(), 2);
    report.transfer_control_destinations(&mut loops);
    assert_eq!(&loops.control_destinations[..original.len()], original);
    assert_eq!(loops.control_destinations.len(), 9);
    let once = loops.control_destinations.clone();
    report.transfer_control_destinations(&mut loops);
    assert_eq!(loops.control_destinations, once);
    struct ExprIds(FxHashSet<HirId>);
    impl HirVisitor for ExprIds {
        fn visit_expr(&mut self, expr: &HirExpression) {
            self.0.insert(expr.id);
            walk_expr(self, expr);
        }
    }
    let mut owners = FxHashSet::default();
    for (pairs, (_, instance)) in report.cloned_expr_ids.iter().zip(&report.instance_defs) {
        let item = hir
            .items
            .iter()
            .find(|item| item.def_id == *instance)
            .unwrap();
        let mut live = ExprIds(FxHashSet::default());
        live.visit_item(item);
        assert!(pairs.iter().all(|(_, fresh)| live.0.contains(fresh)));
    }
    for pairs in &report.cloned_expr_ids {
        let map: FxHashMap<_, _> = pairs.iter().copied().collect();
        for (owner, fact) in &original {
            let fresh = map[owner];
            assert_ne!(*owner, fresh);
            assert!(owners.insert(fresh));
            let cloned = loops
                .control_destinations
                .iter()
                .find(|(id, _)| *id == fresh)
                .unwrap();
            let ControlDestinations::Targetable(expected) = fact else {
                panic!()
            };
            let ControlDestinations::Targetable(actual) = &cloned.1 else {
                panic!()
            };
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(expected) {
                assert_eq!(a.coordinates, b.coordinates);
                assert_eq!(a.operations, b.operations);
                assert_eq!(a.boundary, b.boundary);
                match b.target_id {
                    ControlTargetId::Sequential(_, level) => {
                        assert_eq!(a.target_id, ControlTargetId::Sequential(fresh, level))
                    }
                    ControlTargetId::Breakable(_) => {
                        assert_eq!(a.target_id, ControlTargetId::Breakable(fresh))
                    }
                    _ => panic!(),
                }
            }
        }
    }
}

#[test]
fn specialized_control_destinations_preserve_lane_groups() {
    let source = r#"
@ nucleum
functio work<magnitudo N>(tensor<f32, [N]> src) → vacuum {
    itera ab 0‥2, ab 0‥3 apud [i, j] filum lane sit x, y { tacet }
    itera ab 0‥2 apud [k] filum group sit z { tacet }
}
"#;
    let mut fixture = crate::test_support::analyze_source_la(source);
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let mut hir = fixture.result.hir.take().unwrap();
    let mut loops = fixture.result.presentation.loops.clone();
    let original = loops.control_destinations.clone();
    let mut lanes = fixture.result.radix_lanes.clone();
    let mut types = fixture.result.types;
    let item = hir
        .items
        .iter()
        .find(|item| matches!(&item.kind, HirItemKind::Function(_)))
        .unwrap();
    let HirItemKind::Function(function) = &item.kind else {
        panic!()
    };
    let name = function.type_params[0].name;
    let template = item.def_id;
    let requests = [8, 64].map(|n| AirSpecializationRequest {
        template,
        bindings: vec![ResolvedGenericBinding {
            name,
            source: radix_types::GenericBindingSource::Explicit,
            witness: GenericWitness::Size(types.intern_index(IndexExpr::Literal(n))),
        }],
    });
    let report = specialize_requested_with_selector(
        &mut hir,
        &mut lanes,
        &mut types,
        &mut fixture.interner,
        &requests,
        SpecializationSelector::SizeOnly,
        false,
    );
    assert_eq!(report.cloned_expr_ids.len(), 2);
    report.transfer_control_destinations(&mut loops);
    let mut lane_owners = Vec::new();
    for pairs in &report.cloned_expr_ids {
        let map: FxHashMap<_, _> = pairs.iter().copied().collect();
        let mut lane = Vec::new();
        for (owner, fact) in &original {
            let cloned = &loops
                .control_destinations
                .iter()
                .find(|(id, _)| *id == map[owner])
                .unwrap()
                .1;
            match fact {
                ControlDestinations::NonTargetable => {
                    assert_eq!(*cloned, ControlDestinations::NonTargetable)
                }
                ControlDestinations::Targetable(groups) => {
                    let ControlTargetId::Lane(template_owner) = groups[0].target_id else {
                        panic!()
                    };
                    let ControlDestinations::Targetable(actual) = cloned else {
                        panic!()
                    };
                    let fresh = map[&template_owner];
                    assert_eq!(actual[0].target_id, ControlTargetId::Lane(fresh));
                    assert_eq!(actual[0].boundary, ControlBoundary::Lane(fresh));
                    assert_eq!(actual[0].coordinates, groups[0].coordinates);
                    assert_eq!(actual[0].operations, groups[0].operations);
                    lane.push(fresh);
                }
            }
        }
        assert_eq!(lane.len(), 2);
        assert_eq!(lane[0], lane[1]);
        lane_owners.push(lane[0]);
        assert!(
            pairs
                .iter()
                .any(|(old, fresh)| !original.iter().any(|(id, _)| id == old)
                    && !loops.control_destinations.iter().any(|(id, _)| id == fresh))
        );
    }
    assert_ne!(lane_owners[0], lane_owners[1]);
    let reused = specialize_requested_with_selector(
        &mut hir,
        &mut lanes,
        &mut types,
        &mut fixture.interner,
        &requests,
        SpecializationSelector::SizeOnly,
        false,
    );
    assert!(reused.cloned_expr_ids.is_empty());
    let before_reuse = loops.control_destinations.clone();
    reused.transfer_control_destinations(&mut loops);
    assert_eq!(loops.control_destinations, before_reuse);
    let removed = remove_unused_numeric_templates_in_module(
        &mut hir,
        &lanes,
        SpecializationSelector::SizeOnly,
    );
    assert!(original.iter().all(|(id, _)| removed.contains(id)));
    let mut pruning = report.clone();
    pruning.removed_expr_ids = removed;
    pruning.transfer_control_destinations(&mut loops);
    assert_eq!(loops.control_destinations.len(), original.len() * 2);
    assert!(
        original
            .iter()
            .any(|(_, fact)| *fact == ControlDestinations::NonTargetable)
    );
}
