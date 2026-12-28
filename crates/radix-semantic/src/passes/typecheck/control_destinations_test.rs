use crate::test_support;
use radix_hir::{ControlBoundary, ControlDestinations, ControlOperations, ControlTargetId};

#[test]
fn typed_loop_destinations() {
    let cases = [
        (
            "functio f(tensor<f32, []> a) → vacuum { itera ex a sit x { tacet } }",
            vec![vec![0]],
            None,
        ),
        (
            "@ publica
functio f(tensor<f32, [2, 3]> a) → vacuum { itera ex a sit x { tacet } }",
            vec![vec![0, 0]],
            Some(radix_diagnostics::DiagnosticId::ForLoopApudArityMismatch),
        ),
        (
            "@ publica
functio f(matrix<f32, [2, 3]> a) → vacuum { itera ex a sit x { tacet } }",
            vec![vec![0, 0]],
            Some(radix_diagnostics::DiagnosticId::ForLoopApudArityMismatch),
        ),
        (
            "functio f(tensor<f32, [2]> a) → vacuum { itera ex a apud [i] sit x { tacet } }",
            vec![vec![1]],
            None,
        ),
        (
            "functio f(tensor<f32, [2, 3]> a) → vacuum { itera ex a apud [i, j] sit x { tacet } }",
            vec![vec![1, 1]],
            None,
        ),
        (
            "functio f(matrix<f32, [2, 3]> a) → vacuum { itera ex a apud [i, j] sit x { tacet } }",
            vec![vec![1, 1]],
            None,
        ),
        (
            "functio f(tabula<iuncta<textus, signatus>, signatus> m) → vacuum { itera ex m apud [a, b] sit v { tacet } }",
            vec![vec![2]],
            None,
        ),
        (
            "functio f(tabulae<iuncta<textus, signatus>, signatus> m) → vacuum { itera ex m apud [a, b] sit v { tacet } }",
            vec![vec![2]],
            None,
        ),
        (
            "functio f(ratio<aetas: signatus> r) → vacuum { itera ex r apud [k] sit v { tacet } }",
            vec![vec![1]],
            None,
        ),
        (
            "functio f() → vacuum { itera ex [1, 2] cum [3, 4] apud [i] sit a cum b { tacet } }",
            vec![vec![1]],
            None,
        ),
        (
            "functio f() → vacuum { itera ab 0‥2, ab 0‥3 apud [i, j] sit a, b { tacet } }",
            vec![vec![1], vec![1]],
            None,
        ),
        (
            "functio f() → vacuum { itera ab 5‥10 apud [i] sit x { tacet } }",
            vec![vec![1]],
            None,
        ),
        (
            "functio f() → vacuum { itera ab 2…10 per 3 apud [i] sit x { tacet } }",
            vec![vec![1]],
            None,
        ),
        (
            "functio f() → vacuum { itera retro 0…6 per 2 apud [i] sit x { tacet } }",
            vec![vec![1]],
            None,
        ),
        (
            "functio f(lista<signatus> xs) → vacuum { itera de xs apud [i] sit k { tacet } }",
            vec![vec![1]],
            None,
        ),
        (
            "functio f(tensor<f32, [2, 3]> a) → vacuum { itera de a apud [i, j] sit idx { tacet } }",
            vec![vec![1, 1]],
            None,
        ),
        (
            "functio f(tabula<textus, signatus> m) → vacuum { itera de m apud [k] sit key { tacet } }",
            vec![vec![1]],
            None,
        ),
        (
            "functio f(copia<signatus> s) → vacuum { itera ex s apud [i] sit x { tacet } }",
            vec![vec![1]],
            None,
        ),
        (
            "functio f(queue<signatus> q) → vacuum { itera ex q apud [i] sit x { tacet } }",
            vec![vec![1]],
            None,
        ),
        (
            "functio f(stack<signatus> st) → vacuum { itera ex st apud [i] sit x { tacet } }",
            vec![vec![1]],
            None,
        ),
        (
            "functio f(textus s) → vacuum { itera ex s apud [i] sit ch { tacet } }",
            vec![vec![1]],
            None,
        ),
    ];
    for (source, expected, diagnostic) in cases {
        let result = test_support::analyze_source_la(source);
        if let Some(diagnostic) = diagnostic {
            assert_eq!(
                result
                    .diagnostics
                    .iter()
                    .map(|d| d.diagnostic_id)
                    .collect::<Vec<_>>(),
                vec![Some(diagnostic)],
                "{source}: {:?}",
                result.diagnostics
            );
        } else {
            assert!(result.is_ok(), "{source}: {:?}", result.diagnostics);
        }
        let entries = &result.presentation.loops.control_destinations;
        struct Coordinates(Vec<(radix_hir::HirId, Vec<radix_hir::DefId>)>);
        impl radix_hir::visit::HirVisitor for Coordinates {
            fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
                let ids = match &expr.kind {
                    radix_hir::HirExpressionKind::For { coordinates, .. }
                    | radix_hir::HirExpressionKind::ForLockstep { coordinates, .. } => {
                        Some(coordinates.iter().map(|(id, _)| *id).collect())
                    }
                    radix_hir::HirExpressionKind::ForFields { name_binding, .. } => {
                        Some(vec![*name_binding])
                    }
                    _ => None,
                };
                if let Some(ids) = ids {
                    self.0.push((expr.id, ids));
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }
        let mut coordinates = Coordinates(Vec::new());
        radix_hir::visit::HirVisitor::visit_program(&mut coordinates, result.hir.as_ref().unwrap());
        let actual: Vec<Vec<usize>> = entries
            .iter()
            .map(|(owner, destinations)| {
                let ControlDestinations::Targetable(groups) = destinations else {
                    panic!("{source}")
                };
                let ids: Vec<_> = groups
                    .iter()
                    .flat_map(|group| group.coordinates.iter().copied())
                    .collect();
                let mut expected_ids = coordinates
                    .0
                    .iter()
                    .find(|(id, _)| id == owner)
                    .unwrap()
                    .1
                    .clone();
                if let Some(witness) = result
                    .presentation
                    .loops
                    .range_coordinates
                    .iter()
                    .find(|w| w.expr == *owner)
                {
                    expected_ids.push(witness.local);
                }
                assert_eq!(ids, expected_ids);
                for (level, group) in groups.iter().enumerate() {
                    assert_eq!(group.target_id, ControlTargetId::Sequential(*owner, level));
                    assert_eq!(group.operations, ControlOperations::BreakAndContinue);
                    assert_eq!(group.boundary, ControlBoundary::Sequential);
                }
                groups.iter().map(|group| group.coordinates.len()).collect()
            })
            .collect();
        assert_eq!(actual, expected, "{source}");
    }
    let source = "@ nucleum
@ publica
functio f(varia tensor<i32, [2, 3]> out) → vacuum { itera ab 0‥2, ab 0‥3 apud [i, j] filum lane sit r, c { out[[i, j]] ← r * 10 + c } }";
    let result = test_support::analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let entries = &result.presentation.loops.control_destinations;
    assert_eq!(entries.len(), 2);
    let ControlDestinations::Targetable(first) = &entries[0].1 else {
        panic!()
    };
    let ControlDestinations::Targetable(second) = &entries[1].1 else {
        panic!()
    };
    assert_eq!(first, second);
    assert_eq!(first[0].coordinates.len(), 2);
    let witnesses = &result.presentation.loops.range_coordinates;
    assert_eq!(witnesses.len(), 2);
    let expected: Vec<_> = entries
        .iter()
        .map(|(owner, _)| witnesses.iter().find(|w| w.expr == *owner).unwrap().local)
        .collect();
    assert_eq!(first[0].coordinates, expected);
    assert!(matches!(first[0].target_id, ControlTargetId::Lane(_)));
    assert_eq!(first[0].operations, ControlOperations::ContinueOnly);
    let source = "@ nucleum\n@ publica\nfunctio f(tensor<i32, [2, 3]> grid, varia tensor<i32, [2, 3, 4]> out) → vacuum { itera ex grid, ab 0‥4 apud [r, c, k] filum lane sit cell, j { out[[r, c, k]] ← cell + j } }";
    let result = test_support::analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let entries = &result.presentation.loops.control_destinations;
    assert_eq!(entries.len(), 2);
    let ControlDestinations::Targetable(first) = &entries[0].1 else {
        panic!()
    };
    let ControlDestinations::Targetable(second) = &entries[1].1 else {
        panic!()
    };
    assert_eq!(first, second);
    assert_eq!(first[0].coordinates.len(), 3);
    assert_eq!(
        first[0].coordinates[2],
        result.presentation.loops.range_coordinates[0].local
    );

    // Each field-walk step checks a fresh clone of the same lane head.
    let source = "@ nucleum\n@ publica\nfunctio f(ratio<a: signatus, b: signatus> r) → vacuum { itera ex r apud [k] sit v { itera ab 0‥2 apud [i] filum lane sit x { tacet } } }";
    let result = test_support::analyze_source_la(source);
    assert_eq!(
        result
            .diagnostics
            .iter()
            .map(|d| d.diagnostic_id)
            .collect::<Vec<_>>(),
        vec![Some(radix_diagnostics::DiagnosticId::KernelIntNotAllowed)],
        "{:?}",
        result.diagnostics
    );
    let lanes: Vec<_> = result
        .presentation
        .loops
        .control_destinations
        .iter()
        .filter_map(|(_, fact)| {
            let ControlDestinations::Targetable(groups) = fact else {
                return None;
            };
            groups
                .iter()
                .find(|g| matches!(g.target_id, ControlTargetId::Lane(_)))
                .map(|g| g.target_id)
        })
        .collect();
    assert_eq!(lanes.len(), 2, "{:?}", result.diagnostics);
    assert_ne!(lanes[0], lanes[1]);

    let result = test_support::analyze_source_la("functio f() → vacuum { fac { rumpe } }");
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    assert!(result.presentation.loops.control_destinations.iter().any(
        |(owner, fact)| match fact {
            ControlDestinations::Targetable(groups) => groups.iter().any(|group| group.target_id
                == ControlTargetId::Breakable(*owner)
                && group.operations == ControlOperations::BreakOnly),
            _ => false,
        }
    ));
    for source in [
        "@ nucleum\nfunctio f(tensor<f32, [33]> xs) → f32 { redde reducta via summa ex xs apud [i] filum lane sit s { redde s } }",
        "@ nucleum\nfunctio f(tensor<f32, [4]> xs, tensor<u8, [4]> keys) → tensor<f32, [4]> { redde scan via summa ex xs apud [i] pro keys[i] filum lane sit value { redde value } }",
    ] {
        let result = test_support::analyze_source_la(source);
        assert!(result.is_ok(), "{:?}", result.diagnostics);
        assert!(
            result
                .presentation
                .loops
                .control_destinations
                .iter()
                .any(|(_, fact)| *fact == ControlDestinations::NonTargetable)
        );
    }
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let result = test_support::analyze_source_with_config(
        "kernel work(tensor<f32, [2, 4]> src, mut tensor<f32, [2, 4]> dst) → void { for from src at [i] thread group { for from src at [j] thread lane { dst[[i, j]] ← src[[i, j]] } } }",
        config,
    );
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    assert!(
        result
            .presentation
            .loops
            .control_destinations
            .iter()
            .any(|(_, fact)| *fact == ControlDestinations::NonTargetable)
    );
}

#[test]
fn zero_origin_range_keeps_destination_after_materialization() {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let result = test_support::analyze_source_with_config(
        "fn f(signed h) → void { for exclusive h at [i] let x { } }",
        config,
    );
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let witness = result.presentation.loops.range_coordinates[0];
    let (owner, destinations) = &result.presentation.loops.control_destinations[0];
    assert_eq!(*owner, witness.expr);
    let ControlDestinations::Targetable(groups) = destinations else {
        panic!()
    };
    assert_eq!(groups[0].target_id, ControlTargetId::Sequential(*owner, 0));
    assert_eq!(groups[0].coordinates, vec![witness.local]);
    let body = result
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(f) => f.body.as_ref(),
            _ => None,
        })
        .unwrap();
    let loop_expr = body
        .statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            radix_hir::HirStatementKind::Expr(expr) => Some(expr),
            _ => None,
        })
        .unwrap();
    let radix_hir::HirExpressionKind::For { coordinates, .. } = &loop_expr.kind else {
        panic!()
    };
    assert!(coordinates.is_empty());
}

#[test]
fn cloned_field_walk_comma_heads_keep_distinct_lane_tuples() {
    let source = "@ nucleum\nfunctio f(ratio<a: i32, b: i32> r) → vacuum { itera ex r apud [k] sit v { itera ab 0‥2, ab 0‥3 apud [i, j] filum lane sit x, y { tacet } } }";
    let result = test_support::analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let lanes: Vec<_> = result
        .presentation
        .loops
        .control_destinations
        .iter()
        .filter_map(|(_, fact)| {
            let ControlDestinations::Targetable(groups) = fact else {
                return None;
            };
            groups
                .iter()
                .find(|group| matches!(group.target_id, ControlTargetId::Lane(_)))
        })
        .collect();
    assert_eq!(lanes.len(), 4);
    assert_eq!(lanes[0], lanes[1]);
    assert_eq!(lanes[2], lanes[3]);
    assert_ne!(lanes[0].target_id, lanes[2].target_id);
    assert_eq!(lanes[0].coordinates.len(), 2);
    assert_eq!(lanes[2].coordinates.len(), 2);
    assert_ne!(lanes[0].coordinates, lanes[2].coordinates);
}

#[test]
fn unnamed_ranked_walk_has_one_destination_per_axis() {
    for (source, rank) in [
        (
            "functio f(tensor<f32, [2]> a) → vacuum { itera ex a sit x { tacet } }",
            1,
        ),
        (
            "functio f(tensor<f32, [2, 3]> a) → vacuum { itera ex a sit x { tacet } }",
            2,
        ),
        (
            "functio f(matrix<f32, [2, 3]> a) → vacuum { itera ex a sit x { tacet } }",
            2,
        ),
        (
            "functio f(tensor<f32, [2, 3, 4]> a) → vacuum { itera ex a sit x { tacet } }",
            3,
        ),
    ] {
        let result = test_support::analyze_source_la(source);
        let entries = &result.presentation.loops.control_destinations;
        assert_eq!(entries.len(), 1, "{source}");
        let (owner, destinations) = &entries[0];
        let ControlDestinations::Targetable(groups) = destinations else {
            panic!("{source}")
        };
        assert_eq!(groups.len(), rank, "{source}");
        for (level, group) in groups.iter().enumerate() {
            assert_eq!(group.target_id, ControlTargetId::Sequential(*owner, level));
            assert!(group.coordinates.is_empty());
            assert_eq!(group.operations, ControlOperations::BreakAndContinue);
            assert_eq!(group.boundary, ControlBoundary::Sequential);
        }
    }
}
