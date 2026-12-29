//! Focused tests for the shared-write ledger.
use super::{Coordinate, WrittenAccesses};

#[test]
fn differing_uncertified_writes_conflict_but_duplicates_do_not() {
    let mut writes = WrittenAccesses::default();
    let first = vec![Coordinate::constant(0)];
    let second = vec![Coordinate::constant(1)];
    assert!(!writes.record(first.clone(), None, None));
    assert!(!writes.record(first.clone(), None, None));
    assert!(writes.record(second.clone(), None, None));
    assert_eq!(writes.coordinates, vec![first, second]);
}

#[test]
fn intrinsic_argument_reads_keep_neighbor_check() {
    use crate::test_support::analyze_source_la;
    use radix_diagnostics::DiagnosticId;

    let program = |index: &str| {
        format!(
            "incipit {{\n    varia tensor<signatus, [4]> grid ← vacua\n    itera ex grid apud [i] filum lane sit value {{\n        grid.ponde([i], grid.accipe([{index}]) ⊥ value)\n    }}\n}}"
        )
    };
    let own = analyze_source_la(&program("i"));
    assert!(own.success(), "{:?}", own.diagnostics);
    let neighbor = analyze_source_la(&program("i + 1"));
    assert!(
        neighbor.diagnostics.iter().any(|error| {
            error.diagnostic_id == Some(DiagnosticId::LaneIndependenceUnproven)
                && error
                    .args
                    .iter()
                    .any(|arg| arg.name == "reason" && arg.value == "written_storage_neighbor_read")
        }),
        "{:?}",
        neighbor.diagnostics
    );
}

#[test]
fn word_bit_methods_in_thread_loops_keep_receiver_read_checks() {
    use crate::test_support::analyze_source_la;
    use radix_diagnostics::DiagnosticId;

    let program = |word: &str, index: &str| {
        format!(
            "incipit {{\n    varia tensor<{word}, [4]> grid ← vacua\n    itera ex grid apud [i] filum lane sit value {{\n        grid[i] ← grid[{index}].ones()\n    }}\n}}"
        )
    };
    for word in ["u32", "b32"] {
        let own = analyze_source_la(&program(word, "i"));
        assert!(own.success(), "{word}: {:?}", own.diagnostics);
        let neighbor = analyze_source_la(&program(word, "i + 1"));
        assert!(
            neighbor.diagnostics.iter().any(|error| {
                error.diagnostic_id == Some(DiagnosticId::LaneIndependenceUnproven)
                    && error.args.iter().any(|arg| {
                        arg.name == "reason" && arg.value == "written_storage_neighbor_read"
                    })
            }),
            "{word}: {:?}",
            neighbor.diagnostics
        );
    }
}

#[test]
fn helper_root_substitution_keeps_unknown_and_view_order() {
    use super::{Facts, Root, Storage, Transform, substitute_roots};
    use handroll::FxHashMap;
    use radix_hir::DefId;

    let param = Root::Def(DefId(1));
    let local = Root::Def(DefId(2));
    let caller = Root::Def(DefId(3));
    let argument = Facts {
        storage: vec![Storage {
            root: caller,
            transforms: vec![Transform::Transpose],
        }],
        unknown: true,
    };
    let input = Facts {
        storage: vec![
            Storage {
                root: param,
                transforms: vec![Transform::Slice(2, 3)],
            },
            Storage {
                root: local,
                transforms: vec![],
            },
        ],
        unknown: false,
    };
    let roots = FxHashMap::from_iter([(param, argument)]);
    let result = substitute_roots(input, &roots);
    assert!(result.unknown);
    assert_eq!(
        result.storage,
        vec![
            Storage {
                root: caller,
                transforms: vec![Transform::Transpose, Transform::Slice(2, 3)]
            },
            Storage {
                root: local,
                transforms: vec![]
            },
        ]
    );
}

#[test]
fn space_lane_positions_prove_permuted_shapes_and_reject_collisions() {
    use crate::PassConfig;
    use crate::locale::{LocalePack, workspace_locale_pack_path};
    use crate::test_support::analyze_source_with_config;
    use radix_diagnostics::DiagnosticId;
    use radix_target::Target;

    let analyze = |index: &str| {
        let source = format!(
            r#"space Pixels {{
    axis u32 row ∈ [2, 4]
    axis u32 col ∈ [1, 3, 4]
}}
@ public
kernel pixels(mut tensor<u32, [3, 2]> out) → void {{
    for from Pixels at [i, j] thread lane let [row, col] {{
        out[[{index}]] ← row
    }}
}}
"#
        );
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack =
            Some(LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap());
        analyze_source_with_config(&source, config)
    };
    let independent = analyze("j, i");
    assert!(independent.success(), "{:?}", independent.diagnostics);
    let collision = analyze("j, 0");
    assert!(
        collision
            .diagnostics
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::LaneIndependenceUnproven)),
        "{:?}",
        collision.diagnostics
    );
}

#[test]
fn authored_bare_unsigned_inside_space_lane_still_requires_width() {
    use crate::PassConfig;
    use crate::locale::{LocalePack, workspace_locale_pack_path};
    use crate::test_support::analyze_source_with_config;
    use radix_diagnostics::DiagnosticId;
    use radix_target::Target;

    let source = r#"space Points {
    axis size edge ∈ [2, 4]
}
@ public
kernel pixels(mut tensor<u32, [2]> out) → void {
    for from Points at [i] thread lane let [edge] {
        let unsigned unrelated ← 1
        out[[i]] ← edge
    }
}
"#;
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack =
        Some(LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap());
    let fixture = analyze_source_with_config(source, config);
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::KernelNumericWidthRequired)),
        "{:?}",
        fixture.diagnostics
    );
}
