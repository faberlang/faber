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
