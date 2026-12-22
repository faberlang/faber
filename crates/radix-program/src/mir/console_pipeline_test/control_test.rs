use super::*;
#[test]
fn diverging_unbounded_loop_without_return_lowers() {
    let case = include_str!(
        "../../../../../corpus/behavior/return-path/accepts-diverging-loop-without-rumpe/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    super::range_lockstep_pipeline_test::with_lowered_case_allow_empty(source, "la", |validated| {
        assert!(
            validated
                .program()
                .functions
                .iter()
                .flat_map(|f| &f.blocks)
                .any(|block| {
                    matches!(
                        block.terminator.kind,
                        MirTerminatorKind::Branch {
                            condition: MirOperand::Constant(MirConstant::Bool(true)),
                            ..
                        }
                    )
                }),
            "the back edge retains the statically impossible exit"
        );
    });
}

#[test]
fn unbounded_loop_with_binder_continue_and_guard_lowers() {
    let source = r#"
functio forever() → signatus {
    itera ∞ sit i {
        nota i
        perge
    }
}
functio guarded() → signatus {
    itera ∞ donec verum { nota "running" }
    redde 3
}
"#;
    super::range_lockstep_pipeline_test::with_lowered_case_allow_empty(source, "la", |_| {});
}

#[test]
fn comma_implied_ranges_capture_calls_once_before_admission() {
    for (case, guarded, dependent, lockstep) in [
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/mir-implied-ranges.fab"
            ),
            false,
            false,
            0,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            false,
            false,
            0,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            true,
            false,
            0,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            false,
            true,
            0,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            false,
            false,
            1,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            false,
            false,
            2,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            false,
            false,
            3,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            false,
            false,
            4,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            false,
            false,
            5,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            false,
            false,
            6,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            false,
            false,
            7,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            false,
            false,
            8,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            false,
            false,
            10,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/mixed-product-entry-once.fab"
            ),
            false,
            false,
            11,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            true,
            false,
            12,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/mixed-product-step-trap.fab"
            ),
            false,
            false,
            13,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/collection-product-step-trap.fab"
            ),
            false,
            false,
            14,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            false,
            false,
            16,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/mixed-product-entry-once.fab"
            ),
            false,
            false,
            17,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            false,
            false,
            18,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/mixed-product-entry-once.fab"
            ),
            false,
            false,
            19,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/mixed-product-entry-once.fab"
            ),
            false,
            false,
            20,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/mixed-product-entry-once.fab"
            ),
            false,
            false,
            21,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            false,
            false,
            22,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            false,
            false,
            23,
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/mixed-inner-product-step-trap.fab"
            ),
            false,
            false,
            24,
        ),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout\n")
            .unwrap()
            .0;
        // Exercise an empty outer axis as well as the nonempty corpus example.
        let source = source.replace("for exclusive 2, inclusive", "for exclusive 0, inclusive");
        let source = if guarded {
            source.replace("let i, j {", "let i, j if i ≺ 1 {")
        } else {
            source
        };
        let source = if dependent {
            source.replace(
                "inclusive bound() step stride() let i, j",
                "inclusive bound() step stride(), exclusive i let i, j, k",
            )
        } else {
            source
        };
        let source = match lockstep {
            1 => source.replace(
                "inclusive bound() step stride() let i, j",
                "inclusive bound() step stride() with inclusive -3 step 1 let i, j with k",
            ),
            2 => source.replace(
                "inclusive bound() step stride() let i, j",
                "inclusive bound() with inclusive bound() step stride() let i, j with k",
            ),
            3 => source.replace(
                "for exclusive 0, inclusive bound() step stride() let i, j",
                "for exclusive 0 with exclusive 0, inclusive bound() step stride() let i with k, j",
            ),
            4 => source.replace(
                "for exclusive 0, inclusive bound() step stride() let i, j",
                "for exclusive bound() with exclusive bound(), inclusive bound() step stride() let i with k, j",
            ),
            5 => source.replace(
                "for exclusive 0, inclusive bound() step stride() let i, j",
                "for exclusive 2 with exclusive 2, inclusive bound() step stride() let i with k, j",
            ),
            6 => source.replace(
                "for exclusive 0, inclusive bound() step stride() let i, j",
                "for exclusive 0 with exclusive 0, inclusive bound() step stride() with inclusive 0 let i with k, j with l",
            ),
            7 => source.replace(
                "for exclusive 0, inclusive bound() step stride() let i, j",
                "for exclusive 0, inclusive 0 with inclusive 0, inclusive bound() step stride() let i, k with l, j",
            ),
            8 => source.replace(
                "for exclusive 0, inclusive bound() step stride() let i, j",
                "let list<signed> xs ← []\n    for from xs with 0 ‥ 0, inclusive bound() step stride() let i with k, j",
            ),
            10 => source.replace(
                "for exclusive 0, inclusive bound() step stride() let i, j",
                "let list<signed> xs ← []\n    for from xs with xs, inclusive bound() step stride() let i with k, j",
            ),
            12 => source.replace(
                "for exclusive 0, inclusive bound() step stride() let i, j if i ≺ 1",
                "let list<signed> xs ← []\n    for from xs with 0 ‥ 0, inclusive bound() step stride() let i with k, j if i ≺ 1",
            ),
            16 => source.replace(
                "for exclusive 0, inclusive bound() step stride() let i, j",
                "let list<signed> xs ← []\n    for from xs, inclusive bound() step stride() let i, j",
            ),
            17 => source.replace(
                "for from values() with 0 ‥ 2, inclusive bound() step stride() let x with i, j",
                "for from values(), inclusive bound() step stride() let x, j",
            ).replace(r#"console.out ⇇ "§ § §\n"( x, i, j)"#, r#"console.out ⇇ "§ §\n"( x, j)"#),
            18 => source.replace(
                "for exclusive 0, inclusive bound() step stride() let i, j",
                "let list<signed> xs ← []\n    for exclusive 0, inclusive bound() step stride() with xs let i, j with k",
            ),
            19 => source.replace(
                "for from values() with 0 ‥ 2, inclusive bound() step stride() let x with i, j",
                "for exclusive 0, from values() with inclusive bound() step stride() let i, x with j",
            ),
            20 => source.replace(
                "for from values() with 0 ‥ 2, inclusive bound() step stride() let x with i, j",
                "for exclusive 0, from values(), inclusive bound() step stride() let i, x, j",
            ),
            21 => source.replace(
                "for from values() with 0 ‥ 2, inclusive bound() step stride() let x with i, j",
                "for exclusive 2, exclusive 0, from values(), inclusive bound() step stride() let a, i, x, j",
            ),
            22 => source.replace(
                "for exclusive 0, inclusive bound() step stride() let i, j",
                "let list<signed> xs ← []\n    for exclusive 0, from xs with xs, inclusive bound() step stride() let i, x with y, j",
            ),
            23 => source.replace(
                "for exclusive 0, inclusive bound() step stride() let i, j",
                "let list<signed> xs ← []\n    for exclusive 0, from xs with inclusive bound() step stride() let i, x with j",
            ),
            _ => source,
        };
        super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(
            &source,
            "en",
            false,
            true,
            |validated, _interner| {
                let program = validated.program();
                let target = source
                    .find(if lockstep == 3 || lockstep == 6 {
                        "for exclusive 0 with exclusive 0"
                    } else if lockstep == 4 {
                        "for exclusive bound() with exclusive bound()"
                    } else if lockstep == 5 {
                        "for exclusive 2 with exclusive 2"
                    } else if lockstep == 8 || lockstep == 12 || lockstep == 13 {
                        "for from xs with 0 ‥ 0"
                    } else if lockstep == 10 || lockstep == 14 {
                        "for from xs with xs"
                    } else if lockstep == 11 {
                        "for from values() with 0 ‥ 2"
                    } else if lockstep == 16 {
                        "for from xs, inclusive"
                    } else if lockstep == 17 {
                        "for from values(), inclusive"
                    } else if lockstep == 19 || lockstep == 20 || lockstep == 24 {
                        "for exclusive 0, from values()"
                    } else if lockstep == 21 {
                        "for exclusive 2, exclusive 0, from values()"
                    } else if lockstep == 22 {
                        "for exclusive 0, from xs with xs"
                    } else if lockstep == 23 {
                        "for exclusive 0, from xs with inclusive"
                    } else {
                        "for exclusive 0, inclusive"
                    })
                    .unwrap();
                let end = source[target..].find('{').unwrap() + target;
                let main = program
                    .functions
                    .iter()
                    .find(|f| {
                        f.blocks.iter().flat_map(|b| &b.statements).any(|s| {
                            s.span.start as usize >= target
                                && (s.span.start as usize) < end
                                && matches!(s.kind, MirStatementKind::Call { .. })
                        })
                    })
                    .expect("entry calls extent functions");
                // Other single ranges in the larger fixture also call these functions; select
                // the pair by their adjacent source spans instead of counting the whole entry.
                let pair: Vec<_> = main
                    .blocks
                    .iter()
                    .flat_map(|b| {
                        b.statements.iter().filter_map(move |s| {
                            (s.span.start as usize >= target
                                && (s.span.start as usize) < end
                                && matches!(s.kind, MirStatementKind::Call { .. }))
                            .then_some(b.id)
                        })
                    })
                    .collect();
                assert_eq!(
                    pair.len(),
                    if lockstep == 2
                        || lockstep == 11
                        || lockstep == 17
                        || lockstep == 19
                        || lockstep == 20
                        || lockstep == 21
                        || lockstep == 24
                    {
                        3
                    } else if lockstep == 4 {
                        4
                    } else {
                        2
                    },
                    "extent calls in head"
                );
                if lockstep == 11
                    || lockstep == 17
                    || lockstep == 19
                    || lockstep == 20
                    || lockstep == 21
                    || lockstep == 24
                {
                    let mut calls: Vec<_> = main
                        .blocks
                        .iter()
                        .flat_map(|block| {
                            block.statements.iter().enumerate().filter_map(
                                move |(index, statement)| {
                                    let pos = statement.span.start as usize;
                                    (pos >= target
                                        && pos < end
                                        && matches!(statement.kind, MirStatementKind::Call { .. }))
                                    .then_some((pos, block.id, index))
                                },
                            )
                        })
                        .collect();
                    calls.sort_by_key(|call| call.0);
                    for window in calls.windows(2) {
                        let (_, before, before_index) = window[0];
                        let (_, after, after_index) = window[1];
                        if before == after {
                            assert!(
                                before_index < after_index,
                                "head calls preserve source order"
                            );
                        } else {
                            let mut pending = vec![radix_mir::MirBlockId(0)];
                            let mut seen = std::collections::HashSet::new();
                            while let Some(next) = pending.pop() {
                                if next == before || !seen.insert(next) {
                                    continue;
                                }
                                assert_ne!(
                                    next, after,
                                    "earlier head call must dominate the later call"
                                );
                                pending.extend(super::terminator_successors(
                                    &main.block_by_id(next).unwrap().terminator.kind,
                                ));
                            }
                        }
                    }
                }
                if guarded {
                    let filter = source.find("i ≺ 1").unwrap();
                    assert!(
                        main.blocks.iter().any(|block| {
                            block.statements.iter().any(|stmt| {
                                stmt.span.start as usize >= filter
                                    && (stmt.span.end as usize) <= filter + "i ≺ 1".len()
                                    && matches!(stmt.kind, MirStatementKind::Assign { .. })
                            }) && matches!(block.terminator.kind, MirTerminatorKind::Branch { .. })
                        }),
                        "the filter remains a conditional in the innermost body"
                    );
                }
                let successors = |id| {
                    super::terminator_successors(&main.block_by_id(id).unwrap().terminator.kind)
                };
                let trap = main
                    .blocks
                    .iter()
                    .find(|b| {
                        b.statements.iter().any(|s| matches!(&s.kind,
                    MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Panic)
                )) && b.span.start as usize >= if lockstep == 4 { source.find("inclusive bound() step stride()").unwrap() } else { target } && (b.span.start as usize) < end
                    })
                    .expect("authored step has a trap")
                    .id;
                for call in &pair {
                    let mut pending = vec![radix_mir::MirBlockId(0)];
                    let mut seen = std::collections::HashSet::new();
                    while let Some(next) = pending.pop() {
                        if next == *call || !seen.insert(next) {
                            continue;
                        }
                        assert_ne!(next, trap, "trap must follow both extent calls");
                        pending.extend(successors(next));
                    }
                }
                for call in pair {
                    let mut pending = successors(call);
                    let mut seen = std::collections::HashSet::new();
                    let mut cyclic = false;
                    while let Some(next) = pending.pop() {
                        if next == call {
                            cyclic = true;
                        }
                        if seen.insert(next) {
                            pending.extend(successors(next));
                        }
                    }
                    assert_eq!(
                        cyclic,
                        lockstep == 0,
                        "plain comma calls are nested; mixed heads capture once: {lockstep} {guarded} {dependent}"
                    );
                }
            },
        );
    }
}

#[test]
fn comma_mixed_lockstep_with_coordinates_captures_inner_bound() {
    let case = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout\n")
        .unwrap()
        .0;
    let source = source.replace("for exclusive 2, inclusive", "for exclusive 0, inclusive");
    for (head, hoisted) in [
        (
            "for exclusive 0, exclusive bound() at [p, q] let i, j",
            true,
        ),
        (
            "for exclusive 0, exclusive bound() with exclusive 0 at [p, q] let i, j with k",
            true,
        ),
        ("for exclusive 0, exclusive bound() let i ↦ f32, j", true),
        (
            "for exclusive 2, exclusive i, exclusive bound() let i ↦ signed, j, k",
            false,
        ),
        (
            "let list<signed> xs ← []\n    for from xs with 0 ‥ 0, exclusive bound() at [p, q] let i with k, j",
            true,
        ),
        (
            "for exclusive 0 with exclusive 0, exclusive bound() at [p, q] let i with k, j",
            true,
        ),
        (
            "let list<signed> xs ← [1, 2]\n    for from xs with 0 ‥ 2, exclusive 2, exclusive bound() at [p, q, r] let i with k, j, l",
            true,
        ),
        (
            "let list<signed> xs ← [1, 2]\n    for from xs with 0 ‥ 2, exclusive p, exclusive bound() at [p, q, r] let i with k, j, l",
            false,
        ),
    ] {
        let source = source.replace(
            "for exclusive 0, inclusive bound() step stride() let i, j",
            head,
        );
        super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(
            &source,
            "en",
            false,
            true,
            |validated, _| {
                let target = source.find("exclusive bound()").unwrap();
                let function = validated
                    .program()
                    .functions
                    .iter()
                    .find(|f| {
                        f.blocks.iter().any(|b| {
                            b.statements.iter().any(|s| {
                                s.span.start as usize == target + "exclusive ".len()
                                    && matches!(s.kind, MirStatementKind::Call { .. })
                            })
                        })
                    })
                    .expect("bound call lowered");
                let calls: Vec<_> = function
                    .blocks
                    .iter()
                    .flat_map(|b| {
                        b.statements.iter().filter_map(move |s| {
                            (s.span.start as usize == target + "exclusive ".len()
                                && matches!(s.kind, MirStatementKind::Call { .. }))
                            .then_some(b.id)
                        })
                    })
                    .collect();
                assert_eq!(calls.len(), 1);
                let call = calls[0];
                let mut pending = super::terminator_successors(
                    &function.block_by_id(call).unwrap().terminator.kind,
                );
                let mut seen = std::collections::HashSet::new();
                let mut on_cycle = false;
                while let Some(next) = pending.pop() {
                    if next == call {
                        on_cycle = true;
                        break;
                    }
                    if seen.insert(next) {
                        pending.extend(super::terminator_successors(
                            &function.block_by_id(next).unwrap().terminator.kind,
                        ));
                    }
                }
                assert_eq!(
                    on_cycle, !hoisted,
                    "do not hoist past a coordinate-dependent axis"
                );
            },
        );
    }
}
