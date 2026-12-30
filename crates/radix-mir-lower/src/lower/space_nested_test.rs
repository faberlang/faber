//! End-to-end MIR lowering and CLIF JIT tests for structured point axes (#4408).

use super::tests::{count_panic_traps, find_mir_function, lower_source_to_mir, try_lower_source_to_mir};
use super::*;

#[test]
fn link_construct_lookup_projection_method_and_queries_execute() {
    let lowered = lower_source_to_mir(
        r#"
space Worker {
    axis unsigned team ∈ 0 ‥ 4
    axis unsigned slot ∈ 0 ‥ 8
    fn key() → unsigned ∴ team * 100 + slot
}

space AllPairs {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
}

space Link = AllPairs {
    with sender.team ≡ receiver.team
    without sender.slot ≡ receiver.slot
}

fn proj_team(point<Link> p) → unsigned {
    return p.sender.team
}

fn check_member(point<AllPairs> p) → bool {
    return p ∈ Link
}

fn demo() {
    assert Link.rank() ≡ 2
    assert Link.shape() ≡ [32, 32]
    assert Link.capacity() ≡ 1024
    assert Link.length() ≡ 224

    let point<Worker> w0 ← point<Worker> { team ← 0, slot ← 0 }
    let point<Worker> w1 ← point<Worker> { team ← 0, slot ← 1 }
    let point<Link> l0 ← point<Link> { sender ← w0, receiver ← w1 }

    assert l0.sender.team ≡ 0
    assert l0.sender.slot ≡ 0
    assert l0.receiver.team ≡ 0
    assert l0.receiver.slot ≡ 1
    assert l0.sender.key() ≡ 0
    assert l0.receiver.key() ≡ 1
    assert proj_team(l0) ≡ 0

    assert Link.ordinal(l0) ≡ 0
    assert Link.indices(l0) ≡ [0, 1]

    let point<Link> first ← Link[0]
    assert first.sender.team ≡ 0
    assert first.sender.slot ≡ 0
    assert first.receiver.team ≡ 0
    assert first.receiver.slot ≡ 1
    assert first.sender ≡ w0
    assert first.receiver ≡ w1
    assert Link.ordinal(first) ≡ 0
    assert Link.indices(first) ≡ [0, 1]

    let point<Link> t1 ← Link[56]
    assert t1.sender.team ≡ 1
    assert t1.sender.slot ≡ 0
    assert t1.receiver.team ≡ 1
    assert t1.receiver.slot ≡ 1
    assert t1.sender.key() ≡ 100
    assert t1.receiver.key() ≡ 101
    assert Link[56].sender.key() ≡ 100
    assert Link.ordinal(t1) ≡ 56
    assert Link.indices(t1) ≡ [8, 9]
    assert Worker.indices(t1.sender) ≡ [1, 0]
    assert Worker.indices(t1.receiver) ≡ [1, 1]

    let point<Link> last ← Link[223]
    assert last.sender.team ≡ 3
    assert last.sender.slot ≡ 7
    assert last.receiver.team ≡ 3
    assert last.receiver.slot ≡ 6
    assert last.sender.key() ≡ 307
    assert last.receiver.key() ≡ 306
    assert Link.ordinal(last) ≡ 223
    assert Link.indices(last) ≡ [31, 30]

    assert check_member(AllPairs[0]) ≡ false
    assert check_member(AllPairs[1]) ≡ true
    assert check_member(AllPairs[8]) ≡ false
    assert check_member(AllPairs[1022]) ≡ true
    assert AllPairs[0] ∉ Link
    assert AllPairs[1] ∈ Link
}
"#,
    );

    // Inspect lowered MIR for `proj_team`: must be a direct chained field read
    // `[Field(sender), Field(team)]` with zero constructs, calls, or traps.
    let proj_team = find_mir_function(&lowered, "proj_team");
    assert_eq!(count_panic_traps(proj_team), 0);
    let projected_chains: Vec<Vec<&str>> = proj_team
        .blocks
        .iter()
        .flat_map(|block| {
            let from_stmts = block.statements.iter().filter_map(|stmt| {
                let MirStatementKind::Assign { value, .. } = &stmt.kind else {
                    return None;
                };
                let MirValueKind::Operand(MirOperand::Place(place)) = &value.kind else {
                    return None;
                };
                Some(place)
            });
            let from_term = match &block.terminator.kind {
                MirTerminatorKind::Return(Some(MirOperand::Place(place))) => Some(place),
                _ => None,
            };
            from_stmts.chain(from_term).collect::<Vec<_>>()
        })
        .filter_map(|place| {
            let names: Option<Vec<&str>> = place
                .projections
                .iter()
                .map(|proj| match proj {
                    MirProjection::Field(sym) => Some(lowered.interner.resolve(*sym)),
                    _ => None,
                })
                .collect();
            names.filter(|n| !n.is_empty())
        })
        .collect();
    assert_eq!(
        projected_chains,
        vec![vec!["sender", "team"]],
        "nested projection must lower to a single chained Field projection without decoding or allocation"
    );
    assert!(
        proj_team
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .all(|stmt| !matches!(stmt.kind, MirStatementKind::Construct { .. } | MirStatementKind::Call { .. }))
    );

    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn filtered_inner_domain_compact_outer_and_original_inner_indices() {
    let lowered = lower_source_to_mir(
        r#"
space Worker {
    axis unsigned id ∈ [0, 1, 2]
    without id ≡ 1
}

space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
}

space DistinctLink = Link {
    without sender.id ≡ receiver.id
}

fn demo() {
    assert Worker.shape() ≡ [3]
    assert Worker.capacity() ≡ 3
    assert Worker.length() ≡ 2

    assert Link.rank() ≡ 2
    assert Link.shape() ≡ [2, 2]
    assert Link.capacity() ≡ 4
    assert Link.length() ≡ 4

    let point<Link> p0 ← Link[0]
    assert Link.indices(p0) ≡ [0, 0]
    assert Link.ordinal(p0) ≡ 0
    assert p0.sender.id ≡ 0
    assert p0.receiver.id ≡ 0

    let point<Link> p3 ← Link[3]
    assert Link.indices(p3) ≡ [1, 1]
    assert Link.ordinal(p3) ≡ 3
    assert p3.sender.id ≡ 2
    assert p3.receiver.id ≡ 2
    assert Worker.indices(p3.sender) ≡ [2]
    assert Worker.ordinal(p3.sender) ≡ 1
    assert Worker.indices(p3.receiver) ≡ [2]
    assert Worker.ordinal(p3.receiver) ≡ 1

    assert DistinctLink.shape() ≡ [2, 2]
    assert DistinctLink.capacity() ≡ 4
    assert DistinctLink.length() ≡ 2
    let point<DistinctLink> d0 ← DistinctLink[0]
    assert DistinctLink.indices(d0) ≡ [0, 1]
    assert DistinctLink.ordinal(d0) ≡ 0
    assert d0.sender.id ≡ 0
    assert d0.receiver.id ≡ 2
    let point<DistinctLink> d1 ← DistinctLink[1]
    assert DistinctLink.indices(d1) ≡ [1, 0]
    assert DistinctLink.ordinal(d1) ≡ 1
    assert d1.sender.id ≡ 2
    assert d1.receiver.id ≡ 0

    assert Link[0] ∉ DistinctLink
    assert Link[1] ∈ DistinctLink
}
"#,
    );

    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn ruling_5_widened_axis_type_preserves_identity_and_traps_invalid_source() {
    let lowered = lower_source_to_mir(
        r#"
space Worker {
    axis unsigned id ∈ 0 ‥ 8
}

space Senior = Worker {
    with id ≽ 4
}

space Roster {
    axis point<Worker> supervisor ∈ Senior
}

fn demo() {
    assert Roster.rank() ≡ 1
    assert Roster.shape() ≡ [4]
    assert Roster.capacity() ≡ 4
    assert Roster.length() ≡ 4

    let point<Roster> r0 ← Roster[0]
    let point<Worker> sup0 ← r0.supervisor
    assert sup0.id ≡ 4
    assert Worker.ordinal(sup0) ≡ 4
    assert Worker.indices(sup0) ≡ [4]
    assert Roster.ordinal(r0) ≡ 0
    assert Roster.indices(r0) ≡ [0]

    let point<Roster> r2 ← point<Roster> { supervisor ← Worker[6] }
    assert r2.supervisor.id ≡ 6
    assert Roster.ordinal(r2) ≡ 2
    assert Roster.indices(r2) ≡ [2]
}

fn bad_supervisor() {
    let point<Roster> r ← point<Roster> { supervisor ← Worker[2] }
    assert r.supervisor.id ≡ 2
}
"#,
    );

    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());

    let bad_supervisor = find_mir_function(&lowered, "bad_supervisor");
    assert!(
        crate::clif_jit_test::run_clif_jit_function_catch_abort(
            &lowered.validated,
            &lowered.interner,
            bad_supervisor.id
        )
        .is_err(),
        "constructing Roster with Worker[2] ∉ Senior must trap at runtime"
    );
}

#[test]
fn invalid_membership_out_of_range_and_empty_inner_trap_cleanly() {
    let lowered = lower_source_to_mir(
        r#"
space Worker {
    axis unsigned team ∈ 0 ‥ 4
    axis unsigned slot ∈ 0 ‥ 8
}

space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
    with sender.team ≡ receiver.team
    without sender.slot ≡ receiver.slot
}

space EmptyWorker = Worker {
    without team ≽ 0
}

space EmptyLink {
    axis point<EmptyWorker> sender ∈ EmptyWorker
}

fn self_loop() {
    let point<Worker> w ← point<Worker> { team ← 1, slot ← 3 }
    let point<Link> bad ← point<Link> { sender ← w, receiver ← w }
    assert bad.sender.team ≡ 1
}

fn cross_team() {
    let point<Worker> a ← point<Worker> { team ← 0, slot ← 1 }
    let point<Worker> b ← point<Worker> { team ← 1, slot ← 2 }
    let point<Link> bad ← point<Link> { sender ← a, receiver ← b }
    assert bad.sender.team ≡ 0
}

fn spread_self_loop() {
    let point<Link> l ← Link[0]
    let point<Link> bad ← point<Link> { receiver ← l.sender } from l
    assert bad.sender.team ≡ 0
}

fn lookup_oob() {
    let point<Link> bad ← Link[224]
    assert bad.sender.team ≡ 0
}

fn lookup_neg() {
    let point<Link> bad ← Link[-1]
    assert bad.sender.team ≡ 0
}

fn empty_queries() {
    assert EmptyLink.rank() ≡ 1
    assert EmptyLink.shape() ≡ [0]
    assert EmptyLink.capacity() ≡ 0
    assert EmptyLink.length() ≡ 0
}

fn empty_lookup() {
    let point<EmptyLink> bad ← EmptyLink[0]
    assert bad.sender.team ≡ 0
}
"#,
    );

    let empty_queries = find_mir_function(&lowered, "empty_queries");
    assert!(
        crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, empty_queries.id).is_empty()
    );

    for name in [
        "self_loop",
        "cross_team",
        "spread_self_loop",
        "lookup_oob",
        "lookup_neg",
        "empty_lookup",
    ] {
        let func = find_mir_function(&lowered, name);
        let result =
            crate::clif_jit_test::run_clif_jit_function_catch_abort(&lowered.validated, &lowered.interner, func.id);
        assert!(result.is_err(), "{name} must trap cleanly at runtime");
    }
}

#[test]
fn nested_point_for_loop_declines_cleanly_for_4409() {
    let err = try_lower_source_to_mir(
        r#"
space Worker {
    axis unsigned id ∈ 0 ‥ 2
}

space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
}

fn demo() → unsigned {
    mut unsigned total ← 0
    for from Link let p {
        total ← total + p.sender.id
    }
    return total
}
"#,
        crate::lower::MirLoweringOptions::default(),
    )
    .expect_err("for loop over nested point space must stay deferred to #4409");
    let rendered = format!("{err:?}");
    assert!(
        rendered.contains("nested point space traversal"),
        "expected clean not_yet decline for nested point loop, got: {rendered}"
    );
}
