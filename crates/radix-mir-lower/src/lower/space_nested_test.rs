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
fn nested_point_host_traversal_224_links_and_reduction_oracle() {
    let lowered = lower_source_to_mir(
        r#"
space Worker {
    axis unsigned team ∈ 0 ‥ 4
    axis unsigned slot ∈ 0 ‥ 8
    fn key() → unsigned ∴ team * 100 + slot
}

space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
    with sender.team ≡ receiver.team
    without sender.slot ≡ receiver.slot
}

fn scalar_oracle() → signed {
    mut signed total ← 0
    for range 0 ‥ 4 let t {
        for range 0 ‥ 8 let s {
            for range 0 ‥ 8 let r {
                if s ≢ r {
                    let signed w_s ← t * 8 + s
                    let signed w_r ← t * 8 + r
                    total ← total + w_s * 32 + w_r
                }
            }
        }
    }
    return total
}

fn scalar_key_oracle() → unsigned {
    mut unsigned total ← 0
    mut unsigned t ← 0
    for range 0 ‥ 4 let ti {
        mut unsigned s ← 0
        for range 0 ‥ 8 let si {
            mut unsigned r ← 0
            for range 0 ‥ 8 let ri {
                if s ≢ r {
                    total ← total + (t * 100 + s) + (t * 100 + r)
                }
                r ← r + 1
            }
            s ← s + 1
        }
        t ← t + 1
    }
    return total
}

fn walk_whole_and_count() → signed {
    mut list<unsigned> seen ← empty
    mut list<unsigned> out_deg ← empty
    for range 0 ‥ 1024 let k {
        seen.append(0)
    }
    for range 0 ‥ 32 let k {
        out_deg.append(0)
    }
    mut unsigned links ← 0
    mut unsigned endpoints ← 0
    mut signed pos_sum ← 0
    mut unsigned key_sum ← 0
    for from Link at [i, j] let p {
        assert p.sender.team ≡ p.receiver.team
        assert p.sender.slot ≢ p.receiver.slot
        assert Worker.ordinal(p.sender) ≡ i
        assert Worker.ordinal(p.receiver) ≡ j
        assert Link.indices(p) ≡ [i, j]
        let signed cell ← i * 32 + j
        seen[cell] ← seen[cell] + 1
        out_deg[i] ← out_deg[i] + 1
        links ← links + 1
        endpoints ← endpoints + 2
        pos_sum ← pos_sum + cell
        key_sum ← key_sum + p.sender.key() + p.receiver.key()
    }
    assert links ≡ 224
    assert endpoints ≡ 448
    assert key_sum ≡ scalar_key_oracle()
    mut unsigned total_seen ← 0
    for range 0 ‥ 32 let i {
        assert out_deg[i] ≡ 7
        for range 0 ‥ 32 let j {
            let unsigned expected ← when (i / 8 ≡ j / 8 and i % 8 ≢ j % 8) then 1 else 0
            let signed cell ← i * 32 + j
            assert seen[cell] ≡ expected
            total_seen ← total_seen + seen[cell]
        }
    }
    assert total_seen ≡ 224
    return pos_sum
}

fn walk_destructured_and_check() → signed {
    mut unsigned links ← 0
    mut signed pos_sum ← 0
    mut unsigned key_sum ← 0
    for from Link at [i, j] let [s, r] {
        assert s.team ≡ r.team
        assert s.slot ≢ r.slot
        assert Worker.ordinal(s) ≡ i
        assert Worker.ordinal(r) ≡ j
        assert s ≡ Worker[i]
        assert r ≡ Worker[j]
        links ← links + 1
        pos_sum ← pos_sum + i * 32 + j
        key_sum ← key_sum + s.key() + r.key()
    }
    assert links ≡ 224
    assert key_sum ≡ scalar_key_oracle()
    return pos_sum
}

fn walk_scalar_field_only() → unsigned {
    mut unsigned links ← 0
    mut unsigned checksum ← 0
    for from Link let p {
        links ← links + 1
        checksum ← checksum + p.sender.key() + p.receiver.key()
    }
    assert links ≡ 224
    return checksum
}

fn sum_whole() → unsigned {
    return ∑ from Link let p ∴ p.sender.key() + p.receiver.key()
}

fn sum_destructured() → unsigned {
    return ∑ from Link let [s, r] ∴ s.key() + r.key()
}

fn reduce_via_sum_whole() → unsigned {
    return reduce via sum from Link let p ∴ p.sender.key() + p.receiver.key()
}

fn demo() {
    let signed expected ← scalar_oracle()
    let unsigned expected_keys ← scalar_key_oracle()
    assert walk_whole_and_count() ≡ expected
    assert walk_destructured_and_check() ≡ expected
    let unsigned key_sum ← walk_scalar_field_only()
    assert key_sum ≡ expected_keys
    assert sum_whole() ≡ expected_keys
    assert sum_destructured() ≡ expected_keys
    assert reduce_via_sum_whole() ≡ expected_keys
}
"#,
    );

    // Inspect real emitted MIR CFG for `walk_scalar_field_only`:
    let scalar_fn = find_mir_function(&lowered, "walk_scalar_field_only");
    let real_backedges = {
        // Find real cycles by DFS from entry block `bb0`.
        let mut state = vec![0u8; scalar_fn.blocks.len()]; // 0=unvisited, 1=visiting, 2=done
        let block_map: std::collections::HashMap<u32, &radix_mir::MirBlock> =
            scalar_fn.blocks.iter().map(|b| (b.id.0, b)).collect();
        fn dfs(
            id: u32,
            block_map: &std::collections::HashMap<u32, &radix_mir::MirBlock>,
            state: &mut [u8],
            backedges: &mut Vec<(u32, u32)>,
        ) {
            state[id as usize] = 1;
            let block = block_map[&id];
            let succs: Vec<u32> = match &block.terminator.kind {
                MirTerminatorKind::Goto(t) => vec![t.0],
                MirTerminatorKind::Branch { then_block, else_block, .. } => vec![then_block.0, else_block.0],
                MirTerminatorKind::Switch { cases, default, .. } => cases
                    .iter()
                    .map(|c| c.target.0)
                    .chain(std::iter::once(default.0))
                    .collect(),
                _ => Vec::new(),
            };
            for succ in succs {
                if state[succ as usize] == 1 {
                    backedges.push((id, succ));
                } else if state[succ as usize] == 0 {
                    dfs(succ, block_map, state, backedges);
                }
            }
            state[id as usize] = 2;
        }
        let mut backedges = Vec::new();
        dfs(scalar_fn.blocks[0].id.0, &block_map, &mut state, &mut backedges);
        backedges
    };
    assert_eq!(
        real_backedges.len(),
        1,
        "unconstrained inner Worker traversal must emit a single flat loop with no inner scan loop, got backedges: {real_backedges:?}"
    );
    let point_constructs: Vec<_> = scalar_fn
        .blocks
        .iter()
        .flat_map(|b| &b.statements)
        .filter_map(|stmt| match &stmt.kind {
            MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Point => {
                Some(aggregate.ty)
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        point_constructs.len(),
        2,
        "scalarized Link traversal must construct only the two Worker endpoint points per dense step, never an outer Link point"
    );
    // And verify the destructured loop likewise avoids outer `Link` point construction
    // (the 4 Point constructs are the 2 decoded Worker endpoints plus `Worker[i]` and `Worker[j]` inside assertions).
    let worker_point_ty = point_constructs[0];
    let destructured_fn = find_mir_function(&lowered, "walk_destructured_and_check");
    let destructured_points: Vec<_> = destructured_fn
        .blocks
        .iter()
        .flat_map(|b| &b.statements)
        .filter_map(|stmt| match &stmt.kind {
            MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Point => {
                Some(aggregate.ty)
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        destructured_points.len(),
        4,
        "destructured Link traversal must construct only Worker points (2 decoded + 2 Worker[i]/Worker[j] checks)"
    );
    assert!(
        destructured_points.iter().all(|ty| *ty == worker_point_ty),
        "destructured Link traversal must never construct an outer Link point"
    );
    // Whole-point `walk_whole_and_count` constructs the two Worker endpoints plus one outer Link point.
    let whole_fn = find_mir_function(&lowered, "walk_whole_and_count");
    let whole_point_constructs = whole_fn
        .blocks
        .iter()
        .flat_map(|b| &b.statements)
        .filter(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Point
            )
        })
        .count();
    assert_eq!(
        whole_point_constructs, 3,
        "whole-point Link traversal must construct only the two Worker endpoints and one outer Link point"
    );

    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn nested_point_filtered_holes_empty_and_ruling_5_traverse_and_reduce() {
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

space EmptyWorker = Worker {
    without id ≽ 0
}

space EmptyLink {
    axis point<EmptyWorker> sender ∈ EmptyWorker
}

space FullWorker {
    axis unsigned id ∈ 0 ‥ 8
}

space Senior = FullWorker {
    with id ≽ 4
}

space Roster {
    axis point<FullWorker> supervisor ∈ Senior
}

fn demo() {
    mut list<signed> outer_i ← empty
    mut list<signed> outer_j ← empty
    mut list<unsigned> sender_ids ← empty
    mut list<unsigned> receiver_ids ← empty
    for from Link at [i, j] let p {
        outer_i.append(i)
        outer_j.append(j)
        sender_ids.append(p.sender.id)
        receiver_ids.append(p.receiver.id)
        assert p.sender.id ≢ 1
        assert p.receiver.id ≢ 1
        assert Worker.ordinal(p.sender) ≡ i
        assert Worker.ordinal(p.receiver) ≡ j
    }
    let list<signed> exp_outer_i ← [0, 0, 1, 1]
    let list<signed> exp_outer_j ← [0, 1, 0, 1]
    let list<unsigned> exp_sender_ids ← [0, 0, 2, 2]
    let list<unsigned> exp_receiver_ids ← [0, 2, 0, 2]
    assert outer_i ≡ exp_outer_i
    assert outer_j ≡ exp_outer_j
    assert sender_ids ≡ exp_sender_ids
    assert receiver_ids ≡ exp_receiver_ids

    mut list<signed> dist_i ← empty
    mut list<signed> dist_j ← empty
    mut unsigned dist_sum ← 0
    for from DistinctLink at [i, j] let [s, r] {
        dist_i.append(i)
        dist_j.append(j)
        dist_sum ← dist_sum + s.id * 10 + r.id
    }
    let list<signed> exp_dist_i ← [0, 1]
    let list<signed> exp_dist_j ← [1, 0]
    assert dist_i ≡ exp_dist_i
    assert dist_j ≡ exp_dist_j
    assert dist_sum ≡ 22
    assert (∑ from DistinctLink let [s, r] ∴ s.id * 10 + r.id) ≡ 22

    mut unsigned empty_visits ← 0
    for from EmptyLink let p {
        empty_visits ← empty_visits + 1
    }
    assert empty_visits ≡ 0
    assert (∑ from EmptyLink let p ∴ p.sender.id) ≡ 0
    assert (reduce via sum from EmptyLink let p ∴ p.sender.id) ≡ 0
    assert (∏ from EmptyLink let p ∴ p.sender.id) ≡ 1

    mut list<unsigned> sup_ids ← empty
    mut list<signed> sup_pos ← empty
    for from Roster at [i] let p {
        let point<FullWorker> w ← p.supervisor
        sup_ids.append(w.id)
        sup_pos.append(i)
        assert FullWorker.ordinal(w) ≡ w.id
    }
    let list<signed> exp_sup_pos ← [0, 1, 2, 3]
    let list<unsigned> exp_sup_ids ← [4, 5, 6, 7]
    assert sup_pos ≡ exp_sup_pos
    assert sup_ids ≡ exp_sup_ids
    assert (∑ from Roster let p ∴ p.supervisor.id) ≡ 22
}
"#,
    );

    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn nested_point_excluded_body_cannot_trap() {
    let lowered = lower_source_to_mir(
        r#"
space Worker {
    axis signed team ∈ 0 ‥ 4
    axis signed slot ∈ 0 ‥ 8
}

space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
    with sender.team ≡ receiver.team
    without sender.slot ≡ receiver.slot
}

fn loop_div_by_slot_diff() → signed {
    mut signed acc ← 0
    for from Link let p {
        let signed d ← p.sender.slot - p.receiver.slot
        acc ← acc + 5040 / d
        assert p.sender.team ≡ p.receiver.team
    }
    return acc
}

fn loop_destructured_div_by_slot_diff() → signed {
    mut signed acc ← 0
    for from Link let [s, r] {
        let signed d ← s.slot - r.slot
        acc ← acc + 5040 / d
        assert s.team ≡ r.team
    }
    return acc
}

fn reduction_div_by_slot_diff() → signed {
    return ∑ from Link let p ∴ 5040 / (p.sender.slot - p.receiver.slot)
}

fn demo() {
    assert loop_div_by_slot_diff() ≡ 0
    assert loop_destructured_div_by_slot_diff() ≡ 0
    assert reduction_div_by_slot_diff() ≡ 0
}
"#,
    );

    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn nested_point_device_lane_declines_cleanly() {
    let err = try_lower_source_to_mir(
        r#"
space Worker {
    axis u32 id ∈ 0 ‥ 2
}

space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
}

@ kernel
@ public
fn demo() → u32 {
    return reduce via sum from Link at [i, j] thread lane let p ∴ p.sender.id
}
"#,
        crate::lower::MirLoweringOptions::default(),
    )
    .expect_err("device lane over nested point space must decline cleanly");
    let rendered = format!("{err:?}");
    assert!(
        rendered.contains("space traversal axis domain"),
        "expected clean not_yet decline for device lane over nested point space, got: {rendered}"
    );
}

#[test]
fn mapping_coordinates_round_trip_and_apply_through_host_points() {
    let lowered = lower_source_to_mir(
        r#"
space Bit {
    axis bool value ∈ [false, true]
}

space Rule = Bit → Bit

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

space Topology = Link → Bit

space Config {
    axis point<Rule> rule ∈ Rule
    axis point<Topology> topology ∈ Topology
}

fn apply_rule_via_helper(point<Config> c, point<Bit> b) → point<Bit> {
    return c.rule(b)
}

fn apply_rule_bound_via_helper(point<Config> c, point<Bit> b) → point<Bit> {
    let point<Rule> r ← c.rule
    return r(b)
}

fn apply_topo_via_helper(point<Config> c, point<Link> l) → point<Bit> {
    return c.topology(l)
}

fn apply_topo_bound_via_helper(point<Config> c, point<Link> l) → point<Bit> {
    let point<Topology> t ← c.topology
    return t(l)
}

fn demo() {
    let point<Rule> r ← Rule[2]
    let inf p64 ← 18446744073709551615 + 1
    let inf wide_ord ← p64 * p64 + 1
    let point<Topology> wide_idx ← Topology[wide_ord]
    let point<Topology> const_one ← fn (point<Link> l) ∴ Bit[1]

    let point<Config> cfg_idx ← point<Config> { rule ← r, topology ← wide_idx }
    let point<Config> cfg_cls ← point<Config> { rule ← r, topology ← const_one }

    let point<Bit> b0 ← Bit[0]
    let point<Bit> b1 ← Bit[1]
    assert cfg_idx.rule(b0) ≡ r(b0)
    assert cfg_idx.rule(b1) ≡ r(b1)
    assert cfg_idx.rule(b0) ≡ Bit[1]
    assert cfg_idx.rule(b1) ≡ Bit[0]

    let point<Rule> projected_r ← cfg_idx.rule
    assert projected_r(b0) ≡ r(b0)
    assert projected_r(b1) ≡ r(b1)
    assert apply_rule_via_helper(cfg_idx, b0) ≡ r(b0)
    assert apply_rule_via_helper(cfg_idx, b1) ≡ r(b1)
    assert apply_rule_bound_via_helper(cfg_idx, b0) ≡ r(b0)
    assert apply_rule_bound_via_helper(cfg_idx, b1) ≡ r(b1)

    let point<Link> l0 ← Link[0]
    let point<Link> l95 ← Link[95]
    let point<Link> l223 ← Link[223]

    assert cfg_idx.topology(l0) ≡ wide_idx(l0)
    assert cfg_idx.topology(l95) ≡ wide_idx(l95)
    assert cfg_idx.topology(l223) ≡ wide_idx(l223)
    assert cfg_idx.topology(l0) ≡ Bit[0]
    assert cfg_idx.topology(l95) ≡ Bit[1]
    assert cfg_idx.topology(l223) ≡ Bit[1]
    assert apply_topo_via_helper(cfg_idx, l95) ≡ Bit[1]
    assert apply_topo_bound_via_helper(cfg_idx, l223) ≡ Bit[1]

    assert cfg_cls.topology(l0) ≡ const_one(l0)
    assert cfg_cls.topology(l95) ≡ const_one(l95)
    assert cfg_cls.topology(l223) ≡ const_one(l223)
    assert cfg_cls.topology(l0) ≡ Bit[1]
    let point<Topology> projected_t ← cfg_cls.topology
    assert projected_t(l0) ≡ const_one(l0)
    assert apply_topo_via_helper(cfg_cls, l95) ≡ const_one(l95)
    assert apply_topo_bound_via_helper(cfg_cls, l223) ≡ const_one(l223)
}
"#,
    );

    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn mapping_coordinate_closure_beyond_inverse_limit_applies_without_inversion() {
    let lowered = lower_source_to_mir(
        r#"
space Bit {
    axis bool value ∈ [false, true]
}

space Rule = Bit → Bit

space BigBool {
    axis unsigned id ∈ 0 ‥ 200
    axis bool flag ∈ [false, true]
}

space BigMap = BigBool → Bit

space BigConfig {
    axis point<Rule> rule ∈ Rule
    axis point<BigMap> big_map ∈ BigMap
}

fn apply_big(point<BigConfig> c, point<BigBool> p) → point<Bit> {
    return c.big_map(p)
}

fn apply_big_bound(point<BigConfig> c, point<BigBool> p) → point<Bit> {
    let point<BigMap> m ← c.big_map
    return m(p)
}

fn demo() {
    assert BigBool.length() ≡ 400
    let point<Rule> r ← Rule[2]
    let point<BigMap> cls ← fn (point<BigBool> p) ∴ when p.flag then Bit[1] else Bit[0]
    let point<BigConfig> cfg ← point<BigConfig> { rule ← r, big_map ← cls }

    let point<BigBool> p0 ← BigBool[0]
    let point<BigBool> p1 ← BigBool[1]
    let point<BigBool> p398 ← BigBool[398]
    let point<BigBool> p399 ← BigBool[399]

    assert cfg.rule(Bit[0]) ≡ r(Bit[0])
    assert cfg.rule(Bit[1]) ≡ r(Bit[1])

    assert cfg.big_map(p0) ≡ cls(p0)
    assert cfg.big_map(p1) ≡ cls(p1)
    assert cfg.big_map(p398) ≡ cls(p398)
    assert cfg.big_map(p399) ≡ cls(p399)
    assert cfg.big_map(p0) ≡ Bit[0]
    assert cfg.big_map(p1) ≡ Bit[1]
    assert cfg.big_map(p398) ≡ Bit[0]
    assert cfg.big_map(p399) ≡ Bit[1]

    let point<BigMap> m ← cfg.big_map
    assert m(p0) ≡ cls(p0)
    assert m(p399) ≡ cls(p399)

    assert apply_big(cfg, p0) ≡ Bit[0]
    assert apply_big(cfg, p399) ≡ Bit[1]
    assert apply_big_bound(cfg, p1) ≡ Bit[1]
    assert apply_big_bound(cfg, p398) ≡ Bit[0]
}

fn inverse_exceeds_budget() {
    let point<BigMap> cls ← fn (point<BigBool> p) ∴ when p.flag then Bit[1] else Bit[0]
    let point<BigConfig> cfg ← point<BigConfig> { rule ← Rule[2], big_map ← cls }
    let inf ord ← BigMap.ordinal(cfg.big_map)
    assert ord ≽ 0
}

fn config_inverse_exceeds_budget() {
    let point<BigMap> cls ← fn (point<BigBool> p) ∴ when p.flag then Bit[1] else Bit[0]
    let point<BigConfig> cfg ← point<BigConfig> { rule ← Rule[2], big_map ← cls }
    let inf ord ← BigConfig.ordinal(cfg)
    assert ord ≽ 0
}
"#,
    );

    let apply_big = find_mir_function(&lowered, "apply_big");
    let has_inverse_panic = apply_big
        .blocks
        .iter()
        .flat_map(|b| &b.statements)
        .any(|stmt| {
            let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind else {
                return false;
            };
            call.args.iter().any(|arg| {
                matches!(
                    arg,
                    MirOperand::Constant(MirConstant::String(sym))
                        if lowered.interner.resolve(*sym).contains("inverse")
                )
            })
        });
    assert!(
        !has_inverse_panic,
        "direct mapping coordinate application must not lower closure inversion"
    );

    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());

    let inverse_exceeds_budget = find_mir_function(&lowered, "inverse_exceeds_budget");
    let err = crate::clif_jit_test::run_clif_jit_function_catch_abort(
        &lowered.validated,
        &lowered.interner,
        inverse_exceeds_budget.id,
    )
    .expect_err("BigMap.ordinal on a 400-input closure must trap at the inverse budget");
    assert!(
        err.contains("closure evaluation exceeds"),
        "expected inverse budget trap, got: {err}"
    );

    let config_inverse_exceeds_budget = find_mir_function(&lowered, "config_inverse_exceeds_budget");
    let err = crate::clif_jit_test::run_clif_jit_function_catch_abort(
        &lowered.validated,
        &lowered.interner,
        config_inverse_exceeds_budget.id,
    )
    .expect_err("BigConfig.ordinal on a 400-input closure must trap at the inverse budget");
    assert!(
        err.contains("closure evaluation exceeds"),
        "expected inverse budget trap, got: {err}"
    );
}

#[test]
fn mapping_coordinate_small_ring_product_exhausted() {
    let lowered = lower_source_to_mir(
        r#"
space Bit {
    axis bool value ∈ [false, true]
}

space Rule1 = Bit → Bit

space Pair2 {
    axis bool a ∈ [false, true]
    axis bool b ∈ [false, true]
}

space Rule2 = Pair2 → Bit

space Pair {
    axis point<Rule2> r ∈ Rule2
    axis unsigned k ∈ 0 ‥ 3
}

space Ring {
    axis point<Rule1> first ∈ Rule1
    axis point<Rule1> second ∈ Rule1
}

fn demo() {
    assert Pair.length() ≡ 48
    assert Pair.capacity() ≡ 48
    for range 0 ‥ 48 let i {
        let point<Pair> p ← Pair[i]
        let signed r_ord ← i / 3
        let signed k_exp ← i % 3
        assert p.k ≡ k_exp
        assert Pair.ordinal(p) ≡ i
        assert p.ordinal() ≡ i
        assert Pair.indices(p) ≡ [r_ord, k_exp]
        assert p.r(Pair2[0]) ≡ Bit[(r_ord / 8) % 2]
        assert p.r(Pair2[1]) ≡ Bit[(r_ord / 4) % 2]
        assert p.r(Pair2[2]) ≡ Bit[(r_ord / 2) % 2]
        assert p.r(Pair2[3]) ≡ Bit[r_ord % 2]
        let point<Rule2> r ← p.r
        assert Rule2.ordinal(r) ≡ r_ord
    }

    assert Ring.length() ≡ 16
    assert Ring.capacity() ≡ 16
    for range 0 ‥ 16 let i {
        let point<Ring> q ← Ring[i]
        let signed a_ord ← i / 4
        let signed b_ord ← i % 4
        assert q.first(Bit[0]) ≡ Bit[(a_ord / 2) % 2]
        assert q.first(Bit[1]) ≡ Bit[a_ord % 2]
        assert q.second(Bit[0]) ≡ Bit[(b_ord / 2) % 2]
        assert q.second(Bit[1]) ≡ Bit[b_ord % 2]
        assert Ring.ordinal(q) ≡ i
        assert q.ordinal() ≡ i
        assert Ring.indices(q) ≡ [a_ord, b_ord]
    }

    let point<Rule1> id_rule ← fn (point<Bit> b) ∴ b
    let point<Ring> mixed ← point<Ring> { first ← id_rule, second ← Rule1[2] }
    assert Ring.ordinal(mixed) ≡ 6
    assert mixed.ordinal() ≡ 6
    assert mixed.first(Bit[0]) ≡ Bit[0]
    assert mixed.first(Bit[1]) ≡ Bit[1]
    assert mixed.second(Bit[0]) ≡ Bit[1]
    assert mixed.second(Bit[1]) ≡ Bit[0]
}
"#,
    );

    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn mapping_coordinate_wide_224_bit_round_trip_and_traps() {
    let lowered = lower_source_to_mir(
        r#"
space Bit {
    axis bool value ∈ [false, true]
}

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

space Topology = Link → Bit

space Config {
    axis point<Topology> topology ∈ Topology
    axis unsigned mode ∈ 0 ‥ 4
}

space ConfigRev {
    axis unsigned mode ∈ 0 ‥ 4
    axis point<Topology> topology ∈ Topology
}

fn pow2(signed n) → inf {
    mut inf acc ← 1
    for range 0 ‥ n let i {
        acc ← acc * 2
    }
    return acc
}

fn demo() {
    let inf two_128 ← pow2(128)
    let inf two_223 ← pow2(223)
    let inf two_224 ← two_223 * 2
    let inf cap ← two_224 * 4

    assert Config.capacity() ≡ cap
    assert Config.length() ≡ cap

    let point<Link> l0 ← Link[0]
    let point<Link> l95 ← Link[95]
    let point<Link> l223 ← Link[223]

    # Low ordinals: 0, 1, 3
    let point<Config> c0 ← Config[0]
    assert c0.mode ≡ 0
    assert c0.topology(l0) ≡ Bit[0]
    assert c0.topology(l95) ≡ Bit[0]
    assert c0.topology(l223) ≡ Bit[0]
    assert Config.ordinal(c0) ≡ 0
    assert c0.ordinal() ≡ 0

    let point<Config> c1 ← Config[1]
    assert c1.mode ≡ 1
    assert c1.topology(l0) ≡ Bit[0]
    assert c1.topology(l223) ≡ Bit[0]
    assert Config.ordinal(c1) ≡ 1
    assert c1.ordinal() ≡ 1

    let point<Config> c3 ← Config[3]
    assert c3.mode ≡ 3
    assert c3.topology(l0) ≡ Bit[0]
    assert c3.topology(l223) ≡ Bit[0]
    assert Config.ordinal(c3) ≡ 3
    assert c3.ordinal() ≡ 3

    # High-bit ordinal: (2^128 + 1) * 4 + 1 (bit 128 -> key 223 - 128 = 95, bit 0 -> key 223)
    let inf mid_ord ← (two_128 + 1) * 4 + 1
    let point<Config> cmid ← Config[mid_ord]
    assert cmid.mode ≡ 1
    assert cmid.topology(l0) ≡ Bit[0]
    assert cmid.topology(l95) ≡ Bit[1]
    assert cmid.topology(l223) ≡ Bit[1]
    assert Config.ordinal(cmid) ≡ mid_ord
    assert cmid.ordinal() ≡ mid_ord

    # High-bit ordinal: 2^223 * 4 + 2 (MSB bit 223 -> key 0)
    let inf hi_ord ← two_223 * 4 + 2
    let point<Config> chi ← Config[hi_ord]
    assert chi.mode ≡ 2
    assert chi.topology(l0) ≡ Bit[1]
    assert chi.topology(l95) ≡ Bit[0]
    assert chi.topology(l223) ≡ Bit[0]
    assert Config.ordinal(chi) ≡ hi_ord
    assert chi.ordinal() ≡ hi_ord

    # Last legal ordinal: 4 * 2^224 - 1
    let inf last_ord ← cap - 1
    let point<Config> clast ← Config[last_ord]
    assert clast.mode ≡ 3
    assert clast.topology(l0) ≡ Bit[1]
    assert clast.topology(l95) ≡ Bit[1]
    assert clast.topology(l223) ≡ Bit[1]
    assert Config.ordinal(clast) ≡ last_ord
    assert clast.ordinal() ≡ last_ord

    # Reversed axis order [mode, topology]
    let inf rev_ord ← 2 * two_224 + two_223 + 1
    let point<ConfigRev> crev ← ConfigRev[rev_ord]
    assert crev.mode ≡ 2
    assert crev.topology(l0) ≡ Bit[1]
    assert crev.topology(l95) ≡ Bit[0]
    assert crev.topology(l223) ≡ Bit[1]
    assert ConfigRev.ordinal(crev) ≡ rev_ord
    assert crev.ordinal() ≡ rev_ord

    # Direct application of a closure-backed topology inside Config remains usable
    let point<Topology> const_one ← fn (point<Link> l) ∴ Bit[1]
    let point<Config> c_cls ← point<Config> { topology ← const_one, mode ← 2 }
    assert c_cls.mode ≡ 2
    assert c_cls.topology(l0) ≡ Bit[1]
    assert c_cls.topology(l223) ≡ Bit[1]
}

fn config_neg() {
    let point<Config> bad ← Config[-1]
    assert bad.mode ≡ 0
}

fn config_oob() {
    let inf cap ← pow2(224) * 4
    let point<Config> bad ← Config[cap]
    assert bad.mode ≡ 0
}

fn topo_neg() {
    let point<Topology> bad ← Topology[-1]
    assert bad(Link[0]) ≡ Bit[0]
}

fn topo_oob() {
    let inf cap ← pow2(224)
    let point<Topology> bad ← Topology[cap]
    assert bad(Link[0]) ≡ Bit[0]
}

fn make_cfg_mode(unsigned m) → point<Config> {
    return point<Config> { topology ← Topology[0], mode ← m }
}

fn bad_mode() {
    let point<Config> bad ← make_cfg_mode(4)
    assert bad.mode ≡ 0
}

fn topo_closure_inverse() {
    let point<Topology> const_one ← fn (point<Link> l) ∴ Bit[1]
    let point<Config> cfg ← point<Config> { topology ← const_one, mode ← 1 }
    let inf ord ← Config.ordinal(cfg)
    assert ord ≽ 0
}
"#,
    );

    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());

    for name in ["config_neg", "config_oob", "topo_neg", "topo_oob", "bad_mode"] {
        let func = find_mir_function(&lowered, name);
        let result =
            crate::clif_jit_test::run_clif_jit_function_catch_abort(&lowered.validated, &lowered.interner, func.id);
        assert!(result.is_err(), "{name} must trap cleanly at runtime");
    }

    let topo_closure_inverse = find_mir_function(&lowered, "topo_closure_inverse");
    let err = crate::clif_jit_test::run_clif_jit_function_catch_abort(
        &lowered.validated,
        &lowered.interner,
        topo_closure_inverse.id,
    )
    .expect_err("Config.ordinal on closure-backed Topology must trap at inverse budget");
    assert!(
        err.contains("closure evaluation exceeds"),
        "expected inverse budget trap, got: {err}"
    );
}

#[test]
fn mapping_coordinate_wide_refusals_are_explicit() {
    let iter_err = try_lower_source_to_mir(
        r#"
space Bit {
    axis bool value ∈ [false, true]
}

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

space Topology = Link → Bit

space Config {
    axis point<Topology> topology ∈ Topology
    axis unsigned mode ∈ 0 ‥ 4
}

fn demo() {
    mut unsigned n ← 0
    for from Config let cfg {
        n ← n + 1
    }
    assert n ≡ 0
}
"#,
        crate::lower::MirLoweringOptions::default(),
    )
    .expect_err("for from Config over wide mapping space must decline cleanly");
    assert!(
        format!("{iter_err:?}").contains("space traversal on host requires rectangular capacity"),
        "unexpected traversal error: {iter_err:?}"
    );

    let indices_err = try_lower_source_to_mir(
        r#"
space Bit {
    axis bool value ∈ [false, true]
}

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

space Topology = Link → Bit

space Config {
    axis point<Topology> topology ∈ Topology
    axis unsigned mode ∈ 0 ‥ 4
}

fn demo() {
    let point<Config> cfg ← Config[0]
    assert Config.indices(cfg) ≡ [0, 0]
}
"#,
        crate::lower::MirLoweringOptions::default(),
    )
    .expect_err("Config.indices on wide mapping digit must decline cleanly");
    assert!(
        format!("{indices_err:?}").contains("mapping coordinate axis index exceeds host index range"),
        "unexpected indices error: {indices_err:?}"
    );

    let filtered_lookup_err = try_lower_source_to_mir(
        r#"
space Bit {
    axis bool value ∈ [false, true]
}

space Rule = Bit → Bit

space FilteredConfig {
    axis point<Rule> rule ∈ Rule
    axis unsigned mode ∈ 0 ‥ 4
    with mode ≺ 2
}

fn demo() {
    let point<FilteredConfig> cfg ← FilteredConfig[0]
    assert cfg.mode ≡ 0
}
"#,
        crate::lower::MirLoweringOptions::default(),
    )
    .expect_err("filtered lookup with mapping axis must decline cleanly");
    assert!(
        format!("{filtered_lookup_err:?}").contains("filtered space lookup with mapping coordinate axis"),
        "unexpected filtered lookup error: {filtered_lookup_err:?}"
    );

    let filtered_ordinal_err = try_lower_source_to_mir(
        r#"
space Bit {
    axis bool value ∈ [false, true]
}

space Rule = Bit → Bit

space FilteredConfig {
    axis point<Rule> rule ∈ Rule
    axis unsigned mode ∈ 0 ‥ 4
    with mode ≺ 2
}

fn demo() {
    let point<FilteredConfig> cfg ← point<FilteredConfig> { rule ← Rule[0], mode ← 0 }
    let signed ord ← FilteredConfig.ordinal(cfg)
    assert ord ≡ 0
}
"#,
        crate::lower::MirLoweringOptions::default(),
    )
    .expect_err("filtered ordinal with mapping axis must decline cleanly");
    assert!(
        format!("{filtered_ordinal_err:?}").contains("filtered space point query with mapping coordinate axis"),
        "unexpected filtered ordinal error: {filtered_ordinal_err:?}"
    );
}
