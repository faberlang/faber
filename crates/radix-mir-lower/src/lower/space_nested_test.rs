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
}

#[test]
fn mapping_coordinate_wide_ordinal_lookup_and_position_decline_cleanly() {
    let lookup_err = try_lower_source_to_mir(
        r#"
space Bit {
    axis bool value ∈ [false, true]
}

space Rule = Bit → Bit

space Config {
    axis point<Rule> rule ∈ Rule
}

fn demo() {
    let point<Config> cfg ← Config[0]
    assert cfg.rule(Bit[0]) ≡ Bit[0]
}
"#,
        crate::lower::MirLoweringOptions::default(),
    )
    .expect_err("Config[0] with mapping coordinate axis must decline for #4415");
    assert!(
        format!("{lookup_err:?}").contains("mapping coordinate axis lookup")
            || format!("{lookup_err:?}").contains("space lookup requires a concrete domain"),
        "unexpected lookup error: {lookup_err:?}"
    );

    let ordinal_err = try_lower_source_to_mir(
        r#"
space Bit {
    axis bool value ∈ [false, true]
}

space Rule = Bit → Bit

space Config {
    axis point<Rule> rule ∈ Rule
}

fn demo() {
    let point<Config> cfg ← point<Config> { rule ← Rule[0] }
    let unsigned ord ← Config.ordinal(cfg)
    assert ord ≡ 0
}
"#,
        crate::lower::MirLoweringOptions::default(),
    )
    .expect_err("Config.ordinal(cfg) with mapping coordinate axis must decline for #4415");
    assert!(
        format!("{ordinal_err:?}").contains("mapping coordinate axis position")
            || format!("{ordinal_err:?}").contains("space point query requires a concrete dense layout"),
        "unexpected ordinal error: {ordinal_err:?}"
    );
}
