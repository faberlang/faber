//! Unit tests for call-site instance rewriting and instance-plan origin merging.

use super::*;
use radix_module::hir::{HirExpression, HirExpressionKind, HirId};
use radix_module::lexer::{Interner, Span};

/// One `Call(Path(callee))` expression with the given identity and span.
fn path_call(id: u32, callee: DefId, type_args: Vec<TypeId>, span: Span) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(id + 100),
                kind: HirExpressionKind::Path(callee),
                ty: None,
                span,
            }),
            type_args,
            Vec::new(),
            None,
        ),
        ty: None,
        span,
    }
}

/// The sibling util module for the origin-merge regression: a plain AIR
/// function with an unrolled range loop plus a generic AIR template whose
/// body carries its own loop.
const ORIGIN_MERGE_UTIL: &str = r#"+++
locale = "en"
+++

@ radix { lane = "air" }
@ public
fn accumulate(tensor<f32, [2, 2]> x) → tensor<f32, [2, 2]> {
    mut tensor<f32, [2, 2]> acc ← copy x
    for range 0‥4 let i {
        let signed k ← i * 2 + 1
        acc ← acc + x
    }
    return acc
}

@ radix { lane = "air" }
@ public
fn scale<size N>(tensor<f32, [N]> x) → tensor<f32, [N]> {
    mut tensor<f32, [N]> acc ← copy x
    for range 0‥3 let i {
        let signed k ← i * 2 + 1
        acc ← acc + x
    }
    return acc
}
"#;

/// The entry module calling both AIR functions across the sibling boundary.
const ORIGIN_MERGE_MAIN: &str = r#"+++
locale = "en"
+++
import from "./util" util

main {
    let tensor<f32, [2, 2]> m ← [[1.0, 2.0], [3.0, 4.0]] ↦ tensor<f32, [2, 2]>
    let tensor<f32, [4]> v ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    let tensor<f32, [2, 2]> r ← util.accumulate(m)
    let tensor<f32, [4]> s ← util.scale(v)
    print r[[0, 0]]
    print s[[1]]
}
"#;

/// Write the origin-merge fixture package, returning the entry path.
fn write_origin_merge_package(dir: &std::path::Path) -> PathBuf {
    let src = dir.join("src");
    std::fs::create_dir_all(&src).expect("create package src");
    std::fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"air-origin-merge\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n",
    )
    .expect("write faber.toml");
    std::fs::write(src.join("util.fab"), ORIGIN_MERGE_UTIL).expect("write util.fab");
    std::fs::write(src.join("main.fab"), ORIGIN_MERGE_MAIN).expect("write main.fab");
    src.join("main.fab")
}

/// Unroll rows grouped by their loop span start, as sorted iteration sets.
fn origin_iters_per_loop(
    rows: &HashMap<DefId, radix_types::AirUnrollOrigin>,
) -> BTreeMap<u32, std::collections::BTreeSet<u32>> {
    let mut loops: BTreeMap<u32, std::collections::BTreeSet<u32>> = BTreeMap::new();
    for origin in rows.values() {
        loops
            .entry(origin.loop_span_start)
            .or_default()
            .insert(origin.iter);
    }
    loops
}

/// Sorted iteration set for one inclusive range.
fn iters(range: std::ops::RangeInclusive<u32>) -> std::collections::BTreeSet<u32> {
    range.collect()
}

#[test]
fn same_span_calls_retarget_only_the_planned_call_id() {
    let unit_path = PathBuf::from("/pkg/main.fab");
    let old_target = DefId(7);
    let planned_target = DefId(9);
    let span = Span { start: 40, end: 60 };
    let mut planned = path_call(1, old_target, vec![TypeId(0)], span);
    let mut unplanned = path_call(2, old_target, vec![TypeId(0)], span);

    let mut targets = HashMap::new();
    targets.insert(
        (unit_path.clone(), None, HirId(1), old_target),
        PlannedInstanceCall {
            target: planned_target,
            has_residual_size_params: false,
        },
    );
    let types = radix_types::TypeTable::new();
    let interner = Interner::new();
    let mut rewriter = InstanceCallRewriter {
        unit_path: &unit_path,
        current_function: None,
        targets: &targets,
        types: &types,
        interner: &interner,
        rewritten_rows: Vec::new(),
    };
    rewriter.visit_expr_mut(&mut planned);
    rewriter.visit_expr_mut(&mut unplanned);

    let HirExpressionKind::Call(callee, type_args, _, _) = planned.kind else {
        panic!("the planned call must stay a call");
    };
    assert_eq!(callee.kind, HirExpressionKind::Path(planned_target));
    assert!(
        type_args.is_empty(),
        "consumed explicit generic arguments must be filtered"
    );

    let HirExpressionKind::Call(callee, type_args, _, _) = unplanned.kind else {
        panic!("the unplanned call must stay a call");
    };
    assert_eq!(
        callee.kind,
        HirExpressionKind::Path(old_target),
        "an identical span must not retarget an unplanned call"
    );
    assert_eq!(
        type_args,
        vec![TypeId(0)],
        "an unplanned call keeps its explicit generic arguments"
    );
}

/// Regression: instance planning must merge the concrete gates' fresh unroll
/// origins into the analysis table instead of replacing it, so a plain AIR
/// function's semantic-pass unroll rows survive alongside the generic AIR
/// instance's own lanes.
///
/// The generic `scale` call crosses the sibling-module boundary, so the
/// semantic pass cannot specialize it: the planner materializes the instance
/// in the provider unit and re-runs the unroll gate over an analysis whose
/// plain function was already unrolled there. With the pre-fix assignment the
/// plain function's rows were dropped.
#[test]
fn planning_merges_gate_unroll_origins_with_semantic_pass_rows() {
    let dir = crate::test_support::test_temp_dir("air-origin-merge");
    let entry = write_origin_merge_package(dir.as_ref());
    let seams = crate::test_support::test_mir_seams();
    // The interpreted driver resolves the execution target through this seam
    // before analysis; the same effective config must reach planning.
    let target = (seams.executed_lane_target)(&Config::default(), &entry)
        .map_err(|diag| vec![*diag])
        .expect("resolve executed lane target");
    let config = Config::default().with_target(target);
    let (mut package, mut cache) =
        crate::analyze::analyze_package_retaining_library_cache(&config, &entry, &seams.analysis)
            .expect("package must analyze");

    let entry_id = package.entry.clone().expect("entry node");
    let unit_id = package
        .nodes
        .keys()
        .find(|id| **id != entry_id)
        .expect("sibling util unit")
        .clone();
    let before = package.nodes[&unit_id]
        .analysis
        .air_forward_origins
        .unroll_bindings
        .clone();
    let before_loops = origin_iters_per_loop(&before);
    assert_eq!(
        before_loops.len(),
        1,
        "the plain AIR function's loop must be the only pre-planning unroll group: {before_loops:?}"
    );
    assert_eq!(
        before_loops.values().next(),
        Some(&iters(0..=3)),
        "the plain function's lanes must cover iterations 0..4: {before_loops:?}"
    );

    let resolver = package.library_resolver.clone();
    let mut links = crate::mir::link::local_namespace_call_targets(
        &package,
        crate::mir::PackageMirConsumer::Interpreted,
        &resolver,
        &mut cache,
        None,
    )
    .expect("namespace link planning must succeed");
    super::plan_package_instances(&mut package, &mut links, &config, &resolver, &mut cache)
        .expect("instance planning must succeed");
    assert!(
        !links.air_calls.is_empty(),
        "the generic AIR call must be planned, not silently dropped"
    );

    let after = &package.nodes[&unit_id].analysis.air_forward_origins;
    for (def_id, origin) in &before {
        assert_eq!(
            after.unroll_of(*def_id),
            Some(*origin),
            "planning dropped the semantic-pass unroll row for {def_id:?}; the gate must merge origins, not assign them"
        );
    }
    let after_loops = origin_iters_per_loop(&after.unroll_bindings);
    let plain_span = *before_loops.keys().next().expect("plain loop span");
    assert_eq!(
        after_loops.get(&plain_span),
        Some(&iters(0..=3)),
        "the plain function's lanes must keep distinct iterations 0..4 after planning: {after_loops:?}"
    );
    let instance_loops: Vec<_> = after_loops
        .iter()
        .filter(|(span, _)| **span != plain_span)
        .collect();
    assert_eq!(
        instance_loops.len(),
        1,
        "the planned instance's loop must add one unroll group: {after_loops:?}"
    );
    assert_eq!(
        instance_loops[0].1,
        &iters(0..=2),
        "the instance's lanes must cover distinct iterations 0..3: {after_loops:?}"
    );
}

#[test]
fn repeated_imported_generic_calls_share_concrete_caller_arenas() {
    let dir = crate::test_support::test_temp_dir("air-shared-caller");
    let entry = write_origin_merge_package(dir.as_ref());
    let calls = (0..8)
        .map(|i| format!("    let tensor<f32, [4]> s{i} ← util.scale(v)\n"))
        .collect::<String>();
    let source = ORIGIN_MERGE_MAIN
        .replace("main {", r#"class Bank<size A, size B, size C, size D, size E, size F, size G, size H, size I, size J> {
    mut list<tensor<f32, [A, B]>> ab
    mut list<tensor<f32, [C, D]>> cd
    mut list<tensor<f32, [E, F]>> ef
    mut list<tensor<f32, [G, H]>> gh
    mut list<tensor<f32, [I, J]>> ij
}

main {
    let Bank<size 2, size 3, size 4, size 5, size 6, size 7, size 8, size 9, size 10, size 11> bank ← Bank<size 2, size 3, size 4, size 5, size 6, size 7, size 8, size 9, size 10, size 11> {
        ab = empty, cd = empty, ef = empty, gh = empty, ij = empty
    }
    let list<tensor<f32, [10, 11]>> scales ← bank.ij
    print scales.length()"#)
        .replace("    let tensor<f32, [4]> s ← util.scale(v)\n", &calls)
        .replace("print s[[1]]", "print s0[[1]]");
    std::fs::write(&entry, source).unwrap();
    let seams = crate::test_support::test_mir_seams();
    let target = (seams.executed_lane_target)(&Config::default(), &entry).unwrap();
    let config = Config::default().with_target(target);
    let (mut package, mut cache) =
        crate::analyze::analyze_package_retaining_library_cache(&config, &entry, &seams.analysis)
            .expect("analyze package");
    let resolver = package.library_resolver.clone();
    let mut links = crate::mir::link::local_namespace_call_targets(
        &package,
        crate::mir::PackageMirConsumer::Interpreted,
        &resolver,
        &mut cache,
        None,
    )
    .expect("link namespace calls");
    let calls = discover_calls(&package, &links, &resolver, &mut cache, false);
    assert_eq!(calls.len(), 8);
    for call in &calls[1..] {
        assert!(std::sync::Arc::ptr_eq(
            &calls[0].caller_types,
            &call.caller_types
        ));
        assert!(std::sync::Arc::ptr_eq(
            &calls[0].caller_interner,
            &call.caller_interner
        ));
    }
    plan_package_instances(&mut package, &mut links, &config, &resolver, &mut cache)
        .expect("specialize all calls");
    assert_eq!(links.air_calls.len(), 8);
}

#[test]
fn cross_module_numeric_helper_corpus_emits() {
    let entry = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/monomorphization/cross-module-numeric-helper/main.fab");
    let config = Config::default().with_target(radix_module::codegen::Target::MirClif);
    crate::mir::with_check_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let types = lowered.validated.validation().types.as_table();
            let entry_id =
                radix_mir::MirNames::new(lowered.validated.program(), types, &lowered.interner)
                    .explicit_entry_function()
                    .unwrap()
                    .id;
            let route = radix_mir_clif::capability::DeviceRoute::default();
            let result = radix_mir_clif::emit_jit_function(
                &lowered.validated,
                &lowered.interner,
                &[],
                Some(&route),
                entry_id,
            );
            let error = result.err().expect("empty runtime must be refused");
            assert!(
                error.category == "clif-subset",
                "unexpected codegen refusal: {error:?}"
            );
        },
    )
    .unwrap_or_else(|errors| panic!("numeric helper package must lower: {errors:?}"));
}
