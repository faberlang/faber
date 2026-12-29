//! Imported AIR unroll facts survive local-def rehoming into the caller graph.

use std::collections::{BTreeSet, HashSet};
use std::path::PathBuf;

use radix_module::air::AirOriginRole;

use super::super::super::{Config, ModuleId};

const PROVIDER: &str = r#"+++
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
"#;

const CALLER: &str = r#"+++
locale = "en"
+++
import from "./util" util

@ radix { lane = "air" }
@ radix backward "wrap_backward"
@ public
fn wrap(tensor<f32, [2, 2]> x) → tensor<f32, [2, 2]> {
    mut tensor<f32, [2, 2]> acc ← copy x
    for range 0‥2 let i {
        let signed k ← i * 2 + 1
        acc ← acc + x
    }
    return util.accumulate(acc)
}
"#;

fn write_package(dir: &std::path::Path) -> PathBuf {
    let src = dir.join("src");
    std::fs::create_dir_all(&src).expect("create package src");
    std::fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"air-import-origins\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n",
    )
    .expect("write faber.toml");
    std::fs::write(src.join("util.fab"), PROVIDER).expect("write util.fab");
    std::fs::write(src.join("main.fab"), CALLER).expect("write main.fab");
    src.join("main.fab")
}

#[test]
fn air_lower_materializes_resolved_constructor_fields() {
    let dir = crate::test_support::test_temp_dir("air-import-constructor-fields");
    let entry = write_package(dir.as_ref());
    std::fs::write(
        dir.as_ref().join("src/util.fab"),
        r#"+++
locale = "en"
+++
class Spot { mut f32 x }
@ radix { lane = "air" }
@ public
fn make() → f32 {
    let Spot s ← Spot { x = 0.1 }
    return s.x
}
"#,
    )
    .unwrap();
    std::fs::write(
        &entry,
        r#"+++
locale = "en"
+++
import from "./util" util
@ radix { lane = "air" }
@ radix backward "wrap_backward"
@ public
fn wrap() → f32 { return util.make() }
"#,
    )
    .unwrap();
    let seams = crate::test_support::test_mir_seams();
    let target = (seams.executed_lane_target)(&Config::default(), &entry)
        .map_err(|diag| vec![*diag])
        .expect("target");
    let mut config = Config::default().with_target(target);
    config.keep_authored_constants = true;
    let (mut package, mut cache) =
        crate::analyze::analyze_package_retaining_library_cache(&config, &entry, &seams.analysis)
            .expect("analysis");
    let resolver = package.library_resolver.clone();
    let links = crate::mir::link::local_namespace_call_targets(
        &package,
        crate::mir::PackageMirConsumer::Interpreted,
        &resolver,
        &mut cache,
        None,
    )
    .expect("links");
    let entry_id = package.entry.clone().unwrap();
    crate::mir::link::rewrite_unit_namespace_calls(
        package.nodes.get_mut(&entry_id).unwrap(),
        &links.calls,
        &links.data_member_targets,
        &links.namespaces,
        &links.method_targets,
    )
    .unwrap();
    let entry_path = package.nodes[&entry_id].path.clone();
    let entry_interface = package.nodes[&entry_id].file_interface.clone();
    let others: std::collections::BTreeMap<ModuleId, _> = package
        .nodes
        .iter()
        .filter(|(id, _)| **id != entry_id)
        .map(|(id, node)| (id.clone(), node.clone()))
        .collect();
    let mut source_rewrites = links.sources.clone();
    let mut next_synthetic = links.next_synthetic;
    let mut plan = super::collect_air_import_plan(
        &entry_path,
        &package.nodes[&entry_id].analysis,
        &entry_interface,
        &others,
        &links,
        &resolver,
        &mut cache,
        &mut source_rewrites,
        &mut next_synthetic,
    );
    let caller = &mut package.nodes.get_mut(&entry_id).unwrap().analysis;
    // Distinct provider and caller predicates at the identical span must not silently collide.
    // Keep this probe separate from the original caller so the existing origin proof remains intact.
    let target = plan.targets_by_caller[&entry_path][0].clone();
    let provider_predicate =
        radix_types::SpacePredicateExpr::Value(radix_types::SpaceAxisValue::Int(1));
    let caller_predicate =
        radix_types::SpacePredicateExpr::Value(radix_types::SpaceAxisValue::Int(99));
    assert_ne!(provider_predicate, caller_predicate);
    let (original_return, original_provider_refinement) = {
        let provider = plan.providers.get_mut(&target.provider_path).unwrap();
        let prev_refinement = provider.analysis.types.space_refinement((7, 9)).cloned();
        provider
            .analysis
            .types
            .register_space_refinement((7, 9), provider_predicate.clone());
        let point = provider
            .analysis
            .types
            .point(radix_types::SpaceRef::Refine {
                base: Box::new(radix_types::SpaceRef::Named(radix_types::DefId(4100))),
                span: (7, 9),
            });
        let item = provider
            .analysis
            .hir
            .items
            .iter_mut()
            .find(|item| item.def_id == target.provider_def)
            .unwrap();
        let radix_module::hir::HirItemKind::Function(function) = &mut item.kind else {
            panic!("provider function")
        };
        (function.ret_ty.replace(point), prev_refinement)
    };
    let mut collision_caller = caller.clone();
    collision_caller
        .types
        .register_space_refinement((7, 9), caller_predicate.clone());
    assert_eq!(
        plan.providers[&target.provider_path]
            .analysis
            .types
            .space_refinement((7, 9)),
        Some(&provider_predicate)
    );
    assert_eq!(
        collision_caller.types.space_refinement((7, 9)),
        Some(&caller_predicate)
    );
    let error =
        super::materialize_for_caller(&entry_path, &mut collision_caller, &plan, &source_rewrites)
            .expect_err("unmapped refined point must refuse");
    assert!(error.contains("refined point without a checked refinement mapping"));
    {
        let provider = plan.providers.get_mut(&target.provider_path).unwrap();
        if let Some(prev) = original_provider_refinement {
            provider
                .analysis
                .types
                .register_space_refinement((7, 9), prev);
        }
        let item = provider
            .analysis
            .hir
            .items
            .iter_mut()
            .find(|item| item.def_id == target.provider_def)
            .unwrap();
        let radix_module::hir::HirItemKind::Function(function) = &mut item.kind else {
            panic!("provider function")
        };
        function.ret_ty = original_return;
    }
    let imported =
        super::materialize_for_caller(&entry_path, caller, &plan, &source_rewrites).unwrap();
    assert_eq!(imported.len(), 1);
    let air = radix_module::air::lower_program_with_imports(
        &caller.hir,
        &caller.radix_lanes,
        &caller.interner,
        &caller.types,
        &imported,
    )
    .expect("air");
    let function = air
        .functions
        .iter()
        .find(|f| caller.interner.resolve(f.name) == "make")
        .expect("provider");
    use radix_module::air::{AirExpr, AirLiteral};
    let bindings = &function.body.bindings;
    let exact = bindings.iter().find(|b| matches!(b.expr, AirExpr::Literal(AirLiteral::ExactDec(text)) if caller.interner.resolve(text) == "0.1")).expect("exact");
    let mats: Vec<_> = bindings
        .iter()
        .filter(|b| matches!(b.expr, AirExpr::Materialize { .. }))
        .collect();
    assert_eq!(
        mats.len(),
        1,
        "only construction materializes: {bindings:?}"
    );
    assert!(
        matches!(mats[0].expr, AirExpr::Materialize { width: radix_module::semantic::NumericWidth::F32, value } if value == exact.value)
    );
    assert!(bindings.iter().any(|b| matches!(&b.expr, AirExpr::Struct { fields, .. } if fields.len() == 1 && fields[0].value == mats[0].value)));
    assert!(
        bindings
            .iter()
            .any(|b| matches!(b.expr, AirExpr::Field { .. }))
    );
}

fn unroll_iters(function: &radix_module::air::AirFunction) -> BTreeSet<u32> {
    function
        .body
        .bindings
        .iter()
        .filter_map(|binding| match binding.role {
            AirOriginRole::Unroll { iter, .. } => Some(iter),
            _ => None,
        })
        .collect()
}

fn unroll_spans(function: &radix_module::air::AirFunction) -> BTreeSet<u32> {
    function
        .body
        .bindings
        .iter()
        .filter_map(|binding| match binding.role {
            AirOriginRole::Unroll {
                loop_span_start, ..
            } => Some(loop_span_start),
            _ => None,
        })
        .collect()
}

#[test]
fn air_import_preserves_unroll_origins() {
    let dir = crate::test_support::test_temp_dir("air-import-origins");
    let entry = write_package(dir.as_ref());
    let seams = crate::test_support::test_mir_seams();
    let target = (seams.executed_lane_target)(&Config::default(), &entry)
        .map_err(|diag| vec![*diag])
        .expect("resolve executed lane target");
    let config = Config::default().with_target(target);
    let (mut package, mut cache) =
        crate::analyze::analyze_package_retaining_library_cache(&config, &entry, &seams.analysis)
            .expect("package must analyze");
    let resolver = package.library_resolver.clone();
    let links = crate::mir::link::local_namespace_call_targets(
        &package,
        crate::mir::PackageMirConsumer::Interpreted,
        &resolver,
        &mut cache,
        None,
    )
    .expect("namespace link planning must succeed");
    let entry_id = package.entry.clone().expect("entry node");
    crate::mir::link::rewrite_unit_namespace_calls(
        package.nodes.get_mut(&entry_id).expect("entry"),
        &links.calls,
        &links.data_member_targets,
        &links.namespaces,
        &links.method_targets,
    )
    .expect("namespace rewrite");
    let entry_path = package.nodes[&entry_id].path.clone();
    let entry_interface = package.nodes[&entry_id].file_interface.clone();
    let others: std::collections::BTreeMap<ModuleId, _> = package
        .nodes
        .iter()
        .filter(|(id, _)| **id != entry_id)
        .map(|(id, node)| (id.clone(), node.clone()))
        .collect();
    let mut source_rewrites = links.sources.clone();
    let mut next_synthetic = links.next_synthetic;
    let plan = super::collect_air_import_plan(
        &entry_path,
        &package.nodes[&entry_id].analysis,
        &entry_interface,
        &others,
        &links,
        &resolver,
        &mut cache,
        &mut source_rewrites,
        &mut next_synthetic,
    );
    let targets = plan
        .targets_by_caller
        .get(&entry_path)
        .expect("caller imports accumulate");
    assert_eq!(targets.len(), 1, "one concrete provider");
    let provider = plan.providers.values().next().expect("provider snapshot");
    let provider_facts = &provider.analysis.air_forward_origins;
    let provider_span = provider_facts
        .unroll_bindings
        .values()
        .next()
        .expect("provider unroll row")
        .loop_span_start;
    let provider_iters: BTreeSet<u32> = provider_facts
        .unroll_bindings
        .values()
        .map(|row| row.iter)
        .collect();
    assert_eq!(provider_iters, (0..=3).collect::<BTreeSet<_>>());

    let caller = &mut package.nodes.get_mut(&entry_id).expect("entry").analysis;
    let caller_before = caller.air_forward_origins.clone();
    let overlap: HashSet<_> = caller_before
        .unroll_bindings
        .keys()
        .copied()
        .filter(|id| provider_facts.unroll_of(*id).is_some())
        .collect();
    assert!(
        !overlap.is_empty(),
        "provider and caller unroll DefIds overlap before rehoming"
    );
    let caller_iters: BTreeSet<u32> = caller_before
        .unroll_bindings
        .values()
        .map(|row| row.iter)
        .collect();
    assert_eq!(caller_iters, (0..=1).collect::<BTreeSet<_>>());

    let imported =
        super::materialize_for_caller(&entry_path, caller, &plan, &source_rewrites).unwrap();
    assert_eq!(
        caller.air_forward_origins, caller_before,
        "rehoming must not rewrite the caller's origin table"
    );
    assert_eq!(imported.len(), 1);
    let imported_keys: HashSet<_> = imported[0]
        .origins
        .unroll_bindings
        .keys()
        .copied()
        .collect();
    assert!(
        imported_keys.is_disjoint(&caller_before.unroll_bindings.keys().copied().collect()),
        "fresh locals must not reuse caller unroll DefIds"
    );
    let projected: BTreeSet<u32> = imported[0]
        .origins
        .unroll_bindings
        .values()
        .map(|row| row.iter)
        .collect();
    assert_eq!(projected, (0..=3).collect::<BTreeSet<_>>());
    assert!(
        imported[0]
            .origins
            .unroll_bindings
            .values()
            .all(|row| row.loop_span_start == provider_span)
    );

    let air = radix_module::air::lower_program_with_origins_and_imports(
        &caller.hir,
        &caller.radix_lanes,
        &caller.interner,
        &caller.types,
        &caller.air_forward_origins,
        &imported,
    )
    .expect("combined AIR lowering");

    let named = |name: &str| {
        air.functions
            .iter()
            .find(|function| caller.interner.resolve(function.name) == name)
            .unwrap_or_else(|| panic!("missing AIR function {name}"))
    };
    let accumulated = named("accumulate");
    assert_eq!(unroll_iters(accumulated), (0..=3).collect::<BTreeSet<_>>());
    assert_eq!(unroll_spans(accumulated), BTreeSet::from([provider_span]));
    assert!(
        accumulated
            .body
            .bindings
            .iter()
            .any(|binding| binding.role.is_primal()),
        "path aliases must leave a primal binding in the imported body"
    );
    let wrapped = named("wrap");
    assert_eq!(unroll_iters(wrapped), (0..=1).collect::<BTreeSet<_>>());
    assert!(
        wrapped
            .body
            .bindings
            .iter()
            .any(|binding| binding.role.is_primal()),
        "the caller's pre-loop binding stays primal"
    );
}

#[test]
fn cross_package_ad_uses_air_forward_and_synthesizes_companions() {
    use radix_mir::{MirCallee, MirStatementKind, MirUnOp, MirValueKind};
    let case =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/cross-package-ad");
    let config = Config::default().with_library_home(case.join("libhome"));
    crate::mir::driver::with_prepared_package_mir_with_cli_mode_and_consumer(
        &config,
        &case.join("src/main.fab"),
        &[],
        crate::mir::CliPlanningMode::Parsed,
        crate::mir::PackageMirConsumer::Interpreted,
        &crate::test_support::test_mir_seams(),
        |_, lowered| {
            let program = lowered.validated.program();
            let named = |name: &str| program.functions.iter().find(|f| f.name.is_some_and(|n| lowered.interner.resolve(n) == name)).unwrap_or_else(|| panic!("missing {name}"));
            let gelu = named("gelu_layer");
            assert!(gelu.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind,
                MirStatementKind::Assign { value, .. } if matches!(value.kind, MirValueKind::Unary { op: MirUnOp::Gelu, .. })
            )), "imported gelu must use the AIR forward body");
            let backward = named("mlp_loss_backward");
            let callees: Vec<_> = backward.blocks.iter().flat_map(|b| &b.statements).filter_map(|s| match &s.kind {
                MirStatementKind::Call { callee: MirCallee::Function(id), .. } => Some(*id),
                _ => None,
            }).collect();
            let companions: Vec<_> = program.functions.iter().filter(|f| f.name.is_some_and(|n| lowered.interner.resolve(n).starts_with("__backward_callee_"))).collect();
            assert_eq!(companions.len(), 2, "both imported layers need distinct companions");
            assert!(companions.iter().all(|f| callees.contains(&f.id)), "the backward caller must reach both companions");
            assert_ne!(companions[0].source, companions[1].source);
            Ok(())
        },
    ).expect("cross-package AIR lowering");
}
