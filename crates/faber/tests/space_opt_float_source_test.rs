//! End-to-end source compilation, MIR inspection, and cost-reporting tests for `#3098`.

use radix::module::mir::{
    MirBinOp, MirCallee, MirCollectionOp, MirConstant, MirFunction, MirIntrinsic, MirOperand,
    MirStatementKind, MirTerminatorKind, MirValueKind,
};
use radix_mir_lower::lower::space_opt_inspect::{
    SpaceOptAlgebraicStatus, SpaceOptDeclineCategory, SpaceOptFactorSourceKind,
    SpaceOptPlanInspection, SpaceOptRouteKind, collect_unit_space_opt_inspections,
};
use radix_mir_lower::lower::{
    HostPlanDeclineReason, HostSpaceOptSelection, MirLoweringOptions,
    collect_actual_lowering_space_opt_decisions,
};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

fn faber_binary() -> &'static str {
    env!("CARGO_BIN_EXE_faber-bare")
}

fn corpus_source_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/concept/space-opt-5-5/space-opt-5-5.fab")
}

fn find_inspections<'a>(
    inspections: &'a [SpaceOptPlanInspection],
    owner: &str,
) -> Vec<&'a SpaceOptPlanInspection> {
    inspections
        .iter()
        .filter(|item| item.owner_function == owner)
        .collect()
}

fn find_function<'a>(
    functions: &'a [MirFunction],
    interner: &radix::module::lexer::Interner,
    name: &str,
) -> &'a MirFunction {
    functions
        .iter()
        .find(|func| func.name.is_some_and(|sym| interner.resolve(sym) == name))
        .unwrap_or_else(|| panic!("missing lowered MIR function `{name}`"))
}

fn count_tensor_creates_and_max_const_int(func: &MirFunction) -> (usize, i64) {
    let mut tensor_creates = 0_usize;
    let mut max_shape_len = 0_i64;
    for block in &func.blocks {
        let mut last_construct_ints: Vec<i64> = Vec::new();
        for stmt in &block.statements {
            if let MirStatementKind::Construct { aggregate, .. } = &stmt.kind {
                last_construct_ints.clear();
                if let radix::module::mir::MirAggregateFields::Ordered(items) = &aggregate.fields {
                    for item in items {
                        if let radix::module::mir::MirAggregateItem::Operand(
                            MirOperand::Constant(MirConstant::Int(v)),
                        ) = item
                        {
                            last_construct_ints.push(*v);
                        }
                    }
                }
            }
            if let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind
                && matches!(
                    call.intrinsic,
                    MirIntrinsic::Collection(MirCollectionOp::TensorCreate)
                )
            {
                tensor_creates += 1;
                for &v in &last_construct_ints {
                    max_shape_len = max_shape_len.max(v);
                }
            }
        }
    }
    (tensor_creates, max_shape_len)
}

fn has_prefix_pruning_branch(func: &MirFunction) -> bool {
    let mut prune_locals = BTreeSet::new();
    for block in &func.blocks {
        let MirTerminatorKind::Branch {
            then_block,
            else_block,
            ..
        } = &block.terminator.kind
        else {
            continue;
        };
        if then_block == else_block {
            continue;
        }
        let has_finite_check = block.statements.iter().any(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::Assign {
                    value: radix::module::mir::MirValue {
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Sub,
                            lhs,
                            rhs,
                        },
                        ..
                    },
                    ..
                } if lhs == rhs
            )
        });
        if !has_finite_check {
            continue;
        }
        if let Some(cmp_bb) = func.blocks.iter().find(|b| b.id == *then_block) {
            let mut has_order_cmp = false;
            for stmt in &cmp_bb.statements {
                if let MirStatementKind::Assign { place, value } = &stmt.kind {
                    if let MirValueKind::Binary {
                        op: MirBinOp::Lt | MirBinOp::Gt,
                        ..
                    } = &value.kind
                    {
                        has_order_cmp = true;
                    }
                    if has_order_cmp
                        && matches!(value.kind, MirValueKind::Operand(_))
                        && let radix::module::mir::MirPlace {
                            base: radix::module::mir::MirPlaceBase::Local(local_id),
                            projections,
                        } = place
                        && projections.is_empty()
                    {
                        prune_locals.insert(*local_id);
                    }
                }
            }
        }
    }
    func.blocks.iter().any(|block| {
        matches!(
            &block.terminator.kind,
            MirTerminatorKind::Branch {
                condition: MirOperand::Place(radix::module::mir::MirPlace {
                    base: radix::module::mir::MirPlaceBase::Local(local_id),
                    projections,
                }),
                then_block,
                else_block,
            } if projections.is_empty() && then_block != else_block && prune_locals.contains(local_id)
        )
    })
}

fn has_call_to(
    func: &MirFunction,
    functions: &[MirFunction],
    interner: &radix::module::lexer::Interner,
    callee_name: &str,
) -> bool {
    let target = functions
        .iter()
        .find(|f| {
            f.name
                .is_some_and(|sym| interner.resolve(sym) == callee_name)
        })
        .map(|f| (f.id, f.source));
    let Some((target_id, target_source)) = target else {
        return false;
    };
    func.blocks.iter().any(|block| {
        block.statements.iter().any(|stmt| match &stmt.kind {
            MirStatementKind::Call {
                callee: MirCallee::Function(fid),
                ..
            } => *fid == target_id,
            MirStatementKind::Call {
                callee: MirCallee::Definition { source, .. },
                ..
            } => target_source == Some(*source),
            _ => false,
        })
    })
}

#[test]
fn space_opt_5_5_admits_dyadic_screened_replay_and_declines_unsafe_from_source() {
    let path = corpus_source_path();

    let (pkg_cfg, _) = faber_cli::package::config_with_locale(
        radix::module::codegen::Target::MirClif,
        &path,
        None,
        None,
    )
    .expect("config_with_locale for space-opt-5-5.fab");
    let analyzed_pkg = radix::program::analyze::analyze_package(
        &pkg_cfg,
        &path,
        &faber_cli::package::faber_analysis_seams(),
    )
    .expect("analyze_package space-opt-5-5.fab");
    let entry_id = analyzed_pkg.entry.expect("entry module id");
    let unit = &analyzed_pkg.nodes[&entry_id].analysis;

    let inspections = collect_unit_space_opt_inspections(unit.application_view());
    assert!(
        inspections.len() >= 24,
        "expected all reductions in space-opt-5-5.fab, found {}",
        inspections.len()
    );

    // 1. Admitted screened calibration & ambiguous-screen reductions.
    for owner in [
        "solve_calib_t1_min",
        "solve_calib_t1_max",
        "solve_calib_t1_argmin",
        "solve_calib_t1_argmax",
        "solve_calib_t2_min",
        "solve_calib_t2_max",
        "solve_calib_t2_argmin",
        "solve_calib_t2_argmax",
        "solve_close_min",
        "solve_close_max",
        "solve_close_argmin",
        "solve_close_argmax",
    ] {
        let sites = find_inspections(&inspections, owner);
        assert_eq!(sites.len(), 1, "expected 1 site in `{owner}`");
        let site = sites[0];
        assert_eq!(
            site.selected_route,
            SpaceOptRouteKind::FloatRefined,
            "{owner}"
        );
        assert_eq!(site.split_depth, Some(1), "{owner}");
        assert_eq!(site.decline_category, None, "{owner}");
        assert!(
            matches!(
                site.algebraic_legality,
                SpaceOptAlgebraicStatus::Legal {
                    source_kind: SpaceOptFactorSourceKind::FloatQuadratic,
                    ..
                }
            ),
            "{owner}: {:?}",
            site.algebraic_legality
        );
    }

    // 2. Narrow f32 intermediate store, out-of-range/non-dyadic, unsupported, and guarded declines.
    for (owner, expected_cat) in [
        (
            "solve_narrow_min",
            SpaceOptDeclineCategory::NarrowIntermediateStore,
        ),
        (
            "solve_narrow_max",
            SpaceOptDeclineCategory::NarrowIntermediateStore,
        ),
        (
            "solve_nondyadic_min",
            SpaceOptDeclineCategory::OutOfProvedRangeOrNonDyadic,
        ),
        (
            "solve_huge_min",
            SpaceOptDeclineCategory::OutOfProvedRangeOrNonDyadic,
        ),
        (
            "solve_cubic_min",
            SpaceOptDeclineCategory::UnsupportedFloatExpression,
        ),
        ("solve_div_min", SpaceOptDeclineCategory::UnprovenTrap),
        (
            "dynamic_target_min",
            SpaceOptDeclineCategory::UnsupportedFloatExpression,
        ),
    ] {
        let sites = find_inspections(&inspections, owner);
        assert_eq!(sites.len(), 1, "expected 1 site in `{owner}`");
        assert_eq!(
            sites[0].selected_route,
            SpaceOptRouteKind::Direct,
            "{owner}"
        );
        assert_eq!(sites[0].decline_category, Some(expected_cat), "{owner}");
    }

    let equal_sites = find_inspections(&inspections, "verify_equal_and_signed_zero");
    assert_eq!(
        equal_sites
            .iter()
            .filter(|s| s.selected_route == SpaceOptRouteKind::FloatRefined)
            .count(),
        4
    );
    assert_eq!(
        equal_sites
            .iter()
            .filter(|s| {
                s.selected_route == SpaceOptRouteKind::Direct
                    && matches!(
                        s.decline_category,
                        Some(
                            SpaceOptDeclineCategory::UnsupportedFloatExpression
                                | SpaceOptDeclineCategory::NonFactorizableExpression
                        )
                    )
            })
            .count(),
        2,
        "{equal_sites:?}"
    );

    let nan_sites = find_inspections(&inspections, "verify_nan_controls");
    assert_eq!(nan_sites.len(), 4, "{nan_sites:?}");
    assert!(
        nan_sites
            .iter()
            .filter(|s| s.decline_category == Some(SpaceOptDeclineCategory::NonFiniteOrSubnormal))
            .count()
            >= 2,
        "expected NaN reductions in verify_nan_controls to decline as NonFiniteOrSubnormal: {nan_sites:?}"
    );

    let guarded_sites = find_inspections(&inspections, "verify_guarded_and_empty");
    assert!(
        guarded_sites
            .iter()
            .any(|s| s.decline_category == Some(SpaceOptDeclineCategory::UnprovenTrap))
    );
    assert!(
        guarded_sites
            .iter()
            .any(|s| s.decline_category == Some(SpaceOptDeclineCategory::EmptyDomain))
    );
    let guarded_trap_sites = find_inspections(&inspections, "verify_guarded_trap");
    assert_eq!(guarded_trap_sites.len(), 1);
    assert_eq!(
        guarded_trap_sites[0].decline_category,
        Some(SpaceOptDeclineCategory::UnprovenTrap)
    );

    // 3. Inspect real lowered MIR on the unmodified on-disk corpus file.
    faber_cli::package::with_interpreted_lowered_package_mir(&pkg_cfg, &path, |lowered| {
        let program = lowered.validated.program();
        let functions = &program.functions;
        for (owner, helper_name, grid_cap) in [
            ("solve_calib_t1_min", "calib_score", 64_i64),
            ("solve_calib_t1_argmax", "calib_score", 64_i64),
            ("solve_calib_t2_min", "calib_score", 64_i64),
            ("solve_close_min", "close_score", 32_i64),
            ("solve_close_argmax", "close_score", 32_i64),
        ] {
            let func = find_function(functions, &lowered.interner, owner);
            assert!(
                has_prefix_pruning_branch(func),
                "`{owner}` must emit real prefix-pruning conditional branches"
            );
            assert!(
                has_call_to(func, functions, &lowered.interner, helper_name),
                "`{owner}` must replay the original `{helper_name}` objective body"
            );
            let (tensor_creates, max_int) = count_tensor_creates_and_max_const_int(func);
            assert!(
                (1..=2).contains(&tensor_creates),
                "`{owner}` must allocate only tiny factor/row-extrema buffers (<= 2), got {tensor_creates}"
            );
            assert!(
                max_int < grid_cap,
                "`{owner}` buffer bound {max_int} must remain strictly below full-grid capacity {grid_cap}"
            );
        }

        for declined_owner in [
            "solve_narrow_min",
            "solve_nondyadic_min",
            "solve_huge_min",
            "solve_cubic_min",
            "solve_div_min",
            "dynamic_target_min",
            "verify_nan_controls",
            "verify_guarded_trap",
        ] {
            let func = find_function(functions, &lowered.interner, declined_owner);
            let (tensor_creates, _) = count_tensor_creates_and_max_const_int(func);
            assert_eq!(
                tensor_creates, 0,
                "declined `{declined_owner}` must lower to ordinary direct MIR without factor buffers"
            );
        }
    })
    .expect("with_interpreted_lowered_package_mir succeeds on space-opt-5-5.fab");

    // 4. Verify collect_actual_lowering_space_opt_decisions == collect_unit_space_opt_inspections
    //    directly on unmodified on-disk space-opt-5-5.fab.
    let decisions_run1 = collect_actual_lowering_space_opt_decisions(
        unit.application_view(),
        MirLoweringOptions::default(),
    )
    .expect("actual lowering space_opt decisions");
    let decisions_run2 = collect_actual_lowering_space_opt_decisions(
        unit.application_view(),
        MirLoweringOptions::default(),
    )
    .expect("deterministic repeat actual lowering");
    assert_eq!(decisions_run1, decisions_run2);
    assert_eq!(inspections.len(), decisions_run1.len());

    let mut screened_owners = BTreeSet::new();
    for (inspection, (owner, decision)) in inspections.iter().zip(&decisions_run1) {
        assert_eq!(owner, &inspection.owner_function);
        assert_eq!(decision.reduction_expr_id, inspection.reduction_hir_id);
        match &decision.selection {
            HostSpaceOptSelection::FloatRefined {
                split_depth,
                screened,
                screen_scale_exp,
            } => {
                assert_eq!(inspection.selected_route, SpaceOptRouteKind::FloatRefined);
                assert_eq!(inspection.split_depth, Some(*split_depth));
                assert_eq!(inspection.decline_category, None);
                if *screened {
                    assert_eq!(*screen_scale_exp, Some(0));
                    screened_owners.insert(owner.clone());
                }
            }
            HostSpaceOptSelection::Direct { reason } => {
                assert_eq!(inspection.selected_route, SpaceOptRouteKind::Direct);
                assert!(inspection.decline_category.is_some());
                if owner == "solve_narrow_min" || owner == "solve_narrow_max" {
                    assert!(
                        format!("{reason:?}").contains("NarrowIntermediateStore"),
                        "{owner}: {reason:?}"
                    );
                }
                if owner == "solve_nondyadic_min" || owner == "solve_huge_min" {
                    assert!(
                        format!("{reason:?}").contains("OutOfProvedRangeOrNonDyadic"),
                        "{owner}: {reason:?}"
                    );
                }
                if owner == "solve_cubic_min" || owner == "dynamic_target_min" {
                    assert!(
                        format!("{reason:?}").contains("UnsupportedExpression"),
                        "{owner}: {reason:?}"
                    );
                }
                if owner == "solve_div_min" {
                    assert!(
                        matches!(reason, HostPlanDeclineReason::SafetyNotSpeculatable),
                        "{owner}: {reason:?}"
                    );
                }
                assert!(
                    !matches!(reason, HostPlanDeclineReason::DeviceTarget),
                    "host test must not hit DeviceTarget"
                );
            }
            other => panic!("unexpected integer selection on float fixture: {other:?}"),
        }
    }

    for expected_screened in [
        "solve_calib_t1_min",
        "solve_calib_t2_min",
        "solve_close_min",
        "solve_close_argmax",
    ] {
        assert!(
            screened_owners.contains(expected_screened),
            "expected `{expected_screened}` to select screened FloatRefined with scale_exp=0; got {screened_owners:?}"
        );
    }

    // 5. Run `faber-bare cost` (human + --json) directly on unmodified on-disk space-opt-5-5.fab.
    let human_out = Command::new(faber_binary())
        .arg("cost")
        .arg(&path)
        .output()
        .expect("run faber-bare cost");
    let human_stdout = String::from_utf8_lossy(&human_out.stdout);
    let human_stderr = String::from_utf8_lossy(&human_out.stderr);
    assert!(
        human_out.status.success(),
        "faber-bare cost failed:\nstdout:\n{human_stdout}\nstderr:\n{human_stderr}"
    );
    assert!(
        human_stdout.contains("route=float-refined"),
        "{human_stdout}"
    );
    assert!(
        human_stdout.contains("decline=narrow-intermediate-store"),
        "{human_stdout}"
    );
    assert!(
        human_stdout.contains("decline=out-of-proved-range-or-non-dyadic"),
        "{human_stdout}"
    );
    assert!(
        human_stdout.contains("decline=unsupported-float-expression"),
        "{human_stdout}"
    );
    assert!(
        human_stdout.contains("decline=non-finite-or-subnormal"),
        "{human_stdout}"
    );

    let json_out = Command::new(faber_binary())
        .args(["cost", "--json"])
        .arg(&path)
        .output()
        .expect("run faber-bare cost --json");
    assert!(json_out.status.success());
    let payload: Value = serde_json::from_slice(&json_out.stdout).expect("parse cost json output");
    let sites = payload["space_optimizations"]
        .as_array()
        .expect("space_optimizations array");
    assert_eq!(sites.len(), inspections.len());

    // 6. Verify end-to-end execution parity under normal and `--deterministic` modes.
    let run_normal = Command::new(faber_binary())
        .args(["run", "--target", "clif-jit"])
        .arg(&path)
        .output()
        .expect("run faber-bare clif-jit");
    assert!(
        run_normal.status.success(),
        "normal run failed:\n{}",
        String::from_utf8_lossy(&run_normal.stderr)
    );
    let run_det = Command::new(faber_binary())
        .args(["run", "--target", "clif-jit", "--deterministic"])
        .arg(&path)
        .output()
        .expect("run faber-bare clif-jit --deterministic");
    assert!(
        run_det.status.success(),
        "deterministic run failed:\n{}",
        String::from_utf8_lossy(&run_det.stderr)
    );
    assert_eq!(run_normal.stdout, run_det.stdout);
}
