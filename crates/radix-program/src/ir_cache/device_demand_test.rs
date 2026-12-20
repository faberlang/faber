//! End-to-end tests for caller-driven device demand tracking and conservative invalidation (G3, #347).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use radix_module::codegen::Target;
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::{Config, DeviceMode};
use radix_module::hir::HirItemKind;
use radix_module::hir::visit::{HirVisitor, walk_expr};
use radix_module::hir::{HirExpression, HirExpressionKind};
use radix_module::locale::{LocalePack, workspace_locale_pack_path};
use radix_types::NumericWidth;

use super::{
    DEVICE_DEMAND_SCHEMA_VERSION, DemandEvidenceState, DemandFallbackReason, DemandTargetExport,
    DeviceDemandPolicyProfile, DeviceDemandReuseVerdict, DeviceDemandSnapshot, ProviderCloneAction,
    capture_device_demand_snapshot, extract_module_demand_summary, plan_device_demand_invalidation,
    reconcile_with_clean_qualification,
};
use crate::analyze::{AnalysisSeams, AnalyzedProgram, ModuleId, analyze_package};
use crate::discovery::PackageSpec;
use crate::ir_cache::{LogicalModuleId, Sha256Hex};
use crate::library::LibraryResolver;
use crate::qualify::qualify_program_with_report;

fn test_seams() -> AnalysisSeams {
    fn locale_loader(
        _input: &Path,
        _locale: Option<&str>,
    ) -> Result<Option<LocalePack>, Box<Diagnostic>> {
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en"))
            .expect("load English locale pack");
        Ok(Some(pack))
    }
    fn accept_manifest(_spec: &PackageSpec) -> Result<(), Box<Diagnostic>> {
        Ok(())
    }
    fn empty_resolver(
        _config: &Config,
        _package_root: &Path,
    ) -> Result<LibraryResolver, Vec<Diagnostic>> {
        Ok(LibraryResolver::with_optional_home(None))
    }
    AnalysisSeams {
        locale_loader,
        manifest_validator: accept_manifest,
        resolver_for_package: empty_resolver,
    }
}

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en pack")
}

fn neutral_config() -> Config {
    Config::default()
        .with_target(Target::HirFhir)
        .with_locale_pack(en_pack())
}

fn clif_config() -> Config {
    Config::default()
        .with_target(Target::MirClif)
        .with_locale_pack(en_pack())
}

fn write_package(root: &Path, name: &str, files: &[(&str, &str)]) {
    let manifest = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n[paths]\nentry = \"src/main.fab\"\n[locale]\nlocale = \"en\"\n"
    );
    std::fs::write(root.join("faber.toml"), manifest).expect("write faber.toml");
    std::fs::create_dir_all(root.join("src")).expect("mkdir src");
    for (rel, body) in files {
        let full = root.join(rel);
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent).expect("mkdir parent");
        }
        std::fs::write(full, body).expect("write source");
    }
}

fn analyze_and_qualify(
    root: &Path,
    entry_rel: &str,
    qualify_cfg: &Config,
) -> (
    AnalyzedProgram,
    DeviceDemandSnapshot,
    Result<(), Vec<Diagnostic>>,
) {
    let mut program = analyze_package(&neutral_config(), &root.join(entry_rel), &test_seams())
        .expect("analyze package");
    assert!(
        program.diagnostics.iter().all(|d| !d.is_error()),
        "unexpected analysis diagnostics: {:?}",
        program.diagnostics
    );
    let (report, result) = qualify_program_with_report(&mut program, qualify_cfg);
    let snapshot = capture_device_demand_snapshot(&program, qualify_cfg, &report)
        .expect("capture device demand snapshot");
    (program, snapshot, result)
}

fn logical_for_rel(snapshot: &DeviceDemandSnapshot, rel: &str) -> LogicalModuleId {
    snapshot
        .module_summaries
        .keys()
        .find(|id| id.source_path == rel)
        .cloned()
        .unwrap_or_else(|| {
            panic!(
                "missing logical module `{rel}` in {:?}",
                snapshot.module_summaries.keys().collect::<Vec<_>>()
            )
        })
}

fn module_id_for_rel(program: &AnalyzedProgram, root: &Path, rel: &str) -> ModuleId {
    let expected: PathBuf = root.join(rel).canonicalize().expect("canonical rel");
    program
        .nodes
        .iter()
        .find(|(_, node)| node.path.canonicalize().ok().as_ref() == Some(&expected))
        .map(|(id, _)| id.clone())
        .unwrap_or_else(|| panic!("missing module node `{rel}`"))
}

fn has_fn(program: &AnalyzedProgram, root: &Path, rel: &str, name: &str) -> bool {
    let mod_id = module_id_for_rel(program, root, rel);
    let analysis = &program.nodes[&mod_id].analysis;
    analysis.hir.items.iter().any(|item| match &item.kind {
        HirItemKind::Function(f) => analysis.interner.resolve(f.name) == name,
        _ => false,
    })
}

fn binary_widths(
    program: &AnalyzedProgram,
    root: &Path,
    rel: &str,
    name: &str,
) -> Vec<NumericWidth> {
    struct Widths<'a> {
        types: &'a radix_module::semantic::TypeTable,
        out: Vec<NumericWidth>,
    }
    impl HirVisitor for Widths<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Binary(..))
                && let Some(width) = expr
                    .ty
                    .and_then(|ty| radix_types::effective_width(self.types, ty))
            {
                self.out.push(width);
            }
            walk_expr(self, expr);
        }
    }
    let mod_id = module_id_for_rel(program, root, rel);
    let analysis = &program.nodes[&mod_id].analysis;
    let func = analysis
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if analysis.interner.resolve(f.name) == name => {
                Some(f.as_ref())
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing function `{name}` in `{rel}`"));
    let mut visitor = Widths {
        types: &analysis.types,
        out: Vec::new(),
    };
    visitor.visit_function(func);
    visitor.out
}

#[test]
fn host_only_caller_to_device_caller_and_back_updates_unchanged_helper() {
    let dir = tempfile::tempdir().expect("tempdir");
    let lib_src = "@ public\nfn shared(f32 hi) → f32 ∴ (hi * hi) / hi\n";
    let main_host_only = r#"import from "./lib" lib
main {
    let f32 hi ← 1.0e20
    let f32 ? ← lib.shared(hi)
}
"#;
    let main_dual = r#"import from "./lib" lib
main {
    let f32 hi ← 1.0e20
    let f32 ? ← lib.shared(hi)
    do eligible {
        let f32 ? ← lib.shared(hi)
    }
}
"#;

    let cfg = clif_config();
    let policy = DeviceDemandPolicyProfile::from_config(&cfg);

    // 1. Baseline: host-only caller -> zero clones on lib.fab.
    write_package(
        dir.path(),
        "host_vs_dev",
        &[("src/lib.fab", lib_src), ("src/main.fab", main_host_only)],
    );
    let (base_prog, base_snap, base_res) = analyze_and_qualify(dir.path(), "src/main.fab", &cfg);
    assert!(base_res.is_ok(), "baseline qualify failed: {base_res:?}");
    assert!(base_snap.verify_digest());
    assert!(base_snap.evidence_state.is_complete());
    assert!(!has_fn(
        &base_prog,
        dir.path(),
        "src/lib.fab",
        "shared__device"
    ));
    assert_eq!(
        binary_widths(&base_prog, dir.path(), "src/lib.fab", "shared"),
        vec![NumericWidth::F64, NumericWidth::F64]
    );
    let lib_id = logical_for_rel(&base_snap, "src/lib.fab");
    let main_id = logical_for_rel(&base_snap, "src/main.fab");
    assert!(base_snap.module_clones.is_empty());
    assert!(base_snap.call_rewrites.is_empty());
    assert!(base_snap.external_device_helpers.is_empty());
    assert_eq!(
        base_snap.external_host_helpers.get(&lib_id),
        Some(&BTreeSet::from(["shared".to_owned()]))
    );

    // 2. Caller adds device demand (`do eligible`); lib.fab is UNCHANGED.
    std::fs::write(dir.path().join("src/main.fab"), main_dual).expect("edit main.fab");
    let fresh_analysis = analyze_package(
        &neutral_config(),
        &dir.path().join("src/main.fab"),
        &test_seams(),
    )
    .expect("reanalyze after caller edit");
    let main_mod = module_id_for_rel(&fresh_analysis, dir.path(), "src/main.fab");
    let changed_summary =
        extract_module_demand_summary(&fresh_analysis, &main_mod).expect("extract main summary");
    let changed = BTreeMap::from([(main_id.clone(), changed_summary)]);

    let plan_add = plan_device_demand_invalidation(Some(&base_snap), &policy, &changed, &[]);
    assert_eq!(plan_add.verdict, DeviceDemandReuseVerdict::Incremental);
    assert!(plan_add.invalidated_providers.contains(&lib_id));
    assert!(plan_add.affected_rewrite_callers.contains(&main_id));
    assert!(matches!(
        &plan_add.provider_deltas[&lib_id].action,
        ProviderCloneAction::RequalifyForAddedDemand { added_device_exports, .. }
            if added_device_exports == &BTreeSet::from(["shared".to_owned()])
    ));

    let (dual_prog, dual_snap, dual_res) = analyze_and_qualify(dir.path(), "src/main.fab", &cfg);
    assert!(dual_res.is_ok(), "dual qualify failed: {dual_res:?}");
    assert!(has_fn(
        &dual_prog,
        dir.path(),
        "src/lib.fab",
        "shared__device"
    ));
    assert_eq!(
        binary_widths(&dual_prog, dir.path(), "src/lib.fab", "shared"),
        vec![NumericWidth::F64, NumericWidth::F64]
    );
    assert_eq!(
        binary_widths(&dual_prog, dir.path(), "src/lib.fab", "shared__device"),
        vec![NumericWidth::F32, NumericWidth::F32]
    );
    assert_eq!(
        dual_snap.module_clones[&lib_id][0].clone_name,
        "shared__device"
    );
    assert!(dual_snap.module_clones[&lib_id][0].exported_for_importers);
    assert_eq!(
        dual_snap.call_rewrites[&main_id][0].clone_export,
        "shared__device"
    );

    let audit_add = reconcile_with_clean_qualification(&plan_add, &base_snap, &dual_snap);
    assert!(
        audit_add.is_sound(&plan_add.verdict),
        "audit_add: {audit_add:?}"
    );
    assert!(audit_add.clone_changed_providers.contains(&lib_id));
    assert!(audit_add.rewrite_changed_callers.contains(&main_id));
    assert!(audit_add.demands_match_clean);

    // 3. Caller removes last device demand; lib.fab is UNCHANGED -> obsolete clone removed!
    std::fs::write(dir.path().join("src/main.fab"), main_host_only).expect("revert main.fab");
    let reverted_analysis = analyze_package(
        &neutral_config(),
        &dir.path().join("src/main.fab"),
        &test_seams(),
    )
    .expect("reanalyze after removing device call");
    let main_mod = module_id_for_rel(&reverted_analysis, dir.path(), "src/main.fab");
    let reverted_summary = extract_module_demand_summary(&reverted_analysis, &main_mod)
        .expect("extract reverted main");
    let changed_remove = BTreeMap::from([(main_id.clone(), reverted_summary)]);

    let plan_remove =
        plan_device_demand_invalidation(Some(&dual_snap), &policy, &changed_remove, &[]);
    assert_eq!(plan_remove.verdict, DeviceDemandReuseVerdict::Incremental);
    assert!(plan_remove.invalidated_providers.contains(&lib_id));
    assert!(matches!(
        &plan_remove.provider_deltas[&lib_id].action,
        ProviderCloneAction::RequalifyToRemoveObsoleteClone { removed_device_exports, .. }
            if removed_device_exports == &BTreeSet::from(["shared".to_owned()])
    ));

    let (clean_prog, clean_snap, clean_res) = analyze_and_qualify(dir.path(), "src/main.fab", &cfg);
    assert!(clean_res.is_ok(), "clean qualify failed: {clean_res:?}");
    assert!(!has_fn(
        &clean_prog,
        dir.path(),
        "src/lib.fab",
        "shared__device"
    ));
    assert!(clean_snap.module_clones.is_empty());
    assert!(clean_snap.call_rewrites.is_empty());

    let audit_remove = reconcile_with_clean_qualification(&plan_remove, &dual_snap, &clean_snap);
    assert!(
        audit_remove.is_sound(&plan_remove.verdict),
        "audit_remove: {audit_remove:?}"
    );
    assert!(audit_remove.clone_changed_providers.contains(&lib_id));
    assert!(audit_remove.demands_match_clean);
}

#[test]
fn two_device_callers_sharing_helper_keep_clone_until_last_use_removed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let lib_src = "@ public\nfn shared(f32 hi) → f32 ∴ (hi * hi) / hi\n";
    let caller_with_device = r#"import from "./lib" lib
@ public
fn run(f32 hi) → f32 ∴ lib.shared(hi)
"#;
    let caller_no_lib = r#"@ public
fn run(f32 hi) → f32 ∴ hi
"#;
    let main_src = r#"import from "./lib" lib
import from "./caller_a" caller_a
import from "./caller_b" caller_b
main {
    let f32 hi ← 1.0e20
    let f32 ? ← lib.shared(hi)
    do eligible {
        let f32 ? ← caller_a.run(hi)
        let f32 ? ← caller_b.run(hi)
    }
}
"#;

    let cfg = clif_config();
    let policy = DeviceDemandPolicyProfile::from_config(&cfg);

    // 1. Both caller_a and caller_b demand lib.shared on device.
    write_package(
        dir.path(),
        "shared_two_callers",
        &[
            ("src/lib.fab", lib_src),
            ("src/caller_a.fab", caller_with_device),
            ("src/caller_b.fab", caller_with_device),
            ("src/main.fab", main_src),
        ],
    );
    let (base_prog, base_snap, base_res) = analyze_and_qualify(dir.path(), "src/main.fab", &cfg);
    assert!(base_res.is_ok(), "base qualify failed: {base_res:?}");
    let lib_id = logical_for_rel(&base_snap, "src/lib.fab");
    let a_id = logical_for_rel(&base_snap, "src/caller_a.fab");
    let b_id = logical_for_rel(&base_snap, "src/caller_b.fab");
    let shared_key = DemandTargetExport::new(lib_id.clone(), "shared");
    assert_eq!(
        base_snap.provider_device_demanders.get(&shared_key),
        Some(&BTreeSet::from([a_id.clone(), b_id.clone()]))
    );
    assert!(has_fn(
        &base_prog,
        dir.path(),
        "src/lib.fab",
        "shared__device"
    ));
    assert!(base_snap.call_rewrites.contains_key(&a_id));
    assert!(base_snap.call_rewrites.contains_key(&b_id));

    // 2. Remove device call from caller_a ONLY -> clone MUST be kept on lib.fab!
    std::fs::write(dir.path().join("src/caller_a.fab"), caller_no_lib).expect("update caller_a");
    let a_removed_analysis = analyze_package(
        &neutral_config(),
        &dir.path().join("src/main.fab"),
        &test_seams(),
    )
    .expect("reanalyze after caller_a edit");
    let a_mod = module_id_for_rel(&a_removed_analysis, dir.path(), "src/caller_a.fab");
    let a_summary = extract_module_demand_summary(&a_removed_analysis, &a_mod).expect("a summary");

    let plan_drop_one = plan_device_demand_invalidation(
        Some(&base_snap),
        &policy,
        &BTreeMap::from([(a_id.clone(), a_summary)]),
        &[],
    );
    assert_eq!(plan_drop_one.verdict, DeviceDemandReuseVerdict::Incremental);
    assert!(
        !plan_drop_one.invalidated_providers.contains(&lib_id),
        "lib.fab must retain its existing clone while caller_b still demands it"
    );
    assert!(plan_drop_one.retained_clone_providers.contains(&lib_id));
    assert!(plan_drop_one.affected_rewrite_callers.contains(&a_id));
    assert_eq!(
        plan_drop_one
            .recomputed_provider_device_demanders
            .get(&shared_key),
        Some(&BTreeSet::from([b_id.clone()]))
    );
    assert!(matches!(
        &plan_drop_one.provider_deltas[&lib_id].action,
        ProviderCloneAction::RetainExistingClone { retained }
            if retained.get("shared") == Some(&(2, 1))
    ));

    let (mid_prog, mid_snap, mid_res) = analyze_and_qualify(dir.path(), "src/main.fab", &cfg);
    assert!(mid_res.is_ok(), "mid qualify failed: {mid_res:?}");
    assert!(has_fn(
        &mid_prog,
        dir.path(),
        "src/lib.fab",
        "shared__device"
    ));
    assert!(!mid_snap.call_rewrites.contains_key(&a_id));
    assert!(mid_snap.call_rewrites.contains_key(&b_id));
    let audit_drop_one = reconcile_with_clean_qualification(&plan_drop_one, &base_snap, &mid_snap);
    assert!(
        audit_drop_one.is_sound(&plan_drop_one.verdict),
        "audit_drop_one: {audit_drop_one:?}"
    );
    assert!(audit_drop_one.clone_changed_providers.is_empty());

    // 3. Remove device call from caller_b (LAST device caller) -> obsolete clone MUST be removed!
    std::fs::write(dir.path().join("src/caller_b.fab"), caller_no_lib).expect("update caller_b");
    let b_removed_analysis = analyze_package(
        &neutral_config(),
        &dir.path().join("src/main.fab"),
        &test_seams(),
    )
    .expect("reanalyze after caller_b edit");
    let b_mod = module_id_for_rel(&b_removed_analysis, dir.path(), "src/caller_b.fab");
    let b_summary = extract_module_demand_summary(&b_removed_analysis, &b_mod).expect("b summary");

    let plan_drop_last = plan_device_demand_invalidation(
        Some(&mid_snap),
        &policy,
        &BTreeMap::from([(b_id.clone(), b_summary)]),
        &[],
    );
    assert_eq!(
        plan_drop_last.verdict,
        DeviceDemandReuseVerdict::Incremental
    );
    assert!(plan_drop_last.invalidated_providers.contains(&lib_id));
    assert!(plan_drop_last.affected_rewrite_callers.contains(&b_id));
    assert!(
        !plan_drop_last
            .recomputed_provider_device_demanders
            .contains_key(&shared_key)
    );
    assert!(matches!(
        &plan_drop_last.provider_deltas[&lib_id].action,
        ProviderCloneAction::RequalifyToRemoveObsoleteClone { removed_device_exports, .. }
            if removed_device_exports == &BTreeSet::from(["shared".to_owned()])
    ));

    let (end_prog, end_snap, end_res) = analyze_and_qualify(dir.path(), "src/main.fab", &cfg);
    assert!(end_res.is_ok(), "end qualify failed: {end_res:?}");
    assert!(!has_fn(
        &end_prog,
        dir.path(),
        "src/lib.fab",
        "shared__device"
    ));
    assert!(end_snap.module_clones.is_empty());
    assert!(end_snap.call_rewrites.is_empty());
    let audit_drop_last = reconcile_with_clean_qualification(&plan_drop_last, &mid_snap, &end_snap);
    assert!(
        audit_drop_last.is_sound(&plan_drop_last.verdict),
        "audit_drop_last: {audit_drop_last:?}"
    );
    assert!(audit_drop_last.clone_changed_providers.contains(&lib_id));
}

#[test]
fn multi_hop_caller_demand_propagates_through_unchanged_relay_to_leaf() {
    let dir = tempfile::tempdir().expect("tempdir");
    let leaf_src = "@ public\nfn shared(f32 hi) → f32 ∴ (hi * hi) / hi\n";
    let mid_src =
        "import from \"./leaf\" leaf\n@ public\nfn relay(f32 hi) → f32 ∴ leaf.shared(hi)\n";
    let main_host = r#"import from "./mid" mid
main {
    let f32 hi ← 1.0e20
    let f32 ? ← mid.relay(hi)
}
"#;
    let main_dual = r#"import from "./mid" mid
main {
    let f32 hi ← 1.0e20
    let f32 ? ← mid.relay(hi)
    do eligible {
        let f32 ? ← mid.relay(hi)
    }
}
"#;

    let cfg = clif_config();
    let policy = DeviceDemandPolicyProfile::from_config(&cfg);
    write_package(
        dir.path(),
        "hop_demand",
        &[
            ("src/leaf.fab", leaf_src),
            ("src/mid.fab", mid_src),
            ("src/main.fab", main_host),
        ],
    );
    let (_, base_snap, base_res) = analyze_and_qualify(dir.path(), "src/main.fab", &cfg);
    assert!(base_res.is_ok(), "base qualify failed: {base_res:?}");
    let leaf_id = logical_for_rel(&base_snap, "src/leaf.fab");
    let mid_id = logical_for_rel(&base_snap, "src/mid.fab");
    let main_id = logical_for_rel(&base_snap, "src/main.fab");
    assert!(base_snap.module_clones.is_empty());

    std::fs::write(dir.path().join("src/main.fab"), main_dual).expect("update main");
    let edited = analyze_package(
        &neutral_config(),
        &dir.path().join("src/main.fab"),
        &test_seams(),
    )
    .expect("reanalyze");
    let main_mod = module_id_for_rel(&edited, dir.path(), "src/main.fab");
    let main_summary = extract_module_demand_summary(&edited, &main_mod).expect("main summary");

    let plan = plan_device_demand_invalidation(
        Some(&base_snap),
        &policy,
        &BTreeMap::from([(main_id, main_summary)]),
        &[],
    );
    assert_eq!(plan.verdict, DeviceDemandReuseVerdict::Incremental);
    assert!(plan.invalidated_providers.contains(&mid_id));
    assert!(plan.invalidated_providers.contains(&leaf_id));

    let (clean_prog, clean_snap, clean_res) = analyze_and_qualify(dir.path(), "src/main.fab", &cfg);
    assert!(clean_res.is_ok(), "clean qualify failed: {clean_res:?}");
    assert!(has_fn(
        &clean_prog,
        dir.path(),
        "src/mid.fab",
        "relay__device"
    ));
    assert!(has_fn(
        &clean_prog,
        dir.path(),
        "src/leaf.fab",
        "shared__device"
    ));
    let audit = reconcile_with_clean_qualification(&plan, &base_snap, &clean_snap);
    assert!(audit.is_sound(&plan.verdict), "audit: {audit:?}");
    assert!(audit.demands_match_clean);
}

#[test]
fn policy_switches_invalidate_conservatively_and_match_fresh_qualification() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_package(
        dir.path(),
        "policy_switch",
        &[
            (
                "src/lib.fab",
                "@ public\nfn shared(f32 hi) → f32 ∴ (hi * hi) / hi\n",
            ),
            (
                "src/main.fab",
                r#"import from "./lib" lib
main {
    let f32 hi ← 1.0e20
    let f32 ? ← lib.shared(hi)
    do eligible {
        let f32 ? ← lib.shared(hi)
    }
}
"#,
            ),
        ],
    );

    let base_cfg = clif_config();
    let (_, base_snap, base_res) = analyze_and_qualify(dir.path(), "src/main.fab", &base_cfg);
    assert!(base_res.is_ok(), "base qualify failed: {base_res:?}");
    let lib_id = logical_for_rel(&base_snap, "src/lib.fab");
    assert_eq!(
        base_snap.module_clones[&lib_id][0].clone_name,
        "shared__device"
    );

    for (field, switched_cfg) in [
        ("safe", clif_config().with_safe_kernels()),
        ("deterministic", clif_config().with_deterministic_kernels()),
        (
            "device_mode",
            clif_config().with_device_mode(DeviceMode::Eligible),
        ),
    ] {
        let switched_policy = DeviceDemandPolicyProfile::from_config(&switched_cfg);
        assert_ne!(switched_policy.digest(), base_snap.policy.digest());
        let plan = plan_device_demand_invalidation(
            Some(&base_snap),
            &switched_policy,
            &BTreeMap::new(),
            &[],
        );
        assert!(
            plan.verdict.is_full_fallback(),
            "switching `{field}` must trigger full fallback"
        );
        assert!(
            plan.verdict.reasons().iter().any(|r| matches!(
                r,
                DemandFallbackReason::PolicyChanged { field: f, .. } if f == field
            )),
            "missing PolicyChanged({field}) in {:?}",
            plan.verdict.reasons()
        );

        let (fresh_prog, fresh_snap, fresh_res) =
            analyze_and_qualify(dir.path(), "src/main.fab", &switched_cfg);
        assert!(
            fresh_res.is_ok(),
            "{field}: fresh qualify failed: {fresh_res:?}"
        );
        assert!(has_fn(
            &fresh_prog,
            dir.path(),
            "src/lib.fab",
            "shared__device"
        ));
        assert_eq!(fresh_snap.module_clones, base_snap.module_clones);
        assert_eq!(fresh_snap.call_rewrites, base_snap.call_rewrites);
        assert_eq!(fresh_snap.refusals, base_snap.refusals);
    }

    // Switching helper_inference directly in the policy profile also forces fallback.
    let mut inferred_flipped = base_snap.policy.clone();
    inferred_flipped.helper_inference = !inferred_flipped.helper_inference;
    let plan_infer =
        plan_device_demand_invalidation(Some(&base_snap), &inferred_flipped, &BTreeMap::new(), &[]);
    assert!(plan_infer.verdict.reasons().iter().any(|r| matches!(
        r,
        DemandFallbackReason::PolicyChanged { field, .. } if field == "helper_inference"
    )));

    // Switching to authoring-preserving target (HirFhir) forces fallback and matches clean qualify.
    let fhir_cfg = neutral_config();
    let fhir_policy = DeviceDemandPolicyProfile::from_config(&fhir_cfg);
    let plan_fhir =
        plan_device_demand_invalidation(Some(&base_snap), &fhir_policy, &BTreeMap::new(), &[]);
    assert!(plan_fhir.verdict.is_full_fallback());
    let (fhir_prog, fhir_snap, fhir_res) =
        analyze_and_qualify(dir.path(), "src/main.fab", &fhir_cfg);
    assert!(fhir_res.is_ok(), "fhir qualify failed: {fhir_res:?}");
    assert!(!has_fn(
        &fhir_prog,
        dir.path(),
        "src/lib.fab",
        "shared__device"
    ));
    assert!(fhir_snap.module_clones.is_empty());
    assert!(fhir_snap.call_rewrites.is_empty());
}

#[test]
fn nucleum_caller_and_unknown_or_incomplete_evidence_fail_closed() {
    // 1. Entry-less package with `@ kernel` + regular helper => unknown external callers.
    let entryless = tempfile::tempdir().expect("tempdir");
    write_package(
        entryless.path(),
        "entryless_nucleum",
        &[(
            "src/main.fab",
            "@ public\nfn helper(f32 x) → f32 ∴ (x * x) / x\n@ public\n@ kernel\nfn k(tensor<f32, [4]> a) → tensor<f32, [4]> {\n    return a\n}\n",
        )],
    );
    let cfg = clif_config();
    let policy = DeviceDemandPolicyProfile::from_config(&cfg);
    let (_, entryless_snap, _) = analyze_and_qualify(entryless.path(), "src/main.fab", &cfg);
    assert!(!entryless_snap.has_package_entry);
    assert!(matches!(
        &entryless_snap.evidence_state,
        DemandEvidenceState::Incomplete { reasons }
            if reasons.contains(&DemandFallbackReason::PackageHasNoEntryOrTest)
    ));
    let plan_entryless =
        plan_device_demand_invalidation(Some(&entryless_snap), &policy, &BTreeMap::new(), &[]);
    assert!(plan_entryless.verdict.is_full_fallback());
    assert!(
        plan_entryless
            .verdict
            .reasons()
            .contains(&DemandFallbackReason::PackageHasNoEntryOrTest)
    );

    // 2. Missing baseline snapshot -> full fallback.
    let plan_no_base = plan_device_demand_invalidation(None, &policy, &BTreeMap::new(), &[]);
    assert_eq!(
        plan_no_base.verdict.reasons(),
        &[DemandFallbackReason::MissingBaseline]
    );

    // 3. Valid baseline with tampered digest, schema mismatch, and untracked dependency.
    let valid_dir = tempfile::tempdir().expect("tempdir");
    write_package(
        valid_dir.path(),
        "valid_pkg",
        &[
            (
                "src/lib.fab",
                "@ public\nfn shared(f32 hi) → f32 ∴ (hi * hi) / hi\n",
            ),
            (
                "src/main.fab",
                "import from \"./lib\" lib\nmain {\n    let f32 hi ← 1.0e20\n    let f32 ? ← lib.shared(hi)\n}\n",
            ),
        ],
    );
    let (_, valid_snap, valid_res) = analyze_and_qualify(valid_dir.path(), "src/main.fab", &cfg);
    assert!(valid_res.is_ok(), "valid qualify failed: {valid_res:?}");

    // Canonical JSON round-trip preserves digest.
    let encoded = valid_snap.to_canonical_json().expect("encode json");
    let decoded = DeviceDemandSnapshot::from_canonical_json(&encoded).expect("decode json");
    assert!(decoded.verify_digest());
    assert_eq!(decoded, valid_snap);

    // Tampered digest fails closed.
    let mut tampered = valid_snap.clone();
    tampered.snapshot_digest = Sha256Hex::of_bytes(b"corrupted");
    assert!(!tampered.verify_digest());
    let plan_tampered =
        plan_device_demand_invalidation(Some(&tampered), &policy, &BTreeMap::new(), &[]);
    assert!(
        plan_tampered
            .verdict
            .reasons()
            .contains(&DemandFallbackReason::SnapshotDigestMismatch)
    );

    // Schema version mismatch fails closed.
    let mut wrong_schema = valid_snap.clone();
    wrong_schema.schema_version = DEVICE_DEMAND_SCHEMA_VERSION + 1;
    wrong_schema.snapshot_digest = wrong_schema.compute_snapshot_digest();
    let plan_schema =
        plan_device_demand_invalidation(Some(&wrong_schema), &policy, &BTreeMap::new(), &[]);
    assert!(
        plan_schema
            .verdict
            .reasons()
            .iter()
            .any(|r| matches!(r, DemandFallbackReason::SchemaVersionMismatch { .. }))
    );

    // Untracked dependency forces cold fallback even when baseline is complete.
    let plan_untracked = plan_device_demand_invalidation(
        Some(&valid_snap),
        &policy,
        &BTreeMap::new(),
        &[DemandFallbackReason::UntrackedDependency {
            detail: "dynamic plugin demand".to_owned(),
        }],
    );
    assert!(plan_untracked.verdict.is_full_fallback());

    // Unresolved import demand in a changed caller forces full fallback.
    let main_id = logical_for_rel(&valid_snap, "src/main.fab");
    let mut unresolved_summary = valid_snap.module_summaries[&main_id].clone();
    unresolved_summary
        .unresolved_import_calls
        .insert("external_lib.mystery".to_owned());
    let plan_unresolved = plan_device_demand_invalidation(
        Some(&valid_snap),
        &policy,
        &BTreeMap::from([(main_id, unresolved_summary)]),
        &[],
    );
    assert!(plan_unresolved.verdict.is_full_fallback());
    assert!(plan_unresolved.verdict.reasons().iter().any(|r| matches!(
        r,
        DemandFallbackReason::UnresolvedImportDemand { call, .. } if call == "external_lib.mystery"
    )));
}

#[test]
fn nucleum_kernel_in_provider_with_external_dual_caller_matches_clean_qualify() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_package(
        dir.path(),
        "nucleum_provider",
        &[
            (
                "src/lib.fab",
                r#"@ public
fn shared(f32 hi) → f32 ∴ (hi * hi) / hi
@ public
kernel k(tf32[1] xs, mut tf32[1] o) → void {
    for from xs at [i] thread lane let x { o[[i]] ← shared(x) }
}
"#,
            ),
            (
                "src/main.fab",
                r#"import from "./lib" lib
main {
    let f32 hi ← 1.0e20
    let f32 ? ← lib.shared(hi)
    do eligible {
        let f32 ? ← lib.shared(hi)
    }
    let tf32[1] xs ↤ [hi]
    mut tf32[1] o ← tf32[1] {}
    lib.k(xs, mut o)
}
"#,
            ),
        ],
    );
    let cfg = clif_config();
    let (prog, snap, res) = analyze_and_qualify(dir.path(), "src/main.fab", &cfg);
    assert!(res.is_ok(), "nucleum package qualify failed: {res:?}");
    let lib_id = logical_for_rel(&snap, "src/lib.fab");
    let main_id = logical_for_rel(&snap, "src/main.fab");
    assert!(has_fn(&prog, dir.path(), "src/lib.fab", "shared__device"));
    assert_eq!(
        binary_widths(&prog, dir.path(), "src/lib.fab", "shared"),
        vec![NumericWidth::F64, NumericWidth::F64]
    );
    assert_eq!(
        binary_widths(&prog, dir.path(), "src/lib.fab", "shared__device"),
        vec![NumericWidth::F32, NumericWidth::F32]
    );
    assert_eq!(snap.module_clones[&lib_id][0].clone_name, "shared__device");
    assert!(snap.module_clones[&lib_id][0].exported_for_importers);
    assert_eq!(
        snap.call_rewrites[&main_id][0].clone_export,
        "shared__device"
    );
    assert!(snap.refusals.is_empty());
    assert!(snap.evidence_state.is_complete());
}
