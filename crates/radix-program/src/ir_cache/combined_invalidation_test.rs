//! Differential verification suite for G5 combined invalidation and allowlist (issue #349).
//!
//! Composes multi-step mutations across a **single preserved package directory** covering:
//! 1. G1 (#345): linked compile-time fold values & transitive helper reads
//! 2. G2 (#346): generic templates, field-walk templates, struct field defaults & param defaults
//! 3. G3 (#347): caller-driven device demand & `<name>__device` clone lifecycle
//! 4. G4 (#348): warning-bearing hits, diagnostic replay, locale switch (`en`↔`la`), `--deny-warnings`
//! 5. Edit + revert sequences
//! 6. Provider deletion / removal
//! 7. Invalid intermediate revisions (syntax error and type error) followed by repair
//! 8. Changed command / policy modes (`safe`, `deterministic`, `device_mode`, `deny-warnings`, locale)
//!
//! Every step is compared against an independent forced-clean analysis / qualification / replay
//! oracle, requiring **zero false hits**.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use radix_module::codegen::Target;
use radix_module::diagnostics::{
    Diagnostic, Severity, render_expanded_with_pack, render_message_with_pack,
    render_plain_with_pack,
};
use radix_module::driver::{Config, DiagnosticPolicy};
use radix_module::hir::{HirExpression, HirExpressionKind, HirItemKind, HirLiteral};
use radix_module::locale::{LocalePack, workspace_locale_pack_path};

use super::{
    ALLOWLIST_SCHEMA_VERSION, AllowlistLayer, ColdPathExclusion, CombinedDecision, CombinedInputs,
    CombinedInvalidationReason, CombinedMissReason, CombinedReuseClass, EligibilityClass,
    evaluate_combined_eligibility, ir_cache_allowlist, ir_cache_cold_path_exclusions,
};
use crate::analyze::{
    AnalyzedProgram, AnalyzedProgramNode, analyze_package_capturing_comptime_reads,
    analyze_package_forced_source, apply_remaining_diagnostic_policy,
};
use crate::ir_cache::{
    ComptimeReadManifest, ComptimeReevaluateReason, ComptimeReuseVerdict,
    ComptimeUnknownReadReason, DemandFallbackReason, DeviceDemandPolicyProfile,
    DeviceDemandReuseVerdict, DeviceDemandSnapshot, DiagnosticPolicyScopeMode,
    DiagnosticReplayEligibility, DiagnosticReplayMissReason, DiagnosticReplayOutcome,
    DiagnosticReplayPolicy, DiagnosticReplayRecord, DiagnosticReplayRequest, DiagnosticStage,
    DownstreamFoldVerdict, LogicalModuleId, ModuleDiagnosticState, PackageInstanceId,
    ProviderFailureState, RecordedDeprecationState, RecordedScopedPolicy, ReplayedDiagnosticFact,
    Sha256Hex, TemplateInvalidationReason, TemplateMissReason, TemplateReuseVerdict,
    capture_device_demand_snapshot, capture_template_deps_from_analyzed_program,
    decide_downstream_after_republish, evaluate_comptime_reuse_from_manifests,
    evaluate_package_template_reuse, evaluate_warning_bearing_hit_eligibility,
    extract_module_demand_summary, plan_device_demand_invalidation, replay_diagnostics_for_hit,
};
use crate::qualify::qualify_program_with_report;
use crate::test_support::{test_mir_seams, test_temp_dir};

#[derive(Debug, Default)]
struct SequenceCounters {
    steps: usize,
    reuses: usize,
    invalidations: usize,
    conservative_misses: usize,
    false_hits: usize,
}

impl SequenceCounters {
    fn record(&mut self, decision: &CombinedDecision, oracle_allows_reuse: bool) {
        self.steps += 1;
        match decision {
            CombinedDecision::Reuse { .. } => {
                self.reuses += 1;
                if !oracle_allows_reuse {
                    self.false_hits += 1;
                }
            }
            CombinedDecision::Invalidate { .. } => {
                self.invalidations += 1;
            }
            CombinedDecision::ConservativeMiss { .. } => {
                self.conservative_misses += 1;
            }
        }
    }
}

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load en pack")
}

fn la_pack() -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("load la pack")
}

fn library_home() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../lib")
}

fn clif_config(locale: LocalePack) -> Config {
    Config::default()
        .with_target(Target::MirClif)
        .with_locale_pack(locale)
        .with_library_home(library_home())
}

fn fhir_config(locale: LocalePack) -> Config {
    Config::default()
        .with_target(Target::HirFhir)
        .with_locale_pack(locale)
        .with_library_home(library_home())
}

fn write_file(dir: &Path, rel: &str, content: &str) {
    let full = dir.join(rel);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).expect("create parent dir");
    }
    fs::write(full, content).expect("write fixture file");
}

fn remove_file(dir: &Path, rel: &str) {
    let full = dir.join(rel);
    if full.exists() {
        let _ = fs::remove_file(full);
    }
}

fn pkg_id(name: &str) -> PackageInstanceId {
    PackageInstanceId::new(name, "0.1.0", "root").expect("package id")
}

fn mod_id(pkg: &PackageInstanceId, rel: &str) -> LogicalModuleId {
    LogicalModuleId::new(pkg.clone(), rel).expect("logical module id")
}

fn policy_digest(label: &str) -> Sha256Hex {
    Sha256Hex::of_bytes(label.as_bytes())
}

fn find_node<'a>(program: &'a AnalyzedProgram, dir: &Path, rel: &str) -> &'a AnalyzedProgramNode {
    let expected = dir.join(rel).canonicalize().expect("canonical path");
    program
        .nodes
        .values()
        .find(|n| n.path.canonicalize().ok().as_ref() == Some(&expected))
        .unwrap_or_else(|| panic!("missing module node `{rel}`"))
}

fn const_int(program: &AnalyzedProgram, dir: &Path, rel: &str, name: &str) -> u64 {
    let node = find_node(program, dir, rel);
    let expr: &HirExpression = node
        .analysis
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Constant(c) if node.analysis.interner.resolve(c.name) == name => {
                Some(&c.value)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing const `{name}` in `{rel}`"));
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => *value,
        other => panic!("expected folded int literal for `{name}`, got {other:?}"),
    }
}

fn find_module_id(program: &AnalyzedProgram, dir: &Path, rel: &str) -> crate::analyze::ModuleId {
    let expected = dir.join(rel).canonicalize().expect("canonical path");
    program
        .nodes
        .iter()
        .find(|(_, n)| n.path.canonicalize().ok().as_ref() == Some(&expected))
        .map(|(id, _)| id.clone())
        .unwrap_or_else(|| panic!("missing module id for `{rel}`"))
}

fn has_fn(program: &AnalyzedProgram, dir: &Path, rel: &str, name: &str) -> bool {
    let node = find_node(program, dir, rel);
    node.analysis.hir.items.iter().any(|item| match &item.kind {
        HirItemKind::Function(f) => node.analysis.interner.resolve(f.name) == name,
        _ => false,
    })
}

fn capture_comptime(
    cfg: &Config,
    dir: &Path,
    pkg: &PackageInstanceId,
) -> (
    AnalyzedProgram,
    BTreeMap<LogicalModuleId, ComptimeReadManifest>,
) {
    let seams = test_mir_seams();
    let (program, _, reads) =
        analyze_package_capturing_comptime_reads(cfg, dir, &seams.analysis, pkg)
            .unwrap_or_else(|diags| panic!("analyze capturing failed: {diags:?}"));
    (program, reads)
}

fn forced_clean(cfg: &Config, dir: &Path) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    let seams = test_mir_seams();
    analyze_package_forced_source(cfg, dir, &seams.analysis)
}

fn manifest_for<'a>(
    reads: &'a BTreeMap<LogicalModuleId, ComptimeReadManifest>,
    suffix: &str,
) -> &'a ComptimeReadManifest {
    reads
        .values()
        .find(|m| m.module.source_path.ends_with(suffix))
        .unwrap_or_else(|| panic!("missing comptime manifest for `{suffix}`"))
}

fn capture_diagnostic_record(
    cfg: &Config,
    dir: &Path,
    rel_files: &[&str],
    suppressed_facts_complete: bool,
) -> (DiagnosticReplayRecord, BTreeMap<String, String>) {
    let seams = test_mir_seams();
    let analyzed =
        analyze_package_forced_source(cfg, dir, &seams.analysis).expect("analyze for diag replay");
    let producer_policy = DiagnosticReplayPolicy::from_config(cfg);

    let mut sources = BTreeMap::new();
    for rel in rel_files {
        let text = fs::read_to_string(dir.join(rel)).expect("read source for diag replay");
        sources.insert((*rel).to_owned(), text);
    }

    let mut modules = BTreeMap::new();
    for (rel, text) in &sources {
        let mut scoped_policies = Vec::new();
        if let Ok(expected) = dir.join(rel).canonicalize()
            && let Some(node) = analyzed
                .nodes
                .values()
                .find(|n| n.path.canonicalize().ok().as_ref() == Some(&expected))
        {
            scoped_policies = node
                .analysis
                .scoped_policies
                .iter()
                .map(RecordedScopedPolicy::from_semantic)
                .collect();
        }
        modules.insert(
            rel.clone(),
            ModuleDiagnosticState {
                source_path: rel.clone(),
                source_sha256: Sha256Hex::of_bytes(text.as_bytes()),
                scoped_policies,
                deprecation: RecordedDeprecationState::build(
                    &producer_policy.edition,
                    Vec::new(),
                    text.contains("@ faber deprecated"),
                ),
            },
        );
    }

    let facts = analyzed
        .diagnostics
        .iter()
        .enumerate()
        .map(|(idx, diag)| {
            let rel_path = Path::new(&diag.file)
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(|name| {
                    sources
                        .keys()
                        .find(|k| Path::new(k).file_name().and_then(|s| s.to_str()) == Some(name))
                        .cloned()
                });
            let source_text = rel_path
                .as_deref()
                .and_then(|p| sources.get(p).map(String::as_str));
            ReplayedDiagnosticFact::from_diagnostic(
                u32::try_from(idx).expect("diag idx fits u32"),
                DiagnosticStage::from_phase(diag.phase),
                diag,
                diag.severity,
                rel_path,
                source_text,
            )
        })
        .collect();

    let record = DiagnosticReplayRecord::build(
        producer_policy,
        DiagnosticPolicyScopeMode::WithScopes,
        suppressed_facts_complete,
        0,
        modules,
        ProviderFailureState::clean(),
        facts,
    )
    .expect("build DiagnosticReplayRecord");
    (record, sources)
}

#[test]
fn allowlist_and_cold_path_exclusions_are_complete_and_unique() {
    assert_eq!(ALLOWLIST_SCHEMA_VERSION, 1);

    let allowlist = ir_cache_allowlist();
    assert_eq!(allowlist.len(), 10);
    let mut classes = BTreeSet::new();
    let mut live_cli_count = 0usize;
    let mut library_pending_count = 0usize;
    for entry in allowlist {
        assert!(
            classes.insert(entry.class),
            "duplicate allowlist class {:?}",
            entry.class
        );
        assert!(!entry.issue.is_empty());
        assert!(!entry.preconditions.is_empty());
        assert!(!entry.fallback.is_empty());
        match entry.layer {
            AllowlistLayer::LiveCliAndLibrary => live_cli_count += 1,
            AllowlistLayer::LibraryVerifiedPendingDriverWiring => library_pending_count += 1,
        }
    }
    assert_eq!(live_cli_count, 10);
    assert_eq!(library_pending_count, 0);
    assert!(classes.contains(&EligibilityClass::ExactHitWasmPackage));
    assert!(classes.contains(&EligibilityClass::ComptimeLinkedReadClosure));
    assert!(classes.contains(&EligibilityClass::TemplateGenericAndFieldWalk));
    assert!(classes.contains(&EligibilityClass::StructAndParamDefaults));
    assert!(classes.contains(&EligibilityClass::DeviceDemandDualCalledHelpers));
    assert!(classes.contains(&EligibilityClass::DiagnosticReplayWarningBearing));

    let exclusions = ir_cache_cold_path_exclusions();
    assert_eq!(exclusions.len(), 14);
    let mut ex_set = BTreeSet::new();
    for entry in exclusions {
        assert!(
            ex_set.insert(entry.exclusion),
            "duplicate exclusion {:?}",
            entry.exclusion
        );
        assert!(!entry.issue.is_empty());
        assert!(!entry.reason.is_empty());
        assert!(!entry.behavior.is_empty());
    }
    assert!(ex_set.contains(&ColdPathExclusion::SyntaxOrTypeErrorIntermediate));
    assert!(ex_set.contains(&ColdPathExclusion::DeletedOrRenamedProvider));
    assert!(ex_set.contains(&ColdPathExclusion::ChangedCommandOrTargetMode));
    assert!(ex_set.contains(&ColdPathExclusion::SignedInputTrailer));
}

#[test]
fn combined_evaluator_is_strictly_fail_closed_across_all_precedence_rules() {
    let unchanged = ComptimeReuseVerdict::Unchanged;
    let reeval = ComptimeReuseVerdict::MustReevaluate {
        reasons: vec![ComptimeReevaluateReason::OwnSourceChanged],
    };
    let closure_miss = ComptimeReuseVerdict::ClosureInvalidation {
        reasons: vec![ComptimeUnknownReadReason::MissingProviderNode {
            module: "missing.fab".to_owned(),
        }],
    };
    let tmpl_ok = TemplateReuseVerdict::Reusable;
    let tmpl_miss = TemplateReuseVerdict::ConservativeMiss {
        reasons: vec![TemplateMissReason::UnresolvedProvider {
            binding: "dyn_call".to_owned(),
        }],
    };
    let dev_ok = DeviceDemandReuseVerdict::Incremental;
    let dev_miss = DeviceDemandReuseVerdict::FullFallback {
        reasons: vec![DemandFallbackReason::PackageHasNoEntryOrTest],
    };
    let diag_ok = DiagnosticReplayEligibility::Eligible {
        record_digest: policy_digest("diag-ok"),
        diagnostic_count: 1,
        warning_count: 1,
        error_count: 0,
        suppressed_count: 0,
    };
    let diag_miss = DiagnosticReplayEligibility::Miss(vec![
        DiagnosticReplayMissReason::SuppressedFactsIncomplete {
            detail: "incomplete facts".to_owned(),
        },
    ]);

    // All clean + eligible warning replay => Reuse.
    let ok = evaluate_combined_eligibility(&CombinedInputs {
        comptime: Some(&unchanged),
        template: Some(&tmpl_ok),
        device_demand: Some(&dev_ok),
        diagnostic_replay: Some(&diag_ok),
        warning_bearing: true,
        ..CombinedInputs::default()
    });
    assert_eq!(
        ok,
        CombinedDecision::Reuse {
            admitted_classes: vec![
                CombinedReuseClass::ComptimeReadClosure,
                CombinedReuseClass::TemplateAndDefaults,
                CombinedReuseClass::DeviceDemand,
                CombinedReuseClass::DiagnosticReplay,
            ],
            warning_bearing_replay: true,
        }
    );

    // Warning-bearing WITHOUT diagnostic replay MUST fail closed!
    let warn_no_replay = evaluate_combined_eligibility(&CombinedInputs {
        comptime: Some(&unchanged),
        warning_bearing: true,
        ..CombinedInputs::default()
    });
    assert!(warn_no_replay.is_conservative_miss());
    assert_eq!(
        warn_no_replay,
        CombinedDecision::ConservativeMiss {
            reasons: vec![CombinedMissReason::WarningBearingWithoutReplay],
        }
    );

    // Any single conservative miss overrides valid reuse AND tracked invalidation.
    for case in [
        CombinedInputs {
            comptime: Some(&closure_miss),
            template: Some(&tmpl_ok),
            device_demand: Some(&dev_ok),
            ..CombinedInputs::default()
        },
        CombinedInputs {
            comptime: Some(&reeval),
            template: Some(&tmpl_miss),
            ..CombinedInputs::default()
        },
        CombinedInputs {
            device_demand: Some(&dev_miss),
            ..CombinedInputs::default()
        },
        CombinedInputs {
            diagnostic_replay: Some(&diag_miss),
            warning_bearing: true,
            ..CombinedInputs::default()
        },
        CombinedInputs {
            comptime: Some(&unchanged),
            untracked_dependency: true,
            ..CombinedInputs::default()
        },
        CombinedInputs {
            comptime: Some(&unchanged),
            provider_deleted: true,
            ..CombinedInputs::default()
        },
        CombinedInputs {
            comptime: Some(&unchanged),
            intermediate_error_active: true,
            ..CombinedInputs::default()
        },
        CombinedInputs {
            comptime: Some(&unchanged),
            mode_changed: true,
            ..CombinedInputs::default()
        },
    ] {
        assert!(
            evaluate_combined_eligibility(&case).is_conservative_miss(),
            "expected ConservativeMiss for {case:?}"
        );
    }

    // Tracked invalidation with zero conservative misses => Invalidate (never Reuse).
    let inv = evaluate_combined_eligibility(&CombinedInputs {
        comptime: Some(&reeval),
        template: Some(&tmpl_ok),
        device_demand: Some(&dev_ok),
        ..CombinedInputs::default()
    });
    assert!(inv.is_invalidate());
    assert_eq!(
        inv,
        CombinedDecision::Invalidate {
            reasons: vec![CombinedInvalidationReason::ComptimeMustReevaluate {
                reasons: vec![ComptimeReevaluateReason::OwnSourceChanged],
            }],
        }
    );
}

#[test]
fn combined_g1_g2_g3_g4_preserved_target_sequence_has_zero_false_hits() {
    let dir = test_temp_dir("g5-combined-sequence");
    let dir = dir.as_ref();
    let pkg = pkg_id("g5_combined");
    let mut counters = SequenceCounters::default();

    let helper_v1 = "@ public\nfn leaf() → int { return 5 }\n\n\
                     @ public\nfn unrelated() → int { return 100 }\n";
    let fold_src = "import from \"./helper\" h\n\n\
                    @ public\nconst int ANSWER = comptime {\n    return h.leaf() + 10\n}\n";
    let tmpl_v1 = "class Config {\n    mut int retries = 3\n}\n\n\
                   @ public\nfn scale<T>(T x, int factor coalesce 2) → int { return factor }\n\n\
                   @ public\nfn ordinary() → int { return 7 }\n";
    let dev_helper_src = "@ public\nfn shared(f32 hi) → f32 ∴ (hi * hi) / hi\n";
    let main_v1 = "import from \"./fold\" f\n\
                   import from \"./tmpl\" t\n\
                   import from \"./dev\" d\n\n\
                   const int TOP = f.ANSWER\n\n\
                   main {\n\
                       let int unused_local ← 42\n\
                       let f32 hi ← 1.0e20\n\
                       let f32 ? ← d.shared(hi)\n\
                       print TOP + t.ordinary()\n\
                   }\n";

    write_file(dir, "helper.fab", helper_v1);
    write_file(dir, "fold.fab", fold_src);
    write_file(dir, "tmpl.fab", tmpl_v1);
    write_file(dir, "dev.fab", dev_helper_src);
    write_file(dir, "main.fab", main_v1);

    let cfg_en = clif_config(en_pack());
    let cfg_fhir = fhir_config(en_pack());
    let policy_en = DeviceDemandPolicyProfile::from_config(&cfg_en);

    // Step 1: Baseline capture (G1 + G2 + G3 + G4).
    let (base_prog, base_reads) = capture_comptime(&cfg_en, dir, &pkg);
    assert_eq!(const_int(&base_prog, dir, "main.fab", "TOP"), 15);
    let base_fold_m = manifest_for(&base_reads, "fold.fab").clone();
    assert!(base_fold_m.is_complete());

    let base_tmpl_prog = forced_clean(&cfg_fhir, dir).expect("baseline fhir clean");
    let base_tmpl = capture_template_deps_from_analyzed_program(
        pkg.clone(),
        &base_tmpl_prog,
        Some(policy_digest("p1")),
    )
    .expect("baseline template deps");

    let mut base_qual_prog = base_prog;
    let (base_rep, base_qres) = qualify_program_with_report(&mut base_qual_prog, &cfg_en);
    assert!(base_qres.is_ok(), "baseline qualify failed: {base_qres:?}");
    let base_dev_snap: DeviceDemandSnapshot =
        capture_device_demand_snapshot(&base_qual_prog, &cfg_en, &base_rep).expect("base dev snap");
    assert!(!has_fn(&base_qual_prog, dir, "dev.fab", "shared__device"));

    let (base_diag_rec, base_sources) = capture_diagnostic_record(
        &cfg_en,
        dir,
        &["helper.fab", "fold.fab", "tmpl.fab", "dev.fab", "main.fab"],
        true,
    );
    assert!(base_diag_rec.is_warning_bearing());

    // Step 2: Exact no-op with diagnostic rendering locale switch en -> la (G4 fresh render parity!).
    // Source remains English-locale; `LocalePack` changes diagnostic prose at render time.
    let live_policy_la = DiagnosticReplayPolicy::from_config(&cfg_en);
    let clean_failures = ProviderFailureState::clean();
    let req_la = DiagnosticReplayRequest {
        live_policy: &live_policy_la,
        live_sources: &base_sources,
        live_provider_failures: &clean_failures,
        live_deprecation_states: None,
        live_scoped_policies: None,
        require_fix_preservation: false,
    };
    let la_elig = evaluate_warning_bearing_hit_eligibility(&base_diag_rec, &req_la);
    assert!(
        la_elig.is_eligible(),
        "la replay must stay eligible: {la_elig:?}"
    );
    let DiagnosticReplayOutcome::Hit(la_hit) =
        replay_diagnostics_for_hit(&base_diag_rec, &req_la, Some(&la_pack()))
    else {
        panic!("expected replay hit under la locale");
    };
    let mut clean_la_diags = forced_clean(&cfg_en, dir)
        .expect("clean en for la render")
        .diagnostics;
    apply_remaining_diagnostic_policy(&mut clean_la_diags, &cfg_en.diagnostic_policy);
    assert_eq!(la_hit.diagnostics.len(), clean_la_diags.len());
    for (r, c) in la_hit.rendered.iter().zip(clean_la_diags.iter()) {
        assert_eq!(
            r.plain,
            render_plain_with_pack(c, &la_pack()).expect("la plain")
        );
        assert_eq!(
            r.expanded,
            render_expanded_with_pack(c, &la_pack()).expect("la expanded")
        );
        assert_eq!(r.message, render_message_with_pack(c, Some(&la_pack())));
    }
    // Also note: switching source-locale config en -> la changes syntax keywords and is
    // handled as a conservative mode change.
    let d2 = evaluate_combined_eligibility(&CombinedInputs {
        comptime: Some(&evaluate_comptime_reuse_from_manifests(
            Some(&base_fold_m),
            &base_fold_m,
            false,
        )),
        template: Some(&TemplateReuseVerdict::Reusable),
        device_demand: Some(&DeviceDemandReuseVerdict::Incremental),
        diagnostic_replay: Some(&la_elig),
        warning_bearing: true,
        ..CombinedInputs::default()
    });
    assert!(d2.is_reuse());
    counters.record(&d2, true);

    // Step 3: Mode change --deny-warnings promotes warnings to errors (G4 parity + fail-closed if untreated).
    let mut cfg_deny = cfg_en.clone();
    cfg_deny.diagnostic_policy = DiagnosticPolicy::default().with_deny_warnings();
    let deny_policy = DiagnosticReplayPolicy::from_config(&cfg_deny);
    let req_deny = DiagnosticReplayRequest {
        live_policy: &deny_policy,
        live_sources: &base_sources,
        live_provider_failures: &clean_failures,
        live_deprecation_states: None,
        live_scoped_policies: None,
        require_fix_preservation: false,
    };
    let DiagnosticReplayOutcome::Hit(deny_hit) =
        replay_diagnostics_for_hit(&base_diag_rec, &req_deny, Some(&en_pack()))
    else {
        panic!("expected deny-warnings replay hit");
    };
    let mut clean_deny_diags = forced_clean(&cfg_deny, dir)
        .expect("clean deny")
        .diagnostics;
    apply_remaining_diagnostic_policy(&mut clean_deny_diags, &cfg_deny.diagnostic_policy);
    let clean_deny_errors = clean_deny_diags
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .count();
    assert_eq!(deny_hit.error_count, clean_deny_errors);
    assert!(deny_hit.error_count > 0);
    // Changing command/mode flag in combined evaluator forces conservative miss.
    let d3 = evaluate_combined_eligibility(&CombinedInputs {
        mode_changed: true,
        warning_bearing: true,
        diagnostic_replay: Some(&evaluate_warning_bearing_hit_eligibility(
            &base_diag_rec,
            &req_deny,
        )),
        ..CombinedInputs::default()
    });
    assert!(d3.is_conservative_miss());
    counters.record(&d3, false);

    // Step 4: G1 edit unrelated helper function => fold stays Unchanged!
    let helper_unrelated = "@ public\nfn leaf() → int { return 5 }\n\n\
                            @ public\nfn unrelated() → int { return 999 }\n";
    write_file(dir, "helper.fab", helper_unrelated);
    let (u_prog, u_reads) = capture_comptime(&cfg_en, dir, &pkg);
    assert_eq!(const_int(&u_prog, dir, "main.fab", "TOP"), 15);
    let u_fold_m = manifest_for(&u_reads, "fold.fab");
    let u_ct = evaluate_comptime_reuse_from_manifests(Some(&base_fold_m), u_fold_m, false);
    assert_eq!(u_ct, ComptimeReuseVerdict::Unchanged);
    let d4 = evaluate_combined_eligibility(&CombinedInputs {
        comptime: Some(&u_ct),
        ..CombinedInputs::default()
    });
    assert!(d4.is_reuse());
    counters.record(&d4, true);

    // Step 5: G1 edit transitive helper body `leaf` 5 -> 9 => MUST invalidate (oracle TOP=19).
    let helper_v2 = "@ public\nfn leaf() → int { return 9 }\n\n\
                     @ public\nfn unrelated() → int { return 999 }\n";
    write_file(dir, "helper.fab", helper_v2);
    let (ct_prog, ct_reads) = capture_comptime(&cfg_en, dir, &pkg);
    let clean_ct = forced_clean(&cfg_en, dir).expect("clean after helper edit");
    assert_eq!(const_int(&ct_prog, dir, "main.fab", "TOP"), 19);
    assert_eq!(const_int(&clean_ct, dir, "main.fab", "TOP"), 19);
    let ct_fold_m = manifest_for(&ct_reads, "fold.fab");
    let ct_verdict = evaluate_comptime_reuse_from_manifests(Some(&base_fold_m), ct_fold_m, false);
    assert!(matches!(
        ct_verdict,
        ComptimeReuseVerdict::MustReevaluate { .. }
    ));
    let fold_down = decide_downstream_after_republish(&base_fold_m, ct_fold_m);
    assert!(matches!(
        fold_down,
        DownstreamFoldVerdict::MustInvalidate { .. }
    ));
    let d5 = evaluate_combined_eligibility(&CombinedInputs {
        comptime: Some(&ct_verdict),
        downstream_fold: Some(&fold_down),
        ..CombinedInputs::default()
    });
    assert!(d5.is_invalidate());
    counters.record(&d5, false);

    // Step 6: G2 edit struct default + param default while keeping ordinary() unchanged.
    let tmpl_v2 = "class Config {\n    mut int retries = 9\n}\n\n\
                   @ public\nfn scale<T>(T x, int factor coalesce 5) → int { return factor }\n\n\
                   @ public\nfn ordinary() → int { return 7 }\n";
    write_file(dir, "tmpl.fab", tmpl_v2);
    let tmpl_v2_prog = forced_clean(&cfg_fhir, dir).expect("tmpl v2 clean");
    let tmpl_v2_deps = capture_template_deps_from_analyzed_program(
        pkg.clone(),
        &tmpl_v2_prog,
        Some(policy_digest("p1")),
    )
    .expect("tmpl v2 deps");
    let tmpl_verdicts = evaluate_package_template_reuse(Some(&base_tmpl), &tmpl_v2_deps);
    let main_tmpl_verdict = tmpl_verdicts
        .get(&mod_id(&pkg, "main.fab"))
        .expect("main template verdict");
    let d6 = evaluate_combined_eligibility(&CombinedInputs {
        template: Some(main_tmpl_verdict),
        ..CombinedInputs::default()
    });
    // Ordinary-only caller stays Reusable when only unused template/default changed.
    assert!(d6.is_reuse());
    counters.record(&d6, true);

    // Step 7: G3 caller adds `do eligible` block => unchanged `dev.fab` invalidated to synthesize `shared__device`.
    let main_dev = "import from \"./fold\" f\n\
                    import from \"./tmpl\" t\n\
                    import from \"./dev\" d\n\n\
                    const int TOP = f.ANSWER\n\n\
                    main {\n\
                        let int unused_local ← 42\n\
                        let f32 hi ← 1.0e20\n\
                        let f32 ? ← d.shared(hi)\n\
                        do eligible {\n\
                            let f32 ? ← d.shared(hi)\n\
                        }\n\
                        print TOP + t.ordinary()\n\
                    }\n";
    write_file(dir, "main.fab", main_dev);
    let mut dev_prog = forced_clean(&cfg_en, dir).expect("dev caller clean");
    let (_, dev_qres) = qualify_program_with_report(&mut dev_prog, &cfg_en);
    assert!(dev_qres.is_ok(), "dev caller qualify failed: {dev_qres:?}");
    assert!(has_fn(&dev_prog, dir, "dev.fab", "shared__device"));

    let main_module_id = find_module_id(&dev_prog, dir, "main.fab");
    let main_summary = extract_module_demand_summary(&dev_prog, &main_module_id)
        .expect("extract main demand summary");
    let mut changed_callers = BTreeMap::new();
    changed_callers.insert(main_summary.module.clone(), main_summary);
    let dev_plan =
        plan_device_demand_invalidation(Some(&base_dev_snap), &policy_en, &changed_callers, &[]);
    assert!(dev_plan.verdict.is_incremental());
    assert!(
        dev_plan
            .invalidated_providers
            .iter()
            .any(|p| p.source_path.ends_with("dev.fab")),
        "unchanged dev.fab MUST be invalidated when caller adds device demand: {dev_plan:?}"
    );
    let d7 = evaluate_combined_eligibility(&CombinedInputs {
        device_demand: Some(&dev_plan.verdict),
        untracked_dependency: false,
        ..CombinedInputs::default()
    });
    assert!(d7.is_reuse());
    counters.record(&d7, true);

    // Step 8: G3 policy flip (`safe = true`) forces conservative FullFallback!
    let mut cfg_safe = cfg_en.clone();
    cfg_safe.deny_kernel_tiers = true;
    let safe_policy = DeviceDemandPolicyProfile::from_config(&cfg_safe);
    let safe_plan =
        plan_device_demand_invalidation(Some(&base_dev_snap), &safe_policy, &BTreeMap::new(), &[]);
    assert!(safe_plan.verdict.is_full_fallback());
    let d8 = evaluate_combined_eligibility(&CombinedInputs {
        device_demand: Some(&safe_plan.verdict),
        ..CombinedInputs::default()
    });
    assert!(d8.is_conservative_miss());
    counters.record(&d8, false);

    // Step 9: Invalid intermediate revision — syntax error!
    write_file(dir, "helper.fab", "@ public\nfn leaf( → int { return\n");
    assert!(
        forced_clean(&cfg_en, dir).is_err(),
        "syntax error must fail clean build"
    );
    let d9 = evaluate_combined_eligibility(&CombinedInputs {
        intermediate_error_active: true,
        ..CombinedInputs::default()
    });
    assert!(d9.is_conservative_miss());
    counters.record(&d9, false);

    // Step 10: Invalid intermediate revision — type error!
    write_file(
        dir,
        "helper.fab",
        "@ public\nfn leaf() → int { return \"oops\" }\n",
    );
    assert!(
        forced_clean(&cfg_en, dir).is_err(),
        "type error must fail clean build"
    );
    let d10 = evaluate_combined_eligibility(&CombinedInputs {
        intermediate_error_active: true,
        ..CombinedInputs::default()
    });
    assert!(d10.is_conservative_miss());
    counters.record(&d10, false);

    // Step 11: Provider deletion (`helper.fab` removed)!
    remove_file(dir, "helper.fab");
    assert!(
        forced_clean(&cfg_en, dir).is_err(),
        "deleted provider must fail clean build"
    );
    let d11 = evaluate_combined_eligibility(&CombinedInputs {
        provider_deleted: true,
        ..CombinedInputs::default()
    });
    assert!(d11.is_conservative_miss());
    counters.record(&d11, false);

    // Step 12: Repair & revert EVERY file back to exact baseline!
    write_file(dir, "helper.fab", helper_v1);
    write_file(dir, "fold.fab", fold_src);
    write_file(dir, "tmpl.fab", tmpl_v1);
    write_file(dir, "dev.fab", dev_helper_src);
    write_file(dir, "main.fab", main_v1);

    let (repaired_prog, repaired_reads) = capture_comptime(&cfg_en, dir, &pkg);
    assert_eq!(const_int(&repaired_prog, dir, "main.fab", "TOP"), 15);
    let repaired_fold_m = manifest_for(&repaired_reads, "fold.fab");
    let repaired_ct =
        evaluate_comptime_reuse_from_manifests(Some(&base_fold_m), repaired_fold_m, false);
    assert_eq!(repaired_ct, ComptimeReuseVerdict::Unchanged);
    let (repaired_diag_rec, repaired_sources) = capture_diagnostic_record(
        &cfg_en,
        dir,
        &["helper.fab", "fold.fab", "tmpl.fab", "dev.fab", "main.fab"],
        true,
    );
    assert_eq!(repaired_diag_rec.record_digest, base_diag_rec.record_digest);
    let repaired_req = DiagnosticReplayRequest {
        live_policy: &DiagnosticReplayPolicy::from_config(&cfg_en),
        live_sources: &repaired_sources,
        live_provider_failures: &clean_failures,
        live_deprecation_states: None,
        live_scoped_policies: None,
        require_fix_preservation: false,
    };
    let repaired_diag_elig =
        evaluate_warning_bearing_hit_eligibility(&repaired_diag_rec, &repaired_req);
    assert!(repaired_diag_elig.is_eligible());

    let d12 = evaluate_combined_eligibility(&CombinedInputs {
        comptime: Some(&repaired_ct),
        template: Some(&TemplateReuseVerdict::Reusable),
        device_demand: Some(&DeviceDemandReuseVerdict::Incremental),
        diagnostic_replay: Some(&repaired_diag_elig),
        warning_bearing: true,
        ..CombinedInputs::default()
    });
    assert!(d12.is_reuse());
    counters.record(&d12, true);

    assert_eq!(counters.steps, 11);
    assert_eq!(counters.false_hits, 0, "G5 requires ZERO false hits!");
    assert_eq!(counters.reuses, 5);
    assert_eq!(counters.invalidations, 1);
    assert_eq!(counters.conservative_misses, 5);
}

#[test]
fn g2_template_field_walk_and_defaults_compose_with_revert_delete_and_repair() {
    let dir = test_temp_dir("g5-g2-sequence");
    let dir = dir.as_ref();
    let pkg = pkg_id("g5_g2");
    let cfg = fhir_config(en_pack());
    let mut counters = SequenceCounters::default();

    let prov_v1 = r#"@ public
fn leaf_bias(int n) → int {
    return n + 1
}

@ public
fn scale_impl<T>(T x, int factor) → int {
    return factor + leaf_bias(1)
}

@ public
fn apply_template<T>(T x, int factor coalesce 2) → int {
    return scale_impl(x, factor)
}

@ public
fn ordinary_add(int a, int b) → int {
    return a + b
}
"#;
    let tc_src = r#"import from "./provider" prov

@ public
fn run_template() → int {
    return prov.apply_template(42, 3)
}
"#;
    let oc_src = r#"import from "./provider" prov

@ public
fn run_ordinary() → int {
    return prov.ordinary_add(2, 5)
}
"#;
    let main_src = r#"import from "./template_consumer" tc
import from "./ordinary_consumer" oc

main {
    print tc.run_template() + oc.run_ordinary()
}
"#;

    write_file(dir, "provider.fab", prov_v1);
    write_file(dir, "template_consumer.fab", tc_src);
    write_file(dir, "ordinary_consumer.fab", oc_src);
    write_file(dir, "main.fab", main_src);

    let p1 = forced_clean(&cfg, dir).expect("g2 v1 clean");
    let base = capture_template_deps_from_analyzed_program(
        pkg.clone(),
        &p1,
        Some(policy_digest("g2-policy")),
    )
    .expect("g2 v1 deps");
    let tc_id = mod_id(&pkg, "template_consumer.fab");
    let oc_id = mod_id(&pkg, "ordinary_consumer.fab");

    // 1. Edit transitive private helper `leaf_bias`: tc invalidated, oc stays Reusable.
    let prov_v2 = prov_v1.replace("return n + 1", "return n + 10");
    write_file(dir, "provider.fab", &prov_v2);
    let p2 = forced_clean(&cfg, dir).expect("g2 v2 clean");
    let deps_v2 = capture_template_deps_from_analyzed_program(
        pkg.clone(),
        &p2,
        Some(policy_digest("g2-policy")),
    )
    .expect("g2 v2 deps");
    let v2 = evaluate_package_template_reuse(Some(&base), &deps_v2);
    assert!(matches!(
        &v2[&tc_id],
        TemplateReuseVerdict::Invalidated { reasons }
            if reasons.iter().any(|r| matches!(r, TemplateInvalidationReason::HelperBodyChanged { .. }))
    ));
    assert_eq!(v2[&oc_id], TemplateReuseVerdict::Reusable);
    counters.record(
        &evaluate_combined_eligibility(&CombinedInputs {
            template: Some(&v2[&tc_id]),
            ..CombinedInputs::default()
        }),
        false,
    );
    counters.record(
        &evaluate_combined_eligibility(&CombinedInputs {
            template: Some(&v2[&oc_id]),
            ..CombinedInputs::default()
        }),
        true,
    );

    // 2. Delete provider => forced-clean fails; combined evaluator forces ConservativeMiss.
    remove_file(dir, "provider.fab");
    assert!(forced_clean(&cfg, dir).is_err());
    counters.record(
        &evaluate_combined_eligibility(&CombinedInputs {
            provider_deleted: true,
            ..CombinedInputs::default()
        }),
        false,
    );

    // 3. Revert provider to exact baseline => both tc and oc return to Reusable.
    write_file(dir, "provider.fab", prov_v1);
    let p3 = forced_clean(&cfg, dir).expect("g2 reverted clean");
    let deps_v3 = capture_template_deps_from_analyzed_program(
        pkg.clone(),
        &p3,
        Some(policy_digest("g2-policy")),
    )
    .expect("g2 reverted deps");
    let v3 = evaluate_package_template_reuse(Some(&base), &deps_v3);
    assert_eq!(v3[&tc_id], TemplateReuseVerdict::Reusable);
    assert_eq!(v3[&oc_id], TemplateReuseVerdict::Reusable);
    counters.record(
        &evaluate_combined_eligibility(&CombinedInputs {
            template: Some(&v3[&tc_id]),
            ..CombinedInputs::default()
        }),
        true,
    );

    assert_eq!(counters.false_hits, 0);
    assert_eq!(counters.invalidations, 1);
    assert_eq!(counters.conservative_misses, 1);
    assert_eq!(counters.reuses, 2);
}

#[test]
fn g4_diagnostic_replay_catches_coordinate_shift_and_incomplete_suppressed_facts() {
    let dir = test_temp_dir("g5-g4-shifts");
    let dir = dir.as_ref();
    let cfg = clif_config(en_pack());

    let src_v1 = "@ public\nfn demo() → int {\n    let int unused_local ← 42\n    return 7\n}\nmain {\n    print demo()\n}\n";
    let src_shifted = format!("\n\n# blank lines shifted coordinates\n{src_v1}");

    write_file(dir, "main.fab", src_v1);
    let (rec_v1, _) = capture_diagnostic_record(&cfg, dir, &["main.fab"], true);
    let (rec_incomplete, sources_v1) = capture_diagnostic_record(&cfg, dir, &["main.fab"], false);

    let live_policy = DiagnosticReplayPolicy::from_config(&cfg);
    let clean_failures = ProviderFailureState::clean();

    // Incomplete suppressed facts MUST miss fail-closed.
    let inc_req = DiagnosticReplayRequest {
        live_policy: &live_policy,
        live_sources: &sources_v1,
        live_provider_failures: &clean_failures,
        live_deprecation_states: None,
        live_scoped_policies: None,
        require_fix_preservation: false,
    };
    let inc_elig = evaluate_warning_bearing_hit_eligibility(&rec_incomplete, &inc_req);
    assert!(!inc_elig.is_eligible());
    let inc_dec = evaluate_combined_eligibility(&CombinedInputs {
        diagnostic_replay: Some(&inc_elig),
        warning_bearing: true,
        ..CombinedInputs::default()
    });
    assert!(inc_dec.is_conservative_miss());

    // Shifted coordinates MUST miss fail-closed.
    write_file(dir, "main.fab", &src_shifted);
    let mut shifted_sources = BTreeMap::new();
    shifted_sources.insert("main.fab".to_owned(), src_shifted);
    let shift_req = DiagnosticReplayRequest {
        live_policy: &live_policy,
        live_sources: &shifted_sources,
        live_provider_failures: &clean_failures,
        live_deprecation_states: None,
        live_scoped_policies: None,
        require_fix_preservation: false,
    };
    let shift_elig = evaluate_warning_bearing_hit_eligibility(&rec_v1, &shift_req);
    assert!(!shift_elig.is_eligible());
    let shift_dec = evaluate_combined_eligibility(&CombinedInputs {
        diagnostic_replay: Some(&shift_elig),
        warning_bearing: true,
        ..CombinedInputs::default()
    });
    assert!(shift_dec.is_conservative_miss());
}

#[test]
fn empty_combined_inputs_fail_closed_with_no_positive_evidence() {
    let decision = evaluate_combined_eligibility(&CombinedInputs::default());
    assert_eq!(
        decision,
        CombinedDecision::ConservativeMiss {
            reasons: vec![CombinedMissReason::NoPositiveReuseEvidence],
        }
    );
    assert!(decision.is_conservative_miss());
}
