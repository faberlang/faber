//! Tests for structured diagnostic capture, replay, policy evaluation, and locale-independent
//! rendering for warning-bearing IR cache hits (G4, #348).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use radix_module::diagnostics::{
    Diagnostic, DiagnosticId, Severity, render_expanded_with_pack, render_message_with_pack,
    render_plain_with_pack,
};
use radix_module::driver::{Config, DiagnosticPolicy};
use radix_module::locale::{LocalePack, workspace_locale_pack_path};

use super::*;
use crate::analyze::{AnalysisSeams, analyze_package, apply_remaining_diagnostic_policy};
use crate::discovery::PackageSpec;
use crate::ir_cache::{
    BlobStore, DeclarationSummary, LogicalModuleId, PackageInstanceId,
    compute_non_device_semantic_digest,
};
use crate::library::LibraryResolver;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load en locale pack")
}

fn la_pack() -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("load la locale pack")
}

fn default_locale_loader(
    _input: &Path,
    locale: Option<&str>,
) -> Result<Option<LocalePack>, Box<Diagnostic>> {
    let id = locale.unwrap_or("en");
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(id)).map_err(|err| {
        Box::new(
            Diagnostic::error(format!("failed to load {id} locale pack: {err}"))
                .with_phase(DiagnosticPhase::Lex),
        )
    })?;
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

fn test_seams() -> AnalysisSeams {
    AnalysisSeams {
        locale_loader: default_locale_loader,
        manifest_validator: accept_manifest,
        resolver_for_package: empty_resolver,
    }
}

fn write_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir parent");
    }
    fs::write(path, content).expect("write fixture file");
}

fn capture_record_from_package(
    config: &Config,
    entry: &Path,
    policy_scope_mode: DiagnosticPolicyScopeMode,
    suppressed_facts_complete: bool,
    producer_suppressed_count: u64,
    extra_sources: &[(&str, &str)],
) -> (
    DiagnosticReplayRecord,
    BTreeMap<String, String>,
    Vec<Diagnostic>,
) {
    let mut sources = BTreeMap::new();
    let entry_text = fs::read_to_string(entry).expect("read entry");
    sources.insert("main.fab".to_owned(), entry_text);
    for (rel, content) in extra_sources {
        sources.insert((*rel).to_owned(), (*content).to_owned());
    }

    let analyzed = analyze_package(config, entry, &test_seams()).expect("clean analyze_package");
    let raw_diags = analyzed.diagnostics.clone();

    let producer_policy = DiagnosticReplayPolicy::from_config(config);
    let mut modules = BTreeMap::new();
    for (rel, text) in &sources {
        let mut scoped_policies = Vec::new();
        let mut dep_spans = Vec::new();
        let mut has_deprecated_decls = false;
        if let Some(node) = analyzed.nodes.values().find(|n| {
            n.path.file_name().and_then(|s| s.to_str())
                == Path::new(rel).file_name().and_then(|s| s.to_str())
        }) {
            scoped_policies = node
                .analysis
                .scoped_policies
                .iter()
                .map(RecordedScopedPolicy::from_semantic)
                .collect();
            has_deprecated_decls = text.contains("@ faber deprecated");
            if has_deprecated_decls
                && let Some(first_span) = node
                    .analysis
                    .hir
                    .items
                    .iter()
                    .find_map(|_| None::<CachedDiagnosticSpan>)
            {
                dep_spans.push(first_span);
            }
        }
        let deprecation = RecordedDeprecationState::build(
            &producer_policy.edition,
            dep_spans,
            has_deprecated_decls,
        );
        modules.insert(
            rel.clone(),
            ModuleDiagnosticState {
                source_path: rel.clone(),
                source_sha256: Sha256Hex::of_bytes(text.as_bytes()),
                scoped_policies,
                deprecation,
            },
        );
    }

    let facts = raw_diags
        .iter()
        .enumerate()
        .map(|(idx, diag)| {
            let rel_path = Path::new(&diag.file)
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|name| sources.contains_key(*name))
                .map(str::to_owned);
            let source_text = rel_path
                .as_deref()
                .and_then(|path| sources.get(path).map(String::as_str));
            ReplayedDiagnosticFact::from_diagnostic(
                u32::try_from(idx).expect("index fits u32"),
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
        policy_scope_mode,
        suppressed_facts_complete,
        producer_suppressed_count,
        modules,
        ProviderFailureState::clean(),
        facts,
    )
    .expect("build replay record");

    (record, sources, raw_diags)
}

fn baseline_severity_for(diag: &Diagnostic) -> Severity {
    if let Some(id) = diag.diagnostic_id() {
        id.severity()
    } else {
        diag.severity
    }
}

#[test]
fn dimension_1_exact_warning_bearing_repeat_matches_clean_run_and_persists_in_blob_store() {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("main.fab");
    let source = r#"@ public
fn demo() → signed {
    let signed unused_local ← 42
    return 7
}
main {
    print demo()
}
"#;
    write_file(&entry, source);

    let config = Config::default().with_locale_pack(en_pack());
    let (record, sources, mut clean_diags) = capture_record_from_package(
        &config,
        &entry,
        DiagnosticPolicyScopeMode::WithScopes,
        true,
        0,
        &[],
    );
    apply_remaining_diagnostic_policy(&mut clean_diags, &config.diagnostic_policy);
    assert!(
        record.is_warning_bearing(),
        "fixture must emit real warnings/advisories: {clean_diags:?}"
    );
    assert!(
        clean_diags
            .iter()
            .any(|d| d.diagnostic_id() == Some(DiagnosticId::IoFormDeprecated)),
        "expected IoFormDeprecated in {clean_diags:?}"
    );

    // Persist through BlobStore and reload strictly by verified digest.
    let store_root = dir.path().join("ir-store");
    let store = BlobStore::new(&store_root);
    let blob_digest = publish_diagnostic_replay_blob(&store, &record).expect("publish replay blob");
    let reloaded = load_diagnostic_replay_blob(&store, &blob_digest).expect("reload replay blob");
    assert_eq!(reloaded, record);

    // Verify catalogued diagnostic facts never persisted English/Latin prose.
    let json = reloaded.to_canonical_json().expect("canonical json");
    assert!(
        !json.contains("deprecated form") && !json.contains("obsolet"),
        "replay record must never persist rendered catalog prose: {json}"
    );

    let live_policy = DiagnosticReplayPolicy::from_config(&config);
    let clean_failures = ProviderFailureState::clean();
    let request = DiagnosticReplayRequest {
        live_policy: &live_policy,
        live_sources: &sources,
        live_provider_failures: &clean_failures,
        live_deprecation_states: None,
        live_scoped_policies: None,
        require_fix_preservation: false,
    };

    let eligibility = evaluate_warning_bearing_hit_eligibility(&reloaded, &request);
    assert!(eligibility.is_eligible(), "{eligibility:?}");

    let pack = en_pack();
    let DiagnosticReplayOutcome::Hit(hit) =
        replay_diagnostics_for_hit(&reloaded, &request, Some(&pack))
    else {
        panic!("expected replay hit");
    };
    assert!(hit.locale_rendered);
    assert_eq!(hit.diagnostics.len(), clean_diags.len());
    assert_eq!(hit.error_count, 0);
    assert!(!hit.has_errors);

    for (idx, ((replayed, clean), rendered)) in hit
        .diagnostics
        .iter()
        .zip(clean_diags.iter())
        .zip(hit.rendered.iter())
        .enumerate()
    {
        assert_eq!(
            replayed.diagnostic_id(),
            clean.diagnostic_id(),
            "diag #{idx} id"
        );
        assert_eq!(replayed.code, clean.code, "diag #{idx} code");
        assert_eq!(
            replayed.error_kind, clean.error_kind,
            "diag #{idx} error_kind"
        );
        assert_eq!(replayed.severity, clean.severity, "diag #{idx} severity");
        assert_eq!(replayed.phase, clean.phase, "diag #{idx} phase");
        assert_eq!(replayed.file, clean.file, "diag #{idx} file");
        assert_eq!(replayed.span, clean.span, "diag #{idx} span");
        assert_eq!(replayed.line, clean.line, "diag #{idx} line");
        assert_eq!(
            replayed.source_line, clean.source_line,
            "diag #{idx} source_line"
        );
        assert_eq!(replayed.args, clean.args, "diag #{idx} args");

        let clean_plain = render_plain_with_pack(clean, &pack).expect("clean plain");
        let clean_expanded = render_expanded_with_pack(clean, &pack).expect("clean expanded");
        let clean_rendered = render_message_with_pack(clean, Some(&pack));
        let RenderedReplayedDiagnostic {
            plain,
            expanded,
            message: rendered_text,
        } = rendered;
        assert_eq!(*plain, clean_plain, "diag #{idx} plain");
        assert_eq!(*expanded, clean_expanded, "diag #{idx} expanded");
        assert_eq!(*rendered_text, clean_rendered, "diag #{idx} message");
    }
}

#[test]
fn dimension_2_line_shifted_spans_preserve_semantic_digest_but_miss_diagnostic_replay() {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("main.fab");
    let source_v1 = r#"@ public
fn compute(signed x) → signed {
    return x + 1
}
main {
    print compute(3)
}
"#;
    let source_v2 = format!("\n\n# inserted comment\n{source_v1}");

    write_file(&entry, source_v1);
    let config = Config::default().with_locale_pack(en_pack());
    let (record_v1, _, diags_v1) = capture_record_from_package(
        &config,
        &entry,
        DiagnosticPolicyScopeMode::WithScopes,
        true,
        0,
        &[],
    );
    let pkg = PackageInstanceId::new("demo", "0.1.0", "root").expect("pkg");
    let mod_id = LogicalModuleId::new(pkg, "main.fab").expect("mod id");
    let analyzed_v1 = analyze_package(&config, &entry, &test_seams()).expect("analyze v1");
    let iface_v1 = analyzed_v1
        .nodes
        .values()
        .next()
        .expect("node v1")
        .file_interface
        .clone();
    let summary_v1 =
        DeclarationSummary::from_file_interface(mod_id.clone(), &iface_v1).expect("sum v1");
    let digest_v1 = compute_non_device_semantic_digest(&summary_v1, false, false, false, false)
        .expect("digest v1");

    // Shift lines in source_v2.
    write_file(&entry, &source_v2);
    let analyzed_v2 = analyze_package(&config, &entry, &test_seams()).expect("analyze v2");
    let iface_v2 = analyzed_v2
        .nodes
        .values()
        .next()
        .expect("node v2")
        .file_interface
        .clone();
    let summary_v2 = DeclarationSummary::from_file_interface(mod_id, &iface_v2).expect("sum v2");
    let digest_v2 = compute_non_device_semantic_digest(&summary_v2, false, false, false, false)
        .expect("digest v2");

    // Normalized semantic interface digest stays unchanged across blank-line/comment shifts!
    assert_eq!(digest_v1, digest_v2);

    // Diagnostic replay MUST strictly detect the shift and miss fail-closed (never stale line/span).
    let mut shifted_sources = BTreeMap::new();
    shifted_sources.insert("main.fab".to_owned(), source_v2.clone());
    let live_policy = DiagnosticReplayPolicy::from_config(&config);
    let clean_failures = ProviderFailureState::clean();
    let request = DiagnosticReplayRequest {
        live_policy: &live_policy,
        live_sources: &shifted_sources,
        live_provider_failures: &clean_failures,
        live_deprecation_states: None,
        live_scoped_policies: None,
        require_fix_preservation: false,
    };
    let outcome = replay_diagnostics_for_hit(&record_v1, &request, Some(&en_pack()));
    let DiagnosticReplayOutcome::Miss(reasons) = outcome else {
        panic!("expected fail-closed miss on line-shifted source");
    };
    assert!(
        reasons
            .iter()
            .any(|r| matches!(r, DiagnosticReplayMissReason::SourceCoordinatesShifted { source_path, .. } if source_path == "main.fab")),
        "expected SourceCoordinatesShifted, got {reasons:?}"
    );

    // Recomputing against shifted source yields exact updated line numbers.
    let diags_v2 = &analyzed_v2.diagnostics;
    let line_v1 = diags_v1
        .iter()
        .find(|d| d.diagnostic_id() == Some(DiagnosticId::IoFormDeprecated))
        .and_then(|d| d.line)
        .expect("v1 line");
    let line_v2 = diags_v2
        .iter()
        .find(|d| d.diagnostic_id() == Some(DiagnosticId::IoFormDeprecated))
        .and_then(|d| d.line)
        .expect("v2 line");
    assert_eq!(line_v2, line_v1 + 3);

    // Also prove direct coordinate verification rejects tampered line/col even on same source.
    let fact = record_v1
        .diagnostics
        .iter()
        .find(|f| f.diagnostic_id.as_deref() == Some("W0064"))
        .expect("W0064 fact");
    let mut bad_fact = fact.clone();
    bad_fact.line = fact.line.map(|line| line + 1);
    assert!(matches!(
        bad_fact.verify_coordinates(source_v1),
        Err(DiagnosticReplayMissReason::CoordinateMismatch { .. })
    ));
}

#[test]
fn dimension_3_deprecation_changes_miss_fail_closed_and_match_clean_run() {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("main.fab");
    let source_clean = r#"@ public
fn api() → signed { return 1 }
@ public
fn caller() → signed { return api() }
"#;
    let source_deprecated = r#"@ public
@ faber deprecated "use api_v2"
fn api() → signed { return 1 }
@ public
fn caller() → signed { return api() }
"#;

    write_file(&entry, source_clean);
    let config = Config::default().with_locale_pack(en_pack());
    let (record_clean, sources_clean, diags_clean) = capture_record_from_package(
        &config,
        &entry,
        DiagnosticPolicyScopeMode::DeprecatedOnlyWithScopes,
        true,
        0,
        &[],
    );
    assert!(
        diags_clean
            .iter()
            .all(|d| d.diagnostic_id() != Some(DiagnosticId::DeprecatedApiUse))
    );

    // Now mark `api()` `@ faber deprecated`.
    write_file(&entry, source_deprecated);
    let analyzed_dep = analyze_package(&config, &entry, &test_seams()).expect("analyze deprecated");
    assert!(
        analyzed_dep
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse))
    );

    // Replay against modified source misses.
    let mut sources_dep = BTreeMap::new();
    sources_dep.insert("main.fab".to_owned(), source_deprecated.to_owned());
    let live_policy = DiagnosticReplayPolicy::from_config(&config);
    let clean_failures = ProviderFailureState::clean();
    let miss_on_edit = evaluate_warning_bearing_hit_eligibility(
        &record_clean,
        &DiagnosticReplayRequest {
            live_policy: &live_policy,
            live_sources: &sources_dep,
            live_provider_failures: &clean_failures,
            live_deprecation_states: None,
            live_scoped_policies: None,
            require_fix_preservation: false,
        },
    );
    assert!(!miss_on_edit.is_eligible());

    // Even with identical source bytes, changed deprecation state metadata MUST miss fail-closed.
    let mut changed_dep_states = BTreeMap::new();
    changed_dep_states.insert(
        "main.fab".to_owned(),
        RecordedDeprecationState::build(
            &live_policy.edition,
            vec![CachedDiagnosticSpan { start: 0, end: 20 }],
            true,
        ),
    );
    let miss_on_dep_state = evaluate_warning_bearing_hit_eligibility(
        &record_clean,
        &DiagnosticReplayRequest {
            live_policy: &live_policy,
            live_sources: &sources_clean,
            live_provider_failures: &clean_failures,
            live_deprecation_states: Some(&changed_dep_states),
            live_scoped_policies: None,
            require_fix_preservation: false,
        },
    );
    assert!(
        miss_on_dep_state.miss_reasons().iter().any(|r| matches!(
            r,
            DiagnosticReplayMissReason::DeprecationStateChanged { .. }
        )),
        "{miss_on_dep_state:?}"
    );
}

#[test]
fn dimension_4_suppression_and_lint_level_changes_require_complete_suppressed_facts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("main.fab");
    let source = r#"
@ public
@ faber deprecated "use v2"
fn old_fn() → signed { return 1 }
@ public
@ faber allow(deprecated)
fn scoped() → signed { return old_fn() }
@ public
fn sibling() → signed { return old_fn() }
"#;
    write_file(&entry, source);

    // Part A: If producer dropped a suppressed warning without preserving pre-policy facts
    // (`suppressed_facts_complete = false`), replay MUST miss fail-closed.
    let allow_config = Config::default()
        .with_locale_pack(en_pack())
        .with_diagnostic_policy(DiagnosticPolicy::default().with_allow("deprecated"));
    let (incomplete_record, sources, _) = capture_record_from_package(
        &allow_config,
        &entry,
        DiagnosticPolicyScopeMode::DeprecatedOnlyWithScopes,
        false,
        1,
        &[],
    );
    let deny_dep_policy = DiagnosticReplayPolicy::from_config(
        &Config::default().with_diagnostic_policy(DiagnosticPolicy::deny_deprecated()),
    );
    let clean_failures = ProviderFailureState::clean();
    let miss = evaluate_warning_bearing_hit_eligibility(
        &incomplete_record,
        &DiagnosticReplayRequest {
            live_policy: &deny_dep_policy,
            live_sources: &sources,
            live_provider_failures: &clean_failures,
            live_deprecation_states: None,
            live_scoped_policies: None,
            require_fix_preservation: false,
        },
    );
    assert!(
        miss.miss_reasons().iter().any(|r| matches!(
            r,
            DiagnosticReplayMissReason::SuppressedFactsIncomplete { .. }
        )),
        "expected SuppressedFactsIncomplete, got {miss:?}"
    );

    // Part B: With complete pre-policy facts preserved (captured under `warn`),
    // replaying across `default`, `allow`, `warn`, and `deny-deprecated` matches clean builds!
    let source_unscoped = r#"
@ public
@ faber deprecated "use v2"
fn old_fn() → signed { return 1 }
@ public
fn sibling() → signed { return old_fn() }
"#;
    write_file(&entry, source_unscoped);
    let base_config = Config::default().with_locale_pack(en_pack());
    let (complete_record, unscoped_sources, base_diags) = capture_record_from_package(
        &base_config,
        &entry,
        DiagnosticPolicyScopeMode::WithScopes,
        true,
        0,
        &[],
    );
    assert!(
        base_diags
            .iter()
            .any(|d| d.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse))
    );

    for (label, policy) in [
        ("default", DiagnosticPolicy::default()),
        (
            "allow",
            DiagnosticPolicy::default().with_allow("deprecated"),
        ),
        ("warn", DiagnosticPolicy::default().with_warn("deprecated")),
        ("deny_deprecated", DiagnosticPolicy::deny_deprecated()),
    ] {
        let cfg = Config::default()
            .with_locale_pack(en_pack())
            .with_diagnostic_policy(policy.clone());
        let clean_result = analyze_package(&cfg, &entry, &test_seams());
        let mut clean_diags = match clean_result {
            Ok(pkg) => pkg.diagnostics,
            Err(diags) => diags,
        };
        apply_remaining_diagnostic_policy(&mut clean_diags, &policy);
        let clean_severities: Vec<Severity> = clean_diags
            .iter()
            .filter(|d| d.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse))
            .map(|d| d.severity)
            .collect();

        let live_replay_policy = DiagnosticReplayPolicy::from_config(&cfg);
        let DiagnosticReplayOutcome::Hit(hit) = replay_diagnostics_for_hit(
            &complete_record,
            &DiagnosticReplayRequest {
                live_policy: &live_replay_policy,
                live_sources: &unscoped_sources,
                live_provider_failures: &clean_failures,
                live_deprecation_states: None,
                live_scoped_policies: None,
                require_fix_preservation: false,
            },
            Some(&en_pack()),
        ) else {
            panic!("expected hit for {label}");
        };
        let replayed_severities: Vec<Severity> = hit
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse))
            .map(|d| d.severity)
            .collect();
        assert_eq!(replayed_severities, clean_severities, "policy={label}");
        assert_eq!(
            hit.has_errors,
            clean_severities.contains(&Severity::Error),
            "has_errors mismatch for policy={label}"
        );
    }

    // Part C: Lint budget changes miss fail-closed.
    let mut changed_budget = DiagnosticReplayPolicy::from_config(&base_config);
    changed_budget.header_comment_budget = Some(0);
    let budget_miss = evaluate_warning_bearing_hit_eligibility(
        &complete_record,
        &DiagnosticReplayRequest {
            live_policy: &changed_budget,
            live_sources: &unscoped_sources,
            live_provider_failures: &clean_failures,
            live_deprecation_states: None,
            live_scoped_policies: None,
            require_fix_preservation: false,
        },
    );
    assert!(
        budget_miss
            .miss_reasons()
            .iter()
            .any(|r| matches!(r, DiagnosticReplayMissReason::LintBudgetMismatch { .. })),
        "{budget_miss:?}"
    );
}

#[test]
fn dimension_5_changed_diagnostics_locale_rerenders_structured_facts_under_new_locale() {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("main.fab");
    let source = r#"@ public
fn greet() → signed {
    let signed unused_local ← 1
    return 2
}
main {
    print greet()
}
"#;
    write_file(&entry, source);

    let en = en_pack();
    let la = la_pack();
    let config = Config::default().with_locale_pack(en.clone());
    let (record, sources, mut clean_diags) = capture_record_from_package(
        &config,
        &entry,
        DiagnosticPolicyScopeMode::WithScopes,
        true,
        0,
        &[],
    );
    apply_remaining_diagnostic_policy(&mut clean_diags, &config.diagnostic_policy);
    assert!(!clean_diags.is_empty());

    // Capture English rendered prose for comparison.
    let en_plain: Vec<String> = clean_diags
        .iter()
        .map(|d| render_plain_with_pack(d, &en).expect("en plain"))
        .collect();
    let la_clean_plain: Vec<String> = clean_diags
        .iter()
        .map(|d| render_plain_with_pack(d, &la).expect("la plain"))
        .collect();
    let la_clean_expanded: Vec<String> = clean_diags
        .iter()
        .map(|d| render_expanded_with_pack(d, &la).expect("la expanded"))
        .collect();
    let la_clean_message: Vec<String> = clean_diags
        .iter()
        .map(|d| render_message_with_pack(d, Some(&la)))
        .collect();

    // Verify en vs la actually differ for at least one diagnostic.
    assert_ne!(
        en_plain, la_clean_plain,
        "en and la locale packs must render distinct diagnostic prose"
    );

    // Replay the record captured under `en` using the NEW `la` locale pack!
    let live_policy = DiagnosticReplayPolicy::from_config(&config);
    let clean_failures = ProviderFailureState::clean();
    let DiagnosticReplayOutcome::Hit(hit) = replay_diagnostics_for_hit(
        &record,
        &DiagnosticReplayRequest {
            live_policy: &live_policy,
            live_sources: &sources,
            live_provider_failures: &clean_failures,
            live_deprecation_states: None,
            live_scoped_policies: None,
            require_fix_preservation: false,
        },
        Some(&la),
    ) else {
        panic!("expected replay hit under changed diagnostics locale");
    };

    let replayed_plain: Vec<String> = hit.rendered.iter().map(|r| r.plain.clone()).collect();
    let replayed_expanded: Vec<String> = hit.rendered.iter().map(|r| r.expanded.clone()).collect();
    let replayed_rendered: Vec<String> = hit
        .rendered
        .iter()
        .map(|RenderedReplayedDiagnostic { message: text, .. }| text.clone())
        .collect();

    assert_eq!(replayed_plain, la_clean_plain);
    assert_eq!(replayed_expanded, la_clean_expanded);
    assert_eq!(replayed_rendered, la_clean_message);
    assert_ne!(
        replayed_plain, en_plain,
        "replay must never emit stale cached English prose when active locale is Latin"
    );
}

#[test]
fn dimension_6_deny_warnings_promotes_cached_warning_bearing_hit_to_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("main.fab");
    // Unreachable statement after `return` emits a non-deprecation Warning (`W0015`/`W0016`)
    // that `--deny-warnings` promotes to Error!
    let source = r#"@ public
fn demo() → signed {
    let signed dead ← 1
    return 0
    return dead
}
"#;
    write_file(&entry, source);

    let warn_config = Config::default().with_locale_pack(en_pack());
    let (record, sources, warn_diags) = capture_record_from_package(
        &warn_config,
        &entry,
        DiagnosticPolicyScopeMode::WithScopes,
        true,
        0,
        &[],
    );
    let has_non_deprecation_warning = warn_diags.iter().any(|d| {
        d.severity == Severity::Warning
            && d.diagnostic_id().and_then(|id| id.deprecation()).is_none()
    });
    assert!(
        has_non_deprecation_warning,
        "expected a non-deprecation warning to test deny-warnings promotion, got: {warn_diags:?}"
    );

    // Build a clean baseline under `--deny-warnings`.
    let deny_config = Config::default()
        .with_locale_pack(en_pack())
        .with_diagnostic_policy(DiagnosticPolicy::deny_warnings());
    let clean_deny_res = analyze_package(&deny_config, &entry, &test_seams());
    let mut clean_deny_diags = match clean_deny_res {
        Ok(pkg) => pkg.diagnostics,
        Err(diags) => diags,
    };
    apply_remaining_diagnostic_policy(&mut clean_deny_diags, &deny_config.diagnostic_policy);
    assert!(
        clean_deny_diags.iter().any(Diagnostic::is_error),
        "clean deny-warnings build must fail with promoted error: {clean_deny_diags:?}"
    );

    // Replay the cached WARNING-bearing record under `--deny-warnings`!
    let live_policy = DiagnosticReplayPolicy::from_config(&deny_config);
    let clean_failures = ProviderFailureState::clean();
    let DiagnosticReplayOutcome::Hit(hit) = replay_diagnostics_for_hit(
        &record,
        &DiagnosticReplayRequest {
            live_policy: &live_policy,
            live_sources: &sources,
            live_provider_failures: &clean_failures,
            live_deprecation_states: None,
            live_scoped_policies: None,
            require_fix_preservation: false,
        },
        Some(&en_pack()),
    ) else {
        panic!("expected replay hit under deny-warnings");
    };
    assert!(
        hit.has_errors,
        "cached warning must promote to error under deny-warnings"
    );
    assert_eq!(
        hit.error_count,
        clean_deny_diags.iter().filter(|d| d.is_error()).count()
    );
    assert_eq!(
        hit.warning_count,
        clean_deny_diags
            .iter()
            .filter(|d| d.severity == Severity::Warning)
            .count()
    );
    assert_eq!(hit.diagnostics.len(), clean_deny_diags.len());
    for (replayed, clean) in hit.diagnostics.iter().zip(clean_deny_diags.iter()) {
        assert_eq!(replayed.diagnostic_id(), clean.diagnostic_id());
        assert_eq!(replayed.severity, clean.severity);
        assert_eq!(replayed.span, clean.span);
        assert_eq!(replayed.line, clean.line);
    }

    // Verify canonical baseline_severity check helper agrees for registry IDs.
    for diag in &warn_diags {
        assert_eq!(baseline_severity_for(diag), diag.severity);
    }
}

#[test]
fn dimension_7_failed_provider_misses_fail_closed_without_duplicating_or_losing_diagnostics() {
    let dir = tempfile::tempdir().expect("tempdir");
    let provider_path = dir.path().join("provider.fab");
    let entry_path = dir.path().join("main.fab");

    let provider_src = r#"@ public
fn broken() → signed {
    return "not an int"
}
"#;
    let entry_src = r#"import from "./provider" p
@ public
fn use_provider() → signed {
    return p.broken()
}
"#;
    write_file(&provider_path, provider_src);
    write_file(&entry_path, entry_src);

    let config = Config::default().with_locale_pack(en_pack());
    let first_err = analyze_package(&config, &entry_path, &test_seams())
        .err()
        .expect("broken provider must fail package analysis");
    let second_err = analyze_package(&config, &entry_path, &test_seams())
        .err()
        .expect("repeat broken provider must fail identically");

    // Provider error is emitted once, never duplicated, and no spurious cascading PKG001 hides it.
    assert_eq!(first_err.len(), second_err.len());
    assert!(
        first_err
            .iter()
            .any(|d| d.file.contains("provider.fab") && d.is_error()),
        "authoritative provider error missing: {first_err:?}"
    );
    assert!(
        !first_err.iter().any(|d| {
            d.diagnostic_id() == Some(DiagnosticId::PackageBuildFailed)
                && d.args.iter().any(|arg| {
                    arg.name == "issue" && arg.value == "local_import_not_analyzed_before_importer"
                })
        }),
        "cascading missing-interface PKG001 must not appear: {first_err:?}"
    );

    // Record the failed provider state and prove replay ALWAYS misses fail-closed.
    let producer_policy = DiagnosticReplayPolicy::from_config(&config);
    let mut modules = BTreeMap::new();
    let mut sources = BTreeMap::new();
    for (rel, text) in [("main.fab", entry_src), ("provider.fab", provider_src)] {
        sources.insert(rel.to_owned(), text.to_owned());
        modules.insert(
            rel.to_owned(),
            ModuleDiagnosticState {
                source_path: rel.to_owned(),
                source_sha256: Sha256Hex::of_bytes(text.as_bytes()),
                scoped_policies: Vec::new(),
                deprecation: RecordedDeprecationState::build(
                    &producer_policy.edition,
                    Vec::new(),
                    false,
                ),
            },
        );
    }
    let failed_state = ProviderFailureState {
        failed_provider_paths: BTreeSet::from(["provider.fab".to_owned()]),
        suppressed_dependent_paths: BTreeSet::from(["main.fab".to_owned()]),
        untracked_dependencies_observed: false,
        untracked_detail: None,
    };
    let facts = first_err
        .iter()
        .enumerate()
        .map(|(idx, diag)| {
            ReplayedDiagnosticFact::from_diagnostic(
                u32::try_from(idx).expect("idx"),
                DiagnosticStage::from_phase(diag.phase),
                diag,
                diag.severity,
                Some("provider.fab".to_owned()),
                Some(provider_src),
            )
        })
        .collect();
    let record = DiagnosticReplayRecord::build(
        producer_policy.clone(),
        DiagnosticPolicyScopeMode::WithScopes,
        true,
        0,
        modules,
        failed_state.clone(),
        facts,
    )
    .expect("build failed-provider record");

    let outcome = replay_diagnostics_for_hit(
        &record,
        &DiagnosticReplayRequest {
            live_policy: &producer_policy,
            live_sources: &sources,
            live_provider_failures: &failed_state,
            live_deprecation_states: None,
            live_scoped_policies: None,
            require_fix_preservation: false,
        },
        Some(&en_pack()),
    );
    let DiagnosticReplayOutcome::Miss(reasons) = outcome else {
        panic!("expected fail-closed miss on failed provider");
    };
    assert!(
        reasons
            .iter()
            .any(|r| matches!(r, DiagnosticReplayMissReason::ProviderFailed { .. })),
        "{reasons:?}"
    );
}

#[test]
fn untracked_dependencies_tampered_digest_schema_and_unknown_arg_fail_closed() {
    let source = "main {}\n";
    let policy = DiagnosticReplayPolicy::from_config(&Config::default());
    let mut sources = BTreeMap::new();
    sources.insert("main.fab".to_owned(), source.to_owned());
    let mut modules = BTreeMap::new();
    modules.insert(
        "main.fab".to_owned(),
        ModuleDiagnosticState {
            source_path: "main.fab".to_owned(),
            source_sha256: Sha256Hex::of_bytes(source.as_bytes()),
            scoped_policies: Vec::new(),
            deprecation: RecordedDeprecationState::build(&policy.edition, Vec::new(), false),
        },
    );

    let record = DiagnosticReplayRecord::build(
        policy.clone(),
        DiagnosticPolicyScopeMode::WithScopes,
        true,
        0,
        modules.clone(),
        ProviderFailureState::clean(),
        Vec::new(),
    )
    .expect("valid empty record");

    // 1. Untracked dependency observed in live run.
    let untracked = ProviderFailureState {
        untracked_dependencies_observed: true,
        untracked_detail: Some("env var read".to_owned()),
        ..ProviderFailureState::clean()
    };
    let verdict = evaluate_warning_bearing_hit_eligibility(
        &record,
        &DiagnosticReplayRequest {
            live_policy: &policy,
            live_sources: &sources,
            live_provider_failures: &untracked,
            live_deprecation_states: None,
            live_scoped_policies: None,
            require_fix_preservation: false,
        },
    );
    assert!(
        verdict
            .miss_reasons()
            .iter()
            .any(|r| matches!(r, DiagnosticReplayMissReason::UntrackedDependencies { .. }))
    );

    // 2. Tampered digest rejected.
    let mut tampered = record.clone();
    tampered.producer_suppressed_count = 99;
    let verdict = evaluate_warning_bearing_hit_eligibility(
        &tampered,
        &DiagnosticReplayRequest {
            live_policy: &policy,
            live_sources: &sources,
            live_provider_failures: &ProviderFailureState::clean(),
            live_deprecation_states: None,
            live_scoped_policies: None,
            require_fix_preservation: false,
        },
    );
    assert!(
        verdict
            .miss_reasons()
            .iter()
            .any(|r| matches!(r, DiagnosticReplayMissReason::DigestMismatch { .. }))
    );

    // 3. Unsupported schema version rejected.
    let mut bad_schema = record.clone();
    bad_schema.schema_version = 999;
    let verdict = evaluate_warning_bearing_hit_eligibility(
        &bad_schema,
        &DiagnosticReplayRequest {
            live_policy: &policy,
            live_sources: &sources,
            live_provider_failures: &ProviderFailureState::clean(),
            live_deprecation_states: None,
            live_scoped_policies: None,
            require_fix_preservation: false,
        },
    );
    assert!(verdict.miss_reasons().iter().any(|r| matches!(
        r,
        DiagnosticReplayMissReason::UnsupportedSchemaVersion { .. }
    )));

    // 4. Unknown argument key rejected fail-closed without leaking memory.
    let bad_arg_fact = ReplayedDiagnosticFact {
        order_index: 0,
        stage: DiagnosticStage::Analysis,
        phase: DiagnosticPhase::Analysis,
        diagnostic_id: Some("W0008".to_owned()),
        code: Some("W0008".to_owned()),
        error_kind: None,
        baseline_severity: ReplayedSeverity::Warning,
        producer_severity: ReplayedSeverity::Warning,
        args: vec![DiagnosticReplayArg {
            name: "completely_unknown_arg_key".to_owned(),
            value: "x".to_owned(),
        }],
        file: "main.fab".to_owned(),
        source_path: Some("main.fab".to_owned()),
        span: None,
        line: None,
        column: None,
        end_line: None,
        end_column: None,
        is_deprecation: false,
        is_envelope: false,
        envelope_message: None,
        envelope_help: None,
        has_fixes: false,
    };
    let bad_arg_record = DiagnosticReplayRecord::build(
        policy.clone(),
        DiagnosticPolicyScopeMode::WithScopes,
        true,
        0,
        modules.clone(),
        ProviderFailureState::clean(),
        vec![bad_arg_fact],
    )
    .expect("build record");
    let verdict = evaluate_warning_bearing_hit_eligibility(
        &bad_arg_record,
        &DiagnosticReplayRequest {
            live_policy: &policy,
            live_sources: &sources,
            live_provider_failures: &ProviderFailureState::clean(),
            live_deprecation_states: None,
            live_scoped_policies: None,
            require_fix_preservation: false,
        },
    );
    assert!(
        verdict
            .miss_reasons()
            .iter()
            .any(|r| matches!(r, DiagnosticReplayMissReason::UnreconstructableArg { .. }))
    );

    // 5. Fixes not preserved rejected when caller requires fix preservation.
    let fix_fact = ReplayedDiagnosticFact {
        order_index: 0,
        stage: DiagnosticStage::Analysis,
        phase: DiagnosticPhase::Analysis,
        diagnostic_id: Some("W0064".to_owned()),
        code: Some("W0064".to_owned()),
        error_kind: None,
        baseline_severity: ReplayedSeverity::Warning,
        producer_severity: ReplayedSeverity::Warning,
        args: Vec::new(),
        file: "main.fab".to_owned(),
        source_path: Some("main.fab".to_owned()),
        span: None,
        line: None,
        column: None,
        end_line: None,
        end_column: None,
        is_deprecation: true,
        is_envelope: false,
        envelope_message: None,
        envelope_help: None,
        has_fixes: true,
    };
    let fix_record = DiagnosticReplayRecord::build(
        policy.clone(),
        DiagnosticPolicyScopeMode::WithScopes,
        true,
        0,
        modules,
        ProviderFailureState::clean(),
        vec![fix_fact],
    )
    .expect("build fix record");
    let verdict = evaluate_warning_bearing_hit_eligibility(
        &fix_record,
        &DiagnosticReplayRequest {
            live_policy: &policy,
            live_sources: &sources,
            live_provider_failures: &ProviderFailureState::clean(),
            live_deprecation_states: None,
            live_scoped_policies: None,
            require_fix_preservation: true,
        },
    );
    assert!(
        verdict
            .miss_reasons()
            .iter()
            .any(|r| matches!(r, DiagnosticReplayMissReason::FixesNotPreserved { .. }))
    );
}
