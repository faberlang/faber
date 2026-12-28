//! Unit and end-to-end package tests for linked compile-time read tracking (G1, #345).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use radix_module::codegen::Target;
use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::Config;
use radix_module::file_interface::FileExportKind;
use radix_module::hir::{HirExpression, HirExpressionKind, HirItemKind, HirLiteral};

use super::*;
use crate::analyze::{
    AnalyzedProgram, AnalyzedProgramNode, analyze_package_capturing_comptime_reads,
    analyze_package_forced_source,
};
use crate::ir_cache::{
    ContractAccessSeam, DigestFreshness, INVALIDATION_PLAN_SCHEMA_VERSION,
    ImportContractEligibility, PackagePlanSnapshot, ProviderCarriageMode, ResolvedDependencyEdge,
    SummaryEligibility, UnitKind, UnitSnapshot, plan_invalidation,
};
use crate::test_support::{test_mir_seams, test_temp_dir};

fn sample_pkg() -> PackageInstanceId {
    PackageInstanceId::new("g1_demo", "0.1.0", "root").unwrap()
}

fn library_home() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native")
}

fn package_config(dir: &Path) -> Config {
    let seams = test_mir_seams();
    Config::default()
        .with_target((seams.executed_lane_target)(&Config::default(), dir).unwrap())
        .with_library_home(library_home())
}

fn fhir_config() -> Config {
    Config::default()
        .with_target(Target::HirFhir)
        .with_library_home(library_home())
}

fn write(dir: &Path, name: &str, source: &str) {
    let path = dir.join(name);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, source).unwrap();
}

fn analyze_capturing(
    config: &Config,
    dir: &Path,
    pkg: &PackageInstanceId,
) -> (
    AnalyzedProgram,
    BTreeMap<LogicalModuleId, ComptimeReadManifest>,
) {
    let seams = test_mir_seams();
    let (program, _, reads) =
        analyze_package_capturing_comptime_reads(config, dir, &seams.analysis, pkg)
            .unwrap_or_else(|diags| panic!("analysis failed: {diags:?}"));
    (program, reads)
}

fn analyze_capturing_err(config: &Config, dir: &Path, pkg: &PackageInstanceId) -> Vec<Diagnostic> {
    let seams = test_mir_seams();
    match analyze_package_capturing_comptime_reads(config, dir, &seams.analysis, pkg) {
        Ok((program, _, reads)) => panic!(
            "expected package analysis failure; got Ok with nodes={:?}, diags={:?}, reads={reads:?}",
            program
                .nodes
                .values()
                .map(|n| n.path.display().to_string())
                .collect::<Vec<_>>(),
            program.diagnostics
        ),
        Err(diags) => diags,
    }
}

fn analyze_clean(config: &Config, dir: &Path) -> AnalyzedProgram {
    let seams = test_mir_seams();
    analyze_package_forced_source(config, dir, &seams.analysis)
        .unwrap_or_else(|diags| panic!("forced-clean analysis failed: {diags:?}"))
}

fn analyze_clean_err(config: &Config, dir: &Path) -> Vec<Diagnostic> {
    let seams = test_mir_seams();
    match analyze_package_forced_source(config, dir, &seams.analysis) {
        Ok(_) => panic!("expected forced-clean analysis failure"),
        Err(diags) => diags,
    }
}

fn constant<'a>(node: &'a AnalyzedProgramNode, name: &str) -> &'a HirExpression {
    node.analysis
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Constant(konst) if node.analysis.interner.resolve(konst.name) == name => {
                Some(&konst.value)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("constant `{name}` not found"))
}

fn int_literal(expr: &HirExpression) -> i128 {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => i128::from(*value),
        other => panic!("expected signed literal, got {other:?}"),
    }
}

fn text_literal(node: &AnalyzedProgramNode, expr: &HirExpression) -> String {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::String(sym)) => {
            node.analysis.interner.resolve(*sym).to_owned()
        }
        other => panic!("expected string literal, got {other:?}"),
    }
}

fn manifest_for<'a>(
    reads: &'a BTreeMap<LogicalModuleId, ComptimeReadManifest>,
    source_path: &str,
) -> &'a ComptimeReadManifest {
    reads
        .iter()
        .find(|(id, _)| id.source_path == source_path)
        .map(|(_, m)| m)
        .unwrap_or_else(|| panic!("no ComptimeReadManifest for `{source_path}` in {reads:?}"))
}

fn logical_id(pkg: &PackageInstanceId, source_path: &str) -> LogicalModuleId {
    LogicalModuleId::new(pkg.clone(), source_path).unwrap()
}

fn diagnostic_ids(diags: &[Diagnostic]) -> Vec<(Option<DiagnosticId>, Vec<(String, String)>)> {
    diags
        .iter()
        .map(|d| {
            let mut args: Vec<(String, String)> = d
                .args
                .iter()
                .map(|a| (a.name.to_owned(), a.value.clone()))
                .collect();
            args.sort();
            (d.diagnostic_id, args)
        })
        .collect()
}

#[test]
fn manifest_round_trips_canonical_json_and_rejects_tampering_or_unknown_fields() {
    let pkg = sample_pkg();
    let mod_a = logical_id(&pkg, "a.fab");
    let mod_b = logical_id(&pkg, "b.fab");
    let mut body_reads = BTreeSet::new();
    body_reads.insert(ComptimeBodyRead {
        provider: mod_a,
        symbol: "compute".to_owned(),
        kind: ComptimeReadKind::FunctionBody,
        content_digest: Sha256Hex::of_bytes(b"body-v1"),
        source_digest: Some(Sha256Hex::of_bytes(b"src-v1")),
    });
    let mut embedded_inputs = BTreeSet::new();
    embedded_inputs.insert(ComptimeEmbeddedInput {
        path: "data/table.txt".to_owned(),
        sha256: Sha256Hex::of_bytes(b"hello"),
    });
    let mut folded_exports = BTreeMap::new();
    folded_exports.insert(
        "ANSWER".to_owned(),
        MetadataPresence::Known(SummaryConstValue::Int(15)),
    );
    let manifest = ComptimeReadManifest::build(ComptimeReadManifest {
        schema_version: COMPTIME_READS_SCHEMA_VERSION,
        module: mod_b,
        is_evaluated_shadow: true,
        validity: ComptimeReadValidity::Complete,
        body_reads,
        embedded_inputs,
        folded_exports,
        republished_summary_digest: Some(
            SemanticInterfaceDigest::parse("sig", Sha256Hex::of_bytes(b"sem-v1").as_str()).unwrap(),
        ),
        manifest_digest: Sha256Hex::of_bytes(b""),
    })
    .unwrap();

    let json = manifest.to_canonical_json().unwrap();
    let decoded = ComptimeReadManifest::from_json_verified(&json).unwrap();
    assert_eq!(decoded, manifest);
    assert!(decoded.is_evaluated_shadow);
    assert!(decoded.is_complete());

    // Tampered folded export breaks manifest digest verification.
    let mut tampered = manifest.clone();
    tampered.folded_exports.insert(
        "ANSWER".to_owned(),
        MetadataPresence::Known(SummaryConstValue::Int(16)),
    );
    assert!(tampered.verify().is_err());

    // Unknown field is rejected strictly by `deny_unknown_fields`.
    let injected = json.replacen('{', "{\"extra\":1,", 1);
    assert!(ComptimeReadManifest::from_json_verified(&injected).is_err());
}

#[test]
fn abc_value_changing_edit_reevaluates_b_republishes_and_invalidates_c() {
    let dir = test_temp_dir("g1-abc-value-change");
    let dir = dir.as_ref();
    let pkg = sample_pkg();

    write(
        dir,
        "a.fab",
        "@ public\nfn compute() → signed { return 10 + 5 }\n",
    );
    write(
        dir,
        "b.fab",
        "import from \"./a\" a\n\n\
         @ public\nconst signed ANSWER = comptime {\n    return a.compute()\n}\n",
    );
    write(
        dir,
        "main.fab",
        "import from \"./b\" b\n\n\
         const signed TOP = b.ANSWER + 1\n\n\
         main {\n    print TOP\n}\n",
    );

    let cfg = package_config(dir);
    let (base_prog, base_reads) = analyze_capturing(&cfg, dir, &pkg);
    let (_, base_main) = base_prog.node_by_path(&dir.join("main.fab")).unwrap();
    assert_eq!(int_literal(constant(base_main, "TOP")), 16);

    let base_b = manifest_for(&base_reads, "b.fab");
    assert!(base_b.is_complete());
    assert_eq!(
        base_b.folded_exports.get("ANSWER"),
        Some(&MetadataPresence::Known(SummaryConstValue::Int(15)))
    );
    assert!(
        base_b
            .body_reads
            .iter()
            .any(|r| r.provider.source_path == "a.fab"
                && r.symbol == "compute"
                && r.kind == ComptimeReadKind::FunctionBody)
    );

    // Edit A so the folded value changes (10 + 5 -> 10 + 6), keeping A's exported signature identical.
    write(
        dir,
        "a.fab",
        "@ public\nfn compute() → signed { return 10 + 6 }\n",
    );
    let (cur_prog, cur_reads) = analyze_capturing(&cfg, dir, &pkg);
    let clean_prog = analyze_clean(&cfg, dir);
    let (_, cur_main) = cur_prog.node_by_path(&dir.join("main.fab")).unwrap();
    let (_, clean_main) = clean_prog.node_by_path(&dir.join("main.fab")).unwrap();
    assert_eq!(int_literal(constant(cur_main, "TOP")), 17);
    assert_eq!(
        int_literal(constant(cur_main, "TOP")),
        int_literal(constant(clean_main, "TOP"))
    );

    let cur_b = manifest_for(&cur_reads, "b.fab");
    assert_eq!(
        cur_b.folded_exports.get("ANSWER"),
        Some(&MetadataPresence::Known(SummaryConstValue::Int(16)))
    );

    // Step 1: B MUST re-evaluate because A.compute's body digest changed.
    let reeval = evaluate_comptime_reuse_from_manifests(Some(base_b), cur_b, false);
    assert_eq!(
        reeval,
        ComptimeReuseVerdict::MustReevaluate {
            reasons: vec![ComptimeReevaluateReason::BodyReadChanged {
                provider: logical_id(&pkg, "a.fab"),
                symbol: "compute".to_owned(),
                read_kind: ComptimeReadKind::FunctionBody,
            }],
        }
    );

    // Step 2: Republished folded value changed (15 -> 16), so C MUST be invalidated.
    let downstream = decide_downstream_after_republish(base_b, cur_b);
    assert_eq!(
        downstream,
        DownstreamFoldVerdict::MustInvalidate {
            reason: DownstreamInvalidationReason::FoldedValueChanged {
                export_name: "ANSWER".to_owned(),
            },
        }
    );
}

#[test]
fn abc_value_preserving_edit_reevaluates_b_and_permits_skipping_c() {
    let dir = test_temp_dir("g1-abc-same-value");
    let dir = dir.as_ref();
    let pkg = sample_pkg();

    write(
        dir,
        "a.fab",
        "@ public\nfn compute() → signed { return 10 + 5 }\n",
    );
    write(
        dir,
        "b.fab",
        "import from \"./a\" a\n\n\
         @ public\nconst signed ANSWER = comptime {\n    return a.compute()\n}\n",
    );
    write(
        dir,
        "main.fab",
        "import from \"./b\" b\n\n\
         const signed TOP = b.ANSWER + 1\n\n\
         main {\n    print TOP\n}\n",
    );

    let cfg = package_config(dir);
    let (base_prog, base_reads) = analyze_capturing(&cfg, dir, &pkg);
    let (_, base_main) = base_prog.node_by_path(&dir.join("main.fab")).unwrap();
    assert_eq!(int_literal(constant(base_main, "TOP")), 16);
    let base_b = manifest_for(&base_reads, "b.fab");

    // Edit A's implementation body WITHOUT changing the folded value: `10 + 5` -> `7 + 8`.
    write(
        dir,
        "a.fab",
        "@ public\nfn compute() → signed { return 7 + 8 }\n",
    );
    let (cur_prog, cur_reads) = analyze_capturing(&cfg, dir, &pkg);
    let clean_prog = analyze_clean(&cfg, dir);
    let (_, cur_main) = cur_prog.node_by_path(&dir.join("main.fab")).unwrap();
    let (_, clean_main) = clean_prog.node_by_path(&dir.join("main.fab")).unwrap();
    assert_eq!(int_literal(constant(cur_main, "TOP")), 16);
    assert_eq!(
        int_literal(constant(cur_main, "TOP")),
        int_literal(constant(clean_main, "TOP"))
    );

    let cur_b = manifest_for(&cur_reads, "b.fab");
    assert_eq!(
        cur_b.folded_exports.get("ANSWER"),
        Some(&MetadataPresence::Known(SummaryConstValue::Int(15)))
    );

    // Step 1: B MUST re-evaluate because A.compute's body changed.
    assert_eq!(
        evaluate_comptime_reuse_from_manifests(Some(base_b), cur_b, false),
        ComptimeReuseVerdict::MustReevaluate {
            reasons: vec![ComptimeReevaluateReason::BodyReadChanged {
                provider: logical_id(&pkg, "a.fab"),
                symbol: "compute".to_owned(),
                read_kind: ComptimeReadKind::FunctionBody,
            }],
        }
    );

    // Step 2: B republished proven-equal folded facts (15 == 15) and matching digest => C MAY skip!
    let downstream = decide_downstream_after_republish(base_b, cur_b);
    assert!(matches!(
        downstream,
        DownstreamFoldVerdict::SkipPermitted { .. }
    ));
}

#[test]
fn transitive_helper_read_and_unrelated_edit_are_tracked_precisely() {
    let dir = test_temp_dir("g1-transitive-helper");
    let dir = dir.as_ref();
    let pkg = sample_pkg();

    write(
        dir,
        "helper.fab",
        "@ public\nfn leaf() → signed { return 5 }\n\n\
         @ public\nfn unrelated() → signed { return 100 }\n",
    );
    write(
        dir,
        "a.fab",
        "import from \"./helper\" h\n\n\
         fn private_step(signed x) → signed { return x + h.leaf() }\n\n\
         @ public\nfn compute() → signed { return private_step(10) }\n",
    );
    write(
        dir,
        "b.fab",
        "import from \"./a\" a\n\n\
         @ public\nconst signed ANSWER = comptime {\n    return a.compute()\n}\n",
    );
    write(
        dir,
        "main.fab",
        "import from \"./b\" b\n\n\
         const signed TOP = b.ANSWER\n\n\
         main {\n    print TOP\n}\n",
    );

    let cfg = package_config(dir);
    let (_, base_reads) = analyze_capturing(&cfg, dir, &pkg);
    let base_b = manifest_for(&base_reads, "b.fab");
    assert!(base_b.is_complete());
    assert!(
        base_b
            .body_reads
            .iter()
            .any(|r| r.provider.source_path == "a.fab" && r.symbol == "compute")
    );
    assert!(
        base_b
            .body_reads
            .iter()
            .any(|r| r.provider.source_path == "a.fab" && r.symbol == "private_step")
    );
    assert!(
        base_b
            .body_reads
            .iter()
            .any(|r| r.provider.source_path == "helper.fab" && r.symbol == "leaf")
    );
    assert!(!base_b.body_reads.iter().any(|r| r.symbol == "unrelated"));

    // Edit only the unrelated function in helper.fab => B stays Unchanged!
    write(
        dir,
        "helper.fab",
        "@ public\nfn leaf() → signed { return 5 }\n\n\
         @ public\nfn unrelated() → signed { return 999 }\n",
    );
    let (_, same_reads) = analyze_capturing(&cfg, dir, &pkg);
    let same_b = manifest_for(&same_reads, "b.fab");
    assert_eq!(
        evaluate_comptime_reuse_from_manifests(Some(base_b), same_b, false),
        ComptimeReuseVerdict::Unchanged
    );

    // Edit transitive helper.leaf => B re-evaluates and C is invalidated!
    write(
        dir,
        "helper.fab",
        "@ public\nfn leaf() → signed { return 9 }\n\n\
         @ public\nfn unrelated() → signed { return 999 }\n",
    );
    let (changed_prog, changed_reads) = analyze_capturing(&cfg, dir, &pkg);
    let (_, changed_main) = changed_prog.node_by_path(&dir.join("main.fab")).unwrap();
    assert_eq!(int_literal(constant(changed_main, "TOP")), 19);
    let changed_b = manifest_for(&changed_reads, "b.fab");
    assert_eq!(
        evaluate_comptime_reuse_from_manifests(Some(same_b), changed_b, false),
        ComptimeReuseVerdict::MustReevaluate {
            reasons: vec![ComptimeReevaluateReason::BodyReadChanged {
                provider: logical_id(&pkg, "helper.fab"),
                symbol: "leaf".to_owned(),
                read_kind: ComptimeReadKind::FunctionBody,
            }],
        }
    );
    assert!(matches!(
        decide_downstream_after_republish(same_b, changed_b),
        DownstreamFoldVerdict::MustInvalidate {
            reason: DownstreamInvalidationReason::FoldedValueChanged { .. }
        }
    ));
}

#[test]
fn embedded_input_edits_trigger_reevaluation_and_downstream_invalidation() {
    let dir = test_temp_dir("g1-embedded-input");
    let dir = dir.as_ref();
    let pkg = sample_pkg();

    write(dir, "data.txt", "alpha");
    write(
        dir,
        "a.fab",
        "const string RAW = embed \"data.txt\"\n\n\
         @ public\nfn tag() → string { return RAW }\n",
    );
    write(
        dir,
        "b.fab",
        "import from \"./a\" a\n\n\
         @ public\nconst string LABEL = comptime {\n    return a.tag()\n}\n",
    );
    write(
        dir,
        "main.fab",
        "import from \"./b\" b\n\n\
         const string OUT = b.LABEL\n\n\
         main {\n    print OUT\n}\n",
    );

    let cfg = package_config(dir);
    let (base_prog, base_reads) = analyze_capturing(&cfg, dir, &pkg);
    let (_, base_main) = base_prog.node_by_path(&dir.join("main.fab")).unwrap();
    assert_eq!(text_literal(base_main, constant(base_main, "OUT")), "alpha");
    let base_b = manifest_for(&base_reads, "b.fab");
    assert!(base_b.is_complete());
    assert!(
        base_b
            .embedded_inputs
            .iter()
            .any(|e| e.path == "data.txt" && e.sha256 == Sha256Hex::of_bytes(b"alpha"))
    );

    // Edit embedded data file while leaving all `.fab` source files untouched.
    write(dir, "data.txt", "beta");
    let (cur_prog, cur_reads) = analyze_capturing(&cfg, dir, &pkg);
    let clean_prog = analyze_clean(&cfg, dir);
    let (_, cur_main) = cur_prog.node_by_path(&dir.join("main.fab")).unwrap();
    let (_, clean_main) = clean_prog.node_by_path(&dir.join("main.fab")).unwrap();
    assert_eq!(text_literal(cur_main, constant(cur_main, "OUT")), "beta");
    assert_eq!(
        text_literal(cur_main, constant(cur_main, "OUT")),
        text_literal(clean_main, constant(clean_main, "OUT"))
    );

    let cur_b = manifest_for(&cur_reads, "b.fab");
    assert_eq!(
        evaluate_comptime_reuse_from_manifests(Some(base_b), cur_b, false),
        ComptimeReuseVerdict::MustReevaluate {
            reasons: vec![ComptimeReevaluateReason::EmbeddedInputChanged {
                path: "data.txt".to_owned(),
            }],
        }
    );
    assert_eq!(
        decide_downstream_after_republish(base_b, cur_b),
        DownstreamFoldVerdict::MustInvalidate {
            reason: DownstreamInvalidationReason::FoldedValueChanged {
                export_name: "LABEL".to_owned(),
            },
        }
    );
}

#[test]
fn method_and_constant_reads_are_recorded_and_invalidated() {
    let dir = test_temp_dir("g1-method-and-const");
    let dir = dir.as_ref();
    let pkg = sample_pkg();

    write(
        dir,
        "a.fab",
        "@ public\nconst signed BASE = 10\n\n\
         @ public\nclass Box {\n    mut signed n\n\n    fn get() → signed {\n        return self.n\n    }\n}\n",
    );
    write(
        dir,
        "b.fab",
        "import from \"./a\" a\n\n\
         @ public\nconst signed TOTAL = comptime {\n    let a.Box b ← a.Box { n = a.BASE }\n    return b.get()\n}\n",
    );
    write(
        dir,
        "main.fab",
        "import from \"./b\" b\n\n\
         main {\n    print b.TOTAL\n}\n",
    );

    let cfg = package_config(dir);
    let (_, base_reads) = analyze_capturing(&cfg, dir, &pkg);
    let base_b = manifest_for(&base_reads, "b.fab");
    assert!(base_b.is_complete());
    assert!(base_b.body_reads.iter().any(|r| {
        r.provider.source_path == "a.fab"
            && r.symbol == "BASE"
            && r.kind == ComptimeReadKind::ConstantValue
    }));
    assert!(base_b.body_reads.iter().any(|r| {
        r.provider.source_path == "a.fab"
            && r.symbol == "Box.get"
            && r.kind == ComptimeReadKind::MethodBody
    }));

    // Modify Box.get body (+ 5) without changing Box's signature or a.BASE.
    write(
        dir,
        "a.fab",
        "@ public\nconst signed BASE = 10\n\n\
         @ public\nclass Box {\n    mut signed n\n\n    fn get() → signed {\n        return self.n + 5\n    }\n}\n",
    );
    let (_, cur_reads) = analyze_capturing(&cfg, dir, &pkg);
    let cur_b = manifest_for(&cur_reads, "b.fab");
    assert_eq!(
        evaluate_comptime_reuse_from_manifests(Some(base_b), cur_b, false),
        ComptimeReuseVerdict::MustReevaluate {
            reasons: vec![ComptimeReevaluateReason::BodyReadChanged {
                provider: logical_id(&pkg, "a.fab"),
                symbol: "Box.get".to_owned(),
                read_kind: ComptimeReadKind::MethodBody,
            }],
        }
    );
    assert!(matches!(
        decide_downstream_after_republish(base_b, cur_b),
        DownstreamFoldVerdict::MustInvalidate {
            reason: DownstreamInvalidationReason::FoldedValueChanged { .. }
        }
    ));
}

#[test]
fn neutral_fhir_preserves_authored_hir_while_recording_evaluated_shadow_manifest() {
    let dir = test_temp_dir("g1-shadow-vs-authored");
    let dir = dir.as_ref();
    let pkg = sample_pkg();

    write(
        dir,
        "a.fab",
        "@ public\nfn compute() → signed { return 10 + 5 }\n",
    );
    write(
        dir,
        "b.fab",
        "import from \"./a\" a\n\n\
         @ public\nconst signed ANSWER = comptime {\n    return a.compute()\n}\n",
    );
    write(
        dir,
        "main.fab",
        "import from \"./b\" b\n\n\
         main {\n    print b.ANSWER\n}\n",
    );

    let cfg = fhir_config();
    let (program, reads) = analyze_capturing(&cfg, dir, &pkg);
    let (_, node_b) = program.node_by_path(&dir.join("b.fab")).unwrap();

    // Authored HIR stays un-evaluated (`Comptime(...)`).
    assert!(
        matches!(
            constant(node_b, "ANSWER").kind,
            HirExpressionKind::Comptime(_)
        ),
        "neutral FHIR node must preserve authored Comptime HIR"
    );

    // Republished FileInterface carries the folded value from the evaluated shadow.
    let export = node_b.file_interface.exports.get("ANSWER").unwrap();
    assert!(matches!(
        &export.kind,
        FileExportKind::Const(
            _,
            Some(radix_module::file_interface::InterfaceConstValue::Int(15))
        )
    ));

    // Manifest explicitly marks `is_evaluated_shadow == true` and holds folded `Int(15)`.
    let b_manifest = manifest_for(&reads, "b.fab");
    assert!(b_manifest.is_evaluated_shadow);
    assert!(b_manifest.is_complete());
    assert_eq!(
        b_manifest.folded_exports.get("ANSWER"),
        Some(&MetadataPresence::Known(SummaryConstValue::Int(15)))
    );
}

#[test]
fn unknown_or_untracked_reads_force_conservative_closure_invalidation() {
    let pkg = sample_pkg();
    let mod_b = logical_id(&pkg, "b.fab");
    let mod_c = logical_id(&pkg, "main.fab");

    let incomplete = ComptimeReadManifest::build(ComptimeReadManifest {
        schema_version: COMPTIME_READS_SCHEMA_VERSION,
        module: mod_b.clone(),
        is_evaluated_shadow: false,
        validity: ComptimeReadValidity::Incomplete {
            reasons: vec![ComptimeUnknownReadReason::UnreadableEmbeddedInput {
                path: "missing.bin".to_owned(),
            }],
        },
        body_reads: BTreeSet::new(),
        embedded_inputs: BTreeSet::new(),
        folded_exports: BTreeMap::new(),
        republished_summary_digest: None,
        manifest_digest: Sha256Hex::of_bytes(b""),
    })
    .unwrap();

    // Missing baseline manifest => ClosureInvalidation.
    assert!(matches!(
        evaluate_comptime_reuse_from_manifests(None, &incomplete, false),
        ComptimeReuseVerdict::ClosureInvalidation { .. }
    ));

    // Incomplete manifest => ClosureInvalidation AND downstream MustInvalidate.
    assert!(matches!(
        evaluate_comptime_reuse_from_manifests(Some(&incomplete), &incomplete, false),
        ComptimeReuseVerdict::ClosureInvalidation { .. }
    ));
    assert!(matches!(
        decide_downstream_after_republish(&incomplete, &incomplete),
        DownstreamFoldVerdict::MustInvalidate {
            reason: DownstreamInvalidationReason::IncompleteReads { .. }
        }
    ));

    // Invalidation planner propagates incomplete comptime reads to downstream consumer C.
    let mut units = BTreeMap::new();
    units.insert(
        mod_b.clone(),
        UnitSnapshot {
            module: mod_b.clone(),
            kind: UnitKind::LocalModule,
            source_digest: Some(Sha256Hex::of_bytes(b"b")),
            semantic_freshness: DigestFreshness::Provable(
                SemanticInterfaceDigest::parse("s", Sha256Hex::of_bytes(b"sb").as_str()).unwrap(),
            ),
            summary_eligibility: SummaryEligibility::SelfContained,
            import_contract_digest: Some(Sha256Hex::of_bytes(b"cb")),
            import_contract_eligibility: Some(ImportContractEligibility::Eligible),
            portable_hir_import_digests: Some(vec![]),
            dependencies: Vec::new(),
            unknown_body_reads: Vec::new(),
            comptime_reads: Some(incomplete),
            space_bodies_digest: None,
            export_names: vec!["ANSWER".to_owned()],
            namespace_exports: BTreeMap::new(),
        },
    );
    units.insert(
        mod_c.clone(),
        UnitSnapshot {
            module: mod_c.clone(),
            kind: UnitKind::LocalModule,
            source_digest: Some(Sha256Hex::of_bytes(b"c")),
            semantic_freshness: DigestFreshness::Provable(
                SemanticInterfaceDigest::parse("s", Sha256Hex::of_bytes(b"sc").as_str()).unwrap(),
            ),
            summary_eligibility: SummaryEligibility::SelfContained,
            import_contract_digest: Some(Sha256Hex::of_bytes(b"cc")),
            import_contract_eligibility: Some(ImportContractEligibility::Eligible),
            portable_hir_import_digests: Some(vec![]),
            dependencies: vec![ResolvedDependencyEdge {
                binding: "b".to_owned(),
                target: mod_b.clone(),
                access_seam: ContractAccessSeam::SamePackage,
                embedded_payload: false,
            }],
            unknown_body_reads: Vec::new(),
            comptime_reads: None,
            space_bodies_digest: None,
            export_names: Vec::new(),
            namespace_exports: BTreeMap::new(),
        },
    );
    let snap = PackagePlanSnapshot {
        schema_version: INVALIDATION_PLAN_SCHEMA_VERSION,
        package: pkg,
        carriage_mode: ProviderCarriageMode::OmitCarried,
        policy_fingerprint_digest: None,
        input_fingerprint: None,
        units,
        cycle_errors: Vec::new(),
        unsupported_package_seams: Vec::new(),
    };
    let plan = plan_invalidation(Some(&snap), &snap);
    assert!(!plan.units[&mod_b].frontend_analysis.is_hit());
    assert!(!plan.units[&mod_c].frontend_analysis.is_hit());
    assert!(
        plan.units[&mod_c]
            .frontend_analysis
            .reasons()
            .iter()
            .any(|r| {
                matches!(
                    r,
                    crate::ir_cache::InvalidationReason::UnknownBodyRead { unit, detail }
                        if unit == &mod_b && detail.contains("comptime_incomplete:")
                )
            })
    );
}

#[test]
fn compile_time_failure_in_provider_matches_forced_clean_diagnostics() {
    let dir = test_temp_dir("g1-comptime-failure");
    let dir = dir.as_ref();
    let pkg = sample_pkg();

    // First build succeeds.
    write(
        dir,
        "a.fab",
        "@ public\nfn compute() → signed { return 10 + 5 }\n",
    );
    write(
        dir,
        "b.fab",
        "import from \"./a\" a\n\n\
         @ public\nconst signed ANSWER = comptime {\n    return a.compute()\n}\n",
    );
    write(
        dir,
        "main.fab",
        "import from \"./b\" b\n\n\
         main {\n    print b.ANSWER\n}\n",
    );
    let cfg = package_config(dir);
    let (_, base_reads) = analyze_capturing(&cfg, dir, &pkg);
    assert!(manifest_for(&base_reads, "b.fab").is_complete());

    // Now introduce an endless loop in A without changing A's exported signature, triggering
    // `ComptimeStepLimit` during linked compile-time evaluation.
    write(
        dir,
        "a.fab",
        "@ public\nfn compute() → signed {\n    mut signed i ← 0\n    for ∞ while true {\n        i ← i + 1\n    }\n    return i\n}\n",
    );
    let tracked_diags = analyze_capturing_err(&cfg, dir, &pkg);
    let clean_diags = analyze_clean_err(&cfg, dir);

    assert!(
        tracked_diags
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ComptimeStepLimit)),
        "expected ComptimeStepLimit, got {tracked_diags:?}"
    );
    assert_eq!(
        diagnostic_ids(&tracked_diags),
        diagnostic_ids(&clean_diags),
        "tracked failure diagnostics must match forced-clean diagnostics verbatim"
    );
}

#[test]
fn canonical_body_hash_is_arena_independent_for_patterns_and_fails_closed() {
    use radix_hir::{HirPolicyDispatchArm, HirPolicyPattern};
    use radix_module::hir::{
        DefId, HirBlock, HirFunction, HirId, HirMatchArm, HirModule, HirPattern,
    };
    use radix_module::lexer::{Interner, Span};
    use radix_module::semantic::{Resolver, TypeTable};
    use radix_module::syntax::CallablePosture;
    use radix_types::{Primitive, Type};

    let pkg = sample_pkg();
    let logical = LogicalModuleId::new(pkg, "canon.fab").unwrap();
    let identity = canonical_interface_identity_for_module(&logical);

    let hash_with_intern_order = |order: &[&str], span_offset: u32, ret_err: bool| {
        let mut interner = Interner::new();
        for s in order {
            interner.intern(s);
        }
        let s_fn = interner.intern("f");
        let s_param = interner.intern("P");
        let s_member_a = interner.intern("alpha");
        let s_member_b = interner.intern("beta");
        let s_bind = interner.intern("x");
        let s_lit = interner.intern("hello");

        let mut types = TypeTable::new();
        let ty_int = types.intern(Type::Primitive(Primitive::Int));
        let ty_ret = if ret_err {
            types.intern(Type::Error)
        } else {
            ty_int
        };
        let resolver = Resolver::new();
        let hir = HirModule {
            items: Vec::new(),
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        let body_expr = HirExpression {
            id: HirId(span_offset),
            kind: HirExpressionKind::Match {
                scrutinees: vec![HirExpression {
                    id: HirId(span_offset + 1),
                    kind: HirExpressionKind::PolicyDispatch {
                        param: s_param,
                        param_span: Span::new(span_offset, span_offset + 1),
                        arms: vec![
                            HirPolicyDispatchArm {
                                pattern: HirPolicyPattern::Or(vec![
                                    HirPolicyPattern::Member(s_member_a),
                                    HirPolicyPattern::Member(s_member_b),
                                ]),
                                is_default: false,
                                body: HirExpression {
                                    id: HirId(span_offset + 2),
                                    kind: HirExpressionKind::Literal(HirLiteral::String(s_lit)),
                                    ty: Some(ty_int),
                                    span: Span::new(span_offset + 2, span_offset + 7),
                                },
                                span: Span::new(span_offset, span_offset + 10),
                            },
                            HirPolicyDispatchArm {
                                pattern: HirPolicyPattern::Wildcard,
                                is_default: true,
                                body: HirExpression {
                                    id: HirId(span_offset + 3),
                                    kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                                    ty: Some(ty_int),
                                    span: Span::new(span_offset + 11, span_offset + 12),
                                },
                                span: Span::new(span_offset + 10, span_offset + 13),
                            },
                        ],
                        exhaustive: false,
                    },
                    ty: Some(ty_int),
                    span: Span::new(span_offset, span_offset + 13),
                }],
                arms: vec![HirMatchArm {
                    patterns: vec![HirPattern::Binding(DefId(span_offset + 99), s_bind)],
                    body: HirExpression {
                        id: HirId(span_offset + 4),
                        kind: HirExpressionKind::Path(DefId(span_offset + 99)),
                        ty: Some(ty_int),
                        span: Span::new(span_offset + 14, span_offset + 15),
                    },
                    span: Span::new(span_offset, span_offset + 20),
                }],
                exhaustive: false,
            },
            ty: Some(ty_int),
            span: Span::new(span_offset, span_offset + 25),
        };
        let func = HirFunction {
            name: s_fn,
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: Some(ty_ret),
            err_ty: None,
            body: Some(HirBlock::simple(
                Vec::new(),
                Some(Box::new(body_expr)),
                Span::new(span_offset, span_offset + 30),
            )),
            posture: CallablePosture::default(),
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: true,
            is_readonly: true,
            is_static: false,
            is_arena: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
        };
        hash_hir_callable(
            &hir,
            &types,
            &interner,
            &resolver,
            &identity,
            "f",
            ComptimeReadKind::FunctionBody,
            &func,
        )
    };

    let d1 = hash_with_intern_order(&["noise_1", "noise_2"], 0, false).expect("canonical hash 1");
    let d2 = hash_with_intern_order(&["a", "b", "c", "d", "beta", "alpha"], 42, false)
        .expect("canonical hash 2");
    assert_eq!(
        d1, d2,
        "body digest must be invariant under Symbol IDs, local DefIds, HirIds, and spans"
    );

    assert!(
        hash_with_intern_order(&[], 0, true).is_err(),
        "non-canonicalizable Type::Error must fail closed"
    );
}

#[test]
fn manifest_compute_digest_returns_result_and_verifies() {
    let manifest = ComptimeReadManifest::build(ComptimeReadManifest {
        schema_version: COMPTIME_READS_SCHEMA_VERSION,
        module: LogicalModuleId::new(sample_pkg(), "m.fab").unwrap(),
        is_evaluated_shadow: false,
        validity: ComptimeReadValidity::Incomplete {
            reasons: vec![ComptimeUnknownReadReason::MissingProviderNode {
                module: "p.fab".to_owned(),
            }],
        },
        body_reads: BTreeSet::new(),
        embedded_inputs: BTreeSet::new(),
        folded_exports: BTreeMap::from([(
            "ANSWER".to_owned(),
            MetadataPresence::Known(SummaryConstValue::Int(42)),
        )]),
        republished_summary_digest: None,
        manifest_digest: Sha256Hex::of_bytes(b"placeholder"),
    })
    .unwrap();
    let recomputed = manifest.compute_digest().expect("compute_digest ok");
    assert_eq!(recomputed, manifest.manifest_digest);
    manifest.verify().expect("verify ok");
}
