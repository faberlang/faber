use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use radix_module::codegen::Target;
use radix_module::driver::Config;
use tempfile::TempDir;

use super::{
    AuditOutcome, INVALIDATION_PLAN_SCHEMA_VERSION, InvalidationReason, LogicalModuleId,
    PackageInstanceId, PackagePlanSnapshot, ProviderCarriageMode, ResolvedDependencyEdge,
    StagePrediction, UnitGroundTruth, UnitKind, UnitSnapshot, audit_plan_against_fresh_builds,
    capture_snapshot_from_analyzed_program, plan_invalidation,
};
use crate::analyze::analyze_package_spec;
use crate::discovery::discover_package;
use crate::ir_cache::{
    ContractAccessSeam, DeclarationSummary, DigestFreshness, ImportContractEligibility,
    LiveProviderRequirement, SemanticInterfaceDigest, Sha256Hex, SummaryEligibility,
    UnsupportedSeamReason, compute_semantic_digest,
};
use crate::library::{LibraryInterfaceCache, LibraryResolver, library_cached_file_interface};
use crate::test_support::test_analysis_seams;

fn pkg(name: &str, version: &str, source_id: &str) -> PackageInstanceId {
    PackageInstanceId::new(name, version, source_id).expect("valid package id")
}

fn mod_id(package: &PackageInstanceId, path: &str) -> LogicalModuleId {
    LogicalModuleId::new(package.clone(), path).expect("valid logical module id")
}

fn sha(label: &str) -> Sha256Hex {
    Sha256Hex::of_bytes(label.as_bytes())
}

fn sem_digest(label: &str) -> DigestFreshness {
    let hex = sha(label);
    DigestFreshness::Provable(
        SemanticInterfaceDigest::parse("semantic_digest", hex.as_str()).expect("valid digest"),
    )
}

fn local_unit(
    module: LogicalModuleId,
    source_label: &str,
    semantic_label: &str,
    deps: Vec<ResolvedDependencyEdge>,
) -> UnitSnapshot {
    UnitSnapshot {
        module,
        kind: UnitKind::LocalModule,
        source_digest: Some(sha(source_label)),
        semantic_freshness: sem_digest(semantic_label),
        summary_eligibility: SummaryEligibility::SelfContained,
        import_contract_digest: Some(sha(&format!("contract:{source_label}:{deps:?}"))),
        import_contract_eligibility: Some(ImportContractEligibility::Eligible),
        portable_hir_import_digests: Some(vec![
            sha(&format!("portable:{semantic_label}"))
                .as_str()
                .to_owned(),
        ]),
        dependencies: deps,
        unknown_body_reads: Vec::new(),
        comptime_reads: None,
        space_bodies_digest: None,
        export_names: vec!["f".to_owned()],
        namespace_exports: BTreeMap::new(),
    }
}

fn ext_unit(module: LogicalModuleId, source_label: &str, semantic_label: &str) -> UnitSnapshot {
    UnitSnapshot {
        module,
        kind: UnitKind::ExternalLibrary,
        source_digest: Some(sha(source_label)),
        semantic_freshness: sem_digest(semantic_label),
        summary_eligibility: SummaryEligibility::SelfContained,
        import_contract_digest: None,
        import_contract_eligibility: None,
        portable_hir_import_digests: None,
        dependencies: Vec::new(),
        unknown_body_reads: Vec::new(),
        comptime_reads: None,
        space_bodies_digest: None,
        export_names: vec!["tag".to_owned()],
        namespace_exports: BTreeMap::new(),
    }
}

fn local_edge(binding: &str, target: LogicalModuleId, embedded: bool) -> ResolvedDependencyEdge {
    ResolvedDependencyEdge {
        binding: binding.to_owned(),
        target,
        access_seam: ContractAccessSeam::SamePackage,
        embedded_payload: embedded,
    }
}

fn ext_edge(binding: &str, target: LogicalModuleId) -> ResolvedDependencyEdge {
    ResolvedDependencyEdge {
        binding: binding.to_owned(),
        target,
        access_seam: ContractAccessSeam::CrossPackage,
        embedded_payload: true,
    }
}

fn snapshot(
    package: PackageInstanceId,
    carriage_mode: ProviderCarriageMode,
    units: Vec<UnitSnapshot>,
) -> PackagePlanSnapshot {
    let map = units.into_iter().map(|u| (u.module.clone(), u)).collect();
    PackagePlanSnapshot {
        schema_version: INVALIDATION_PLAN_SCHEMA_VERSION,
        package,
        carriage_mode,
        policy_fingerprint_digest: Some(sha("policy-v1")),
        input_fingerprint: None,
        units: map,
        cycle_errors: Vec::new(),
        unsupported_package_seams: Vec::new(),
    }
}

fn write_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(path, content).expect("write file");
}

fn diamond_body_helper(stem: &str, seed: usize, body_lines: usize) -> String {
    if body_lines == 0 {
        return String::new();
    }
    let mut lines = vec![
        format!("\nfn {stem}_work(signed x) → signed {{"),
        "    mut signed acc ← x % 997".to_owned(),
    ];
    for step in 0..body_lines {
        let delta = ((seed + step) % 7) + 1;
        if step % 3 == 0 {
            lines.push(format!("    acc ← acc * 3 + x + {delta}"));
        } else if step % 3 == 1 {
            lines.push("    acc ← acc % 997".to_owned());
        } else {
            let mod_k = ((seed + step) % 5) + 3;
            let rem_k = step % mod_k;
            let bonus = ((seed * 3 + step) % 11) + 1;
            lines.push(format!(
                "    if (acc % {mod_k}) ≡ {rem_k} then acc ← acc + {bonus}"
            ));
        }
    }
    lines.push("    return acc\n}\n".to_owned());
    lines.join("\n")
}

/// Build the A4 2:2:16 m8 diamond fixture plus `vendor/extlib/src/badge.fab`.
fn build_diamond_fixture(root: &Path) -> (PathBuf, PathBuf) {
    let vendor_home = root.join("vendor");
    let extlib_dir = vendor_home.join("extlib");
    let consumer_dir = root.join("consumer");

    write_file(
        &extlib_dir.join("faber.toml"),
        "[package]\nname = \"extlib\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"extlib\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    );
    write_file(
        &extlib_dir.join("src/badge.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn tag() → signed {\n    return 7001\n}\n",
    );

    write_file(
        &consumer_dir.join("faber.toml"),
        "[package]\nname = \"shared-import-diamond\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[routes]\ndia = \"@demo/dia\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[paths.templates]\ncore = \"src/core\"\nalt = \"src/alt\"\nmid = \"src/mid\"\n\n[locale]\nlocale = \"en\"\n",
    );

    let body_lines = 4;
    let leaf_extra = diamond_body_helper("leaf", 1, body_lines);
    write_file(
        &consumer_dir.join("src/core/leaf.fab"),
        &format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule leaf\n{leaf_extra}\n@ public\nfn leaf_base(signed x) → signed {{\n    return leaf_work(x) + 11\n}}\n\n@ public\nfn leaf_sel() → signed {{\n    return 13\n}}\n"
        ),
    );
    let core_util_extra = diamond_body_helper("core_util", 2, body_lines);
    write_file(
        &consumer_dir.join("src/core/util.fab"),
        &format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule util\n\nimport from \"./leaf\" let core_leaf\nimport from \"extlib:badge\" let b\n{core_util_extra}\n@ public\nfn util_val(signed x) → signed {{\n    return core_util_work(0) + core_leaf.leaf_base(0) + b.tag() + x\n}}\n"
        ),
    );
    let alt_util_extra = diamond_body_helper("alt_util", 3, body_lines);
    write_file(
        &consumer_dir.join("src/alt/util.fab"),
        &format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule util\n\nimport from \"§core/leaf\" let alt_leaf\n{alt_util_extra}\n@ public\nfn alt_val(signed x) → signed {{\n    return alt_util_work(0) + alt_leaf.leaf_base(1) + x\n}}\n"
        ),
    );
    write_file(
        &consumer_dir.join("src/core/mid_a.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule mid_a\n\nimport from \"./util\" let u\nimport from \"./leaf\" let l\n\n@ public\nfn mid_a_val(signed x) → signed {\n    return u.util_val(x) + l.leaf_sel()\n}\n",
    );
    write_file(
        &consumer_dir.join("src/alt/mid_b.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule mid_b\n\nimport from \"./util\" let au\nimport from \"§core/leaf\" let l\n\n@ public\nfn mid_b_val(signed x) → signed {\n    return au.alt_val(x) + l.leaf_base(2)\n}\n",
    );
    write_file(
        &consumer_dir.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./core/mid_a\" let ma\nimport from \"./alt/mid_b\" let mb\n\n@ public\nfn total(signed x) → signed {\n    return ma.mid_a_val(x) + mb.mid_b_val(x)\n}\n",
    );

    (vendor_home, consumer_dir)
}

fn build_equal_basenames_fixture(root: &Path) -> (PathBuf, PathBuf) {
    let vendor_home = root.join("vendor");
    fs::create_dir_all(&vendor_home).expect("create vendor home");
    let consumer_dir = root.join("equal_basenames");

    write_file(
        &consumer_dir.join("faber.toml"),
        "[package]\nname = \"equal-basenames\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    );
    write_file(
        &consumer_dir.join("src/alpha/helper.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule helper\n\n@ public\nfn val() → signed {\n    return 101\n}\n",
    );
    write_file(
        &consumer_dir.join("src/alpha/caller.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule caller\n\nimport from \"./helper\" let h\n\n@ public\nfn compute() → signed {\n    return h.val() + 10\n}\n",
    );
    write_file(
        &consumer_dir.join("src/beta/helper.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule helper\n\n@ public\nfn val() → signed {\n    return 202\n}\n",
    );
    write_file(
        &consumer_dir.join("src/beta/caller.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule caller\n\nimport from \"./helper\" let h\n\n@ public\nfn compute() → signed {\n    return h.val() + 20\n}\n",
    );
    write_file(
        &consumer_dir.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./alpha/caller\" let alpha\nimport from \"./beta/caller\" let beta\n\n@ public\nfn combined() → signed {\n    return alpha.compute() + beta.compute()\n}\n",
    );

    (vendor_home, consumer_dir)
}

fn analyze_and_capture(
    pkg_id: &PackageInstanceId,
    consumer_dir: &Path,
    vendor_home: &Path,
    carriage_mode: ProviderCarriageMode,
    extra_unknown_body_reads: Option<&BTreeMap<LogicalModuleId, Vec<String>>>,
) -> (
    PackagePlanSnapshot,
    BTreeMap<LogicalModuleId, UnitGroundTruth>,
) {
    let seams = test_analysis_seams();
    let config = Config::default().with_target(Target::HirRust);
    let spec = discover_package(consumer_dir).expect("discover package");
    let resolver = LibraryResolver::with_optional_home(Some(vendor_home.to_path_buf()));
    let program = analyze_package_spec(&config, spec, &resolver, false, None, &seams)
        .unwrap_or_else(|diags| {
            let msgs: Vec<String> = diags
                .iter()
                .map(|d| format!("{}: {}", d.file, d.message))
                .collect();
            panic!("analyze_package_spec failed: {}", msgs.join(" | "))
        });
    let mut lib_cache =
        LibraryInterfaceCache::with_config(&config).with_locale_loader(seams.locale_loader);
    capture_snapshot_from_analyzed_program(
        pkg_id.clone(),
        &program,
        &mut lib_cache,
        carriage_mode,
        None,
        extra_unknown_body_reads,
    )
    .expect("capture snapshot from analyzed program")
}

/// Replay helper projecting real `analyze_package_spec` outputs onto a declaration-only view
/// (omitting live-only `device_source_bodies` and supplying normalized direct import digests) so
/// the A4 semantic propagation matrix can be audited against two independent fresh builds.
fn analyze_and_capture_declaration_only(
    pkg_id: &PackageInstanceId,
    consumer_dir: &Path,
    vendor_home: &Path,
    carriage_mode: ProviderCarriageMode,
    extra_unknown_body_reads: Option<&BTreeMap<LogicalModuleId, Vec<String>>>,
) -> (
    PackagePlanSnapshot,
    BTreeMap<LogicalModuleId, UnitGroundTruth>,
) {
    let seams = test_analysis_seams();
    let config = Config::default().with_target(Target::HirRust);
    let spec = discover_package(consumer_dir).expect("discover package");
    let resolver = LibraryResolver::with_optional_home(Some(vendor_home.to_path_buf()));
    let mut program = analyze_package_spec(&config, spec, &resolver, false, None, &seams)
        .unwrap_or_else(|diags| {
            let msgs: Vec<String> = diags
                .iter()
                .map(|d| format!("{}: {}", d.file, d.message))
                .collect();
            panic!("analyze_package_spec failed: {}", msgs.join(" | "))
        });

    let mut lib_cache =
        LibraryInterfaceCache::with_config(&config).with_locale_loader(seams.locale_loader);
    let mut lib_decl_only = BTreeMap::new();
    for node in program.nodes.values_mut() {
        node.file_interface.device_source_bodies = None;
        for lib_binding in &node.expanded_library_imports {
            let mut iface = library_cached_file_interface(
                lib_binding,
                &program.library_resolver,
                &mut lib_cache,
            )
            .expect("load library interface");
            iface.device_source_bodies = None;
            lib_decl_only.insert(
                lib_binding.module.interface_path.clone(),
                (lib_binding.clone(), iface),
            );
        }
    }

    // Start from the strict snapshot capture to preserve exact dependency graph, source digests,
    // diagnostics, and ground-truth computation, then swap in the declaration-only surfaces.
    let (mut snap, mut gt) = capture_snapshot_from_analyzed_program(
        pkg_id.clone(),
        &program,
        &mut lib_cache,
        carriage_mode,
        None,
        extra_unknown_body_reads,
    )
    .expect("capture snapshot");

    // Apply declaration-only semantics to external library units.
    for (lib_path, (lib_binding, iface)) in &lib_decl_only {
        let lib_pkg_id_opt = snap.units.iter().find_map(|(id, u)| {
            (u.kind == UnitKind::ExternalLibrary
                && id.package.name == lib_binding.module.package
                && id.source_path == format!("{}.fab", lib_binding.module.module_path.join("/")))
            .then(|| id.clone())
        });
        let Some(lib_id) = lib_pkg_id_opt else {
            continue;
        };
        let summary =
            DeclarationSummary::from_file_interface(lib_id.clone(), iface).expect("lib summary");
        let freshness = compute_semantic_digest(&summary);
        let exports: Vec<String> = summary.exports.keys().cloned().collect();
        if let Some(unit) = snap.units.get_mut(&lib_id) {
            unit.semantic_freshness = freshness.clone();
            unit.summary_eligibility = summary.eligibility.clone();
            unit.export_names = exports.clone();
        }
        if let Some(entry) = gt.get_mut(&lib_id) {
            let mut fe = handroll::Sha256::new();
            fe.update(b"faber.ir-cache.invalidation-gt.frontend.v1\0");
            fe.update(&[2]);
            lib_id.hash_into(&mut fe);
            if let Some(d) = freshness.digest() {
                fe.update(&[1]);
                fe.update(&(d.as_str().len() as u64).to_be_bytes());
                fe.update(d.as_str().as_bytes());
            } else {
                fe.update(&[0]);
            }
            let fe_hex = Sha256Hex::parse("lib_fe", fe.finalize_hex()).expect("sha");
            let mut tr = handroll::Sha256::new();
            tr.update(b"faber.ir-cache.invalidation-gt.transport.v1\0");
            tr.update(&[2]);
            lib_id.hash_into(&mut tr);
            if let Ok(raw) = fs::read(lib_path) {
                let raw_hex = Sha256Hex::of_bytes(&raw);
                tr.update(&[1]);
                tr.update(&(raw_hex.as_str().len() as u64).to_be_bytes());
                tr.update(raw_hex.as_str().as_bytes());
            } else {
                tr.update(&[0]);
            }
            tr.update(fe_hex.as_str().as_bytes());
            entry.frontend_output_digest = fe_hex;
            entry.transport_output_digest =
                Sha256Hex::parse("lib_tr", tr.finalize_hex()).expect("sha");
        }
    }

    // Recompute direct portable imported interface digests for local units from their dependencies'
    // normalized `semantic_freshness` digests (matching `portable_hir_imported_interface_digests`).
    let sem_by_id: BTreeMap<LogicalModuleId, Option<String>> = snap
        .units
        .iter()
        .map(|(id, u)| {
            (
                id.clone(),
                u.semantic_freshness.digest().map(|d| d.as_str().to_owned()),
            )
        })
        .collect();
    let local_ids: Vec<LogicalModuleId> = snap
        .units
        .iter()
        .filter(|(_, u)| u.kind == UnitKind::LocalModule)
        .map(|(id, _)| id.clone())
        .collect();
    for id in &local_ids {
        if let Some(unit) = snap.units.get_mut(id) {
            let digests: Option<Vec<String>> = unit
                .dependencies
                .iter()
                .map(|edge| sem_by_id.get(&edge.target).and_then(Clone::clone))
                .collect();
            unit.portable_hir_import_digests = digests;
        }
    }

    // Recompute transport ground-truth digest for local units using the populated portable digests
    // and declaration-only external transport digests.
    let mut tr_map: BTreeMap<LogicalModuleId, Sha256Hex> = gt
        .iter()
        .map(|(id, entry)| (id.clone(), entry.transport_output_digest.clone()))
        .collect();
    let plan_order = plan_invalidation(None, &snap).topological_order;
    for id in plan_order {
        let Some(unit) = snap.units.get(&id) else {
            continue;
        };
        if unit.kind != UnitKind::LocalModule {
            continue;
        }
        let mut h = handroll::Sha256::new();
        h.update(b"faber.ir-cache.invalidation-gt.transport-decl.v1\0");
        if let Some(d) = &unit.source_digest {
            h.update(d.as_str().as_bytes());
        }
        if let Some(d) = &unit.import_contract_digest {
            h.update(d.as_str().as_bytes());
        }
        if let Some(list) = &unit.portable_hir_import_digests {
            for item in list {
                h.update(item.as_bytes());
            }
        }
        for edge in &unit.dependencies {
            let prov_kind = snap.units.get(&edge.target).map(|u| u.kind);
            if edge.embedded_payload
                || carriage_mode == ProviderCarriageMode::IncludeCarried
                || prov_kind == Some(UnitKind::ExternalLibrary)
            {
                if let Some(dep_tr) = tr_map.get(&edge.target) {
                    h.update(dep_tr.as_str().as_bytes());
                }
            }
        }
        let digest = Sha256Hex::parse("local_tr", h.finalize_hex()).expect("sha");
        tr_map.insert(id.clone(), digest.clone());
        if let Some(entry) = gt.get_mut(&id) {
            entry.transport_output_digest = digest;
        }
    }

    (snap, gt)
}

fn replace_in_file(path: &Path, old: &str, new: &str) {
    let content = fs::read_to_string(path).expect("read file");
    assert!(
        content.contains(old),
        "expected snippet `{old}` in `{}`",
        path.display()
    );
    fs::write(path, content.replacen(old, new, 1)).expect("write mutated file");
}

#[test]
fn topological_order_places_providers_before_consumers_in_diamond() {
    let p = pkg("demo", "0.1.0", "root");
    let leaf = mod_id(&p, "src/leaf.fab");
    let left = mod_id(&p, "src/left.fab");
    let right = mod_id(&p, "src/right.fab");
    let main = mod_id(&p, "src/main.fab");

    let snap = snapshot(
        p,
        ProviderCarriageMode::OmitCarried,
        vec![
            local_unit(leaf.clone(), "leaf", "leaf-sem", vec![]),
            local_unit(
                left.clone(),
                "left",
                "left-sem",
                vec![local_edge("l", leaf.clone(), false)],
            ),
            local_unit(
                right.clone(),
                "right",
                "right-sem",
                vec![local_edge("l", leaf.clone(), false)],
            ),
            local_unit(
                main.clone(),
                "main",
                "main-sem",
                vec![
                    local_edge("a", left.clone(), false),
                    local_edge("b", right.clone(), false),
                ],
            ),
        ],
    );

    let plan = plan_invalidation(Some(&snap), &snap);
    let pos = |id: &LogicalModuleId| plan.units[id].topological_index;
    assert!(pos(&leaf) < pos(&left));
    assert!(pos(&leaf) < pos(&right));
    assert!(pos(&left) < pos(&main));
    assert!(pos(&right) < pos(&main));
    assert_eq!(plan.summary.frontend_hits, 4);
    assert_eq!(plan.summary.transport_hits, 4);
    assert!(plan.cycles.is_empty());
}

#[test]
fn cold_baseline_misses_every_unit_with_no_baseline_reason() {
    let p = pkg("demo", "0.1.0", "root");
    let a = mod_id(&p, "src/a.fab");
    let snap = snapshot(
        p,
        ProviderCarriageMode::OmitCarried,
        vec![local_unit(a.clone(), "a", "a-sem", vec![])],
    );

    let plan = plan_invalidation(None, &snap);
    assert_eq!(plan.summary.frontend_misses, 1);
    assert_eq!(plan.summary.transport_misses, 1);
    assert!(
        plan.units[&a]
            .frontend_analysis
            .reasons()
            .contains(&InvalidationReason::NoBaselineSnapshot)
    );
}

#[test]
fn private_body_edit_reuses_downstream_in_omit_carried_and_misses_in_include_carried() {
    let p = pkg("demo", "0.1.0", "root");
    let leaf = mod_id(&p, "src/leaf.fab");
    let app = mod_id(&p, "src/app.fab");

    let base_omit = snapshot(
        p.clone(),
        ProviderCarriageMode::OmitCarried,
        vec![
            local_unit(leaf.clone(), "leaf-v1", "leaf-sem", vec![]),
            local_unit(
                app.clone(),
                "app-v1",
                "app-sem",
                vec![local_edge("l", leaf.clone(), false)],
            ),
        ],
    );
    let mut cur_omit = base_omit.clone();
    cur_omit.units.get_mut(&leaf).expect("leaf").source_digest = Some(sha("leaf-v2"));
    let plan_omit = plan_invalidation(Some(&base_omit), &cur_omit);
    assert!(!plan_omit.units[&leaf].frontend_analysis.is_hit());
    assert!(!plan_omit.units[&leaf].transport_serialization.is_hit());
    assert!(plan_omit.units[&app].frontend_analysis.is_hit());
    assert!(plan_omit.units[&app].transport_serialization.is_hit());

    let base_full = snapshot(
        p,
        ProviderCarriageMode::IncludeCarried,
        vec![
            local_unit(leaf.clone(), "leaf-v1", "leaf-sem", vec![]),
            local_unit(
                app.clone(),
                "app-v1",
                "app-sem",
                vec![local_edge("l", leaf.clone(), true)],
            ),
        ],
    );
    let mut cur_full = base_full.clone();
    cur_full.units.get_mut(&leaf).expect("leaf").source_digest = Some(sha("leaf-v2"));
    let plan_full = plan_invalidation(Some(&base_full), &cur_full);
    assert!(plan_full.units[&app].frontend_analysis.is_hit());
    assert!(!plan_full.units[&app].transport_serialization.is_hit());
    assert!(
        plan_full.units[&app]
            .transport_serialization
            .reasons()
            .contains(&InvalidationReason::RetainedPayloadDependencyChanged { provider: leaf })
    );
}

#[test]
fn exported_facts_change_propagates_to_consumers_in_both_stages() {
    let p = pkg("demo", "0.1.0", "root");
    let leaf = mod_id(&p, "src/leaf.fab");
    let mid = mod_id(&p, "src/mid.fab");
    let base = snapshot(
        p,
        ProviderCarriageMode::OmitCarried,
        vec![
            local_unit(leaf.clone(), "leaf-v1", "leaf-sem-v1", vec![]),
            local_unit(
                mid.clone(),
                "mid-v1",
                "mid-sem-v1",
                vec![local_edge("l", leaf.clone(), false)],
            ),
        ],
    );
    let mut cur = base.clone();
    let leaf_cur = cur.units.get_mut(&leaf).expect("leaf");
    leaf_cur.source_digest = Some(sha("leaf-v2"));
    leaf_cur.semantic_freshness = sem_digest("leaf-sem-v2");

    let plan = plan_invalidation(Some(&base), &cur);
    assert!(!plan.units[&mid].frontend_analysis.is_hit());
    assert!(!plan.units[&mid].transport_serialization.is_hit());
    assert!(
        plan.units[&mid]
            .frontend_analysis
            .reasons()
            .contains(&InvalidationReason::ExportedFactsChanged { provider: leaf })
    );
}

#[test]
fn external_body_edit_with_identical_signature_hits_frontend_and_misses_transport() {
    let p = pkg("demo", "0.1.0", "root");
    let ext_p = pkg("extlib", "0.1.0", "lib:1");
    let badge = mod_id(&ext_p, "badge.fab");
    let consumer = mod_id(&p, "src/consumer.fab");
    let unaffected = mod_id(&p, "src/unaffected.fab");

    let base = snapshot(
        p,
        ProviderCarriageMode::OmitCarried,
        vec![
            ext_unit(badge.clone(), "badge-v1", "badge-sig-v1"),
            local_unit(
                consumer.clone(),
                "consumer-v1",
                "consumer-sem",
                vec![ext_edge("b", badge.clone())],
            ),
            local_unit(
                unaffected.clone(),
                "unaffected-v1",
                "unaffected-sem",
                vec![],
            ),
        ],
    );
    let mut cur = base.clone();
    cur.units.get_mut(&badge).expect("badge").source_digest = Some(sha("badge-v2"));

    let plan = plan_invalidation(Some(&base), &cur);
    assert!(plan.units[&consumer].frontend_analysis.is_hit());
    assert!(!plan.units[&consumer].transport_serialization.is_hit());
    assert!(
        plan.units[&consumer]
            .transport_serialization
            .reasons()
            .contains(&InvalidationReason::ExternalImplementationChanged { provider: badge })
    );
    assert!(plan.units[&unaffected].frontend_analysis.is_hit());
    assert!(plan.units[&unaffected].transport_serialization.is_hit());
}

#[test]
fn cycle_detection_marks_members_and_transitive_dependents_conservatively() {
    let p = pkg("demo", "0.1.0", "root");
    let a = mod_id(&p, "src/a.fab");
    let b = mod_id(&p, "src/b.fab");
    let caller = mod_id(&p, "src/caller.fab");

    let snap = snapshot(
        p,
        ProviderCarriageMode::OmitCarried,
        vec![
            local_unit(
                a.clone(),
                "a",
                "a-sem",
                vec![local_edge("b", b.clone(), false)],
            ),
            local_unit(
                b.clone(),
                "b",
                "b-sem",
                vec![local_edge("a", a.clone(), false)],
            ),
            local_unit(
                caller.clone(),
                "caller",
                "caller-sem",
                vec![local_edge("a", a.clone(), false)],
            ),
        ],
    );

    let plan = plan_invalidation(Some(&snap), &snap);
    assert!(!plan.cycles.is_empty());
    assert!(plan.units[&a].in_cycle);
    assert!(plan.units[&b].in_cycle);
    assert!(plan.units[&caller].in_cycle);
    assert!(!plan.units[&a].frontend_analysis.is_hit());
    assert!(!plan.units[&b].frontend_analysis.is_hit());
    assert!(!plan.units[&caller].frontend_analysis.is_hit());
    assert_eq!(plan.summary.cycle_affected_units, 3);
}

#[test]
fn unknown_body_read_live_provider_and_unsupported_seam_fail_closed() {
    let p = pkg("demo", "0.1.0", "root");
    let prov = mod_id(&p, "src/prov.fab");
    let cons = mod_id(&p, "src/cons.fab");

    let base = snapshot(
        p,
        ProviderCarriageMode::OmitCarried,
        vec![
            local_unit(prov.clone(), "prov", "prov-sem", vec![]),
            local_unit(
                cons.clone(),
                "cons",
                "cons-sem",
                vec![local_edge("p", prov.clone(), false)],
            ),
        ],
    );

    // Unknown body read on provider propagates to consumer.
    let mut with_read = base.clone();
    with_read
        .units
        .get_mut(&prov)
        .expect("prov")
        .unknown_body_reads = vec!["comptime_read:k".to_owned()];
    let plan_read = plan_invalidation(Some(&base), &with_read);
    assert!(!plan_read.units[&prov].frontend_analysis.is_hit());
    assert!(!plan_read.units[&cons].frontend_analysis.is_hit());
    assert!(
        plan_read.units[&cons]
            .frontend_analysis
            .reasons()
            .iter()
            .any(|r| {
                matches!(r, InvalidationReason::UnknownBodyRead { unit, .. } if unit == &prov)
            })
    );

    // Live provider requirement forces miss on provider and consumer.
    let mut with_live = base.clone();
    with_live
        .units
        .get_mut(&prov)
        .expect("prov")
        .summary_eligibility = SummaryEligibility::RequiresLiveProvider {
        reasons: vec![LiveProviderRequirement::DeviceSourceBodies],
    };
    let plan_live = plan_invalidation(Some(&base), &with_live);
    assert!(!plan_live.units[&prov].frontend_analysis.is_hit());
    assert!(!plan_live.units[&cons].frontend_analysis.is_hit());

    // Unsupported import seam forces conservative miss.
    let mut with_seam = base;
    with_seam
        .units
        .get_mut(&cons)
        .expect("cons")
        .import_contract_eligibility = Some(ImportContractEligibility::Unsupported {
        reasons: vec![UnsupportedSeamReason::MissingTargetFile {
            specifier: "./missing".to_owned(),
            path: "src/missing.fab".to_owned(),
        }],
    });
    let plan_seam = plan_invalidation(Some(&with_seam), &with_seam);
    assert!(!plan_seam.units[&cons].frontend_analysis.is_hit());
    assert!(
        plan_seam.units[&cons]
            .frontend_analysis
            .reasons()
            .iter()
            .any(|r| { matches!(r, InvalidationReason::UnsupportedImportSeam { .. }) })
    );
}

#[test]
fn carriage_mode_policy_and_missing_dependency_invalidate_conservatively() {
    let p = pkg("demo", "0.1.0", "root");
    let a = mod_id(&p, "src/a.fab");
    let missing = mod_id(&p, "src/missing.fab");
    let base = snapshot(
        p,
        ProviderCarriageMode::OmitCarried,
        vec![local_unit(
            a.clone(),
            "a",
            "a-sem",
            vec![local_edge("m", missing.clone(), false)],
        )],
    );
    let mut cur = base.clone();
    cur.carriage_mode = ProviderCarriageMode::IncludeCarried;
    cur.policy_fingerprint_digest = Some(sha("policy-v2"));

    let plan = plan_invalidation(Some(&base), &cur);
    let fe_reasons = plan.units[&a].frontend_analysis.reasons();
    let tr_reasons = plan.units[&a].transport_serialization.reasons();
    assert!(fe_reasons.contains(&InvalidationReason::PolicyFingerprintChanged));
    assert!(fe_reasons.contains(&InvalidationReason::MissingDependencyFacts { provider: missing }));
    assert!(
        tr_reasons.contains(&InvalidationReason::CarriageModeChanged {
            baseline: ProviderCarriageMode::OmitCarried,
            current: ProviderCarriageMode::IncludeCarried,
        })
    );
}

#[test]
fn audit_evaluator_detects_false_positives_and_conservative_misses() {
    let p = pkg("demo", "0.1.0", "root");
    let a = mod_id(&p, "src/a.fab");
    let b = mod_id(&p, "src/b.fab");
    let snap = snapshot(
        p,
        ProviderCarriageMode::OmitCarried,
        vec![
            local_unit(a.clone(), "a", "a-sem", vec![]),
            local_unit(b.clone(), "b", "b-sem", vec![]),
        ],
    );
    let mut plan = plan_invalidation(Some(&snap), &snap);
    // Force a conservative miss on `b` while keeping `a` as Hit.
    plan.units.get_mut(&b).expect("b").frontend_analysis = StagePrediction::Miss {
        reasons: vec![InvalidationReason::SourceChanged],
    };

    let base_truth: BTreeMap<LogicalModuleId, UnitGroundTruth> = [
        (
            a.clone(),
            UnitGroundTruth {
                module: a.clone(),
                kind: UnitKind::LocalModule,
                frontend_output_digest: sha("a-fe-v1"),
                transport_output_digest: sha("a-tr-v1"),
            },
        ),
        (
            b.clone(),
            UnitGroundTruth {
                module: b.clone(),
                kind: UnitKind::LocalModule,
                frontend_output_digest: sha("b-fe-v1"),
                transport_output_digest: sha("b-tr-v1"),
            },
        ),
    ]
    .into_iter()
    .collect();

    let mut cur_truth = base_truth.clone();
    // Mutate `a`'s actual frontend output while planner claims Hit => FalsePositive!
    cur_truth.get_mut(&a).expect("a").frontend_output_digest = sha("a-fe-v2");

    let report = audit_plan_against_fresh_builds(&plan, &base_truth, &cur_truth);
    assert_eq!(report.frontend.false_positives, 1);
    assert_eq!(report.frontend.conservative_misses, 1);
    assert_eq!(report.transport.true_hits, 2);
    assert_eq!(
        report.units[&a].frontend_outcome,
        AuditOutcome::FalsePositive
    );
    assert_eq!(
        report.units[&b].frontend_outcome,
        AuditOutcome::ConservativeMiss
    );
    assert_eq!(report.false_positive_units, vec![a]);
    assert_eq!(report.conservative_miss_units, vec![b]);
}

#[test]
fn replay_a4_diamond_mutation_matrix_zero_false_positives() {
    let p = pkg("shared-import-diamond", "0.1.0", "root");
    let modes = [
        ProviderCarriageMode::OmitCarried,
        ProviderCarriageMode::IncludeCarried,
    ];

    let scenarios: &[(&str, &str, &str, &str, bool)] = &[
        ("noop", "", "", "", false),
        (
            "private_leaf_body_edit",
            "src/core/leaf.fab",
            "return 13",
            "return 14",
            false,
        ),
        (
            "public_signature_edit",
            "src/core/leaf.fab",
            "fn leaf_sel() → signed {\n    return 13\n}",
            "fn leaf_sel() → signed {\n    return 13\n}\n\n@ public\nfn leaf_extra(signed z) → signed {\n    return z\n}",
            false,
        ),
        (
            "external_badge_body_edit",
            "extlib/src/badge.fab",
            "return 7001",
            "return 7002",
            true,
        ),
        (
            "external_badge_signature_edit",
            "extlib/src/badge.fab",
            "fn tag() → signed {\n    return 7001\n}",
            "fn tag() → signed {\n    return 7001\n}\n\n@ public\nfn version() → signed {\n    return 2\n}",
            true,
        ),
        (
            "declaration_reorder",
            "src/core/leaf.fab",
            "@ public\nfn leaf_base(signed x) → signed {\n    return leaf_work(x) + 11\n}\n\n@ public\nfn leaf_sel() → signed {\n    return 13\n}",
            "@ public\nfn leaf_sel() → signed {\n    return 13\n}\n\n@ public\nfn leaf_base(signed x) → signed {\n    return leaf_work(x) + 11\n}",
            false,
        ),
        (
            "aliases",
            "src/core/util.fab",
            "import from \"./leaf\" let core_leaf",
            "import from \"./leaf\" let renamed_leaf",
            false,
        ),
        (
            "reexport_edit",
            "src/core/leaf.fab",
            "@ public\nfn leaf_sel() → signed {",
            "@ public\nfn leaf_alias_helper() → signed {\n    return 99\n}\n\n@ public\nfn leaf_sel() → signed {",
            false,
        ),
        (
            "comment_and_line_shift",
            "src/core/leaf.fab",
            "module leaf",
            "module leaf\n\n# shifted comment line 1\n# shifted comment line 2\n",
            false,
        ),
    ];

    for mode in modes {
        for &(name, rel_path, old, new, is_lib) in scenarios {
            let tmp = TempDir::new().expect("tempdir");
            let (vendor_home, consumer_dir) = build_diamond_fixture(tmp.path());

            let (base_snap, base_gt) =
                analyze_and_capture_declaration_only(&p, &consumer_dir, &vendor_home, mode, None);

            if !rel_path.is_empty() {
                let target = if is_lib {
                    vendor_home.join(rel_path)
                } else {
                    consumer_dir.join(rel_path)
                };
                replace_in_file(&target, old, new);
                if name == "aliases" {
                    replace_in_file(
                        &target,
                        "core_leaf.leaf_base(0)",
                        "renamed_leaf.leaf_base(0)",
                    );
                }
            }

            let (cur_snap, cur_gt) =
                analyze_and_capture_declaration_only(&p, &consumer_dir, &vendor_home, mode, None);
            let plan = plan_invalidation(Some(&base_snap), &cur_snap);
            let report = audit_plan_against_fresh_builds(&plan, &base_gt, &cur_gt);

            eprintln!(
                "A4[{mode:?}] {name:30} | FE(hit={} miss={} cons={} FP={}) | TR(hit={} miss={} cons={} FP={})",
                report.frontend.true_hits,
                report.frontend.true_misses,
                report.frontend.conservative_misses,
                report.frontend.false_positives,
                report.transport.true_hits,
                report.transport.true_misses,
                report.transport.conservative_misses,
                report.transport.false_positives,
            );

            assert_eq!(
                report.total_false_positives, 0,
                "scenario `{name}` ({mode:?}) produced false positives: {:?}",
                report.false_positive_units
            );

            // Key semantic assertions verifying planner precision.
            let leaf_id = mod_id(&p, "src/core/leaf.fab");
            let main_id = mod_id(&p, "src/main.fab");
            let core_util_id = mod_id(&p, "src/core/util.fab");
            if name == "noop" {
                for (id, uplan) in &plan.units {
                    if !uplan.frontend_analysis.is_hit() {
                        eprintln!(
                            "  noop miss {}: {:?}",
                            id.canonical_label(),
                            uplan.frontend_analysis.reasons()
                        );
                    }
                }
            }
            match name {
                "noop" => {
                    assert_eq!(report.frontend.true_hits, plan.summary.total_units);
                    assert_eq!(report.frontend.conservative_misses, 0);
                }
                "private_leaf_body_edit" | "declaration_reorder" | "comment_and_line_shift" => {
                    assert!(!plan.units[&leaf_id].frontend_analysis.is_hit());
                    assert!(
                        plan.units[&main_id].frontend_analysis.is_hit(),
                        "expected main frontend Hit on `{name}` ({mode:?})"
                    );
                }
                "external_badge_body_edit" => {
                    assert!(
                        plan.units[&core_util_id].frontend_analysis.is_hit(),
                        "expected core/util frontend Hit on external body edit"
                    );
                    assert!(
                        !plan.units[&core_util_id].transport_serialization.is_hit(),
                        "expected core/util transport Miss on external body edit"
                    );
                }
                "public_signature_edit" | "reexport_edit" => {
                    assert!(!plan.units[&leaf_id].frontend_analysis.is_hit());
                    assert!(!plan.units[&core_util_id].frontend_analysis.is_hit());
                }
                "aliases" => {
                    assert!(!plan.units[&core_util_id].frontend_analysis.is_hit());
                    assert!(plan.units[&leaf_id].frontend_analysis.is_hit());
                }
                _ => {}
            }
        }
    }
}

#[test]
fn replay_a4_strict_live_interfaces_fail_closed_with_device_source_bodies() {
    let p = pkg("shared-import-diamond", "0.1.0", "root");
    let tmp = TempDir::new().expect("tempdir");
    let (vendor_home, consumer_dir) = build_diamond_fixture(tmp.path());

    let (base_snap, base_gt) = analyze_and_capture(
        &p,
        &consumer_dir,
        &vendor_home,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let (cur_snap, cur_gt) = analyze_and_capture(
        &p,
        &consumer_dir,
        &vendor_home,
        ProviderCarriageMode::OmitCarried,
        None,
    );

    let plan = plan_invalidation(Some(&base_snap), &cur_snap);
    let report = audit_plan_against_fresh_builds(&plan, &base_gt, &cur_gt);
    assert_eq!(report.total_false_positives, 0);
    // Real `analyze_package_spec` attaches live `device_source_bodies` to exported public fns and
    // omits `portable_hir_import_digests` on automatic source selection, so the strict planner
    // MUST conservatively miss every unit instead of guessing unsafe hits.
    assert_eq!(report.frontend.true_hits, 0);
    assert_eq!(
        report.frontend.conservative_misses,
        plan.summary.total_units
    );
    assert_eq!(report.transport.true_hits, 0);
    assert_eq!(
        report.transport.conservative_misses,
        plan.summary.total_units
    );
    assert!(plan.units.values().all(|u| {
        u.frontend_analysis.reasons().iter().any(|r| {
            matches!(
                r,
                InvalidationReason::LiveProviderRequired { reasons, .. }
                    if reasons.contains(&LiveProviderRequirement::DeviceSourceBodies)
            )
        })
    }));
}

#[test]
fn replay_a4_equal_basenames_zero_false_positives() {
    let p = pkg("equal-basenames", "0.1.0", "root");
    let alpha_helper = mod_id(&p, "src/alpha/helper.fab");
    let beta_helper = mod_id(&p, "src/beta/helper.fab");

    for (name, rel_path, old, new) in [
        ("equal_basenames_noop", "", "", ""),
        (
            "equal_basenames_edit_alpha",
            "src/alpha/helper.fab",
            "return 101",
            "return 109",
        ),
        (
            "equal_basenames_edit_beta",
            "src/beta/helper.fab",
            "return 202",
            "return 209",
        ),
    ] {
        let tmp = TempDir::new().expect("tempdir");
        let (vendor_home, consumer_dir) = build_equal_basenames_fixture(tmp.path());

        let (base_snap, base_gt) = analyze_and_capture_declaration_only(
            &p,
            &consumer_dir,
            &vendor_home,
            ProviderCarriageMode::OmitCarried,
            None,
        );
        if !rel_path.is_empty() {
            replace_in_file(&consumer_dir.join(rel_path), old, new);
        }
        let (cur_snap, cur_gt) = analyze_and_capture_declaration_only(
            &p,
            &consumer_dir,
            &vendor_home,
            ProviderCarriageMode::OmitCarried,
            None,
        );

        let plan = plan_invalidation(Some(&base_snap), &cur_snap);
        let report = audit_plan_against_fresh_builds(&plan, &base_gt, &cur_gt);
        eprintln!(
            "A4[EqualBasenames] {name:26} | FE(hit={} miss={} cons={} FP={}) | TR(hit={} miss={} cons={} FP={})",
            report.frontend.true_hits,
            report.frontend.true_misses,
            report.frontend.conservative_misses,
            report.frontend.false_positives,
            report.transport.true_hits,
            report.transport.true_misses,
            report.transport.conservative_misses,
            report.transport.false_positives,
        );
        assert_eq!(
            report.total_false_positives, 0,
            "scenario `{name}` produced false positives"
        );
        match name {
            "equal_basenames_edit_alpha" => {
                assert!(!plan.units[&alpha_helper].frontend_analysis.is_hit());
                assert!(plan.units[&beta_helper].frontend_analysis.is_hit());
            }
            "equal_basenames_edit_beta" => {
                assert!(!plan.units[&beta_helper].frontend_analysis.is_hit());
                assert!(plan.units[&alpha_helper].frontend_analysis.is_hit());
            }
            _ => {
                assert!(plan.units[&alpha_helper].frontend_analysis.is_hit());
                assert!(plan.units[&beta_helper].frontend_analysis.is_hit());
            }
        }
    }
}

#[test]
fn replay_a4_cycle_error_preserves_diagnostic_and_misses_conservatively() {
    let tmp = TempDir::new().expect("tempdir");
    let root = tmp.path();
    let vendor_home = root.join("vendor");
    fs::create_dir_all(&vendor_home).expect("create vendor home");
    let pkg_dir = root.join("cycle_pkg");

    write_file(
        &pkg_dir.join("faber.toml"),
        "[package]\nname = \"cycle-pkg\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"a.fab\"\n\n[locale]\nlocale = \"en\"\n",
    );
    write_file(
        &pkg_dir.join("src/a.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./b\" let b\n\n@ public\nfn fa() → signed {\n    return b.fb()\n}\n",
    );
    write_file(
        &pkg_dir.join("src/b.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./a\" let a\n\n@ public\nfn fb() → signed {\n    return a.fa()\n}\n",
    );

    let seams = test_analysis_seams();
    let config = Config::default().with_target(Target::HirRust);
    let spec = discover_package(&pkg_dir).expect("discover cycle pkg");
    let resolver = LibraryResolver::with_optional_home(Some(vendor_home));
    let diags = analyze_package_spec(&config, spec, &resolver, false, None, &seams)
        .err()
        .expect("cycle package must fail analysis");
    assert!(
        diags.iter().any(|d| {
            d.args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == "package_import_cycle")
        }),
        "expected cycle diagnostic, got: {diags:?}"
    );

    let p = pkg("cycle-pkg", "0.1.0", "root");
    let a = mod_id(&p, "src/a.fab");
    let b = mod_id(&p, "src/b.fab");
    let mut snap = snapshot(
        p,
        ProviderCarriageMode::OmitCarried,
        vec![
            local_unit(
                a.clone(),
                "a",
                "a-sem",
                vec![local_edge("b", b.clone(), false)],
            ),
            local_unit(
                b.clone(),
                "b",
                "b-sem",
                vec![local_edge("a", a.clone(), false)],
            ),
        ],
    );
    snap.cycle_errors
        .push(vec![a.clone(), b.clone(), a.clone()]);

    let plan = plan_invalidation(Some(&snap), &snap);
    assert!(!plan.cycles.is_empty());
    assert!(!plan.units[&a].frontend_analysis.is_hit());
    assert!(!plan.units[&b].frontend_analysis.is_hit());
    assert!(
        plan.units[&a]
            .frontend_analysis
            .reasons()
            .iter()
            .any(|r| { matches!(r, InvalidationReason::CycleDetected { .. }) })
    );
}

#[test]
fn replay_a4_unknown_body_read_and_live_provider_fail_closed_against_fresh_builds() {
    let p = pkg("shared-import-diamond", "0.1.0", "root");
    let tmp = TempDir::new().expect("tempdir");
    let (vendor_home, consumer_dir) = build_diamond_fixture(tmp.path());
    let leaf_id = mod_id(&p, "src/core/leaf.fab");
    let main_id = mod_id(&p, "src/main.fab");

    let mut extra_reads = BTreeMap::new();
    extra_reads.insert(
        leaf_id.clone(),
        vec!["live_body_read:macro_or_praefixum".to_owned()],
    );

    let (base_snap, base_gt) = analyze_and_capture(
        &p,
        &consumer_dir,
        &vendor_home,
        ProviderCarriageMode::OmitCarried,
        Some(&extra_reads),
    );
    replace_in_file(
        &consumer_dir.join("src/core/leaf.fab"),
        "return 13",
        "return 14",
    );
    let (cur_snap, cur_gt) = analyze_and_capture(
        &p,
        &consumer_dir,
        &vendor_home,
        ProviderCarriageMode::OmitCarried,
        Some(&extra_reads),
    );

    let plan = plan_invalidation(Some(&base_snap), &cur_snap);
    let report = audit_plan_against_fresh_builds(&plan, &base_gt, &cur_gt);
    assert_eq!(report.total_false_positives, 0);
    assert!(!plan.units[&leaf_id].frontend_analysis.is_hit());
    assert!(
        !plan.units[&main_id].frontend_analysis.is_hit(),
        "unknown body read on provider must conservatively invalidate downstream consumer"
    );
}

#[test]
fn capture_snapshot_attaches_real_comptime_reads_manifests() {
    use crate::analyze::analyze_package_capturing_comptime_reads;
    use crate::ir_cache::capture_snapshot_from_analyzed_program_with_comptime_reads;
    use crate::test_support::{test_mir_seams, test_temp_dir};

    let tmp = test_temp_dir("ir_cache_plan_comptime_reads");
    let pkg_dir = tmp.path();
    write_file(
        &pkg_dir.join("faber.toml"),
        r#"[package]
name = "comptime-snap"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[locale]
locale = "en"
"#,
    );
    write_file(
        &pkg_dir.join("src/a.fab"),
        "@ public\nfn compute() → signed { return 10 + 5 }\n",
    );
    write_file(
        &pkg_dir.join("src/main.fab"),
        r#"import from "./a" a

@ public
const signed VAL = comptime {
    return a.compute()
}

main {
    print VAL
}
"#,
    );

    let pkg = PackageInstanceId::new("comptime-snap", "0.1.0", "root").expect("package id");
    let cfg = Config::default()
        .with_target(Target::MirClif)
        .with_locale_pack(
            radix_module::locale::LocalePack::from_toml_path(
                radix_module::locale::workspace_locale_pack_path("en"),
            )
            .expect("en pack"),
        )
        .with_library_home(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native"));
    let (program, mut lib_cache, captured_reads) = analyze_package_capturing_comptime_reads(
        &cfg,
        &pkg_dir.join("src/main.fab"),
        &test_mir_seams().analysis,
        &pkg,
    )
    .expect("analyze capturing comptime reads");
    assert!(
        !captured_reads.is_empty(),
        "expected comptime read manifest to be captured"
    );

    let (snap, _gt) = capture_snapshot_from_analyzed_program_with_comptime_reads(
        pkg.clone(),
        &program,
        &mut lib_cache,
        ProviderCarriageMode::OmitCarried,
        None,
        None,
        Some(&captured_reads),
    )
    .expect("capture snapshot with comptime reads");

    let main_id = LogicalModuleId::new(pkg, "src/main.fab").expect("main id");
    assert!(
        snap.units[&main_id].comptime_reads.is_some(),
        "expected UnitSnapshot::comptime_reads to carry captured manifest"
    );
}

#[test]
fn space_domain_predicate_and_method_edits_invalidate_consumers_and_noop_hits() {
    let p = pkg("space-invalidation", "0.1.0", "root");
    let geom_id = mod_id(&p, "src/geom.fab");
    let main_id = mod_id(&p, "src/main.fab");

    let write_fixture = |root: &Path,
                         domain: &str,
                         predicate: &str,
                         method_body: &str,
                         note: &str| {
        write_file(
            &root.join("faber.toml"),
            "[package]\nname = \"space-invalidation\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
        );
        write_file(
            &root.join("src/geom.fab"),
            &format!(
                "+++ toml\nlocale = \"en\"\n\n+++ faber\n{note}\n@ public\nspace Grid<size N> {{\n    axis size row ∈ {domain}\n    axis size col ∈ [0, 1]\n    {predicate}\n    fn score() → size ∴ {method_body}\n}}\n"
            ),
        );
        write_file(
            &root.join("src/main.fab"),
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./geom\" let geom\n\n@ public\nspace Local = geom.Grid<size 8> {\n    with col ≡ 1\n}\n",
        );
    };

    // 1. Comment-only edit in provider keeps consumer cache hit.
    let tmp_noop = TempDir::new().expect("tempdir");
    let vendor_noop = tmp_noop.path().join("vendor");
    let dir_noop = tmp_noop.path().join("pkg");
    write_fixture(&dir_noop, "[0, 1]", "with row ≺ col", "row * 2", "# v1");
    let (base_snap, base_gt) = analyze_and_capture_declaration_only(
        &p,
        &dir_noop,
        &vendor_noop,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    write_fixture(
        &dir_noop,
        "[0, 1]",
        "with row ≺ col",
        "row * 2",
        "# v2 comment only",
    );
    let (noop_snap, noop_gt) = analyze_and_capture_declaration_only(
        &p,
        &dir_noop,
        &vendor_noop,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let noop_plan = plan_invalidation(Some(&base_snap), &noop_snap);
    let noop_report = audit_plan_against_fresh_builds(&noop_plan, &base_gt, &noop_gt);
    assert_eq!(noop_report.total_false_positives, 0);
    assert!(!noop_plan.units[&geom_id].frontend_analysis.is_hit());
    assert!(
        noop_plan.units[&main_id].frontend_analysis.is_hit(),
        "comment-only edit on space provider must keep consumer frontend cache hit: {:?}",
        noop_plan.units[&main_id].frontend_analysis
    );

    // 2. Imported axis domain edit invalidates consumer.
    write_fixture(&dir_noop, "[0, 2]", "with row ≺ col", "row * 2", "# v1");
    let (axis_snap, axis_gt) = analyze_and_capture_declaration_only(
        &p,
        &dir_noop,
        &vendor_noop,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let axis_plan = plan_invalidation(Some(&base_snap), &axis_snap);
    let axis_report = audit_plan_against_fresh_builds(&axis_plan, &base_gt, &axis_gt);
    assert_eq!(axis_report.total_false_positives, 0);
    assert!(
        !axis_plan.units[&main_id].frontend_analysis.is_hit(),
        "axis domain edit must invalidate downstream consumer"
    );

    // 3. Imported constraint predicate/polarity edit invalidates consumer.
    write_fixture(&dir_noop, "[0, 1]", "without row ≺ col", "row * 2", "# v1");
    let (pred_snap, pred_gt) = analyze_and_capture_declaration_only(
        &p,
        &dir_noop,
        &vendor_noop,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let pred_plan = plan_invalidation(Some(&base_snap), &pred_snap);
    let pred_report = audit_plan_against_fresh_builds(&pred_plan, &base_gt, &pred_gt);
    assert_eq!(pred_report.total_false_positives, 0);
    assert!(
        !pred_plan.units[&main_id].frontend_analysis.is_hit(),
        "constraint predicate polarity edit must invalidate downstream consumer"
    );

    // 4. Imported space method body edit invalidates consumer.
    write_fixture(&dir_noop, "[0, 1]", "with row ≺ col", "row + 1", "# v1");
    let (meth_snap, meth_gt) = analyze_and_capture_declaration_only(
        &p,
        &dir_noop,
        &vendor_noop,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let meth_plan = plan_invalidation(Some(&base_snap), &meth_snap);
    let meth_report = audit_plan_against_fresh_builds(&meth_plan, &base_gt, &meth_gt);
    assert_eq!(meth_report.total_false_positives, 0);
    assert!(
        !meth_plan.units[&main_id].frontend_analysis.is_hit(),
        "space method body edit must invalidate downstream consumer"
    );
}

#[test]
fn space_external_library_predicate_and_method_edits_invalidate_consumers_and_noop_hits() {
    use super::UnitKind;

    let p = pkg("ext-space-invalidation", "0.1.0", "root");
    let main_id = mod_id(&p, "src/main.fab");

    let write_fixture = |root: &Path,
                         domain: &str,
                         predicate: &str,
                         method_body: &str,
                         note: &str| {
        let vendor_home = root.join("vendor");
        let extlib_dir = vendor_home.join("extlib");
        let consumer_dir = root.join("consumer");

        write_file(
            &extlib_dir.join("faber.toml"),
            "[package]\nname = \"extlib\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"extlib\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
        );
        write_file(
            &extlib_dir.join("src/patch.fab"),
            &format!(
                "+++\nlocale = \"en\"\n+++\n\n{note}\n@ public\nspace Patch<size S> {{\n    axis size row ∈ {domain}\n    axis size col ∈ [0, 1]\n    {predicate}\n    fn score() → size ∴ {method_body}\n}}\n"
            ),
        );
        write_file(
            &consumer_dir.join("faber.toml"),
            "[package]\nname = \"ext-space-invalidation\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
        );
        write_file(
            &consumer_dir.join("src/main.fab"),
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"extlib:patch\" let p\n\n@ public\nspace LargePatch = p.Patch<size 16>\n\n@ public\nspace SmallPatch = p.Patch<size 6>\n",
        );
        (vendor_home, consumer_dir)
    };

    let tmp = TempDir::new().expect("tempdir");
    let (vendor_dir, consumer_dir) =
        write_fixture(tmp.path(), "[0, 1]", "with row ≺ col", "row * 2", "# v1");
    let (base_snap, base_gt) = analyze_and_capture_declaration_only(
        &p,
        &consumer_dir,
        &vendor_dir,
        ProviderCarriageMode::OmitCarried,
        None,
    );

    let ext_unit = base_snap
        .units
        .values()
        .find(|u| u.kind == UnitKind::ExternalLibrary)
        .expect("external library snapshot unit");
    assert!(
        ext_unit.space_bodies_digest.is_some(),
        "external library unit must capture space_bodies_digest instead of None"
    );

    // 1. Comment-only edit in external library keeps consumer cache hit.
    write_fixture(
        tmp.path(),
        "[0, 1]",
        "with row ≺ col",
        "row * 2",
        "# v2 comment only",
    );
    let (noop_snap, noop_gt) = analyze_and_capture_declaration_only(
        &p,
        &consumer_dir,
        &vendor_dir,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let noop_plan = plan_invalidation(Some(&base_snap), &noop_snap);
    let noop_report = audit_plan_against_fresh_builds(&noop_plan, &base_gt, &noop_gt);
    assert_eq!(noop_report.total_false_positives, 0);
    assert!(
        noop_plan.units[&main_id].frontend_analysis.is_hit(),
        "comment-only edit on external library space must keep consumer frontend cache hit: {:?}",
        noop_plan.units[&main_id].frontend_analysis
    );

    // 2. External library predicate edit invalidates consumer.
    write_fixture(tmp.path(), "[0, 1]", "with row ≼ col", "row * 2", "# v1");
    let (pred_snap, pred_gt) = analyze_and_capture_declaration_only(
        &p,
        &consumer_dir,
        &vendor_dir,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let pred_plan = plan_invalidation(Some(&base_snap), &pred_snap);
    let pred_report = audit_plan_against_fresh_builds(&pred_plan, &base_gt, &pred_gt);
    assert_eq!(pred_report.total_false_positives, 0);
    assert!(
        !pred_plan.units[&main_id].frontend_analysis.is_hit(),
        "external library space predicate edit must invalidate downstream consumer"
    );

    // 3. External library method body edit invalidates consumer.
    write_fixture(tmp.path(), "[0, 1]", "with row ≺ col", "row + col", "# v1");
    let (meth_snap, meth_gt) = analyze_and_capture_declaration_only(
        &p,
        &consumer_dir,
        &vendor_dir,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let meth_plan = plan_invalidation(Some(&base_snap), &meth_snap);
    let meth_report = audit_plan_against_fresh_builds(&meth_plan, &base_gt, &meth_gt);
    assert_eq!(meth_report.total_false_positives, 0);
    assert!(
        !meth_plan.units[&main_id].frontend_analysis.is_hit(),
        "external library space method body edit must invalidate downstream consumer"
    );
}

#[test]
fn mapping_import_roundtrip_and_provider_edit_invalidation() {
    use radix_module::hir::HirItemKind;
    use radix_types::{
        SpaceRef,
        space_count::SpaceCount,
        space_expr::{SpaceExprArena, SpaceMemberCount},
        space_mapping::member_count,
    };

    let p = pkg("mapping-cache", "0.1.0", "root");
    let main_id = mod_id(&p, "src/main.fab");
    let tmp = TempDir::new().expect("tempdir");
    let root = tmp.path().join("pkg");
    let vendor = tmp.path().join("vendor");
    write_file(
        &root.join("faber.toml"),
        "[package]\nname = \"mapping-cache\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    );
    let provider = |end: u32, hole: u32| {
        format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nspace A<size N> {{ axis size x ∈ 0 ‥ N }}\n@ public\nspace B {{ axis size y ∈ [0, {end}] }}\n@ public\nspace D<size N> = A<size N> {{ without x ≡ 1 }}\n@ public\nspace Maps<size N> = D<size N> → B\n@ public\nspace Inline<size N> = (A<size N> {{ without x ≡ {hole} }}) → B\n@ public\nspace Wide {{ axis size w0 ∈ 0 ‥ 4294967296\naxis size w1 ∈ 0 ‥ 4294967296\naxis size w2 ∈ 0 ‥ 4294967296\naxis size w3 ∈ 0 ‥ 4294967296\naxis size w4 ∈ 0 ‥ 4294967296 }}\n"
        )
    };
    write_file(&root.join("src/geom.fab"), &provider(1, 1));
    write_file(
        &root.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./geom\" let geom\n@ public\nspace Imported = geom.Maps<size 3>\n@ public\nspace Local = geom.D<size 3> → geom.B\n@ public\nspace Nested = geom.B → Imported\n@ public\nspace ImportedInline = geom.Inline<size 3>\n@ public\nspace WideLocal = geom.Wide\n",
    );
    let analyze = || {
        let config = Config::default().with_target(Target::HirRust);
        analyze_package_spec(
            &config,
            discover_package(&root).unwrap(),
            &LibraryResolver::with_optional_home(Some(vendor.clone())),
            false,
            None,
            &test_analysis_seams(),
        )
        .expect("analyze mapping package")
    };
    let program = analyze();
    let node = program.nodes.values().find(|node| node.analysis.hir.items.iter().any(|item| matches!(&item.kind, HirItemKind::Space(space) if node.analysis.interner.resolve(space.name) == "Imported"))).expect("consumer");
    let mut types = node.analysis.types.clone();
    let mut arena = SpaceExprArena::default();
    for (name, expected) in [
        ("Imported", 4_u128),
        ("Local", 4),
        ("Nested", 16),
        ("ImportedInline", 4),
    ] {
        let id = node
            .analysis
            .hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Space(space) if node.analysis.interner.resolve(space.name) == name => {
                    Some(item.def_id)
                }
                _ => None,
            })
            .expect("space");
        let Some(SpaceMemberCount::Exact(count)) =
            member_count(&SpaceRef::Named(id), &mut types, &mut arena).expect("valid count")
        else {
            panic!("exact count")
        };
        assert_eq!(
            arena.materialize(count, 128),
            Some(SpaceCount::from(expected)),
            "{name}"
        );
    }
    let wide = node
        .analysis
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space)
                if node.analysis.interner.resolve(space.name) == "WideLocal" =>
            {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap();
    assert_eq!(
        types
            .space_domain(wide)
            .unwrap()
            .metrics(&types)
            .unwrap()
            .capacity
            .unwrap()
            .bit_len(),
        161
    );
    let artifact =
        radix_module::hir::serialize::from_analyzed(&node.analysis, "mapping-fixture", "main.fab");
    let encoded = radix_hir_fhir::encode_sexp(&artifact).expect("encode HIR");
    let loaded = radix_module::hir::artifact::load_package_unit_sexp(&encoded).expect("load HIR");
    let mut restored_types = loaded.types.clone();
    let mut restored_arena = SpaceExprArena::default();
    let nested = loaded
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space) if loaded.interner.resolve(space.name) == "Nested" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("loaded nested mapping");
    let Some(SpaceMemberCount::Exact(count)) = member_count(
        &SpaceRef::Named(nested),
        &mut restored_types,
        &mut restored_arena,
    )
    .expect("loaded count") else {
        panic!("loaded exact count")
    };
    assert_eq!(
        restored_arena.materialize(count, 128),
        Some(SpaceCount::from(16_u128))
    );
    let inline = loaded
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space)
                if loaded.interner.resolve(space.name) == "ImportedInline" =>
            {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap();
    let Some(SpaceMemberCount::Exact(count)) = member_count(
        &SpaceRef::Named(inline),
        &mut restored_types,
        &mut restored_arena,
    )
    .expect("loaded inline count") else {
        panic!("loaded inline exact count")
    };
    assert_eq!(
        restored_arena.materialize(count, 128),
        Some(SpaceCount::from(4_u128))
    );
    let wide = loaded
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space) if loaded.interner.resolve(space.name) == "WideLocal" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap();
    assert_eq!(
        restored_types
            .space_domain(wide)
            .unwrap()
            .metrics(&restored_types)
            .unwrap()
            .capacity
            .unwrap()
            .bit_len(),
        161
    );
    let (base, _) = analyze_and_capture_declaration_only(
        &p,
        &root,
        &vendor,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let (warm, _) = analyze_and_capture_declaration_only(
        &p,
        &root,
        &vendor,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    assert!(
        plan_invalidation(Some(&base), &warm).units[&main_id]
            .frontend_analysis
            .is_hit()
    );
    write_file(&root.join("src/geom.fab"), &provider(1, 2));
    let (changed_predicate, _) = analyze_and_capture_declaration_only(
        &p,
        &root,
        &vendor,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    assert!(
        !plan_invalidation(Some(&base), &changed_predicate).units[&main_id]
            .frontend_analysis
            .is_hit()
    );
    write_file(&root.join("src/geom.fab"), &provider(2, 1));
    let (changed, _) = analyze_and_capture_declaration_only(
        &p,
        &root,
        &vendor,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    assert!(
        !plan_invalidation(Some(&base), &changed).units[&main_id]
            .frontend_analysis
            .is_hit()
    );
}

#[test]
fn nested_space_inner_predicate_or_method_edit_invalidates_consumer() {
    let p = pkg("nested-space-invalidation", "0.1.0", "root");
    let main_id = mod_id(&p, "src/main.fab");

    let write_fixture = |base: &std::path::Path,
                         inner_pred: &str,
                         inner_method: &str,
                         note: &str| {
        let vendor_home = base.join("vendor");
        let extlib_dir = vendor_home.join("extlib");
        let consumer_dir = base.join("consumer");
        write_file(
            &extlib_dir.join("faber.toml"),
            "[package]\nname = \"extlib\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"extlib\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
        );
        write_file(
            &extlib_dir.join("src/topology.fab"),
            &format!(
                "+++\nlocale = \"en\"\n+++\n\n{note}\n@ public\nspace Worker {{\n    axis size team ∈ 0‥4\n    axis size slot ∈ 0‥8\n    {inner_pred}\n    fn key() → size ∴ {inner_method}\n}}\n\n@ public\nspace Link {{\n    axis point<Worker> sender ∈ Worker\n    axis point<Worker> target ∈ Worker\n    with sender.team ≡ target.team\n    with sender.key() ≢ target.key()\n}}\n"
            ),
        );
        write_file(
            &consumer_dir.join("faber.toml"),
            "[package]\nname = \"nested-space-invalidation\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
        );
        write_file(
            &consumer_dir.join("src/main.fab"),
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"extlib:topology\" let topo\n\nfn check(point<topo.Link> link) → unsigned {\n    return link.sender.team + link.sender.key()\n}\n",
        );
        (vendor_home, consumer_dir)
    };

    let tmp = TempDir::new().expect("tempdir");
    let (vendor_dir, consumer_dir) =
        write_fixture(tmp.path(), "with team ≢ 2", "team * 8 + slot", "# v1");
    let (base_snap, base_gt) = analyze_and_capture_declaration_only(
        &p,
        &consumer_dir,
        &vendor_dir,
        ProviderCarriageMode::OmitCarried,
        None,
    );

    // Comment-only edit keeps cache hit with zero false positives.
    write_fixture(tmp.path(), "with team ≢ 2", "team * 8 + slot", "# v2");
    let (noop_snap, noop_gt) = analyze_and_capture_declaration_only(
        &p,
        &consumer_dir,
        &vendor_dir,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let noop_plan = plan_invalidation(Some(&base_snap), &noop_snap);
    let noop_report = audit_plan_against_fresh_builds(&noop_plan, &base_gt, &noop_gt);
    assert_eq!(noop_report.total_false_positives, 0);
    assert!(
        noop_plan.units[&main_id].frontend_analysis.is_hit(),
        "comment-only edit on nested provider must keep consumer cache hit: {:?}",
        noop_plan.units[&main_id].frontend_analysis
    );

    // Editing only the inner predicate invalidates the consumer.
    write_fixture(tmp.path(), "with team ≢ 3", "team * 8 + slot", "# v1");
    let (pred_snap, pred_gt) = analyze_and_capture_declaration_only(
        &p,
        &consumer_dir,
        &vendor_dir,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let pred_plan = plan_invalidation(Some(&base_snap), &pred_snap);
    let pred_report = audit_plan_against_fresh_builds(&pred_plan, &base_gt, &pred_gt);
    assert_eq!(pred_report.total_false_positives, 0);
    assert!(
        !pred_plan.units[&main_id].frontend_analysis.is_hit(),
        "inner space predicate edit must invalidate downstream consumer"
    );

    // Editing only the inner method body invalidates the consumer via space_bodies_digest (#3136).
    write_fixture(tmp.path(), "with team ≢ 2", "team * 8 + slot + 1", "# v1");
    let (meth_snap, meth_gt) = analyze_and_capture_declaration_only(
        &p,
        &consumer_dir,
        &vendor_dir,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let meth_plan = plan_invalidation(Some(&base_snap), &meth_snap);
    let meth_report = audit_plan_against_fresh_builds(&meth_plan, &base_gt, &meth_gt);
    assert_eq!(meth_report.total_false_positives, 0);
    assert!(
        !meth_plan.units[&main_id].frontend_analysis.is_hit(),
        "inner space method body edit must invalidate downstream consumer"
    );
}

#[test]
fn mapping_axis_consumer_roundtrip_reload_and_codomain_invalidation() {
    use radix_module::hir::HirItemKind;
    use radix_types::{
        SpaceRef,
        space_count::SpaceCount,
        space_expr::{SpaceExprArena, SpaceMemberCount},
        space_mapping::member_count,
    };

    let p = pkg("mapping-axis-invalidation", "0.1.0", "root");
    let main_id = mod_id(&p, "src/main.fab");

    let write_fixture = |base: &std::path::Path, codomain: &str, note: &str, main_src: &str| {
        let vendor_home = base.join("vendor");
        let extlib_dir = vendor_home.join("extlib");
        let consumer_dir = base.join("consumer");
        write_file(
            &extlib_dir.join("faber.toml"),
            "[package]\nname = \"extlib\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"extlib\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
        );
        write_file(
            &extlib_dir.join("src/topology.fab"),
            &format!(
                "+++\nlocale = \"en\"\n+++\n\n{note}\n@ public\nspace Bit {{\n    axis bool b ∈ [false, true]\n}}\n\n@ public\nspace AltBit {{\n    axis bool b ∈ [false, true]\n}}\n\n@ public\nspace Rule = Bit → {codomain}\n\n@ public\nspace Config {{\n    axis point<Rule> r ∈ Rule\n}}\n"
            ),
        );
        write_file(
            &consumer_dir.join("faber.toml"),
            "[package]\nname = \"mapping-axis-invalidation\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
        );
        write_file(&consumer_dir.join("src/main.fab"), main_src);
        (vendor_home, consumer_dir)
    };

    let apply_twice_main = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"extlib:topology\" let topo\n\n@ public\nspace LocalCfg = topo.Config\n\nfn apply_twice(point<topo.Config> cfg, point<topo.Bit> x) → point<topo.Bit> {\n    let point<topo.Rule> r1 ← cfg.r\n    let point<topo.Rule> r2 ← cfg.r\n    let point<topo.Bit> mid ← r1(x)\n    return r2(mid)\n}\n";
    let project_rule_main = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"extlib:topology\" let topo\n\n@ public\nspace LocalCfg = topo.Config\n\nfn project_rule(point<topo.Config> cfg) → point<topo.Rule> {\n    return cfg.r\n}\n";

    let tmp = TempDir::new().expect("tempdir");
    let (vendor_dir, consumer_dir) = write_fixture(tmp.path(), "Bit", "# v1", apply_twice_main);

    // Cold analysis: consumer typechecks double use of imported mapping axis and call application.
    let analyze = || {
        let config = Config::default().with_target(Target::HirRust);
        analyze_package_spec(
            &config,
            discover_package(&consumer_dir).expect("discover consumer"),
            &LibraryResolver::with_optional_home(Some(vendor_dir.clone())),
            false,
            None,
            &test_analysis_seams(),
        )
    };
    let program = analyze().expect("analyze mapping-axis consumer");
    let node = program
        .nodes
        .values()
        .find(|node| {
            node.analysis.hir.items.iter().any(|item| {
                matches!(&item.kind, HirItemKind::Space(space) if node.analysis.interner.resolve(space.name) == "LocalCfg")
            })
        })
        .expect("consumer node");
    let local_cfg_id = node
        .analysis
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space)
                if node.analysis.interner.resolve(space.name) == "LocalCfg" =>
            {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("LocalCfg def_id");
    let mut cold_types = node.analysis.types.clone();
    let mut cold_arena = SpaceExprArena::default();
    let Some(SpaceMemberCount::Exact(cold_count)) = member_count(
        &SpaceRef::Named(local_cfg_id),
        &mut cold_types,
        &mut cold_arena,
    )
    .expect("cold count") else {
        panic!("expected exact cold count for mapping-axis LocalCfg");
    };
    assert_eq!(
        cold_arena.materialize(cold_count, 128),
        Some(SpaceCount::from(4_u128))
    );

    // FHIR S-exp reload preserves identical mapping-axis domain count.
    let artifact =
        radix_module::hir::serialize::from_analyzed(&node.analysis, "mapping-axis", "main.fab");
    let encoded = radix_hir_fhir::encode_sexp(&artifact).expect("encode HIR");
    let loaded = radix_module::hir::artifact::load_package_unit_sexp(&encoded).expect("load HIR");
    let loaded_cfg_id = loaded
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space) if loaded.interner.resolve(space.name) == "LocalCfg" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("reloaded LocalCfg def_id");
    let mut reloaded_types = loaded.types.clone();
    let mut reloaded_arena = SpaceExprArena::default();
    let Some(SpaceMemberCount::Exact(reloaded_count)) = member_count(
        &SpaceRef::Named(loaded_cfg_id),
        &mut reloaded_types,
        &mut reloaded_arena,
    )
    .expect("reloaded count") else {
        panic!("expected exact reloaded count for mapping-axis LocalCfg");
    };
    assert_eq!(
        reloaded_arena.materialize(reloaded_count, 128),
        Some(SpaceCount::from(4_u128))
    );

    // Editing ONLY the provider mapping's codomain rejects `apply_twice` because `r1(x)` now
    // yields `point<topo.AltBit>` instead of `point<topo.Bit>`.
    write_fixture(tmp.path(), "AltBit", "# v1", apply_twice_main);
    let Err(diags) = analyze() else {
        panic!("codomain edit must break point<topo.Bit> return");
    };
    assert!(
        diags
            .iter()
            .any(|d| matches!(d.message.as_str(), "E0877" | "E0900" | "E1040")),
        "expected type mismatch diagnostic after codomain edit, got {diags:?}"
    );

    // With a codomain-agnostic consumer, comment-only edits stay cache hits and codomain-only
    // edits invalidate the consumer with zero false positives.
    write_fixture(tmp.path(), "Bit", "# v1", project_rule_main);
    let (base_snap, base_gt) = analyze_and_capture_declaration_only(
        &p,
        &consumer_dir,
        &vendor_dir,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    write_fixture(tmp.path(), "Bit", "# v2", project_rule_main);
    let (noop_snap, noop_gt) = analyze_and_capture_declaration_only(
        &p,
        &consumer_dir,
        &vendor_dir,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let noop_plan = plan_invalidation(Some(&base_snap), &noop_snap);
    let noop_report = audit_plan_against_fresh_builds(&noop_plan, &base_gt, &noop_gt);
    assert_eq!(noop_report.total_false_positives, 0);
    assert!(
        noop_plan.units[&main_id].frontend_analysis.is_hit(),
        "comment-only edit on mapping-axis provider must keep consumer cache hit: {:?}",
        noop_plan.units[&main_id].frontend_analysis
    );

    write_fixture(tmp.path(), "AltBit", "# v1", project_rule_main);
    let (codomain_snap, codomain_gt) = analyze_and_capture_declaration_only(
        &p,
        &consumer_dir,
        &vendor_dir,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let codomain_plan = plan_invalidation(Some(&base_snap), &codomain_snap);
    let codomain_report = audit_plan_against_fresh_builds(&codomain_plan, &base_gt, &codomain_gt);
    assert_eq!(codomain_report.total_false_positives, 0);
    assert!(
        !codomain_plan.units[&main_id].frontend_analysis.is_hit(),
        "provider mapping codomain edit must invalidate downstream consumer"
    );
}

#[test]
fn field_consumer_cold_warm_and_domain_or_layout_invalidation() {
    use radix_module::hir::HirItemKind;
    use radix_types::{FieldLayout, NumericWidth, Primitive, SpaceRef, Type};

    let p = pkg("field-consumer-invalidation", "0.1.0", "root");
    let main_id = mod_id(&p, "src/main.fab");

    let write_fixture = |base: &std::path::Path,
                         domain: &str,
                         layout_suffix: &str,
                         note: &str,
                         main_src: &str| {
        let vendor_home = base.join("vendor");
        let extlib_dir = vendor_home.join("extlib");
        let consumer_dir = base.join("consumer");
        write_file(
            &extlib_dir.join("faber.toml"),
            "[package]\nname = \"extlib\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"extlib\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
        );
        write_file(
            &extlib_dir.join("src/fields.fab"),
            &format!(
                "+++\nlocale = \"en\"\n+++\n\n{note}\n@ public\nspace GridA {{\n    axis unsigned x ∈ exclusive 4\n}}\n\n@ public\nspace GridB {{\n    axis unsigned x ∈ exclusive 4\n}}\n\n@ public\nfn consume(field<{domain}, f32{layout_suffix}> f) → void {{}}\n"
            ),
        );
        write_file(
            &consumer_dir.join("faber.toml"),
            "[package]\nname = \"field-consumer-invalidation\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
        );
        write_file(&consumer_dir.join("src/main.fab"), main_src);
        (vendor_home, consumer_dir)
    };

    let typed_main = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"extlib:fields\" let fields\n\nfn run(field<fields.GridA, f32> f) → void {\n    fields.consume(f)\n}\n";
    let decl_main = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"extlib:fields\" let fields\n\nfn hold(field<fields.GridA, f32> f) → void {}\n";

    let tmp = TempDir::new().expect("tempdir");
    let (vendor_dir, consumer_dir) = write_fixture(tmp.path(), "GridA", "", "# v1", typed_main);

    let analyze = || {
        let config = Config::default().with_target(Target::HirRust);
        analyze_package_spec(
            &config,
            discover_package(&consumer_dir).expect("discover consumer"),
            &LibraryResolver::with_optional_home(Some(vendor_dir.clone())),
            false,
            None,
            &test_analysis_seams(),
        )
    };

    // Cold analysis succeeds and rebinds `fields.GridA` inside `run`'s field parameter.
    let program = analyze().expect("cold analyze field consumer");
    let node = program
        .nodes
        .values()
        .find(|node| {
            node.analysis.hir.items.iter().any(|item| {
                matches!(&item.kind, HirItemKind::Function(func) if node.analysis.interner.resolve(func.name) == "run")
            })
        })
        .expect("consumer node");
    let run_fn = node
        .analysis
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(func) if node.analysis.interner.resolve(func.name) == "run" => {
                Some(func)
            }
            _ => None,
        })
        .expect("run fn");
    let Type::Field {
        domain: SpaceRef::Named(cold_grid_a),
        element: cold_elem,
        layout: cold_layout,
    } = node.analysis.types.get(run_fn.params[0].ty)
    else {
        panic!("expected Type::Field on run param");
    };
    assert_eq!(*cold_layout, FieldLayout::Compact);
    assert_eq!(
        node.analysis.types.get(*cold_elem),
        &Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
    );
    let fields_sym = node.analysis.interner.lookup("fields").expect("fields sym");
    let consume_sym = node
        .analysis
        .interner
        .lookup("consume")
        .expect("consume sym");
    let consume_fn = node
        .analysis
        .resolver
        .namespace_file_function(fields_sym, consume_sym)
        .expect("expected imported fields.consume");
    let Type::Field {
        domain: SpaceRef::Named(imported_grid_a),
        layout: imported_layout,
        ..
    } = node.analysis.types.get(consume_fn.params[0].ty)
    else {
        panic!("expected Type::Field on imported fields.consume");
    };
    assert_eq!(imported_grid_a, cold_grid_a);
    assert_eq!(*imported_layout, FieldLayout::Compact);

    // Changed domain (GridA -> GridB, unchanged element count 4) rejects typed consumer call.
    write_fixture(tmp.path(), "GridB", "", "# v3", typed_main);
    let Err(domain_diags) = analyze() else {
        panic!("changed provider field domain must reject consumer call");
    };
    assert!(
        domain_diags
            .iter()
            .any(|d| matches!(d.message.as_str(), "E0825" | "E0877" | "E0900" | "E1040")),
        "expected type mismatch diagnostic after domain edit, got {domain_diags:?}"
    );

    // Changed layout (compact -> masked, unchanged element count 4) rejects typed consumer call.
    write_fixture(tmp.path(), "GridA", ", via masked", "# v4", typed_main);
    let Err(layout_diags) = analyze() else {
        panic!("changed provider field layout must reject consumer call");
    };
    assert!(
        layout_diags
            .iter()
            .any(|d| matches!(d.message.as_str(), "E0825" | "E0877" | "E0900" | "E1040")),
        "expected type mismatch diagnostic after layout edit, got {layout_diags:?}"
    );

    // With a consumer that stays valid across provider edits, verify warm hit on comment-only
    // edit and invalidation on changed domain or layout despite unchanged element count (4).
    write_fixture(tmp.path(), "GridA", "", "# v1", decl_main);
    let (base_snap, base_gt) = analyze_and_capture_declaration_only(
        &p,
        &consumer_dir,
        &vendor_dir,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    write_fixture(tmp.path(), "GridA", "", "# v2", decl_main);
    let (noop_snap, noop_gt) = analyze_and_capture_declaration_only(
        &p,
        &consumer_dir,
        &vendor_dir,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let noop_plan = plan_invalidation(Some(&base_snap), &noop_snap);
    let noop_report = audit_plan_against_fresh_builds(&noop_plan, &base_gt, &noop_gt);
    assert_eq!(noop_report.total_false_positives, 0);
    assert!(
        noop_plan.units[&main_id].frontend_analysis.is_hit(),
        "comment-only edit on field consumer provider must stay a cache hit: {:?}",
        noop_plan.units[&main_id].frontend_analysis
    );

    write_fixture(tmp.path(), "GridB", "", "# v3", decl_main);
    let (domain_snap, domain_gt) = analyze_and_capture_declaration_only(
        &p,
        &consumer_dir,
        &vendor_dir,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let domain_plan = plan_invalidation(Some(&base_snap), &domain_snap);
    let domain_report = audit_plan_against_fresh_builds(&domain_plan, &base_gt, &domain_gt);
    assert_eq!(domain_report.total_false_positives, 0);
    assert!(
        !domain_plan.units[&main_id].frontend_analysis.is_hit(),
        "changed field domain with equal element count must invalidate consumer"
    );

    write_fixture(tmp.path(), "GridA", ", via masked", "# v4", decl_main);
    let (layout_snap, layout_gt) = analyze_and_capture_declaration_only(
        &p,
        &consumer_dir,
        &vendor_dir,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let layout_plan = plan_invalidation(Some(&base_snap), &layout_snap);
    let layout_report = audit_plan_against_fresh_builds(&layout_plan, &base_gt, &layout_gt);
    assert_eq!(layout_report.total_false_positives, 0);
    assert!(
        !layout_plan.units[&main_id].frontend_analysis.is_hit(),
        "changed field layout with equal element count must invalidate consumer"
    );
}

#[test]
fn relation_import_roundtrip_warm_reload_and_endpoint_invalidation() {
    use radix_module::hir::HirItemKind;
    use radix_types::{
        SpaceRef,
        space_count::SpaceCount,
        space_expr::{SpaceExprArena, SpaceMemberCount},
        space_mapping::member_count,
    };

    let p = pkg("relation-cache", "0.1.0", "root");
    let main_id = mod_id(&p, "src/main.fab");
    let tmp = TempDir::new().expect("tempdir");
    let root = tmp.path().join("pkg");
    let vendor = tmp.path().join("vendor");
    write_file(
        &root.join("faber.toml"),
        "[package]\nname = \"relation-cache\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    );

    let provider = |rel_expr: &str, excluded: u32, note: &str| {
        format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n{note}\n@ public\nspace Bit {{ axis bool v ∈ [false, true] }}\n@ public\nspace A {{ axis size x ∈ [0, 1, 2] }}\n@ public\nspace B {{ axis size y ∈ [0, 1] }}\n@ public\nspace SelfRel = A ↔ A\n@ public\nspace Rel = {rel_expr}\n@ public\nspace Rev = B ↔ A\n@ public\nspace Refined = A {{ without x ≡ {excluded} }} ↔ B\n"
        )
    };
    let qualified_main = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./geom\" let geom\n@ public\nspace LocalSelf = geom.SelfRel\n@ public\nspace LocalRel = geom.Rel\n@ public\nspace LocalRev = geom.Rev\n@ public\nspace LocalRefined = geom.Refined\n@ public\nfn holds(point<geom.Rel> r, point<geom.A> a, point<geom.B> b) → bool {\n    return r(a, b)\n}\n";
    let selective_main = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./geom\" let { A, B, SelfRel, Rel, Rev, Refined }\n@ public\nspace LocalSelf = SelfRel\n@ public\nspace LocalRel = Rel\n@ public\nspace LocalRev = Rev\n@ public\nspace LocalRefined = Refined\n@ public\nfn holds(point<Rel> r, point<A> a, point<B> b) → bool {\n    return r(a, b)\n}\n";
    let endpoint_neutral_main = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./geom\" let { Rel, Refined }\n@ public\nspace LocalRel = Rel\n@ public\nspace LocalRefined = Refined\n";

    let analyze = || {
        let config = Config::default().with_target(Target::HirRust);
        analyze_package_spec(
            &config,
            discover_package(&root).unwrap(),
            &LibraryResolver::with_optional_home(Some(vendor.clone())),
            false,
            None,
            &test_analysis_seams(),
        )
    };

    for (label, consumer_src) in [("qualified", qualified_main), ("selective", selective_main)] {
        write_file(&root.join("src/geom.fab"), &provider("A ↔ B", 1, "# v1"));
        write_file(&root.join("src/main.fab"), consumer_src);
        let program = analyze().unwrap_or_else(|e| panic!("{label} cold analyze failed: {e:?}"));
        let node = program
            .nodes
            .values()
            .find(|node| {
                node.analysis.hir.items.iter().any(|item| {
                    matches!(&item.kind, HirItemKind::Space(space) if node.analysis.interner.resolve(space.name) == "LocalRel")
                })
            })
            .expect("consumer node");
        let mut types = node.analysis.types.clone();
        let mut arena = SpaceExprArena::default();
        for (name, expected) in [
            ("LocalSelf", 512_u128),
            ("LocalRel", 64),
            ("LocalRev", 64),
            ("LocalRefined", 16),
        ] {
            let id = node
                .analysis
                .hir
                .items
                .iter()
                .find_map(|item| match &item.kind {
                    HirItemKind::Space(space)
                        if node.analysis.interner.resolve(space.name) == name =>
                    {
                        Some(item.def_id)
                    }
                    _ => None,
                })
                .expect("space");
            let Some(SpaceMemberCount::Exact(count)) =
                member_count(&SpaceRef::Named(id), &mut types, &mut arena)
                    .unwrap_or_else(|e| panic!("{label} {name}: {e:?}"))
            else {
                panic!("{label} {name}: expected exact count")
            };
            assert_eq!(
                arena.materialize(count, 128),
                Some(SpaceCount::from(expected)),
                "{label} {name}"
            );
        }

        // FHIR S-exp round-trip preserves distinct relation counts and refined endpoints.
        let artifact = radix_module::hir::serialize::from_analyzed(
            &node.analysis,
            "relation-fixture",
            "main.fab",
        );
        let encoded = radix_hir_fhir::encode_sexp(&artifact).expect("encode HIR");
        let loaded = radix_module::hir::artifact::load_package_unit_sexp(&encoded).expect("load");
        let mut loaded_types = loaded.types.clone();
        let mut loaded_arena = SpaceExprArena::default();
        for (name, expected) in [
            ("LocalSelf", 512_u128),
            ("LocalRel", 64),
            ("LocalRev", 64),
            ("LocalRefined", 16),
        ] {
            let id = loaded
                .hir
                .items
                .iter()
                .find_map(|item| match &item.kind {
                    HirItemKind::Space(space) if loaded.interner.resolve(space.name) == name => {
                        Some(item.def_id)
                    }
                    _ => None,
                })
                .expect("loaded space");
            let Some(SpaceMemberCount::Exact(count)) =
                member_count(&SpaceRef::Named(id), &mut loaded_types, &mut loaded_arena)
                    .unwrap_or_else(|e| panic!("{label} loaded {name}: {e:?}"))
            else {
                panic!("{label} loaded {name}: expected exact count")
            };
            assert_eq!(
                loaded_arena.materialize(count, 128),
                Some(SpaceCount::from(expected)),
                "{label} loaded {name}"
            );
        }

        // Swapping endpoints (A ↔ B -> B ↔ A) breaks consumer `r(a, b)`.
        write_file(&root.join("src/geom.fab"), &provider("B ↔ A", 1, "# v1"));
        assert!(
            analyze().is_err(),
            "{label}: swapping relation endpoints must change consumer diagnostics"
        );

        // Replacing relation with representation type (A × B) → Bit breaks consumer `r(a, b)`.
        write_file(
            &root.join("src/geom.fab"),
            &provider("(A × B) → Bit", 1, "# v1"),
        );
        assert!(
            analyze().is_err(),
            "{label}: replacing relation with representation mapping must break consumer"
        );
    }

    // Warm reload invalidation checks: comment-only edit hits cache; endpoint swap, predicate
    // edit, and representation-type replacement all invalidate consumer with zero false positives.
    write_file(&root.join("src/main.fab"), endpoint_neutral_main);
    write_file(&root.join("src/geom.fab"), &provider("A ↔ B", 1, "# v1"));
    let (base, base_gt) = analyze_and_capture_declaration_only(
        &p,
        &root,
        &vendor,
        ProviderCarriageMode::OmitCarried,
        None,
    );

    write_file(&root.join("src/geom.fab"), &provider("A ↔ B", 1, "# v2"));
    let (warm, warm_gt) = analyze_and_capture_declaration_only(
        &p,
        &root,
        &vendor,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let warm_plan = plan_invalidation(Some(&base), &warm);
    assert_eq!(
        audit_plan_against_fresh_builds(&warm_plan, &base_gt, &warm_gt).total_false_positives,
        0
    );
    assert!(
        warm_plan.units[&main_id].frontend_analysis.is_hit(),
        "comment-only relation provider edit must stay a cache hit"
    );

    for (edit_label, rel_expr, excluded) in [
        ("swapped endpoints", "B ↔ A", 1),
        ("refined predicate", "A ↔ B", 2),
        ("representation type", "(A × B) → Bit", 1),
    ] {
        write_file(
            &root.join("src/geom.fab"),
            &provider(rel_expr, excluded, "# v1"),
        );
        let (edited, edited_gt) = analyze_and_capture_declaration_only(
            &p,
            &root,
            &vendor,
            ProviderCarriageMode::OmitCarried,
            None,
        );
        let plan = plan_invalidation(Some(&base), &edited);
        assert_eq!(
            audit_plan_against_fresh_builds(&plan, &base_gt, &edited_gt).total_false_positives,
            0,
            "{edit_label}"
        );
        assert!(
            !plan.units[&main_id].frontend_analysis.is_hit(),
            "{edit_label} must invalidate downstream consumer"
        );
    }
}

#[test]
fn space_bodies_digest_invalidates_edited_bound_and_alpha_normalizes_binders() {
    use super::compute_space_bodies_digest;
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
    use radix_module::locale::LocalePack;

    let analyze = |src: &str| {
        let pack =
            LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path("en"))
                .expect("en pack");
        let session = Session::new(Config::default().with_resolved_locale_pack(pack));
        analyze_source(&session, "fam.fab", src, AnalyzeRequest::default()).expect("analyze")
    };

    let bound_8 = analyze(
        "space Team { axis unsigned id ∈ exclusive 2 }\n\
         space Worker<size N>(point<Team> team) { axis unsigned slot ∈ exclusive N }\n\
         space Staff = Worker<size 8>\n",
    );
    let bound_16 = analyze(
        "space Team { axis unsigned id ∈ exclusive 2 }\n\
         space Worker<size N>(point<Team> team) { axis unsigned slot ∈ exclusive N }\n\
         space Staff = Worker<size 16>\n",
    );
    let d_bound_8 = compute_space_bodies_digest(&bound_8.hir, &bound_8.types, &bound_8.interner)
        .expect("digest 8")
        .expect("some 8");
    let d_bound_16 =
        compute_space_bodies_digest(&bound_16.hir, &bound_16.types, &bound_16.interner)
            .expect("digest 16")
            .expect("some 16");
    assert_ne!(
        d_bound_8, d_bound_16,
        "editing a partial family specialization bound must invalidate space_bodies_digest"
    );

    let binder_t = analyze(
        "space Team { axis unsigned id ∈ exclusive 2 }\n\
         space Roster(point<Team> t) { axis unsigned slot ∈ exclusive 2 }\n\
         space All = ∑ t ∈ Team { Roster(t) }\n",
    );
    let binder_u = analyze(
        "space Team { axis unsigned id ∈ exclusive 2 }\n\
         space Roster(point<Team> t) { axis unsigned slot ∈ exclusive 2 }\n\
         space All = ∑ u ∈ Team { Roster(u) }\n",
    );
    let d_t = compute_space_bodies_digest(&binder_t.hir, &binder_t.types, &binder_t.interner)
        .expect("digest t")
        .expect("some t");
    let d_u = compute_space_bodies_digest(&binder_u.hir, &binder_u.types, &binder_u.interner)
        .expect("digest u")
        .expect("some u");
    assert_eq!(
        d_t, d_u,
        "alpha-renaming a dependent space binder must preserve space_bodies_digest"
    );
}
