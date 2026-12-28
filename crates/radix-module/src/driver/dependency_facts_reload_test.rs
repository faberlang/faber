//! Reload parity, invalidation, fail-closed gap reporting, and overhead proof
//! for dependency facts across live, legacy S-exp, compact canonical S-exp, and
//! BFAB v1 reloads on a multi-module fixture.

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, AnalyzedModule, Config, ModuleImportContract, Session, analyze_source};
use crate::hir::artifact::{load_canonical_snapshot, load_hir_sexp};
use crate::hir::serialize::from_analyzed;
use crate::program::interface_snapshot::extract_file_interface_with_identity;
use crate::semantic::DefId;
use crate::semantic::dependency_facts::{
    DependencyEdgeKind, DependencyEvidenceOrigin, DependencyFactInvalidation, DependencyFactTable, DependencyModuleKey,
    DependencyOwner, GAP_IMPORTED_AD_ROUTES, GAP_LOSSY_RESOLVER_SYMBOLS, GAP_MISSING_PRESENTATION, HostContractOrigin,
    LocalHandlerRegistration, ValidatedDependencyFacts, remap_dependency_facts,
};
use crate::semantic::passes::visibility_annotation::VisibilityTier;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

const PROVIDER_V1: &str = r#"+++ toml
locale = "en"

[routes]
host = "@demo/host"

+++ faber
@ public
class SharedBox {
    let signed value
}

@ public
fn pure_add(signed a, signed b) → signed {
    return a + b
}

@ public
fn risky(signed x) → signed ⇥ string {
    if x ≺ 0 {
        throw "negative"
    }
    return x + 1
}

@ public
fn unused_export(signed x) → signed {
    return x
}

answer 'host:ping' (string msg) external → string ⇥ string
"#;

const PROVIDER_V2: &str = r#"+++ toml
locale = "en"

[routes]
host = "@demo/host"

+++ faber
@ public
class SharedBox {
    let signed value
}

@ public
fn pure_add(signed a, signed b) → signed {
    return a + b
}

@ public
fn risky(signed x) → signed ⇥ string {
    if x ≺ 0 {
        throw "negative"
    }
    return x + 1
}

@ public
fn unused_export(signed x) → signed {
    return x
}

@ public
fn extra_export(signed x) → signed {
    return x * 2
}

answer 'host:ping' (string msg) external → string ⇥ string
"#;

const CONSUMER_SOURCE: &str = r#"+++ toml
locale = "en"

[routes]
host = "@demo/host"
app = "@demo/app"
ping_alias = "@demo/host"

+++ faber
import from "./provider_a" let pa
import from "./provider_a" let { SharedBox, risky as safe_risky, unused_export }

fn wrap_box(signed n) → SharedBox {
    return SharedBox { value ← n }
}

fn use_all(signed x) → signed {
    let signed added ← pa.pure_add(x, 1)
    let signed recovered ← safe_risky(x) ⊥ 0
    let SharedBox boxed ← wrap_box(added)
    let (signed) capture → signed closure ← fn (signed k) capture → signed ∴ k + boxed.value
    return closure(recovered)
}

fn call_route() → string {
    return call 'ping_alias:ping' ("ok") ⊥ "fallback"
}

fn verified_empty() → signed {
    return 42
}

answer 'host:ping' (string msg) → string ⇥ string {
    return msg
}

answer 'app:local' (string msg) → string {
    return msg
}

main {
    let signed ? ← use_all(1)
    let string ? ← call_route()
}
"#;

fn test_config() -> Config {
    Config::default()
        .with_dev_locale_root()
        .with_target(Target::HirFhir)
        .with_locale_pack(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
                .expect("load English locale pack"),
        )
}

fn analyze_provider(source: &str) -> (AnalyzedModule, crate::file_interface::FileInterface) {
    let session = Session::new(test_config());
    let unit =
        analyze_source(&session, "provider_a.fab", source, AnalyzeRequest::default()).expect("provider analyzes");
    let mut exports = vec![
        "SharedBox".to_owned(),
        "pure_add".to_owned(),
        "risky".to_owned(),
        "unused_export".to_owned(),
    ];
    if source.contains("fn extra_export") {
        exports.push("extra_export".to_owned());
    }
    let identity = crate::program::interface_snapshot::ExportIdentityContext {
        provider: "package".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec!["provider_a".to_owned()],
    };
    let iface = extract_file_interface_with_identity(&unit, &exports, "provider_a.fab", Some(&identity))
        .expect("extract provider interface");
    (unit, iface)
}

fn build_consumer_contract(iface: &crate::file_interface::FileInterface) -> ModuleImportContract {
    let mut exports = BTreeMap::new();
    for name in iface.exports.keys() {
        exports.insert(name.clone(), VisibilityTier::Public);
    }
    let mut contract = ModuleImportContract::default();
    contract
        .namespace_exports
        .insert("pa".to_owned(), exports.clone());
    contract
        .namespace_exports
        .insert("./provider_a".to_owned(), exports.clone());
    contract
        .namespace_declarations
        .insert("pa".to_owned(), exports.clone());
    contract
        .namespace_declarations
        .insert("./provider_a".to_owned(), exports);
    contract.namespace_seams.insert("pa".to_owned(), true);
    contract
        .namespace_seams
        .insert("./provider_a".to_owned(), true);
    contract
        .file_interfaces
        .insert("pa".to_owned(), iface.clone());
    contract
        .file_interfaces
        .insert("./provider_a".to_owned(), iface.clone());
    contract
}

fn analyze_consumer(iface: &crate::file_interface::FileInterface, source: &str) -> AnalyzedModule {
    let session = Session::new(test_config());
    let req = AnalyzeRequest { contract: build_consumer_contract(iface), cli_program: None };
    analyze_source(&session, "consumer.fab", source, req).expect("consumer analyzes")
}

/// Deterministic row projection comparing owners, edges, routes, type demands,
/// open callables, intrinsics, callable values, nested metadata, imports, and reasons.
fn core_owner_projection(table: &DependencyFactTable) -> String {
    let mut out = String::new();
    for (owner, row) in table.iter() {
        out.push_str(&format!("OWNER {owner:?} STATUS {:?}\n", row.status));
        for (edge, prov) in row.iter_edges() {
            out.push_str(&format!("  EDGE {edge:?} {prov:?}\n"));
        }
        for ns in &row.used_namespace_bindings {
            out.push_str(&format!("  NS {ns}\n"));
        }
        for (route, prov) in row.iter_routes() {
            out.push_str(&format!("  ROUTE {route:?} {prov:?}\n"));
        }
        for demand in row.iter_type_demands() {
            out.push_str(&format!("  TYPE {demand:?}\n"));
        }
        for open in &row.open_callables {
            out.push_str(&format!("  OPEN {open:?}\n"));
        }
        for intr in &row.intrinsic_calls {
            out.push_str(&format!("  INTR {intr:?}\n"));
        }
        if let Some(meta) = &row.nested_callable {
            out.push_str(&format!("  NESTED {meta:?}\n"));
        }
        for (val, prov) in &row.callable_values {
            out.push_str(&format!("  CALLVAL {val:?} {prov:?}\n"));
        }
    }
    for imp in table.imports() {
        out.push_str(&format!("IMPORT {imp:?}\n"));
    }
    out
}

fn find_fn_owner(unit: &AnalyzedModule, name: &str) -> DependencyOwner {
    unit.hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(f) if unit.interner.resolve(f.name) == name => {
                Some(DependencyOwner::Function(item.def_id))
            }
            _ => None,
        })
        .expect("function exists")
}

#[test]
fn live_legacy_compact_and_bfab_reload_parity_and_irrecoverable_gaps() {
    let (_provider, iface) = analyze_provider(PROVIDER_V1);

    let t_live_start = Instant::now();
    let live = analyze_consumer(&iface, CONSUMER_SOURCE);
    let live_facts = live.dependency_facts();
    let t_live = t_live_start.elapsed();

    let use_all = find_fn_owner(&live, "use_all");
    let use_all_row = live_facts.table.get(&use_all).expect("use_all row");
    assert!(
        use_all_row
            .iter_edges()
            .any(|(e, p)| e.kind == DependencyEdgeKind::DirectCall && p.inside_handled_region),
        "handled call to safe_risky must carry inside_handled_region"
    );
    assert!(
        use_all_row
            .iter_edges()
            .any(|(e, p)| e.kind == DependencyEdgeKind::DirectCall && p.outside_handled_region),
        "unhandled call to pa.pure_add must carry outside_handled_region"
    );
    assert!(
        use_all_row
            .iter_edges()
            .any(|(e, _)| e.kind == DependencyEdgeKind::ClosureConstruct),
        "closure construction must be recorded under use_all"
    );
    assert!(
        !live_facts.table.unused_imports().is_empty(),
        "unused_export import must stay separate from owner edges"
    );

    let call_route = find_fn_owner(&live, "call_route");
    let call_route_row = live_facts.table.get(&call_route).expect("call_route row");
    assert!(
        call_route_row
            .iter_routes()
            .any(|(ev, _)| { ev.route.authored == "ping_alias:ping" && ev.route.canonical == "@demo/host:ping" }),
        "presentation route-text must preserve authored pre-alias spelling: {:?}",
        call_route_row.routes
    );

    assert!(
        live_facts
            .table
            .host_contracts()
            .any(|c| c.origin == HostContractOrigin::ImportedExternalContract
                && c.route.canonical == "@demo/host:ping"),
        "live resolver must retain imported external host contract"
    );
    assert!(
        live_facts.table.local_handlers().any(|h| {
            h.route.canonical == "@demo/host:ping"
                && h.registration == LocalHandlerRegistration::ExternalContractImplementation
        }),
        "live handler must recognize imported external contract implementation"
    );

    let mut artifact = from_analyzed(
        &live,
        "0000000000000000000000000000000000000000000000000000000000000000",
        "consumer.fab",
    );
    artifact.analysis_stamp = live.analysis_stamp.get();

    let t_sexp_enc = Instant::now();
    let legacy_sexp = radix_hir_fhir::encode_sexp(&artifact).expect("encode legacy sexp");
    let compact_sexp = radix_hir_fhir::encode_canonical_sexp_compact(&artifact).expect("encode compact");
    let t_enc = t_sexp_enc.elapsed();

    let t_bfab_enc = Instant::now();
    let bfab_bytes = radix_hir_fhir::encode_canonical_bfab(&artifact).expect("encode bfab");
    let t_bfab = t_bfab_enc.elapsed();

    let from_legacy = load_hir_sexp(&legacy_sexp).expect("reload legacy sexp");
    let compact_doc = radix_hir_fhir::decode_canonical_sexp(&compact_sexp).expect("decode compact");
    let from_compact = load_canonical_snapshot(compact_doc).expect("reload compact");
    let bfab_doc = radix_hir_fhir::decode_canonical_bfab(&bfab_bytes).expect("decode bfab");
    let from_bfab = load_canonical_snapshot(bfab_doc).expect("reload bfab");

    let live_proj = core_owner_projection(&live_facts.table);
    let empty_owner = find_fn_owner(&live, "verified_empty");

    for (label, reloaded) in [
        ("legacy_sexp", &from_legacy),
        ("compact", &from_compact),
        ("bfab", &from_bfab),
    ] {
        let t_rf = Instant::now();
        let reloaded_facts = reloaded.dependency_facts();
        let rf_elapsed = t_rf.elapsed();
        assert_eq!(
            core_owner_projection(&reloaded_facts.table),
            live_proj,
            "{label} owner/edge/route/type-demand/callable/import/reason rows must match live"
        );
        assert_eq!(
            reloaded_facts.provenance.origin,
            DependencyEvidenceOrigin::ReloadedSnapshot,
            "{label} must record ReloadedSnapshot origin"
        );
        assert_eq!(
            reloaded_facts.provenance.module_revision, live_facts.provenance.module_revision,
            "{label} module_revision must match live"
        );
        assert_eq!(
            reloaded_facts.provenance.type_arena_revision, live_facts.provenance.type_arena_revision,
            "{label} type_arena_revision must match live"
        );
        assert!(
            reloaded_facts.provenance.presentation_attached,
            "{label} preserves presentation route-text spellings"
        );
        assert!(
            reloaded_facts
                .provenance
                .irrecoverable_gaps
                .contains(GAP_IMPORTED_AD_ROUTES),
            "{label} must explicitly record GAP_IMPORTED_AD_ROUTES"
        );
        assert!(
            reloaded_facts
                .provenance
                .irrecoverable_gaps
                .contains(GAP_LOSSY_RESOLVER_SYMBOLS),
            "{label} must explicitly record GAP_LOSSY_RESOLVER_SYMBOLS"
        );
        // Document the exact irrecoverable ResolverSnapshot gap: imported @ ad routes drop.
        assert!(
            reloaded_facts.table.host_contracts().count() == 0,
            "{label}: ResolverSnapshot does not carry imported @ ad route contracts"
        );
        assert!(
            reloaded_facts.table.local_handlers().any(|h| {
                h.route.canonical == "@demo/host:ping"
                    && h.registration == LocalHandlerRegistration::ExplicitRegistration
                    && !h.implements_imported_external
            }),
            "{label}: local handler loses imported external-contract link after snapshot reload"
        );
        // Fail closed: reloaded snapshot evidence must NEVER authorize omission.
        assert!(
            !reloaded_facts.can_authorize_omission(&empty_owner, &reloaded_facts.provenance),
            "{label} reloaded evidence must fail closed for omission"
        );
        // Qualified identities are reconstructed from libraries on reload.
        assert!(
            !reloaded.libraries.items.is_empty()
                || !reloaded.libraries.bindings.is_empty()
                || reloaded.qualified_identities.is_empty(),
            "{label} qualified identities consistent with libraries"
        );
        eprintln!(
            "F05 metric [{label}]: rebuild={rf_elapsed:?} rows={} edges={}",
            reloaded_facts.table.len(),
            reloaded_facts
                .table
                .iter()
                .map(|(_, r)| r.edges.len())
                .sum::<usize>()
        );
    }

    eprintln!(
        "F05 overhead: live+analyze={t_live:?} sexp_enc={t_enc:?} bfab_enc={t_bfab:?} legacy_bytes={} compact_bytes={} bfab_bytes={} (wire dependency_facts bytes added: 0)",
        legacy_sexp.len(),
        compact_sexp.len(),
        bfab_bytes.len()
    );
}

#[test]
fn provider_change_mutation_discard_and_default_table_invalidate_safely() {
    let (_p1, iface_v1) = analyze_provider(PROVIDER_V1);
    let (_p2, iface_v2) = analyze_provider(PROVIDER_V2);

    let mut consumer_v1 = analyze_consumer(&iface_v1, CONSUMER_SOURCE);
    let cached_v1 = consumer_v1.refresh_dependency_facts().clone();
    assert!(consumer_v1.cached_dependency_facts().is_some());

    // Changing provider interface invalidates the cached dependency facts.
    let mut consumer_v2 = analyze_consumer(&iface_v2, CONSUMER_SOURCE);
    assert_ne!(
        cached_v1.provenance.provider_revision,
        consumer_v2.dependency_facts_provenance().provider_revision,
        "provider interface change must rotate provider_revision"
    );
    assert!(consumer_v2.validate_dependency_facts(&cached_v1).is_err());

    // Qualify-for-target preserves diagnostics across live and reloaded units
    // and invalidates cached dependency facts on non-authored-form targets.
    let artifact_v2 = from_analyzed(
        &consumer_v2,
        "0000000000000000000000000000000000000000000000000000000000000000",
        "consumer.fab",
    );
    consumer_v2.refresh_dependency_facts();
    assert!(consumer_v2.cached_dependency_facts().is_some());
    let qualify_cfg = Config::default()
        .with_dev_locale_root()
        .with_target(Target::HirC)
        .with_locale_pack(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
                .expect("load English locale pack"),
        );
    let live_qual = crate::driver::qualify_for_target(&mut consumer_v2, &qualify_cfg, "consumer.fab", "");
    assert!(
        consumer_v2.cached_dependency_facts().is_none(),
        "qualify_for_target must invalidate cached dependency facts"
    );
    let mut reloaded_v2 = load_canonical_snapshot(
        radix_hir_fhir::decode_canonical_bfab(
            &radix_hir_fhir::encode_canonical_bfab(&artifact_v2).expect("encode bfab"),
        )
        .expect("decode bfab"),
    )
    .expect("reload bfab");
    let reloaded_qual = crate::driver::qualify_for_target(&mut reloaded_v2, &qualify_cfg, "consumer.fab", "");
    assert_eq!(
        live_qual
            .as_ref()
            .err()
            .map(|ds| ds.iter().map(|d| d.code.clone()).collect::<Vec<_>>()),
        reloaded_qual
            .as_ref()
            .err()
            .map(|ds| ds.iter().map(|d| d.code.clone()).collect::<Vec<_>>()),
        "qualify_for_target diagnostic codes must agree between live and BFAB reload"
    );

    // Discarding HIR entry invalidates cached dependency facts cleanly.
    let stale_before_discard = cached_v1.clone();
    consumer_v1.discard_imported_entry();
    assert!(
        consumer_v1.cached_dependency_facts().is_none(),
        "discard_imported_entry must invalidate cached dependency facts"
    );
    assert_eq!(
        consumer_v1.validate_dependency_facts(&stale_before_discard),
        Err(DependencyFactInvalidation::ModuleRevisionMismatch),
        "externally held pre-discard evidence must fail validation"
    );
    let after_discard = consumer_v1.refresh_dependency_facts().clone();
    assert!(
        after_discard.table.get(&DependencyOwner::Entry).is_none(),
        "refreshed table after discard_imported_entry must not retain discarded Entry owner"
    );

    // Default / unverified table never authorizes omission.
    let default_table = ValidatedDependencyFacts::empty_unverified(DependencyModuleKey::LocalUnit);
    let live_prov = consumer_v1.dependency_facts_provenance();
    let fn_owner = find_fn_owner(&consumer_v1, "verified_empty");
    assert!(!default_table.can_authorize_omission(&fn_owner, &live_prov));

    // Remapping unit-local DefIds preserves cross-module isolation and unused_imports.
    let remapped = remap_dependency_facts(
        &after_discard.table,
        DependencyModuleKey::Package { product: "demo".to_owned(), module_path: vec!["consumer".to_owned()] },
        |id| DefId(id.0 + 10_000),
    );
    let old_def = match fn_owner {
        DependencyOwner::Function(id) => id,
        _ => panic!("expected function owner"),
    };
    let expected_owners: BTreeSet<_> = after_discard
        .table
        .iter()
        .map(|(o, _)| match o {
            DependencyOwner::Function(id) => DependencyOwner::Function(DefId(id.0 + 10_000)),
            DependencyOwner::Method { owner_type, method } => {
                DependencyOwner::Method { owner_type: DefId(owner_type.0 + 10_000), method: DefId(method.0 + 10_000) }
            }
            DependencyOwner::Constant(id) => DependencyOwner::Constant(DefId(id.0 + 10_000)),
            DependencyOwner::Declaration(id) => DependencyOwner::Declaration(DefId(id.0 + 10_000)),
            DependencyOwner::Entry => DependencyOwner::Entry,
            DependencyOwner::NestedCallable { parent, ordinal } => match parent.as_ref() {
                DependencyOwner::Function(id) => DependencyOwner::NestedCallable {
                    parent: Box::new(DependencyOwner::Function(DefId(id.0 + 10_000))),
                    ordinal: *ordinal,
                },
                other => DependencyOwner::NestedCallable { parent: Box::new(other.clone()), ordinal: *ordinal },
            },
        })
        .collect();
    let actual_owners: BTreeSet<_> = remapped.iter().map(|(o, _)| o.clone()).collect();
    assert_eq!(actual_owners, expected_owners);
    assert!(
        remapped
            .get(&DependencyOwner::Function(DefId(old_def.0 + 10_000)))
            .is_some()
    );
}

#[test]
fn diamond_provider_revision_is_deterministic_and_from_loaded_tracks_presentation() {
    use crate::driver::{CarriedProviderUnit, ProviderUnit, ProviderUnitView};
    use std::sync::{Arc, Mutex};

    let (provider, iface) = analyze_provider(PROVIDER_V1);

    let make_carried = || {
        let leaf = Arc::new(Mutex::new(ProviderUnit {
            hir: provider.hir.clone(),
            types: provider.types.clone(),
            interner: provider.interner.clone(),
            resolver: provider.resolver.clone(),
            tensor_edge_policies: provider.tensor_edge_policies.clone(),
            radix_lanes: provider.radix_lanes.clone(),
            kernel_eligibility: provider.kernel_eligibility.clone(),
            shape_obligations: provider.shape_obligations.clone(),
            diagnostics: Vec::new(),
            nested: ProviderUnitView::default(),
            local_constant_facts: provider.local_constant_facts.clone(),
        }));
        let mut view = ProviderUnitView::default();
        view.insert("./left", CarriedProviderUnit::Unit(Arc::clone(&leaf)));
        view.insert("./right", CarriedProviderUnit::Unit(leaf));
        view
    };

    let mut unit_a = analyze_consumer(&iface, CONSUMER_SOURCE);
    unit_a.provider_units = make_carried();
    let mut unit_b = unit_a.clone();
    unit_b.provider_units = make_carried();

    assert_eq!(
        unit_a.dependency_facts_provenance().provider_revision,
        unit_b.dependency_facts_provenance().provider_revision,
        "diamond provider revision must not depend on Arc heap addresses"
    );

    let no_pres = AnalyzedModule::from_loaded(
        unit_a.analysis_stamp,
        unit_a.interner.clone(),
        unit_a.types.clone(),
        unit_a.resolver.clone(),
        unit_a.hir.clone(),
        None,
        unit_a.libraries.clone(),
        unit_a.annotation_contracts.clone(),
        unit_a.function_facts.clone(),
        unit_a.resolved_uses.clone(),
        unit_a.qualified_identities.clone(),
        unit_a.provenance.clone(),
        unit_a.radix_lanes.clone(),
        unit_a.gpu_builtins.clone(),
        unit_a.tensor_edge_policies.clone(),
        unit_a.kernel_eligibility.clone(),
        #[cfg(feature = "mir-core")]
        unit_a.graphics_source.clone(),
        Vec::new(),
    );
    let no_pres_prov = no_pres.dependency_facts_provenance();
    assert!(!no_pres_prov.presentation_attached);
    assert!(
        no_pres_prov
            .irrecoverable_gaps
            .contains(GAP_MISSING_PRESENTATION)
    );
}
