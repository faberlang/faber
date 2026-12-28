//! Focused tests for read-only package dependency closure queries (#3571).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use radix_module::driver::Config;
use radix_module::hir::{DefId, HirItemKind};
use radix_semantic::dependency_facts::{
    DependencyEdge, DependencyEdgeKind, DependencyFactTable, DependencyModuleKey, DependencyOwner,
    DependencyPhase, DependencyTarget, IncompleteEvidenceReason, LocalHandlerDeclaration,
    LocalHandlerRegistration, OpenCallableKind, OpenCallableSet, OwnerDependencyRow, RouteEvidence,
    RouteEvidenceKind, RouteIdentity, RouteOperandEvidence, RouteOperandRole, RouteOperandValue,
    StaticHandlerOp, TypeDemandRole, TypeDependencyFact,
};

use super::*;
use crate::analyze::{AnalyzedProgram, ModuleId, analyze_package, analyze_package_for_tests};
use crate::artifact_plan::PackageId;
use crate::test_support::{test_analysis_seams, test_temp_dir};

fn module_id(product: &str, segments: &[&str]) -> ModuleId {
    ModuleId {
        package: PackageId {
            name: product.to_owned(),
            version: Some("1.0.0".to_owned()),
        },
        segments: segments.iter().map(|s| (*s).to_owned()).collect(),
    }
}

fn pkg_key(product: &str, segments: &[&str]) -> DependencyModuleKey {
    DependencyModuleKey::Package {
        product: product.to_owned(),
        module_path: segments.iter().map(|s| (*s).to_owned()).collect(),
    }
}

fn local_target(module: &DependencyModuleKey, def_id: u32, member: &str) -> DependencyTarget {
    DependencyTarget {
        module: module.clone(),
        local_def: Some(DefId(def_id)),
        portable_key: Some(format!("{}::{member}", module.display_key())),
        decl_kind: None,
        member_name: Some(member.to_owned()),
        namespace_binding: None,
    }
}

fn find_fn_owner(package: &AnalyzedProgram, segments: &[&str], name: &str) -> ClosureOwnerKey {
    let (mod_id, node) = package
        .nodes
        .iter()
        .find(|(id, _)| id.segments.iter().map(String::as_str).collect::<Vec<_>>() == segments)
        .expect("module present");
    for item in &node.analysis.hir.items {
        if let HirItemKind::Function(func) = &item.kind
            && node.analysis.interner.resolve(func.name) == name
        {
            return ClosureOwnerKey::new(mod_id.clone(), DependencyOwner::Function(item.def_id));
        }
    }
    panic!("function `{name}` not found in module {segments:?}");
}

fn find_const_owner(package: &AnalyzedProgram, segments: &[&str], name: &str) -> ClosureOwnerKey {
    let (mod_id, node) = package
        .nodes
        .iter()
        .find(|(id, _)| id.segments.iter().map(String::as_str).collect::<Vec<_>>() == segments)
        .expect("module present");
    for item in &node.analysis.hir.items {
        if let HirItemKind::Constant(konst) = &item.kind
            && node.analysis.interner.resolve(konst.name) == name
        {
            return ClosureOwnerKey::new(mod_id.clone(), DependencyOwner::Constant(item.def_id));
        }
    }
    panic!("constant `{name}` not found in module {segments:?}");
}

fn find_decl_owner(package: &AnalyzedProgram, segments: &[&str], name: &str) -> ClosureOwnerKey {
    let (mod_id, node) = package
        .nodes
        .iter()
        .find(|(id, _)| id.segments.iter().map(String::as_str).collect::<Vec<_>>() == segments)
        .expect("module present");
    for item in &node.analysis.hir.items {
        let item_name = match &item.kind {
            HirItemKind::Struct(s) => Some(node.analysis.interner.resolve(s.name)),
            HirItemKind::Enum(e) => Some(node.analysis.interner.resolve(e.name)),
            HirItemKind::Interface(i) => Some(node.analysis.interner.resolve(i.name)),
            HirItemKind::TypeAlias(a) => Some(node.analysis.interner.resolve(a.name)),
            HirItemKind::Schema(s) => Some(node.analysis.interner.resolve(s.name)),
            HirItemKind::Space(s) => Some(node.analysis.interner.resolve(s.name)),
            _ => None,
        };
        if item_name == Some(name) {
            return ClosureOwnerKey::new(mod_id.clone(), DependencyOwner::Declaration(item.def_id));
        }
    }
    panic!("declaration `{name}` not found in module {segments:?}");
}

fn write_manifest(dir: &Path, name: &str, entry: &str) {
    fs::write(
        dir.join("faber.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"{entry}\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n"
        ),
    )
    .expect("write manifest");
}

#[test]
fn multi_entry_shared_module_produces_distinct_closures_and_alias_reason_chain() {
    let dir = test_temp_dir("dep-closure-multi-entry");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).expect("mkdir src");
    write_manifest(dir.path(), "multi", "main.fab");

    // Shared module with arithmetic, console, and an unrelated `db` service.
    fs::write(
        src.join("shared.fab"),
        r#"
@ public
fn add(signed a, signed b) → signed {
    return a + b
}

@ public
fn announce(string msg) → void {
    print msg
}

@ public
fn open_db(string path) → signed {
    return call 'faber:db/open' (path) ↦ signed ⊥ 0
}
"#,
    )
    .expect("write shared.fab");

    // Transitive wrapper importing shared under alias `m`.
    fs::write(
        src.join("bridge.fab"),
        r#"
import from "./shared" m

@ public
fn bridged_add(signed a, signed b) → signed {
    return m.add(a, b)
}
"#,
    )
    .expect("write bridge.fab");

    // Two distinct entry functions inside the same analyzed package.
    fs::write(
        src.join("entry_arith.fab"),
        r#"
import from "./bridge" b

@ public
fn run_arith() → signed {
    return b.bridged_add(2, 3)
}
"#,
    )
    .expect("write entry_arith.fab");

    fs::write(
        src.join("entry_console.fab"),
        r#"
import from "./shared" s

@ public
fn run_console() → void {
    s.announce("hello")
}
"#,
    )
    .expect("write entry_console.fab");

    fs::write(
        src.join("main.fab"),
        r#"
import from "./entry_arith" a
import from "./entry_console" c

main {
    let signed x ← a.run_arith()
    print x
    c.run_console()
}
"#,
    )
    .expect("write main.fab");

    let config = Config::default();
    let package =
        analyze_package(&config, &src.join("main.fab"), &test_analysis_seams()).expect("analyze");

    let add_owner = find_fn_owner(&package, &["shared"], "add");
    let announce_owner = find_fn_owner(&package, &["shared"], "announce");
    let open_db_owner = find_fn_owner(&package, &["shared"], "open_db");
    let run_arith_owner = find_fn_owner(&package, &["entry_arith"], "run_arith");
    let run_console_owner = find_fn_owner(&package, &["entry_console"], "run_console");

    // Closure A rooted at `entry_arith::run_arith`.
    let mut roots_a = ClosureRootSelection::empty();
    roots_a
        .explicit_roots
        .push(ClosureRoot::Owner(run_arith_owner.clone()));
    let closure_a = compute_package_dependency_closure(&package, &roots_a);

    assert!(closure_a.is_runtime_reachable(&add_owner));
    assert!(!closure_a.is_runtime_reachable(&announce_owner));
    assert!(!closure_a.is_runtime_reachable(&open_db_owner));
    assert!(!closure_a.reachable_services.contains("db"));
    assert!(!closure_a.retain_arbitrary_builtins);

    // Check predecessor reason chain explains transitive import through alias `m`.
    let chain = closure_a
        .reason_chain_for(&ClosureNode::Owner(add_owner.clone()))
        .expect("reason chain for shared::add");
    assert!(
        chain.len() >= 3,
        "expected root -> bridged_add -> add chain, got {chain:?}"
    );
    let saw_alias_m = chain.iter().any(|step| match step {
        ReachabilityReason::Edge {
            translation:
                TranslationProvenance::AliasImport {
                    alias,
                    exported_name,
                    ..
                },
            ..
        } => alias == "m" && exported_name == "add",
        _ => false,
    });
    assert!(
        saw_alias_m,
        "expected alias `m` hop for `add` in chain: {chain:?}"
    );

    // Closure B rooted at `entry_console::run_console`.
    let mut roots_b = ClosureRootSelection::empty();
    roots_b
        .explicit_roots
        .push(ClosureRoot::Owner(run_console_owner));
    let closure_b = compute_package_dependency_closure(&package, &roots_b);

    assert!(closure_b.is_runtime_reachable(&announce_owner));
    assert!(!closure_b.is_runtime_reachable(&add_owner));
    assert!(!closure_b.is_runtime_reachable(&open_db_owner));
    assert!(!closure_b.reachable_services.contains("db"));
    assert_ne!(
        closure_a.runtime_owners, closure_b.runtime_owners,
        "two entries sharing a module must produce distinct reachable sets"
    );
}

#[test]
fn edge_cases_cross_module_recursion_selected_tests_export_and_const_init() {
    let dir = test_temp_dir("dep-closure-edge-matrix");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).expect("mkdir src");
    write_manifest(dir.path(), "edges", "main.fab");

    fs::write(
        src.join("parity.fab"),
        r#"
@ public
fn is_even(signed n) → bool {
    if n ≡ 0 { return true }
    return is_odd(n - 1)
}

@ public
fn is_odd(signed n) → bool {
    if n ≡ 0 { return false }
    return is_even(n - 1)
}

@ public
fn helper_a() → signed { return 10 }

@ public
fn helper_b() → signed { return 20 }

@ public
fn init_helper() → signed { return 99 }

const signed BASE_CONST = 99

const signed LAZY_CONST = BASE_CONST + 1

@ public
class SigOnly {
    let signed x
}

@ public
class RuntimeUsed {
    let signed y
}

@ public
fn exported_api(SigOnly unused_sig) → RuntimeUsed {
    return RuntimeUsed { y ← 1 }
}

fn dead_fn() → signed {
    return helper_b()
}
"#,
    )
    .expect("write parity.fab");

    fs::write(
        src.join("main.fab"),
        r#"
import from "./parity" p

main {
    let bool ok ← p.is_even(4)
    print ok
}

test "alpha" {
    let signed v ← p.helper_a()
    assert v ≡ 10
}

test "beta" {
    let signed v ← p.helper_b()
    assert v ≡ 20
}
"#,
    )
    .expect("write main.fab");

    let config = Config::default();
    let package =
        analyze_package_for_tests(&config, &src.join("main.fab"), None, &test_analysis_seams())
            .expect("analyze for tests");

    let is_even = find_fn_owner(&package, &["parity"], "is_even");
    let is_odd = find_fn_owner(&package, &["parity"], "is_odd");
    let helper_a = find_fn_owner(&package, &["parity"], "helper_a");
    let helper_b = find_fn_owner(&package, &["parity"], "helper_b");
    let init_helper = find_fn_owner(&package, &["parity"], "init_helper");
    let lazy_const = find_const_owner(&package, &["parity"], "LAZY_CONST");
    let sig_only = find_decl_owner(&package, &["parity"], "SigOnly");
    let runtime_used = find_decl_owner(&package, &["parity"], "RuntimeUsed");
    let dead_fn = find_fn_owner(&package, &["parity"], "dead_fn");

    // 1. Entry closure handles recursion cleanly and excludes dead code + unreferenced const init.
    let entry_closure =
        compute_package_dependency_closure(&package, &ClosureRootSelection::for_entry());
    assert!(entry_closure.is_runtime_reachable(&is_even));
    assert!(entry_closure.is_runtime_reachable(&is_odd));
    assert!(!entry_closure.is_runtime_reachable(&dead_fn));
    assert!(!entry_closure.is_runtime_reachable(&helper_a));
    assert!(!entry_closure.is_runtime_reachable(&helper_b));
    assert!(!entry_closure.is_runtime_reachable(&init_helper));

    // 2. Selected test closure reaches only `helper_a`, not `helper_b`.
    let test_closure = compute_package_dependency_closure(
        &package,
        &ClosureRootSelection::for_selected_tests(["alpha"]),
    );
    assert!(test_closure.is_runtime_reachable(&helper_a));
    assert!(!test_closure.is_runtime_reachable(&helper_b));
    assert!(!test_closure.is_runtime_reachable(&dead_fn));

    // 3. Compile-time `const` (`statica.is_some()`) is NOT treated as an observable runtime
    //    initializer root; it is retained only when referenced (or explicitly rooted).
    let mut init_roots = ClosureRootSelection::for_entry();
    init_roots.include_observable_initializers = true;
    let init_closure = compute_package_dependency_closure(&package, &init_roots);
    assert!(
        !init_closure.is_runtime_reachable(&lazy_const),
        "compile-time const with statica must not be seeded by include_observable_initializers"
    );
    let mut explicit_const = ClosureRootSelection::empty();
    explicit_const
        .explicit_roots
        .push(ClosureRoot::ConstantInit {
            module: lazy_const.module.clone(),
            def_id: match lazy_const.owner {
                DependencyOwner::Constant(id) => id,
                _ => panic!("expected constant owner"),
            },
        });
    let const_closure = compute_package_dependency_closure(&package, &explicit_const);
    assert!(const_closure.is_runtime_reachable(&lazy_const));
    assert!(!const_closure.is_runtime_reachable(&dead_fn));

    // 4. Externally visible export distinguishes compile-time-only signature type from runtime type.
    let mut export_roots = ClosureRootSelection::empty();
    let parity_mod = is_even.module.clone();
    export_roots
        .explicit_exports
        .insert((parity_mod, "exported_api".to_owned()));
    let export_closure = compute_package_dependency_closure(&package, &export_roots);
    assert!(
        export_closure.is_compile_time_reachable(&sig_only),
        "signature type `SigOnly` must be compile-time reachable"
    );
    assert!(
        export_closure.is_compile_time_only(&sig_only),
        "unused parameter type `SigOnly` should stay compile-time-only"
    );
    assert!(
        export_closure.is_runtime_reachable(&runtime_used),
        "constructed return type `RuntimeUsed` must be runtime reachable"
    );
    assert!(!export_closure.is_runtime_reachable(&dead_fn));
}

#[test]
fn cross_module_recursion_converges_and_permutation_invariant() {
    let mod_a = module_id("rec", &["a"]);
    let mod_b = module_id("rec", &["b"]);
    let key_a = pkg_key("rec", &["a"]);
    let key_b = pkg_key("rec", &["b"]);

    let mut table_a = DependencyFactTable::new(key_a.clone());
    let mut row_even = OwnerDependencyRow::complete_empty();
    row_even.insert_edge(
        DependencyEdge {
            target: local_target(&key_b, 2, "is_odd"),
            kind: DependencyEdgeKind::DirectCall,
            phase: DependencyPhase::Runtime,
        },
        false,
    );
    table_a
        .rows
        .insert(DependencyOwner::Function(DefId(1)), row_even);

    let mut table_b = DependencyFactTable::new(key_b.clone());
    let mut row_odd = OwnerDependencyRow::complete_empty();
    row_odd.insert_edge(
        DependencyEdge {
            target: local_target(&key_a, 1, "is_even"),
            kind: DependencyEdgeKind::DirectCall,
            phase: DependencyPhase::Runtime,
        },
        false,
    );
    table_b
        .rows
        .insert(DependencyOwner::Function(DefId(2)), row_odd);

    let mut tables_forward = BTreeMap::new();
    tables_forward.insert(mod_a.clone(), table_a.clone());
    tables_forward.insert(mod_b.clone(), table_b.clone());

    let mut tables_reversed = BTreeMap::new();
    tables_reversed.insert(mod_b.clone(), table_b);
    tables_reversed.insert(mod_a.clone(), table_a);

    let mut roots = ClosureRootSelection::empty();
    roots
        .explicit_roots
        .push(ClosureRoot::Owner(ClosureOwnerKey::new(
            mod_a.clone(),
            DependencyOwner::Function(DefId(1)),
        )));

    let c1 = compute_dependency_closure_from_tables(None, &tables_forward, &roots);
    let c2 = compute_dependency_closure_from_tables(None, &tables_reversed, &roots);

    assert_eq!(
        c1, c2,
        "closure must be invariant under module insertion permutation"
    );
    assert!(c1.is_runtime_reachable(&ClosureOwnerKey::new(
        mod_a,
        DependencyOwner::Function(DefId(1))
    )));
    assert!(c1.is_runtime_reachable(&ClosureOwnerKey::new(
        mod_b,
        DependencyOwner::Function(DefId(2))
    )));
    assert!(!c1.has_uncertainty());
}

#[test]
fn fail_closed_uncertainty_matrix_covers_incomplete_calls_routes_missing_owner_and_module() {
    let mod_app = module_id("unc", &["app"]);
    let mod_missing = pkg_key("ext", &["ghost"]);
    let key_app = pkg_key("unc", &["app"]);

    let mut table = DependencyFactTable::new(key_app.clone());

    // Handler for static lookup.
    let handler_owner = DependencyOwner::Function(DefId(10));
    table
        .rows
        .insert(handler_owner.clone(), OwnerDependencyRow::complete_empty());
    table.local_handlers.insert(LocalHandlerDeclaration {
        owner: handler_owner.clone(),
        def_id: DefId(10),
        route: RouteIdentity::from_spellings("app:ping", "app:ping"),
        registration: LocalHandlerRegistration::ExplicitRegistration,
        head_form: true,
        is_async: false,
        is_generator: false,
        overrides_local_external: false,
        implements_imported_external: false,
    });

    // Candidate target for OpenCallableSet::DynamicFunctionValue.
    let cb_owner = DependencyOwner::Function(DefId(20));
    table
        .rows
        .insert(cb_owner.clone(), OwnerDependencyRow::complete_empty());

    // Unrelated function (must NOT be retained by route-operand uncertainty alone).
    let other_fn = DependencyOwner::Function(DefId(30));
    table
        .rows
        .insert(other_fn.clone(), OwnerDependencyRow::complete_empty());

    // 1. UnresolvedRouteOperand on `faber:fs/lege` retains `"fs"` without arbitrary builtins.
    let mut route_op_row = OwnerDependencyRow::complete_empty();
    route_op_row.insert_route(
        RouteEvidence {
            route: RouteIdentity::from_spellings("faber:fs/lege", "faber:fs/lege"),
            kind: RouteEvidenceKind::BuiltinOperation,
            operands: Vec::new(),
        },
        false,
    );
    route_op_row.mark_incomplete(IncompleteEvidenceReason::UnresolvedRouteOperand);
    table
        .rows
        .insert(DependencyOwner::Function(DefId(1)), route_op_row);

    // 2. DynamicRoute sets retain_arbitrary_builtins AND retains all local handlers.
    let mut dyn_route_row = OwnerDependencyRow::complete_empty();
    dyn_route_row.mark_incomplete(IncompleteEvidenceReason::DynamicRoute);
    table
        .rows
        .insert(DependencyOwner::Function(DefId(2)), dyn_route_row);

    // 3. StaticHandlerLookup (literal) retains only matched handler without arbitrary builtins.
    let mut static_lookup_row = OwnerDependencyRow::complete_empty();
    static_lookup_row.insert_route(
        RouteEvidence {
            route: RouteIdentity::from_spellings(
                "runtime:invoke_static_route",
                "runtime:invoke_static_route",
            ),
            kind: RouteEvidenceKind::StaticHandlerLookup {
                op: StaticHandlerOp::Invoke,
                dynamic_target: false,
            },
            operands: vec![RouteOperandEvidence {
                index: 0,
                role: RouteOperandRole::LocalHandlerTarget,
                value: RouteOperandValue::LiteralString("app:ping".to_owned()),
            }],
        },
        false,
    );
    table
        .rows
        .insert(DependencyOwner::Function(DefId(3)), static_lookup_row);

    // 4. OpenCallableSet::DynamicFunctionValue + IndirectCall retains candidates & fails closed.
    let mut indirect_row = OwnerDependencyRow::complete_empty();
    indirect_row.open_callables.insert(OpenCallableSet {
        kind: OpenCallableKind::DynamicFunctionValue {
            binding: Some(DefId(99)),
        },
        reason: "callback parameter".to_owned(),
        candidates: vec![local_target(&key_app, 20, "cb")],
        inside_handled_region: false,
    });
    indirect_row.mark_incomplete(IncompleteEvidenceReason::IndirectCall);
    table
        .rows
        .insert(DependencyOwner::Function(DefId(4)), indirect_row);

    // 5. Missing owner row: Fn(5) calls Fn(999) which has no row in `table`.
    let mut missing_owner_caller = OwnerDependencyRow::complete_empty();
    missing_owner_caller.insert_edge(
        DependencyEdge {
            target: local_target(&key_app, 999, "absent_row"),
            kind: DependencyEdgeKind::DirectCall,
            phase: DependencyPhase::Runtime,
        },
        false,
    );
    table
        .rows
        .insert(DependencyOwner::Function(DefId(5)), missing_owner_caller);

    // 6. Missing module table: Fn(6) calls `ext::ghost::boom`.
    let mut missing_mod_caller = OwnerDependencyRow::complete_empty();
    missing_mod_caller.insert_edge(
        DependencyEdge {
            target: local_target(&mod_missing, 1, "boom"),
            kind: DependencyEdgeKind::ImportedMemberUse,
            phase: DependencyPhase::Runtime,
        },
        false,
    );
    table
        .rows
        .insert(DependencyOwner::Function(DefId(6)), missing_mod_caller);

    let mut tables = BTreeMap::new();
    tables.insert(mod_app.clone(), table);

    let closure_for = |def: u32| {
        let mut r = ClosureRootSelection::empty();
        r.explicit_roots
            .push(ClosureRoot::Owner(ClosureOwnerKey::new(
                mod_app.clone(),
                DependencyOwner::Function(DefId(def)),
            )));
        compute_dependency_closure_from_tables(None, &tables, &r)
    };

    // Case 1: UnresolvedRouteOperand
    let c1 = closure_for(1);
    assert!(c1.reachable_services.contains("fs"));
    assert!(!c1.retain_arbitrary_builtins);
    assert!(!c1.retain_all_local_handlers);
    assert!(c1.has_uncertainty());

    // Case 2: DynamicRoute
    let c2 = closure_for(2);
    assert!(c2.retain_arbitrary_builtins);
    assert!(c2.retain_all_local_handlers);
    assert!(c2.retained_local_handlers.contains(&ClosureOwnerKey::new(
        mod_app.clone(),
        handler_owner.clone()
    )));

    // Case 3: Literal StaticHandlerLookup
    let c3 = closure_for(3);
    assert!(!c3.retain_arbitrary_builtins);
    assert!(!c3.retain_all_local_handlers);
    assert!(
        c3.retained_local_handlers
            .contains(&ClosureOwnerKey::new(mod_app.clone(), handler_owner))
    );
    assert!(!c3.is_runtime_reachable(&ClosureOwnerKey::new(mod_app.clone(), other_fn)));

    // Case 4: IndirectCall + OpenCallableSet
    let c4 = closure_for(4);
    assert!(c4.has_uncertainty());
    assert!(c4.is_runtime_reachable(&ClosureOwnerKey::new(mod_app.clone(), cb_owner)));
    assert!(
        c4.uncertainties.iter().any(|u| matches!(
            &u.affected,
            AffectedRetention::OpenCallableCandidates { .. }
        )),
        "expected OpenCallableCandidates uncertainty: {:?}",
        c4.uncertainties
    );
    assert!(
        c4.uncertainties
            .iter()
            .any(|u| matches!(&u.affected, AffectedRetention::RetainCallableSet { .. })),
        "expected RetainCallableSet uncertainty: {:?}",
        c4.uncertainties
    );

    // Case 5: Missing owner row fails closed
    let c5 = closure_for(5);
    assert!(
        c5.uncertainties
            .iter()
            .any(|u| matches!(&u.affected, AffectedRetention::MissingOwnerRow { .. }))
    );

    // Case 6: Missing module table fails closed
    let c6 = closure_for(6);
    assert!(c6.missing_modules.contains(&mod_missing));
    assert!(
        c6.uncertainties
            .iter()
            .any(|u| matches!(&u.affected, AffectedRetention::MissingModuleEvidence { .. }))
    );

    // Compile-time-only TypeDemand must not pull runtime edges of the declaration.
    let ct_mod = module_id("ct", &["m"]);
    let ct_key = pkg_key("ct", &["m"]);
    let mut ct_table = DependencyFactTable::new(ct_key.clone());
    let mut fn_row = OwnerDependencyRow::complete_empty();
    fn_row.insert_type_demand(TypeDependencyFact {
        target: local_target(&ct_key, 50, "TypeOnly"),
        role: TypeDemandRole::TypeSignature,
        phase: DependencyPhase::CompileTime,
    });
    ct_table
        .rows
        .insert(DependencyOwner::Function(DefId(40)), fn_row);
    let mut decl_row = OwnerDependencyRow::complete_empty();
    decl_row.insert_edge(
        DependencyEdge {
            target: local_target(&ct_key, 60, "runtime_helper"),
            kind: DependencyEdgeKind::DirectCall,
            phase: DependencyPhase::Runtime,
        },
        false,
    );
    ct_table
        .rows
        .insert(DependencyOwner::Declaration(DefId(50)), decl_row);
    ct_table.rows.insert(
        DependencyOwner::Function(DefId(60)),
        OwnerDependencyRow::complete_empty(),
    );
    let mut ct_tables = BTreeMap::new();
    ct_tables.insert(ct_mod.clone(), ct_table);
    let mut ct_roots = ClosureRootSelection::empty();
    ct_roots
        .explicit_roots
        .push(ClosureRoot::Owner(ClosureOwnerKey::new(
            ct_mod.clone(),
            DependencyOwner::Function(DefId(40)),
        )));
    let ct_closure = compute_dependency_closure_from_tables(None, &ct_tables, &ct_roots);
    let type_only_key =
        ClosureOwnerKey::new(ct_mod.clone(), DependencyOwner::Declaration(DefId(50)));
    let runtime_helper_key = ClosureOwnerKey::new(ct_mod, DependencyOwner::Function(DefId(60)));
    assert!(ct_closure.is_compile_time_only(&type_only_key));
    assert!(
        !ct_closure.is_runtime_reachable(&runtime_helper_key),
        "compile-time-only type demand must not pull runtime helper body"
    );
    let _all_owners: BTreeSet<_> = ct_closure.all_reachable_owners();
}
