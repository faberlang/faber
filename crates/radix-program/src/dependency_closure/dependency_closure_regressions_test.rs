//! Regression tests for review findings on package dependency closure (#3571).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use radix_module::driver::Config;
use radix_module::hir::{DefId, HirItemKind};
use radix_semantic::dependency_facts::{
    DependencyEdge, DependencyEdgeKind, DependencyFactTable, DependencyModuleKey, DependencyOwner,
    DependencyPhase, DependencyTarget, IncompleteEvidenceReason, LocalHandlerDeclaration,
    LocalHandlerRegistration, OwnerDependencyRow, RouteEvidence, RouteEvidenceKind, RouteIdentity,
    TypeDemandRole, TypeDependencyFact,
};

use super::*;
use crate::analyze::{AnalyzedProgram, ModuleId, analyze_package};
use crate::artifact_plan::PackageId;
use crate::test_support::{test_analysis_seams, test_temp_dir};

fn mod_id(product: &str, segments: &[&str]) -> ModuleId {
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

fn write_manifest(dir: &Path, name: &str, entry: &str) {
    fs::write(
        dir.join("faber.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"{entry}\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n"
        ),
    )
    .expect("write manifest");
}

fn find_fn_owner(package: &AnalyzedProgram, segments: &[&str], name: &str) -> ClosureOwnerKey {
    let (id, node) = package
        .nodes
        .iter()
        .find(|(id, _)| id.segments.iter().map(String::as_str).collect::<Vec<_>>() == segments)
        .expect("module present");
    for item in &node.analysis.hir.items {
        if let HirItemKind::Function(func) = &item.kind
            && node.analysis.interner.resolve(func.name) == name
        {
            return ClosureOwnerKey::new(id.clone(), DependencyOwner::Function(item.def_id));
        }
    }
    panic!("function `{name}` not found in {segments:?}");
}

fn find_decl_owner(package: &AnalyzedProgram, segments: &[&str], name: &str) -> ClosureOwnerKey {
    let (id, node) = package
        .nodes
        .iter()
        .find(|(id, _)| id.segments.iter().map(String::as_str).collect::<Vec<_>>() == segments)
        .expect("module present");
    for item in &node.analysis.hir.items {
        let found = match &item.kind {
            HirItemKind::Struct(s) => node.analysis.interner.resolve(s.name) == name,
            HirItemKind::Enum(e) => node.analysis.interner.resolve(e.name) == name,
            HirItemKind::Interface(i) => node.analysis.interner.resolve(i.name) == name,
            _ => false,
        };
        if found {
            return ClosureOwnerKey::new(id.clone(), DependencyOwner::Declaration(item.def_id));
        }
    }
    panic!("declaration `{name}` not found in {segments:?}");
}

fn find_method_owner(
    package: &AnalyzedProgram,
    segments: &[&str],
    struct_name: &str,
    method_name: &str,
) -> ClosureOwnerKey {
    let (id, node) = package
        .nodes
        .iter()
        .find(|(id, _)| id.segments.iter().map(String::as_str).collect::<Vec<_>>() == segments)
        .expect("module present");
    for item in &node.analysis.hir.items {
        if let HirItemKind::Struct(strukt) = &item.kind
            && node.analysis.interner.resolve(strukt.name) == struct_name
        {
            for method in &strukt.methods {
                if node.analysis.interner.resolve(method.func.name) == method_name {
                    return ClosureOwnerKey::new(
                        id.clone(),
                        DependencyOwner::Method {
                            owner_type: item.def_id,
                            method: method.def_id,
                        },
                    );
                }
            }
        }
    }
    panic!("method `{struct_name}.{method_name}` not found in {segments:?}");
}

#[test]
fn nested_closure_edges_retain_body_callees_and_routes() {
    let app = mod_id("clos", &[]);
    let key = pkg_key("clos", &[]);
    let mut table = DependencyFactTable::new(key.clone());

    let parent_owner = DependencyOwner::Function(DefId(7));
    let nested_owner = DependencyOwner::NestedCallable {
        parent: Box::new(parent_owner.clone()),
        ordinal: 0,
    };
    let callee_owner = DependencyOwner::Function(DefId(8));

    let mut parent_row = OwnerDependencyRow::complete_empty();
    parent_row.insert_edge(
        DependencyEdge {
            target: DependencyTarget {
                module: key.clone(),
                local_def: None,
                portable_key: Some("fn:7::closure:0".to_owned()),
                decl_kind: Some("nested_callable".to_owned()),
                member_name: None,
                namespace_binding: None,
            },
            kind: DependencyEdgeKind::ClosureConstruct,
            phase: DependencyPhase::Runtime,
        },
        false,
    );
    table.rows.insert(parent_owner.clone(), parent_row);

    let mut nested_row = OwnerDependencyRow::complete_empty();
    nested_row.insert_edge(
        DependencyEdge {
            target: DependencyTarget {
                module: key.clone(),
                local_def: Some(DefId(8)),
                portable_key: Some(format!("{}::inside", key.display_key())),
                decl_kind: Some("function".to_owned()),
                member_name: Some("inside".to_owned()),
                namespace_binding: None,
            },
            kind: DependencyEdgeKind::DirectCall,
            phase: DependencyPhase::Runtime,
        },
        false,
    );
    nested_row.insert_route(
        RouteEvidence {
            route: RouteIdentity::from_spellings("faber:fs/lege", "faber:fs/lege"),
            kind: RouteEvidenceKind::BuiltinOperation,
            operands: Vec::new(),
        },
        false,
    );
    table.rows.insert(nested_owner.clone(), nested_row);
    table
        .rows
        .insert(callee_owner.clone(), OwnerDependencyRow::complete_empty());

    let mut tables = BTreeMap::new();
    tables.insert(app.clone(), table);
    let mut roots = ClosureRootSelection::empty();
    roots
        .explicit_roots
        .push(ClosureRoot::Owner(ClosureOwnerKey::new(
            app.clone(),
            parent_owner,
        )));
    let closure = compute_dependency_closure_from_tables(None, &tables, &roots);

    assert!(closure.is_runtime_reachable(&ClosureOwnerKey::new(app.clone(), nested_owner)));
    assert!(closure.is_runtime_reachable(&ClosureOwnerKey::new(app, callee_owner)));
    assert!(closure.reachable_services.contains("fs"));
    assert!(!closure.has_uncertainty());
}

#[test]
fn local_enum_variant_ref_retains_enum_declaration_and_payload_types() {
    let dir = test_temp_dir("dep-closure-enum-variant");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).expect("mkdir src");
    write_manifest(dir.path(), "enums", "main.fab");

    fs::write(
        src.join("main.fab"),
        r#"
class Payload {
    let signed value
}

union Event {
    Ping,
    Data { Payload item }
}

fn make_ping() → Event {
    return Event.Ping
}

main {
    let Event e ← make_ping()
    match e {
        case Ping {
            assert true
        }
        case Data let item {
            assert true
        }
    }
}
"#,
    )
    .expect("write main.fab");

    let config = Config::default();
    let package =
        analyze_package(&config, &src.join("main.fab"), &test_analysis_seams()).expect("analyze");
    let closure = compute_package_dependency_closure(&package, &ClosureRootSelection::for_entry());

    let event_decl = find_decl_owner(&package, &[], "Event");
    let payload_decl = find_decl_owner(&package, &[], "Payload");
    assert!(
        closure.is_owner_reachable(&event_decl.module, &event_decl.owner),
        "Event declaration must be retained by VariantRef"
    );
    assert!(
        closure.is_owner_reachable(&payload_decl.module, &payload_decl.owner),
        "Payload type must be retained via Event declaration"
    );
}

#[test]
fn imported_struct_method_resolves_by_type_and_method_without_remote_def_collision() {
    let dir = test_temp_dir("dep-closure-imported-method");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).expect("mkdir src");
    write_manifest(dir.path(), "methods", "main.fab");

    fs::write(
        src.join("widget.fab"),
        r#"
@ public
class Widget {
    let signed n

    fn compute() → signed {
        return self.n + 1
    }
}

@ public
fn unrelated() → signed {
    return 999
}
"#,
    )
    .expect("write widget.fab");

    fs::write(
        src.join("main.fab"),
        r#"
import from "./widget" w

main {
    let w.Widget item ← w.Widget { n ← 1 }
    let signed out ← item.compute()
    assert out ≡ 2
}
"#,
    )
    .expect("write main.fab");

    let config = Config::default();
    let package =
        analyze_package(&config, &src.join("main.fab"), &test_analysis_seams()).expect("analyze");
    let closure = compute_package_dependency_closure(&package, &ClosureRootSelection::for_entry());

    let compute_method = find_method_owner(&package, &["widget"], "Widget", "compute");
    let unrelated = find_fn_owner(&package, &["widget"], "unrelated");
    assert!(
        closure.is_runtime_reachable(&compute_method),
        "expected remote Widget.compute method to be runtime reachable"
    );
    assert!(
        !closure.is_runtime_reachable(&unrelated),
        "unrelated remote function must NOT be pulled by imported method call"
    );
}

#[test]
fn scoped_external_destination_retains_matching_in_package_answer_handler() {
    let app = mod_id("routes", &[]);
    let key = pkg_key("routes", &[]);
    let mut table = DependencyFactTable::new(key.clone());

    let caller = DependencyOwner::Function(DefId(1));
    let handler = DependencyOwner::Function(DefId(2));
    let other_handler = DependencyOwner::Function(DefId(3));

    let mut caller_row = OwnerDependencyRow::complete_empty();
    caller_row.insert_route(
        RouteEvidence {
            route: RouteIdentity::from_spellings("@acme/svc:ping", "@acme/svc:ping"),
            kind: RouteEvidenceKind::ScopedExternalDestination,
            operands: Vec::new(),
        },
        false,
    );
    table.rows.insert(caller.clone(), caller_row);
    table
        .rows
        .insert(handler.clone(), OwnerDependencyRow::complete_empty());
    table
        .rows
        .insert(other_handler.clone(), OwnerDependencyRow::complete_empty());

    table.local_handlers.insert(LocalHandlerDeclaration {
        owner: handler.clone(),
        def_id: DefId(2),
        route: RouteIdentity::from_spellings("@acme/svc:ping", "@acme/svc:ping"),
        registration: LocalHandlerRegistration::ExplicitRegistration,
        head_form: true,
        is_async: false,
        is_generator: false,
        overrides_local_external: false,
        implements_imported_external: false,
    });
    table.local_handlers.insert(LocalHandlerDeclaration {
        owner: other_handler.clone(),
        def_id: DefId(3),
        route: RouteIdentity::from_spellings("@acme/svc:other", "@acme/svc:other"),
        registration: LocalHandlerRegistration::ExplicitRegistration,
        head_form: true,
        is_async: false,
        is_generator: false,
        overrides_local_external: false,
        implements_imported_external: false,
    });

    let mut tables = BTreeMap::new();
    tables.insert(app.clone(), table);
    let mut roots = ClosureRootSelection::empty();
    roots.include_local_route_handlers = false;
    roots
        .explicit_roots
        .push(ClosureRoot::Owner(ClosureOwnerKey::new(
            app.clone(),
            caller,
        )));

    let closure = compute_dependency_closure_from_tables(None, &tables, &roots);
    assert!(
        closure
            .retained_local_handlers
            .contains(&ClosureOwnerKey::new(app.clone(), handler))
    );
    assert!(
        !closure
            .retained_local_handlers
            .contains(&ClosureOwnerKey::new(app, other_handler))
    );
}

#[test]
fn multi_module_interface_dispatch_retains_local_and_sibling_implementors() {
    let dir = test_temp_dir("dep-closure-multi-iface");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).expect("mkdir src");
    write_manifest(dir.path(), "ifaces", "main.fab");

    fs::write(
        src.join("iface.fab"),
        r#"
@ public
interface Greeter {
    fn greet() → signed
}
"#,
    )
    .expect("write iface.fab");

    fs::write(
        src.join("impl_a.fab"),
        r#"
import from "./iface" let { Greeter }

@ public
class Alpha implements Greeter {
    fn greet() → signed {
        return 1
    }
}

@ public
fn call_greeter(Greeter g) → signed {
    return g.greet()
}
"#,
    )
    .expect("write impl_a.fab");

    fs::write(
        src.join("impl_b.fab"),
        r#"
import from "./iface" let { Greeter }

@ public
class Beta implements Greeter {
    fn greet() → signed {
        return 2
    }
}
"#,
    )
    .expect("write impl_b.fab");

    fs::write(
        src.join("main.fab"),
        r#"
import from "./impl_a" a
import from "./impl_b" b

main {
    let a.Alpha alpha ← a.Alpha {}
    let b.Beta _beta ← b.Beta {}
    assert a.call_greeter(alpha) ≡ 1
}
"#,
    )
    .expect("write main.fab");

    let config = Config::default();
    let package =
        analyze_package(&config, &src.join("main.fab"), &test_analysis_seams()).expect("analyze");
    let closure = compute_package_dependency_closure(&package, &ClosureRootSelection::for_entry());

    let alpha_greet = find_method_owner(&package, &["impl_a"], "Alpha", "greet");
    let beta_greet = find_method_owner(&package, &["impl_b"], "Beta", "greet");
    assert!(
        closure.is_runtime_reachable(&alpha_greet),
        "local implementor Alpha.greet must be retained"
    );
    assert!(
        closure.is_runtime_reachable(&beta_greet),
        "sibling-module implementor Beta.greet must be retained"
    );
}

#[test]
fn compile_time_to_runtime_promotion_and_compile_time_metadata_uncertainty() {
    let app = mod_id("promo", &[]);
    let key = pkg_key("promo", &[]);
    let mut table = DependencyFactTable::new(key.clone());

    let fn_owner = DependencyOwner::Function(DefId(1));
    let decl_a = DependencyOwner::Declaration(DefId(2));
    let helper = DependencyOwner::Function(DefId(3));

    let mut fn_row = OwnerDependencyRow::complete_empty();
    fn_row.insert_type_demand(TypeDependencyFact {
        target: DependencyTarget {
            module: key.clone(),
            local_def: Some(DefId(2)),
            portable_key: Some(format!("{}::A", key.display_key())),
            decl_kind: Some("struct".to_owned()),
            member_name: Some("A".to_owned()),
            namespace_binding: None,
        },
        role: TypeDemandRole::TypeSignature,
        phase: DependencyPhase::CompileTime,
    });
    fn_row.insert_type_demand(TypeDependencyFact {
        target: DependencyTarget {
            module: key.clone(),
            local_def: Some(DefId(2)),
            portable_key: Some(format!("{}::A", key.display_key())),
            decl_kind: Some("struct".to_owned()),
            member_name: Some("A".to_owned()),
            namespace_binding: None,
        },
        role: TypeDemandRole::RuntimeLayout,
        phase: DependencyPhase::Runtime,
    });
    table.rows.insert(fn_owner.clone(), fn_row);

    let mut decl_row = OwnerDependencyRow::complete_empty();
    decl_row.insert_edge(
        DependencyEdge {
            target: DependencyTarget {
                module: key.clone(),
                local_def: Some(DefId(3)),
                portable_key: Some(format!("{}::helper", key.display_key())),
                decl_kind: Some("function".to_owned()),
                member_name: Some("helper".to_owned()),
                namespace_binding: None,
            },
            kind: DependencyEdgeKind::DirectCall,
            phase: DependencyPhase::Runtime,
        },
        false,
    );
    decl_row.mark_incomplete(IncompleteEvidenceReason::MissingTypeMetadata);
    table.rows.insert(decl_a.clone(), decl_row);
    table
        .rows
        .insert(helper.clone(), OwnerDependencyRow::complete_empty());

    let mut tables = BTreeMap::new();
    tables.insert(app.clone(), table.clone());

    // 1. Promotion: CompileTime followed by Runtime on decl_a MUST expand decl_a's runtime edge.
    let mut roots_promo = ClosureRootSelection::empty();
    roots_promo
        .explicit_roots
        .push(ClosureRoot::Owner(ClosureOwnerKey::new(
            app.clone(),
            fn_owner,
        )));
    let promo = compute_dependency_closure_from_tables(None, &tables, &roots_promo);
    assert!(promo.is_compile_time_reachable(&ClosureOwnerKey::new(app.clone(), decl_a.clone())));
    assert!(promo.is_runtime_reachable(&ClosureOwnerKey::new(app.clone(), decl_a.clone())));
    assert!(promo.is_runtime_reachable(&ClosureOwnerKey::new(app.clone(), helper)));

    // 2. CompileTime-only owner with MissingTypeMetadata MUST still report uncertainty.
    let mut ct_only_roots = ClosureRootSelection::empty();
    ct_only_roots
        .explicit_roots
        .push(ClosureRoot::Owner(ClosureOwnerKey::new(app, decl_a)));
    let ct_only = compute_dependency_closure_from_tables(None, &tables, &ct_only_roots);
    assert!(
        ct_only
            .uncertainties
            .iter()
            .any(|u| { u.reason_label == "IncompleteEvidenceReason::MissingTypeMetadata" })
    );
}

#[test]
fn unresolved_route_operand_with_sibling_known_route_still_sets_arbitrary_builtins() {
    let app = mod_id("routeunc", &[]);
    let key = pkg_key("routeunc", &[]);
    let mut table = DependencyFactTable::new(key);

    let owner = DependencyOwner::Function(DefId(1));
    let mut row = OwnerDependencyRow::complete_empty();
    row.insert_route(
        RouteEvidence {
            route: RouteIdentity::from_spellings("faber:fs/lege", "faber:fs/lege"),
            kind: RouteEvidenceKind::BuiltinOperation,
            operands: Vec::new(),
        },
        false,
    );
    row.insert_route(
        RouteEvidence {
            route: RouteIdentity::from_spellings("unknown:mystery", "unknown:mystery"),
            kind: RouteEvidenceKind::Unresolved {
                reason: "unresolved_operand".to_owned(),
            },
            operands: Vec::new(),
        },
        false,
    );
    row.mark_incomplete(IncompleteEvidenceReason::UnresolvedRouteOperand);
    table.rows.insert(owner.clone(), row);

    let mut tables = BTreeMap::new();
    tables.insert(app.clone(), table);
    let mut roots = ClosureRootSelection::empty();
    roots
        .explicit_roots
        .push(ClosureRoot::Owner(ClosureOwnerKey::new(app, owner)));
    let closure = compute_dependency_closure_from_tables(None, &tables, &roots);

    assert!(closure.reachable_services.contains("fs"));
    assert!(
        closure.retain_arbitrary_builtins,
        "an unresolved route without a leaf family must NOT be masked by a sibling known route"
    );
}
