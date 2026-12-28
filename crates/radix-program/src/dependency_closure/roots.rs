//! Deterministic root collection for package dependency closure queries.

use std::collections::BTreeSet;

use radix_module::hir::DefId;
use radix_semantic::dependency_facts::{DependencyOwner, DependencyPhase};

use super::index::PackageClosureIndex;
use super::types::{ClosureOwnerKey, ClosureRoot, ClosureRootSelection};

/// Collect and deterministically sort all root seeds selected by `selection`.
pub(super) fn collect_roots(
    index: &PackageClosureIndex,
    selection: &ClosureRootSelection,
) -> Vec<(ClosureRoot, ClosureOwnerKey, DependencyPhase, String)> {
    let mut seeds = BTreeSet::new();

    if selection.use_program_entry
        && let Some(entry_mod) = &index.entry_module
    {
        let root = ClosureRoot::Entry(entry_mod.clone());
        let owner = ClosureOwnerKey::new(entry_mod.clone(), DependencyOwner::Entry);
        seeds.insert((
            root,
            owner,
            DependencyPhase::Runtime,
            "program entry".to_owned(),
        ));
    }

    if selection.include_all_tests {
        for (module_id, tests) in &index.tests {
            for test in tests {
                let root = ClosureRoot::Test {
                    module: module_id.clone(),
                    name: test.test_name.clone(),
                };
                let owner =
                    ClosureOwnerKey::new(module_id.clone(), DependencyOwner::Function(test.def_id));
                seeds.insert((
                    root,
                    owner,
                    DependencyPhase::Runtime,
                    format!("test `{}`", test.test_name),
                ));
            }
        }
    }

    for (module_id, tests) in &index.tests {
        for test in tests {
            let matched = selection
                .selected_tests
                .contains(&(module_id.clone(), test.test_name.clone()))
                || selection
                    .selected_tests
                    .contains(&(module_id.clone(), test.fn_name.clone()))
                || selection.selected_test_names.contains(&test.test_name)
                || selection.selected_test_names.contains(&test.fn_name);
            if matched {
                let root = ClosureRoot::Test {
                    module: module_id.clone(),
                    name: test.test_name.clone(),
                };
                let owner =
                    ClosureOwnerKey::new(module_id.clone(), DependencyOwner::Function(test.def_id));
                seeds.insert((
                    root,
                    owner,
                    DependencyPhase::Runtime,
                    format!("selected test `{}`", test.test_name),
                ));
            }
        }
    }

    if selection.include_public_exports {
        for ((module_id, name), owners) in &index.public_exports {
            for owner in owners {
                let phase = root_phase_for_owner(&owner.owner);
                let root = ClosureRoot::Export {
                    module: module_id.clone(),
                    name: name.clone(),
                };
                seeds.insert((
                    root,
                    owner.clone(),
                    phase,
                    format!("public export `{name}`"),
                ));
            }
        }
    }

    for (module_id, name) in &selection.explicit_exports {
        if let Some(owners) = index
            .public_exports
            .get(&(module_id.clone(), name.clone()))
            .or_else(|| index.defs_by_name.get(&(module_id.clone(), name.clone())))
        {
            for owner in owners {
                let phase = root_phase_for_owner(&owner.owner);
                let root = ClosureRoot::Export {
                    module: module_id.clone(),
                    name: name.clone(),
                };
                seeds.insert((root, owner.clone(), phase, format!("export `{name}`")));
            }
        }
    }

    if selection.include_local_route_handlers {
        for (route, owners) in &index.local_handlers_by_route {
            for owner in owners {
                let root = ClosureRoot::LocalRouteHandler {
                    module: owner.module.clone(),
                    route: route.clone(),
                };
                seeds.insert((
                    root,
                    owner.clone(),
                    DependencyPhase::Runtime,
                    format!("local route handler `{route}`"),
                ));
            }
        }
    }

    if selection.include_observable_initializers {
        for (module_id, constants) in &index.runtime_constants_by_module {
            for owner in constants {
                if let DependencyOwner::Constant(def_id) = owner.owner {
                    let root = ClosureRoot::ConstantInit {
                        module: module_id.clone(),
                        def_id,
                    };
                    seeds.insert((
                        root,
                        owner.clone(),
                        DependencyPhase::Runtime,
                        format!("constant initializer #{}", def_id.0),
                    ));
                }
            }
        }
    }

    if selection.include_implicit_callbacks {
        for (owner, role) in &index.implicit_callbacks {
            if let Some(def_id) = owner_primary_def(&owner.owner) {
                let root = ClosureRoot::ImplicitCallback {
                    module: owner.module.clone(),
                    def_id,
                    role: role.clone(),
                };
                seeds.insert((
                    root,
                    owner.clone(),
                    DependencyPhase::Runtime,
                    format!("implicit `{role}` callback"),
                ));
            }
        }
    }

    for explicit in &selection.explicit_roots {
        resolve_explicit_root(index, explicit, &mut seeds);
    }

    seeds.into_iter().collect()
}

fn resolve_explicit_root(
    index: &PackageClosureIndex,
    root: &ClosureRoot,
    seeds: &mut BTreeSet<(ClosureRoot, ClosureOwnerKey, DependencyPhase, String)>,
) {
    match root {
        ClosureRoot::Entry(module_id) => {
            let owner = ClosureOwnerKey::new(module_id.clone(), DependencyOwner::Entry);
            seeds.insert((
                root.clone(),
                owner,
                DependencyPhase::Runtime,
                "explicit entry".to_owned(),
            ));
        }
        ClosureRoot::Owner(owner) => {
            let phase = root_phase_for_owner(&owner.owner);
            seeds.insert((
                root.clone(),
                owner.clone(),
                phase,
                "explicit owner root".to_owned(),
            ));
        }
        ClosureRoot::Test { module, name } => {
            if let Some(tests) = index.tests.get(module) {
                for test in tests {
                    if test.test_name == *name || test.fn_name == *name {
                        let owner = ClosureOwnerKey::new(
                            module.clone(),
                            DependencyOwner::Function(test.def_id),
                        );
                        seeds.insert((
                            root.clone(),
                            owner,
                            DependencyPhase::Runtime,
                            format!("explicit test `{name}`"),
                        ));
                    }
                }
            }
        }
        ClosureRoot::TestDef { module, def_id } => {
            let owner = ClosureOwnerKey::new(module.clone(), DependencyOwner::Function(*def_id));
            seeds.insert((
                root.clone(),
                owner,
                DependencyPhase::Runtime,
                format!("explicit test def #{}", def_id.0),
            ));
        }
        ClosureRoot::Export { module, name } => {
            if let Some(owners) = index
                .public_exports
                .get(&(module.clone(), name.clone()))
                .or_else(|| index.defs_by_name.get(&(module.clone(), name.clone())))
            {
                for owner in owners {
                    let phase = root_phase_for_owner(&owner.owner);
                    seeds.insert((
                        root.clone(),
                        owner.clone(),
                        phase,
                        format!("explicit export `{name}`"),
                    ));
                }
            }
        }
        ClosureRoot::LocalRouteHandler { module, route } => {
            if let Some(owners) = index.local_handlers_by_route.get(route) {
                for owner in owners {
                    if owner.module == *module {
                        seeds.insert((
                            root.clone(),
                            owner.clone(),
                            DependencyPhase::Runtime,
                            format!("explicit route handler `{route}`"),
                        ));
                    }
                }
            }
        }
        ClosureRoot::ConstantInit { module, def_id } => {
            let owner = ClosureOwnerKey::new(module.clone(), DependencyOwner::Constant(*def_id));
            seeds.insert((
                root.clone(),
                owner,
                DependencyPhase::Runtime,
                format!("explicit constant initializer #{}", def_id.0),
            ));
        }
        ClosureRoot::ImplicitCallback {
            module,
            def_id,
            role,
        } => {
            let owner = index
                .def_owner
                .get(&(module.clone(), def_id.0))
                .cloned()
                .unwrap_or_else(|| {
                    ClosureOwnerKey::new(module.clone(), DependencyOwner::Function(*def_id))
                });
            seeds.insert((
                root.clone(),
                owner,
                DependencyPhase::Runtime,
                format!("explicit `{role}` callback"),
            ));
        }
    }
}

const fn root_phase_for_owner(owner: &DependencyOwner) -> DependencyPhase {
    match owner {
        DependencyOwner::Declaration(_) => DependencyPhase::CompileTime,
        DependencyOwner::Function(_)
        | DependencyOwner::Method { .. }
        | DependencyOwner::Constant(_)
        | DependencyOwner::Entry
        | DependencyOwner::NestedCallable { .. } => DependencyPhase::Runtime,
    }
}

fn owner_primary_def(owner: &DependencyOwner) -> Option<DefId> {
    match owner {
        DependencyOwner::Function(id)
        | DependencyOwner::Constant(id)
        | DependencyOwner::Declaration(id) => Some(*id),
        DependencyOwner::Method { method, .. } => Some(*method),
        DependencyOwner::NestedCallable { parent, .. } => owner_primary_def(parent),
        DependencyOwner::Entry => None,
    }
}
