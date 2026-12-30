//! Typed receiver-method, implicit sink, and imported callable indexing.
//!
//! Keeps F03's callable index and receiver resolution self-contained alongside
//! the F01 direct dependency collector without mutating `FunctionFactTable`,
//! `ResolvedUseIndex`, or `callable_discipline`.

use super::closures::{
    cyclic_open_outcome, interner_text, lookup_intrinsic_method, nested_owner_key, open_outcome,
    peel_receiver_type,
};
use super::table::{IntrinsicCallFact, OpenCallableKind, OpenCallableSet};
use super::types::{DependencyModuleKey, DependencyOwner, DependencyTarget};
use crate::qualified_identity::{QualifiedDeclKind, QualifiedIdentityTable};
use crate::radix_contract::SINKING_METHOD;
use crate::{Resolver, SymbolKind, Type, TypeId, TypeTable};
use radix_hir::{DefId, HirItemKind, HirModule, LibraryItemKind, LibraryRegistry};
use radix_lexer::{Interner, Symbol};
use std::collections::{BTreeMap, BTreeSet};

/// Borrowed inputs for resolving one method or implicit sink call site.
#[derive(Clone, Copy)]
pub(super) struct MethodLookupCtx<'a> {
    pub(super) types: &'a TypeTable,
    pub(super) resolver: &'a Resolver,
    pub(super) interner: &'a Interner,
    pub(super) type_arg_count: usize,
    pub(super) arg_count: usize,
    pub(super) in_handled_region: bool,
}

/// Outcome of resolving a receiver method call or implicit sink method.
pub(super) enum ResolvedMethodOutcome {
    Method {
        target: DependencyTarget,
        imported: bool,
    },
    ClosedCandidates(Vec<(DependencyTarget, bool)>),
    Intrinsic(IntrinsicCallFact),
    Open {
        set: OpenCallableSet,
        cyclic: bool,
    },
}

#[derive(Debug, Clone)]
struct ImportedMethodEntry {
    callback_def: DefId,
    module: DependencyModuleKey,
    owner_surface: String,
    canonical_method: String,
}

/// Deterministic callable index built once before walking owner bodies.
pub(super) struct CallableIndex {
    unit_module: DependencyModuleKey,
    sinking_method_sym: Option<Symbol>,
    local_functions: BTreeSet<u32>,
    local_struct_methods: BTreeMap<(u32, u32), DefId>,
    local_space_methods: BTreeMap<(u32, u32), DefId>,
    local_method_names: BTreeMap<u32, String>,
    imported_methods: BTreeMap<(u32, u32), ImportedMethodEntry>,
    imported_method_defs: BTreeSet<u32>,
    interface_implementors: BTreeMap<u32, BTreeSet<u32>>,
}

impl CallableIndex {
    pub(super) fn build(
        unit_module: DependencyModuleKey,
        hir: &HirModule,
        resolver: &Resolver,
        interner: &Interner,
    ) -> Self {
        let sinking_method_sym = interner
            .strings()
            .iter()
            .position(|s| s == SINKING_METHOD)
            .map(|idx| Symbol(crate::ordinal_u32(idx)));
        let mut index = Self {
            unit_module,
            sinking_method_sym,
            local_functions: BTreeSet::new(),
            local_struct_methods: BTreeMap::new(),
            local_space_methods: BTreeMap::new(),
            local_method_names: BTreeMap::new(),
            imported_methods: BTreeMap::new(),
            imported_method_defs: BTreeSet::new(),
            interface_implementors: BTreeMap::new(),
        };
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Function(_) => {
                    index.local_functions.insert(item.def_id.0);
                }
                HirItemKind::Struct(strukt) => {
                    for contract in &strukt.implements {
                        index
                            .interface_implementors
                            .entry(contract.contract.0)
                            .or_default()
                            .insert(item.def_id.0);
                    }
                    for method in &strukt.methods {
                        let name = interner_text(interner, method.func.name);
                        index
                            .local_struct_methods
                            .insert((item.def_id.0, method.func.name.0), method.def_id);
                        index.local_method_names.insert(method.def_id.0, name);
                    }
                }
                HirItemKind::Space(space) => {
                    for method in &space.methods {
                        let name = interner_text(interner, method.name);
                        index
                            .local_space_methods
                            .insert((item.def_id.0, method.name.0), method.def_id);
                        index.local_method_names.insert(method.def_id.0, name);
                    }
                }
                _ => {}
            }
        }
        let mut imported = resolver.imported_file_method_identities();
        imported.sort_by_key(|(cb, owner, ns, surf, m)| (owner.0, m.0, cb.0, ns.0, surf.0));
        for (callback_def, owner_def, namespace, owner_surface, canonical_method) in imported {
            index.imported_method_defs.insert(callback_def.0);
            let module = resolver.namespace_file_identity(namespace).map_or_else(
                || DependencyModuleKey::Specifier(interner_text(interner, namespace)),
                DependencyModuleKey::from_interface_identity,
            );
            index
                .imported_methods
                .entry((owner_def.0, canonical_method.0))
                .or_insert(ImportedMethodEntry {
                    callback_def,
                    module,
                    owner_surface: interner_text(interner, owner_surface),
                    canonical_method: interner_text(interner, canonical_method),
                });
        }
        index
    }

    pub(super) fn is_declared_callable(
        &self,
        def_id: DefId,
        resolver: &Resolver,
        libraries: &LibraryRegistry,
        qualified: &QualifiedIdentityTable,
    ) -> bool {
        self.local_functions.contains(&def_id.0)
            || self.local_method_names.contains_key(&def_id.0)
            || self.imported_method_defs.contains(&def_id.0)
            || libraries
                .items
                .get(&def_id)
                .is_some_and(|item| item.kind == LibraryItemKind::Function)
            || qualified
                .get(def_id)
                .is_some_and(|q| q.kind == QualifiedDeclKind::Function)
            || resolver
                .get_symbol(def_id)
                .is_some_and(|sym| sym.kind == SymbolKind::Function)
    }

    pub(super) fn nested_callable_target(&self, owner: &DependencyOwner) -> DependencyTarget {
        DependencyTarget {
            module: self.unit_module.clone(),
            local_def: None,
            portable_key: Some(nested_owner_key(owner)),
            decl_kind: Some("nested_callable".to_owned()),
            member_name: None,
            namespace_binding: None,
        }
    }

    pub(super) fn resolve_receiver_method(
        &self,
        receiver_ty: Option<TypeId>,
        method: Symbol,
        ctx: MethodLookupCtx<'_>,
    ) -> ResolvedMethodOutcome {
        let method_name = interner_text(ctx.interner, method);
        let Some(raw_ty) = receiver_ty else {
            let kind = OpenCallableKind::UnresolvedReceiverMethod { method_name };
            return open_outcome(kind, "receiver has no resolved type", vec![], ctx);
        };
        let mut visited = BTreeSet::new();
        self.resolve_type_method(raw_ty, method, &method_name, ctx, &mut visited)
    }

    pub(super) fn resolve_sink_method(
        &self,
        sink_ty: Option<TypeId>,
        ctx: MethodLookupCtx<'_>,
    ) -> ResolvedMethodOutcome {
        let sink_open = |sink_type, reason: &str, candidates| {
            let kind = OpenCallableKind::UnresolvedSinkMethod {
                sink_type,
                method_name: SINKING_METHOD.to_owned(),
            };
            open_outcome(kind, reason, candidates, ctx)
        };
        let Some(raw_ty) = sink_ty else {
            return sink_open(None, "sink receiver has no resolved type", vec![]);
        };
        let payload_id = match peel_receiver_type(raw_ty, ctx.types) {
            Ok(id) => id,
            Err(err) => return sink_open(None, err.reason("sink"), vec![]),
        };
        let sink_type = match ctx.types.types().get(payload_id.0 as usize) {
            Some(Type::Struct(def)) => Some(*def),
            _ => None,
        };
        let Some(method_sym) = self.sinking_method_sym else {
            return sink_open(sink_type, "sinking method absent from interner", vec![]);
        };
        let mut visited = BTreeSet::new();
        match self.resolve_type_method(raw_ty, method_sym, SINKING_METHOD, ctx, &mut visited) {
            ResolvedMethodOutcome::Open { set, .. } => {
                sink_open(sink_type, &set.reason, set.candidates)
            }
            other => other,
        }
    }

    fn resolve_type_method(
        &self,
        raw_ty: TypeId,
        method: Symbol,
        method_name: &str,
        ctx: MethodLookupCtx<'_>,
        visited: &mut BTreeSet<u32>,
    ) -> ResolvedMethodOutcome {
        let unresolved = |reason: String| {
            let kind = OpenCallableKind::UnresolvedReceiverMethod {
                method_name: method_name.to_owned(),
            };
            open_outcome(kind, reason, vec![], ctx)
        };
        let payload_id = match peel_receiver_type(raw_ty, ctx.types) {
            Ok(id) => id,
            Err(err) => return unresolved(err.reason("receiver").to_owned()),
        };
        if !visited.insert(payload_id.0) {
            let kind = OpenCallableKind::UnresolvedReceiverMethod {
                method_name: method_name.to_owned(),
            };
            return cyclic_open_outcome(
                kind,
                "cyclic receiver type prevented method resolution",
                vec![],
                ctx,
            );
        }
        let Some(payload) = ctx.types.types().get(payload_id.0 as usize) else {
            visited.remove(&payload_id.0);
            return unresolved("receiver type ID is out of bounds".to_owned());
        };
        let outcome = match payload {
            Type::Struct(def_id) => self
                .lookup_struct_method(*def_id, method, ctx.resolver)
                .map_or_else(
                    || unresolved(format!("struct {} has no method '{method_name}'", def_id.0)),
                    |(target, imported)| ResolvedMethodOutcome::Method { target, imported },
                ),
            Type::Space(space_def) => self
                .lookup_space_method(*space_def, method, method_name)
                .map_or_else(
                    || {
                        unresolved(format!(
                            "space {} has no method '{method_name}'",
                            space_def.0
                        ))
                    },
                    |target| ResolvedMethodOutcome::Method {
                        target,
                        imported: false,
                    },
                ),
            Type::Point(space_ref) => ctx
                .types
                .space_ref_base_domain(space_ref)
                .and_then(|domain| domain.method(method))
                .map_or_else(
                    || unresolved(format!("point space has no method '{method_name}'")),
                    |spec| {
                        if let Some(origin) = &spec.origin {
                            let module = DependencyModuleKey::Library {
                                provider: origin.provider.clone(),
                                package: origin.package.clone(),
                                module_path: origin.module_path.clone(),
                            };
                            let portable_key = format!(
                                "{}::{}::{}",
                                module.display_key(),
                                origin.space,
                                origin.member
                            );
                            let target = DependencyTarget {
                                module,
                                local_def: Some(spec.def_id),
                                portable_key: Some(portable_key),
                                decl_kind: Some("space_method".to_owned()),
                                member_name: Some(origin.member.clone()),
                                namespace_binding: None,
                            };
                            ResolvedMethodOutcome::Method {
                                target,
                                imported: true,
                            }
                        } else {
                            ResolvedMethodOutcome::Method {
                                target: self.local_method_target(
                                    spec.def_id,
                                    method_name,
                                    "space_method",
                                ),
                                imported: false,
                            }
                        }
                    },
                ),
            Type::Interface(iface_def) => {
                let kind = OpenCallableKind::InterfaceDispatch {
                    interface_def: *iface_def,
                    method_name: method_name.to_owned(),
                };
                let reason = format!(
                    "interface {} implementor set is open beyond known local conformers",
                    iface_def.0
                );
                let candidates = self.known_interface_candidates(*iface_def, method, ctx.resolver);
                open_outcome(kind, reason, candidates, ctx)
            }
            Type::Param(param_sym) => {
                let param_name = interner_text(ctx.interner, *param_sym);
                let reason = format!("unsubstituted generic type parameter '{param_name}'");
                let kind = OpenCallableKind::TypeParamDispatch {
                    param_name,
                    method_name: method_name.to_owned(),
                };
                open_outcome(kind, reason, vec![], ctx)
            }
            Type::Union(members) => {
                self.resolve_aggregate_method(members, false, method, method_name, ctx, visited)
            }
            Type::Intersection(members) => {
                self.resolve_aggregate_method(members, true, method, method_name, ctx, visited)
            }
            _ => lookup_intrinsic_method(payload_id, method_name, ctx).map_or_else(
                || unresolved(format!("no method or intrinsic matched '{method_name}'")),
                ResolvedMethodOutcome::Intrinsic,
            ),
        };
        visited.remove(&payload_id.0);
        outcome
    }

    fn resolve_aggregate_method(
        &self,
        members: &[TypeId],
        is_intersection: bool,
        method: Symbol,
        method_name: &str,
        ctx: MethodLookupCtx<'_>,
        visited: &mut BTreeSet<u32>,
    ) -> ResolvedMethodOutcome {
        let mut resolved: BTreeMap<DependencyTarget, bool> = BTreeMap::new();
        let mut saw_open = false;
        let mut saw_cycle = false;
        let mut saw_intrinsic = false;
        for &member_ty in members {
            match self.resolve_type_method(member_ty, method, method_name, ctx, visited) {
                ResolvedMethodOutcome::Method { target, imported } => {
                    let flag = resolved.entry(target).or_insert(false);
                    *flag |= imported;
                }
                ResolvedMethodOutcome::ClosedCandidates(list) => {
                    for (target, imported) in list {
                        let flag = resolved.entry(target).or_insert(false);
                        *flag |= imported;
                    }
                }
                ResolvedMethodOutcome::Intrinsic(_) => saw_intrinsic = true,
                ResolvedMethodOutcome::Open { set, cyclic } => {
                    saw_open = true;
                    saw_cycle |= cyclic;
                    for cand in set.candidates {
                        resolved.entry(cand).or_insert(false);
                    }
                }
            }
        }
        if !is_intersection && !saw_open && !saw_intrinsic && !resolved.is_empty() {
            return ResolvedMethodOutcome::ClosedCandidates(resolved.into_iter().collect());
        }
        if is_intersection
            && resolved.len() == 1
            && !saw_open
            && !saw_intrinsic
            && let Some((target, imported)) = resolved.pop_first()
        {
            return ResolvedMethodOutcome::Method { target, imported };
        }
        if saw_cycle {
            let kind = OpenCallableKind::UnresolvedReceiverMethod {
                method_name: method_name.to_owned(),
            };
            let reason = "cyclic receiver type prevented method resolution";
            return cyclic_open_outcome(kind, reason, resolved.into_keys().collect(), ctx);
        }
        let shape = if is_intersection {
            "intersection"
        } else {
            "union"
        };
        let kind = OpenCallableKind::AggregateReceiverDispatch {
            shape: shape.to_owned(),
            method_name: method_name.to_owned(),
        };
        let reason = format!("{shape} receiver contains open or ambiguous member dispatch");
        let candidates = resolved.into_keys().collect();
        open_outcome(kind, reason, candidates, ctx)
    }

    pub(super) fn lookup_struct_method(
        &self,
        struct_def: DefId,
        method: Symbol,
        resolver: &Resolver,
    ) -> Option<(DependencyTarget, bool)> {
        if let Some(&method_def) = self.local_struct_methods.get(&(struct_def.0, method.0)) {
            let name = self
                .local_method_names
                .get(&method_def.0)
                .map_or("", String::as_str);
            return Some((self.local_method_target(method_def, name, "method"), false));
        }
        let canonical = resolver
            .imported_method_canonical_name(struct_def, method)
            .unwrap_or(method);
        let entry = self.imported_methods.get(&(struct_def.0, canonical.0))?;
        let portable_key = format!(
            "{}::{}::{}",
            entry.module.display_key(),
            entry.owner_surface,
            entry.canonical_method
        );
        let target = DependencyTarget {
            module: entry.module.clone(),
            local_def: Some(entry.callback_def),
            portable_key: Some(portable_key),
            decl_kind: Some("method".to_owned()),
            member_name: Some(entry.canonical_method.clone()),
            namespace_binding: None,
        };
        Some((target, true))
    }

    fn lookup_space_method(
        &self,
        space_def: DefId,
        method: Symbol,
        method_name: &str,
    ) -> Option<DependencyTarget> {
        let method_def = *self.local_space_methods.get(&(space_def.0, method.0))?;
        Some(self.local_method_target(method_def, method_name, "space_method"))
    }

    fn local_method_target(
        &self,
        method_def: DefId,
        member_name: &str,
        decl_kind: &str,
    ) -> DependencyTarget {
        DependencyTarget {
            module: self.unit_module.clone(),
            local_def: Some(method_def),
            portable_key: None,
            decl_kind: Some(decl_kind.to_owned()),
            member_name: (!member_name.is_empty()).then(|| member_name.to_owned()),
            namespace_binding: None,
        }
    }

    fn known_interface_candidates(
        &self,
        iface_def: DefId,
        method: Symbol,
        resolver: &Resolver,
    ) -> Vec<DependencyTarget> {
        let Some(impls) = self.interface_implementors.get(&iface_def.0) else {
            return Vec::new();
        };
        let mut candidates: Vec<_> = impls
            .iter()
            .filter_map(|&struct_id| {
                self.lookup_struct_method(DefId(struct_id), method, resolver)
                    .map(|(target, _)| target)
            })
            .collect();
        candidates.sort();
        candidates.dedup();
        candidates
    }
}
