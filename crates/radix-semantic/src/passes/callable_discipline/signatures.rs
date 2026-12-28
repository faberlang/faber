//! Authored discipline collection and callable contract tables.

use super::fixed_point::{CallableDisciplineReport, CallableKey};
use crate::{Resolver, TypeId};
use handroll::FxHashMap;
use radix_hir::visit::{HirVisitor, walk_expr, walk_item, walk_method};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind, HirMethod,
    HirModule,
};
use radix_lexer::Symbol;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::passes) struct AuthoredDiscipline {
    pub is_pure: bool,
    pub is_static: bool,
    pub is_capturing: bool,
    pub is_async: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::passes) struct StaticSignatureConflicts {
    pub capture: bool,
    pub asynchronous: bool,
}

impl AuthoredDiscipline {
    /// Pair checks apply only to an authored static mark, not an inferred one.
    #[must_use]
    pub fn static_signature_conflicts(self) -> StaticSignatureConflicts {
        StaticSignatureConflicts {
            capture: self.is_static && self.is_capturing,
            asynchronous: self.is_static && self.is_async,
        }
    }
}

impl From<&HirFunction> for AuthoredDiscipline {
    fn from(function: &HirFunction) -> Self {
        Self {
            is_pure: function.is_pure,
            is_static: function.is_static,
            is_capturing: function.is_capturing,
            is_async: function.is_async,
        }
    }
}

#[derive(Default)]
pub(in crate::passes) struct AuthoredCallables {
    pub declarations: FxHashMap<DefId, AuthoredDiscipline>,
    pub closures: FxHashMap<HirId, AuthoredDiscipline>,
}

/// Static flag and parameter types retained for one callable or method contract.
#[derive(Clone, Debug, Default)]
pub(super) struct CallableContract {
    pub is_static: bool,
    pub is_pure: bool,
    pub param_types: Vec<TypeId>,
}

/// Same-module and imported callable contracts indexed for call-site verification.
#[derive(Default)]
pub(super) struct CallableContracts {
    pub functions: FxHashMap<DefId, CallableContract>,
    pub struct_methods: FxHashMap<(DefId, Symbol), CallableContract>,
    pub interface_methods: FxHashMap<(DefId, Symbol), CallableContract>,
    pub struct_fields: FxHashMap<(DefId, Symbol), TypeId>,
}

/// Collect authored `pure`/`static`/`capture`/`async` marks from typed HIR without mutating it.
#[must_use]
pub(in crate::passes) fn collect(hir: &HirModule, resolver: &Resolver) -> AuthoredCallables {
    struct Collector<'a> {
        resolver: &'a Resolver,
        result: AuthoredCallables,
    }
    impl HirVisitor for Collector<'_> {
        fn visit_item(&mut self, item: &HirItem) {
            match &item.kind {
                HirItemKind::Function(function) => {
                    self.result
                        .declarations
                        .insert(item.def_id, function.as_ref().into());
                }
                HirItemKind::Interface(interface) => {
                    for method in &interface.methods {
                        self.result.declarations.insert(
                            method.def_id,
                            AuthoredDiscipline {
                                is_pure: method.is_pure,
                                is_static: method.is_static,
                                is_capturing: method.is_capturing,
                                is_async: method.posture.is_async(),
                            },
                        );
                    }
                }
                HirItemKind::Struct(_)
                | HirItemKind::Enum(_)
                | HirItemKind::TypeAlias(_)
                | HirItemKind::Schema(_)
                | HirItemKind::Space(_)
                | HirItemKind::Constant(_)
                | HirItemKind::Import(_) => {}
            }
            walk_item(self, item);
        }
        fn visit_method(&mut self, method: &HirMethod) {
            self.result
                .declarations
                .insert(method.def_id, (&method.func).into());
            walk_method(self, method);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Closure(..)) {
                let q = self.resolver.clausura_qualifiers(expr.id);
                self.result.closures.insert(
                    expr.id,
                    AuthoredDiscipline {
                        is_pure: q.is_pure,
                        is_static: q.is_static,
                        is_capturing: q.is_capturing,
                        is_async: false,
                    },
                );
            }
            walk_expr(self, expr);
        }
    }
    let mut collector = Collector {
        resolver,
        result: AuthoredCallables::default(),
    };
    collector.visit_program(hir);
    collector.result
}

/// Collect same-module and imported callable contracts (static flags and parameter types).
#[must_use]
pub(super) fn collect_contracts(hir: &HirModule, resolver: &Resolver) -> CallableContracts {
    let mut contracts = CallableContracts::default();

    for (def, fields, methods, _) in resolver.imported_file_structs() {
        for field in fields {
            contracts.struct_fields.insert((def, field.name), field.ty);
        }
        for method in methods {
            let contract = CallableContract {
                is_static: method.sig.is_static,
                is_pure: method.sig.is_pure,
                param_types: method.sig.params.iter().map(|p| p.ty).collect(),
            };
            contracts
                .struct_methods
                .insert((def, method.name), contract.clone());
            contracts
                .struct_methods
                .insert((def, method.surface_name), contract);
        }
    }

    for (def, methods) in resolver.imported_file_interfaces() {
        for method in methods {
            let contract = CallableContract {
                is_static: method.sig.is_static,
                is_pure: method.sig.is_pure,
                param_types: method.sig.params.iter().map(|p| p.ty).collect(),
            };
            contracts
                .interface_methods
                .insert((def, method.name), contract.clone());
            contracts
                .interface_methods
                .insert((def, method.surface_name), contract);
        }
    }

    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                contracts.functions.insert(
                    item.def_id,
                    CallableContract {
                        is_static: func.is_static,
                        is_pure: func.is_pure,
                        param_types: func.params.iter().map(|p| p.ty).collect(),
                    },
                );
            }
            HirItemKind::Struct(struct_item) => {
                for field in &struct_item.fields {
                    contracts
                        .struct_fields
                        .insert((item.def_id, field.name), field.ty);
                }
                for method in &struct_item.methods {
                    contracts.struct_methods.insert(
                        (item.def_id, method.func.name),
                        CallableContract {
                            is_static: method.func.is_static,
                            is_pure: method.func.is_pure,
                            param_types: method.func.params.iter().map(|p| p.ty).collect(),
                        },
                    );
                }
            }
            HirItemKind::Interface(iface) => {
                for method in &iface.methods {
                    contracts.interface_methods.insert(
                        (item.def_id, method.name),
                        CallableContract {
                            is_static: method.is_static,
                            is_pure: method.is_pure,
                            param_types: method.params.iter().map(|p| p.ty).collect(),
                        },
                    );
                }
            }
            HirItemKind::Enum(_)
            | HirItemKind::TypeAlias(_)
            | HirItemKind::Schema(_)
            | HirItemKind::Space(_)
            | HirItemKind::Constant(_)
            | HirItemKind::Import(_) => {}
        }
    }

    contracts
}

/// Apply settled local static facts without changing authored or imported contracts.
pub(super) fn apply_settled(
    contracts: &mut CallableContracts,
    hir: &HirModule,
    report: &CallableDisciplineReport,
) {
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) if !func.is_static => {
                if let Some(fact) = report.get(&CallableKey::Function(item.def_id))
                    && let Some(contract) = contracts.functions.get_mut(&item.def_id)
                {
                    contract.is_static = fact.settled.is_static;
                }
            }
            HirItemKind::Struct(struct_item) => {
                for method in &struct_item.methods {
                    if !method.func.is_static
                        && let Some(fact) =
                            report.get(&CallableKey::Method(item.def_id, method.func.name))
                        && let Some(contract) = contracts
                            .struct_methods
                            .get_mut(&(item.def_id, method.func.name))
                    {
                        contract.is_static = fact.settled.is_static;
                    }
                }
            }
            HirItemKind::Function(_)
            | HirItemKind::Interface(_)
            | HirItemKind::Enum(_)
            | HirItemKind::TypeAlias(_)
            | HirItemKind::Schema(_)
            | HirItemKind::Space(_)
            | HirItemKind::Constant(_)
            | HirItemKind::Import(_) => {}
        }
    }
}

#[cfg(test)]
#[path = "signatures_test.rs"]
mod tests;
