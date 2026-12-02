//! Collection of authored callable discipline marks for later verification.

use crate::Resolver;
use handroll::FxHashMap;
use radix_hir::visit::{HirVisitor, walk_expr, walk_item, walk_method};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind, HirMethod,
    HirModule,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct AuthoredDiscipline {
    pub is_pure: bool,
    pub is_static: bool,
    pub is_capturing: bool,
    pub is_async: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct StaticSignatureConflicts {
    pub capture: bool,
    pub asynchronous: bool,
}

impl AuthoredDiscipline {
    /// Pair checks apply only to an authored static mark, not an inferred one.
    #[allow(dead_code)] // Consumed by the authored static verifier.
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
pub(super) struct AuthoredCallables {
    pub declarations: FxHashMap<DefId, AuthoredDiscipline>,
    pub closures: FxHashMap<HirId, AuthoredDiscipline>,
}

#[allow(dead_code)] // Consumed by the forthcoming authored static verifier.
pub(super) fn collect(hir: &HirModule, resolver: &Resolver) -> AuthoredCallables {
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
                _ => {}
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
