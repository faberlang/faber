//! Portable callable discipline facts from the producer's typed-HIR analysis.

use crate::{HirArtifact, HirArtifactError};
use handroll::FxHashSet;
use radix_hir::visit::{HirVisitor, walk_expr, walk_item};
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirId, HirItem, HirItemKind, HirModule};
use radix_lexer::Symbol;
use serde::{Deserialize, Serialize};

/// Identity of a callable in its own unit's HIR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CallableDisciplineKeyWire {
    /// Module-level function definition.
    Function(DefId),
    /// Owning struct and method name.
    Method(DefId, Symbol),
    /// Owning interface and method name.
    InterfaceMethod(DefId, Symbol),
    /// Closure expression identity.
    Closure(HirId),
}

impl CallableDisciplineKeyWire {
    /// Enumerate callables still present in the snapshot, in HIR traversal order.
    /// Passes after discipline inference can remove or replace nodes; only live identities
    /// belong in the artifact. The order does not depend on the producer's fact map.
    pub fn in_module(hir: &HirModule) -> Vec<Self> {
        #[derive(Default)]
        struct Callables(Vec<CallableDisciplineKeyWire>);
        impl HirVisitor for Callables {
            fn visit_item(&mut self, item: &HirItem) {
                match &item.kind {
                    HirItemKind::Function(_) => self
                        .0
                        .push(CallableDisciplineKeyWire::Function(item.def_id)),
                    HirItemKind::Struct(structure) => {
                        self.0.extend(structure.methods.iter().map(|method| {
                            CallableDisciplineKeyWire::Method(item.def_id, method.func.name)
                        }))
                    }
                    HirItemKind::Interface(interface) => {
                        self.0.extend(interface.methods.iter().map(|method| {
                            CallableDisciplineKeyWire::InterfaceMethod(item.def_id, method.name)
                        }))
                    }
                    _ => {}
                }
                walk_item(self, item);
            }

            fn visit_expr(&mut self, expr: &HirExpression) {
                if matches!(expr.kind, HirExpressionKind::Closure(..)) {
                    self.0.push(CallableDisciplineKeyWire::Closure(expr.id));
                }
                walk_expr(self, expr);
            }
        }
        let mut callables = Callables::default();
        callables.visit_program(hir);
        let mut seen = FxHashSet::default();
        callables.0.retain(|key| seen.insert(*key));
        callables.0
    }
}

/// Authored flags and the corresponding settled inference result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallableDisciplineWire {
    /// The callable this fact describes.
    pub key: CallableDisciplineKeyWire,
    /// Whether purity was written in source.
    pub authored_pure: bool,
    /// Whether allocation-freedom was written in source.
    pub authored_static: bool,
    /// Purity settled by the producer's analysis.
    pub settled_pure: bool,
    /// Allocation-freedom settled by the producer's analysis.
    pub settled_static: bool,
}

/// Check witness identity without redoing the producer's inference.
pub(crate) fn validate(artifact: &HirArtifact) -> Result<(), HirArtifactError> {
    if artifact.callable_discipline.is_empty() {
        return Ok(());
    }
    let mut keys: FxHashSet<_> = CallableDisciplineKeyWire::in_module(&artifact.hir)
        .into_iter()
        .collect();
    for row in &artifact.callable_discipline {
        if !keys.remove(&row.key) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "callable discipline",
                detail: format!("unknown or duplicate callable {:?}", row.key),
            });
        }
    }
    Ok(())
}
