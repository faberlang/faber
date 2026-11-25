//! Concrete HIR instance materialization for float-generic host functions.
//!
//! Executable targets cannot emit a `Float`-constrained generic parameter without a concrete
//! float width (`f16`, `bf16`, `f32`, `f64`). On non-source-preserving routes, this pass:
//! 1. Refuses cross-module calls to exported float-generic functions with
//!    `SEM011 float_param_cross_module_unspecialized`.
//! 2. Delegates to `air_specialize::specialize_float_hosts` to clone each same-module
//!    float-generic non-kernel function per concrete witness, name clones `<name>__<width>`,
//!    retarget concrete calls, and remove templates with no remaining symbolic callers.

use super::air_specialize::{AirSpecializationReport, specialize_float_hosts};
use crate::{
    RadixLaneMetadata, Resolver, SemanticError, SemanticErrorKind, SymbolKind, Type,
    TypeParamConstraint, TypeTable,
};
use handroll::FxHashSet;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirModule};
use radix_lexer::{Interner, Span};

const ISSUE_CROSS_MODULE_UNSPECIALIZED: &str = "float_param_cross_module_unspecialized";

/// Refuses cross-module float-generic calls and specializes same-module float-generic
/// non-kernel host functions into concrete `<name>__<width>` HIR instances.
///
/// # Errors
///
/// Returns `SEM011 float_param_cross_module_unspecialized` diagnostics for every cross-module
/// call to an exported float-generic function in `hir`.
pub fn specialize(
    hir: &mut HirModule,
    resolver: &Resolver,
    lanes: &mut RadixLaneMetadata,
    types: &mut TypeTable,
    interner: &mut Interner,
) -> Result<AirSpecializationReport, Vec<SemanticError>> {
    let errors = collect_cross_module_calls(hir, resolver, types, interner);
    if !errors.is_empty() {
        return Err(errors);
    }
    Ok(specialize_float_hosts(hir, lanes, types, interner))
}

fn collect_cross_module_calls(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
) -> Vec<SemanticError> {
    let local_defs: FxHashSet<DefId> = hir.items.iter().map(|item| item.def_id).collect();
    let mut visitor = CrossModuleFloatCallChecker {
        resolver,
        types,
        interner,
        local_defs,
        errors: Vec::new(),
    };
    visitor.visit_program(hir);
    visitor.errors
}

struct CrossModuleFloatCallChecker<'a> {
    resolver: &'a Resolver,
    types: &'a TypeTable,
    interner: &'a Interner,
    local_defs: FxHashSet<DefId>,
    errors: Vec<SemanticError>,
}

impl CrossModuleFloatCallChecker<'_> {
    fn check_namespace_call(
        &mut self,
        span: Span,
        object: &HirExpression,
        member: radix_lexer::Symbol,
    ) {
        let HirExpressionKind::Path(module_def) = object.kind else {
            return;
        };
        let Some(namespace) = self
            .resolver
            .get_symbol(module_def)
            .filter(|symbol| symbol.kind == SymbolKind::Module)
        else {
            return;
        };
        let Some(sig) = self
            .resolver
            .namespace_file_function_canonical(namespace.name, member)
        else {
            return;
        };
        if has_float_param(&sig.type_params) {
            let callee = format!(
                "{}.{}",
                self.interner.resolve(namespace.name),
                self.interner.resolve(member)
            );
            self.push_error(span, callee);
        }
    }

    fn check_selective_import_call(&mut self, span: Span, def_id: DefId) {
        if self.local_defs.contains(&def_id) {
            return;
        }
        let Some(symbol) = self.resolver.get_symbol(def_id) else {
            return;
        };
        let Some(ty) = symbol.ty else {
            return;
        };
        let Type::Func(sig) = self.types.get(ty) else {
            return;
        };
        if has_float_param(&sig.type_params) {
            let callee = self.interner.resolve(symbol.name).to_owned();
            self.push_error(span, callee);
        }
    }

    fn push_error(&mut self, span: Span, callee: String) {
        self.errors.push(
            SemanticError::structured(SemanticErrorKind::OperandTypesInvalid, span)
                .with_arg("issue", ISSUE_CROSS_MODULE_UNSPECIALIZED)
                .with_arg("callee", callee),
        );
    }
}

fn has_float_param(params: &[crate::GenericParamDescriptor]) -> bool {
    params
        .iter()
        .any(|param| matches!(param.constraint, TypeParamConstraint::Float))
}

impl HirVisitor for CrossModuleFloatCallChecker<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::MethodCall(receiver, method, _, _, _) => {
                self.check_namespace_call(expr.span, receiver, *method);
            }
            HirExpressionKind::Call(callee, _, _, _) => match &callee.kind {
                HirExpressionKind::Field(object, member) => {
                    self.check_namespace_call(expr.span, object, *member);
                }
                HirExpressionKind::Path(def_id) => {
                    self.check_selective_import_call(expr.span, *def_id);
                }
                _ => {}
            },
            _ => {}
        }
        walk_expr(self, expr);
    }
}

#[cfg(test)]
#[path = "float_specialize_test.rs"]
mod tests;
