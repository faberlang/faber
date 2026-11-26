//! Concrete HIR instance materialization for numeric-generic host functions.
//!
//! Executable targets cannot emit a `float F`, `signed I` or `unsigned U` generic parameter
//! without a concrete width (`f16`..`f64`, `i8`..`i64`, `u8`..`u64`). On non-source-preserving
//! routes, this pass:
//! 1. Refuses cross-module calls to exported float-generic functions with
//!    `SEM011 numeric_param_cross_module_unspecialized`.
//! 2. Delegates to `air_specialize::specialize_numeric_hosts` to clone each same-module
//!    numeric-generic non-kernel function per concrete witness, name clones `<name>__<width>`,
//!    retarget concrete calls, and remove templates with no remaining symbolic callers.
//! 3. Applies the concrete compile-time store rule to every new instance.

use super::air_specialize::{AirSpecializationReport, specialize_numeric_hosts};
use crate::{
    RadixLaneMetadata, Resolver, SemanticError, SemanticErrorKind, SymbolKind, Type,
    TypeParamConstraint, TypeTable,
};
use handroll::FxHashSet;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirModule};
use radix_lexer::{Interner, Span};

const ISSUE_CROSS_MODULE_UNSPECIALIZED: &str = "numeric_param_cross_module_unspecialized";
/// Same issue the concrete store rule reports for a constant outside its slot.
const ISSUE_STORE_CONSTANT_OUT_OF_RANGE: &str = "store_constant_out_of_range";

/// Refuses cross-module float-generic calls and specializes same-module float-generic
/// non-kernel host functions into concrete `<name>__<width>` HIR instances.
///
/// # Errors
///
/// Returns `SEM011 numeric_param_cross_module_unspecialized` diagnostics for every cross-module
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
    let report = specialize_numeric_hosts(hir, lanes, types, interner);
    let errors = check_instance_constant_stores(hir, &report, types);
    if !errors.is_empty() {
        return Err(errors);
    }
    Ok(report)
}

/// Apply the concrete compile-time store rule to each new instance.
///
/// WHY: a `signed I` / `unsigned U` body stores constants through implicit store nodes into
/// `I`; whether `960` fits is only known per witness (an `i8` instance refuses it, `i16`
/// accepts it). Each instance's store nodes now name the concrete width, so a constant
/// source outside that width is the same `SEM010 store_constant_out_of_range` a concrete
/// body reports. Arithmetic and comparison constants are not stores and are not checked.
fn check_instance_constant_stores(
    hir: &HirModule,
    report: &AirSpecializationReport,
    types: &TypeTable,
) -> Vec<SemanticError> {
    let instances: FxHashSet<DefId> = report.instance_defs.iter().map(|(_, def)| *def).collect();
    let mut visitor = InstanceConstantStoreChecker {
        types,
        errors: Vec::new(),
    };
    for item in &hir.items {
        if instances.contains(&item.def_id)
            && let radix_hir::HirItemKind::Function(function) = &item.kind
        {
            visitor.visit_function(function);
        }
    }
    visitor.errors
}

struct InstanceConstantStoreChecker<'a> {
    types: &'a TypeTable,
    errors: Vec<SemanticError>,
}

impl HirVisitor for InstanceConstantStoreChecker<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Conversio {
            source,
            target: radix_hir::HirConversioTarget::Type(target),
            implicit: Some(_),
            ..
        } = &expr.kind
            && let Type::SizedNumeric(radix_types::Primitive::Numerus, width) =
                self.types.get(*target)
            && let Some((lo, hi)) = width.integer_range()
            && let Some(value) = crate::passes::typecheck::integer_range::const_int_value(source)
            && !(lo..=hi).contains(&value)
        {
            self.errors.push(
                SemanticError::structured(SemanticErrorKind::TypeMismatch, source.span)
                    .with_arg("issue", ISSUE_STORE_CONSTANT_OUT_OF_RANGE)
                    .with_arg("value", value.to_string())
                    .with_arg("slot", width.faber_marker()),
            );
        }
        walk_expr(self, expr);
    }
}

fn collect_cross_module_calls(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
) -> Vec<SemanticError> {
    let local_defs: FxHashSet<DefId> = hir.items.iter().map(|item| item.def_id).collect();
    let mut visitor = CrossModuleNumericCallChecker {
        resolver,
        types,
        interner,
        local_defs,
        errors: Vec::new(),
    };
    visitor.visit_program(hir);
    visitor.errors
}

struct CrossModuleNumericCallChecker<'a> {
    resolver: &'a Resolver,
    types: &'a TypeTable,
    interner: &'a Interner,
    local_defs: FxHashSet<DefId>,
    errors: Vec<SemanticError>,
}

impl CrossModuleNumericCallChecker<'_> {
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
        if has_numeric_param(&sig.type_params) {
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
        if has_numeric_param(&sig.type_params) {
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

fn has_numeric_param(params: &[crate::GenericParamDescriptor]) -> bool {
    params.iter().any(|param| {
        matches!(
            param.constraint,
            TypeParamConstraint::Float
                | TypeParamConstraint::Signed
                | TypeParamConstraint::Unsigned
        )
    })
}

impl HirVisitor for CrossModuleNumericCallChecker<'_> {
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
#[path = "numeric_specialize_test.rs"]
mod tests;
