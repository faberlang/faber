//! HIR visitor checking value, member, import, construction, and pattern deprecation uses.

use radix_hir::visit::{HirVisitor, walk_casu_arm, walk_expr, walk_item, walk_pattern};
use radix_hir::{
    HirConversionTarget, HirExpression, HirExpressionKind, HirItem, HirItemKind, HirMatchArm,
    HirObjectKey, HirPattern,
};

use super::DeprecationUseChecker;

impl HirVisitor for DeprecationUseChecker<'_> {
    fn visit_item(&mut self, item: &HirItem) {
        if let HirItemKind::Import(imp) = &item.kind {
            if let Some(dep) = self.resolver.imported_module_deprecation(imp.path).cloned() {
                let module_name = self.interner.resolve(imp.path).to_owned();
                self.emit("module", &module_name, &dep, item.span);
            } else if !imp.selective {
                for import_item in &imp.items {
                    let binding = import_item.alias.unwrap_or(import_item.name);
                    if let Some(dep) = self.resolver.imported_module_deprecation(binding).cloned() {
                        let module_name = self.interner.resolve(imp.path).to_owned();
                        self.emit("module", &module_name, &dep, item.span);
                        break;
                    }
                }
            }
        }
        walk_item(self, item);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                self.check_def_id(*def_id, expr.span);
            }
            HirExpressionKind::Field(base, member) => {
                if let Some(ns_sym) = self.namespace_symbol_for_expr(base) {
                    if let Some(dep) = self
                        .resolver
                        .imported_api_deprecation(ns_sym, *member)
                        .cloned()
                    {
                        let label = format!(
                            "{}.{}",
                            self.interner.resolve(ns_sym),
                            self.interner.resolve(*member)
                        );
                        self.emit("item", &label, &dep, expr.span);
                    }
                } else if let Some(ty) = base.ty
                    && let Some(owner_def) = self.nominal_owner_def(ty)
                {
                    self.check_member_field_or_variant(owner_def, *member, expr.span);
                }
            }
            HirExpressionKind::MethodCall(receiver, method, _, _, _) => {
                if let Some(ns_sym) = self.namespace_symbol_for_expr(receiver) {
                    if let Some(dep) = self
                        .resolver
                        .imported_api_deprecation(ns_sym, *method)
                        .cloned()
                    {
                        let label = format!(
                            "{}.{}",
                            self.interner.resolve(ns_sym),
                            self.interner.resolve(*method)
                        );
                        self.emit("function", &label, &dep, expr.span);
                    }
                } else if let Some(ty) = receiver.ty
                    && let Some(owner_def) = self.nominal_owner_def(ty)
                {
                    self.check_member_method(owner_def, *method, expr.span);
                }
            }
            HirExpressionKind::Struct(def_id, fields) => {
                self.check_def_id(*def_id, expr.span);
                for (field_name, field_expr) in fields {
                    self.check_struct_field(*def_id, *field_name, field_expr.span);
                }
            }
            HirExpressionKind::Ascribe {
                target, entries, ..
            } => {
                self.check_type_id(*target, expr.span);
                if let Some(fields) = entries
                    && let Some(owner_def) = self.nominal_owner_def(*target)
                {
                    for field in fields {
                        if let HirObjectKey::Ident(name) = field.key {
                            let field_span =
                                field.value.as_ref().map_or(expr.span, |value| value.span);
                            self.check_struct_field(owner_def, name, field_span);
                        }
                    }
                }
            }
            HirExpressionKind::TypeCheck { ty, .. } => {
                self.check_type_id(*ty, expr.span);
            }
            HirExpressionKind::Conversion {
                target: HirConversionTarget::Type(ty),
                ..
            } => {
                self.check_type_id(*ty, expr.span);
            }
            _ => {}
        }
        walk_expr(self, expr);
    }

    fn visit_casu_arm(&mut self, arm: &HirMatchArm) {
        let prev = self.current_arm_span.replace(arm.span);
        walk_casu_arm(self, arm);
        self.current_arm_span = prev;
    }

    fn visit_pattern(&mut self, pattern: &HirPattern) {
        let span = self.current_arm_span.unwrap_or_default();
        match pattern {
            HirPattern::Variant(def_id, _) => {
                self.check_def_id(*def_id, span);
            }
            HirPattern::TypeTest { ty, .. } => {
                self.check_type_id(*ty, span);
            }
            _ => {}
        }
        walk_pattern(self, pattern);
    }
}
