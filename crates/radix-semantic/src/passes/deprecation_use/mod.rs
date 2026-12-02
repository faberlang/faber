//! Post-typecheck consumer use-site diagnostics for `@ faber deprecated` declarations.
//!
//! Emits [`radix_diagnostics::DiagnosticId::DeprecatedApiUse`] (`I0009` / `WARN043`) whenever a
//! consumer references a deprecated module, function, struct, enum, interface, type alias,
//! schema, constant, field, method, or variant — whether declared locally or imported across a
//! `FileInterface` boundary.
//!
//! Soft advisories (`edition < retired` or unretired) are automatically suppressed inside the
//! body of a declaration that is itself marked `@ faber deprecated`, so deprecated wrappers can
//! delegate to deprecated helpers without noisy double-diagnostics. Hard retired errors
//! (`edition >= retired`) are never suppressed.

mod hir_walk;
mod index;
mod type_refs;

use handroll::FxHashSet;
use radix_diagnostics::Edition;
use radix_hir::visit::HirVisitor;
use radix_hir::{DefId, HirDeprecationTable, HirExpression, HirExpressionKind, HirModule};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::Program;
use radix_types::{Type, TypeId, TypeTable};

use self::index::DeprecationIndex;
use crate::faber_annotations::deprecated_api_use_error;
use crate::file_interface::InterfaceDeprecation;
use crate::{Resolver, SemanticError, SymbolKind};

/// Check `hir` and `program` for references to `@ faber deprecated` declarations.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn check(
    hir: &HirModule,
    deprecations: &HirDeprecationTable,
    program: &Program,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    edition: Edition,
    deprecated_body_spans: &[Span],
) -> Vec<SemanticError> {
    let mut checker = DeprecationUseChecker {
        resolver,
        types,
        interner,
        edition,
        deprecated_body_spans,
        index: DeprecationIndex::build(hir, deprecations, interner),
        current_arm_span: None,
        seen: FxHashSet::default(),
        diagnostics: Vec::new(),
    };
    checker.visit_program(hir);
    checker.walk_program_type_refs(program);
    checker.diagnostics
}

struct DeprecationUseChecker<'a> {
    resolver: &'a Resolver,
    types: &'a TypeTable,
    interner: &'a Interner,
    edition: Edition,
    deprecated_body_spans: &'a [Span],
    index: DeprecationIndex,
    current_arm_span: Option<Span>,
    seen: FxHashSet<(u32, u32, String)>,
    diagnostics: Vec<SemanticError>,
}

impl DeprecationUseChecker<'_> {
    pub(super) fn emit(
        &mut self,
        kind: &'static str,
        name: &str,
        dep: &InterfaceDeprecation,
        span: Span,
    ) {
        let diag = deprecated_api_use_error(self.edition, kind, name, dep, span);
        // Suppress soft advisories inside the body of a declaration that is itself deprecated;
        // retired hard errors (`edition >= retired`) still fire unconditionally.
        if !diag.is_error() && self.inside_deprecated_body(span) {
            return;
        }
        if !self.seen.insert((span.start, span.end, name.to_owned())) {
            return;
        }
        self.diagnostics.push(diag);
    }

    fn inside_deprecated_body(&self, span: Span) -> bool {
        self.deprecated_body_spans
            .iter()
            .any(|body| body.start <= span.start && span.end <= body.end)
    }

    pub(super) fn check_def_id(&mut self, def_id: DefId, span: Span) {
        if let Some((kind, name, dep)) = self.index.defs.get(&def_id).cloned() {
            self.emit(kind, &name, &dep, span);
            return;
        }
        if let Some(dep) = self.resolver.selective_api_deprecation(def_id).cloned() {
            let (kind, name) = self
                .resolver
                .get_symbol(def_id)
                .map(|sym| {
                    (
                        symbol_kind_label(sym.kind),
                        self.interner.resolve(sym.name).to_owned(),
                    )
                })
                .unwrap_or(("item", String::new()));
            self.emit(kind, &name, &dep, span);
            return;
        }
        if let Some((export_name, dep)) = self.resolver.imported_def_api_deprecation(def_id) {
            let dep = dep.clone();
            let name = self.interner.resolve(export_name).to_owned();
            let kind = self
                .resolver
                .get_symbol(def_id)
                .map_or("type", |sym| symbol_kind_label(sym.kind));
            self.emit(kind, &name, &dep, span);
            return;
        }
        if let Some(parent_def) = self
            .resolver
            .variant_parents_all()
            .into_iter()
            .find_map(|(var, parent)| (var == def_id).then_some(parent))
            && let (Some(parent_sym), Some(var_sym)) = (
                self.resolver.get_symbol(parent_def),
                self.resolver.get_symbol(def_id),
            )
            && let Some(dep) = self
                .resolver
                .imported_member_api_deprecation(parent_def, var_sym.name)
                .cloned()
        {
            let label = format!(
                "{}.{}",
                self.interner.resolve(parent_sym.name),
                self.interner.resolve(var_sym.name)
            );
            self.emit("variant", &label, &dep, span);
        }
    }

    pub(super) fn nominal_owner_def(&self, ty: TypeId) -> Option<DefId> {
        let mut current = ty;
        loop {
            match self.types.get(current) {
                Type::Ref(_, inner) | Type::Option(inner) => current = *inner,
                Type::Applied(base, _) => current = *base,
                Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => {
                    return Some(*def_id);
                }
                Type::Alias(def_id, inner) => {
                    if self.index.defs.contains_key(def_id)
                        || self
                            .resolver
                            .imported_def_api_deprecation(*def_id)
                            .is_some()
                    {
                        return Some(*def_id);
                    }
                    current = *inner;
                }
                _ => return None,
            }
        }
    }

    pub(super) fn check_type_id(&mut self, ty: TypeId, span: Span) {
        if let Some(def_id) = self.nominal_owner_def(ty) {
            self.check_def_id(def_id, span);
        }
    }

    pub(super) fn check_struct_field(&mut self, owner_def: DefId, field: Symbol, span: Span) {
        if let Some((label, dep)) = self.index.fields.get(&(owner_def, field)).cloned() {
            self.emit("field", &label, &dep, span);
            return;
        }
        if let Some(owner_sym) = self.resolver.get_symbol(owner_def)
            && let Some(dep) = self
                .resolver
                .imported_member_api_deprecation(owner_def, field)
                .cloned()
        {
            let label = format!(
                "{}.{}",
                self.interner.resolve(owner_sym.name),
                self.interner.resolve(field)
            );
            self.emit("field", &label, &dep, span);
        }
    }

    pub(super) fn check_member_method(&mut self, owner_def: DefId, method: Symbol, span: Span) {
        if let Some((label, dep)) = self.index.methods.get(&(owner_def, method)).cloned() {
            self.emit("method", &label, &dep, span);
            return;
        }
        if let Some(owner_sym) = self.resolver.get_symbol(owner_def)
            && let Some(dep) = self
                .resolver
                .imported_member_api_deprecation(owner_def, method)
                .cloned()
        {
            let label = format!(
                "{}.{}",
                self.interner.resolve(owner_sym.name),
                self.interner.resolve(method)
            );
            self.emit("method", &label, &dep, span);
        }
    }

    pub(super) fn check_member_field_or_variant(
        &mut self,
        owner_def: DefId,
        member: Symbol,
        span: Span,
    ) {
        if let Some((label, dep)) = self.index.fields.get(&(owner_def, member)).cloned() {
            self.emit("field", &label, &dep, span);
            return;
        }
        if let Some((label, dep)) = self.index.variants.get(&(owner_def, member)).cloned() {
            self.emit("variant", &label, &dep, span);
            return;
        }
        if let Some((label, dep)) = self.index.methods.get(&(owner_def, member)).cloned() {
            self.emit("method", &label, &dep, span);
            return;
        }
        if let Some(owner_sym) = self.resolver.get_symbol(owner_def)
            && let Some(dep) = self
                .resolver
                .imported_member_api_deprecation(owner_def, member)
                .cloned()
        {
            let label = format!(
                "{}.{}",
                self.interner.resolve(owner_sym.name),
                self.interner.resolve(member)
            );
            self.emit("member", &label, &dep, span);
        }
    }

    pub(super) fn namespace_symbol_for_expr(&self, expr: &HirExpression) -> Option<Symbol> {
        let HirExpressionKind::Path(def_id) = expr.kind else {
            return None;
        };
        let sym = self.resolver.get_symbol(def_id)?;
        (sym.kind == SymbolKind::Module).then_some(sym.name)
    }
}

fn symbol_kind_label(kind: SymbolKind) -> &'static str {
    match kind {
        SymbolKind::Function => "function",
        SymbolKind::Struct => "struct",
        SymbolKind::Enum => "enum",
        SymbolKind::Interface => "interface",
        SymbolKind::TypeAlias => "type",
        SymbolKind::Schema => "schema",
        SymbolKind::Variant => "variant",
        SymbolKind::Local => "constant",
        SymbolKind::Module => "module",
        _ => "item",
    }
}
