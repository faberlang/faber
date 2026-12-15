//! Warn when a generic type parameter is a bare numeric-family keyword.
//!
//! Markers such as `float` / `fractus` and `signed` / `signatus` are contextual:
//! they constrain a type parameter only when an identifier follows. A lone
//! spelling (`fn f<float>`) parses as an unconstrained type parameter of that
//! name and shadows the built-in. This pass emits
//! [`DiagnosticId::BareNumericFamilyTypeParam`] (`W0068`) at that name.
//! A marker followed by a distinct identifier (`fn f<float F>`) is the
//! intended form and is silent.

use crate::locale::{LocalePack, TypeBindingKind, latin_type_surface};
use crate::{SemanticError, SemanticErrorKind, WarningKind};
use radix_diagnostics::DiagnosticId;
use radix_lexer::{Interner, KeywordId, lookup_keyword_spec};
use radix_syntax::{
    ClassMemberKind, GenericParamKind, Program, Stmt, StmtKind, TypeParam, Visitor, walk_stmt,
};
use radix_types::Primitive;

/// Warn for each type parameter whose name is a numeric-family keyword in `pack`.
///
/// `pack == None` matches the Latin registry keys only. A pack resolves the
/// authored spelling through [`LocalePack::keyword_latin_key`] and
/// [`LocalePack::type_latin_key`], then the same Latin keys when the pack
/// permits Latin fallback. Size and policy parameters are ignored. Marked
/// parameters are ignored, regardless of their names.
#[must_use]
pub fn check(
    program: &Program,
    interner: &Interner,
    pack: Option<&LocalePack>,
) -> Vec<SemanticError> {
    let mut checker = Checker {
        interner,
        pack,
        warnings: Vec::new(),
    };
    checker.visit_program(program);
    checker.warnings
}

struct Checker<'a> {
    interner: &'a Interner,
    pack: Option<&'a LocalePack>,
    warnings: Vec<SemanticError>,
}

impl Checker<'_> {
    fn consider(&mut self, params: &[TypeParam]) {
        for param in params {
            if param.kind != GenericParamKind::Type || param.numeric_marker.is_some() {
                continue;
            }
            let name = self.interner.resolve(param.name.name);
            if family_key(self.pack, name).is_none() {
                continue;
            }
            self.warnings.push(
                SemanticError::from_id(
                    DiagnosticId::BareNumericFamilyTypeParam,
                    SemanticErrorKind::Warning(WarningKind::BareNumericFamilyTypeParam),
                    param.name.span,
                )
                .with_arg("name", name),
            );
        }
    }
}

impl Visitor for Checker<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Func(decl) => self.consider(&decl.type_params),
            StmtKind::Class(decl) => {
                self.consider(&decl.type_params);
                for member in &decl.members {
                    if let ClassMemberKind::Method(method) = &member.kind {
                        self.consider(&method.type_params);
                    }
                }
            }
            StmtKind::Interface(decl) => self.consider(&decl.type_params),
            StmtKind::TypeAlias(decl) => self.consider(&decl.type_params),
            StmtKind::Union(decl) => self.consider(&decl.type_params),
            _ => {}
        }
        walk_stmt(self, stmt);
    }
}

fn family_key(pack: Option<&LocalePack>, spelling: &str) -> Option<&'static str> {
    if let Some(pack) = pack {
        if let Some(key) = pack.keyword_latin_key(spelling) {
            if let Some(found) = static_family(key) {
                return Some(found);
            }
        }
        if let Some(key) = pack.type_latin_key(spelling) {
            if let Some(found) = static_family(key) {
                return Some(found);
            }
        }
        if pack.has_latin_fallback() {
            return static_family(spelling);
        }
        return None;
    }
    static_family(spelling)
}

fn static_family(key: &str) -> Option<&'static str> {
    if let Some(spec) = lookup_keyword_spec(key) {
        if matches!(
            spec.id,
            KeywordId::Signatus
                | KeywordId::Insignatus
                | KeywordId::Bits
                | KeywordId::Verbum
                | KeywordId::Pagina
        ) {
            return Some(spec.text);
        }
    }
    let float = latin_type_surface(TypeBindingKind::Primitive(Primitive::Float));
    let decimal = latin_type_surface(TypeBindingKind::ParamDecimal);
    if key == float {
        return Some(float);
    }
    if key == decimal {
        return Some(decimal);
    }
    None
}

#[cfg(test)]
#[path = "bare_numeric_family_param_test.rs"]
mod tests;
