//! Validate the compiler-owned contract marker and the experimental field-free EVM profile.
//!
//! `annotation_contract` calls `validate_syntax` on parsed syntax independently of user annotation
//! schemas. After typechecking, the semantic coordinator calls `validate_hir` with HIR, its type
//! arena, and its interner; that call also runs when typechecking has reported errors. Both
//! validators accumulate structured `AnnotationInvalid` diagnostics without mutating their inputs.
//!
//! Successful syntax validation establishes the checked marker placements and payload shapes,
//! not executable support. HIR validation limits the selected class's signatures and refuses
//! recognized explicit constructions; it neither validates method bodies for EVM lowering nor
//! promises storage or object support. The module driver's contract gate owns target compatibility
//! and later metadata adaptation.
//! This module performs no I/O, launches no tools, and retains ordinary HIR annotations. The
//! syntax check must precede interpretation of `selected`: selection alone accepts the first
//! matching family without proving its payload, class placement, or uniqueness. Conversely,
//! no selected marker is a normal input and imposes no contract-profile restrictions.

use crate::{Primitive, SemanticError, SemanticErrorKind, Type, TypeId, TypeTable};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirItem, HirItemKind, HirModule, HirParamMode};
use radix_lexer::{Interner, Span};
use radix_syntax::{
    Annotation, AnnotationFieldValue, AnnotationKind, ClassMemberKind, ExprKind, Literal, Program,
    StmtKind,
};

/// Test whether a braced or statement annotation has the exact family spelling `contract`.
///
/// `interner` must own the syntax's symbols. This is recognition only: placement, payload, and
/// target validity are deliberately left to [`validate_syntax`]. Other annotation forms return
/// `false`.
///
/// # Panics
/// Panics if a family symbol is out of bounds in `interner`.
#[must_use]
pub fn is_contract_annotation(annotation: &Annotation, _interner: &Interner) -> bool {
    match &annotation.kind {
        AnnotationKind::Braced(value) => {
            value.family == Some(radix_syntax::AnnotationFamily::Contract)
        }
        AnnotationKind::Statement(value) => {
            value.family == Some(radix_syntax::AnnotationFamily::Contract)
        }
        _ => false,
    }
}

/// Keep profile refusals in the annotation diagnostic category with machine-readable reasons.
fn error(span: Span, id: radix_diagnostics::DiagnosticId, reason: &str) -> SemanticError {
    SemanticError::from_id(id, SemanticErrorKind::AnnotationInvalid, span)
        .with_arg("reason", reason)
}

/// A valid form the experimental EVM contract profile does not admit yet.
fn not_yet(span: Span, reason: &str) -> SemanticError {
    error(
        span,
        radix_diagnostics::DiagnosticId::EvmContractUnsupportedNotYet,
        reason,
    )
}

/// Check marker placement and EVM payload on the top-level statements of a parsed program.
///
/// Requires the program's own interner. A class marker must be braced with exactly one `target`
/// field containing the string literal `evm`. Each marked class annotation counts toward the
/// single-contract limit, even if its payload is invalid; repeated markers on one class count
/// separately. Function annotations and class member annotations are also checked so they cannot
/// select a contract environment. A field named `target` must hold a literal, not an expression
/// that would evaluate to the same string.
///
/// Returns all discovered `AnnotationInvalid` diagnostics with `issue` and `reason` arguments;
/// an empty vector means no violation was found, including when no marker exists. The scan does
/// not recursively validate nested statement bodies and does not change the syntax tree.
///
/// # Panics
/// Panics if a symbol inspected by this scan is out of bounds in `interner`.
#[must_use]
pub fn validate_syntax(program: &Program, interner: &Interner) -> Vec<SemanticError> {
    let mut errors = Vec::new();
    let mut classes = 0;
    for stmt in &program.statements {
        for annotation in &stmt.annotations {
            if !is_contract_annotation(annotation, interner) {
                continue;
            }
            if !matches!(stmt.kind, StmtKind::Class(_)) {
                errors.push(error(
                    annotation.span,
                    radix_diagnostics::DiagnosticId::ContractAnnotationInvalid,
                    "class_required",
                ));
                continue;
            }
            // Count before payload validation: a malformed first marker must not make a second
            // contract appear to be the only environment selected by the source.
            classes += 1;
            if classes > 1 {
                errors.push(not_yet(annotation.span, "multiple_contracts"));
            }
            let AnnotationKind::Braced(braced) = &annotation.kind else {
                errors.push(error(
                    annotation.span,
                    radix_diagnostics::DiagnosticId::ContractAnnotationInvalid,
                    "target_payload_required",
                ));
                continue;
            };
            let valid = braced.fields.len() == 1
                && interner.resolve(braced.fields[0].name.name) == "target"
                && matches!(&braced.fields[0].value,
                    AnnotationFieldValue::Expr(expr)
                    if matches!(&expr.kind, ExprKind::Literal(Literal::String(value))
                        if interner.resolve(*value) == "evm"));
            if !valid {
                errors.push(error(
                    annotation.span,
                    radix_diagnostics::DiagnosticId::ContractAnnotationInvalid,
                    "evm_target_payload_required",
                ));
            }
        }
        // Annotations can be stored on both a member wrapper and its method payload. Check both
        // attachment surfaces; neither methods nor fields can select a contract environment.
        match &stmt.kind {
            StmtKind::Func(func) => {
                for annotation in &func.annotations {
                    reject_non_class_annotation(annotation, interner, &mut errors);
                }
            }
            StmtKind::Class(class) => {
                for member in &class.members {
                    for annotation in &member.annotations {
                        reject_non_class_annotation(annotation, interner, &mut errors);
                    }
                    if let ClassMemberKind::Method(method) = &member.kind {
                        for annotation in &method.annotations {
                            reject_non_class_annotation(annotation, interner, &mut errors);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    errors
}

/// Reject a compiler-owned contract marker attached anywhere other than a class statement.
fn reject_non_class_annotation(
    annotation: &Annotation,
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) {
    if is_contract_annotation(annotation, interner) {
        errors.push(error(
            annotation.span,
            radix_diagnostics::DiagnosticId::ContractAnnotationInvalid,
            "class_required",
        ));
    }
}

/// Borrow the first HIR item carrying the compiler-owned `contract` annotation family.
///
/// Only annotations whose `contract_id` is `None` match: user-schema annotations do not select
/// this environment. `None` means no item matched. This lookup checks neither the payload nor
/// item kind nor uniqueness; callers needing a class must establish prior syntax validation.
/// The returned item's `def_id` is its identity in this HIR module. Item order breaks ties, and
/// method, field, and module-entry annotations are not searched.
///
/// # Panics
/// Panics if an inspected annotation-family symbol is out of bounds in `interner`.
#[must_use]
pub fn selected<'a>(hir: &'a HirModule, interner: &Interner) -> Option<&'a HirItem> {
    hir.items.iter().find(|item| {
        item.annotations.iter().any(|annotation| {
            // A user-schema application can share a family spelling without denoting this
            // compiler-owned environment; its resolved contract identity distinguishes it.
            radix_syntax::AnnotationFamily::from_symbol(annotation.family, interner)
                == Some(radix_syntax::AnnotationFamily::Contract)
                && annotation.contract_id.is_none()
        })
    })
}

/// Collect field-free profile refusals using resolved class and method signature types.
///
/// HIR, `types`, and `interner` must come from the same analysis, with acyclic type-alias chains.
/// No selected item, or a selected item that is not a struct, returns an empty vector; this is
/// not a replacement for syntax validation. Only the first item selected by [`selected`] is
/// examined as the contract class.
///
/// Rejects fields, class generics, conformance, duplicate method names, generic/async/generator
/// methods, error channels, missing bodies, and unsupported parameter or return shapes. Every
/// parameter must be owned, required, default-free, and scalar. A return type must be present and
/// scalar, or directly `Type::Primitive(Primitive::Vacuum)`; aliases are peeled for scalar checks
/// but not for this `vacuum` exception. The same signature restrictions apply to public entries
/// and internal methods. At least one method must carry a `publica` family annotation; this count
/// tests only the family spelling, not a resolved annotation-contract identity.
///
/// Construction checks then use the standard HIR visitor across module items and entry, not just
/// the selected class. They recognize direct struct constructors and `Verte` expressions with
/// entries and a direct nominal target. They do not perform alias expansion or call-graph analysis.
///
/// Returns `AnnotationInvalid` diagnostics with issue `evm_contract_unsupported_not_yet` and named reasons.
/// Empty results prove only these profile checks, not ABI compatibility, receiver validity, or
/// method-body lowering. Class-level refusals use the selected item's span, signature refusals
/// use method spans, and construction refusals use expression spans. Refusals accumulate rather
/// than short-circuiting after the first unsupported member.
///
/// # Panics
/// Panics if an inspected type ID or symbol is out of bounds in its companion arena.
#[must_use]
pub fn validate_hir(hir: &HirModule, types: &TypeTable, interner: &Interner) -> Vec<SemanticError> {
    let Some(item) = selected(hir, interner) else {
        return Vec::new();
    };
    let HirItemKind::Struct(class) = &item.kind else {
        return Vec::new();
    };
    let mut errors = Vec::new();
    let mut refuse = |span, reason| errors.push(not_yet(span, reason));
    if !class.fields.is_empty() {
        refuse(item.span, "fields");
    }
    if !class.type_params.is_empty() {
        refuse(item.span, "generic_class");
    }
    if !class.implements.is_empty() {
        refuse(item.span, "interface_conformance");
    }
    // Refuse duplicate source names even for private methods: this profile does not represent
    // overloads. ABI selector collisions are a distinct check owned by the driver metadata bridge.
    let mut names = std::collections::BTreeSet::new();
    let mut entries = 0;
    for method in &class.methods {
        let function = &method.func;
        if !names.insert(interner.resolve(function.name)) {
            refuse(method.span, "overloaded_method");
        }
        if !function.type_params.is_empty() {
            refuse(method.span, "generic_method");
        }
        if function.is_async || function.is_generator {
            refuse(method.span, "async_or_generator");
        }
        if function.err_ty.is_some() {
            refuse(method.span, "error_channel");
        }
        if function.body.is_none() {
            refuse(method.span, "method_body_or_receiver");
        }
        if function.params.iter().any(|param| {
            !scalar(types, param.ty)
                || param.optional
                || param.default.is_some()
                || param.mode != HirParamMode::Owned
        }) {
            refuse(method.span, "parameter_shape");
        }
        if function.ret_ty.is_none_or(|ty| {
            !scalar(types, ty) && !matches!(types.get(ty), Type::Primitive(Primitive::Void))
        }) {
            refuse(method.span, "return_shape");
        }
        if method.annotations.iter().any(|annotation| {
            radix_syntax::AnnotationFamily::from_symbol(annotation.family, interner)
                == Some(radix_syntax::AnnotationFamily::Public)
        }) {
            entries += 1;
        }
    }
    if entries == 0 {
        refuse(item.span, "no_public_entries");
    }
    // Construction outside the selected class would still require an object/storage model.
    // Keep scanning after signature failures so those independent source sites are also diagnosed.
    let mut constructions = Constructions {
        class: item.def_id,
        types,
        errors: &mut errors,
    };
    constructions.visit_program(hir);
    errors
}

/// Detect explicit construction of the selected class by definition identity, not spelling.
struct Constructions<'a> {
    /// Selected item's definition ID in the same module as every visited constructor.
    class: radix_hir::DefId,
    /// Companion arena used to interpret `Verte` targets, without peeling aliases.
    types: &'a TypeTable,
    /// Shared accumulator retaining signature errors before visitor-produced expression errors.
    errors: &'a mut Vec<SemanticError>,
}

impl HirVisitor for Constructions<'_> {
    /// Refuse recognized constructors, then descend so nested constructions get their own spans.
    fn visit_expr(&mut self, expr: &HirExpression) {
        let constructs = match &expr.kind {
            HirExpressionKind::Struct(class, _) => *class == self.class,
            HirExpressionKind::Ascribe {
                target,
                entries: Some(_),
                ..
            } => {
                matches!(self.types.get(*target), Type::Struct(class) if *class == self.class)
            }
            _ => false,
        };
        if constructs {
            self.errors.push(not_yet(expr.span, "construction"));
        }
        walk_expr(self, expr);
    }
}

/// Recognize booleans and integer scalar families, recursively peeling aliases.
///
/// Plain `Number` and booleans are accepted directly. Width-specific integers, modular words,
/// and saturating words are limited to signed/unsigned 8-, 16-, 32-, and 64-bit widths. There is
/// no inference fallback: unresolved and other types return `false`. Alias chains must be finite
/// and acyclic; this predicate does not detect cycles or establish an ABI representation.
fn scalar(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Bool) => true,
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width) => matches!(
            width,
            radix_types::NumericWidth::I8
                | radix_types::NumericWidth::I16
                | radix_types::NumericWidth::I32
                | radix_types::NumericWidth::I64
                | radix_types::NumericWidth::U8
                | radix_types::NumericWidth::U16
                | radix_types::NumericWidth::U32
                | radix_types::NumericWidth::U64
        ),
        Type::Alias(_, inner) => scalar(types, *inner),
        _ => false,
    }
}

#[cfg(test)]
#[path = "evm_contract_not_yet_test.rs"]
mod not_yet_test;
