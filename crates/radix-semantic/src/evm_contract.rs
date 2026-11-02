//! Validate the compiler-owned contract marker and the experimental field-free EVM profile.
//!
//! `annotation_contract` calls `validate_syntax` on parsed syntax independently of user annotation
//! schemas. After typechecking, the semantic coordinator calls `validate_hir` with HIR, its type
//! arena, and its interner; that call also runs when typechecking has reported errors. Both
//! validators accumulate structured `AnnotationInvalid` diagnostics without mutating their inputs.
//!
//! Successful syntax validation establishes marker placement and payload shape, not executable
//! support. HIR validation limits the selected class's signatures and rejects its construction;
//! it neither validates method bodies for EVM lowering nor promises storage or object support.
//! The module driver's contract gate owns target compatibility and later metadata adaptation.
//! This module performs no I/O, launches no tools, and retains ordinary HIR annotations.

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
pub fn is_contract_annotation(annotation: &Annotation, interner: &Interner) -> bool {
    match &annotation.kind {
        AnnotationKind::Braced(value) => interner.resolve(value.name.name) == "contract",
        AnnotationKind::Statement(value) => interner.resolve(value.name.name) == "contract",
        _ => false,
    }
}

/// Keep profile refusals in the annotation diagnostic category with machine-readable reasons.
fn error(span: Span, issue: &str, reason: &str) -> SemanticError {
    SemanticError::structured(SemanticErrorKind::AnnotationInvalid, span)
        .with_arg("issue", issue)
        .with_arg("reason", reason)
}

/// Check marker placement and EVM payload on the top-level statements of a parsed program.
///
/// Requires the program's own interner. A class marker must be braced with exactly one `target`
/// field containing the string literal `evm`. Each marked class annotation counts toward the
/// single-contract limit, even if its payload is invalid. Function annotations and class member
/// annotations are also checked so they cannot select a contract environment.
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
                    "contract_annotation_invalid",
                    "class_required",
                ));
                continue;
            }
            classes += 1;
            if classes > 1 {
                errors.push(error(
                    annotation.span,
                    "evm_contract_unsupported",
                    "multiple_contracts",
                ));
            }
            let AnnotationKind::Braced(braced) = &annotation.kind else {
                errors.push(error(
                    annotation.span,
                    "contract_annotation_invalid",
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
                    "contract_annotation_invalid",
                    "evm_target_payload_required",
                ));
            }
        }
        // Methods and fields cannot select a contract environment.
        let annotations: Vec<_> = match &stmt.kind {
            StmtKind::Func(func) => func.annotations.iter().collect(),
            StmtKind::Class(class) => class
                .members
                .iter()
                .flat_map(|member| {
                    member.annotations.iter().chain(match &member.kind {
                        ClassMemberKind::Method(method) => method.annotations.iter(),
                        ClassMemberKind::Field(_) => [].iter(),
                    })
                })
                .collect(),
            _ => Vec::new(),
        };
        for annotation in annotations {
            if is_contract_annotation(annotation, interner) {
                errors.push(error(
                    annotation.span,
                    "contract_annotation_invalid",
                    "class_required",
                ));
            }
        }
    }
    errors
}

/// Borrow the first HIR item carrying the compiler-owned `contract` annotation family.
///
/// Only annotations whose `contract_id` is `None` match: user-schema annotations do not select
/// this environment. `None` means no item matched. This lookup checks neither the payload nor
/// item kind nor uniqueness; callers needing a class must establish prior syntax validation.
/// The returned item's `def_id` is its identity in this HIR module.
///
/// # Panics
/// Panics if an inspected annotation-family symbol is out of bounds in `interner`.
#[must_use]
pub fn selected<'a>(hir: &'a HirModule, interner: &Interner) -> Option<&'a HirItem> {
    hir.items.iter().find(|item| {
        item.annotations.iter().any(|annotation| {
            interner.resolve(annotation.family) == "contract" && annotation.contract_id.is_none()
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
/// parameter must be owned, required, default-free, and scalar; returns must be scalar or
/// `vacuum`. At least one method must carry a `publica` family annotation. Construction checks
/// then walk the entire module, including code outside the selected class.
///
/// Returns `AnnotationInvalid` diagnostics with issue `evm_contract_unsupported` and named reasons.
/// Empty results prove only these profile checks, not ABI compatibility or method-body lowering.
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
    let mut refuse = |span, reason| errors.push(error(span, "evm_contract_unsupported", reason));
    if !class.fields.is_empty() {
        refuse(item.span, "fields");
    }
    if !class.type_params.is_empty() {
        refuse(item.span, "generic_class");
    }
    if !class.implements.is_empty() {
        refuse(item.span, "interface_conformance");
    }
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
            !scalar(types, ty) && !matches!(types.get(ty), Type::Primitive(Primitive::Vacuum))
        }) {
            refuse(method.span, "return_shape");
        }
        if method
            .annotations
            .iter()
            .any(|annotation| interner.resolve(annotation.family) == "publica")
        {
            entries += 1;
        }
    }
    if entries == 0 {
        refuse(item.span, "no_public_entries");
    }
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
    class: radix_hir::DefId,
    types: &'a TypeTable,
    errors: &'a mut Vec<SemanticError>,
}

impl HirVisitor for Constructions<'_> {
    // Descend after a refusal too, so nested constructions retain their own source diagnostics.
    fn visit_expr(&mut self, expr: &HirExpression) {
        let constructs = match &expr.kind {
            HirExpressionKind::Struct(class, _) => *class == self.class,
            HirExpressionKind::Verte {
                target,
                entries: Some(_),
                ..
            } => {
                matches!(self.types.get(*target), Type::Struct(class) if *class == self.class)
            }
            _ => false,
        };
        if constructs {
            self.errors
                .push(error(expr.span, "evm_contract_unsupported", "construction"));
        }
        walk_expr(self, expr);
    }
}

/// Recognize booleans and integer scalar families, recursively peeling aliases.
///
/// Width-specific integers, modular words, and saturating words are limited to signed/unsigned
/// 8-, 16-, 32-, and 64-bit widths. There is no inference fallback: unresolved and other types
/// return `false`. Alias chains must be finite and acyclic; this predicate does not detect cycles.
fn scalar(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Primitive(Primitive::Numerus | Primitive::Bivalens) => true,
        Type::SizedNumeric(Primitive::Numerus, width)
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
