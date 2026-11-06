//! Target admission for interval indexing of list receivers.
//!
//! A list window remains `HirExpressionKind::Index` with an interval index, so
//! an emitter's exhaustive match on HIR kinds cannot by itself distinguish it
//! from scalar indexing. This gate reads HIR and its matching type arena, peeling
//! aliases/access markers, and refuses windows outside the explicit target policy.
//! Unbounded, bounded, and ranged arrays are considered. Rust's receiver-based
//! exemption, sexp's MIR support, and some targets' byte-list support are distinct.
//!
//! The visitor stops at the first refused expression. Missing object/index types
//! are skipped, not diagnosed; successful analysis is a caller precondition.
//! Success is not proof of backend availability or runtime bounds behavior.
//! Failures return a structured `CodegenError` without a span or emitted diagnostic;
//! no files, processes, or input state are touched. `radix-module` driver applies
//! this check before output generation; actual copying and bounds checks belong
//! to the selected lowering/emission path.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirExpression, HirExpressionKind, HirModule};
use radix_target::Target;
use radix_types::{BitsWidth, Type, TypeId, TypeTable};

const ISSUE: &str = "list_window_unsupported_on_target";

/// Target identities exempt for all recognized list receiver shapes.
///
/// This policy is separate from compiled-in availability. Targets outside it
/// still get the receiver-specific exemptions in `is_list_window`.
fn target_admits_list_window(target: Target) -> bool {
    matches!(
        target,
        Target::HirFaber
            | Target::MirStepper
            | Target::MirClif
            | Target::MirSexp
            | Target::HirGo
            | Target::HirTypeScript
            | Target::HirSwift
            | Target::HirPython
            | Target::HirC
    )
}

/// Additional exemptions for an unbounded array of `b8` elements.
///
/// Bounded and ranged arrays are handled separately by `is_list_window`.
fn target_admits_byte_window(target: Target) -> bool {
    matches!(
        target,
        Target::HirRust
            | Target::HirGo
            | Target::HirTypeScript
            | Target::HirSwift
            | Target::HirPython
            | Target::HirC
    )
}

/// The type behind aliases and access markers.
fn resolved(types: &TypeTable, ty: TypeId) -> &Type {
    let mut ty = types.peel_access_marker(ty).1;
    while let Type::Alias(_, inner) = types.get(ty) {
        ty = *inner;
    }
    types.get(ty)
}

/// Whether interval indexing of this receiver must be refused for `target`.
///
/// Despite its name, this incorporates target exemptions as well as recognizing
/// syntax: Rust list windows and admitted byte windows return false.
fn is_list_window(types: &TypeTable, expr: &HirExpression, target: Target) -> bool {
    let HirExpressionKind::Index(object, index) = &expr.kind else {
        return false;
    };
    let (Some(object_ty), Some(index_ty)) = (object.ty, index.ty) else {
        return false;
    };
    if !matches!(resolved(types, index_ty), Type::Intervallum(..)) {
        return false;
    }
    // Rust's receiver-specific exemption covers all three array shapes; it
    // must not be limited to the unbounded byte-list case below.
    if matches!(target, Target::HirRust)
        && matches!(
            resolved(types, object_ty),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        )
    {
        return false;
    }
    match resolved(types, object_ty) {
        Type::Array(element) => {
            !(target_admits_byte_window(target)
                && matches!(resolved(types, *element), Type::Bits(BitsWidth::B8)))
        }
        // A bounded list `lista<T, magnitudo N>` is the same window over the same
        // carrier: its capacity bounds construction, never a range.
        Type::BoundedArray { .. } | Type::RangedArray { .. } => true,
        _ => false,
    }
}

/// Reject interval indexing of lists outside the target's admission policy.
///
/// `hir` and `types` must be from the same analyzed module. Admitted targets
/// bypass traversal; otherwise the visitor checks typed index expressions in
/// encounter order. Missing types and non-list indexing do not cause errors.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `list_window_unsupported_on_target` and
/// the target's debug spelling for the first nonexempt list window.
pub fn reject_list_window(
    hir: &HirModule,
    types: &TypeTable,
    target: Target,
) -> Result<(), CodegenError> {
    struct Gate<'a> {
        types: &'a TypeTable,
        target: Target,
        found: bool,
    }
    impl HirVisitor for Gate<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            self.found = is_list_window(self.types, expr, self.target);
            if !self.found {
                walk_expr(self, expr);
            }
        }
    }
    if target_admits_list_window(target) {
        return Ok(());
    }
    let mut gate = Gate {
        types,
        target,
        found: false,
    };
    walk_program(&mut gate, hir);
    if !gate.found {
        return Ok(());
    }
    Err(CodegenError {
        message: format!(
            "the list window `xs[lo ‥ hi]` is not supported on the {target:?} target: \
             this target has no list-window lowering"
        ),
        args: vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("target", format!("{target:?}")),
        ],
    })
}

#[cfg(test)]
#[path = "list_window_gate_test.rs"]
mod tests;
