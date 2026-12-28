//! Normalization of call-site `copy` markers on compiler-owned intrinsic calls.
//!
//! A non-spread `copy` marker on an intrinsic argument duplicates the argument
//! value: rewriting it into `HirExpressionKind::Marked { marker: Copy, .. }`
//! feeds it through the standard value-side `copy` checks (`E0739` on scalars,
//! non-duplicable refusal, static-allocation tracking, borrow non-aliasing) and
//! lets every HIR emitter and MIR lowerer deep-copy it through one shared form.

use super::TypeChecker;
use radix_hir::{HirArgMarker, HirCallArg, HirExpression, HirExpressionKind, HirId};

/// Normalize `copy` on non-spread arguments of an intrinsic call.
///
/// `axis` is left intact for `check_axis_marker`, `own` is left on `HirCallArg`
/// for `borrow_own_arg`, and other markers retain their existing handling.
pub(super) fn normalize_intrinsic_call_arg_markers(
    checker: &mut TypeChecker<'_>,
    args: &mut [HirCallArg],
) {
    for arg in args {
        if arg.spread {
            continue;
        }
        if arg.marker == Some(HirArgMarker::Copy) {
            arg.marker = None;
            let wrapper_id = HirId(checker.ids.next_hir_id);
            checker.ids.next_hir_id += 1;
            let inner = std::mem::replace(
                &mut arg.expr,
                HirExpression {
                    id: wrapper_id,
                    kind: HirExpressionKind::Empty,
                    ty: None,
                    span: arg.span,
                },
            );
            arg.expr.kind = HirExpressionKind::Marked {
                marker: HirArgMarker::Copy,
                expr: Box::new(inner),
            };
        }
    }
}

#[cfg(test)]
#[path = "intrinsic_arg_markers_test.rs"]
mod intrinsic_arg_markers_test;
