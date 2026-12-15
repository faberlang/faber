//! Elementwise list, queue, and stack collection-op validation for MIR.
//!
//! Validates unary (`ArrayNeg`, `ArrayNot`) and binary (`ArrayAdd`..`ArrayOr`)
//! elementwise operations, enforcing storage-family preservation and element flow.

use super::super::{FunctionScope, Validator};
use super::classify::ElementwiseCollectionKind;
use crate::{MirCollectionOp, MirOperand, MirRuntimeCall, MirType};
use radix_lexer::Span;

fn elementwise_op_flows_to_result(op: MirCollectionOp) -> bool {
    // Ordinary operations store operand elements under the result element type,
    // so assignability must point toward the result. True division and comparisons
    // do not share that flow: their computed result has a different category.
    // This branch skips result-element compatibility for them; it does not itself
    // enforce a floating-point or boolean result element.
    !matches!(
        op,
        MirCollectionOp::ArrayTrueDiv
            | MirCollectionOp::ArrayLt
            | MirCollectionOp::ArrayGt
            | MirCollectionOp::ArrayLtEq
            | MirCollectionOp::ArrayGtEq
            | MirCollectionOp::ArrayValueEq
            | MirCollectionOp::ArrayValueNotEq
    )
}

impl Validator<'_, '_> {
    pub(super) fn validate_array_unary_elementwise(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(operand_ty) = first_arg_ty else {
            return;
        };
        let Some(kind) = self.elementwise_collection_kind(operand_ty) else {
            self.error(span, "elementwise operand is not a lista, queue, or stack");
            return;
        };
        let Some(result_kind) = self.elementwise_collection_kind(call.return_ty) else {
            self.error(span, "elementwise result is not a lista, queue, or stack");
            return;
        };
        if result_kind != kind {
            self.error(span, "elementwise result must preserve the collection kind");
        }
        let (Some(element), Some(result_element)) = (
            self.collection_element_ty(operand_ty),
            self.collection_element_ty(call.return_ty),
        ) else {
            return;
        };
        self.require_assignable(
            element,
            result_element,
            span,
            "elementwise result element type mismatch",
        );
    }

    pub(super) fn validate_array_binary_elementwise(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: MirCollectionOp,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(left_ty) = first_arg_ty else {
            return;
        };
        let Some(right) = call.args.get(1) else {
            return;
        };
        let Some(right_ty) = self.validate_operand(scope, right, span) else {
            return;
        };
        let left_kind = self.elementwise_collection_kind(left_ty);
        let right_kind = self.elementwise_collection_kind(right_ty);
        let Some((collection_kind, collection_element)) =
            self.resolve_elementwise_baseline(left_ty, left_kind, right_ty, right_kind, span)
        else {
            return;
        };
        let Some(result_kind) = self.elementwise_collection_kind(call.return_ty) else {
            self.error(span, "elementwise result is not a lista, queue, or stack");
            return;
        };
        if result_kind != collection_kind {
            self.error(span, "elementwise result must preserve the collection kind");
        }
        let Some(result_element) = self.collection_element_ty(call.return_ty) else {
            return;
        };
        let flows = elementwise_op_flows_to_result(op);
        self.validate_elementwise_peer(
            (&call.args[0], left_ty, left_kind),
            (right, right_ty, right_kind),
            collection_element,
            result_element,
            flows,
            span,
        );
        if flows {
            self.require_assignable(
                collection_element,
                result_element,
                span,
                "elementwise result element type mismatch",
            );
        }
    }

    fn resolve_elementwise_baseline(
        &mut self,
        left_ty: MirType,
        left_kind: Option<ElementwiseCollectionKind>,
        right_ty: MirType,
        right_kind: Option<ElementwiseCollectionKind>,
        span: Span,
    ) -> Option<(ElementwiseCollectionKind, MirType)> {
        // A non-collection peer can appear on either side. When both are collections,
        // the left supplies the element baseline and both must have the same storage
        // family below. No equal-length or capacity relationship is checked here.
        match (left_kind, right_kind) {
            (Some(kind), _) => Some((kind, self.collection_element_ty(left_ty)?)),
            (None, Some(kind)) => Some((kind, self.collection_element_ty(right_ty)?)),
            (None, None) => {
                self.error(span, "elementwise operands need a lista, queue, or stack");
                None
            }
        }
    }

    fn validate_elementwise_peer(
        &mut self,
        left: (&MirOperand, MirType, Option<ElementwiseCollectionKind>),
        right: (&MirOperand, MirType, Option<ElementwiseCollectionKind>),
        collection_element: MirType,
        result_element: MirType,
        flows: bool,
        span: Span,
    ) {
        match (left.2, right.2) {
            (Some(left_kind), Some(right_kind)) => {
                if left_kind != right_kind {
                    self.error(
                        span,
                        "elementwise operands must preserve one collection kind",
                    );
                }
                let Some(right_element) = self.collection_element_ty(right.1) else {
                    return;
                };
                self.require_assignable(
                    right_element,
                    collection_element,
                    span,
                    "elementwise collection element types differ",
                );
            }
            (Some(_), None) if flows => self.require_assignable_or_fitting_constant(
                right.0,
                right.1,
                result_element,
                span,
                "elementwise scalar type mismatch",
            ),
            (None, Some(_)) if flows => self.require_assignable_or_fitting_constant(
                left.0,
                left.1,
                result_element,
                span,
                "elementwise scalar type mismatch",
            ),
            // `(None, None)` already returned above.
            (Some(_), None) | (None, _) => {}
        }
    }
}
