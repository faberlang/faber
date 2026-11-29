//! Conversation (`conversation`, la `sermo`) runtime-call validation for MIR.
//!
//! Checks arity, nominal conversation/view handle ownership, resource-id kind
//! operands, storage-release slot requirements, and result type categories.

use super::super::{FunctionScope, Validator};
use crate::{MirOperand, MirRuntimeCall, MirSermoOp, MirType};
use radix_lexer::Span;
use radix_types::{Primitive, Type};

fn sermo_expected_args(op: &MirSermoOp) -> usize {
    match op {
        MirSermoOp::ResourceId | MirSermoOp::Send => 2,
        MirSermoOp::ReleaseStorage
        | MirSermoOp::ResourceIdFailed
        | MirSermoOp::ResourceIdError
        | MirSermoOp::ViewMeus
        | MirSermoOp::ViewTuus
        | MirSermoOp::Flush
        | MirSermoOp::Finish
        | MirSermoOp::Close
        | MirSermoOp::CloseFailed
        | MirSermoOp::CloseError
        | MirSermoOp::Receive { .. }
        | MirSermoOp::Cursor { .. }
        | MirSermoOp::DrainCursor => 1,
    }
}

impl Validator<'_, '_> {
    /// Match a direct or applied struct handle against the canonical definition, if known.
    ///
    /// An absent definition never establishes a match: a validation context without lowering's
    /// declaration metadata cannot certify an opaque conversation receiver. Aliases are peeled
    /// around the receiver and an applied base; generic arguments are not compared. This is a
    /// nominal owner check, not a frame-type or access-mode proof. Alias chains must terminate:
    /// these loops have no cycle detection.
    fn sermo_receiver_matches(&self, ty: MirType, expected: Option<radix_hir::DefId>) -> bool {
        let Some(expected) = expected else {
            return false;
        };
        let mut receiver = ty.semantic_id();
        while let Type::Alias(_, inner) = self.context.types.get(receiver) {
            receiver = *inner;
        }
        match self.context.types.get(receiver) {
            Type::Struct(def) => *def == expected,
            Type::Applied(base, _) => {
                let mut base = *base;
                while let Type::Alias(_, inner) = self.context.types.get(base) {
                    base = *inner;
                }
                matches!(self.context.types.get(base), Type::Struct(def) if *def == expected)
            }
            _ => false,
        }
    }

    /// Check conversation arities, nominal receivers, and represented storage/result constraints.
    ///
    /// Handle-taking operations must receive the corresponding conversation/view struct; finish
    /// accepts either view. Resource-id lookup also requires a text kind operand. Storage release
    /// requires a temporary or an unprojected place and a `vacuum` result. Drain additionally
    /// requires a cursor/async-cursor receiver and an array result whose element can receive cursor
    /// elements. Receive accepts either `Option` or `Union` without proving its frame members.
    /// Send's payload type and the generic arguments of returned views/cursors are not compared
    /// with the receiver's frame types here. No resources are opened or released.
    pub(crate) fn validate_sermo_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: &MirSermoOp,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_arg_count(
            call.args.len(),
            sermo_expected_args(op),
            span,
            "sermo runtime call",
        );
        let receiver_ty = call
            .args
            .first()
            .and_then(|receiver| self.validate_operand(scope, receiver, span));
        if let Some(receiver_ty) = receiver_ty {
            self.validate_sermo_receiver(op, receiver_ty, span);
        }
        if matches!(op, MirSermoOp::ResourceId)
            && let Some(kind_ty) = call
                .args
                .get(1)
                .and_then(|kind| self.validate_operand(scope, kind, span))
        {
            self.require_exact(
                kind_ty,
                self.primitive(Primitive::Textus),
                span,
                "sermo resource id kind is not textus",
            );
        }
        self.validate_sermo_result(op, receiver_ty, call, span);
    }

    fn validate_sermo_receiver(&mut self, op: &MirSermoOp, receiver_ty: MirType, span: Span) {
        let receiver_matches = match op {
            MirSermoOp::ViewMeus
            | MirSermoOp::ViewTuus
            | MirSermoOp::Close
            | MirSermoOp::CloseFailed
            | MirSermoOp::CloseError
            | MirSermoOp::ResourceId
            | MirSermoOp::ResourceIdFailed
            | MirSermoOp::ResourceIdError => {
                self.sermo_receiver_matches(receiver_ty, self.context.sermo_def)
            }
            MirSermoOp::Send | MirSermoOp::Flush => {
                self.sermo_receiver_matches(receiver_ty, self.context.meus_def)
            }
            MirSermoOp::Finish => {
                self.sermo_receiver_matches(receiver_ty, self.context.meus_def)
                    || self.sermo_receiver_matches(receiver_ty, self.context.tuus_def)
            }
            MirSermoOp::Receive { .. } | MirSermoOp::Cursor { .. } => {
                self.sermo_receiver_matches(receiver_ty, self.context.tuus_def)
            }
            MirSermoOp::ReleaseStorage | MirSermoOp::DrainCursor => true,
        };
        if !receiver_matches {
            self.error(
                span,
                "sermo operation receiver type does not match its owner",
            );
        }
    }

    fn validate_sermo_result(
        &mut self,
        op: &MirSermoOp,
        receiver_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        match op {
            MirSermoOp::ReleaseStorage => self.validate_sermo_release_storage(call, span),
            MirSermoOp::ResourceId => self.require_exact(
                call.return_ty,
                self.primitive(Primitive::Numerus),
                span,
                "sermo resource id result is not numerus",
            ),
            MirSermoOp::ResourceIdFailed => self.require_exact(
                call.return_ty,
                self.primitive(Primitive::Bivalens),
                span,
                "sermo resource id failed result is not bivalens",
            ),
            MirSermoOp::ResourceIdError => self.require_exact(
                call.return_ty,
                self.primitive(Primitive::Textus),
                span,
                "sermo resource id error result is not textus",
            ),
            MirSermoOp::ViewMeus | MirSermoOp::ViewTuus => {
                if !call.args.is_empty()
                    && !matches!(self.type_kind(call.return_ty), Type::Applied(_, _))
                {
                    self.error(
                        span,
                        "sermo directional view result is not applied view type",
                    );
                }
            }
            MirSermoOp::Send | MirSermoOp::Flush => self.require_exact(
                call.return_ty,
                self.primitive(Primitive::Vacuum),
                span,
                "sermo send result is not vacuum",
            ),
            MirSermoOp::Finish => {
                if !matches!(self.type_kind(call.return_ty), Type::Enum(_)) {
                    self.error(span, "sermo finish result is not status enum");
                }
            }
            MirSermoOp::Close | MirSermoOp::CloseFailed => self.require_exact(
                call.return_ty,
                self.primitive(Primitive::Bivalens),
                span,
                "sermo close result is not bivalens",
            ),
            MirSermoOp::CloseError => self.require_exact(
                call.return_ty,
                self.primitive(Primitive::Textus),
                span,
                "sermo close error is not textus",
            ),
            MirSermoOp::Receive { .. } => {
                if !matches!(
                    self.type_kind(call.return_ty),
                    Type::Option(_) | Type::Union(_)
                ) {
                    self.error(span, "sermo receive result is not optional frame");
                }
            }
            MirSermoOp::Cursor { .. } => {
                if !matches!(self.type_kind(call.return_ty), Type::Cursor(_)) {
                    self.error(span, "sermo cursor result is not cursor");
                }
            }
            MirSermoOp::DrainCursor => {
                self.validate_sermo_drain_cursor(receiver_ty, call.return_ty, span);
            }
        }
    }

    fn validate_sermo_release_storage(&mut self, call: &MirRuntimeCall, span: Span) {
        if !matches!(call.args.first(), Some(MirOperand::Temp(_)))
            && !matches!(call.args.first(), Some(MirOperand::Place(place)) if place.projections.is_empty())
        {
            self.error(span, "sermo storage release requires an unprojected slot");
        }
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Vacuum),
            span,
            "sermo storage release result is not vacuum",
        );
    }

    fn validate_sermo_drain_cursor(
        &mut self,
        receiver_ty: Option<MirType>,
        return_ty: MirType,
        span: Span,
    ) {
        let Some(receiver_ty) = receiver_ty else {
            return;
        };
        let element = match self.type_kind(receiver_ty) {
            Type::Cursor(element) | Type::AsyncCursor(element, _) => *element,
            _ => {
                self.error(
                    span,
                    "sermo cursor drain receiver is not cursor or async cursor",
                );
                return;
            }
        };
        let Type::Array(result_element) = self.type_kind(return_ty) else {
            self.error(span, "sermo cursor drain result is not lista");
            return;
        };
        if !self.context.types.is_assignable(element, *result_element) {
            self.error(span, "sermo cursor drain element type mismatch");
        }
    }
}
