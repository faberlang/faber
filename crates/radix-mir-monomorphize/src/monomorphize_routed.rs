//! Finalization of retained runtime-call type evidence.

use super::*;

impl ShapeFinalizer<'_> {
    pub(super) fn finalize_runtime_call(
        &mut self,
        call: &mut MirRuntimeCall,
        statement_span: Span,
    ) -> bool {
        if !self.finalize_type_in_place(&mut call.return_ty) {
            return false;
        }
        if let MirIntrinsic::RoutedContraction(contract) = &mut call.intrinsic {
            if !super::super::routed_contract_types(contract, |ty| {
                let mut ty = MirType::semantic(ty);
                self.finalize_type_in_place(&mut ty)
                    .then_some(ty.semantic_id())
            }) {
                return false;
            }
            if !super::super::routed_contract_extents(contract, self.types) {
                self.errors.push(MirError::validation(
                    statement_span,
                    "invalid or unresolved routed contraction extent",
                ));
                return false;
            }
            return true;
        }
        if let MirIntrinsic::ScaledContraction(contract) = &mut call.intrinsic {
            return super::scaled_contract_types(contract, |ty| {
                let mut ty = MirType::semantic(ty);
                self.finalize_type_in_place(&mut ty)
                    .then_some(ty.semantic_id())
            });
        }
        if let MirIntrinsic::Convert(conversion) = &mut call.intrinsic {
            self.finalize_type_in_place(&mut conversion.source_ty)
                && self.finalize_type_in_place(&mut conversion.target_ty)
        } else if let MirIntrinsic::ThreadReduce(filum) = &mut call.intrinsic {
            self.finalize_filum_reduce(call.return_ty, filum, statement_span)
        } else {
            true
        }
    }
}
