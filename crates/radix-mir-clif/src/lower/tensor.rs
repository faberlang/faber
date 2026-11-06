//! The axis witness needed to size a tensor allocated in a size-generic host helper.
//!
//! Other shape-size expressions remain unsupported here and are rejected by the capability
//! walk. The value is read from the bridge's runtime tensor extent, then adapted to the MIR
//! call's declared carrier. This module emits code only; the bridge owns tensor state.

use super::{
    Decline, FunctionLower, InstBuilder, Lowered, MirOperand, MirPlace, Rep, abi, rep_of, types,
};
use radix_mir::MirShapeExpr;

impl FunctionLower<'_, '_> {
    /// Lower the admitted `TensorAxis` form of a generic size witness.
    ///
    /// `expression` must select one tensor argument and axis; every other expression declines
    /// even when this method is called without the public capability pre-pass. The selected
    /// runtime extent is an integer from the bridge. MIR currently carries this size witness in
    /// either the integer or floating carrier, so conversion is limited to those representations.
    ///
    /// # Errors
    ///
    /// Returns `Decline` for another expression, missing destination/argument, a non-tensor
    /// operand, unsupported destination carrier, or a missing runtime result.
    pub(super) fn tensor_shape_size(
        &mut self,
        destination: Option<&MirPlace>,
        expression: &MirShapeExpr,
        args: &[MirOperand],
        return_ty: radix_mir::MirType,
    ) -> Lowered<()> {
        let MirShapeExpr::TensorAxis { argument, axis } = expression else {
            return Err(Decline::new("tensor shape size expression"));
        };
        let Some(destination) = destination else {
            return Err(Decline::new("tensor shape size without destination"));
        };
        let operand = args
            .get(*argument as usize)
            .ok_or_else(|| Decline::new("tensor shape size argument"))?;
        let (tensor, rep) = self.scalar(operand)?;
        if rep != Rep::Tensor {
            return Err(Decline::new("tensor shape size of a non-tensor"));
        }
        let axis = self.builder.ins().iconst(types::I32, i64::from(*axis));
        let extent = self
            .call_runtime(&abi::device::TENSOR_EXTENT, &[tensor, axis])?
            .ok_or_else(|| Decline::new("tensor shape size result"))?;
        let result_rep = rep_of(self.state.input.types, return_ty)?;
        let extent = match result_rep {
            Rep::Int => extent,
            Rep::Float => self.builder.ins().fcvt_from_sint(types::F64, extent),
            _ => return Err(Decline::new("tensor shape size result representation")),
        };
        self.define_result(destination, Some(extent), result_rep)
    }
}
