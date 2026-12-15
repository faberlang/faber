//! Host Cranelift lowering for `MirCollectionOp::TensorTopk`.

use crate::abi;
use crate::lower::{
    Decline, FunctionLower, Lowered, MirOperand, MirPlace, MirRuntimeCall, Rep, Type, resolve,
};

impl FunctionLower<'_, '_> {
    /// Lower `TensorTopk(receiver, k, axis, descending)` to the dedicated host
    /// pair-returning bridge returning `[values_tensor, indices_tensor]`.
    pub(in crate::lower) fn tensor_topk(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let [receiver, k, axis, descending] = args else {
            return Err(Decline::new("tensor topk arity"));
        };
        let (handle, receiver_rep) = self.scalar(receiver)?;
        if receiver_rep != Rep::Tensor {
            return Err(Decline::new("tensor topk receiver"));
        }
        // Verify result is a two-element tuple of tensors.
        let ret_ty = resolve(self.state.input.types, call.return_ty.semantic_id());
        let Type::Tuple(items) = ret_ty else {
            return Err(Decline::new("tensor topk result type"));
        };
        if items.len() != 2
            || !matches!(
                resolve(self.state.input.types, items[0]),
                Type::Tensor(_, _)
            )
            || !matches!(
                resolve(self.state.input.types, items[1]),
                Type::Tensor(_, _)
            )
        {
            return Err(Decline::new("tensor topk result pair"));
        }
        let (k_val, k_rep) = self.scalar(k)?;
        let k_i64 = self.integer_index_for_operand(k, k_val, k_rep)?;
        let (axis_val, axis_rep) = self.scalar(axis)?;
        let axis_i64 = self.integer_index_for_operand(axis, axis_val, axis_rep)?;
        let (desc_val, desc_rep) = self.scalar(descending)?;
        if desc_rep != Rep::Bool {
            return Err(Decline::new("tensor topk direction"));
        }
        let result = self.call_runtime(
            &abi::device::TENSOR_TOPK,
            &[handle, k_i64, axis_i64, desc_val],
        )?;
        self.finish_collection(destination, (result, Rep::Tuple))
    }
}
