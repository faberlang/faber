//! Host CLIF instruction selection wrapper for `MirIntrinsic::WordBit(WordBitOp)`.

use cranelift_codegen::ir::InstBuilder;
use cranelift_codegen::ir::condcodes::IntCC;
use radix_mir_clif_abi::word_bit::{
    emit_word_bit_ir, rotate_count_is_signed, word_bit_receiver_shape,
};
use radix_mir_core::{MirConstant, MirOperand, MirPlace, MirType};
use radix_runtime_contract::trap::text as trap_text;
use radix_types::WordBitOp;

use super::{Decline, FunctionLower, Lowered, Rep};

impl FunctionLower<'_, '_> {
    /// Lower `MirIntrinsic::WordBit(op)` on host CLIF.
    pub(super) fn word_bit_op(
        &mut self,
        destination: Option<&MirPlace>,
        op: WordBitOp,
        return_ty: MirType,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Err(Decline::new("word bit op without destination"));
        };
        let (recv_op, rot_op) = match (op, args) {
            (WordBitOp::Rotl | WordBitOp::Rotr, [recv, rot]) => (recv, Some(rot)),
            (
                WordBitOp::Clz
                | WordBitOp::Ctz
                | WordBitOp::Ones
                | WordBitOp::Bswap
                | WordBitOp::Reverse,
                [recv],
            ) => (recv, None),
            _ => return Err(Decline::new("word bit op arity")),
        };

        let recv_ty = self.operand_type(recv_op).unwrap_or(return_ty);
        let shape = word_bit_receiver_shape(self.state.input.types, recv_ty.semantic_id())
            .or_else(|| word_bit_receiver_shape(self.state.input.types, return_ty.semantic_id()))
            .ok_or_else(|| Decline::new("word bit receiver shape"))?;

        let (raw_value, recv_rep) = self.scalar(recv_op)?;
        if !matches!(recv_rep, Rep::Int | Rep::Bits(_)) {
            return Err(Decline::new("word bit receiver representation"));
        }

        let rot_val = if let Some(rot_op) = rot_op {
            let (k_val, k_rep) = self.scalar(rot_op)?;
            if k_rep != Rep::Int {
                return Err(Decline::new("word bit rotate count representation"));
            }
            let needs_neg_check = match self.operand_type(rot_op) {
                Ok(k_ty) => rotate_count_is_signed(self.state.input.types, k_ty.semantic_id()),
                Err(_) => matches!(rot_op, MirOperand::Constant(MirConstant::Int(n)) if *n < 0),
            };
            if needs_neg_check {
                let negative = self
                    .builder
                    .ins()
                    .icmp_imm_s(IntCC::SignedLessThan, k_val, 0);
                self.trap_if(negative, trap_text::NEGATIVE_SHIFT_COUNT)?;
            }
            Some(k_val)
        } else {
            None
        };

        let result = emit_word_bit_ir(&mut self.builder, op, shape, raw_value, rot_val);
        let result_rep = match shape.bits_width {
            Some(bw) => Rep::Bits(bw),
            None => Rep::Int,
        };
        self.define_result(destination, Some(result), result_rep)
    }
}

#[cfg(test)]
#[path = "word_bit_test.rs"]
mod tests;
