//! Exact 128-bit intermediate widening checks for plain integer trees on C.

use super::ModularMode;
use crate::Emitter;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::exact_int_envelope::{
    EnvelopeAnalysis, analyze_exact_int_envelope, range_exceeds_exact_64_cap, wide_int_not_yet,
};
use radix_codegen_shared::unsupported::Target;
use radix_hir::{HirBinOp, HirExpression, HirUnOp};
use radix_types::NumericWidth;

impl Emitter<'_> {
    /// Decide whether a plain integer binary expression needs unchecked-cap `faber_i128`
    /// evaluation (`ModularMode::ExactWide`) or must fail closed with `E1765` because an
    /// intermediate exceeds signed 128-bit range.
    pub(super) fn plain_wide_exact_binary(
        &self,
        op: HirBinOp,
        left: &HirExpression,
        right: &HirExpression,
    ) -> Result<bool, CodegenError> {
        if self.modular_mode != ModularMode::Plain
            || self.has_modular_origin(left)
            || self.has_modular_origin(right)
            || self.has_wide_inferred_origin(left)
            || self.has_wide_inferred_origin(right)
        {
            return Ok(false);
        }
        let is_arith = matches!(
            op,
            HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::Div
                | HirBinOp::Mod
                | HirBinOp::Shl
                | HirBinOp::Shr
                | HirBinOp::BitAnd
                | HirBinOp::BitOr
                | HirBinOp::BitXor
        );
        let is_consumer = matches!(
            op,
            HirBinOp::TrueDiv
                | HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::Eq
                | HirBinOp::NotEq
                | HirBinOp::StrictEq
                | HirBinOp::StrictNotEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
                | HirBinOp::FuzzyEq
                | HirBinOp::FuzzyNotEq
        );
        if !is_arith && !is_consumer {
            return Ok(false);
        }
        let left_env = analyze_exact_int_envelope(left, self.types);
        let right_env = analyze_exact_int_envelope(right, self.types);
        if let Some(width) = left_env.exceeds_i128_width() {
            return Err(wide_int_not_yet(Target::HirC, width));
        }
        if let Some(width) = right_env.exceeds_i128_width() {
            return Err(wide_int_not_yet(Target::HirC, width));
        }
        let child_exceeds =
            left_env.may_exceed_exact_64_cap() || right_env.may_exceed_exact_64_cap();
        if !is_arith {
            return Ok(child_exceeds);
        }
        let (EnvelopeAnalysis::Bounded(l), EnvelopeAnalysis::Bounded(r)) = (left_env, right_env)
        else {
            return Ok(child_exceeds);
        };
        let combined = match op {
            HirBinOp::Add => l.value.add(&r.value),
            HirBinOp::Sub => l.value.sub(&r.value),
            HirBinOp::Mul => match l.value.mul(&r.value) {
                Some(v) => v,
                None => {
                    return Err(wide_int_not_yet(
                        Target::HirC,
                        NumericWidth::SignedBits(256),
                    ));
                }
            },
            HirBinOp::Div => l.value.floor_div(&r.value),
            HirBinOp::Mod => l.value.floor_rem(&r.value),
            HirBinOp::Shl => match l.value.shl(&r.value) {
                Some(v) => v,
                None => {
                    return Err(wide_int_not_yet(
                        Target::HirC,
                        NumericWidth::SignedBits(256),
                    ));
                }
            },
            HirBinOp::Shr => l.value.shr(),
            HirBinOp::BitAnd => l.value.bit_and(&r.value),
            HirBinOp::BitOr | HirBinOp::BitXor => l.value.hull(&r.value),
            _ => return Ok(child_exceeds),
        };
        Ok(child_exceeds || range_exceeds_exact_64_cap(&combined))
    }

    /// Decide whether a plain integer unary `-`/`∼` needs `ModularMode::ExactWide`
    /// or must fail closed with `E1765`.
    pub(super) fn plain_wide_exact_unary(
        &self,
        op: HirUnOp,
        operand: &HirExpression,
    ) -> Result<bool, CodegenError> {
        if self.modular_mode != ModularMode::Plain
            || !matches!(op, HirUnOp::Neg | HirUnOp::BitNot)
            || self.has_modular_origin(operand)
            || self.has_wide_inferred_origin(operand)
        {
            return Ok(false);
        }
        let analysis = analyze_exact_int_envelope(operand, self.types);
        if let Some(width) = analysis.exceeds_i128_width() {
            return Err(wide_int_not_yet(Target::HirC, width));
        }
        let EnvelopeAnalysis::Bounded(env) = analysis else {
            return Ok(false);
        };
        let result = if op == HirUnOp::Neg {
            env.value.neg()
        } else {
            env.value.bit_not()
        };
        Ok(env.exceeds_exact_64_cap() || range_exceeds_exact_64_cap(&result))
    }
}
