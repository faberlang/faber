//! Dynamic scalar boxing, unboxing and narrowing: the `value` carrier in and out of the
//! runtime scalar boxes, and the text-to-`ascii` narrowing of an unboxed text payload.

use cranelift_codegen::ir::BlockArg;

use super::*;

impl FunctionLower<'_, '_> {
    /// Box a supported scalar with its runtime payload tag; boxing has no conversion failure flag.
    ///
    /// The admitted source category supplies the tag even when carriers coincide, such as text
    /// and character handles. Missing runtime imports/results return `Decline`.
    pub(super) fn box_numeric_scalar(
        &mut self,
        plan: Plan,
        value: Value,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let rep = match plan.source.bare_float() {
                Num::Int(_) => Rep::Int,
                Num::Float(_) => Rep::Float,
                Num::Bool => Rep::Bool,
                Num::Char => Rep::Char,
                _ => Rep::Text,
            };
            (self.wrap_some(value, rep)?, None)
        })
    }

    /// Extract a scalar box payload and report a tag mismatch, using zero bits for absent boxes.
    ///
    /// Float targets additionally accept an integer payload and widen it numerically. Integer,
    /// boolean, and text targets require their own tag; there is no parse or recursive conversion.
    /// The plan must restrict `target` to these categories. Runtime emission failures decline.
    pub(super) fn unbox_numeric_scalar(
        &mut self,
        value: Value,
        target: Num,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let (tag, rep, failure) = match target {
                Num::Int(_) => (
                    abi::TAG_INT,
                    Rep::Int,
                    Failure::conversion("Failed", "valor", "numerus"),
                ),
                Num::Float(_) => (
                    abi::TAG_FLOAT,
                    Rep::Float,
                    Failure::conversion("Failed", "valor", "fractus"),
                ),
                Num::Bool => (
                    abi::TAG_BOOL,
                    Rep::Bool,
                    Failure::conversion("Failed", "valor", "bivalens"),
                ),
                _ => (
                    abi::TAG_TEXT,
                    Rep::Text,
                    Failure::conversion("Failed", "valor", "textus"),
                ),
            };
            let wanted = self.builder.ins().iconst(types::I32, tag);
            let has = self
                .call_runtime(&abi::UNION_HAS_TAG, &[value, wanted])?
                .ok_or_else(|| Decline::new("tag test result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let bits = self
                .call_runtime(&abi::OPT_BITS_OR, &[value, zero])?
                .ok_or_else(|| Decline::new("payload result"))?;
            let mut extracted = self.element_value(bits, rep);
            let mut has = has;
            if rep == Rep::Int {
                let unsigned_tag = self.builder.ins().iconst(types::I32, abi::TAG_U64);
                let is_unsigned = self
                    .call_runtime(&abi::UNION_HAS_TAG, &[value, unsigned_tag])?
                    .ok_or_else(|| Decline::new("tag test result"))?;
                let fits = self
                    .builder
                    .ins()
                    .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, bits, 0);
                let fits_unsigned = self.builder.ins().band(is_unsigned, fits);
                has = self.builder.ins().bor(has, fits_unsigned);
            }
            // A float also takes an integer payload, widened.
            if rep == Rep::Float {
                let int_tag = self.builder.ins().iconst(types::I32, abi::TAG_INT);
                let is_int = self
                    .call_runtime(&abi::UNION_HAS_TAG, &[value, int_tag])?
                    .ok_or_else(|| Decline::new("tag test result"))?;
                let widened = self.builder.ins().fcvt_from_sint(types::F64, bits);
                extracted = self.builder.ins().select(is_int, widened, extracted);
                has = self.builder.ins().bor(has, is_int);
            }
            let one = self.builder.ins().iconst(types::I8, 1);
            let mut failed = self.builder.ins().bxor(has, one);
            if let Num::Int(kind) = target {
                let below = if kind.low == i64::MIN {
                    None
                } else {
                    let low = self.builder.ins().iconst(types::I64, kind.low);
                    Some(self.builder.ins().icmp(IntCC::SignedLessThan, bits, low))
                };
                let above = if kind.high == i64::MAX {
                    None
                } else {
                    let high = self.builder.ins().iconst(types::I64, kind.high);
                    Some(
                        self.builder
                            .ins()
                            .icmp(IntCC::SignedGreaterThan, bits, high),
                    )
                };
                let outside = match (below, above) {
                    (Some(below), Some(above)) => self.builder.ins().bor(below, above),
                    (Some(flag), None) | (None, Some(flag)) => flag,
                    (None, None) => self.builder.ins().iconst(types::I8, 0),
                };
                let range_failure = self.builder.ins().band(has, outside);
                failed = self.builder.ins().bor(failed, range_failure);
            }
            (extracted, Some((failed, failure)))
        })
    }

    /// Narrow an unboxed dynamic text payload to `ascii`, failing on a non-ASCII payload.
    ///
    /// A payload under the wrong tag stays a failure; a text-tagged payload is a valid handle for
    /// `TEXT_ASCII` only when the runtime confirms every byte is ASCII. Missing runtime results
    /// and a text unboxing without a tag check decline.
    pub(super) fn narrow_unboxed_text_to_ascii(
        &mut self,
        unboxed: (Value, Option<(Value, Failure)>),
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        let (extracted, failed) = unboxed;
        let (wrong_tag, _) =
            failed.ok_or_else(|| Decline::new("dynamic text without a tag check"))?;
        // Only a text-tagged payload is a valid handle for TEXT_ASCII.
        let check = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.append_block_param(done, types::I64);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder
            .ins()
            .brif(wrong_tag, done, &[BlockArg::Value(zero)], check, &[]);
        self.builder.switch_to_block(check);
        let narrowed = self
            .call_runtime(&abi::TEXT_ASCII, &[extracted])?
            .ok_or_else(|| Decline::new("value ascii result"))?;
        self.builder.ins().jump(done, &[BlockArg::Value(narrowed)]);
        self.builder.switch_to_block(done);
        let narrowed = self.builder.block_params(done)[0];
        let invalid = self.builder.ins().icmp(IntCC::Equal, narrowed, zero);
        Ok((
            narrowed,
            Some((
                invalid,
                Failure::conversion(
                    "Failed",
                    primitive_site_name(Primitive::Value)?,
                    primitive_site_name(Primitive::Ascii)?,
                ),
            )),
        ))
    }
}
