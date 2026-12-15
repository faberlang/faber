//! Instant-to-integer epoch conversion with destination bounds enforcement.

use super::*;

impl FunctionLower<'_, '_> {
    /// Read the epoch count in the instant precision's native unit and enforce
    /// the integer target's bounds before recovery.
    ///
    /// Stored nanos are pre-truncated, so the runtime division never rounds.
    /// Checking the signed `i64` epoch against `to` through `int_to_int` routes
    /// out-of-range narrow and unsigned targets into the conversion failure
    /// path before `finish_conversion` applies any recovery fallback.
    pub(super) fn convert_ins_int(
        &mut self,
        value: Value,
        to: IntKind,
        wide: bool,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        let epoch = self
            .call_runtime(&abi::INS_EPOCH, &[value])?
            .ok_or_else(|| Decline::new("instant epoch result"))?;
        let carrier = IntKind {
            policy: IntPolicy::Trap,
            width: NumericWidth::I64,
            low: i64::MIN,
            high: i64::MAX,
            ranged: false,
        };
        let (converted, failed) = self.int_to_int(carrier, to, epoch)?;
        let converted = if wide {
            self.widen(converted)
        } else {
            converted
        };
        let Some((flag, _)) = failed else {
            return Ok((converted, None));
        };
        let failure = Failure::conversion(
            "OutOfRange",
            primitive_site_name(Primitive::Instant)?,
            primitive_site_name(Primitive::Int)?,
        );
        Ok((converted, Some((flag, failure))))
    }
}
