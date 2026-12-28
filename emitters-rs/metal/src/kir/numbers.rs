//! Integer types and explicit carrier operations for the MSL KIR printer.
//!
//! Numeric policy and carrier selection have already been expanded by KIR
//! legalization. The printer only renders the resulting typed operations.

use super::*;

impl Ty {
    /// The width in bits and signedness of an integer type.
    const fn integer_shape(self) -> Option<(u32, bool)> {
        match self {
            Self::I8 => Some((8, true)),
            Self::I16 => Some((16, true)),
            Self::I32 => Some((32, true)),
            Self::I64 => Some((64, true)),
            Self::U8 => Some((8, false)),
            Self::U16 => Some((16, false)),
            Self::U32 => Some((32, false)),
            Self::U64 => Some((64, false)),
            _ => None,
        }
    }

    /// The least and greatest value of an integer type.
    pub(super) fn bounds(self) -> Option<(i128, i128)> {
        let (bits, signed) = self.integer_shape()?;
        Some(if signed {
            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
        } else {
            (0, (1i128 << bits) - 1)
        })
    }

    /// Whether every value of `self` is a value of `to`.
    pub(super) fn fits_in(self, to: Self) -> bool {
        if self == to {
            return true;
        }
        match (self.bounds(), to.bounds()) {
            (Some((low, high)), Some((to_low, to_high))) => to_low <= low && high <= to_high,
            _ => false,
        }
    }

    /// An integer type narrower than 32 bits: arithmetic never runs on one.
    const fn is_narrow(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::U8 | Self::U16)
    }
}

/// A printed expression and its type.
pub(super) type Typed = (String, Ty);

/// An MSL integer literal of `ty` holding `value`.
pub(super) fn literal(value: i128, ty: Ty) -> String {
    match ty {
        Ty::I64 if value == i128::from(i64::MIN) => "(-9223372036854775807l - 1l)".to_owned(),
        Ty::I64 if value < 0 => format!("({value}l)"),
        Ty::I64 => format!("{value}l"),
        Ty::U64 => format!("{value}ul"),
        Ty::U32 => format!("{value}u"),
        _ if value < 0 => format!("({value})"),
        _ => value.to_string(),
    }
}

impl KernelPrinter<'_> {
    /// Assert that a non-arithmetic expression already has legalized integer
    /// operands of one carrier; this printer does not choose or widen one.
    pub(super) fn unify_integers(
        a: Typed,
        b: Typed,
        what: &str,
    ) -> Result<(String, String, Ty), PrintError> {
        let (a, a_ty) = a;
        let (b, b_ty) = b;
        if a_ty != b_ty || a_ty.is_narrow() {
            return Err(internal(format!(
                "{what} operands were not legalized to one integer carrier: {} and {}",
                a_ty.name(),
                b_ty.name()
            )));
        }
        Ok((a, b, a_ty))
    }

    /// `Shr` and `WrapShl` at the left operand's own width: a shift by the
    /// width or more gives zeros (an unsigned or left shift) or the sign (a
    /// signed right shift), where the target's shift would be undefined. The
    /// count's type does not matter and is not unified with the operand's. A
    /// negative count is a fault in KIR, which the lane lowering writes ahead
    /// of the shift, so it is only kept defined here (it reads as a count
    /// past every width). A narrow operand, and any operand of `WrapShl`
    /// (the 64-bit ring), widens exactly to a 64-bit word first.
    pub(super) fn shift(op: ArithOp, a: Typed, b: Typed) -> Result<Typed, PrintError> {
        let (a, ty) =
            if a.1.is_narrow() || (op == ArithOp::WrapShl && !matches!(a.1, Ty::I64 | Ty::U64)) {
                (format!("(long){}", a.0), Ty::I64)
            } else {
                a
            };
        let b = b.0;
        let (width, signed) = ty
            .integer_shape()
            .ok_or_else(|| not_yet("a shift of this type"))?;
        let unsigned = if width == 64 { "ulong" } else { "uint" };
        let last = width - 1;
        let count = format!("((ulong){b})");
        let text = if op == ArithOp::Shr && signed {
            format!("({a} >> min({count}, {last}ul))")
        } else {
            let symbol = if op == ArithOp::Shr { ">>" } else { "<<" };
            // A left shift runs on the unsigned word: shifting a signed value
            // past its sign bit is undefined in MSL.
            let shifted = if op == ArithOp::WrapShl && signed {
                format!("({})(({unsigned}){a} << ({count} & {last}ul))", ty.msl())
            } else {
                format!("({a} {symbol} ({count} & {last}ul))")
            };
            format!(
                "({count} >= {width}ul ? ({}){}{suffix} : {shifted})",
                ty.msl(),
                0,
                suffix = if width == 64 { "ul" } else { "u" }
            )
        };
        Ok((text, ty))
    }

    /// `WrapAdd`, `WrapSub` and `WrapMul` over 64-bit operands: the ring
    /// operations of a modular word. The operation runs on the unsigned
    /// 64-bit word, where overflow is defined (a signed overflow is not in
    /// MSL), and the result is read back as the operands' type, so the value
    /// is the two's-complement residue modulo 2^64.
    pub(super) fn ring(op: ArithOp, a: Typed, b: Typed) -> Result<Typed, PrintError> {
        let (a, b, ty) = Self::unify_integers(a, b, op.name())?;
        // A narrower type widens to the signed 64-bit word the ring is in.
        let (a, b, ty) = if matches!(ty, Ty::I64 | Ty::U64) {
            (a, b, ty)
        } else {
            (format!("(long){a}"), format!("(long){b}"), Ty::I64)
        };
        let symbol = match op {
            ArithOp::WrapAdd => "+",
            ArithOp::WrapSub => "-",
            _ => "*",
        };
        Ok((
            format!("(({})((ulong){a} {symbol} (ulong){b}))", ty.msl()),
            ty,
        ))
    }

    /// An `f32` truncated toward zero into the integer type `to`, saturating:
    /// a NaN is zero, a value at or past a bound is that bound. The limits as
    /// floats are exact (the bounds' powers of two), so the test is exact.
    pub(super) fn saturating_float_to_integer(
        &mut self,
        value: String,
        to: Ty,
    ) -> Result<Typed, PrintError> {
        if to == Ty::I32 {
            self.helpers.insert(Helper::SaturatingFloatToI32);
            return Ok((format!("kir_sat_f2i32({value})"), to));
        }
        let (low, high) = to
            .bounds()
            .ok_or_else(|| internal("an integer type with no bounds"))?;
        self.helpers.insert(Helper::SaturatingFloatToInt);
        let float = |value: i128| format!("({:?}f)", value as f32);
        let cast = to.msl();
        Ok((
            format!(
                "kir_sat_f2i<{cast}>({value}, {}, {}, ({cast}){}, ({cast}){})",
                float(low),
                float(high + 1),
                literal(low, to),
                literal(high, to),
            ),
            to,
        ))
    }

    /// `a op b` where exactly one side is a `u64` and the other is another
    /// integer type, exact: a negative signed operand is below every `u64`,
    /// and otherwise the two compare as unsigned 64-bit values.
    pub(super) fn compare_u64_mixed(op: CompareOp, a: Typed, b: Typed) -> Typed {
        let swapped = b.1 == Ty::U64;
        let (unsigned, other) = if swapped { (b, a) } else { (a, b) };
        let compared = if swapped {
            format!("((ulong){} {} {})", other.0, op.symbol(), unsigned.0)
        } else {
            format!("({} {} (ulong){})", unsigned.0, op.symbol(), other.0)
        };
        if !matches!(other.1, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64) {
            // Every value of the other side is a `u64`.
            return (compared, Ty::Bool);
        }
        // What a negative signed operand makes of the comparison: the
        // unsigned side is the greater.
        let unsigned_greater = match op {
            CompareOp::Eq => false,
            CompareOp::Ne => true,
            CompareOp::Lt | CompareOp::Le => swapped,
            CompareOp::Gt | CompareOp::Ge => !swapped,
        };
        (
            format!("(({} < 0) ? {unsigned_greater} : {compared})", other.0),
            Ty::Bool,
        )
    }

    /// Whether a value of type `from` may be assigned to a variable of type
    /// `to`: the same type, or an integer whose every value fits.
    pub(super) fn assignable(from: Ty, to: Ty) -> bool {
        from == to || (from.is_integer() && to.is_integer() && from.fits_in(to))
    }

    /// Write an already-legalized value into its destination cell.
    pub(super) fn store_cell(
        &mut self,
        place: &str,
        (value, ty): Typed,
        elem: Ty,
    ) -> Result<(), PrintError> {
        match (ty, elem) {
            (Ty::F32, Ty::F16) => {
                self.line(&format!("{place} = half({value});"));
                Ok(())
            }
            (Ty::F32, Ty::Bf16) => {
                self.helpers.insert(Helper::Bfloat16);
                self.line(&format!(
                    "{place} = as_type<bfloat>(kir_f32_to_bf16_rne({value}));"
                ));
                Ok(())
            }
            (from, to) if from.is_integer() && to.is_integer() => {
                self.line(&format!("{place} = ({}){value};", to.msl()));
                Ok(())
            }
            (from, to) if from == to => {
                self.line(&format!("{place} = {value};"));
                Ok(())
            }
            (from, to) => Err(internal(format!(
                "a store of {} to a {} element",
                from.name(),
                to.name()
            ))),
        }
    }

    /// Render an already-legalized integer conversion as an MSL cast.
    pub(super) fn convert_integer(
        &self,
        (value, from): Typed,
        to: Ty,
    ) -> Result<Typed, PrintError> {
        if !from.is_integer() || !to.is_integer() {
            return Err(internal(
                "a non-integer passed to the integer conversion printer",
            ));
        }
        Ok((format!("(({}){value})", to.msl()), to))
    }
}
