//! Integer typing and the numeric policy at a store for the LLVM KIR printer.
//!
//! KIR integers are exact in the ether: width limits apply only at a store or
//! a conversion. A sum, difference or product of two 32-bit integers prints at
//! `i64`, so the exact value is held. A 64-bit signed `+`, `-` or `*` reports
//! the signed word's overflow and takes the fatal arithmetic fault instead of
//! wrapping. Integer comparison and selection print at the operands' type when
//! both are the same 32-bit or 64-bit type, and at `i64` otherwise: the
//! operands are sign- or zero-extended first, so a narrow cell, a 32-bit lane
//! id and a 64-bit slot meet without losing a bit. A `u64` does not fit the
//! `i64` the operands widen to, so arithmetic and selection of a `u64` meet
//! only another `u64`; a comparison of a `u64` with another integer type is
//! exact (a negative signed operand is below every `u64`).
//!
//! A program that means a 32-bit index says so with a conversion to a 32-bit
//! type (`radix_kir::build::expr::index`): the conversion reduces the exact
//! value, and reducing each operand first is the same word, so the `+`, `-` and
//! `*` under it print on `i32`, where overflow wraps. That is the only place a
//! 32-bit sum or product is computed at 32 bits.
//!
//! A store into an integer cell applies the destination's policy:
//!
//! * a value whose type fits the cell is extended or kept;
//! * `Wrapping` truncates (the reduction modulo 2^W);
//! * `Saturating` clamps to the cell's range;
//! * `Trapping` writes the fatal arithmetic fault ([`FAULT_FATAL_ARITHMETIC`])
//!   and exits the thread when the value is outside the cell's range;
//! * `Plain` of a value that may not fit is refused by name, because only a
//!   trapping store has a fault to write.
//!
//! A float into a float cell narrows or widens to nearest; a trapping float
//! store, and a store across number families, are refused.

use super::{ArithOp, CompareOp, KernelPrinter, PrintError, Ty, internal, not_yet};
use radix_kir::{
    FAULT_FATAL_ARITHMETIC,
    ir::{StorePolicy as Policy, StorePolicyKind as PolicyKind},
};

impl Ty {
    /// The least and greatest value of an integer type.
    pub(super) fn bounds(self) -> Option<(i128, i128)> {
        if !self.is_integer() {
            return None;
        }
        let bits = self.bits();
        Some(if self.is_signed() {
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

/// An LLVM integer literal holding `value` (a bit pattern of up to 64 bits).
pub(super) fn literal(value: i128) -> String {
    // LLVM integers are sign-agnostic: a value above `i64::MAX` is its
    // two's-complement bit pattern.
    let bits = if value > i128::from(i64::MAX) {
        u64::try_from(value).map_or(0, |v| i64::from_ne_bytes(v.to_ne_bytes()))
    } else {
        i64::try_from(value).unwrap_or(0)
    };
    bits.to_string()
}

pub(super) type Typed = (String, Ty);

impl KernelPrinter<'_> {
    /// `value` of integer type `from` as integer type `to`: extended by
    /// `from`'s signedness, truncated, or unchanged at the same width.
    pub(super) fn int_cast(&mut self, value: &str, from: Ty, to: Ty) -> String {
        if from.bits() == to.bits() {
            return value.to_owned();
        }
        let instruction = if from.bits() > to.bits() {
            "trunc"
        } else if from.is_signed() {
            "sext"
        } else {
            "zext"
        };
        self.bind(
            &format!("{instruction} {} {value} to {}", from.llvm(), to.llvm()),
            to,
        )
        .0
    }

    /// Two integer operands as one type: unchanged when both are the same
    /// 32-bit or 64-bit type, otherwise both widened to `i64`.
    pub(super) fn unify_integers(
        &mut self,
        a: Typed,
        b: Typed,
        what: &str,
    ) -> Result<(String, String, Ty), PrintError> {
        let (a, a_ty) = a;
        let (b, b_ty) = b;
        if a_ty == b_ty && !a_ty.is_narrow() {
            return Ok((a, b, a_ty));
        }
        if a_ty == Ty::U64 || b_ty == Ty::U64 {
            return Err(not_yet(format!(
                "{what} between a u64 and {} (a u64 does not fit the i64 the operands widen to)",
                if a_ty == Ty::U64 { b_ty } else { a_ty }.name()
            )));
        }
        let a = self.int_cast(&a, a_ty, Ty::I64);
        let b = self.int_cast(&b, b_ty, Ty::I64);
        Ok((a, b, Ty::I64))
    }

    /// Two integer operands of an arithmetic operation whose exact result can
    /// leave the operands' type (`+`, `-`, `*`): the pair a 32-bit type
    /// shares is widened to `i64` as well, so the sum, difference or product
    /// is exact (up to the 64-bit word every integer value is held in) and a
    /// store or conversion into a narrower type decides what fits. A program
    /// that means a 32-bit index states it with a conversion (see
    /// `expr_reduced`).
    pub(super) fn unify_arithmetic(
        &mut self,
        a: Typed,
        b: Typed,
        what: &str,
    ) -> Result<(String, String, Ty), PrintError> {
        if a.1 == b.1 && matches!(a.1, Ty::I32 | Ty::U32) {
            let ty = a.1;
            let (a, b) = (
                self.int_cast(&a.0, ty, Ty::I64),
                self.int_cast(&b.0, ty, Ty::I64),
            );
            return Ok((a, b, Ty::I64));
        }
        self.unify_integers(a, b, what)
    }

    /// Whether the operand types alone can overflow a signed 64-bit word.
    pub(super) fn can_overflow_signed_64(op: ArithOp, a: Ty, b: Ty) -> bool {
        match op {
            ArithOp::Add | ArithOp::Sub => a == Ty::I64 || b == Ty::I64,
            ArithOp::Mul => a == Ty::I64 || b == Ty::I64 || (a == Ty::U32 && b == Ty::U32),
            _ => false,
        }
    }

    /// An exact 64-bit signed `+`, `-` or `*`: the result, or the fatal
    /// arithmetic fault when the operation leaves the signed word.
    pub(super) fn checked_signed_64(
        &mut self,
        op: ArithOp,
        a: &str,
        b: &str,
    ) -> Result<Typed, PrintError> {
        let name = match op {
            ArithOp::Add => "sadd",
            ArithOp::Sub => "ssub",
            _ => "smul",
        };
        self.module.declarations.insert(format!(
            "declare {{ i64, i1 }} @llvm.{name}.with.overflow.i64(i64, i64)"
        ));
        let pair = self.fresh("ov");
        self.line(&format!(
            "{pair} = call {{ i64, i1 }} @llvm.{name}.with.overflow.i64(i64 {a}, i64 {b})"
        ));
        let value = self.fresh("rv");
        self.line(&format!("{value} = extractvalue {{ i64, i1 }} {pair}, 0"));
        let overflow = self.fresh("rf");
        self.line(&format!(
            "{overflow} = extractvalue {{ i64, i1 }} {pair}, 1"
        ));
        self.fault_if(&overflow)?;
        Ok((value, Ty::I64))
    }

    /// Take the fatal arithmetic fault when `condition` holds, then continue.
    fn fault_if(&mut self, condition: &str) -> Result<(), PrintError> {
        let bad = self.label("arith.fault");
        let good = self.label("arith.ok");
        self.line(&format!("br i1 {condition}, label %{bad}, label %{good}"));
        self.start_block(&bad);
        self.fault_with(FAULT_FATAL_ARITHMETIC, None)?;
        self.line(&format!("br label %{good}"));
        self.start_block(&good);
        Ok(())
    }

    /// `WrapAdd`, `WrapSub` and `WrapMul`: the ring operations of a modular
    /// word, on the 64-bit word. A narrower operand widens exactly (by its own
    /// sign) and the `i64` operation wraps, so the result is the
    /// two's-complement residue modulo 2^64; `u64` and `i64` are the same word.
    /// The result is `u64` only when both operands are.
    pub(super) fn ring(&mut self, op: ArithOp, a: Typed, b: Typed) -> Typed {
        let instruction = match op {
            ArithOp::WrapAdd => "add",
            ArithOp::WrapSub => "sub",
            _ => "mul",
        };
        let ty = if a.1 == Ty::U64 && b.1 == Ty::U64 {
            Ty::U64
        } else {
            Ty::I64
        };
        let word = |printer: &mut Self, (text, from): Typed| match from {
            Ty::I64 | Ty::U64 => text,
            from => printer.int_cast(&text, from, Ty::I64),
        };
        let (a, b) = (word(self, a), word(self, b));
        self.bind(&format!("{instruction} i64 {a}, {b}"), ty)
    }

    /// `Shr` and `WrapShl` at the left operand's own width: a shift by the
    /// width or more gives zeros (an unsigned or left shift) or the sign (a
    /// signed right shift), where LLVM's shift is poison. The count's type does
    /// not matter and is not unified with the operand's: the count is tested
    /// as an unsigned number in its own type (a negative count, a fault in KIR
    /// that the lane lowering writes ahead of the shift, reads as past every
    /// width and is only kept defined here), then brought to the operand's
    /// type. A narrow operand, and any operand of `WrapShl` (the 64-bit ring),
    /// widens exactly to `i64` first.
    pub(super) fn shift(&mut self, op: ArithOp, a: Typed, b: Typed) -> Typed {
        let (a, ty) =
            if a.1.is_narrow() || (op == ArithOp::WrapShl && !matches!(a.1, Ty::I64 | Ty::U64)) {
                (self.int_cast(&a.0, a.1, Ty::I64), Ty::I64)
            } else {
                a
            };
        let (count, count_ty) = b;
        let width = ty.bits();
        let llvm = ty.llvm();
        let counted = count_ty.llvm();
        if op == ArithOp::Shr && ty.is_signed() {
            let (beyond, _) = self.bind(
                &format!("icmp ugt {counted} {count}, {}", width - 1),
                Ty::Bool,
            );
            let (clamped, _) = self.bind(
                &format!(
                    "select i1 {beyond}, {counted} {}, {counted} {count}",
                    width - 1
                ),
                count_ty,
            );
            let amount = self.int_cast(&clamped, count_ty, ty);
            return self.bind(&format!("ashr {llvm} {a}, {amount}"), ty);
        }
        let (beyond, _) = self.bind(&format!("icmp uge {counted} {count}, {width}"), Ty::Bool);
        let (clamped, _) = self.bind(
            &format!("select i1 {beyond}, {counted} 0, {counted} {count}"),
            count_ty,
        );
        let amount = self.int_cast(&clamped, count_ty, ty);
        let instruction = if op == ArithOp::Shr { "lshr" } else { "shl" };
        let (shifted, _) = self.bind(&format!("{instruction} {llvm} {a}, {amount}"), ty);
        self.bind(
            &format!("select i1 {beyond}, {llvm} 0, {llvm} {shifted}"),
            ty,
        )
    }

    /// `a op b` where exactly one side is a `u64` and the other is another
    /// integer type, exact: a negative signed operand is below every `u64`,
    /// and otherwise the two compare as unsigned 64-bit values.
    pub(super) fn compare_u64_mixed(&mut self, op: CompareOp, a: Typed, b: Typed) -> Typed {
        let swapped = b.1 == Ty::U64;
        let (unsigned, other) = if swapped { (b, a) } else { (a, b) };
        let instruction = match op {
            CompareOp::Eq => "icmp eq",
            CompareOp::Ne => "icmp ne",
            CompareOp::Lt => "icmp ult",
            CompareOp::Le => "icmp ule",
            CompareOp::Gt => "icmp ugt",
            CompareOp::Ge => "icmp uge",
        };
        let compare = |printer: &mut Self, other: &str| {
            let (left, right) = if swapped {
                (other, unsigned.0.as_str())
            } else {
                (unsigned.0.as_str(), other)
            };
            printer
                .bind(&format!("{instruction} i64 {left}, {right}"), Ty::Bool)
                .0
        };
        if !other.1.is_signed() {
            // Zero-extended, every value of the other side is a `u64`.
            let wide = self.int_cast(&other.0, other.1, Ty::U64);
            return (compare(self, &wide), Ty::Bool);
        }
        let wide = self.int_cast(&other.0, other.1, Ty::I64);
        let ordered = compare(self, &wide);
        let negative = self.fresh("mn");
        self.line(&format!("{negative} = icmp slt i64 {wide}, 0"));
        // What a negative signed operand makes of the comparison: the
        // unsigned side is the greater.
        let unsigned_greater = match op {
            CompareOp::Eq => false,
            CompareOp::Ne => true,
            CompareOp::Lt | CompareOp::Le => swapped,
            CompareOp::Gt | CompareOp::Ge => !swapped,
        };
        let out = self.fresh("mo");
        if unsigned_greater {
            self.line(&format!("{out} = or i1 {negative}, {ordered}"));
        } else {
            let positive = self.fresh("mp");
            self.line(&format!("{positive} = xor i1 {negative}, true"));
            self.line(&format!("{out} = and i1 {positive}, {ordered}"));
        }
        (out, Ty::Bool)
    }

    /// Whether a value of type `from` may be assigned to a variable of type
    /// `to`: the same type, or an integer whose every value fits.
    pub(super) fn assignable(from: Ty, to: Ty) -> bool {
        from == to || (from.is_integer() && to.is_integer() && from.fits_in(to))
    }

    /// Floor division (`quotient`) or the matching remainder of `i64`
    /// operands: the quotient rounds toward negative infinity and the
    /// remainder takes the divisor's sign. A zero divisor is a fault in KIR:
    /// the lane lowering writes it ahead of the division, so the printed
    /// division is only kept defined (zero) rather than undefined.
    pub(super) fn floor_divide(&mut self, quotient: bool, a: &str, b: &str) -> String {
        let (zero_b, minus_one) = (self.fresh("fz"), self.fresh("fm"));
        self.line(&format!("{zero_b} = icmp eq i64 {b}, 0"));
        self.line(&format!("{minus_one} = icmp eq i64 {b}, -1"));
        let special = self.fresh("fq");
        self.line(&format!("{special} = or i1 {zero_b}, {minus_one}"));
        let safe = self.fresh("fs");
        self.line(&format!("{safe} = select i1 {special}, i64 1, i64 {b}"));
        let (truncated, rest) = (self.fresh("fd"), self.fresh("fr"));
        self.line(&format!("{truncated} = sdiv i64 {a}, {safe}"));
        self.line(&format!("{rest} = srem i64 {a}, {safe}"));
        let (rest_nonzero, rest_negative, divisor_negative) =
            (self.fresh("fn"), self.fresh("fa"), self.fresh("fb"));
        self.line(&format!("{rest_nonzero} = icmp ne i64 {rest}, 0"));
        self.line(&format!("{rest_negative} = icmp slt i64 {rest}, 0"));
        self.line(&format!("{divisor_negative} = icmp slt i64 {safe}, 0"));
        let (differ, adjust) = (self.fresh("fe"), self.fresh("fj"));
        self.line(&format!(
            "{differ} = xor i1 {rest_negative}, {divisor_negative}"
        ));
        self.line(&format!("{adjust} = and i1 {rest_nonzero}, {differ}"));
        let result = self.fresh("fv");
        if quotient {
            let (below, floored) = (self.fresh("fl"), self.fresh("ff"));
            self.line(&format!("{below} = sub i64 {truncated}, 1"));
            self.line(&format!(
                "{floored} = select i1 {adjust}, i64 {below}, i64 {truncated}"
            ));
            let negated = self.fresh("fg");
            self.line(&format!("{negated} = sub i64 0, {a}"));
            // `x / -1` is `-x`, which leaves 64 bits only for the lowest word
            // (`-x == x` only for it and for zero): that quotient is a fault in
            // KIR, kept defined as `0`, as a zero divisor is.
            let (lost, kept) = (self.fresh("fo"), self.fresh("fk"));
            self.line(&format!("{lost} = icmp eq i64 {negated}, {a}"));
            self.line(&format!("{kept} = select i1 {lost}, i64 0, i64 {negated}"));
            let by_minus_one = self.fresh("fh");
            self.line(&format!(
                "{by_minus_one} = select i1 {minus_one}, i64 {kept}, i64 {floored}"
            ));
            self.line(&format!(
                "{result} = select i1 {zero_b}, i64 0, i64 {by_minus_one}"
            ));
        } else {
            let (above, floored) = (self.fresh("fl"), self.fresh("ff"));
            self.line(&format!("{above} = add i64 {rest}, {safe}"));
            self.line(&format!(
                "{floored} = select i1 {adjust}, i64 {above}, i64 {rest}"
            ));
            self.line(&format!(
                "{result} = select i1 {special}, i64 0, i64 {floored}"
            ));
        }
        result
    }

    /// Unsigned division (`quotient`) or remainder of two `ty` operands. A divisor not proven
    /// nonzero is replaced by `1` for the hardware division and the result is `0`, as for a
    /// signed zero divisor: a zero divisor is a fault in KIR that the lane lowering writes ahead
    /// of the division, so the printed division is only kept defined.
    pub(super) fn unsigned_divide(
        &mut self,
        quotient: bool,
        ty: Ty,
        a: &str,
        b: &str,
        proven_nonzero: bool,
    ) -> String {
        let (instruction, t) = (if quotient { "udiv" } else { "urem" }, ty.llvm());
        if proven_nonzero {
            return self.bind(&format!("{instruction} {t} {a}, {b}"), ty).0;
        }
        let zero = self.fresh("uz");
        self.line(&format!("{zero} = icmp eq {t} {b}, 0"));
        let safe = self.fresh("us");
        self.line(&format!("{safe} = select i1 {zero}, {t} 1, {t} {b}"));
        let raw = self.fresh("ud");
        self.line(&format!("{raw} = {instruction} {t} {a}, {safe}"));
        let result = self.fresh("uv");
        self.line(&format!("{result} = select i1 {zero}, {t} 0, {t} {raw}"));
        result
    }

    /// `value` of an integer type clamped into the range of `to` and
    /// narrowed to it.
    fn clamp_integer(&mut self, value: &str, from: Ty, to: Ty) -> Result<String, PrintError> {
        let wide = self.int_cast(value, from, Ty::I64);
        let clamped = if to == Ty::U64 {
            let negative = self.fresh("cn");
            self.line(&format!("{negative} = icmp slt i64 {wide}, 0"));
            self.bind(&format!("select i1 {negative}, i64 0, i64 {wide}"), Ty::I64)
                .0
        } else {
            let (low, high) = to
                .bounds()
                .ok_or_else(|| internal("an integer type with no bounds"))?;
            let (below, above) = (self.fresh("cl"), self.fresh("ch"));
            self.line(&format!("{below} = icmp slt i64 {wide}, {}", literal(low)));
            self.line(&format!("{above} = icmp sgt i64 {wide}, {}", literal(high)));
            let floor = self
                .bind(
                    &format!("select i1 {below}, i64 {}, i64 {wide}", literal(low)),
                    Ty::I64,
                )
                .0;
            self.bind(
                &format!("select i1 {above}, i64 {}, i64 {floor}", literal(high)),
                Ty::I64,
            )
            .0
        };
        Ok(self.int_cast(&clamped, Ty::I64, to))
    }

    /// `Convert` of integer `value` to integer type `to` under `policy`: a
    /// value that fits, or a plain or wrapping conversion, is extended or
    /// truncated; a saturating one clamps; a trapping one is refused (a pure
    /// expression has no fault to write).
    pub(super) fn convert_integer(
        &mut self,
        (value, from): Typed,
        to: Ty,
        policy: Policy,
    ) -> Result<Typed, PrintError> {
        if from == to && policy.bounds().is_none() {
            return Ok((value, to));
        }
        if policy.bounds().is_none()
            && (from.fits_in(to)
                || matches!(policy.kind(), PolicyKind::Wrapping | PolicyKind::Plain))
        {
            return Ok((self.int_cast(&value, from, to), to));
        }
        if policy.kind() == PolicyKind::Saturating && policy.bounds().is_none() && from != Ty::U64 {
            return Ok((self.clamp_integer(&value, from, to)?, to));
        }
        Err(not_yet(format!(
            "a {} conversion of {} to {} (a value outside the destination needs a fault, \
             which only a store writes)",
            policy.name(),
            from.name(),
            to.name()
        )))
    }

    /// `Convert` of float `value` to integer type `to` with the saturating
    /// policy: truncated toward zero, clamped to the destination, NaN to zero
    /// (the `llvm.fptosi.sat` and `llvm.fptoui.sat` intrinsics).
    pub(super) fn saturate_float(&mut self, value: &str, from: Ty, to: Ty) -> Typed {
        let family = if to.is_signed() { "fptosi" } else { "fptoui" };
        let symbol = format!("llvm.{family}.sat.{}.{}", to.llvm(), from.name());
        self.module.declarations.insert(format!(
            "declare {} @{symbol}({})",
            to.llvm(),
            from.llvm()
        ));
        self.bind(
            &format!("call {} @{symbol}({} {value})", to.llvm(), from.llvm()),
            to,
        )
    }

    /// Store `value` (of type `ty`) through `pointer`, a cell of type `elem`,
    /// under `policy`.
    pub(super) fn store_cell(
        &mut self,
        pointer: &str,
        (value, ty): Typed,
        elem: Ty,
        policy: Policy,
    ) -> Result<(), PrintError> {
        let text = if ty == elem
            && policy.bounds().is_none()
            && !(policy.kind() == PolicyKind::Trapping && ty.is_float())
        {
            value
        } else if ty.is_float() && (elem.is_float() || matches!(elem, Ty::F16 | Ty::Bf16)) {
            if policy.kind() == PolicyKind::Wrapping {
                return Err(internal("a wrapping store into a float cell"));
            }
            if matches!(elem, Ty::F16 | Ty::Bf16) && ty != Ty::F32 {
                let article = if elem == Ty::F16 { "an" } else { "a" };
                return Err(not_yet(format!(
                    "a store of f64 into {article} {} cell (convert to f32 first)",
                    elem.name()
                )));
            }
            let converted = if ty == elem {
                value
            } else {
                let cast = if elem.bits() < ty.bits() {
                    "fptrunc"
                } else {
                    "fpext"
                };
                self.bind(
                    &format!("{cast} {} {value} to {}", ty.llvm(), elem.llvm()),
                    elem,
                )
                .0
            };
            if policy.kind() == PolicyKind::Trapping {
                self.check_finite(&converted, elem)?;
            }
            converted
        } else if ty.is_integer() && elem.is_integer() {
            self.fit_integer(&value, ty, elem, policy)?
        } else {
            return Err(internal(format!(
                "a store of {} to a {} element",
                ty.name(),
                elem.name()
            )));
        };
        self.store_value(pointer, &text, elem);
        Ok(())
    }

    /// The text of `value` fit to integer cell type `to` under `policy`
    /// (writing the fault for a trapping store that does not fit).
    fn fit_integer(
        &mut self,
        value: &str,
        from: Ty,
        to: Ty,
        policy: Policy,
    ) -> Result<String, PrintError> {
        if policy.bounds().is_none() && (from.fits_in(to) || policy.kind() == PolicyKind::Wrapping)
        {
            return Ok(self.int_cast(value, from, to));
        }
        if policy.bounds().is_some() {
            return Err(not_yet(format!(
                "a {} store of {} into a {} cell",
                policy.name(),
                from.name(),
                to.name()
            )));
        }
        if from == Ty::U64 {
            // A `u64` is never below any cell's range: only its top can leave
            // it, so the cell's greatest value is the one bound to test.
            let (_, high) = to
                .bounds()
                .ok_or_else(|| internal("an integer cell with no bounds"))?;
            let top = literal(high);
            return match policy.kind() {
                PolicyKind::Saturating => {
                    let over = self.fresh("so");
                    self.line(&format!("{over} = icmp ugt i64 {value}, {top}"));
                    let clamped = self.fresh("sc");
                    self.line(&format!(
                        "{clamped} = select i1 {over}, i64 {top}, i64 {value}"
                    ));
                    Ok(self.int_cast(&clamped, Ty::U64, to))
                }
                PolicyKind::Trapping => {
                    let bad = self.fresh("th");
                    self.line(&format!("{bad} = icmp ugt i64 {value}, {top}"));
                    let trap = self.label("trap");
                    let fits = self.label("fits");
                    self.line(&format!("br i1 {bad}, label %{trap}, label %{fits}"));
                    self.start_block(&trap);
                    self.fault_with(FAULT_FATAL_ARITHMETIC, None)?;
                    self.line(&format!("br label %{fits}"));
                    self.start_block(&fits);
                    Ok(self.int_cast(value, Ty::U64, to))
                }
                PolicyKind::Plain | PolicyKind::Wrapping => Err(not_yet(format!(
                    "a plain store of u64 into a {} cell (its value may leave the cell's range; \
                     only a trapping store has a fault to write)",
                    to.name()
                ))),
            };
        }
        match policy.kind() {
            PolicyKind::Saturating => self.clamp_integer(value, from, to),
            PolicyKind::Trapping => {
                let wide = self.int_cast(value, from, Ty::I64);
                let bad = self.fresh("tb");
                if to == Ty::U64 {
                    self.line(&format!("{bad} = icmp slt i64 {wide}, 0"));
                } else {
                    let (low, high) = to
                        .bounds()
                        .ok_or_else(|| internal("an integer cell with no bounds"))?;
                    let (below, above) = (self.fresh("tl"), self.fresh("th"));
                    self.line(&format!("{below} = icmp slt i64 {wide}, {}", literal(low)));
                    self.line(&format!("{above} = icmp sgt i64 {wide}, {}", literal(high)));
                    self.line(&format!("{bad} = or i1 {below}, {above}"));
                }
                let trap = self.label("trap");
                let fits = self.label("fits");
                self.line(&format!("br i1 {bad}, label %{trap}, label %{fits}"));
                self.start_block(&trap);
                self.fault_with(FAULT_FATAL_ARITHMETIC, None)?;
                self.line(&format!("br label %{fits}"));
                self.start_block(&fits);
                Ok(self.int_cast(&wide, Ty::I64, to))
            }
            PolicyKind::Plain | PolicyKind::Wrapping => Err(not_yet(format!(
                "a plain store of {} into a {} cell (its value may leave the cell's range; \
                 only a trapping store has a fault to write)",
                from.name(),
                to.name()
            ))),
        }
    }

    /// Fault with `FAULT_FATAL_ARITHMETIC` if float/`f16`/`bf16` `value` is NaN
    /// or ±infinity (all exponent bits set).
    fn check_finite(&mut self, value: &str, ty: Ty) -> Result<(), PrintError> {
        let (int_ty, mask) = match ty {
            Ty::F32 => ("i32", "2139095040"),
            Ty::F64 => ("i64", "9218868437227405312"),
            Ty::F16 => ("i16", "31744"),
            Ty::Bf16 => ("i16", "32640"),
            _ => return Err(not_yet("a trapping store into a non-float cell")),
        };
        let bits = self.fresh("fb");
        self.line(&format!(
            "{bits} = bitcast {} {value} to {int_ty}",
            ty.llvm()
        ));
        let exp = self.fresh("fe");
        self.line(&format!("{exp} = and {int_ty} {bits}, {mask}"));
        let bad = self.fresh("fn");
        self.line(&format!("{bad} = icmp eq {int_ty} {exp}, {mask}"));
        let trap = self.label("trap");
        let fits = self.label("fits");
        self.line(&format!("br i1 {bad}, label %{trap}, label %{fits}"));
        self.start_block(&trap);
        self.fault_with(FAULT_FATAL_ARITHMETIC, None)?;
        self.line(&format!("br label %{fits}"));
        self.start_block(&fits);
        Ok(())
    }

    /// `store elem text, pointer`: a bool cell is a byte.
    pub(super) fn store_value(&mut self, pointer: &str, text: &str, elem: Ty) {
        if elem == Ty::Bool {
            let byte = self.fresh("sb");
            self.line(&format!("{byte} = zext i1 {text} to i8"));
            self.line(&format!("store i8 {byte}, {pointer}, align 1"));
        } else {
            self.line(&format!(
                "store {} {text}, {pointer}, align {}",
                elem.llvm(),
                elem.align()
            ));
        }
    }
}
