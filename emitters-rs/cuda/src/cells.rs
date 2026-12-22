//! Integer cells: what lands in one under each store policy, and the narrow
//! cell types (8 and 16 bits) a value is reduced to.
//!
//! KIR integers are exact in the ether. A value meets a width limit only at a
//! `Store` into a typed cell or at a `Convert`, and the destination's policy
//! says what happens there: `Plain` states the value already fits (it is stored
//! as its low bytes, which is the value when it does fit), `Wrapping` reduces it
//! modulo 2^W, `Saturating` clamps it to the cell's range once, and `Trapping`
//! takes the fatal arithmetic fault when it does not fit (see [`crate::trapping`]).
//!
//! A narrow cell loads into a 32-bit register (sign- or zero-extended by the
//! load), so a value is never narrower than 32 bits. A conversion to a narrow
//! type reduces the value and leaves it in a 32-bit register of the type's
//! signedness.

use crate::kernel::KernelPrinter;
use crate::memory::Addr;
use crate::types::{Ty, Value};
use crate::{internal, not_yet};
use radix_kir::ir::StorePolicy;
use radix_kir::printer::PrintError;

/// The least and greatest value of an integer type.
pub(crate) fn bounds(ty: Ty) -> (i128, i128) {
    match ty {
        Ty::I8 => (i128::from(i8::MIN), i128::from(i8::MAX)),
        Ty::U8 => (0, i128::from(u8::MAX)),
        Ty::I16 => (i128::from(i16::MIN), i128::from(i16::MAX)),
        Ty::U16 => (0, i128::from(u16::MAX)),
        Ty::I32 => (i128::from(i32::MIN), i128::from(i32::MAX)),
        Ty::U32 => (0, i128::from(u32::MAX)),
        Ty::I64 => (i128::from(i64::MIN), i128::from(i64::MAX)),
        _ => (0, i128::from(u64::MAX)),
    }
}

impl KernelPrinter<'_> {
    /// `value` as the register a store into the integer cell `elem` writes:
    /// its low bytes. A narrower value extends by its own signedness, which is
    /// the residue modulo 2^64 for a 64-bit cell; a wider one truncates.
    pub(crate) fn cell_bits(&mut self, value: &Value, elem: Ty) -> Result<Value, PrintError> {
        if !value.ty.is_integer() || !elem.is_integer() {
            return Err(internal(format!(
                "a store of {} into a {} cell",
                value.ty.name(),
                elem.name()
            )));
        }
        let wide_cell = elem.is_double_word();
        match (value.ty.is_double_word(), wide_cell) {
            (true, true) | (false, false) => Ok(value.clone()),
            (true, false) => {
                let out = self.fresh(Ty::U32);
                self.line(format!("cvt.u32.u64 {}, {};", out.reg, value.reg));
                Ok(out)
            }
            (false, true) => {
                let out = self.fresh(Ty::I64);
                let extend = if value.ty == Ty::U32 {
                    "cvt.u64.u32"
                } else {
                    "cvt.s64.s32"
                };
                self.line(format!("{extend} {}, {};", out.reg, value.reg));
                Ok(out)
            }
        }
    }

    /// The store of `value` into `addr` under `policy`.
    pub(crate) fn store_policy(
        &mut self,
        addr: &Addr,
        value: &Value,
        policy: StorePolicy,
    ) -> Result<(), PrintError> {
        let integers = addr.elem.is_integer() && value.ty.is_integer();
        match policy {
            StorePolicy::Trapping => self.store_trapping(addr, value),
            // A plain store states the value fits; its low bytes are the value.
            StorePolicy::Plain if integers => self.store_low_bytes(addr, value),
            StorePolicy::Plain => self.store_element(addr, value),
            StorePolicy::Wrapping if integers => self.store_low_bytes(addr, value),
            StorePolicy::Wrapping => Err(internal(format!(
                "a wrapping store of {} into a {} cell",
                value.ty.name(),
                addr.elem.name()
            ))),
            StorePolicy::Saturating if integers => {
                let clamped = self.saturate(value, addr.elem)?;
                self.store_low_bytes(addr, &clamped)
            }
            // A float cell follows its container: nothing clamps, an overflow
            // is infinity and a NaN stays.
            StorePolicy::Saturating
                if addr.elem.is_float() || matches!(addr.elem, Ty::F16 | Ty::Bf16) =>
            {
                self.store_element(addr, value)
            }
            StorePolicy::Saturating => Err(internal(format!(
                "a saturating store of {} into a {} cell",
                value.ty.name(),
                addr.elem.name()
            ))),
            StorePolicy::Ranged { .. } => Err(internal(format!(
                "a {} store of {} into a {} cell",
                policy.name(),
                value.ty.name(),
                addr.elem.name()
            ))),
        }
    }

    /// The low bytes of integer `value` into the integer cell at `addr`.
    pub(crate) fn store_low_bytes(&mut self, addr: &Addr, value: &Value) -> Result<(), PrintError> {
        let bits = self.cell_bits(value, addr.elem)?;
        self.line(format!(
            "st.{}.{} [{}], {};",
            addr.space.name(),
            addr.elem.suffix(),
            addr.reg,
            bits.reg
        ));
        Ok(())
    }

    /// Integer `value` clamped to the range of integer type `to`, exactly. The
    /// result is a 64-bit register: `u64` when `to` is `u64`, else `i64`.
    pub(crate) fn saturate(&mut self, value: &Value, to: Ty) -> Result<Value, PrintError> {
        let (low, high) = bounds(to);
        if value.ty == Ty::U64 {
            if to == Ty::U64 {
                return Ok(value.clone());
            }
            // Only the upper bound can be crossed, and it fits an `i64`.
            let out = self.fresh(Ty::I64);
            self.line(format!("min.u64 {}, {}, {high};", out.reg, value.reg));
            return Ok(out);
        }
        let (own_low, own_high) = bounds(value.ty);
        let exact = match value.ty {
            Ty::I64 => value.clone(),
            Ty::I32 | Ty::U32 => {
                let out = self.fresh(Ty::I64);
                let extend = if value.ty == Ty::U32 {
                    "cvt.u64.u32"
                } else {
                    "cvt.s64.s32"
                };
                self.line(format!("{extend} {}, {};", out.reg, value.reg));
                out
            }
            _ => return Err(not_yet("a saturating store of this value")),
        };
        let mut current = exact;
        if own_low < low {
            let out = self.fresh(Ty::I64);
            self.line(format!("max.s64 {}, {}, {low};", out.reg, current.reg));
            current = out;
        }
        // `u64` has no upper bound an `i64` value can cross.
        if own_high > high && to != Ty::U64 {
            let out = self.fresh(Ty::I64);
            self.line(format!("min.s64 {}, {}, {high};", out.reg, current.reg));
            current = out;
        }
        if to == Ty::U64 {
            current = Value::new(current.reg, Ty::U64);
        }
        Ok(current)
    }

    /// The low 32 bits of integer `value`, as a `u32`.
    pub(crate) fn reduce_narrow_word(&mut self, value: &Value) -> Result<Value, PrintError> {
        let word = self.cell_bits(value, Ty::U32)?;
        Ok(Value::new(word.reg, Ty::U32))
    }

    /// `value` reduced modulo 2^W into the narrow integer type `to`, as a
    /// 32-bit value of that type's signedness. `value` is an integer of any
    /// width.
    pub(crate) fn reduce_narrow(&mut self, value: &Value, to: Ty) -> Result<Value, PrintError> {
        let low = self.cell_bits(value, Ty::U32)?;
        let out = self.fresh(to.value()?);
        let text = match to {
            Ty::U8 => format!("and.b32 {}, {}, 255;", out.reg, low.reg),
            Ty::U16 => format!("and.b32 {}, {}, 65535;", out.reg, low.reg),
            Ty::I8 => format!("cvt.s32.s8 {}, {};", out.reg, low.reg),
            Ty::I16 => format!("cvt.s32.s16 {}, {};", out.reg, low.reg),
            _ => return Err(internal("a reduction to a type that is not narrow")),
        };
        self.line(text);
        Ok(out)
    }
}
