//! Trapping stores: an integer cell that traps when the stored value leaves
//! its width, or a float/`bf16` cell that traps when the stored value is not
//! finite after rounding to the cell's format.
//!
//! An integer value whose whole range fits the cell stores as it is. Otherwise
//! the printer compares the value with the cell's bounds and, outside them,
//! takes the fatal arithmetic fault (the code every printer writes for a
//! trapping store) instead of storing; the lane then leaves the kernel.
//!
//! A float or `bf16` cell rounds to the destination format first and faults if
//! the resulting value is non-finite (NaN or ±infinity).

use crate::cells::bounds;
use crate::kernel::KernelPrinter;
use crate::memory::Addr;
use crate::types::{Class, Ty, Value};
use crate::{internal, not_yet};
use radix_kir::FAULT_FATAL_ARITHMETIC;
use radix_kir::ir::FaultRecord;
use radix_kir::printer::PrintError;

impl KernelPrinter<'_> {
    /// A store whose value leaving the cell's range (or becoming non-finite for
    /// a float/`f16`/`bf16` cell) is a fault.
    pub(crate) fn store_trapping(&mut self, addr: &Addr, value: &Value) -> Result<(), PrintError> {
        let elem = addr.elem;
        if elem.is_float() || matches!(elem, Ty::F16 | Ty::Bf16) {
            return self.store_trapping_float(addr, value);
        }
        if !elem.is_integer() || !value.ty.is_integer() {
            return Err(internal(format!(
                "a trapping store of {} into a {} cell",
                value.ty.name(),
                elem.name()
            )));
        }
        let ((from_low, from_high), (low, high)) = (bounds(value.ty), bounds(elem));
        if from_low < low || from_high > high {
            self.range_check(value, elem, from_low < low, from_high > high)?;
        }
        self.store_low_bytes(addr, value)
    }

    /// A trapping store into a float or `bf16` cell: round to the destination
    /// format first, fault if non-finite, then store.
    fn store_trapping_float(&mut self, addr: &Addr, value: &Value) -> Result<(), PrintError> {
        let space = addr.space.name();
        match (value.ty, addr.elem) {
            (Ty::F32, Ty::F32) | (Ty::F64, Ty::F64) => {
                self.check_finite(value)?;
                self.line(format!(
                    "st.{space}.{} [{}], {};",
                    addr.elem.suffix(),
                    addr.reg,
                    value.reg
                ));
                Ok(())
            }
            (Ty::F32, Ty::F64) => {
                let wide = self.fresh(Ty::F64);
                self.line(format!("cvt.f64.f32 {}, {};", wide.reg, value.reg));
                self.check_finite(&wide)?;
                self.line(format!("st.{space}.f64 [{}], {};", addr.reg, wide.reg));
                Ok(())
            }
            (Ty::F64, Ty::F32) => {
                let narrow = self.fresh(Ty::F32);
                self.line(format!("cvt.rn.f32.f64 {}, {};", narrow.reg, value.reg));
                self.check_finite(&narrow)?;
                self.line(format!("st.{space}.f32 [{}], {};", addr.reg, narrow.reg));
                Ok(())
            }
            (Ty::F32, Ty::F16 | Ty::Bf16) => {
                let (cvt_op, exp_mask) = if addr.elem == Ty::F16 {
                    ("cvt.rn.f16.f32", "0x7c00")
                } else {
                    ("cvt.rn.bf16.f32", "0x7f80")
                };
                let half = self.reg(Class::Half);
                self.line(format!("{cvt_op} {half}, {};", value.reg));
                let bits = self.reg(Class::Word);
                let exp = self.reg(Class::Word);
                let bad = self.fresh(Ty::Bool);
                self.line(format!("cvt.u32.u16 {bits}, {half};"));
                self.line(format!("and.b32 {exp}, {bits}, {exp_mask};"));
                self.line(format!("setp.eq.u32 {}, {exp}, {exp_mask};", bad.reg));
                let fits = self.label();
                self.line(format!("@!{} bra {fits};", bad.reg));
                self.fault(&FaultRecord {
                    code: FAULT_FATAL_ARITHMETIC,
                    detail: None,
                })?;
                self.start_block(&fits);
                self.line(format!("st.{space}.b16 [{}], {half};", addr.reg));
                Ok(())
            }
            (from, to) => Err(not_yet(format!(
                "a trapping store of {} into a {} cell",
                from.name(),
                to.name()
            ))),
        }
    }

    /// Fault unless float `value` (`f32` or `f64`) is finite.
    fn check_finite(&mut self, value: &Value) -> Result<(), PrintError> {
        let finite = self.fresh(Ty::Bool);
        self.line(format!(
            "testp.finite.{} {}, {};",
            value.ty.suffix(),
            finite.reg,
            value.reg
        ));
        let fits = self.label();
        self.line(format!("@{} bra {fits};", finite.reg));
        self.fault(&FaultRecord {
            code: FAULT_FATAL_ARITHMETIC,
            detail: None,
        })?;
        self.start_block(&fits);
        Ok(())
    }

    /// Fault unless `value` lies in the range of integer type `to`.
    /// Only the bounds the value's own type can cross are compared
    /// (`below`, `above`).
    fn range_check(
        &mut self,
        value: &Value,
        to: Ty,
        below_possible: bool,
        above_possible: bool,
    ) -> Result<(), PrintError> {
        let (low, high) = bounds(to);
        let bad = self.fresh(Ty::Bool);
        if value.ty == Ty::U64 {
            // Only the upper bound can be crossed.
            let limit = self.fresh(Ty::U64);
            self.line(format!("mov.u64 {}, {high};", limit.reg));
            self.line(format!(
                "setp.gt.u64 {}, {}, {};",
                bad.reg, value.reg, limit.reg
            ));
        } else {
            let wide = match value.ty {
                Ty::I64 => value.reg.clone(),
                Ty::I32 | Ty::U32 => {
                    let wide = self.fresh(Ty::I64);
                    self.line(format!(
                        "cvt.s64.{} {}, {};",
                        value.ty.suffix(),
                        wide.reg,
                        value.reg
                    ));
                    wide.reg
                }
                _ => return Err(not_yet("a trapping store of this value")),
            };
            match (below_possible, above_possible) {
                (true, false) => {
                    self.line(format!("setp.lt.s64 {}, {wide}, {low};", bad.reg));
                }
                (false, true) => {
                    self.line(format!("setp.gt.s64 {}, {wide}, {high};", bad.reg));
                }
                _ => {
                    let (below, above) = (self.fresh(Ty::Bool), self.fresh(Ty::Bool));
                    self.line(format!("setp.lt.s64 {}, {wide}, {low};", below.reg));
                    self.line(format!("setp.gt.s64 {}, {wide}, {high};", above.reg));
                    self.line(format!(
                        "or.pred {}, {}, {};",
                        bad.reg, below.reg, above.reg
                    ));
                }
            }
        }
        let fits = self.label();
        self.line(format!("@!{} bra {fits};", bad.reg));
        self.fault(&FaultRecord {
            code: FAULT_FATAL_ARITHMETIC,
            detail: None,
        })?;
        self.start_block(&fits);
        Ok(())
    }
}
