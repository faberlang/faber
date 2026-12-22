//! `Dot` and wide loads for the PTX printer.

use crate::kernel::KernelPrinter;
use crate::memory::Addr;
use crate::types::{Class, Ty, Value};
use crate::{internal, not_yet};
use radix_kir::ir::StorePolicy;
use radix_kir::param::AlignFact;
use radix_kir::printer::PrintError;
use radix_kir::types::AccessWidth;
use radix_kir::{Expr, VarId};

impl KernelPrinter<'_> {
    /// The lanes of a supported wide load as scalar registers.
    ///
    /// A load whose alignment is proven to the vector's natural alignment
    /// (`AlignFact::Bytes`) is one vector load (`ld.global.v4.f32`); with
    /// element alignment only, each lane is its own element load, because a
    /// vector access needs natural alignment and the printer never assumes
    /// what the fact does not prove.
    fn wide_lanes(&mut self, expr: &Expr) -> Result<Vec<Value>, PrintError> {
        let Expr::Load { from, width, align } = expr else {
            return Err(internal("a wide operand that is not a wide load"));
        };
        if *width == AccessWidth::W1 {
            return Err(internal("a wide operand that is a scalar load"));
        }
        let addr = self.load_place(from)?;
        if !matches!(
            addr.elem,
            Ty::F32
                | Ty::F64
                | Ty::I32
                | Ty::U32
                | Ty::I64
                | Ty::U64
                | Ty::I16
                | Ty::U16
                | Ty::I8
                | Ty::U8
                | Ty::F16
                | Ty::Bf16
        ) {
            return Err(not_yet(format!(
                "a wide load of {} elements",
                addr.elem.name()
            )));
        }
        let lanes = width.lanes();
        let space = addr.space.name();
        let half = matches!(addr.elem, Ty::F16 | Ty::Bf16);
        let value_ty = if half { Ty::F32 } else { addr.elem.value()? };
        let registers: Vec<String> = (0..lanes)
            .map(|_| {
                if half {
                    self.reg(Class::Half)
                } else {
                    self.fresh(value_ty).reg
                }
            })
            .collect();
        let natural = lanes * addr.elem.bytes();
        // PTX `ld.v4` is capped at 128 bits on sm_80, so a 4-wide 64-bit load
        // splits into two 128-bit `ld.v2` pairs when 16-byte alignment is proven.
        if addr.elem.bytes() == 8 && lanes == 4 {
            if matches!(align, AlignFact::Bytes(bytes) if *bytes >= 16 && *bytes % 16 == 0) {
                for pair in 0..2u32 {
                    let base = (pair * 2) as usize;
                    self.line(format!(
                        "ld.{space}.v2.{} {{{}, {}}}, {};",
                        addr.elem.suffix(),
                        registers[base],
                        registers[base + 1],
                        Self::operand(&addr, pair * 2)
                    ));
                }
            } else {
                for (lane, reg) in (0u32..).zip(&registers) {
                    self.line(format!(
                        "ld.{space}.{} {reg}, {};",
                        addr.elem.suffix(),
                        Self::operand(&addr, lane)
                    ));
                }
            }
        } else if matches!(align, AlignFact::Bytes(bytes) if *bytes >= natural && *bytes % natural == 0)
        {
            self.line(format!(
                "ld.{space}.v{lanes}.{} {{{}}}, [{}];",
                addr.elem.suffix(),
                registers.join(", "),
                addr.reg
            ));
        } else {
            for (lane, reg) in (0u32..).zip(&registers) {
                self.line(format!(
                    "ld.{space}.{} {reg}, {};",
                    addr.elem.suffix(),
                    Self::operand(&addr, lane)
                ));
            }
        }
        let values = registers
            .into_iter()
            .map(|reg| {
                if half {
                    let value = self.fresh(Ty::F32);
                    if addr.elem == Ty::F16 {
                        self.line(format!("cvt.f32.f16 {}, {reg};", value.reg));
                    } else {
                        let bits = self.reg(Class::Word);
                        self.line(format!("cvt.u32.u16 {bits}, {reg};"));
                        self.line(format!("shl.b32 {bits}, {bits}, 16;"));
                        self.line(format!("mov.b32 {}, {bits};", value.reg));
                    }
                    value
                } else {
                    Value { reg, ty: value_ty }
                }
            })
            .collect();
        Ok(values)
    }

    /// `let var = <wide load>`: the lanes, loaded once.
    pub(crate) fn wide_let(&mut self, var: VarId, value: &Expr) -> Result<(), PrintError> {
        let lanes = self.wide_lanes(value)?;
        self.wide_vars.insert(var, lanes);
        Ok(())
    }

    /// One lane of a wide variable.
    pub(crate) fn wide_lane(&self, var: VarId, lane: u8) -> Result<Value, PrintError> {
        self.wide_vars
            .get(&var)
            .and_then(|lanes| lanes.get(usize::from(lane)))
            .cloned()
            .ok_or_else(|| internal("an extract from a variable that is not a wide load"))
    }

    /// A wide store: one vector store when the destination's proven alignment
    /// covers the vector's natural alignment, one element store per lane
    /// otherwise.
    ///
    /// `st.v2` needs 8 bytes and `st.v4` 16, so the fact must prove them; with
    /// element alignment only the lanes write one element store each, at the
    /// element offsets `0, 4, 8, 12` of a `W4`, the way a wide load without
    /// proven alignment reads them. The value is a `Let`-bound wide variable
    /// or a wide load; a policy that would narrow the value is refused by name
    /// (a vector has no single width to narrow).
    pub(crate) fn wide_store(
        &mut self,
        addr: &Addr,
        value: &Expr,
        width: AccessWidth,
        policy: StorePolicy,
        align: AlignFact,
    ) -> Result<(), PrintError> {
        if policy != StorePolicy::Plain {
            return Err(not_yet(format!(
                "a wide store under the {} policy",
                policy.name()
            )));
        }
        if !matches!(addr.elem, Ty::F32 | Ty::I32) {
            return Err(not_yet(format!(
                "a wide store of {} elements (only f32 and i32)",
                addr.elem.name()
            )));
        }
        let lanes = width.lanes();
        let values = match value {
            Expr::Var(var) => (0..lanes as u8)
                .map(|lane| self.wide_lane(*var, lane))
                .collect::<Result<Vec<_>, _>>()?,
            Expr::Pack { lanes: lane_exprs } => {
                if lane_exprs.len() != lanes as usize {
                    return Err(internal("a pack whose lane count is not the stated width"));
                }
                lane_exprs
                    .iter()
                    .map(|lane| self.expr(lane))
                    .collect::<Result<Vec<_>, _>>()?
            }
            other => self.wide_lanes(other)?,
        };
        if values.len() != lanes as usize {
            return Err(internal("a wide store whose value is not the stated width"));
        }
        if values.iter().any(|value| value.ty != addr.elem) {
            return Err(internal(format!(
                "a wide store of {} into a {} element",
                values[0].ty.name(),
                addr.elem.name()
            )));
        }
        let space = addr.space.name();
        if matches!(align, AlignFact::Bytes(bytes) if bytes != 0 && bytes % (lanes * 4) == 0) {
            let registers: Vec<&str> = values.iter().map(|value| value.reg.as_str()).collect();
            // The address operand carries its own brackets (`Self::operand`)
            // and precedes the value, the way every other `st` orders it.
            self.line(format!(
                "st.{space}.v{lanes}.{} {}, {{{}}};",
                addr.elem.suffix(),
                Self::operand(addr, 0),
                registers.join(", ")
            ));
            return Ok(());
        }
        for (lane, value) in (0u32..).zip(&values) {
            // The address operand carries its own brackets (`Self::operand`)
            // and precedes the value, the way every other `st` orders it.
            self.line(format!(
                "st.{space}.{} {}, {};",
                addr.elem.suffix(),
                Self::operand(addr, lane),
                value.reg
            ));
        }
        Ok(())
    }

    /// The `f32` lanes of a `Dot` operand of `width` lanes.
    fn dot_lanes(&mut self, expr: &Expr, width: AccessWidth) -> Result<Vec<String>, PrintError> {
        if !matches!(expr, Expr::Load { width: wide, .. } if *wide == width && width != AccessWidth::W1)
        {
            return Err(internal(
                "a dot whose operand width is not the stated width",
            ));
        }
        let lanes = self.wide_lanes(expr)?;
        if lanes.iter().any(|lane| lane.ty != Ty::F32) {
            return Err(not_yet("a wide load of i32 elements in a dot (only f32)"));
        }
        Ok(lanes.into_iter().map(|lane| lane.reg).collect())
    }

    /// `Dot`: the products of two wide `f32` loads accumulated lane by lane
    /// with fused multiply-adds (the target-defined order): the first product,
    /// then one `fma.rn` per further lane, in lane order.
    pub(crate) fn dot(
        &mut self,
        a: &Expr,
        b: &Expr,
        width: AccessWidth,
    ) -> Result<Value, PrintError> {
        let (a, b) = (self.dot_lanes(a, width)?, self.dot_lanes(b, width)?);
        let mut lanes = a.iter().zip(&b);
        let Some((x, y)) = lanes.next() else {
            return Err(internal("a dot of no lanes"));
        };
        let mut sum = self.fresh(Ty::F32);
        let product = self.exact_op("mul", Ty::F32);
        self.line(format!("{product} {}, {x}, {y};", sum.reg));
        let fused = self.exact_op("fma", Ty::F32);
        for (x, y) in lanes {
            let next = self.fresh(Ty::F32);
            self.line(format!("{fused} {}, {x}, {y}, {};", next.reg, sum.reg));
            sum = next;
        }
        Ok(sum)
    }
}
