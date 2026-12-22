//! Places, loads, stores, constants and sizes for the PTX printer.
//!
//! A buffer or scratch element is addressed with a 64-bit global address
//! (`mad.wide` from the 32-bit index and the base the prologue converted with
//! `cvta.to.global`); a shared element with a 32-bit address in the `.shared`
//! window (`mad.lo.s32` from the array's base), which is how `nvcc` addresses
//! static shared memory.

use crate::kernel::KernelPrinter;
use crate::types::{Class, Ty, Value, double_literal, float_literal};
use crate::{impossible, internal, not_yet};
use radix_kir::Size;
use radix_kir::ir::{ArithOp, Constant, Expr, Place, StorePolicy};
use radix_kir::printer::PrintError;
use radix_kir::types::ScalarType;

/// The state space of an address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Space {
    Global,
    Shared,
    Const,
    Local,
}

impl Space {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Shared => "shared",
            Self::Const => "const",
            Self::Local => "local",
        }
    }
}

/// An element's address: the register holding it, its space and the element
/// type.
#[derive(Debug, Clone)]
pub(crate) struct Addr {
    pub(crate) reg: String,
    pub(crate) space: Space,
    pub(crate) elem: Ty,
}

/// Strip a trailing `- slab_origin(param)` remap produced by spanned lowering.
/// In mod-2^64 flat addressing, `base + (i - origin) * size` equals
/// `(base - origin * size) + i * size`, hoisting the origin subtraction to the
/// kernel prologue.
fn strip_slab_origin<'a>(param: &str, index: &'a Expr) -> Option<&'a Expr> {
    let Expr::Arith(ArithOp::WrapSub, inner, rhs) = index else {
        return None;
    };
    let origin = match rhs.as_ref() {
        Expr::Convert {
            value,
            to: ScalarType::I64 | ScalarType::U64,
            policy: StorePolicy::Plain | StorePolicy::Wrapping,
            ..
        } => value.as_ref(),
        other => other,
    };
    matches!(
        origin,
        Expr::Extract { vector, lane: 0 }
            if matches!(vector.as_ref(), Expr::SlabOriginOf(buf) if buf == param)
    )
    .then_some(inner.as_ref())
}

impl KernelPrinter<'_> {
    /// The address of `place`.
    pub(crate) fn place(&mut self, place: &Place) -> Result<Addr, PrintError> {
        match place {
            Place::Buffer { param, index } => {
                let buf = self
                    .buffers
                    .get(param)
                    .cloned()
                    .ok_or_else(|| internal(format!("buffer `{param}` is not a parameter")))?;
                let (effective_index, base_ptr) = if let Some(inner) =
                    strip_slab_origin(param, index)
                    && let Some(eff_base) = self.slab_base(param)?
                {
                    (inner, eff_base)
                } else {
                    (index.as_ref(), buf.base)
                };
                let fits_u32 = self.fits_u32(effective_index);
                let index = self.expr(effective_index)?;
                let reg = self.global_address(&index, &base_ptr, buf.elem, fits_u32)?;
                Ok(Addr {
                    reg,
                    space: Space::Global,
                    elem: buf.elem,
                })
            }
            Place::Scratch { name, index } => {
                let buf = self
                    .scratch
                    .get(name)
                    .cloned()
                    .ok_or_else(|| internal(format!("scratch `{name}` is not bound")))?;
                let fits_u32 = self.fits_u32(index);
                let index = self.expr(index)?;
                let reg = self.global_address(&index, &buf.base, buf.elem, fits_u32)?;
                Ok(Addr {
                    reg,
                    space: Space::Global,
                    elem: buf.elem,
                })
            }
            Place::Shared { array, index } => {
                let shared =
                    self.shared.get(array).cloned().ok_or_else(|| {
                        internal(format!("shared array `{array}` is not declared"))
                    })?;
                let index = self.expr(index)?;
                if !index.ty.is_word() {
                    return Err(internal("a shared index that is not a 32-bit integer"));
                }
                let reg = self.reg(Class::Word);
                self.line(format!(
                    "mad.lo.s32 {reg}, {}, {}, {};",
                    index.reg,
                    shared.elem.bytes(),
                    shared.base
                ));
                Ok(Addr {
                    reg,
                    space: Space::Shared,
                    elem: shared.elem,
                })
            }
            Place::Private { array, index } => {
                let private =
                    self.private.get(array).cloned().ok_or_else(|| {
                        internal(format!("private array `{array}` is not declared"))
                    })?;
                let index = self.expr(index)?;
                let reg = self.global_address(&index, &private.base, private.elem, false)?;
                Ok(Addr {
                    reg,
                    space: private.space,
                    elem: private.elem,
                })
            }
        }
    }

    /// Record `var == base + offset` for straight-line bounded index reuse.
    pub(crate) fn record_index_offset(&mut self, var: radix_kir::VarId, value: &Expr) {
        let candidate = match value {
            Expr::Var(src) => Some((*src, 0_u32)),
            Expr::Arith(ArithOp::Add, a, b) => match (a.as_ref(), b.as_ref()) {
                (Expr::Var(src), Expr::Const(Constant::Int { value: c, .. }))
                | (Expr::Const(Constant::Int { value: c, .. }), Expr::Var(src))
                    if *c >= 0 =>
                {
                    u32::try_from(*c).ok().map(|off| (*src, off))
                }
                _ => None,
            },
            _ => None,
        };
        let Some((src, delta)) = candidate else {
            return;
        };
        if src == var
            || !self.facts.proven_in(value, 0, i128::from(u32::MAX))
            || !self
                .facts
                .proven_in(&Expr::Var(src), 0, i128::from(u32::MAX))
        {
            return;
        }
        let (base, base_off) = self.index_offsets.get(&src).copied().unwrap_or((src, 0));
        if base == var || !self.locals.contains_key(&base) {
            return;
        }
        if let Some(total_off) = base_off.checked_add(delta)
            && self
                .facts
                .proven_in(&Expr::Var(base), 0, i128::from(u32::MAX))
        {
            self.index_offsets.insert(var, (base, total_off));
        }
    }

    /// Address a scalar buffer load using a shared immutable base and a byte
    /// displacement when the index addition cannot wrap or fault.
    pub(crate) fn load_place(&mut self, place: &Place) -> Result<Addr, PrintError> {
        let Place::Buffer { param, index } = place else {
            return self.place(place);
        };
        let (effective_index, shifted) = match strip_slab_origin(param, index) {
            Some(inner) if self.slab_origins.contains_key(param) => (inner, true),
            _ => (index.as_ref(), false),
        };
        match self.displaced_buffer_address(param, effective_index, shifted)? {
            Some(addr) => Ok(addr),
            None => self.place(place),
        }
    }

    /// Address a scalar buffer store like a load: the shared immutable base
    /// and byte displacement the loads use, so a store at a constant lane
    /// offset does not recompute the address. The base register holds a pure
    /// value of the pointer and the index, and the cache invalidates on every
    /// write to its index variable exactly as it does for loads.
    pub(crate) fn store_place(&mut self, place: &Place) -> Result<Addr, PrintError> {
        let Place::Buffer { param, index } = place else {
            return self.place(place);
        };
        let (effective_index, shifted) = match strip_slab_origin(param, index) {
            Some(inner) if self.slab_origins.contains_key(param) => (inner, true),
            _ => (index.as_ref(), false),
        };
        match self.displaced_buffer_address(param, effective_index, shifted)? {
            Some(addr) => Ok(addr),
            None => self.place(place),
        }
    }

    /// The shared-base `[base+bytes]` address of a scalar access at `var` or
    /// `var + const`, or `None` when the fact set does not prove the form.
    fn displaced_buffer_address(
        &mut self,
        param: &str,
        effective_index: &Expr,
        shifted: bool,
    ) -> Result<Option<Addr>, PrintError> {
        let fallback: Result<Option<Addr>, PrintError> = Ok(None);
        let (raw_var, raw_offset, raw_literal_ty) = match effective_index {
            Expr::Var(var) => (*var, 0, None),
            Expr::Arith(ArithOp::Add, base, offset) => match (base.as_ref(), offset.as_ref()) {
                (Expr::Var(var), Expr::Const(Constant::Int { ty, value })) if *value >= 0 => {
                    let Ok(offset) = u32::try_from(*value) else {
                        return fallback;
                    };
                    (*var, offset, Some(*ty))
                }
                _ => return fallback,
            },
            _ => return fallback,
        };
        let (var, offset, literal_ty) = if let Some(&(base, base_off)) =
            self.index_offsets.get(&raw_var)
            && let Some(total_off) = base_off.checked_add(raw_offset)
        {
            (base, total_off, None)
        } else {
            (raw_var, raw_offset, raw_literal_ty)
        };
        let (value, wide_ty) = match self.locals.get(&var).cloned() {
            Some(crate::kernel::Local::Value(value) | crate::kernel::Local::Var(value)) => {
                let ty = value.ty;
                (value, ty)
            }
            Some(crate::kernel::Local::Widened(word, ty)) if word.ty == Ty::U32 => (word, ty),
            _ => return fallback,
        };
        if !matches!(wide_ty, Ty::I64 | Ty::U64)
            || literal_ty.is_some_and(|ty| {
                !matches!(
                    (wide_ty, ty),
                    (Ty::I64, ScalarType::I64) | (Ty::U64, ScalarType::U64)
                )
            })
            || !self
                .facts
                .proven_in(effective_index, 0, i128::from(u32::MAX))
            || !self
                .facts
                .proven_in(&Expr::Var(var), 0, i128::from(u32::MAX))
        {
            return fallback;
        }
        let Some(buf) = self.buffers.get(param).cloned() else {
            return fallback;
        };
        let Some(bytes) = offset
            .checked_mul(buf.elem.bytes())
            .filter(|n| *n <= i32::MAX as u32)
        else {
            return fallback;
        };
        let key = (param.to_owned(), var, shifted);
        let reg = if let Some(reg) = self.load_bases.get(&key) {
            reg.clone()
        } else {
            let base_ptr = if shifted {
                match self.slab_base(param)? {
                    Some(eff) => eff,
                    None => return fallback,
                }
            } else {
                buf.base
            };
            let reg = self.global_address(&value, &base_ptr, buf.elem, true)?;
            self.load_bases.insert(key, reg.clone());
            reg
        };
        Ok(Some(Addr {
            reg: if bytes == 0 {
                reg
            } else {
                format!("{reg}+{bytes}")
            },
            space: Space::Global,
            elem: buf.elem,
        }))
    }

    /// Whether the range facts prove `index` is in `[0, u32::MAX]`, so a
    /// 64-bit index can narrow to the 32-bit form of `mad.wide`.
    pub(crate) fn fits_u32(&mut self, index: &Expr) -> bool {
        let (Some(low), Some(high)) = self.facts.range(index) else {
            return false;
        };
        low >= 0 && high < i128::from(u32::MAX) + 1
    }

    /// `base + index * size`, as a 64-bit address (global, constant, or local).
    ///
    /// A 64-bit index proven to fit `u32` narrows to `mad.wide.u32`; an
    /// unproven one keeps the 64-bit `mad.lo`.
    pub(crate) fn global_address(
        &mut self,
        index: &Value,
        base: &str,
        elem: Ty,
        fits_u32: bool,
    ) -> Result<String, PrintError> {
        let reg = self.reg(Class::Double);
        let size = elem.bytes();
        match index.ty {
            Ty::U32 => self.line(format!(
                "mad.wide.u32 {reg}, {}, {size}, {base};",
                index.reg
            )),
            Ty::I32 => self.line(format!(
                "mad.wide.s32 {reg}, {}, {size}, {base};",
                index.reg
            )),
            Ty::I64 | Ty::U64 if fits_u32 => {
                let word = self.reg(Class::Word);
                self.line(format!("cvt.u32.u64 {word}, {};", index.reg));
                self.line(format!("mad.wide.u32 {reg}, {word}, {size}, {base};"));
            }
            Ty::I64 | Ty::U64 => self.line(format!(
                "mad.lo.{} {reg}, {}, {size}, {base};",
                index.ty.suffix(),
                index.reg
            )),
            _ => return Err(internal("a buffer index that is not an integer")),
        }
        Ok(reg)
    }

    /// `addr` advanced by `elements` elements, as a bracketed operand.
    pub(crate) fn operand(addr: &Addr, elements: u32) -> String {
        if elements == 0 {
            format!("[{}]", addr.reg)
        } else if let Some((base, off)) = addr.reg.split_once('+')
            && let Ok(base_off) = off.parse::<u64>()
        {
            let total = base_off + u64::from(elements) * u64::from(addr.elem.bytes());
            format!("[{base}+{total}]")
        } else {
            format!("[{}+{}]", addr.reg, elements * addr.elem.bytes())
        }
    }

    /// Load the element at `addr`. `f16` and `bf16` elements widen to `f32`
    /// exactly; a `bool` cell is a byte, and any nonzero byte is true.
    pub(crate) fn load_element(&mut self, addr: &Addr) -> Value {
        let space = addr.space.name();
        if addr.elem == Ty::Bool {
            let byte = self.reg(Class::Word);
            self.line(format!("ld.{space}.u8 {byte}, [{}];", addr.reg));
            let value = self.fresh(Ty::Bool);
            self.line(format!("setp.ne.u32 {}, {byte}, 0;", value.reg));
            return value;
        }
        if addr.elem == Ty::F16 {
            let half = self.reg(Class::Half);
            self.line(format!("ld.{space}.b16 {half}, [{}];", addr.reg));
            let value = self.fresh(Ty::F32);
            self.line(format!("cvt.f32.f16 {}, {half};", value.reg));
            return value;
        }
        if addr.elem == Ty::Bf16 {
            let half = self.reg(Class::Half);
            self.line(format!("ld.{space}.b16 {half}, [{}];", addr.reg));
            let bits = self.reg(Class::Word);
            self.line(format!("cvt.u32.u16 {bits}, {half};"));
            self.line(format!("shl.b32 {bits}, {bits}, 16;"));
            let value = self.fresh(Ty::F32);
            self.line(format!("mov.b32 {}, {bits};", value.reg));
            return value;
        }
        // A narrow integer cell loads into a 32-bit register, sign- or zero-extended by the
        // load, so the value is exact.
        let value = self.fresh(addr.elem.value().unwrap_or(addr.elem));
        self.line(format!(
            "ld.{space}.{} {}, [{}];",
            addr.elem.suffix(),
            value.reg,
            addr.reg
        ));
        value
    }

    /// Store `value` at `addr`. The destination's type applies at the store: a
    /// float value narrows or widens to a float element, rounding to nearest.
    pub(crate) fn store_element(&mut self, addr: &Addr, value: &Value) -> Result<(), PrintError> {
        let space = addr.space.name();
        let elem = addr.elem;
        if elem == Ty::Bool && value.ty == Ty::Bool {
            // A bool cell is a byte holding 0 or 1.
            let byte = self.reg(Class::Word);
            self.line(format!("selp.u32 {byte}, 1, 0, {};", value.reg));
            self.line(format!("st.{space}.u8 [{}], {byte};", addr.reg));
            return Ok(());
        }
        if value.ty == elem {
            self.line(format!(
                "st.{space}.{} [{}], {};",
                elem.suffix(),
                addr.reg,
                value.reg
            ));
            return Ok(());
        }
        match (value.ty, elem) {
            (Ty::F32, Ty::F64) => {
                let wide = self.fresh(Ty::F64);
                self.line(format!("cvt.f64.f32 {}, {};", wide.reg, value.reg));
                self.line(format!("st.{space}.f64 [{}], {};", addr.reg, wide.reg));
            }
            (Ty::F64, Ty::F32) => {
                let narrow = self.fresh(Ty::F32);
                self.line(format!("cvt.rn.f32.f64 {}, {};", narrow.reg, value.reg));
                self.line(format!("st.{space}.f32 [{}], {};", addr.reg, narrow.reg));
            }
            (Ty::F32, Ty::F16) => {
                let half = self.reg(Class::Half);
                self.line(format!("cvt.rn.f16.f32 {half}, {};", value.reg));
                self.line(format!("st.{space}.b16 [{}], {half};", addr.reg));
            }
            (Ty::F32, Ty::Bf16) => {
                let half = self.reg(Class::Half);
                self.line(format!("cvt.rn.bf16.f32 {half}, {};", value.reg));
                self.line(format!("st.{space}.b16 [{}], {half};", addr.reg));
            }
            (from, to) => {
                return Err(internal(format!(
                    "a store of {} to a {} element",
                    from.name(),
                    to.name()
                )));
            }
        }
        Ok(())
    }

    /// A constant, moved into a register.
    pub(crate) fn constant(&mut self, constant: &Constant) -> Result<Value, PrintError> {
        match constant {
            Constant::Bool(value) => {
                // A predicate has no immediate form: compare a zero with itself.
                let zero = self.reg(Class::Word);
                self.line(format!("mov.u32 {zero}, 0;"));
                let out = self.fresh(Ty::Bool);
                let cmp = if *value { "eq" } else { "ne" };
                self.line(format!("setp.{cmp}.u32 {}, {zero}, 0;", out.reg));
                Ok(out)
            }
            Constant::Int {
                ty: ScalarType::U32,
                value,
            } => {
                let value =
                    u32::try_from(*value).map_err(|_| internal("a u32 constant out of range"))?;
                let out = self.fresh(Ty::U32);
                self.line(format!("mov.u32 {}, {value};", out.reg));
                Ok(out)
            }
            Constant::Int {
                ty: ScalarType::I32,
                value,
            } => {
                let value =
                    i32::try_from(*value).map_err(|_| internal("an i32 constant out of range"))?;
                let out = self.fresh(Ty::I32);
                self.line(format!("mov.s32 {}, {value};", out.reg));
                Ok(out)
            }
            Constant::Int {
                ty: narrow @ (ScalarType::I8 | ScalarType::I16),
                value,
            } => {
                let (low, high) = crate::cells::bounds(Ty::of_scalar(*narrow)?);
                if !(low..=high).contains(value) {
                    return Err(internal(format!("a {narrow} constant out of range")));
                }
                let out = self.fresh(Ty::I32);
                self.line(format!("mov.s32 {}, {value};", out.reg));
                Ok(out)
            }
            Constant::Int {
                ty: narrow @ (ScalarType::U8 | ScalarType::U16),
                value,
            } => {
                let (low, high) = crate::cells::bounds(Ty::of_scalar(*narrow)?);
                if !(low..=high).contains(value) {
                    return Err(internal(format!("a {narrow} constant out of range")));
                }
                let out = self.fresh(Ty::U32);
                self.line(format!("mov.u32 {}, {value};", out.reg));
                Ok(out)
            }
            Constant::Int {
                ty: ScalarType::I64,
                value,
            } => {
                let value =
                    i64::try_from(*value).map_err(|_| internal("an i64 constant out of range"))?;
                let out = self.fresh(Ty::I64);
                self.line(format!("mov.s64 {}, {value};", out.reg));
                Ok(out)
            }
            Constant::Int {
                ty: ScalarType::U64,
                value,
            } => {
                let value =
                    u64::try_from(*value).map_err(|_| internal("a u64 constant out of range"))?;
                let out = self.fresh(Ty::U64);
                self.line(format!("mov.u64 {}, {value};", out.reg));
                Ok(out)
            }
            Constant::Float {
                ty: ScalarType::F32,
                value,
            } => {
                let value =
                    radix_kir::semantics::f64_to_f32(*value, radix_kir::ir::Rounding::NearestEven);
                let out = self.fresh(Ty::F32);
                self.line(format!("mov.f32 {}, {};", out.reg, float_literal(value)));
                Ok(out)
            }
            Constant::Float {
                ty: ScalarType::F64,
                value,
            } => {
                let out = self.fresh(Ty::F64);
                self.line(format!("mov.f64 {}, {};", out.reg, double_literal(*value)));
                Ok(out)
            }
            Constant::Int { ty, .. } | Constant::Float { ty, .. } => {
                Err(not_yet(format!("constants of type {ty}")))
            }
        }
    }

    /// A `u32` constant register.
    pub(crate) fn u32_const(&mut self, value: u32) -> String {
        let out = self.reg(Class::Word);
        self.line(format!("mov.u32 {out}, {value};"));
        out
    }

    /// A size expression as a `u32` register.
    pub(crate) fn size(&mut self, size: &Size) -> Result<String, PrintError> {
        Ok(match size {
            Size::Literal(value) => {
                let value = u32::try_from(*value)
                    // target: PTX sizes are 32-bit
                    .map_err(|_| impossible("a size literal above 2^32 - 1"))?;
                self.u32_const(value)
            }
            Size::Extent { buffer, axis } => self.extent_reg(buffer, *axis).ok_or_else(|| {
                internal(format!(
                    "a size that reads extent {buffer}.{axis}, which the kernel does not declare"
                ))
            })?,
            Size::Add(a, b) => self.size_op("add.u32", a, b)?,
            Size::Sub(a, b) => self.size_op("sub.u32", a, b)?,
            Size::Mul(a, b) => self.size_op("mul.lo.u32", a, b)?,
            Size::Min(a, b) => self.size_op("min.u32", a, b)?,
            Size::Max(a, b) => self.size_op("max.u32", a, b)?,
            Size::DivCeil(a, b) => {
                let power = if let Size::Literal(value) = b.as_ref() {
                    u32::try_from(*value).ok().filter(|v| v.is_power_of_two())
                } else {
                    None
                };
                let a = self.size(a)?;
                let b = self.size(b)?;
                // `a / b` and one more for a remainder: `a + b - 1` can pass 2^32.
                let (quotient, rest, inexact, carry, out) = (
                    self.reg(Class::Word),
                    self.reg(Class::Word),
                    self.reg(Class::Pred),
                    self.reg(Class::Word),
                    self.reg(Class::Word),
                );
                if let Some(power) = power {
                    self.line(format!(
                        "shr.u32 {quotient}, {a}, {};",
                        power.trailing_zeros()
                    ));
                    self.line(format!("and.b32 {rest}, {a}, {};", power - 1));
                } else {
                    self.line(format!("div.u32 {quotient}, {a}, {b};"));
                    let product = self.reg(Class::Word);
                    self.line(format!("mul.lo.u32 {product}, {quotient}, {b};"));
                    self.line(format!("sub.u32 {rest}, {a}, {product};"));
                }
                self.line(format!("setp.ne.u32 {inexact}, {rest}, 0;"));
                self.line(format!("selp.u32 {carry}, 1, 0, {inexact};"));
                self.line(format!("add.u32 {out}, {quotient}, {carry};"));
                out
            }
            Size::RoundDown { value, multiple } => {
                let value = self.size(value)?;
                let multiple = self.size(multiple)?;
                let quotient = self.reg(Class::Word);
                self.line(format!("div.u32 {quotient}, {value}, {multiple};"));
                let out = self.reg(Class::Word);
                self.line(format!("mul.lo.u32 {out}, {quotient}, {multiple};"));
                out
            }
        })
    }

    fn size_op(&mut self, op: &str, a: &Size, b: &Size) -> Result<String, PrintError> {
        let a = self.size(a)?;
        let b = self.size(b)?;
        let out = self.reg(Class::Word);
        self.line(format!("{op} {out}, {a}, {b};"));
        Ok(out)
    }

    /// The local `var`.
    pub(crate) fn local(&mut self, var: radix_kir::VarId) -> Result<Value, PrintError> {
        match self.locals.get(&var).cloned() {
            Some(crate::kernel::Local::Value(value) | crate::kernel::Local::Var(value)) => {
                Ok(value)
            }
            Some(crate::kernel::Local::Widened(value, wide)) => self.convert_assigned(&value, wide),
            Some(crate::kernel::Local::ReducedWord(_)) => {
                Err(internal("reduced word used without narrowing"))
            }
            Some(crate::kernel::Local::HalfBits(value)) => {
                let word = self.fresh(Ty::U32);
                self.line(format!("cvt.u32.u16 {}, {};", word.reg, value.reg));
                Ok(word)
            }
            None => Err(internal(format!("variable v{} with no known type", var.0))),
        }
    }
}
