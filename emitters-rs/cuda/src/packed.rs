//! Packed buffers, the integer dot product and half-float widening for the PTX
//! printer.
//!
//! A `Packed` buffer parameter is a 64-bit global byte pointer. `PackedLoad`
//! reads 1, 2 or 4 bytes: an aligned 2- or 4-byte access is one
//! `ld.global.u16`/`ld.global.u32`; otherwise it reads single bytes
//! (`ld.global.u8`, so any byte offset is legal) and joins them little-endian
//! into a `u32`. `IntDot` prints as `sm_80`'s native `dp4a.{s32|u32}.{s32|u32}`. `FloatFromBits` widens binary16 through
//! `cvt.f32.f16` and bfloat16 by shifting the low 16 bits into the high half
//! of an `f32`.

use crate::kernel::KernelPrinter;
use crate::types::{Class, Ty, Value};
use crate::{internal, not_yet};
use radix_kir::ir::{ArithOp, Constant, Expr, FloatBits, Place, StorePolicy};
use radix_kir::param::AlignFact;
use radix_kir::printer::PrintError;
use radix_kir::types::AccessWidth;
use radix_kir::{ScalarType, VarId};

const SWAR_BYTE_MASK: i128 = 0x00ff_00ff;
const SWAR_BYTE_MUL: i128 = 0x0001_0001;
const SWAR_U32_MASK: i128 = 0xffff_ffff;
const SWAR_BYTE_SUM_MAX: i128 = 4 * 255;
const DP4A_ONES_U8X4: u32 = 0x0101_0101;

/// Straight-line algebraic fact tracking 32-bit word idioms for PTX lowering:
/// - portable SWAR 4-byte sum `(((p & 0x00ff00ff) + ((p >> 8) & 0x00ff00ff)) *wrap 65537) as u32 >> 16`
///   (and `+ acc` fusion into `dp4a.u32.u32`),
/// - 32-bit funnel shift `((hi << k) & 0xffff_ffff) | (lo >> (32 - k))` into `shf.r.wrap.b32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SwarFact {
    Alias(VarId),
    EvenBytes(VarId),
    /// Logical right shift `root >> shift` for `1 <= shift <= 31` on a `u32`-bounded word.
    ShrWord(VarId, u8),
    /// Low 32 bits of `root << shift` for `1 <= shift <= 31` on a `u32`-bounded word.
    MaskedShl(VarId, u8),
    OddBytes(VarId),
    BytePairSum(VarId),
    /// 64-bit product `(b0+b1) + ((b0+b1+b2+b3) << 16) + ((b2+b3) << 32)`.
    /// Must be truncated to 32 bits before `>> 16` drops the upper term.
    ByteSumMul64(VarId),
    /// Low 32 bits of `ByteSumMul64`: `(b0+b1) + ((b0+b1+b2+b3) << 16)`.
    ByteSumMul32(VarId),
    /// Four-byte sum `b0 + b1 + b2 + b3` in `[0, 1020]`, lowered as `dp4a.u32.u32(root, 0x01010101, 0)`.
    ByteSum(VarId),
}

impl SwarFact {
    pub(crate) const fn root(self) -> VarId {
        match self {
            Self::Alias(v)
            | Self::EvenBytes(v)
            | Self::ShrWord(v, _)
            | Self::MaskedShl(v, _)
            | Self::OddBytes(v)
            | Self::BytePairSum(v)
            | Self::ByteSumMul64(v)
            | Self::ByteSumMul32(v)
            | Self::ByteSum(v) => v,
        }
    }
}

/// Strip integer casts that preserve the low 32 bits of a non-negative word,
/// reporting whether a 32-bit `u32` truncation occurred along the chain.
fn strip_word_converts(mut expr: &Expr, allow_u32_wrap: bool) -> (&Expr, bool) {
    let mut narrowed_u32 = false;
    while let Expr::Convert {
        value, to, policy, ..
    } = expr
    {
        let ok = match policy {
            StorePolicy::Plain => match to {
                ScalarType::U32 => {
                    narrowed_u32 = true;
                    true
                }
                ScalarType::U64 | ScalarType::I64 => true,
                _ => false,
            },
            StorePolicy::Wrapping => match to {
                ScalarType::U32 if allow_u32_wrap => {
                    narrowed_u32 = true;
                    true
                }
                ScalarType::U64 | ScalarType::I64 => true,
                _ => false,
            },
            _ => false,
        };
        if !ok {
            break;
        }
        expr = value;
    }
    (expr, narrowed_u32)
}

fn match_const_int(expr: &Expr, expected: i128) -> bool {
    matches!(expr, Expr::Const(Constant::Int { value, .. }) if *value == expected)
}

impl KernelPrinter<'_> {
    /// `width` bytes of a packed buffer at `from`'s byte offset, little-endian
    /// into a `u32`.
    pub(crate) fn packed_load(
        &mut self,
        from: &Place,
        width: AccessWidth,
        align: AlignFact,
    ) -> Result<Value, PrintError> {
        let Place::Buffer { param, index } = from else {
            return Err(internal("a packed load outside a buffer parameter"));
        };
        let base = self
            .packed
            .get(param)
            .cloned()
            .ok_or_else(|| internal(format!("`{param}` is not a packed buffer parameter")))?;
        let fits_u32 = self.fits_u32(index);
        let index = self.expr(index)?;
        let addr = self.global_address(&index, &base, Ty::U8, fits_u32)?;
        match (width, align) {
            (AccessWidth::W2, AlignFact::Bytes(bytes)) if bytes >= 2 && bytes.is_multiple_of(2) => {
                let half = self.reg(Class::Half);
                self.line(format!("ld.global.u16 {half}, [{addr}];"));
                let word = self.reg(Class::Word);
                self.line(format!("cvt.u32.u16 {word}, {half};"));
                return Ok(Value::new(word, Ty::U32));
            }
            (AccessWidth::W4, AlignFact::Bytes(bytes)) if bytes >= 4 && bytes.is_multiple_of(4) => {
                let word = self.reg(Class::Word);
                self.line(format!("ld.global.u32 {word}, [{addr}];"));
                return Ok(Value::new(word, Ty::U32));
            }
            _ => {}
        }
        let mut word: Option<String> = None;
        for byte in 0..width.lanes() {
            let loaded = self.reg(Class::Word);
            if byte == 0 {
                self.line(format!("ld.global.u8 {loaded}, [{addr}];"));
            } else {
                self.line(format!("ld.global.u8 {loaded}, [{addr}+{byte}];"));
            }
            let placed = if byte == 0 {
                loaded
            } else {
                let shifted = self.reg(Class::Word);
                self.line(format!("shl.b32 {shifted}, {loaded}, {};", 8 * byte));
                shifted
            };
            word = Some(match word {
                None => placed,
                Some(low) => {
                    let joined = self.reg(Class::Word);
                    self.line(format!("or.b32 {joined}, {low}, {placed};"));
                    joined
                }
            });
        }
        Ok(Value::new(word.unwrap_or_default(), Ty::U32))
    }

    /// `acc` plus the four-lane integer dot product of `a` and `b`.
    pub(crate) fn int_dot(
        &mut self,
        (a, b, acc): (&Expr, &Expr, &Expr),
        (a_signed, b_signed): (bool, bool),
    ) -> Result<Value, PrintError> {
        let a = self.expr(a)?;
        let b = self.expr(b)?;
        let acc = self.expr(acc)?;
        if a.ty != Ty::U32 || b.ty != Ty::U32 || acc.ty != Ty::I32 {
            return Err(not_yet(
                "an integer dot of anything but u32 words and an i32 accumulator",
            ));
        }
        let kind = |signed| if signed { "s32" } else { "u32" };
        let out = self.fresh(Ty::I32);
        self.line(format!(
            "dp4a.{}.{} {}, {}, {}, {};",
            kind(a_signed),
            kind(b_signed),
            out.reg,
            a.reg,
            b.reg,
            acc.reg
        ));
        Ok(out)
    }

    /// A 16-bit float widened from the low half of the `u32` word `bits`.
    pub(crate) fn float_from_bits(
        &mut self,
        bits: &Expr,
        format: FloatBits,
    ) -> Result<Value, PrintError> {
        if format == FloatBits::Half {
            let half = match bits {
                Expr::Var(var) => match self.locals.get(var) {
                    Some(crate::kernel::Local::HalfBits(value)) => Some(value.clone()),
                    _ => None,
                },
                Expr::FloatToBits {
                    value,
                    format: FloatBits::Half,
                } => Some(self.float_to_half(value)?),
                _ => None,
            };
            if let Some(half) = half {
                let out = self.fresh(Ty::F32);
                self.line(format!("cvt.f32.f16 {}, {};", out.reg, half.reg));
                return Ok(out);
            }
        }
        let bits = self.expr(bits)?;
        if bits.ty != Ty::U32 {
            return Err(not_yet("a float widened from anything but a u32 word"));
        }
        let out = self.fresh(Ty::F32);
        match format {
            FloatBits::Half => {
                let half = self.reg(Class::Half);
                self.line(format!("cvt.u16.u32 {half}, {};", bits.reg));
                self.line(format!("cvt.f32.f16 {}, {half};", out.reg));
            }
            FloatBits::Brain => {
                let shifted = self.reg(Class::Word);
                self.line(format!("shl.b32 {shifted}, {}, 16;", bits.reg));
                self.line(format!("mov.b32 {}, {shifted};", out.reg));
            }
        }
        Ok(out)
    }

    pub(crate) fn float_to_half(&mut self, value: &Expr) -> Result<Value, PrintError> {
        let value = self.expr(value)?;
        if value.ty != Ty::F32 {
            return Err(not_yet("float to bits of anything but an f32"));
        }
        let half = self.fresh(Ty::F16);
        self.line(format!("cvt.rn.f16.f32 {}, {};", half.reg, value.reg));
        Ok(half)
    }

    /// An `f32` rounded (nearest-even) to a 16-bit float in the low 16 bits
    /// of a `u32` word.
    pub(crate) fn float_to_bits(
        &mut self,
        value: &Expr,
        format: FloatBits,
    ) -> Result<Value, PrintError> {
        let value = self.expr(value)?;
        if value.ty != Ty::F32 {
            return Err(not_yet("float to bits of anything but an f32"));
        }
        let half = self.reg(Class::Half);
        let op = match format {
            FloatBits::Half => "cvt.rn.f16.f32",
            FloatBits::Brain => "cvt.rn.bf16.f32",
        };
        self.line(format!("{op} {half}, {};", value.reg));
        let out = self.fresh(Ty::U32);
        self.line(format!("cvt.u32.u16 {}, {half};", out.reg));
        Ok(out)
    }

    fn has_u32_word_local(&self, root: VarId) -> bool {
        match self.locals.get(&root) {
            Some(
                crate::kernel::Local::Widened(word, _) | crate::kernel::Local::ReducedWord(word),
            ) => word.ty == Ty::U32,
            Some(crate::kernel::Local::Value(v) | crate::kernel::Local::Var(v)) => {
                matches!(v.ty, Ty::U32 | Ty::I64 | Ty::U64)
            }
            _ => false,
        }
    }

    fn u32_word_reg(&mut self, root: VarId) -> Option<String> {
        match self.locals.get(&root).cloned()? {
            crate::kernel::Local::Widened(word, _) | crate::kernel::Local::ReducedWord(word)
                if word.ty == Ty::U32 =>
            {
                Some(word.reg)
            }
            crate::kernel::Local::Value(v) | crate::kernel::Local::Var(v) => match v.ty {
                Ty::U32 => Some(v.reg),
                Ty::I64 | Ty::U64 => {
                    let word = self.reg(Class::Word);
                    self.line(format!("cvt.u32.u64 {word}, {};", v.reg));
                    Some(word)
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn is_u32_or_wide_expr(&self, expr: &Expr) -> bool {
        self.word_wide_type(expr).is_some()
            || matches!(
                expr,
                Expr::Convert {
                    to: ScalarType::U32,
                    ..
                } | Expr::Const(Constant::Int {
                    ty: ScalarType::U32,
                    ..
                })
            )
            || matches!(
                expr,
                Expr::Var(v)
                    if matches!(
                        self.locals.get(v),
                        Some(
                            crate::kernel::Local::Value(val)
                                | crate::kernel::Local::Var(val)
                                | crate::kernel::Local::ReducedWord(val)
                        ) if val.ty == Ty::U32
                    )
            )
            || matches!(expr, Expr::Arith(_, a, _) if self.is_u32_or_wide_expr(a))
    }

    fn resolve_u32_root(&mut self, expr: &Expr) -> Option<VarId> {
        let (Expr::Var(v), _) = strip_word_converts(expr, false) else {
            return None;
        };
        let root = match self.swar_facts.get(v).copied() {
            Some(SwarFact::Alias(root)) => root,
            Some(_) => return None,
            None => *v,
        };
        if self.locals.contains_key(&root)
            && self
                .facts
                .proven_in(&Expr::Var(root), 0, i128::from(u32::MAX))
        {
            Some(root)
        } else {
            None
        }
    }

    fn resolve_swar_fact(&self, expr: &Expr, allow_u32_wrap: bool) -> Option<(SwarFact, bool)> {
        let (Expr::Var(v), narrowed_u32) = strip_word_converts(expr, allow_u32_wrap) else {
            return None;
        };
        self.swar_facts
            .get(v)
            .copied()
            .map(|fact| (fact, narrowed_u32))
    }

    fn resolve_masked_shl(&mut self, expr: &Expr) -> Option<(VarId, u8)> {
        if let Some((SwarFact::MaskedShl(root, shift), _)) = self.resolve_swar_fact(expr, false) {
            return Some((root, shift));
        }
        let (inner, _) = strip_word_converts(expr, false);
        let (shifted, count) = crate::expressions::masked_word_shift(inner)?;
        if !(1..32).contains(&count) {
            return None;
        }
        let shift = u8::try_from(count).ok()?;
        let root = self.resolve_u32_root(shifted)?;
        Some((root, shift))
    }

    fn resolve_shr_word(&mut self, expr: &Expr) -> Option<(VarId, u8)> {
        if let Some((SwarFact::ShrWord(root, shift), _)) = self.resolve_swar_fact(expr, false) {
            return Some((root, shift));
        }
        let (Expr::Arith(ArithOp::Shr, shifted, count), _) = strip_word_converts(expr, false)
        else {
            return None;
        };
        let count = crate::expressions::immediate_count(count)?;
        if !(1..32).contains(&count) {
            return None;
        }
        let shift = u8::try_from(count).ok()?;
        let root = self.resolve_u32_root(shifted)?;
        Some((root, shift))
    }

    /// Record a straight-line SWAR / funnel-shift algebraic fact for `var = value`.
    pub(crate) fn record_swar_fact(&mut self, var: VarId, value: &Expr) {
        let (inner, narrowed_u32) = strip_word_converts(value, true);
        let fact = match inner {
            Expr::Var(src) if *src != var => match self.swar_facts.get(src).copied() {
                Some(SwarFact::ByteSumMul64(root)) if root != var && narrowed_u32 => {
                    Some(SwarFact::ByteSumMul32(root))
                }
                Some(fact) if fact.root() != var => Some(fact),
                Some(_) => None,
                None if self.locals.contains_key(src)
                    && self
                        .facts
                        .proven_in(&Expr::Var(*src), 0, i128::from(u32::MAX)) =>
                {
                    Some(SwarFact::Alias(*src))
                }
                None => None,
            },
            Expr::Arith(ArithOp::BitAnd, a, b) => {
                if let Some((shifted, count)) = crate::expressions::masked_word_shift(inner)
                    && (1..32).contains(&count)
                    && let Ok(shift) = u8::try_from(count)
                    && let Some(root) = self.resolve_u32_root(shifted).filter(|root| *root != var)
                {
                    Some(SwarFact::MaskedShl(root, shift))
                } else {
                    let u32_masked = if match_const_int(b, SWAR_U32_MASK) {
                        Some(a.as_ref())
                    } else if match_const_int(a, SWAR_U32_MASK) {
                        Some(b.as_ref())
                    } else {
                        None
                    };
                    if let Some(op) = u32_masked
                        && let Some((
                            SwarFact::ByteSumMul64(root) | SwarFact::ByteSumMul32(root),
                            _,
                        )) = self.resolve_swar_fact(op, true)
                        && root != var
                    {
                        Some(SwarFact::ByteSumMul32(root))
                    } else {
                        let operand = if match_const_int(b, SWAR_BYTE_MASK) {
                            Some(a.as_ref())
                        } else if match_const_int(a, SWAR_BYTE_MASK) {
                            Some(b.as_ref())
                        } else {
                            None
                        };
                        operand.and_then(|op| match self.resolve_swar_fact(op, false) {
                            Some((SwarFact::ShrWord(root, 8), _)) if root != var => {
                                Some(SwarFact::OddBytes(root))
                            }
                            _ => match strip_word_converts(op, false).0 {
                                Expr::Arith(ArithOp::Shr, shifted, count)
                                    if crate::expressions::immediate_count(count) == Some(8) =>
                                {
                                    self.resolve_u32_root(shifted)
                                        .filter(|root| *root != var)
                                        .map(SwarFact::OddBytes)
                                }
                                _ => self
                                    .resolve_u32_root(op)
                                    .filter(|root| *root != var)
                                    .map(SwarFact::EvenBytes),
                            },
                        })
                    }
                }
            }
            Expr::Arith(ArithOp::Shr, a, count) => {
                match crate::expressions::immediate_count(count) {
                    Some(16) => match self.resolve_swar_fact(a, true) {
                        Some((SwarFact::ByteSumMul32(root), _))
                        | Some((SwarFact::ByteSumMul64(root), true))
                            if root != var =>
                        {
                            Some(SwarFact::ByteSum(root))
                        }
                        _ => self
                            .resolve_u32_root(a)
                            .filter(|root| *root != var)
                            .map(|root| SwarFact::ShrWord(root, 16)),
                    },
                    Some(shift) if (1..32).contains(&shift) => {
                        u8::try_from(shift).ok().and_then(|shift| {
                            self.resolve_u32_root(a)
                                .filter(|root| *root != var)
                                .map(|root| SwarFact::ShrWord(root, shift))
                        })
                    }
                    _ => None,
                }
            }
            Expr::Arith(ArithOp::Add | ArithOp::WrapAdd, a, b) => {
                match (
                    self.resolve_swar_fact(a, false),
                    self.resolve_swar_fact(b, false),
                ) {
                    (Some((SwarFact::EvenBytes(p), _)), Some((SwarFact::OddBytes(q), _)))
                    | (Some((SwarFact::OddBytes(p), _)), Some((SwarFact::EvenBytes(q), _)))
                        if p == q && p != var =>
                    {
                        Some(SwarFact::BytePairSum(p))
                    }
                    _ => None,
                }
            }
            Expr::Arith(ArithOp::WrapMul | ArithOp::Mul, a, b) => {
                let operand = if match_const_int(b, SWAR_BYTE_MUL) {
                    Some(a.as_ref())
                } else if match_const_int(a, SWAR_BYTE_MUL) {
                    Some(b.as_ref())
                } else {
                    None
                };
                operand.and_then(|op| match self.resolve_swar_fact(op, false) {
                    Some((SwarFact::BytePairSum(p), _)) if p != var => {
                        if narrowed_u32 {
                            Some(SwarFact::ByteSumMul32(p))
                        } else {
                            Some(SwarFact::ByteSumMul64(p))
                        }
                    }
                    _ => None,
                })
            }
            _ => None,
        };
        if let Some(fact) = fact {
            self.swar_facts.insert(var, fact);
        }
    }

    /// Lower `ByteSumMul32(p) >> 16` directly to a single `dp4a.u32.u32(p, 0x01010101, 0)`.
    pub(crate) fn try_swar_byte_sum_dp4a(&mut self, input: &Expr) -> Option<Value> {
        let root = match self.resolve_swar_fact(input, true)? {
            (SwarFact::ByteSumMul32(root), _) => root,
            (SwarFact::ByteSumMul64(root), true) => root,
            _ => return None,
        };
        if !self.is_u32_or_wide_expr(input)
            || !self.has_u32_word_local(root)
            || !self
                .facts
                .proven_in(&Expr::Var(root), 0, i128::from(u32::MAX))
        {
            return None;
        }
        let word_reg = self.u32_word_reg(root)?;
        let out = self.fresh(Ty::U32);
        self.line(format!(
            "dp4a.u32.u32 {}, {word_reg}, {DP4A_ONES_U8X4}, 0;",
            out.reg
        ));
        Some(out)
    }

    /// Fuse `acc + ByteSum(p)` (or `ByteSum(p) + acc`) directly into
    /// `dp4a.u32.u32(p, 0x01010101, acc)` when `acc + 1020 <= u32::MAX`.
    pub(crate) fn try_swar_byte_sum_add_dp4a(
        &mut self,
        value: &Expr,
    ) -> Result<Option<Value>, PrintError> {
        let Expr::Arith(ArithOp::Add | ArithOp::WrapAdd, a, b) = value else {
            return Ok(None);
        };
        let (root, acc_expr) = match (
            self.resolve_swar_fact(a, false),
            self.resolve_swar_fact(b, false),
        ) {
            (Some((SwarFact::ByteSum(root), _)), _) => (root, b.as_ref()),
            (_, Some((SwarFact::ByteSum(root), _))) => (root, a.as_ref()),
            _ => return Ok(None),
        };
        if !self.is_u32_or_wide_expr(value)
            || !self.has_u32_word_local(root)
            || !self
                .facts
                .proven_in(&Expr::Var(root), 0, i128::from(u32::MAX))
        {
            return Ok(None);
        }
        let max_acc = i128::from(u32::MAX) - SWAR_BYTE_SUM_MAX;
        if let (Expr::Const(Constant::Int { value: imm, .. }), _) =
            strip_word_converts(acc_expr, false)
            && (0..=max_acc).contains(imm)
        {
            let Some(word_reg) = self.u32_word_reg(root) else {
                return Ok(None);
            };
            let out = self.fresh(Ty::U32);
            self.line(format!(
                "dp4a.u32.u32 {}, {word_reg}, {DP4A_ONES_U8X4}, {imm};",
                out.reg
            ));
            return Ok(Some(out));
        }
        let (Expr::Var(acc_var), _) = strip_word_converts(acc_expr, false) else {
            return Ok(None);
        };
        if !self.has_u32_word_local(*acc_var)
            || !self.facts.proven_in(&Expr::Var(*acc_var), 0, max_acc)
        {
            return Ok(None);
        }
        let Some(acc_reg) = self.u32_word_reg(*acc_var) else {
            return Ok(None);
        };
        let Some(word_reg) = self.u32_word_reg(root) else {
            return Ok(None);
        };
        let out = self.fresh(Ty::U32);
        self.line(format!(
            "dp4a.u32.u32 {}, {word_reg}, {DP4A_ONES_U8X4}, {acc_reg};",
            out.reg
        ));
        Ok(Some(out))
    }

    /// Lower `((hi << k) & 0xffff_ffff) | (lo >> (32 - k))` directly to
    /// PTX `shf.r.wrap.b32 out, lo, hi, (32 - k)`.
    pub(crate) fn try_funnel_shift_b32(&mut self, value: &Expr) -> Option<Value> {
        let Expr::Arith(ArithOp::BitOr, a, b) = value else {
            return None;
        };
        let ((hi, shl_k), (lo, shr_c)) =
            match (self.resolve_masked_shl(a), self.resolve_shr_word(b)) {
                (Some(shl), Some(shr)) => (shl, shr),
                _ => match (self.resolve_masked_shl(b), self.resolve_shr_word(a)) {
                    (Some(shl), Some(shr)) => (shl, shr),
                    _ => return None,
                },
            };
        if u16::from(shl_k) + u16::from(shr_c) != 32
            || !self.is_u32_or_wide_expr(value)
            || !self.has_u32_word_local(hi)
            || !self.has_u32_word_local(lo)
            || !self
                .facts
                .proven_in(&Expr::Var(hi), 0, i128::from(u32::MAX))
            || !self
                .facts
                .proven_in(&Expr::Var(lo), 0, i128::from(u32::MAX))
        {
            return None;
        }
        let lo_reg = self.u32_word_reg(lo)?;
        let hi_reg = self.u32_word_reg(hi)?;
        let out = self.fresh(Ty::U32);
        self.line(format!(
            "shf.r.wrap.b32 {}, {lo_reg}, {hi_reg}, {shr_c};",
            out.reg
        ));
        Some(out)
    }
}
