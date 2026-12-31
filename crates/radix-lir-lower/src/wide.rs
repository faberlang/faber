//! Fixed-limb wide integer (`signed[129..=65535]`, `unsigned[129..=65535]`) and
//! wide raw-bits (`bits[65..=65535]`) lowering over `faber-rt-v1`.
//!
//! Values live inline in caller-owned stack slots matching `runtime/clif`'s
//! `WideLimbsHeader + [u64; limb_count]` layout (`8 + ceil(bits / 64) * 8` bytes,
//! 8-byte aligned). Representing wide values as `ValueRepr::Physical(PhysicalLayout)`
//! with `AggregateLayoutKind::WideLimbs` gives stack slots, `sret` returns,
//! pointer-passed parameters, aggregate fields, and overlap-safe copies for free.

use crate::aggregate::LoweredValue;
use crate::layout::{AggregateLayoutKind, HandleKind, PhysicalLayout, ValueRepr, peel_aliases};
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy, refuse};
use radix_lir::{
    AlignFact, Block, CmpOp, Constant, ConvertOp, Inst, MemFlags, Op, TrapKind, Ty, ValId,
};
use radix_mir_core::{
    MirBinOp, MirConstant, MirConversion, MirOperand, MirPlace, MirUnOp, MirValue, MirValueKind,
};
use radix_types::{NumericWidth, Primitive, Type};

/// Store policy carried by a `WideLimbs` representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum WideIntPolicy {
    Trapping,
    Wrapping,
    Saturating,
}

impl WideIntPolicy {
    pub(crate) const fn code(self) -> i32 {
        match self {
            Self::Trapping => 0,
            Self::Wrapping => 1,
            Self::Saturating => 2,
        }
    }

    const fn from_scalar(policy: ScalarPolicy) -> Self {
        match policy {
            ScalarPolicy::WrappingSigned | ScalarPolicy::WrappingUnsigned => Self::Wrapping,
            ScalarPolicy::SaturatingSigned | ScalarPolicy::SaturatingUnsigned => Self::Saturating,
            _ => Self::Trapping,
        }
    }
}

/// Unpacked specification of an `AggregateLayoutKind::WideLimbs` slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WideLimbsSpec {
    pub(crate) bits: u16,
    pub(crate) signed: bool,
    pub(crate) is_bits: bool,
    pub(crate) policy: WideIntPolicy,
}

impl WideLimbsSpec {
    pub(crate) const fn layout(self) -> PhysicalLayout {
        wide_limbs_layout(self.bits, self.signed, self.is_bits, self.policy)
    }
}

/// Build the canonical `PhysicalLayout` for a fixed-limb wide slot.
pub(crate) const fn wide_limbs_layout(
    bits: u16,
    signed: bool,
    is_bits: bool,
    policy: WideIntPolicy,
) -> PhysicalLayout {
    let limb_count = (bits as u32).div_ceil(64);
    PhysicalLayout {
        size: 8 + limb_count * 8,
        align: 8,
        kind: AggregateLayoutKind::WideLimbs {
            bits,
            signed,
            is_bits,
            policy,
        },
    }
}

/// Extract [`WideLimbsSpec`] from a [`PhysicalLayout`] when it represents wide limbs.
pub(crate) const fn wide_spec(layout: &PhysicalLayout) -> Option<WideLimbsSpec> {
    match layout.kind {
        AggregateLayoutKind::WideLimbs {
            bits,
            signed,
            is_bits,
            policy,
        } => Some(WideLimbsSpec {
            bits,
            signed,
            is_bits,
            policy,
        }),
        _ => None,
    }
}

/// Classify a semantic [`Type`] as `ValueRepr::Physical(WideLimbs)` when it exceeds
/// native LIR scalar widths (`signed`/`unsigned` > 128 bits, or `bits` > 64 bits).
pub(crate) fn classify_wide_type(ty: &Type) -> Option<ValueRepr> {
    let (bits, signed, is_bits, policy) = match ty {
        Type::SizedNumeric(Primitive::Int, NumericWidth::SignedBits(w)) if *w > 128 => {
            (*w, true, false, WideIntPolicy::Trapping)
        }
        Type::SizedNumeric(Primitive::Int, NumericWidth::UnsignedBits(w)) if *w > 128 => {
            (*w, false, false, WideIntPolicy::Trapping)
        }
        Type::ModularWord(NumericWidth::SignedBits(w)) if *w > 128 => {
            (*w, true, false, WideIntPolicy::Wrapping)
        }
        Type::ModularWord(NumericWidth::UnsignedBits(w)) if *w > 128 => {
            (*w, false, false, WideIntPolicy::Wrapping)
        }
        Type::SaturatingWord(NumericWidth::SignedBits(w)) if *w > 128 => {
            (*w, true, false, WideIntPolicy::Saturating)
        }
        Type::SaturatingWord(NumericWidth::UnsignedBits(w)) if *w > 128 => {
            (*w, false, false, WideIntPolicy::Saturating)
        }
        Type::Bits(w) if w.bits() > 64 => (w.bits_u16(), false, true, WideIntPolicy::Wrapping),
        _ => return None,
    };
    Some(ValueRepr::Physical(wide_limbs_layout(
        bits, signed, is_bits, policy,
    )))
}

fn split_i128_le(value: i128) -> (i64, i64) {
    let bytes = value.to_le_bytes();
    let lo = i64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let hi = i64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    (lo, hi)
}

fn wide_int_target(ty: &Type) -> Option<(WideIntPolicy, u16, bool)> {
    match ty {
        Type::SizedNumeric(Primitive::Int, w) if w.is_wide_int() => Some((
            WideIntPolicy::Trapping,
            w.int_bit_width()?,
            w.is_signed_int(),
        )),
        Type::ModularWord(w) if w.is_wide_int() => Some((
            WideIntPolicy::Wrapping,
            w.int_bit_width()?,
            w.is_signed_int(),
        )),
        Type::SaturatingWord(w) if w.is_wide_int() => Some((
            WideIntPolicy::Saturating,
            w.int_bit_width()?,
            w.is_signed_int(),
        )),
        _ => None,
    }
}

fn is_int_or_wide_scalar(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Int | Primitive::Signed)
            | Type::SizedNumeric(Primitive::Int, _)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
    )
}

fn is_float_ty(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, _)
            | Type::PolicyFloat(_, _)
    )
}

fn wide_radix_hint(params: &[String]) -> Option<i32> {
    if params.is_empty() {
        return Some(10);
    }
    if params.len() != 1 {
        return None;
    }
    match params[0].as_str() {
        "bin" => Some(2),
        "oct" => Some(8),
        "hex" => Some(16),
        "dec" => Some(10),
        _ => None,
    }
}

fn wide_rounding_hint(params: &[String]) -> Option<i32> {
    if params.is_empty() {
        return Some(3);
    }
    if params.len() != 1 {
        return None;
    }
    match params[0].as_str() {
        "floor" => Some(0),
        "ceil" => Some(1),
        "half_even" => Some(2),
        "trunc" => Some(3),
        _ => None,
    }
}

/// Parse a `MirConstant::Magnus` decimal string into a native `Ty::I128` constant.
pub(crate) fn parse_magnus_for_i128(digits: &str, info: ScalarInfo) -> Option<Constant> {
    if info.ty != Ty::I128 {
        return None;
    }
    if info.is_unsigned() {
        let v = digits.parse::<u128>().ok()?;
        Some(Constant::I128(v.cast_signed()))
    } else {
        let v = digits.parse::<i128>().ok()?;
        Some(Constant::I128(v))
    }
}

fn cmp_cc(op: MirBinOp) -> Option<CmpOp> {
    match op {
        MirBinOp::Eq => Some(CmpOp::Eq),
        MirBinOp::NotEq => Some(CmpOp::Ne),
        MirBinOp::Lt => Some(CmpOp::SLt),
        MirBinOp::LtEq => Some(CmpOp::SLe),
        MirBinOp::Gt => Some(CmpOp::SGt),
        MirBinOp::GtEq => Some(CmpOp::SGe),
        _ => None,
    }
}

impl FnLowerer<'_> {
    fn alloc_wide_slot(&mut self, insts: &mut Vec<Inst>, layout: &PhysicalLayout) -> ValId {
        self.alloc_wide_slot_val(insts, layout).0
    }

    fn alloc_wide_slot_val(
        &mut self,
        insts: &mut Vec<Inst>,
        layout: &PhysicalLayout,
    ) -> (ValId, crate::aggregate::PhysicalOrigin) {
        let slot = self.alloc_layout_slot(layout.size, layout.align);
        let addr = self.emit_stack_addr(insts, slot);
        (addr, crate::aggregate::PhysicalOrigin::FreshSlot(slot))
    }

    fn wide_const_arg(&mut self, insts: &mut Vec<Inst>, v: i32) -> ValId {
        self.emit_const(insts, Constant::I32(v))
    }

    fn wide_suffix_args(&mut self, insts: &mut Vec<Inst>, suffix: Option<&str>) -> (ValId, ValId) {
        match suffix {
            Some(text) if !text.is_empty() => {
                let id = self.data.intern_raw_utf8(text);
                let ptr = self.emit_data_addr(insts, id);
                let len =
                    self.emit_const(insts, Constant::I64(i64::try_from(text.len()).unwrap_or(0)));
                (ptr, len)
            }
            _ => (
                self.emit_const(insts, Constant::NullPtr),
                self.emit_const(insts, Constant::I64(0)),
            ),
        }
    }

    /// Materialize an integer constant directly into a freshly allocated `WideLimbs` stack slot.
    pub(crate) fn lower_wide_constant(
        &mut self,
        c: &MirConstant,
        spec: WideLimbsSpec,
        insts: &mut Vec<Inst>,
    ) -> Result<LoweredValue, LowerError> {
        let layout = spec.layout();
        let (out, origin) = self.alloc_wide_slot_val(insts, &layout);
        let bits_v = self.wide_const_arg(insts, i32::from(spec.bits));
        let signed_v = self.wide_const_arg(insts, i32::from(spec.signed));
        let is_bits_v = self.wide_const_arg(insts, i32::from(spec.is_bits));
        match c {
            MirConstant::Int(v) => {
                let raw = self.emit_const(insts, Constant::I64(*v));
                let imp = self.imports.wide_limbs_from_i64();
                self.call_rt_import_void(insts, imp, &[out, raw, bits_v, signed_v, is_bits_v]);
            }
            MirConstant::UInt(v) => {
                let raw = self.emit_const(insts, Constant::I64(v.cast_signed()));
                let imp = self.imports.wide_limbs_from_u64();
                self.call_rt_import_void(insts, imp, &[out, raw, bits_v, signed_v, is_bits_v]);
            }
            MirConstant::Magnus(digits) => {
                let id = self.data.intern_raw_utf8(digits);
                let ptr = self.emit_data_addr(insts, id);
                let len = self.emit_const(
                    insts,
                    Constant::I64(i64::try_from(digits.len()).unwrap_or(0)),
                );
                let imp = self.imports.wide_limbs_from_dec();
                self.call_rt_import_void(insts, imp, &[out, ptr, len, bits_v, signed_v, is_bits_v]);
            }
            _ => return Err(refuse("non-int-wide-constant", &self.name)),
        }
        Ok(LoweredValue::Physical {
            addr: out,
            layout,
            base_place: origin,
        })
    }

    /// Materialize a `LoweredValue` (wide limbs or any integer/bits/bool scalar) into a
    /// wide-limbs slot pointer for `faber-rt-v1` wide helpers.
    pub(crate) fn promote_to_wide_limbs(
        &mut self,
        val: LoweredValue,
        dst_bits: u16,
        dst_signed: bool,
        dst_is_bits: bool,
        insts: &mut Vec<Inst>,
    ) -> Result<ValId, LowerError> {
        match val {
            LoweredValue::Physical { addr, layout, .. } if wide_spec(&layout).is_some() => Ok(addr),
            LoweredValue::Scalar(v, info) if !info.ty.is_float() => {
                if info.policy == ScalarPolicy::Bool {
                    let wide_v = self.emit_convert(insts, ConvertOp::ZExt, v, Ty::I64);
                    let layout = wide_limbs_layout(
                        dst_bits,
                        dst_signed,
                        dst_is_bits,
                        WideIntPolicy::Wrapping,
                    );
                    let out = self.alloc_wide_slot(insts, &layout);
                    let bits_v = self.wide_const_arg(insts, i32::from(dst_bits));
                    let signed_v = self.wide_const_arg(insts, i32::from(dst_signed));
                    let is_bits_v = self.wide_const_arg(insts, i32::from(dst_is_bits));
                    let imp = self.imports.wide_limbs_from_u64();
                    self.call_rt_import_void(
                        insts,
                        imp,
                        &[out, wide_v, bits_v, signed_v, is_bits_v],
                    );
                    Ok(out)
                } else if info.ty == Ty::I128 {
                    let target_bits = if dst_is_bits {
                        dst_bits
                    } else {
                        dst_bits.max(128)
                    };
                    let layout = wide_limbs_layout(
                        target_bits,
                        info.is_signed_int() && !dst_is_bits,
                        dst_is_bits,
                        WideIntPolicy::Wrapping,
                    );
                    let out = self.alloc_wide_slot(insts, &layout);
                    let (lo, hi) = self.split_wide_to_i64_pair(insts, v, info);
                    let bits_v = self.wide_const_arg(insts, i32::from(target_bits));
                    let signed_v =
                        self.wide_const_arg(insts, i32::from(info.is_signed_int() && !dst_is_bits));
                    let is_bits_v = self.wide_const_arg(insts, i32::from(dst_is_bits));
                    let imp = self.imports.wide_limbs_from_i128();
                    self.call_rt_import_void(
                        insts,
                        imp,
                        &[out, lo, hi, bits_v, signed_v, is_bits_v],
                    );
                    Ok(out)
                } else if info.is_signed_int() {
                    let target_bits = if dst_is_bits {
                        dst_bits
                    } else {
                        dst_bits.max(64)
                    };
                    let layout = wide_limbs_layout(
                        target_bits,
                        !dst_is_bits,
                        dst_is_bits,
                        WideIntPolicy::Wrapping,
                    );
                    let out = self.alloc_wide_slot(insts, &layout);
                    let wide_v = self.fit_extend(insts, v, info, Ty::I64);
                    let bits_v = self.wide_const_arg(insts, i32::from(target_bits));
                    let signed_v = self.wide_const_arg(insts, i32::from(!dst_is_bits));
                    let is_bits_v = self.wide_const_arg(insts, i32::from(dst_is_bits));
                    let imp = self.imports.wide_limbs_from_i64();
                    self.call_rt_import_void(
                        insts,
                        imp,
                        &[out, wide_v, bits_v, signed_v, is_bits_v],
                    );
                    Ok(out)
                } else {
                    let target_bits = if dst_is_bits {
                        dst_bits
                    } else {
                        dst_bits.max(64)
                    };
                    let layout =
                        wide_limbs_layout(target_bits, false, dst_is_bits, WideIntPolicy::Wrapping);
                    let out = self.alloc_wide_slot(insts, &layout);
                    let wide_v = self.fit_extend(insts, v, info, Ty::I64);
                    let bits_v = self.wide_const_arg(insts, i32::from(target_bits));
                    let signed_v = self.wide_const_arg(insts, 0);
                    let is_bits_v = self.wide_const_arg(insts, i32::from(dst_is_bits));
                    let imp = self.imports.wide_limbs_from_u64();
                    self.call_rt_import_void(
                        insts,
                        imp,
                        &[out, wide_v, bits_v, signed_v, is_bits_v],
                    );
                    Ok(out)
                }
            }
            _ => Err(refuse("wide-operand-promote", &self.name)),
        }
    }

    /// Lower any `MirValue` whose destination representation is `AggregateLayoutKind::WideLimbs`.
    pub(crate) fn try_lower_wide_value(
        &mut self,
        value: &MirValue,
        dst_layout: &PhysicalLayout,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Option<LoweredValue>, LowerError> {
        let Some(dst_spec) = wide_spec(dst_layout) else {
            return Ok(None);
        };
        let lowered = match &value.kind {
            MirValueKind::Operand(op) => {
                let hint = ValueRepr::Physical(dst_layout.clone());
                let val = self.lower_typed_operand(op, cursor, completed, Some(&hint))?;
                self.coerce_to_wide(val, dst_spec, cursor, completed)?
            }
            MirValueKind::Unary { op, operand } => {
                self.lower_wide_unary(*op, operand, dst_spec, cursor, completed)?
            }
            MirValueKind::Binary { op, lhs, rhs } => {
                self.lower_wide_binary(*op, lhs, rhs, dst_spec, cursor, completed)?
            }
            MirValueKind::Closure(_) => return Err(refuse("closure-value", &self.name)),
            MirValueKind::TensorExtent { .. } => return Err(refuse("tensor-extent", &self.name)),
            MirValueKind::Option(_) => return Err(refuse("option-op", &self.name)),
        };
        Ok(Some(lowered))
    }

    /// Coerce a scalar or wide-limbs value into a destination `WideLimbs` slot.
    pub(crate) fn coerce_to_wide(
        &mut self,
        val: LoweredValue,
        dst_spec: WideLimbsSpec,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        if let LoweredValue::Physical {
            addr,
            layout,
            base_place,
        } = &val
            && wide_spec(layout) == Some(dst_spec)
        {
            return Ok(LoweredValue::Physical {
                addr: *addr,
                layout: layout.clone(),
                base_place: base_place.clone(),
            });
        }
        let dst_layout = dst_spec.layout();
        let src_ptr = self.promote_to_wide_limbs(
            val,
            dst_spec.bits,
            dst_spec.signed,
            dst_spec.is_bits,
            &mut cursor.insts,
        )?;
        let (out, origin) = self.alloc_wide_slot_val(&mut cursor.insts, &dst_layout);
        if dst_spec.is_bits {
            let bits_v = self.wide_const_arg(&mut cursor.insts, i32::from(dst_spec.bits));
            let signed_v = self.wide_const_arg(&mut cursor.insts, 0);
            let is_bits_v = self.wide_const_arg(&mut cursor.insts, 1);
            let imp = self.imports.wide_limbs_reinterpret();
            self.call_rt_import_void(
                &mut cursor.insts,
                imp,
                &[out, src_ptr, bits_v, signed_v, is_bits_v],
            );
        } else {
            let bits_v = self.wide_const_arg(&mut cursor.insts, i32::from(dst_spec.bits));
            let signed_v = self.wide_const_arg(&mut cursor.insts, i32::from(dst_spec.signed));
            let policy_v = self.wide_const_arg(&mut cursor.insts, dst_spec.policy.code());
            let (suf_ptr, suf_len) = self.wide_suffix_args(&mut cursor.insts, None);
            let imp = self.imports.wide_limbs_store();
            self.call_rt_import_void(
                &mut cursor.insts,
                imp,
                &[out, src_ptr, bits_v, signed_v, policy_v, suf_ptr, suf_len],
            );
            if dst_spec.policy == WideIntPolicy::Trapping {
                self.emit_wide_status_trap_into(cursor, completed, TrapKind::StoreOverflow);
            }
        }
        Ok(LoweredValue::Physical {
            addr: out,
            layout: dst_layout,
            base_place: origin,
        })
    }

    fn lower_wide_unary(
        &mut self,
        op: MirUnOp,
        operand: &MirOperand,
        dst_spec: WideLimbsSpec,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let hint = ValueRepr::Physical(dst_spec.layout());
        let src_val = self.lower_typed_operand(operand, cursor, completed, Some(&hint))?;
        let src_ptr = self.promote_to_wide_limbs(
            src_val,
            dst_spec.bits,
            dst_spec.signed,
            dst_spec.is_bits,
            &mut cursor.insts,
        )?;
        let out_layout = dst_spec.layout();
        let (out, origin) = self.alloc_wide_slot_val(&mut cursor.insts, &out_layout);
        let bits_v = self.wide_const_arg(&mut cursor.insts, i32::from(dst_spec.bits));
        if dst_spec.is_bits {
            if op != MirUnOp::BitNot {
                return Err(refuse("wide-bits-unary-op", &self.name));
            }
            let imp = self.imports.wide_bits_not();
            self.call_rt_import_void(&mut cursor.insts, imp, &[out, src_ptr, bits_v]);
        } else {
            let op_code = match op {
                MirUnOp::Neg => 0,
                MirUnOp::BitNot => 1,
                _ => return Err(refuse("wide-int-unary-op", &self.name)),
            };
            let op_v = self.wide_const_arg(&mut cursor.insts, op_code);
            let signed_v = self.wide_const_arg(&mut cursor.insts, i32::from(dst_spec.signed));
            let imp = self.imports.wide_limbs_unop();
            self.call_rt_import_void(
                &mut cursor.insts,
                imp,
                &[out, op_v, src_ptr, bits_v, signed_v],
            );
        }
        Ok(LoweredValue::Physical {
            addr: out,
            layout: out_layout,
            base_place: origin,
        })
    }

    fn lower_wide_binary(
        &mut self,
        op: MirBinOp,
        lhs_op: &MirOperand,
        rhs_op: &MirOperand,
        dst_spec: WideLimbsSpec,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let base_op = op.without_word_route();
        let hint = ValueRepr::Physical(dst_spec.layout());
        let lhs_val = self.lower_typed_operand(lhs_op, cursor, completed, Some(&hint))?;
        let rhs_hint = if matches!(base_op, MirBinOp::Shl | MirBinOp::Shr) {
            None
        } else {
            Some(&hint)
        };
        let rhs_val = self.lower_typed_operand(rhs_op, cursor, completed, rhs_hint)?;
        let out_layout = dst_spec.layout();
        let (out, origin) = self.alloc_wide_slot_val(&mut cursor.insts, &out_layout);
        let bits_v = self.wide_const_arg(&mut cursor.insts, i32::from(dst_spec.bits));

        if dst_spec.is_bits {
            let lhs_ptr =
                self.promote_to_wide_limbs(lhs_val, dst_spec.bits, false, true, &mut cursor.insts)?;
            match base_op {
                MirBinOp::BitAnd | MirBinOp::BitOr | MirBinOp::BitXor => {
                    let op_code = match base_op {
                        MirBinOp::BitAnd => 0,
                        MirBinOp::BitOr => 1,
                        _ => 2,
                    };
                    let rhs_ptr = self.promote_to_wide_limbs(
                        rhs_val,
                        dst_spec.bits,
                        false,
                        true,
                        &mut cursor.insts,
                    )?;
                    let op_v = self.wide_const_arg(&mut cursor.insts, op_code);
                    let imp = self.imports.wide_bits_binop();
                    self.call_rt_import_void(
                        &mut cursor.insts,
                        imp,
                        &[out, op_v, lhs_ptr, rhs_ptr, bits_v],
                    );
                }
                MirBinOp::Shl | MirBinOp::Shr => {
                    let (lo, hi) = self.wide_shift_count_pair(rhs_val, &mut cursor.insts)?;
                    let op_v =
                        self.wide_const_arg(&mut cursor.insts, i32::from(base_op == MirBinOp::Shr));
                    let imp = self.imports.wide_bits_shift();
                    self.call_rt_import_void(
                        &mut cursor.insts,
                        imp,
                        &[out, op_v, lhs_ptr, lo, hi, bits_v],
                    );
                }
                _ => return Err(refuse("wide-bits-binary-op", &self.name)),
            }
            return Ok(LoweredValue::Physical {
                addr: out,
                layout: out_layout,
                base_place: origin,
            });
        }

        let op_code = match base_op {
            MirBinOp::Add => 0,
            MirBinOp::Sub => 1,
            MirBinOp::Mul => 2,
            MirBinOp::Div => 3,
            MirBinOp::Mod => 4,
            MirBinOp::BitAnd => 5,
            MirBinOp::BitOr => 6,
            MirBinOp::BitXor => 7,
            MirBinOp::Shl => 8,
            MirBinOp::Shr => 9,
            _ => return Err(refuse("wide-int-binary-op", &self.name)),
        };
        let lhs_ptr = self.promote_to_wide_limbs(
            lhs_val,
            dst_spec.bits,
            dst_spec.signed,
            false,
            &mut cursor.insts,
        )?;
        let rhs_ptr = self.promote_to_wide_limbs(
            rhs_val,
            dst_spec.bits,
            dst_spec.signed,
            false,
            &mut cursor.insts,
        )?;
        let op_v = self.wide_const_arg(&mut cursor.insts, op_code);
        let signed_v = self.wide_const_arg(&mut cursor.insts, i32::from(dst_spec.signed));
        let is_modular_div =
            op.word_route_width().is_some() || matches!(dst_spec.policy, WideIntPolicy::Wrapping);
        if matches!(base_op, MirBinOp::Div | MirBinOp::Mod) && is_modular_div {
            let zero_ptr = self.alloc_wide_slot(&mut cursor.insts, &out_layout);
            let zero_v = self.emit_const(&mut cursor.insts, Constant::I64(0));
            let is_bits_v = self.wide_const_arg(&mut cursor.insts, 0);
            let from_i64 = self.imports.wide_limbs_from_i64();
            self.call_rt_import_void(
                &mut cursor.insts,
                from_i64,
                &[zero_ptr, zero_v, bits_v, signed_v, is_bits_v],
            );
            let cmp_imp = self.imports.wide_limbs_cmp();
            let cmp_res =
                self.call_rt_import_val(&mut cursor.insts, cmp_imp, &[rhs_ptr, zero_ptr], Ty::I32);
            let zero_i32 = self.emit_const(&mut cursor.insts, Constant::I32(0));
            let is_zero = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, cmp_res, zero_i32);
            self.emit_message_trap_branch(
                cursor,
                completed,
                is_zero,
                radix_runtime_contract::trap::text::MODULUS_DIVISION_FAILED,
                radix_abi::TRAP_KIND_PROGRAM_LOGIC,
                TrapKind::DivisionByZero,
            );
        }
        let imp = self.imports.wide_limbs_binop();
        self.call_rt_import_void(
            &mut cursor.insts,
            imp,
            &[out, op_v, lhs_ptr, rhs_ptr, bits_v, signed_v],
        );
        Ok(LoweredValue::Physical {
            addr: out,
            layout: out_layout,
            base_place: origin,
        })
    }

    fn wide_shift_count_pair(
        &mut self,
        rhs: LoweredValue,
        insts: &mut Vec<Inst>,
    ) -> Result<(ValId, ValId), LowerError> {
        match rhs {
            LoweredValue::Scalar(v, info) if !info.ty.is_float() => {
                Ok(self.split_wide_to_i64_pair(insts, v, info))
            }
            LoweredValue::Physical { addr, layout, .. } if wide_spec(&layout).is_some() => {
                // Saturate shift count into `[i64::MIN, i64::MAX]` so negative stays negative
                // and huge positive stays strictly above every valid `bits <= 65535`.
                let (lo_lo, lo_hi) = split_i128_le(i128::from(i64::MIN));
                let (hi_lo, hi_hi) = split_i128_le(i128::from(i64::MAX));
                let lo_lo_v = self.emit_const(insts, Constant::I64(lo_lo));
                let lo_hi_v = self.emit_const(insts, Constant::I64(lo_hi));
                let hi_lo_v = self.emit_const(insts, Constant::I64(hi_lo));
                let hi_hi_v = self.emit_const(insts, Constant::I64(hi_hi));
                let sat_v = self.wide_const_arg(insts, WideIntPolicy::Saturating.code());
                let (suf_ptr, suf_len) = self.wide_suffix_args(insts, None);
                let imp = self.imports.wide_limbs_to_narrow_store();
                let lo = self.call_rt_import_val(
                    insts,
                    imp,
                    &[
                        addr, lo_lo_v, lo_hi_v, hi_lo_v, hi_hi_v, sat_v, suf_ptr, suf_len,
                    ],
                    Ty::I64,
                );
                let hi_imp = self.imports.wide_hi();
                let hi = self.call_rt_import_val(insts, hi_imp, &[], Ty::I64);
                Ok((lo, hi))
            }
            _ => Err(refuse("wide-shift-count", &self.name)),
        }
    }

    fn peek_wide_spec(
        &self,
        op: &MirOperand,
        block_vals: &std::collections::HashMap<radix_mir_core::MirValueId, LoweredValue>,
    ) -> Option<WideLimbsSpec> {
        match self.peek_operand_repr(op, block_vals)? {
            ValueRepr::Physical(layout) => wide_spec(&layout),
            _ => None,
        }
    }

    /// Lower a binary arithmetic/bitwise/shift operation whose destination is a narrow
    /// scalar (`i8..=i128`, `u8..=u128`) when at least one operand is `WideLimbs`.
    pub(crate) fn try_lower_wide_binary_to_scalar(
        &mut self,
        op: MirBinOp,
        lhs_op: &MirOperand,
        rhs_op: &MirOperand,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Option<(ValId, ScalarInfo)>, LowerError> {
        if dst_info.ty.is_float() || dst_info.policy == ScalarPolicy::Bool {
            return Ok(None);
        }
        let l_spec = self.peek_wide_spec(lhs_op, &cursor.block_vals);
        let r_spec = self.peek_wide_spec(rhs_op, &cursor.block_vals);
        let Some(primary) = (match (l_spec, r_spec) {
            (Some(l), Some(r)) => Some(WideLimbsSpec {
                bits: l.bits.max(r.bits),
                signed: l.signed || r.signed,
                is_bits: l.is_bits && r.is_bits,
                policy: l.policy,
            }),
            (Some(s), None) | (None, Some(s)) => Some(s),
            (None, None) => None,
        }) else {
            return Ok(None);
        };
        let lowered = self.lower_wide_binary(op, lhs_op, rhs_op, primary, cursor, completed)?;
        let LoweredValue::Physical { addr: res_ptr, .. } = lowered else {
            return Err(refuse("wide-int-binary-op", &self.name));
        };
        let narrowed = self.narrow_wide_to_scalar(res_ptr, dst_info, None, cursor, completed)?;
        Ok(Some((narrowed, dst_info)))
    }

    /// Lower comparisons when either operand is a `WideLimbs` value (including
    /// mixed wide-vs-scalar, wide-vs-float, and wide-bits comparisons).
    pub(crate) fn try_lower_wide_cmp(
        &mut self,
        op: MirBinOp,
        lhs_op: &MirOperand,
        rhs_op: &MirOperand,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Option<(ValId, ScalarInfo)>, LowerError> {
        let Some(cc) = cmp_cc(op) else {
            return Ok(None);
        };
        let l_spec = self.peek_wide_spec(lhs_op, &cursor.block_vals);
        let r_spec = self.peek_wide_spec(rhs_op, &cursor.block_vals);
        let Some(primary) = l_spec.or(r_spec) else {
            return Ok(None);
        };
        let hint = ValueRepr::Physical(primary.layout());
        let lhs_val = self.lower_typed_operand(lhs_op, cursor, completed, Some(&hint))?;
        let rhs_val = self.lower_typed_operand(rhs_op, cursor, completed, Some(&hint))?;

        // Wide integer vs float comparison.
        let float_case = match (&lhs_val, &rhs_val) {
            (LoweredValue::Physical { addr, layout, .. }, LoweredValue::Scalar(f, f_info))
                if f_info.ty.is_float() && wide_spec(layout).is_some() =>
            {
                Some((*addr, *f, *f_info, false))
            }
            (LoweredValue::Scalar(f, f_info), LoweredValue::Physical { addr, layout, .. })
                if f_info.ty.is_float() && wide_spec(layout).is_some() =>
            {
                Some((*addr, *f, *f_info, true))
            }
            _ => None,
        };
        if let Some((w_ptr, f_val, f_info, reversed)) = float_case {
            let f64_val = self.widen_scalar(&mut cursor.insts, f_val, f_info, Ty::F64);
            let imp = self.imports.wide_limbs_cmp_float();
            let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[w_ptr, f64_val], Ty::I32);
            let two = self.wide_const_arg(&mut cursor.insts, 2);
            let is_nan = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, ord, two);
            let eff_op = if reversed {
                match op {
                    MirBinOp::Lt => MirBinOp::Gt,
                    MirBinOp::LtEq => MirBinOp::GtEq,
                    MirBinOp::Gt => MirBinOp::Lt,
                    MirBinOp::GtEq => MirBinOp::LtEq,
                    other => other,
                }
            } else {
                op
            };
            let eff_cc = cmp_cc(eff_op).unwrap_or(cc);
            let zero = self.wide_const_arg(&mut cursor.insts, 0);
            let cmp = self.emit_cmp(&mut cursor.insts, eff_cc, ord, zero);
            let res = if eff_op == MirBinOp::NotEq {
                self.emit_bit(&mut cursor.insts, radix_lir::BitOp::Or, Ty::I8, is_nan, cmp)
            } else {
                let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
                let not_nan = self.emit_bit(
                    &mut cursor.insts,
                    radix_lir::BitOp::Xor,
                    Ty::I8,
                    is_nan,
                    one,
                );
                self.emit_bit(
                    &mut cursor.insts,
                    radix_lir::BitOp::And,
                    Ty::I8,
                    not_nan,
                    cmp,
                )
            };
            return Ok(Some((res, dst_info)));
        }

        let lhs_ptr = self.promote_to_wide_limbs(
            lhs_val,
            primary.bits,
            primary.signed,
            primary.is_bits,
            &mut cursor.insts,
        )?;
        let rhs_ptr = self.promote_to_wide_limbs(
            rhs_val,
            primary.bits,
            primary.signed,
            primary.is_bits,
            &mut cursor.insts,
        )?;
        let imp = self.imports.wide_limbs_cmp();
        let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[lhs_ptr, rhs_ptr], Ty::I32);
        let zero = self.wide_const_arg(&mut cursor.insts, 0);
        let res = self.emit_cmp(&mut cursor.insts, cc, ord, zero);
        Ok(Some((res, dst_info)))
    }

    /// Fallback comparison for two scalar values whose combined width exceeds 128 bits.
    pub(crate) fn wide_cmp_scalars(
        &mut self,
        op: MirBinOp,
        lhs: ValId,
        lhs_info: ScalarInfo,
        rhs: ValId,
        rhs_info: ScalarInfo,
        insts: &mut Vec<Inst>,
    ) -> Result<ValId, LowerError> {
        let Some(cc) = cmp_cc(op) else {
            return Err(refuse("cmp-op", &self.name));
        };
        let target_bits = lhs_info.bit_width.max(rhs_info.bit_width).max(192);
        let lhs_ptr = self.promote_to_wide_limbs(
            LoweredValue::Scalar(lhs, lhs_info),
            target_bits,
            lhs_info.is_signed_int(),
            lhs_info.is_raw_bits(),
            insts,
        )?;
        let rhs_ptr = self.promote_to_wide_limbs(
            LoweredValue::Scalar(rhs, rhs_info),
            target_bits,
            rhs_info.is_signed_int(),
            rhs_info.is_raw_bits(),
            insts,
        )?;
        let imp = self.imports.wide_limbs_cmp();
        let ord = self.call_rt_import_val(insts, imp, &[lhs_ptr, rhs_ptr], Ty::I32);
        let zero = self.wide_const_arg(insts, 0);
        Ok(self.emit_cmp(insts, cc, ord, zero))
    }

    fn emit_wide_status_trap_into(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        kind: TrapKind,
    ) {
        let status_imp = self.imports.parse_status();
        let status = self.call_rt_import_val(&mut cursor.insts, status_imp, &[], Ty::I32);
        let zero = self.wide_const_arg(&mut cursor.insts, 0);
        let failed = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, status, zero);
        self.emit_trap_branch(cursor, completed, failed, kind);
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_wide_status_check(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        ok_val: LoweredValue,
        dst_repr: &ValueRepr,
        trap_kind: TrapKind,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let status_imp = self.imports.parse_status();
        let status = self.call_rt_import_val(&mut cursor.insts, status_imp, &[], Ty::I32);
        let zero = self.wide_const_arg(&mut cursor.insts, 0);
        let failed = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, status, zero);
        if conv.recovery.is_some() || conv.recovery_block.is_some() {
            return self.emit_branch_with_recovery(
                failed,
                destination,
                conv,
                dst_repr,
                cursor,
                completed,
                move |_, _, _| Ok((ok_val, None)),
            );
        }
        if conv.store.is_none() && self.is_conversion_error_channel() {
            self.emit_conversion_failure(
                failed,
                crate::conversion_errors::ConversionFailureSource::Status(status),
                cursor,
                completed,
            )?;
        } else {
            self.emit_trap_branch(cursor, completed, failed, trap_kind);
        }
        self.write_opt_dest(destination, ok_val, cursor, completed)
    }

    fn wide_store_suffix(
        &self,
        conv: &MirConversion,
        marker: &str,
        trapping: bool,
    ) -> Option<String> {
        let site = conv.store.as_ref()?;
        let slot = site
            .slot
            .and_then(|sym| self.interner.map(|interner| interner.resolve(sym)));
        let mut suffix = radix_mir_core::store_trap::store_trap_suffix(site, slot, marker, false);
        if trapping {
            suffix.push_str(" (integer overflow)");
        }
        Some(suffix)
    }

    /// Narrow a `WideLimbs` slot pointer into a scalar integer (`i8..=i128`, `u8..=u128`)
    /// under `dst_info`'s store policy (`trapping`, `wrapping`, or `saturating`).
    pub(crate) fn narrow_wide_to_scalar(
        &mut self,
        src_ptr: ValId,
        dst_info: ScalarInfo,
        suffix: Option<&str>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let policy = WideIntPolicy::from_scalar(dst_info.policy);
        let (suf_ptr, suf_len) = self.wide_suffix_args(&mut cursor.insts, suffix);
        let policy_v = self.wide_const_arg(&mut cursor.insts, policy.code());
        if dst_info.ty == Ty::I128 {
            let tmp_layout = wide_limbs_layout(128, dst_info.is_signed_int(), false, policy);
            let tmp = self.alloc_wide_slot(&mut cursor.insts, &tmp_layout);
            let bits_v = self.wide_const_arg(&mut cursor.insts, 128);
            let signed_v =
                self.wide_const_arg(&mut cursor.insts, i32::from(dst_info.is_signed_int()));
            let imp = self.imports.wide_limbs_store();
            self.call_rt_import_void(
                &mut cursor.insts,
                imp,
                &[tmp, src_ptr, bits_v, signed_v, policy_v, suf_ptr, suf_len],
            );
            if policy == WideIntPolicy::Trapping && suffix.is_none() {
                self.emit_wide_status_trap_into(cursor, completed, TrapKind::StoreOverflow);
            }
            Ok(self.load_i128_from_wide_slot(&mut cursor.insts, tmp))
        } else {
            let Some((lo, hi)) = dst_info.int_range() else {
                return Err(refuse("wide-to-narrow-range", &self.name));
            };
            let (lo_lo, lo_hi) = split_i128_le(lo);
            let (hi_lo, hi_hi) = split_i128_le(hi);
            let lo_lo_v = self.emit_const(&mut cursor.insts, Constant::I64(lo_lo));
            let lo_hi_v = self.emit_const(&mut cursor.insts, Constant::I64(lo_hi));
            let hi_lo_v = self.emit_const(&mut cursor.insts, Constant::I64(hi_lo));
            let hi_hi_v = self.emit_const(&mut cursor.insts, Constant::I64(hi_hi));
            let imp = self.imports.wide_limbs_to_narrow_store();
            let low = self.call_rt_import_val(
                &mut cursor.insts,
                imp,
                &[
                    src_ptr, lo_lo_v, lo_hi_v, hi_lo_v, hi_hi_v, policy_v, suf_ptr, suf_len,
                ],
                Ty::I64,
            );
            if policy == WideIntPolicy::Trapping && suffix.is_none() {
                self.emit_wide_status_trap_into(cursor, completed, TrapKind::StoreOverflow);
            }
            if dst_info.ty == Ty::I64 {
                Ok(low)
            } else {
                Ok(self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, low, dst_info.ty))
            }
        }
    }

    /// Narrow a `WideLimbs` array/bytes index to `i64`, trapping with
    /// `INTEGER_INDEX_OUT_OF_RANGE` when outside signed `i64`.
    pub(crate) fn narrow_wide_index_to_i64(
        &mut self,
        src_ptr: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> ValId {
        let (lo_lo, lo_hi) = split_i128_le(i128::from(i64::MIN));
        let (hi_lo, hi_hi) = split_i128_le(i128::from(i64::MAX));
        let lo_lo_v = self.emit_const(&mut cursor.insts, Constant::I64(lo_lo));
        let lo_hi_v = self.emit_const(&mut cursor.insts, Constant::I64(lo_hi));
        let hi_lo_v = self.emit_const(&mut cursor.insts, Constant::I64(hi_lo));
        let hi_hi_v = self.emit_const(&mut cursor.insts, Constant::I64(hi_hi));
        let policy_v = self.wide_const_arg(&mut cursor.insts, WideIntPolicy::Trapping.code());
        let (suf_ptr, suf_len) = self.wide_suffix_args(&mut cursor.insts, None);
        let imp = self.imports.wide_limbs_to_narrow_store();
        let idx_i64 = self.call_rt_import_val(
            &mut cursor.insts,
            imp,
            &[
                src_ptr, lo_lo_v, lo_hi_v, hi_lo_v, hi_hi_v, policy_v, suf_ptr, suf_len,
            ],
            Ty::I64,
        );
        let status_imp = self.imports.parse_status();
        let status = self.call_rt_import_val(&mut cursor.insts, status_imp, &[], Ty::I32);
        let zero = self.wide_const_arg(&mut cursor.insts, 0);
        let failed = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, status, zero);
        self.emit_message_trap_branch(
            cursor,
            completed,
            failed,
            radix_runtime_contract::trap::text::INTEGER_INDEX_OUT_OF_RANGE,
            radix_abi::TRAP_KIND_PROGRAM_LOGIC,
            TrapKind::ProgramLogic,
        );
        idx_i64
    }

    /// Narrow a `WideLimbs` index to `0..=i64::MAX`, returning `-1` when out of range
    /// (for option-returning `Index` operations).
    pub(crate) fn narrow_wide_index_fits_i64_opt(
        &mut self,
        src_ptr: ValId,
        cursor: &mut BlockCursor,
    ) -> ValId {
        let (lo_lo, lo_hi) = split_i128_le(0);
        let (hi_lo, hi_hi) = split_i128_le(i128::from(i64::MAX));
        let lo_lo_v = self.emit_const(&mut cursor.insts, Constant::I64(lo_lo));
        let lo_hi_v = self.emit_const(&mut cursor.insts, Constant::I64(lo_hi));
        let hi_lo_v = self.emit_const(&mut cursor.insts, Constant::I64(hi_lo));
        let hi_hi_v = self.emit_const(&mut cursor.insts, Constant::I64(hi_hi));
        let policy_v = self.wide_const_arg(&mut cursor.insts, WideIntPolicy::Trapping.code());
        let (suf_ptr, suf_len) = self.wide_suffix_args(&mut cursor.insts, None);
        let imp = self.imports.wide_limbs_to_narrow_store();
        let idx_i64 = self.call_rt_import_val(
            &mut cursor.insts,
            imp,
            &[
                src_ptr, lo_lo_v, lo_hi_v, hi_lo_v, hi_hi_v, policy_v, suf_ptr, suf_len,
            ],
            Ty::I64,
        );
        let status_imp = self.imports.parse_status();
        let status = self.call_rt_import_val(&mut cursor.insts, status_imp, &[], Ty::I32);
        let zero = self.wide_const_arg(&mut cursor.insts, 0);
        let fits = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, status, zero);
        let neg_one = self.emit_const(&mut cursor.insts, Constant::I64(-1));
        let out = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(out, Ty::I64)],
            op: Op::Select {
                cond: fits,
                when_true: idx_i64,
                when_false: neg_one,
            },
        });
        out
    }

    fn load_i128_from_wide_slot(&mut self, insts: &mut Vec<Inst>, addr: ValId) -> ValId {
        let val = self.alloc_val();
        insts.push(Inst {
            results: vec![(val, Ty::I128)],
            op: Op::Load {
                addr,
                offset: 8,
                ty: Ty::I128,
                flags: MemFlags {
                    align: AlignFact::Bytes(8),
                    volatile: false,
                },
            },
        });
        val
    }

    /// Lower explicit conversions (`↦`, `↤`) and implicit stores involving `WideLimbs`
    /// on either source or destination side.
    pub(crate) fn try_lower_wide_convert(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let src_ty_id = peel_aliases(self.mir_ctx, conv.source_ty.semantic_id())
            .unwrap_or_else(|| conv.source_ty.semantic_id());
        let dst_ty_id = peel_aliases(self.mir_ctx, conv.target_ty.semantic_id())
            .unwrap_or_else(|| conv.target_ty.semantic_id());
        let src_ty = self.types.get(src_ty_id).clone();
        let dst_ty = self.types.get(dst_ty_id).clone();

        let src_wide = classify_wide_type(&src_ty);
        let dst_wide = classify_wide_type(&dst_ty);
        if src_wide.is_none() && dst_wide.is_none() {
            return Ok(false);
        }
        let has_recovery = conv.recovery.is_some() || conv.recovery_block.is_some();
        let use_status_channel =
            has_recovery || (conv.store.is_none() && self.is_conversion_error_channel());
        let Some(arg) = args.first() else {
            return Ok(false);
        };
        let src_val = self.lower_typed_operand(arg, cursor, completed, src_wide.as_ref())?;

        // 1. Exact-width bitcasts & widening `bits -> unsigned`/`bits` reinterprets.
        if let (Type::Bits(sw), Type::Bits(dw)) = (&src_ty, &dst_ty) {
            let dst_bits = dw.bits_u16();
            let src_ptr =
                self.promote_to_wide_limbs(src_val, sw.bits_u16(), false, true, &mut cursor.insts)?;
            let out_layout = wide_limbs_layout(dst_bits, false, true, WideIntPolicy::Wrapping);
            let (out, origin) = self.alloc_wide_slot_val(&mut cursor.insts, &out_layout);
            let bits_v = self.wide_const_arg(&mut cursor.insts, i32::from(dst_bits));
            let signed_v = self.wide_const_arg(&mut cursor.insts, 0);
            let is_bits_v = self.wide_const_arg(&mut cursor.insts, 1);
            let imp = self.imports.wide_limbs_reinterpret();
            self.call_rt_import_void(
                &mut cursor.insts,
                imp,
                &[out, src_ptr, bits_v, signed_v, is_bits_v],
            );
            return self
                .write_opt_dest(
                    destination,
                    LoweredValue::Physical {
                        addr: out,
                        layout: out_layout,
                        base_place: origin,
                    },
                    cursor,
                    completed,
                )
                .map(|()| true);
        }
        if let (Type::Bits(sw), Type::SizedNumeric(Primitive::Int, dw)) = (&src_ty, &dst_ty)
            && let Some(dw_bits) = dw.int_bit_width()
            && (dw_bits == sw.bits_u16() || (dw.is_unsigned_int() && dw_bits > sw.bits_u16()))
        {
            let src_ptr =
                self.promote_to_wide_limbs(src_val, sw.bits_u16(), false, true, &mut cursor.insts)?;
            let tmp_layout =
                wide_limbs_layout(dw_bits, dw.is_signed_int(), false, WideIntPolicy::Trapping);
            let (out, origin) = self.alloc_wide_slot_val(&mut cursor.insts, &tmp_layout);
            let bits_v = self.wide_const_arg(&mut cursor.insts, i32::from(dw_bits));
            let signed_v = self.wide_const_arg(&mut cursor.insts, i32::from(dw.is_signed_int()));
            let is_bits_v = self.wide_const_arg(&mut cursor.insts, 0);
            let imp = self.imports.wide_limbs_reinterpret();
            self.call_rt_import_void(
                &mut cursor.insts,
                imp,
                &[out, src_ptr, bits_v, signed_v, is_bits_v],
            );
            if dst_wide.is_some() {
                return self
                    .write_opt_dest(
                        destination,
                        LoweredValue::Physical {
                            addr: out,
                            layout: tmp_layout,
                            base_place: origin,
                        },
                        cursor,
                        completed,
                    )
                    .map(|()| true);
            }
            // Narrowing `b128 -> i128 / u128` via inline 2-limb load.
            let dst_info = super::classify_scalar_type(self.types, dst_ty_id, &self.name)?;
            let raw = self.load_i128_from_wide_slot(&mut cursor.insts, out);
            return self
                .write_opt_dest(
                    destination,
                    LoweredValue::Scalar(raw, dst_info),
                    cursor,
                    completed,
                )
                .map(|()| true);
        }
        if let (Type::SizedNumeric(Primitive::Int, sw), Type::Bits(dw)) = (&src_ty, &dst_ty)
            && dw.is_wide()
        {
            let sw_bits = sw.int_bit_width().unwrap_or(dw.bits_u16());
            let src_ptr = self.promote_to_wide_limbs(
                src_val,
                sw_bits,
                sw.is_signed_int(),
                false,
                &mut cursor.insts,
            )?;
            let dst_bits = dw.bits_u16();
            let out_layout = wide_limbs_layout(dst_bits, false, true, WideIntPolicy::Wrapping);
            let (out, origin) = self.alloc_wide_slot_val(&mut cursor.insts, &out_layout);
            let bits_v = self.wide_const_arg(&mut cursor.insts, i32::from(dst_bits));
            let signed_v = self.wide_const_arg(&mut cursor.insts, 0);
            let is_bits_v = self.wide_const_arg(&mut cursor.insts, 1);
            let imp = self.imports.wide_limbs_reinterpret();
            self.call_rt_import_void(
                &mut cursor.insts,
                imp,
                &[out, src_ptr, bits_v, signed_v, is_bits_v],
            );
            return self
                .write_opt_dest(
                    destination,
                    LoweredValue::Physical {
                        addr: out,
                        layout: out_layout,
                        base_place: origin,
                    },
                    cursor,
                    completed,
                )
                .map(|()| true);
        }

        // 2. Wide integer/bits to text.
        if matches!(dst_ty, Type::Primitive(Primitive::String)) {
            let LoweredValue::Physical { addr, .. } = src_val else {
                return Ok(false);
            };
            let imp = self.imports.wide_limbs_text();
            let txt = self.call_rt_import_val(&mut cursor.insts, imp, &[addr], Ty::Ptr);
            return self
                .write_opt_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: txt,
                        kind: HandleKind::Text,
                    },
                    cursor,
                    completed,
                )
                .map(|()| true);
        }

        // 3. Wide integer to bool (nonzero).
        if matches!(dst_ty, Type::Primitive(Primitive::Bool)) {
            let LoweredValue::Physical { addr, layout, .. } = src_val else {
                return Ok(false);
            };
            let Some(spec) = wide_spec(&layout) else {
                return Ok(false);
            };
            let zero_val =
                self.lower_wide_constant(&MirConstant::Int(0), spec, &mut cursor.insts)?;
            let LoweredValue::Physical { addr: zero_ptr, .. } = zero_val else {
                return Ok(false);
            };
            let cmp_imp = self.imports.wide_limbs_cmp();
            let ord =
                self.call_rt_import_val(&mut cursor.insts, cmp_imp, &[addr, zero_ptr], Ty::I32);
            let zero_i32 = self.wide_const_arg(&mut cursor.insts, 0);
            let nonzero = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, ord, zero_i32);
            let b_info = ScalarInfo {
                ty: Ty::I8,
                policy: ScalarPolicy::Bool,
                bit_width: 1,
            };
            return self
                .write_opt_dest(
                    destination,
                    LoweredValue::Scalar(nonzero, b_info),
                    cursor,
                    completed,
                )
                .map(|()| true);
        }

        // 4. Wide integer to float (`f32` / `f64`).
        if is_float_ty(&dst_ty) {
            let LoweredValue::Physical { addr, .. } = src_val else {
                return Ok(false);
            };
            let dst_info = super::classify_scalar_type(self.types, dst_ty_id, &self.name)?;
            let narrow = i32::from(dst_info.ty == Ty::F32);
            let narrow_v = self.wide_const_arg(&mut cursor.insts, narrow);
            let imp = self.imports.wide_limbs_to_float();
            let f64_val =
                self.call_rt_import_val(&mut cursor.insts, imp, &[addr, narrow_v], Ty::F64);
            let out_val = if dst_info.ty == Ty::F32 {
                self.emit_convert(&mut cursor.insts, ConvertOp::FloatDemote, f64_val, Ty::F32)
            } else {
                f64_val
            };
            return self
                .write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out_val, dst_info),
                    cursor,
                    completed,
                )
                .map(|()| true);
        }

        // 5. Any source to wide integer (`signed[129..=65535]`, `unsigned[129..=65535]`).
        if let Some((policy, dst_bits, dst_signed)) = wide_int_target(&dst_ty) {
            let out_layout = wide_limbs_layout(dst_bits, dst_signed, false, policy);
            let (out, origin) = self.alloc_wide_slot_val(&mut cursor.insts, &out_layout);
            let bits_v = self.wide_const_arg(&mut cursor.insts, i32::from(dst_bits));
            let signed_v = self.wide_const_arg(&mut cursor.insts, i32::from(dst_signed));
            let out_val = LoweredValue::Physical {
                addr: out,
                layout: out_layout.clone(),
                base_place: origin,
            };
            let dst_repr = ValueRepr::Physical(out_layout);
            match src_val {
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Text,
                } => {
                    let names = self.param_names(&conv.params)?;
                    let radix = wide_radix_hint(&names)
                        .ok_or_else(|| refuse("runtime-call-convert", &self.name))?;
                    let radix_v = self.wide_const_arg(&mut cursor.insts, radix);
                    let imp = self.imports.wide_limbs_parse();
                    self.call_rt_import_void(
                        &mut cursor.insts,
                        imp,
                        &[out, ptr, radix_v, bits_v, signed_v],
                    );
                    self.finish_wide_status_check(
                        destination,
                        conv,
                        out_val,
                        &dst_repr,
                        TrapKind::ConversionFailed,
                        cursor,
                        completed,
                    )?;
                    return Ok(true);
                }
                LoweredValue::Scalar(f, f_info) if f_info.ty.is_float() => {
                    let names = self.param_names(&conv.params)?;
                    let mode = wide_rounding_hint(&names)
                        .ok_or_else(|| refuse("runtime-call-convert", &self.name))?;
                    let mode_v = self.wide_const_arg(&mut cursor.insts, mode);
                    let f64_val = self.widen_scalar(&mut cursor.insts, f, f_info, Ty::F64);
                    let imp = self.imports.wide_limbs_from_float();
                    self.call_rt_import_void(
                        &mut cursor.insts,
                        imp,
                        &[out, f64_val, mode_v, bits_v, signed_v],
                    );
                    self.finish_wide_status_check(
                        destination,
                        conv,
                        out_val,
                        &dst_repr,
                        TrapKind::ConversionFailed,
                        cursor,
                        completed,
                    )?;
                    return Ok(true);
                }
                other => {
                    let src_ptr = self.promote_to_wide_limbs(
                        other,
                        dst_bits,
                        dst_signed,
                        false,
                        &mut cursor.insts,
                    )?;
                    let marker = NumericWidth::from_parts(dst_signed, dst_bits);
                    let suffix = if use_status_channel {
                        None
                    } else {
                        self.wide_store_suffix(conv, &marker, policy == WideIntPolicy::Trapping)
                    };
                    let (suf_ptr, suf_len) =
                        self.wide_suffix_args(&mut cursor.insts, suffix.as_deref());
                    let policy_v = self.wide_const_arg(&mut cursor.insts, policy.code());
                    let imp = self.imports.wide_limbs_store();
                    self.call_rt_import_void(
                        &mut cursor.insts,
                        imp,
                        &[out, src_ptr, bits_v, signed_v, policy_v, suf_ptr, suf_len],
                    );
                    if policy == WideIntPolicy::Trapping && suffix.is_none() {
                        self.finish_wide_status_check(
                            destination,
                            conv,
                            out_val,
                            &dst_repr,
                            TrapKind::StoreOverflow,
                            cursor,
                            completed,
                        )?;
                        return Ok(true);
                    }
                }
            }
            return self
                .write_opt_dest(destination, out_val, cursor, completed)
                .map(|()| true);
        }

        // 6. Wide integer / wide bits to narrow integer (`i8..=i128`, `u8..=u128`).
        if is_int_or_wide_scalar(&dst_ty) && src_wide.is_some() {
            let LoweredValue::Physical { addr: src_ptr, .. } = src_val else {
                return Ok(false);
            };
            let dst_info = super::classify_scalar_type(self.types, dst_ty_id, &self.name)?;
            let policy = WideIntPolicy::from_scalar(dst_info.policy);
            let marker = self.store_target_marker(dst_ty_id, dst_info);
            let suffix = if use_status_channel {
                None
            } else {
                self.wide_store_suffix(conv, &marker, policy == WideIntPolicy::Trapping)
            };
            let out_val = if policy == WideIntPolicy::Trapping && use_status_channel {
                // Emit without immediate trap so `finish_wide_status_check` routes recovery/channel.
                let (suf_ptr, suf_len) = self.wide_suffix_args(&mut cursor.insts, None);
                let policy_v = self.wide_const_arg(&mut cursor.insts, policy.code());
                let raw = if dst_info.ty == Ty::I128 {
                    let tmp_layout =
                        wide_limbs_layout(128, dst_info.is_signed_int(), false, policy);
                    let tmp = self.alloc_wide_slot(&mut cursor.insts, &tmp_layout);
                    let bits_v = self.wide_const_arg(&mut cursor.insts, 128);
                    let signed_v =
                        self.wide_const_arg(&mut cursor.insts, i32::from(dst_info.is_signed_int()));
                    let imp = self.imports.wide_limbs_store();
                    self.call_rt_import_void(
                        &mut cursor.insts,
                        imp,
                        &[tmp, src_ptr, bits_v, signed_v, policy_v, suf_ptr, suf_len],
                    );
                    self.load_i128_from_wide_slot(&mut cursor.insts, tmp)
                } else {
                    let Some((lo, hi)) = dst_info.int_range() else {
                        return Err(refuse("wide-to-narrow-range", &self.name));
                    };
                    let (lo_lo, lo_hi) = split_i128_le(lo);
                    let (hi_lo, hi_hi) = split_i128_le(hi);
                    let lo_lo_v = self.emit_const(&mut cursor.insts, Constant::I64(lo_lo));
                    let lo_hi_v = self.emit_const(&mut cursor.insts, Constant::I64(lo_hi));
                    let hi_lo_v = self.emit_const(&mut cursor.insts, Constant::I64(hi_lo));
                    let hi_hi_v = self.emit_const(&mut cursor.insts, Constant::I64(hi_hi));
                    let imp = self.imports.wide_limbs_to_narrow_store();
                    let low = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[
                            src_ptr, lo_lo_v, lo_hi_v, hi_lo_v, hi_hi_v, policy_v, suf_ptr, suf_len,
                        ],
                        Ty::I64,
                    );
                    if dst_info.ty == Ty::I64 {
                        low
                    } else {
                        self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, low, dst_info.ty)
                    }
                };
                self.finish_wide_status_check(
                    destination,
                    conv,
                    LoweredValue::Scalar(raw, dst_info),
                    &ValueRepr::Scalar(dst_info),
                    TrapKind::StoreOverflow,
                    cursor,
                    completed,
                )?;
                return Ok(true);
            } else {
                self.narrow_wide_to_scalar(src_ptr, dst_info, suffix.as_deref(), cursor, completed)?
            };
            return self
                .write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out_val, dst_info),
                    cursor,
                    completed,
                )
                .map(|()| true);
        }

        Ok(false)
    }

    /// Render a `WideLimbs` value to plain text when `FormatString` / `FormatValue` encounters it.
    pub(crate) fn try_render_wide_to_text(
        &mut self,
        val: &LoweredValue,
        cursor: &mut BlockCursor,
    ) -> Option<ValId> {
        let LoweredValue::Physical { addr, layout, .. } = val else {
            return None;
        };
        wide_spec(layout)?;
        let imp = self.imports.wide_limbs_text();
        Some(self.call_rt_import_val(&mut cursor.insts, imp, &[*addr], Ty::Ptr))
    }

    /// Render a `WideLimbs` value with a `¶ "spec"` layout handle.
    pub(crate) fn try_render_wide_with_spec(
        &mut self,
        val: &LoweredValue,
        spec_ptr: ValId,
        cursor: &mut BlockCursor,
    ) -> Option<ValId> {
        let LoweredValue::Physical { addr, layout, .. } = val else {
            return None;
        };
        wide_spec(layout)?;
        let imp = self.imports.wide_limbs_format();
        Some(self.call_rt_import_val(&mut cursor.insts, imp, &[*addr, spec_ptr], Ty::Ptr))
    }
}

/// Helper for formatting a wide destination marker string without requiring `NumericWidth` mutation.
trait MarkerExt {
    fn from_parts(signed: bool, bits: u16) -> String;
}

impl MarkerExt for NumericWidth {
    fn from_parts(signed: bool, bits: u16) -> String {
        if signed {
            Self::SignedBits(bits).faber_marker().into_owned()
        } else {
            Self::UnsignedBits(bits).faber_marker().into_owned()
        }
    }
}

#[cfg(test)]
#[path = "wide_test.rs"]
mod tests;
