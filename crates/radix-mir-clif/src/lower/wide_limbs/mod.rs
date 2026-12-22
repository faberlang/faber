//! Fixed-width wide integer (`signed[65..=65535]` / `unsigned[65..=65535]`) and wide
//! raw-bits (`bits[65..=65535]`) lowering for CLIF.
//!
//! Values above 64 bits are carried inline in caller-owned Cranelift stack slots of
//! `8 + ceil(W / 64) * 8` bytes (`Rep::WideInt` and wide `Rep::Bits`). All local and
//! intermediate operations, mutable-parameter write-backs, and function returns (`sret`)
//! write directly into caller-owned stack slots with zero arena allocation. Lists,
//! tuples, records, maps, sets, and closure environments store fixed-count limbs in
//! aggregate-owned contiguous `wide_storage` (overwriting in place with zero arena
//! allocation), and optional/union cells (`Present`) store fixed-count limbs inline
//! inside optional-owned storage (`OPT_SOME_WIDE`); arena boxing (`WIDE_LIMBS_BOX`) is
//! reserved for the host value-entry output cell and cross-boundary raw payloads.

mod convert;
mod ops;
mod store;

#[cfg(test)]
#[path = "wide_limbs_jit_test.rs"]
mod wide_limbs_jit_test;

use super::{
    Decline, FunctionLower, InstBuilder, Lowered, MirConstant, MirPlace, NumericWidth, Primitive,
    Rep, Slot, StackSlotData, StackSlotKind, Type, Value, abi, types,
};

/// Whether `rep` is a stack-carried wide fixed-width integer or wide raw-bits type (`W > 64`).
pub(super) fn is_wide_rep(rep: Rep) -> bool {
    wide_rep_bits(rep).is_some()
}

/// Number of `u64` words occupied by one aggregate-owned wide slot (`header + limbs`).
pub(in crate::lower) fn wide_slot_words(bits: u16) -> i64 {
    i64::try_from(1 + handroll::wide_limbs::limb_count(bits)).unwrap_or(0)
}

/// Bit width of a stack-carried wide integer or wide raw-bits `Rep`, or `None` for narrow reps.
pub(in crate::lower) fn wide_rep_bits(rep: Rep) -> Option<u16> {
    match rep {
        Rep::WideInt(w) => w.int_bit_width(),
        Rep::Bits(w) if w.is_wide() => Some(w.bits_u16()),
        _ => None,
    }
}

impl FunctionLower<'_, '_> {
    /// Allocate a raw Cranelift stack slot of `8 + ceil(bits / 64) * 8` bytes (8-byte aligned).
    pub(super) fn alloc_wide_stack_slot_raw(&mut self, bits: u16) -> super::StackSlot {
        let limb_count = handroll::wide_limbs::limb_count(bits);
        let total_bytes = u32::try_from(8 + limb_count * 8).unwrap_or(24);
        self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            total_bytes,
            3,
        ))
    }

    /// Allocate a fresh Cranelift stack slot of `8 + ceil(bits / 64) * 8` bytes (8-byte aligned)
    /// and return its stack address.
    pub(super) fn alloc_wide_stack_slot(&mut self, bits: u16) -> Value {
        let slot = self.alloc_wide_stack_slot_raw(bits);
        self.builder.ins().stack_addr(self.state.pointer, slot, 0)
    }

    /// Pre-allocate a dedicated stack slot for a declared wide `Slot` (local or temp).
    pub(super) fn declare_wide_stack_slot(&mut self, slot: Slot, bits: u16) {
        let stack_slot = self.alloc_wide_stack_slot_raw(bits);
        self.wide_stack_slots.insert(slot, (stack_slot, bits));
    }

    /// Copy `src_ptr` directly into a caller-owned stack destination address `dst_ptr`
    /// with zero arena allocation (used for sret returns and mutable-parameter write-backs).
    pub(super) fn copy_wide_to_addr(
        &mut self,
        dst_ptr: Value,
        src_ptr: Value,
        bits: u16,
    ) -> Lowered<()> {
        let dst_bits = self.builder.ins().iconst(types::I32, i64::from(bits));
        self.call_unrooted(&abi::WIDE_LIMBS_COPY, &[dst_ptr, src_ptr, dst_bits])?;
        Ok(())
    }

    /// Stack address of `destination`'s dedicated wide stack slot, or a fresh stack slot
    /// of `fallback_bits` if none was pre-allocated.
    pub(super) fn wide_dest_stack_addr(
        &mut self,
        destination: &MirPlace,
        fallback_bits: u16,
    ) -> Value {
        if destination.projections.is_empty()
            && let Some(&(stack_slot, slot_bits)) =
                self.wide_stack_slots.get(&Self::base_slot(destination))
            && slot_bits >= fallback_bits
        {
            return self
                .builder
                .ins()
                .stack_addr(self.state.pointer, stack_slot, 0);
        }
        self.alloc_wide_stack_slot(fallback_bits)
    }

    /// Copy `src_ptr` into `destination`'s dedicated stack slot so local assignments and
    /// loop iterations preserve value semantics without aliasing or arena allocation.
    pub(super) fn copy_wide_into_place(
        &mut self,
        destination: &MirPlace,
        src_ptr: Value,
        rep: Rep,
    ) -> Lowered<Value> {
        let Some(bits) = wide_rep_bits(rep) else {
            return Ok(src_ptr);
        };
        if !destination.projections.is_empty() {
            return Ok(src_ptr);
        }
        let Some(&(stack_slot, slot_bits)) =
            self.wide_stack_slots.get(&Self::base_slot(destination))
        else {
            return Ok(src_ptr);
        };
        let dst_ptr = self
            .builder
            .ins()
            .stack_addr(self.state.pointer, stack_slot, 0);
        self.copy_wide_to_addr(dst_ptr, src_ptr, slot_bits.max(bits))?;
        Ok(dst_ptr)
    }

    /// Push one element onto a runtime list, storing wide values directly into the
    /// list's own `wide_storage` instead of boxing a separate arena object.
    pub(in crate::lower) fn push_list_element(
        &mut self,
        list: Value,
        tag: Value,
        value: Value,
        rep: Rep,
    ) -> Lowered<()> {
        if let Some(bits) = wide_rep_bits(rep) {
            let bits_val = self.builder.ins().iconst(types::I32, i64::from(bits));
            self.call_runtime(&abi::LIST_PUSH_WIDE, &[list, tag, value, bits_val])?;
        } else {
            let bits = self.element_bits(value, rep)?;
            self.call_runtime(&abi::LIST_PUSH, &[list, tag, bits])?;
        }
        Ok(())
    }

    /// Overwrite one element of a runtime list, copying wide values in place into
    /// the list's existing wide slot with zero arena allocation.
    pub(in crate::lower) fn set_list_element(
        &mut self,
        list: Value,
        index: Value,
        tag: Value,
        value: Value,
        rep: Rep,
    ) -> Lowered<()> {
        if let Some(bits) = wide_rep_bits(rep) {
            let bits_val = self.builder.ins().iconst(types::I32, i64::from(bits));
            self.call_runtime(&abi::LIST_SET_WIDE, &[list, index, tag, value, bits_val])?;
        } else {
            let bits = self.element_bits(value, rep)?;
            self.inline_list_set(list, index, tag, bits)?;
        }
        Ok(())
    }

    /// Write or overwrite a field of a runtime record, storing wide values directly in
    /// the record's own `wide_storage` (overwriting initialized wide fields in place with
    /// zero arena allocation).
    pub(in crate::lower) fn set_record_field(
        &mut self,
        record: Value,
        position: usize,
        field_name: &str,
        tag: Value,
        value: Value,
        rep: Rep,
        inline_overwrite: bool,
    ) -> Lowered<()> {
        if let Some(bits) = wide_rep_bits(rep) {
            let pos = self.builder.ins().iconst(
                types::I64,
                i64::try_from(position).map_err(|_| Decline::new("field index"))?,
            );
            let field = self.text_literal(field_name.as_bytes())?;
            let bits_val = self.builder.ins().iconst(types::I32, i64::from(bits));
            self.call_runtime(
                &abi::RECORD_SET_WIDE,
                &[record, pos, field, tag, value, bits_val],
            )?;
        } else if inline_overwrite {
            let bits = self.element_bits(value, rep)?;
            self.inline_record_set(record, position, field_name, tag, bits)?;
        } else {
            let pos = self.builder.ins().iconst(
                types::I64,
                i64::try_from(position).map_err(|_| Decline::new("field index"))?,
            );
            let field = self.text_literal(field_name.as_bytes())?;
            let bits = self.element_bits(value, rep)?;
            self.call_runtime(&abi::RECORD_SET, &[record, pos, field, tag, bits])?;
        }
        Ok(())
    }

    /// Allocate a runtime record for `def`, pre-reserving `wide_storage` when any field is wide.
    pub(in crate::lower) fn new_record_for_struct(
        &mut self,
        name: Value,
        variant: Value,
        def: radix_hir::DefId,
    ) -> Lowered<Value> {
        let meta = self.state.input.structs;
        let order = meta.order.get(&def);
        let field_count = order.map_or(0, Vec::len);
        let wide_words: i64 = order
            .into_iter()
            .flatten()
            .filter_map(|field| meta.fields.get(&def)?.get(field).copied())
            .filter_map(|field_ty| super::rep_of(self.state.input.types, field_ty).ok())
            .filter_map(wide_rep_bits)
            .map(wide_slot_words)
            .sum();
        if wide_words > 0 {
            let cap = self
                .builder
                .ins()
                .iconst(types::I64, i64::try_from(field_count).unwrap_or(0));
            let words = self.builder.ins().iconst(types::I64, wide_words);
            self.call_runtime(&abi::RECORD_NEW_WIDE, &[name, variant, cap, words])?
                .ok_or_else(|| Decline::new("wide record new result"))
        } else {
            self.call_runtime(&abi::RECORD_NEW, &[name, variant])?
                .ok_or_else(|| Decline::new("record new result"))
        }
    }

    /// Emit a zero wide-limbs stack slot matching `rep`.
    pub(in crate::lower) fn wide_zero_default(&mut self, rep: Rep) -> Lowered<Value> {
        let bits =
            wide_rep_bits(rep).ok_or_else(|| Decline::new("wide zero default width missing"))?;
        let (signed, is_bits) = match rep {
            Rep::WideInt(w) => (w.is_signed_int(), false),
            Rep::Bits(_) => (false, true),
            _ => return Err(Decline::new("wide zero default representation")),
        };
        self.wide_limbs_constant(&MirConstant::Int(0), bits, signed, is_bits)
    }

    /// Store a decoded raw field payload (`bits`) into a runtime record, routing wide
    /// fields through `RECORD_SET_WIDE` so they reside in record-owned `wide_storage`.
    pub(in crate::lower) fn set_record_decoded_field(
        &mut self,
        record: Value,
        position: usize,
        field_name: &str,
        tag: Value,
        bits: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let pos = self.builder.ins().iconst(
            types::I64,
            i64::try_from(position).map_err(|_| Decline::new("field index"))?,
        );
        let text = self.text_literal(field_name.as_bytes())?;
        if let Some(wide_bits) = wide_rep_bits(rep) {
            let bits_val = self.builder.ins().iconst(types::I32, i64::from(wide_bits));
            self.call_runtime(
                &abi::RECORD_SET_WIDE,
                &[record, pos, text, tag, bits, bits_val],
            )?;
        } else {
            self.call_runtime(&abi::RECORD_SET, &[record, pos, text, tag, bits])?;
        }
        Ok(())
    }

    /// Insert or overwrite a map/set/ledger entry, storing wide keys and/or wide values
    /// directly in the map's own `wide_storage` (reusing existing keys and overwriting
    /// existing wide values in place with zero arena allocation).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::lower) fn set_map_entry(
        &mut self,
        map: Value,
        key_tag: Value,
        key: Value,
        key_rep: Rep,
        value_tag: Value,
        value: Value,
        value_rep: Rep,
    ) -> Lowered<()> {
        let key_wide = wide_rep_bits(key_rep);
        let val_wide = wide_rep_bits(value_rep);
        if key_wide.is_some() || val_wide.is_some() {
            let key_payload = if key_wide.is_some() {
                key
            } else {
                self.element_bits(key, key_rep)?
            };
            let val_payload = if val_wide.is_some() {
                value
            } else {
                self.element_bits(value, value_rep)?
            };
            let key_bits = self
                .builder
                .ins()
                .iconst(types::I32, i64::from(key_wide.unwrap_or(0)));
            let val_bits = self
                .builder
                .ins()
                .iconst(types::I32, i64::from(val_wide.unwrap_or(0)));
            self.call_runtime(
                &abi::MAP_SET_WIDE,
                &[
                    map,
                    key_tag,
                    key_payload,
                    key_bits,
                    value_tag,
                    val_payload,
                    val_bits,
                ],
            )?;
        } else {
            let key_bits = self.element_bits(key, key_rep)?;
            let val_bits = self.element_bits(value, value_rep)?;
            self.call_runtime(
                &abi::MAP_SET,
                &[map, key_tag, key_bits, value_tag, val_bits],
            )?;
        }
        Ok(())
    }

    /// Emit a wide-limbs value from a MIR constant (`Int`, `UInt`, or `Magnus`) directly into
    /// a Cranelift stack slot with zero arena allocation.
    pub(super) fn wide_limbs_constant(
        &mut self,
        constant: &MirConstant,
        bits: u16,
        signed: bool,
        is_bits: bool,
    ) -> Lowered<Value> {
        let out = self.alloc_wide_stack_slot(bits);
        let bits_val = self.builder.ins().iconst(types::I32, i64::from(bits));
        let signed_val = self.builder.ins().iconst(types::I32, i64::from(signed));
        let is_bits_val = self.builder.ins().iconst(types::I32, i64::from(is_bits));
        match constant {
            MirConstant::Int(v) => {
                let raw = self.builder.ins().iconst(types::I64, *v);
                self.call_unrooted(
                    &abi::WIDE_LIMBS_FROM_I64,
                    &[out, raw, bits_val, signed_val, is_bits_val],
                )?;
            }
            MirConstant::UInt(v) => {
                let raw = self.builder.ins().iconst(types::I64, v.cast_signed());
                self.call_unrooted(
                    &abi::WIDE_LIMBS_FROM_U64,
                    &[out, raw, bits_val, signed_val, is_bits_val],
                )?;
            }
            MirConstant::Magnus(digits) => {
                let data = self.state.string_data(digits.as_bytes())?;
                let global = self
                    .state
                    .module
                    .declare_data_in_func(data, self.builder.func);
                let ptr = self.builder.ins().symbol_value(self.state.pointer, global);
                let len = self
                    .builder
                    .ins()
                    .iconst(types::I64, i64::try_from(digits.len()).unwrap_or(0));
                self.call_unrooted(
                    &abi::WIDE_LIMBS_FROM_DEC,
                    &[out, ptr, len, bits_val, signed_val, is_bits_val],
                )?;
            }
            _ => return Err(Decline::new("non-integer constant for wide integer/bits")),
        }
        Ok(out)
    }

    /// Promote a narrow integer, `inf`, or existing wide value into a stack-carried wide value
    /// with zero arena allocation.
    pub(super) fn wide_limbs_operand(
        &mut self,
        value: Value,
        rep: Rep,
        bits: u16,
        signed: bool,
        is_bits: bool,
    ) -> Lowered<Value> {
        match rep {
            Rep::WideInt(_) => Ok(value),
            Rep::Bits(w) if w.is_wide() => Ok(value),
            Rep::Int if self.is_wide(value) => {
                let bits = if is_bits { bits } else { bits.max(128) };
                let out = self.alloc_wide_stack_slot(bits);
                let (lo, hi) = self.split_wide(value);
                let bits_v = self.builder.ins().iconst(types::I32, i64::from(bits));
                let signed_v = self.builder.ins().iconst(types::I32, i64::from(!is_bits));
                let is_bits_v = self.builder.ins().iconst(types::I32, i64::from(is_bits));
                self.call_unrooted(
                    &abi::WIDE_LIMBS_FROM_I128,
                    &[out, lo, hi, bits_v, signed_v, is_bits_v],
                )?;
                Ok(out)
            }
            Rep::Int => {
                let bits = if is_bits { bits } else { bits.max(64) };
                let out = self.alloc_wide_stack_slot(bits);
                let bits_v = self.builder.ins().iconst(types::I32, i64::from(bits));
                let signed_v = self.builder.ins().iconst(types::I32, i64::from(!is_bits));
                let is_bits_v = self.builder.ins().iconst(types::I32, i64::from(is_bits));
                self.call_unrooted(
                    &abi::WIDE_LIMBS_FROM_I64,
                    &[out, value, bits_v, signed_v, is_bits_v],
                )?;
                Ok(out)
            }
            Rep::Bits(_) => {
                let out = self.alloc_wide_stack_slot(bits);
                let bits_v = self.builder.ins().iconst(types::I32, i64::from(bits));
                let signed_v = self.builder.ins().iconst(types::I32, i64::from(signed));
                let is_bits_v = self.builder.ins().iconst(types::I32, i64::from(is_bits));
                self.call_unrooted(
                    &abi::WIDE_LIMBS_FROM_U64,
                    &[out, value, bits_v, signed_v, is_bits_v],
                )?;
                Ok(out)
            }
            Rep::Inf => {
                let out = self.alloc_wide_stack_slot(bits);
                let bits_v = self.builder.ins().iconst(types::I32, i64::from(bits));
                let signed_v = self.builder.ins().iconst(types::I32, i64::from(signed));
                let policy_v = self.builder.ins().iconst(types::I32, 1);
                let null = self.builder.ins().iconst(self.state.pointer, 0);
                let zero_len = self.builder.ins().iconst(types::I64, 0);
                self.call_unrooted(
                    &abi::WIDE_LIMBS_FROM_INF,
                    &[out, value, bits_v, signed_v, policy_v, null, zero_len],
                )?;
                Ok(out)
            }
            other => Err(Decline::new(format!(
                "cannot promote {other:?} to wide limbs"
            ))),
        }
    }
}

pub(self) fn split_i128_consts(value: i128) -> (i64, i64) {
    let bytes = value.to_le_bytes();
    let lo = i64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let hi = i64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    (lo, hi)
}

pub(self) fn is_wide_type(ty: &Type) -> bool {
    match ty {
        Type::SizedNumeric(Primitive::Int, w)
        | Type::ModularWord(w)
        | Type::SaturatingWord(w)
        | Type::RangedInt { width: w, .. }
        | Type::WitnessRangedInt { width: w, .. } => w.is_wide_int(),
        Type::Bits(w) => w.is_wide(),
        _ => false,
    }
}

pub(self) fn wide_int_target(ty: &Type) -> Option<(i64, NumericWidth)> {
    match ty {
        Type::SizedNumeric(Primitive::Int, w) if w.is_wide_int() => Some((0, *w)),
        Type::ModularWord(w) if w.is_wide_int() => Some((1, *w)),
        Type::SaturatingWord(w) if w.is_wide_int() => Some((2, *w)),
        _ => None,
    }
}

pub(self) fn narrow_int_target(ty: &Type) -> Option<(i64, NumericWidth)> {
    match ty {
        Type::Primitive(Primitive::Int | Primitive::Signed) => Some((0, NumericWidth::I64)),
        Type::SizedNumeric(Primitive::Int, w) if w.integer_range().is_some() => Some((0, *w)),
        Type::ModularWord(w) if w.integer_range().is_some() => Some((1, *w)),
        Type::SaturatingWord(w) if w.integer_range().is_some() => Some((2, *w)),
        _ => None,
    }
}
