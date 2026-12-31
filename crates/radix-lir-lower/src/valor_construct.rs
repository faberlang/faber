//! Dynamic `valor` (`HandleKind::Value`) aggregate construction helpers.
//!
//! Lowers `MirAggregateKind::Array` and `MirAggregateKind::Map` literals whose target
//! representation is `ValueRepr::Handle(HandleKind::Value)` using the existing
//! `faber-rt-v1` array/map constructors and `valor_array` / `valor_map` boxing helpers.

use crate::aggregate::LoweredValue;
use crate::layout::{HandleKind, ValueRepr};
use crate::{BlockCursor, FnLowerer, LowerError, refuse};
use radix_abi::{VALUE_KIND_TEXT, VALUE_KIND_VALOR};
use radix_lir::{Block, Constant, ConvertOp, Inst, MemFlags, Op, Ty};
use radix_mir_core::{MirAggregateFields, MirAggregateItem, MirOperand, MirPlace};

impl<'a> FnLowerer<'a> {
    /// Lower an `Array` aggregate directly into a boxed `HandleKind::Value` list.
    pub(crate) fn lower_value_array_construct(
        &mut self,
        destination: &MirPlace,
        items: &[MirAggregateItem],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let mut handle = self.emit_array_new(&mut cursor.insts, VALUE_KIND_VALOR);
        for item in items {
            match item {
                MirAggregateItem::Operand(op) => {
                    let val = self.lower_typed_operand(op, cursor, completed, None)?;
                    let boxed = self.box_to_value_typed(val, None, cursor, completed, 0)?;
                    let word =
                        self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, boxed, Ty::I64);
                    handle = self.emit_array_push(&mut cursor.insts, handle, word);
                }
                MirAggregateItem::Spread(op) => {
                    handle = self.lower_value_array_spread(handle, op, cursor, completed)?;
                }
            }
        }
        let imp = self.imports.value_array();
        let wrapped = self.call_rt_import_val(&mut cursor.insts, imp, &[handle], Ty::Ptr);
        let dest = self.resolve_place_typed(destination, cursor, completed)?;
        self.write_resolved_place(
            dest,
            LoweredValue::Handle {
                ptr: wrapped,
                kind: HandleKind::Value,
            },
            cursor,
            completed,
        )
    }

    fn lower_value_array_spread(
        &mut self,
        handle: radix_lir::ValId,
        op: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<radix_lir::ValId, LowerError> {
        let Some(ValueRepr::RuntimeArray(src_info)) =
            self.peek_operand_repr(op, &cursor.block_vals)
        else {
            return Err(refuse("aggregate-construct", &self.name));
        };
        let LoweredValue::RuntimeArray {
            handle: src_handle, ..
        } = self.lower_typed_operand(op, cursor, completed, None)?
        else {
            return Err(refuse("aggregate-construct", &self.name));
        };
        let src_len = self.emit_array_length(&mut cursor.insts, src_handle);
        let idx_slot = self.alloc_layout_slot(8, 8);
        let idx_addr = self.emit_stack_addr(&mut cursor.insts, idx_slot);
        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
        self.store_i64(&mut cursor.insts, idx_addr, zero);
        let handle_slot = self.alloc_layout_slot(8, 8);
        let handle_addr = self.emit_stack_addr(&mut cursor.insts, handle_slot);
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: handle_addr,
                offset: 0,
                val: handle,
                flags: MemFlags::natural(),
            },
        });
        let elem_repr = (*src_info.elem).clone();
        self.emit_spread_loop(
            cursor,
            completed,
            idx_addr,
            src_len,
            |this, cur_i, body_cursor, body_completed| {
                let raw = this.emit_array_get(&mut body_cursor.insts, src_handle, cur_i);
                let elem_val =
                    this.decode_array_elem_value(&mut body_cursor.insts, raw, &elem_repr);
                let boxed =
                    this.box_to_value_typed(elem_val, None, body_cursor, body_completed, 0)?;
                let word =
                    this.emit_convert(&mut body_cursor.insts, ConvertOp::Bitcast, boxed, Ty::I64);
                let cur_h = this.alloc_val();
                body_cursor.insts.push(Inst {
                    results: vec![(cur_h, Ty::Ptr)],
                    op: Op::Load {
                        addr: handle_addr,
                        offset: 0,
                        ty: Ty::Ptr,
                        flags: MemFlags::natural(),
                    },
                });
                let next_h = this.emit_array_push(&mut body_cursor.insts, cur_h, word);
                body_cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: handle_addr,
                        offset: 0,
                        val: next_h,
                        flags: MemFlags::natural(),
                    },
                });
                Ok(())
            },
        )?;
        let out_h = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(out_h, Ty::Ptr)],
            op: Op::Load {
                addr: handle_addr,
                offset: 0,
                ty: Ty::Ptr,
                flags: MemFlags::natural(),
            },
        });
        Ok(out_h)
    }

    /// Lower a `Map` aggregate directly into a boxed `HandleKind::Value` map.
    pub(crate) fn lower_value_map_construct(
        &mut self,
        destination: &MirPlace,
        fields: &MirAggregateFields,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let k_kind = self.emit_const(
            &mut cursor.insts,
            Constant::I32(i32::try_from(VALUE_KIND_TEXT).unwrap_or(0)),
        );
        let v_kind = self.emit_const(
            &mut cursor.insts,
            Constant::I32(i32::try_from(VALUE_KIND_VALOR).unwrap_or(0)),
        );
        let new_imp = self.imports.map_new();
        let mut handle =
            self.call_rt_import_val(&mut cursor.insts, new_imp, &[k_kind, v_kind], Ty::Ptr);

        match fields {
            MirAggregateFields::Keyed(entries) => {
                for entry in entries {
                    let key_val = self.lower_typed_operand(&entry.key, cursor, completed, None)?;
                    // `HandleKind::Ascii` is NUL-terminated while `HandleKind::Text` is
                    // length-prefixed; convert before passing to a `VALUE_KIND_TEXT` map.
                    let key_ptr = match key_val {
                        LoweredValue::Handle {
                            ptr,
                            kind: HandleKind::Text,
                        } => ptr,
                        LoweredValue::Handle {
                            ptr,
                            kind: HandleKind::Ascii,
                        } => {
                            let imp = self.imports.text_from_ascii();
                            self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr)
                        }
                        _ => return Err(refuse("aggregate-construct-kind-mismatch", &self.name)),
                    };
                    let val = self.lower_typed_operand(&entry.value, cursor, completed, None)?;
                    let boxed = self.box_to_value_typed(val, None, cursor, completed, 0)?;
                    let k_i64 =
                        self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, key_ptr, Ty::I64);
                    let v_i64 =
                        self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, boxed, Ty::I64);
                    let put_imp = self.imports.map_put();
                    handle = self.call_rt_import_val(
                        &mut cursor.insts,
                        put_imp,
                        &[handle, k_i64, v_i64],
                        Ty::Ptr,
                    );
                }
            }
            MirAggregateFields::Ordered(items) if items.is_empty() => {}
            MirAggregateFields::Named(items) if items.is_empty() => {}
            _ => return Err(refuse("aggregate-construct-kind-mismatch", &self.name)),
        }

        let imp = self.imports.value_map();
        let wrapped = self.call_rt_import_val(&mut cursor.insts, imp, &[handle], Ty::Ptr);
        let dest = self.resolve_place_typed(destination, cursor, completed)?;
        self.write_resolved_place(
            dest,
            LoweredValue::Handle {
                ptr: wrapped,
                kind: HandleKind::Value,
            },
            cursor,
            completed,
        )
    }
}
