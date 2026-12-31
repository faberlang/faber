//! Instant (`Primitive::Instant` / `Type::SizedInstant`) and witness-ranged integer
//! (`Type::WitnessRangedInt`) lowering over `faber-rt-v1`.
//!
//! Keeps `layout.rs` and `runtime.rs` below their file-hygiene ceilings by housing all
//! `SYMBOL_INSTANS_*` import helpers, instant conversions, instant comparisons, preset
//! formatting (`"iso"`, `"date"`, `"time"`), and runtime witness-bound checks here.

use crate::aggregate::LoweredValue;
use crate::conversion_errors::ConversionFailureSource;
use crate::layout::{
    HandleKind, ImportTable, ValueRepr, classify_repr_with_channels, peel_aliases,
};
use crate::{
    BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarOverflowTrap, ScalarPolicy,
    StoreTrapInfo, refuse, scalar,
};
use radix_abi::{
    INSTANS_PRECISION_MICROS, INSTANS_PRECISION_MILLIS, INSTANS_PRECISION_NANOS,
    INSTANS_PRECISION_SECONDS, SYMBOL_INSTANS_BOX, SYMBOL_INSTANS_COMPARE, SYMBOL_INSTANS_DISPLAY,
    SYMBOL_INSTANS_EPOCH, SYMBOL_INSTANS_FROM_EPOCH, SYMBOL_INSTANS_FROM_TEXT,
    SYMBOL_INSTANS_FROM_TEXT_OR, SYMBOL_INSTANS_FROM_VALOR, SYMBOL_INSTANS_FROM_VALOR_OR,
    SYMBOL_INSTANS_GET_TEXT, SYMBOL_INSTANS_RETAG,
};
use radix_lir::{
    BitOp, Block, BlockHint, CmpOp, Constant, ConvertOp, ImportId, Inst, IntBinOp, MemFlags, Op,
    Term, Ty, ValId,
};
use radix_mir_core::{
    MirBinOp, MirConversion, MirOperand, MirPlace, MirValidationContext, MirValueId,
};
use radix_types::{InstansPrecision, IntPolicy, Primitive, Type, TypeId};

impl ImportTable {
    pub(crate) fn instans_from_text(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INSTANS_FROM_TEXT,
            vec![Ty::Ptr, Ty::I32],
            vec![Ty::Ptr],
        )
    }

    #[allow(dead_code)]
    pub(crate) fn instans_from_text_or(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INSTANS_FROM_TEXT_OR,
            vec![Ty::Ptr, Ty::I32, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn instans_from_valor(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INSTANS_FROM_VALOR,
            vec![Ty::Ptr, Ty::I32],
            vec![Ty::Ptr],
        )
    }

    #[allow(dead_code)]
    pub(crate) fn instans_from_valor_or(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INSTANS_FROM_VALOR_OR,
            vec![Ty::Ptr, Ty::I32, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn instans_retag(&mut self) -> ImportId {
        self.intern(SYMBOL_INSTANS_RETAG, vec![Ty::Ptr, Ty::I32], vec![Ty::Ptr])
    }

    pub(crate) fn instans_get_text(&mut self) -> ImportId {
        self.intern(SYMBOL_INSTANS_GET_TEXT, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn instans_display(&mut self) -> ImportId {
        self.intern(SYMBOL_INSTANS_DISPLAY, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn instans_from_epoch(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INSTANS_FROM_EPOCH,
            vec![Ty::I64, Ty::I32],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn instans_epoch(&mut self) -> ImportId {
        self.intern(SYMBOL_INSTANS_EPOCH, vec![Ty::Ptr], vec![Ty::I64])
    }

    pub(crate) fn instans_compare(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INSTANS_COMPARE,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::I32],
        )
    }

    pub(crate) fn instans_box(&mut self) -> ImportId {
        self.intern(SYMBOL_INSTANS_BOX, vec![Ty::Ptr], vec![Ty::Ptr])
    }
}

/// Resolve `Primitive::Instant` or `Type::SizedInstant(p)` to its `INSTANS_PRECISION_*` code.
fn instans_precision_code(mir_ctx: &MirValidationContext<'_>, raw_ty: TypeId) -> Option<i32> {
    let peeled = peel_aliases(mir_ctx, raw_ty)?;
    let code = match mir_ctx.types.as_table().get(peeled) {
        Type::Primitive(Primitive::Instant) => INSTANS_PRECISION_SECONDS,
        Type::SizedInstant(InstansPrecision::Millis) => INSTANS_PRECISION_MILLIS,
        Type::SizedInstant(InstansPrecision::Micros) => INSTANS_PRECISION_MICROS,
        Type::SizedInstant(InstansPrecision::Nanos) => INSTANS_PRECISION_NANOS,
        _ => return None,
    };
    i32::try_from(code).ok()
}

fn fresh_cursor(
    bb: radix_lir::BlockId,
    vals: std::collections::HashMap<MirValueId, LoweredValue>,
) -> BlockCursor {
    BlockCursor {
        cur_bb_id: bb,
        cur_bb_params: vec![],
        insts: Vec::new(),
        block_vals: vals,
    }
}

fn seal_branch(
    cursor: &mut BlockCursor,
    completed: &mut Vec<Block>,
    cond: ValId,
    then_bb: radix_lir::BlockId,
    else_bb: radix_lir::BlockId,
    next_bb: radix_lir::BlockId,
    next_vals: std::collections::HashMap<MirValueId, LoweredValue>,
) {
    let old = std::mem::replace(cursor, fresh_cursor(next_bb, next_vals));
    completed.push(Block {
        id: old.cur_bb_id,
        hint: BlockHint::Normal,
        params: old.cur_bb_params,
        insts: old.insts,
        term: Term::Branch {
            cond,
            then_bb,
            then_args: vec![],
            else_bb,
            else_args: vec![],
        },
    });
}

fn seal_jump(
    cursor: &mut BlockCursor,
    completed: &mut Vec<Block>,
    target: radix_lir::BlockId,
    next_bb: radix_lir::BlockId,
    next_vals: std::collections::HashMap<MirValueId, LoweredValue>,
) {
    let old = std::mem::replace(cursor, fresh_cursor(next_bb, next_vals));
    completed.push(Block {
        id: old.cur_bb_id,
        hint: BlockHint::Normal,
        params: old.cur_bb_params,
        insts: old.insts,
        term: Term::Jump {
            target,
            args: vec![],
        },
    });
}

impl FnLowerer<'_> {
    /// Emit a three-way instant comparison (`==`, `!=`, `<`, `<=`, `>`, `>=`) at the coarser
    /// precision via `__faber_rt_v1_instans_compare`.
    pub(crate) fn lower_instant_cmp(
        &mut self,
        op: MirBinOp,
        lhs: ValId,
        rhs: ValId,
        insts: &mut Vec<Inst>,
    ) -> Option<ValId> {
        let pred = match op {
            MirBinOp::Eq => CmpOp::Eq,
            MirBinOp::NotEq => CmpOp::Ne,
            MirBinOp::Lt => CmpOp::SLt,
            MirBinOp::LtEq => CmpOp::SLe,
            MirBinOp::Gt => CmpOp::SGt,
            MirBinOp::GtEq => CmpOp::SGe,
            _ => return None,
        };
        let cmp_imp = self.imports.instans_compare();
        let ord = self.call_rt_import_val(insts, cmp_imp, &[lhs, rhs], Ty::I32);
        let zero = self.emit_const(insts, Constant::I32(0));
        Some(self.emit_cmp(insts, pred, ord, zero))
    }

    /// Render a `HandleKind::Instant` operand with a format preset (`"iso"`, `"date"`, `"time"`),
    /// matching `radix_types::format_spec::render_instans_preset`.
    pub(crate) fn try_render_instant_with_spec(
        &mut self,
        arg: &MirOperand,
        spec: &str,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Option<ValId>, LowerError> {
        if !matches!(
            self.peek_operand_repr(arg, &cursor.block_vals),
            Some(ValueRepr::Handle(HandleKind::Instant))
        ) {
            return Ok(None);
        }
        let LoweredValue::Handle {
            ptr,
            kind: HandleKind::Instant,
        } = self.lower_typed_operand(
            arg,
            cursor,
            completed,
            Some(&ValueRepr::Handle(HandleKind::Instant)),
        )?
        else {
            return Err(refuse("runtime-call-format", &self.name));
        };
        let txt_imp = self.imports.instans_get_text();
        let iso = self.call_rt_import_val(&mut cursor.insts, txt_imp, &[ptr], Ty::Ptr);
        let out = match spec {
            "iso" => iso,
            "date" | "time" => {
                let needle_id = self.data.intern_text("T");
                let needle = self.emit_data_addr(&mut cursor.insts, needle_id);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let slot = self.alloc_layout_slot(8, 8);
                let out_ptr = self.emit_stack_addr(&mut cursor.insts, slot);
                let find_imp = self.imports.text_find();
                let found = self.call_rt_import_val(
                    &mut cursor.insts,
                    find_imp,
                    &[iso, needle, zero, out_ptr],
                    Ty::I8,
                );
                let saved = cursor.block_vals.clone();
                let found_bb = self.alloc_block();
                let missing_bb = self.alloc_block();
                let done_bb = self.alloc_block();
                let res_slot = self.alloc_layout_slot(8, 8);
                let res_addr = self.emit_stack_addr(&mut cursor.insts, res_slot);

                seal_branch(
                    cursor,
                    completed,
                    found,
                    found_bb,
                    missing_bb,
                    found_bb,
                    saved.clone(),
                );
                let t_idx = self.load_i64(&mut cursor.insts, out_ptr);
                let slice_imp = self.imports.text_slice();
                let sliced = if spec == "date" {
                    self.call_rt_import_val(
                        &mut cursor.insts,
                        slice_imp,
                        &[iso, zero, t_idx],
                        Ty::Ptr,
                    )
                } else {
                    let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
                    let nine = self.emit_const(&mut cursor.insts, Constant::I64(9));
                    let start = self.emit_tagged(
                        &mut cursor.insts,
                        Ty::I64,
                        Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: t_idx,
                            rhs: one,
                        },
                    );
                    let end = self.emit_tagged(
                        &mut cursor.insts,
                        Ty::I64,
                        Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: t_idx,
                            rhs: nine,
                        },
                    );
                    self.call_rt_import_val(
                        &mut cursor.insts,
                        slice_imp,
                        &[iso, start, end],
                        Ty::Ptr,
                    )
                };
                self.emit_ptr_store(&mut cursor.insts, res_addr, sliced);
                seal_jump(cursor, completed, done_bb, missing_bb, saved.clone());
                let fallback = if spec == "date" {
                    iso
                } else {
                    let empty_id = self.data.intern_text("");
                    self.emit_data_addr(&mut cursor.insts, empty_id)
                };
                self.emit_ptr_store(&mut cursor.insts, res_addr, fallback);
                seal_jump(cursor, completed, done_bb, done_bb, saved);
                self.emit_ptr_load(&mut cursor.insts, res_addr)
            }
            _ => return Err(refuse("runtime-call-format", &self.name)),
        };
        Ok(Some(out))
    }

    fn emit_ptr_store(&mut self, insts: &mut Vec<Inst>, addr: ValId, val: ValId) {
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr,
                offset: 0,
                val,
                flags: MemFlags::natural(),
            },
        });
    }

    fn emit_ptr_load(&mut self, insts: &mut Vec<Inst>, addr: ValId) -> ValId {
        let out = self.alloc_val();
        insts.push(Inst {
            results: vec![(out, Ty::Ptr)],
            op: Op::Load {
                addr,
                offset: 0,
                ty: Ty::Ptr,
                flags: MemFlags::natural(),
            },
        });
        out
    }

    /// Lower all `HandleKind::Instant` conversions, including `recovery_block`, lazy inline
    /// `recovery`, typed error-channel propagation, and bare conversion traps.
    pub(crate) fn try_lower_instant_convert(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        if !conv.struct_defaults.is_empty() {
            return Ok(false);
        }
        let Some(arg) = args.first() else {
            return Ok(false);
        };
        let src_repr = classify_repr_with_channels(
            self.mir_ctx,
            conv.source_ty,
            &self.name,
            self.channel_handles,
        )?;
        let dst_repr = classify_repr_with_channels(
            self.mir_ctx,
            conv.target_ty,
            &self.name,
            self.channel_handles,
        )?;
        let src_is_ins = matches!(src_repr, ValueRepr::Handle(HandleKind::Instant));
        let dst_is_ins = matches!(dst_repr, ValueRepr::Handle(HandleKind::Instant));
        if !src_is_ins && !dst_is_ins {
            return Ok(false);
        }

        // `instant -> valor` goes through the standard `box_to_value` path in `runtime.rs`.
        if src_is_ins && matches!(dst_repr, ValueRepr::Handle(HandleKind::Value)) {
            return Ok(false);
        }

        match (&src_repr, &dst_repr) {
            // 1. `text` / `ascii` -> `instant` (fallible RFC 3339 parse).
            (
                ValueRepr::Handle(kind @ (HandleKind::Text | HandleKind::Ascii)),
                ValueRepr::Handle(HandleKind::Instant),
            ) => {
                let prec = instans_precision_code(self.mir_ctx, conv.target_ty.semantic_id())
                    .ok_or_else(|| refuse("runtime-call-convert", &self.name))?;
                let LoweredValue::Handle { ptr: raw_ptr, .. } =
                    self.lower_typed_operand(arg, cursor, completed, Some(&src_repr))?
                else {
                    return Err(refuse("runtime-call-convert", &self.name));
                };
                let text_ptr = if *kind == HandleKind::Ascii {
                    let imp = self.imports.text_from_ascii();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[raw_ptr], Ty::Ptr)
                } else {
                    raw_ptr
                };
                let prec_v = self.emit_const(&mut cursor.insts, Constant::I32(prec));
                let imp = self.imports.instans_from_text();
                let ins_ptr =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, prec_v], Ty::Ptr);
                let null_ptr = self.emit_const(&mut cursor.insts, Constant::NullPtr);
                let failed = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, ins_ptr, null_ptr);
                self.finish_fallible_instant_convert(
                    failed,
                    LoweredValue::Handle {
                        ptr: ins_ptr,
                        kind: HandleKind::Instant,
                    },
                    destination,
                    conv,
                    &dst_repr,
                    ("Failed", "textus", "instans"),
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            // 2. `valor` -> `instant` (fallible dynamic unbox / RFC 3339 parse).
            (ValueRepr::Handle(HandleKind::Value), ValueRepr::Handle(HandleKind::Instant)) => {
                let prec = instans_precision_code(self.mir_ctx, conv.target_ty.semantic_id())
                    .ok_or_else(|| refuse("runtime-call-convert", &self.name))?;
                let LoweredValue::Handle { ptr: val_ptr, .. } =
                    self.lower_typed_operand(arg, cursor, completed, Some(&src_repr))?
                else {
                    return Err(refuse("runtime-call-convert", &self.name));
                };
                let prec_v = self.emit_const(&mut cursor.insts, Constant::I32(prec));
                let imp = self.imports.instans_from_valor();
                let ins_ptr =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[val_ptr, prec_v], Ty::Ptr);
                let null_ptr = self.emit_const(&mut cursor.insts, Constant::NullPtr);
                let failed = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, ins_ptr, null_ptr);
                self.finish_fallible_instant_convert(
                    failed,
                    LoweredValue::Handle {
                        ptr: ins_ptr,
                        kind: HandleKind::Instant,
                    },
                    destination,
                    conv,
                    &dst_repr,
                    ("Failed", "valor", "instans"),
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            // 3. `int` / scalar integer -> `instant` (epoch count in target precision).
            (ValueRepr::Scalar(src_info), ValueRepr::Handle(HandleKind::Instant))
                if src_info.ty.is_int()
                    && src_info.ty != Ty::I128
                    && src_info.policy != ScalarPolicy::Bool
                    && !src_info.is_raw_bits() =>
            {
                let prec = instans_precision_code(self.mir_ctx, conv.target_ty.semantic_id())
                    .ok_or_else(|| refuse("runtime-call-convert", &self.name))?;
                let (raw_epoch, _) =
                    self.lower_scalar_operand(arg, cursor, completed, Some(*src_info))?;
                let epoch = self.fit_extend(&mut cursor.insts, raw_epoch, *src_info, Ty::I64);
                let prec_v = self.emit_const(&mut cursor.insts, Constant::I32(prec));
                let imp = self.imports.instans_from_epoch();
                let ins_ptr =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[epoch, prec_v], Ty::Ptr);
                let out = LoweredValue::Handle {
                    ptr: ins_ptr,
                    kind: HandleKind::Instant,
                };
                if src_info.is_unsigned() && src_info.bit_width >= 64 {
                    let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                    let failed = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, epoch, zero);
                    self.finish_fallible_instant_convert(
                        failed,
                        out,
                        destination,
                        conv,
                        &dst_repr,
                        ("OutOfRange", "numerus", "instans"),
                        cursor,
                        completed,
                    )?;
                } else {
                    self.write_opt_dest(destination, out, cursor, completed)?;
                }
                Ok(true)
            }
            // 4. `instant` -> `instant` (retag / truncate to target precision).
            (ValueRepr::Handle(HandleKind::Instant), ValueRepr::Handle(HandleKind::Instant)) => {
                let src_prec = instans_precision_code(self.mir_ctx, conv.source_ty.semantic_id());
                let dst_prec = instans_precision_code(self.mir_ctx, conv.target_ty.semantic_id())
                    .ok_or_else(|| refuse("runtime-call-convert", &self.name))?;
                let LoweredValue::Handle { ptr: ins_ptr, .. } =
                    self.lower_typed_operand(arg, cursor, completed, Some(&src_repr))?
                else {
                    return Err(refuse("runtime-call-convert", &self.name));
                };
                let out_ptr = if src_prec == Some(dst_prec) {
                    ins_ptr
                } else {
                    let prec_v = self.emit_const(&mut cursor.insts, Constant::I32(dst_prec));
                    let imp = self.imports.instans_retag();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[ins_ptr, prec_v], Ty::Ptr)
                };
                self.write_opt_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: out_ptr,
                        kind: HandleKind::Instant,
                    },
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            // 5. `instant` -> `int` / narrow / unsigned (bounds-checked epoch read).
            (ValueRepr::Handle(HandleKind::Instant), ValueRepr::Scalar(dst_info))
                if dst_info.ty.is_int()
                    && dst_info.policy != ScalarPolicy::Bool
                    && !peel_aliases(self.mir_ctx, conv.target_ty.semantic_id()).is_some_and(
                        |t| {
                            matches!(
                                self.types.get(t),
                                Type::RangedInt { .. } | Type::WitnessRangedInt { .. }
                            )
                        },
                    ) =>
            {
                let LoweredValue::Handle { ptr: ins_ptr, .. } =
                    self.lower_typed_operand(arg, cursor, completed, Some(&src_repr))?
                else {
                    return Err(refuse("runtime-call-convert", &self.name));
                };
                let imp = self.imports.instans_epoch();
                let epoch = self.call_rt_import_val(&mut cursor.insts, imp, &[ins_ptr], Ty::I64);
                let (out_val, failed_opt) =
                    self.emit_instant_epoch_to_scalar(&mut cursor.insts, epoch, *dst_info);
                let out = LoweredValue::Scalar(out_val, *dst_info);
                if let Some(failed) = failed_opt {
                    self.finish_fallible_instant_convert(
                        failed,
                        out,
                        destination,
                        conv,
                        &dst_repr,
                        ("OutOfRange", "instans", "numerus"),
                        cursor,
                        completed,
                    )?;
                } else {
                    self.write_opt_dest(destination, out, cursor, completed)?;
                }
                Ok(true)
            }
            // 6. `instant` -> `text` / `ascii`.
            (
                ValueRepr::Handle(HandleKind::Instant),
                ValueRepr::Handle(dst_kind @ (HandleKind::Text | HandleKind::Ascii)),
            ) if !peel_aliases(self.mir_ctx, conv.target_ty.semantic_id()).is_some_and(|t| {
                matches!(
                    self.types.get(t),
                    Type::BoundedString { .. } | Type::BoundedAscii { .. }
                )
            }) =>
            {
                let LoweredValue::Handle { ptr: ins_ptr, .. } =
                    self.lower_typed_operand(arg, cursor, completed, Some(&src_repr))?
                else {
                    return Err(refuse("runtime-call-convert", &self.name));
                };
                let txt_imp = self.imports.instans_get_text();
                let txt_ptr =
                    self.call_rt_import_val(&mut cursor.insts, txt_imp, &[ins_ptr], Ty::Ptr);
                let out_ptr = if *dst_kind == HandleKind::Ascii {
                    let ascii_imp = self.imports.ascii_from_text();
                    self.call_rt_import_val(&mut cursor.insts, ascii_imp, &[txt_ptr], Ty::Ptr)
                } else {
                    txt_ptr
                };
                self.write_opt_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: out_ptr,
                        kind: *dst_kind,
                    },
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn emit_instant_epoch_to_scalar(
        &mut self,
        insts: &mut Vec<Inst>,
        epoch: ValId,
        dst_info: ScalarInfo,
    ) -> (ValId, Option<ValId>) {
        let zero = self.emit_const(insts, Constant::I64(0));
        if dst_info.ty == Ty::I128 {
            if dst_info.is_signed_int() {
                let out = self.emit_convert(insts, ConvertOp::SExt, epoch, Ty::I128);
                return (out, None);
            }
            let neg = self.emit_cmp(insts, CmpOp::SLt, epoch, zero);
            let out = self.emit_convert(insts, ConvertOp::ZExt, epoch, Ty::I128);
            return (out, Some(neg));
        }
        let failed = if dst_info.is_unsigned() {
            let neg = self.emit_cmp(insts, CmpOp::SLt, epoch, zero);
            if dst_info.bit_width >= 64 {
                Some(neg)
            } else {
                let hi = (1i64 << dst_info.bit_width) - 1;
                let hi_c = self.emit_const(insts, Constant::I64(hi));
                let above = self.emit_cmp(insts, CmpOp::SGt, epoch, hi_c);
                Some(self.emit_bit(insts, BitOp::Or, Ty::I8, neg, above))
            }
        } else if dst_info.bit_width >= 64 {
            None
        } else {
            let lo = -(1i64 << (dst_info.bit_width - 1));
            let hi = (1i64 << (dst_info.bit_width - 1)) - 1;
            let lo_c = self.emit_const(insts, Constant::I64(lo));
            let hi_c = self.emit_const(insts, Constant::I64(hi));
            let below = self.emit_cmp(insts, CmpOp::SLt, epoch, lo_c);
            let above = self.emit_cmp(insts, CmpOp::SGt, epoch, hi_c);
            Some(self.emit_bit(insts, BitOp::Or, Ty::I8, below, above))
        };
        let converted = if dst_info.ty == Ty::I64 {
            epoch
        } else {
            self.emit_convert(insts, ConvertOp::Trunc, epoch, dst_info.ty)
        };
        let out = self.canonicalize(insts, converted, dst_info);
        (out, failed)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_fallible_instant_convert(
        &mut self,
        failed: ValId,
        ok_val: LoweredValue,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        dst_repr: &ValueRepr,
        fault: (&'static str, &'static str, &'static str),
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let saved = cursor.block_vals.clone();
        if let Some(rec_bb) = conv.recovery_block {
            let tgt = self.resolve_block(rec_bb)?;
            let ok_bb = self.alloc_block();
            seal_branch(cursor, completed, failed, tgt, ok_bb, ok_bb, saved);
            return self.write_opt_dest(destination, ok_val, cursor, completed);
        }
        if let Some(rec_op) = conv.recovery.as_ref() {
            let ok_bb = self.alloc_block();
            let fail_bb = self.alloc_block();
            let done_bb = self.alloc_block();
            seal_branch(
                cursor,
                completed,
                failed,
                fail_bb,
                ok_bb,
                ok_bb,
                saved.clone(),
            );
            self.write_opt_dest(destination, ok_val, cursor, completed)?;
            seal_jump(cursor, completed, done_bb, fail_bb, saved.clone());
            let fb_v = self.lower_typed_operand(rec_op, cursor, completed, Some(dst_repr))?;
            self.write_opt_dest(destination, fb_v, cursor, completed)?;
            seal_jump(cursor, completed, done_bb, done_bb, saved);
            return Ok(());
        }
        let ok_bb = self.alloc_block();
        let fail_bb = self.alloc_block();
        seal_branch(
            cursor,
            completed,
            failed,
            fail_bb,
            ok_bb,
            fail_bb,
            saved.clone(),
        );
        let src = ConversionFailureSource::Fault {
            variant: fault.0,
            from: fault.1,
            to: fault.2,
            err_msg: None,
        };
        let term = self.emit_conversion_failure_term(src, cursor, completed)?;
        let old = std::mem::replace(cursor, fresh_cursor(ok_bb, saved));
        completed.push(Block {
            id: old.cur_bb_id,
            hint: BlockHint::Cold,
            params: old.cur_bb_params,
            insts: old.insts,
            term,
        });
        self.write_opt_dest(destination, ok_val, cursor, completed)
    }

    /// Lower `MirIntrinsic::Convert` targeting `Type::WitnessRangedInt { policy, width, .. }`
    /// with 3 operands `[value, lo, hi]`, matching CLIF `witness_int_store` semantics.
    pub(crate) fn try_lower_witness_ranged_convert(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let Some(peeled) = peel_aliases(self.mir_ctx, conv.target_ty.semantic_id()) else {
            return Ok(false);
        };
        let Type::WitnessRangedInt { policy, width, .. } = *self.types.get(peeled) else {
            return Ok(false);
        };
        let [val_op, lo_op, hi_op] = args else {
            return Err(refuse("witness-ranged-arity", &self.name));
        };
        let Some((width_lo, width_hi)) = width.integer_range() else {
            return Err(refuse("non-native-int-width", &self.name));
        };
        let ValueRepr::Scalar(dst_info) =
            crate::extra_types::classify_witness_ranged_int(policy, width, &self.name)?
        else {
            return Err(refuse("non-native-int-width", &self.name));
        };
        let (raw_val, val_info) = self.lower_scalar_operand(val_op, cursor, completed, None)?;
        let (raw_lo, lo_info) = self.lower_scalar_operand(lo_op, cursor, completed, None)?;
        let (raw_hi, hi_info) = self.lower_scalar_operand(hi_op, cursor, completed, None)?;
        if !val_info.ty.is_int()
            || !lo_info.ty.is_int()
            || !hi_info.ty.is_int()
            || (val_info.is_unsigned() && val_info.bit_width >= 128)
            || (lo_info.is_unsigned() && lo_info.bit_width >= 128)
            || (hi_info.is_unsigned() && hi_info.bit_width >= 128)
        {
            return Err(refuse("runtime-call-convert", &self.name));
        }

        let val_w = self.fit_extend(&mut cursor.insts, raw_val, val_info, Ty::I128);
        let lo_w = self.fit_extend(&mut cursor.insts, raw_lo, lo_info, Ty::I128);
        let hi_w = self.fit_extend(&mut cursor.insts, raw_hi, hi_info, Ty::I128);

        let w_lo_c = self.emit_const(&mut cursor.insts, Constant::I128(width_lo));
        let w_hi_c = self.emit_const(&mut cursor.insts, Constant::I128(width_hi));
        let lo_below = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, lo_w, w_lo_c);
        let lo_c = self.emit_select(&mut cursor.insts, Ty::I128, lo_below, w_lo_c, lo_w);
        let hi_above = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, hi_w, w_hi_c);
        let hi_c = self.emit_select(&mut cursor.insts, Ty::I128, hi_above, w_hi_c, hi_w);
        let empty = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, hi_c, lo_c);

        let i128_trap_info = scalar(Ty::I128, ScalarPolicy::TrappingSigned, 128);
        let trap_name = format!("{}<{}, witness range>", policy.word(), width.rust_type());
        let build_store_trap = |this: &Self, overflow: bool| -> Option<StoreTrapInfo> {
            let site = conv.store.as_ref()?;
            let slot = site
                .slot
                .and_then(|sym| this.interner.map(|i| i.resolve(sym)));
            let mut suffix =
                radix_mir_core::store_trap::store_trap_suffix(site, slot, &trap_name, false);
            if overflow {
                suffix.push_str(" (integer overflow)");
            }
            Some(StoreTrapInfo {
                suffix,
                unsigned_slot: width.is_unsigned_int(),
            })
        };

        let out_w = match policy {
            IntPolicy::Trapping => {
                let below = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, val_w, lo_c);
                let above = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, val_w, hi_c);
                let oob = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, below, above);
                let outside = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, empty, oob);
                if conv.recovery_block.is_some()
                    || conv.recovery.is_some()
                    || (conv.store.is_none() && self.is_conversion_error_channel())
                {
                    let narrowed = if dst_info.ty == Ty::I128 {
                        val_w
                    } else {
                        self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, val_w, dst_info.ty)
                    };
                    let out = self.canonicalize(&mut cursor.insts, narrowed, dst_info);
                    self.finish_fallible_instant_convert(
                        outside,
                        LoweredValue::Scalar(out, dst_info),
                        destination,
                        conv,
                        &ValueRepr::Scalar(dst_info),
                        ("OutOfRange", "numerus", "numerus"),
                        cursor,
                        completed,
                    )?;
                    return Ok(true);
                }
                let store_info = build_store_trap(self, true);
                let trap = match store_info.as_ref() {
                    Some(info) => ScalarOverflowTrap::Store(info),
                    None => ScalarOverflowTrap::ConversionOutOfRange,
                };
                self.emit_store_trap_branch(
                    cursor,
                    completed,
                    outside,
                    val_w,
                    i128_trap_info,
                    trap,
                );
                val_w
            }
            IntPolicy::Saturating => {
                let store_info = build_store_trap(self, false);
                let trap = match store_info.as_ref() {
                    Some(info) => ScalarOverflowTrap::Store(info),
                    None => ScalarOverflowTrap::ConversionOutOfRange,
                };
                self.emit_store_trap_branch(cursor, completed, empty, val_w, i128_trap_info, trap);
                let below = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, val_w, lo_c);
                let clamped = self.emit_select(&mut cursor.insts, Ty::I128, below, lo_c, val_w);
                let above = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, clamped, hi_c);
                self.emit_select(&mut cursor.insts, Ty::I128, above, hi_c, clamped)
            }
            IntPolicy::Wrapping => {
                let store_info = build_store_trap(self, false);
                let trap = match store_info.as_ref() {
                    Some(info) => ScalarOverflowTrap::Store(info),
                    None => ScalarOverflowTrap::ConversionOutOfRange,
                };
                self.emit_store_trap_branch(cursor, completed, empty, val_w, i128_trap_info, trap);
                self.emit_witness_wrap_i128(&mut cursor.insts, val_w, lo_c, hi_c)
            }
        };

        let narrowed = if dst_info.ty == Ty::I128 {
            out_w
        } else {
            self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, out_w, dst_info.ty)
        };
        let out = self.canonicalize(&mut cursor.insts, narrowed, dst_info);
        self.write_opt_dest(
            destination,
            LoweredValue::Scalar(out, dst_info),
            cursor,
            completed,
        )?;
        Ok(true)
    }

    fn emit_witness_wrap_i128(
        &mut self,
        insts: &mut Vec<Inst>,
        val_w: ValId,
        lo_c: ValId,
        hi_c: ValId,
    ) -> ValId {
        let zero = self.emit_const(insts, Constant::I128(0));
        let one = self.emit_const(insts, Constant::I128(1));
        let neg_one = self.emit_const(insts, Constant::I128(-1));
        let span_m1 = self.emit_tagged(
            insts,
            Ty::I128,
            Op::IntBin {
                op: IntBinOp::Sub,
                lhs: hi_c,
                rhs: lo_c,
            },
        );
        // Full 128-bit range (`hi - lo == u128::MAX`) wraps as identity.
        let is_full = self.emit_cmp(insts, CmpOp::Eq, span_m1, neg_one);
        let safe_span_m1 = self.emit_select(insts, Ty::I128, is_full, zero, span_m1);
        let span = self.emit_tagged(
            insts,
            Ty::I128,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: safe_span_m1,
                rhs: one,
            },
        );
        // Compute Euclidean residue `(val_w - lo_c) mod_euclid span` in unsigned 128-bit
        // arithmetic so negative bounds and wide `u64` spans never overflow signed `i128`.
        let is_ge = self.emit_cmp(insts, CmpOp::SGe, val_w, lo_c);
        let d_pos = self.emit_tagged(
            insts,
            Ty::I128,
            Op::IntBin {
                op: IntBinOp::Sub,
                lhs: val_w,
                rhs: lo_c,
            },
        );
        let d_neg = self.emit_tagged(
            insts,
            Ty::I128,
            Op::IntBin {
                op: IntBinOp::Sub,
                lhs: lo_c,
                rhs: val_w,
            },
        );
        let dist = self.emit_select(insts, Ty::I128, is_ge, d_pos, d_neg);
        let rem = self.emit_tagged(
            insts,
            Ty::I128,
            Op::IntBin {
                op: IntBinOp::URem,
                lhs: dist,
                rhs: span,
            },
        );
        let rem_is_zero = self.emit_cmp(insts, CmpOp::Eq, rem, zero);
        let neg_wrapped_raw = self.emit_tagged(
            insts,
            Ty::I128,
            Op::IntBin {
                op: IntBinOp::Sub,
                lhs: span,
                rhs: rem,
            },
        );
        let neg_wrapped = self.emit_select(insts, Ty::I128, rem_is_zero, zero, neg_wrapped_raw);
        let off = self.emit_select(insts, Ty::I128, is_ge, rem, neg_wrapped);
        let wrapped = self.emit_tagged(
            insts,
            Ty::I128,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: lo_c,
                rhs: off,
            },
        );
        self.emit_select(insts, Ty::I128, is_full, val_w, wrapped)
    }
}

#[cfg(test)]
#[path = "instant_test.rs"]
mod tests;
