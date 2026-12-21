//! Conversion error-channel routing, safe float<->int conversions, `via code`
//! codepoint lowering, and decimal-to-integer policy conversions for schema-1 LIR.
//!
//! Mirrors the CLIF oracle in:
//! - `crates/radix-mir-clif/src/lower/convert.rs` (`raise`, `float_to_int`, `convert_dec_int`)
//! - `crates/radix-mir-clif/src/lower/conversion_payload.rs` (`return_conversion_fault`)

use crate::aggregate::LoweredValue;
use crate::collections::i64_info;
use crate::emit::{encode_constant, rounding_from_params, width_max_constant, width_min_constant};
use crate::layout::{
    AggregateLayoutKind, HandleKind, ImportTable, PhysicalLayout, ValueRepr, VariantLayout,
    peel_aliases,
};
use crate::{
    BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarOverflowTrap, ScalarPolicy, refuse,
};
use radix_abi::{
    SYMBOL_CHAR_CODE, TRAP_KIND_CONVERSION, TRAP_KIND_PROGRAM_LOGIC, VALOR_CLASS_NIHIL,
    VALUE_KIND_TEXT, VALUE_KIND_VALOR,
};
use radix_lir::{
    BitOp, Block, BlockHint, BlockId, CmpOp, Constant, ConvertOp, ImportId, Inst, IntBinOp,
    MemFlags, Op, RoundingMode, Term, TrapKind, Ty, ValId,
};
use radix_mir::{MirConversion, MirOperand, MirPlace, MirSermoOp};
use radix_runtime_contract::trap::ConversionTrap;
use radix_types::{Type, TypeId};

/// Canonical conversion fault site labels (matching CLIF `conversion_payload::label`).
pub(crate) const LABEL_INT: &str = "numerus";
pub(crate) const LABEL_FLOAT: &str = "fractus";
pub(crate) const LABEL_TEXT: &str = "textus";
pub(crate) const LABEL_CHAR: &str = "character";
pub(crate) const LABEL_DECIMAL: &str = "decimal";

const F64_MIN_I64: f64 = -9_223_372_036_854_775_808.0; // -2^63 (exact)
const F64_MAX_I64_EXCL: f64 = 9_223_372_036_854_775_808.0; // 2^63 (exact)
const F64_MAX_U64_EXCL: f64 = 18_446_744_073_709_551_616.0; // 2^64 (exact)
const F64_MIN_I128: f64 = -170_141_183_460_469_231_731_687_303_715_884_105_728.0; // -2^127 (exact)
const F64_MAX_I128_EXCL: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0; // 2^127 (exact)
const F64_MAX_U128_EXCL: f64 = 340_282_366_920_938_463_463_374_607_431_768_211_456.0; // 2^128 (exact)

impl ImportTable {
    /// `__faber_rt_v1_char_code(arena, text) -> i64`.
    pub(crate) fn char_code(&mut self) -> ImportId {
        self.intern(SYMBOL_CHAR_CODE, vec![Ty::Ptr], vec![Ty::I64])
    }
}

/// Source identity for a conversion failure routed through [`FnLowerer::emit_conversion_failure`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum ConversionFailureSource {
    /// Static `ConversioFault` identity (`"Failed"` or `"OutOfRange"`), with optional
    /// pre-materialized runtime text handle for `textus` / `ignotum` error channels.
    Fault {
        variant: &'static str,
        from: &'static str,
        to: &'static str,
        err_msg: Option<ValId>,
    },
    /// Runtime `i32` conversion status (`1..=7`, matching [`ConversionTrap::from_status`]).
    Status(ValId),
}

fn make_trap(variant: &str, from: &str, to: &str) -> ConversionTrap {
    if variant == "OutOfRange" {
        ConversionTrap::out_of_range(from, to)
    } else {
        ConversionTrap::failed(from, to)
    }
}

fn status_for_trap(trap: &ConversionTrap) -> Option<i32> {
    match trap {
        ConversionTrap::Failed { from, to } if from == LABEL_TEXT && to == LABEL_INT => Some(1),
        ConversionTrap::OutOfRange { from, to } if from == LABEL_TEXT && to == LABEL_INT => Some(2),
        ConversionTrap::Failed { from, to } if from == LABEL_TEXT && to == LABEL_FLOAT => Some(3),
        ConversionTrap::OutOfRange { from, to } if from == LABEL_DECIMAL && to == LABEL_INT => {
            Some(4)
        }
        ConversionTrap::Failed { from, to } if from == LABEL_DECIMAL && to == LABEL_INT => Some(5),
        ConversionTrap::OutOfRange { from, to } if from == LABEL_INT && to == LABEL_INT => Some(6),
        ConversionTrap::OutOfRange { from, to } if from == LABEL_FLOAT && to == LABEL_INT => {
            Some(7)
        }
        _ => None,
    }
}

fn math_f64_rounding_opcode(mode: RoundingMode) -> i32 {
    match mode {
        RoundingMode::Floor => 23,
        RoundingMode::Ceil => 24,
        RoundingMode::HalfEven => 25,
        RoundingMode::Trunc => 26,
    }
}

fn float_bounds_for_int(dst_info: ScalarInfo) -> Option<(f64, f64, bool)> {
    // Returns `(lo_f64, hi_excl_f64, exact_at_f64)`.
    // Handle widths > 52 (especially `u128`, where `int_range()` returns `None`)
    // before calling `int_range()`.
    if dst_info.bit_width <= 52 {
        let (lo, hi) = dst_info.int_range()?;
        #[allow(clippy::cast_precision_loss)]
        return Some((lo as f64, (hi + 1) as f64, true));
    }
    match (dst_info.is_signed_int(), dst_info.bit_width) {
        (true, 64) => Some((F64_MIN_I64, F64_MAX_I64_EXCL, true)),
        (false, 64) => Some((0.0, F64_MAX_U64_EXCL, true)),
        (true, 128) => Some((F64_MIN_I128, F64_MAX_I128_EXCL, true)),
        (false, 128) => Some((0.0, F64_MAX_U128_EXCL, true)),
        (true, w) if w < 64 => Some((F64_MIN_I64, F64_MAX_I64_EXCL, false)),
        (false, w) if w < 64 => Some((0.0, F64_MAX_U64_EXCL, false)),
        (true, w) if w < 128 => Some((F64_MIN_I128, F64_MAX_I128_EXCL, false)),
        (false, w) if w < 128 => Some((0.0, F64_MAX_U128_EXCL, false)),
        _ => None,
    }
}

impl FnLowerer<'_> {
    /// Whether `self.err_repr` can carry a conversion fault (`textus`, `ignotum`, or `ConversioFault`).
    pub(crate) fn is_conversion_error_channel(&self) -> bool {
        match &self.err_repr {
            Some(ValueRepr::Handle(HandleKind::Text | HandleKind::Value)) => true,
            Some(ValueRepr::Physical(PhysicalLayout {
                kind: AggregateLayoutKind::Enum { variants, .. },
                ..
            })) => {
                self.find_conversion_fault_variant(variants, "Failed")
                    .is_some()
                    || self
                        .find_conversion_fault_variant(variants, "OutOfRange")
                        .is_some()
            }
            _ => false,
        }
    }

    /// Check whether `conv.params` contains a named hint (e.g. `"code"`).
    pub(crate) fn conv_has_param(&self, conv: &MirConversion, name: &str) -> bool {
        let Some(interner) = self.interner else {
            return false;
        };
        conv.params.iter().any(|sym| interner.resolve(*sym) == name)
    }

    fn find_conversion_fault_variant<'a>(
        &self,
        variants: &'a [VariantLayout],
        variant_name: &str,
    ) -> Option<&'a VariantLayout> {
        variants.iter().find(|v| {
            self.mir_ctx
                .display_names
                .get(&v.def)
                .and_then(|qname| qname.split_once('.'))
                == Some(("ConversioFault", variant_name))
        })
    }

    fn emit_store_offset(&mut self, insts: &mut Vec<Inst>, addr: ValId, offset: u32, val: ValId) {
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr,
                offset: i32::try_from(offset).unwrap_or(0),
                val,
                flags: MemFlags::natural(),
            },
        });
    }

    fn build_conversion_fault_record(
        &mut self,
        layout: &PhysicalLayout,
        variant_layout: &VariantLayout,
        from: &str,
        to: &str,
        cursor: &mut BlockCursor,
    ) -> Result<LoweredValue, LowerError> {
        let slot = self.alloc_layout_slot(layout.size, layout.align);
        let addr = self.emit_stack_addr(&mut cursor.insts, slot);
        let tag = self.emit_const(&mut cursor.insts, Constant::I32(variant_layout.tag));
        self.emit_store_offset(&mut cursor.insts, addr, 0, tag);
        for field in &variant_layout.fields {
            if !matches!(field.repr, ValueRepr::Handle(HandleKind::Text)) {
                return Err(refuse("conversion-fault-field-type", &self.name));
            }
            let Some(sym_name) = self.interner.map(|i| i.resolve(field.name)) else {
                return Err(refuse("conversion-fault-field-name", &self.name));
            };
            let label = match sym_name {
                "from" => from,
                "to" => to,
                _ => return Err(refuse("conversion-fault-field-name", &self.name)),
            };
            let txt_id = self.data.intern_text(label);
            let txt_ptr = self.emit_data_addr(&mut cursor.insts, txt_id);
            self.emit_store_offset(&mut cursor.insts, addr, field.offset, txt_ptr);
        }
        Ok(LoweredValue::Physical {
            addr,
            layout: layout.clone(),
            base_place: None,
        })
    }

    fn emit_uncaught_trap_for_fault(
        &mut self,
        trap: &ConversionTrap,
        err_msg: Option<ValId>,
        cursor: &mut BlockCursor,
    ) -> Term {
        if let Some(code) = status_for_trap(trap) {
            let status = self.emit_const(&mut cursor.insts, Constant::I32(code));
            let imp = self.imports.trap_conversion_status();
            self.call_rt_import_void(&mut cursor.insts, imp, &[status]);
        } else {
            let msg_ptr = match err_msg {
                Some(ptr) => ptr,
                None => {
                    let msg_id = self.data.intern_text(&trap.text());
                    self.emit_data_addr(&mut cursor.insts, msg_id)
                }
            };
            let kind = self.emit_const(&mut cursor.insts, Constant::I32(TRAP_KIND_CONVERSION));
            let imp = self.imports.trap();
            self.call_rt_import_void(&mut cursor.insts, imp, &[msg_ptr, kind]);
        }
        Term::Trap {
            kind: TrapKind::ConversionFailed,
            site: 0,
        }
    }

    fn emit_single_conversion_fault_term(
        &mut self,
        trap: &ConversionTrap,
        err_msg: Option<ValId>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Term, LowerError> {
        let (from, to) = match trap {
            ConversionTrap::Failed { from, to } | ConversionTrap::OutOfRange { from, to } => {
                (from.as_str(), to.as_str())
            }
        };
        let (_, variant_name) = trap.fault_identity();
        match self.err_repr.clone() {
            Some(ValueRepr::Physical(layout)) => {
                if let AggregateLayoutKind::Enum { variants, .. } = &layout.kind
                    && let Some(variant_layout) =
                        self.find_conversion_fault_variant(variants, variant_name)
                {
                    let variant_layout = variant_layout.clone();
                    let rec = self.build_conversion_fault_record(
                        &layout,
                        &variant_layout,
                        from,
                        to,
                        cursor,
                    )?;
                    return self.emit_failable_error_return(rec, cursor, completed);
                }
                Ok(self.emit_uncaught_trap_for_fault(trap, err_msg, cursor))
            }
            Some(ValueRepr::Handle(HandleKind::Text)) => {
                let msg_ptr = match err_msg {
                    Some(ptr) => ptr,
                    None => {
                        let msg_id = self.data.intern_text(&trap.text());
                        self.emit_data_addr(&mut cursor.insts, msg_id)
                    }
                };
                self.emit_failable_error_return(
                    LoweredValue::Handle {
                        ptr: msg_ptr,
                        kind: HandleKind::Text,
                    },
                    cursor,
                    completed,
                )
            }
            Some(ValueRepr::Handle(HandleKind::Value)) => {
                let msg_ptr = match err_msg {
                    Some(ptr) => ptr,
                    None => {
                        let msg_id = self.data.intern_text(&trap.text());
                        self.emit_data_addr(&mut cursor.insts, msg_id)
                    }
                };
                let box_imp = self.imports.value_text();
                let boxed =
                    self.call_rt_import_val(&mut cursor.insts, box_imp, &[msg_ptr], Ty::Ptr);
                self.emit_failable_error_return(
                    LoweredValue::Handle {
                        ptr: boxed,
                        kind: HandleKind::Value,
                    },
                    cursor,
                    completed,
                )
            }
            _ => Ok(self.emit_uncaught_trap_for_fault(trap, err_msg, cursor)),
        }
    }

    /// Emit the terminal sequence for a conversion failure inside an already-entered fail block.
    ///
    /// Routes to `self.err_repr` when it is a conversion error channel (`ConversioFault`,
    /// `textus`, or `ignotum`), otherwise emits an uncaught exit-65 conversion trap.
    pub(crate) fn emit_conversion_failure_term(
        &mut self,
        source: ConversionFailureSource,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Term, LowerError> {
        if !self.is_conversion_error_channel() {
            return Ok(match source {
                ConversionFailureSource::Status(status) => {
                    let imp = self.imports.trap_conversion_status();
                    self.call_rt_import_void(&mut cursor.insts, imp, &[status]);
                    Term::Trap {
                        kind: TrapKind::ConversionFailed,
                        site: 0,
                    }
                }
                ConversionFailureSource::Fault {
                    variant,
                    from,
                    to,
                    err_msg,
                } => {
                    let trap = make_trap(variant, from, to);
                    self.emit_uncaught_trap_for_fault(&trap, err_msg, cursor)
                }
            });
        }
        match source {
            ConversionFailureSource::Fault {
                variant,
                from,
                to,
                err_msg,
            } => {
                let trap = make_trap(variant, from, to);
                self.emit_single_conversion_fault_term(&trap, err_msg, cursor, completed)
            }
            ConversionFailureSource::Status(status) => {
                for code in ConversionTrap::SPECIAL_STATUSES {
                    let matched_bb = self.alloc_block();
                    let remaining_bb = self.alloc_block();
                    let expected = self.emit_const(&mut cursor.insts, Constant::I32(code));
                    let eq = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, status, expected);
                    let cur = std::mem::replace(
                        cursor,
                        BlockCursor {
                            cur_bb_id: matched_bb,
                            cur_bb_params: vec![],
                            insts: Vec::new(),
                            block_vals: Default::default(),
                        },
                    );
                    completed.push(Block {
                        id: cur.cur_bb_id,
                        hint: BlockHint::Cold,
                        params: cur.cur_bb_params,
                        insts: cur.insts,
                        term: Term::Branch {
                            cond: eq,
                            then_bb: matched_bb,
                            then_args: vec![],
                            else_bb: remaining_bb,
                            else_args: vec![],
                        },
                    });
                    let trap = ConversionTrap::from_status(code);
                    let matched_term =
                        self.emit_single_conversion_fault_term(&trap, None, cursor, completed)?;
                    let matched_done = std::mem::replace(
                        cursor,
                        BlockCursor {
                            cur_bb_id: remaining_bb,
                            cur_bb_params: vec![],
                            insts: Vec::new(),
                            block_vals: Default::default(),
                        },
                    );
                    completed.push(Block {
                        id: matched_done.cur_bb_id,
                        hint: BlockHint::Cold,
                        params: matched_done.cur_bb_params,
                        insts: matched_done.insts,
                        term: matched_term,
                    });
                }
                let default_trap = ConversionTrap::from_status(1);
                self.emit_single_conversion_fault_term(&default_trap, None, cursor, completed)
            }
        }
    }

    /// Branch on `cond` to a cold block running [`Self::emit_conversion_failure_term`],
    /// continuing normal execution in a fresh block preserving `cursor.block_vals`.
    pub(crate) fn emit_conversion_failure(
        &mut self,
        cond: ValId,
        source: ConversionFailureSource,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let fail_bb = self.alloc_block();
        let cont_bb = self.alloc_block();
        let saved_vals = cursor.block_vals.clone();
        let cur = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: fail_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: Default::default(),
            },
        );
        completed.push(Block {
            id: cur.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur.cur_bb_params,
            insts: cur.insts,
            term: Term::Branch {
                cond,
                then_bb: fail_bb,
                then_args: vec![],
                else_bb: cont_bb,
                else_args: vec![],
            },
        });
        let fail_term = self.emit_conversion_failure_term(source, cursor, completed)?;
        let fail_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: cont_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: saved_vals,
            },
        );
        completed.push(Block {
            id: fail_done.cur_bb_id,
            hint: BlockHint::Cold,
            params: fail_done.cur_bb_params,
            insts: fail_done.insts,
            term: fail_term,
        });
        Ok(())
    }

    /// Read `numeric_parse_status()` immediately and route nonzero codes through
    /// [`Self::emit_conversion_failure`] (when explicit) or status trap (exit 65).
    pub(crate) fn emit_decimal_status_failure(
        &mut self,
        conv: &MirConversion,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let imp = self.imports.numeric_parse_status();
        let status = self.call_rt_import_val(&mut cursor.insts, imp, &[], Ty::I32);
        let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
        let failed = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, status, zero);
        if conv.store.is_none() && self.is_conversion_error_channel() {
            self.emit_conversion_failure(
                failed,
                ConversionFailureSource::Status(status),
                cursor,
                completed,
            )
        } else {
            self.emit_conversion_status_trap_branch(cursor, completed, failed, status);
            Ok(())
        }
    }

    fn emit_ranged_int_oob(
        &mut self,
        insts: &mut Vec<Inst>,
        val: ValId,
        val_info: ScalarInfo,
        lo: i128,
        hi: i128,
    ) -> ValId {
        let (lo_ok, hi_ok) = if val_info.ty == Ty::I128 && val_info.is_unsigned() {
            let lo_ok = if lo < 0 {
                self.emit_const(insts, Constant::I8(1))
            } else {
                let lo_c = self.emit_const(insts, encode_constant(Ty::I128, lo));
                self.emit_cmp(insts, CmpOp::UGe, val, lo_c)
            };
            let hi_ok = if hi < 0 {
                self.emit_const(insts, Constant::I8(0))
            } else {
                let hi_c = self.emit_const(insts, encode_constant(Ty::I128, hi));
                self.emit_cmp(insts, CmpOp::ULe, val, hi_c)
            };
            (lo_ok, hi_ok)
        } else {
            let wval = self.widen_scalar(insts, val, val_info, Ty::I128);
            let lo_c = self.emit_const(insts, encode_constant(Ty::I128, lo));
            let hi_c = self.emit_const(insts, encode_constant(Ty::I128, hi));
            let lo_ok = self.emit_cmp(insts, CmpOp::SGe, wval, lo_c);
            let hi_ok = self.emit_cmp(insts, CmpOp::SLe, wval, hi_c);
            (lo_ok, hi_ok)
        };
        let in_range = self.emit_bit(insts, BitOp::And, Ty::I8, lo_ok, hi_ok);
        let one = self.emit_const(insts, Constant::I8(1));
        self.emit_bit(insts, BitOp::Xor, Ty::I8, in_range, one)
    }

    pub(crate) fn emit_optional_conversion_failure_term(
        &mut self,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Term, LowerError> {
        let opt_num_msg = || radix_runtime_contract::trap::text::OPTIONAL_NUMERIC_CONVERSION_FAILED;
        let (to, err_msg) = match dst_repr {
            ValueRepr::Scalar(s) if s.ty.is_float() => {
                let msg_id = self.data.intern_text(opt_num_msg());
                (
                    LABEL_FLOAT,
                    Some(self.emit_data_addr(&mut cursor.insts, msg_id)),
                )
            }
            ValueRepr::Scalar(s) if matches!(s.policy, ScalarPolicy::Bool) => (LABEL_INT, None),
            ValueRepr::Scalar(_) => {
                let msg_id = self.data.intern_text(opt_num_msg());
                (
                    LABEL_INT,
                    Some(self.emit_data_addr(&mut cursor.insts, msg_id)),
                )
            }
            ValueRepr::Handle(HandleKind::Text | HandleKind::Ascii) => (LABEL_TEXT, None),
            _ => ("value", None),
        };
        self.emit_conversion_failure_term(
            ConversionFailureSource::Fault {
                variant: "Failed",
                from: "optional",
                to,
                err_msg,
            },
            cursor,
            completed,
        )
    }

    /// Explicit integer-to-integer narrowing/range check routed through `err_repr`
    /// (`ConversioFault.OutOfRange`, `textus`, or `ignotum`) when `conv.store.is_none()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_explicit_int_convert_to_channel(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        val: ValId,
        op_info: ScalarInfo,
        dst_info: ScalarInfo,
        resolved_target: TypeId,
    ) -> Result<ValId, LowerError> {
        let fail_src = ConversionFailureSource::Fault {
            variant: "OutOfRange",
            from: LABEL_INT,
            to: LABEL_INT,
            err_msg: None,
        };
        if let Type::RangedInt { policy, lo, hi, .. } = *self.types.get(resolved_target) {
            if policy == radix_types::IntPolicy::Trapping {
                let oob = self.emit_ranged_int_oob(&mut cursor.insts, val, op_info, lo, hi);
                self.emit_conversion_failure(oob, fail_src, cursor, completed)?;
                let narrowed = if op_info.ty == dst_info.ty {
                    val
                } else {
                    self.fit_extend(&mut cursor.insts, val, op_info, dst_info.ty)
                };
                return Ok(self.canonicalize(&mut cursor.insts, narrowed, dst_info));
            }
            return self.finish_ranged_int_store(
                cursor,
                completed,
                val,
                op_info,
                dst_info,
                policy,
                lo,
                hi,
                ScalarOverflowTrap::ConversionOutOfRange,
            );
        }

        if !matches!(
            dst_info.policy,
            ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned
        ) {
            return Ok(self.finish_scalar_to_dst_with_store(
                cursor,
                completed,
                val,
                op_info,
                dst_info,
                ScalarOverflowTrap::ConversionOutOfRange,
            ));
        }

        let op_bits = op_info.ty.int_bits().unwrap_or(64);
        let dst_bits = dst_info.ty.int_bits().unwrap_or(64);
        if op_bits == dst_bits {
            if op_info.is_signed_int() != dst_info.is_signed_int()
                && op_info.policy != ScalarPolicy::Bits
                && dst_info.policy != ScalarPolicy::Bits
            {
                let zero = self.emit_const(&mut cursor.insts, crate::zero_constant(op_info.ty));
                let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, val, zero);
                self.emit_conversion_failure(neg, fail_src, cursor, completed)?;
            }
            if u32::from(dst_info.bit_width) < dst_bits {
                let min = self.emit_const(&mut cursor.insts, width_min_constant(dst_info));
                let max = self.emit_const(&mut cursor.insts, width_max_constant(dst_info));
                let (lt_op, gt_op) = if dst_info.is_signed_int() {
                    (CmpOp::SLt, CmpOp::SGt)
                } else {
                    (CmpOp::ULt, CmpOp::UGt)
                };
                let below = self.emit_cmp(&mut cursor.insts, lt_op, val, min);
                let above = self.emit_cmp(&mut cursor.insts, gt_op, val, max);
                let oob = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, below, above);
                self.emit_conversion_failure(oob, fail_src, cursor, completed)?;
            }
            return Ok(self.canonicalize(&mut cursor.insts, val, dst_info));
        }
        if op_bits < dst_bits {
            let widened = self.widen_scalar(&mut cursor.insts, val, op_info, dst_info.ty);
            if op_info.is_signed_int() && dst_info.is_unsigned() {
                let zero = self.emit_const(&mut cursor.insts, crate::zero_constant(dst_info.ty));
                let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, widened, zero);
                self.emit_conversion_failure(neg, fail_src, cursor, completed)?;
            }
            let widened_info = ScalarInfo {
                ty: dst_info.ty,
                policy: dst_info.policy,
                bit_width: dst_info.bit_width,
            };
            return self.lower_explicit_int_convert_to_channel(
                cursor,
                completed,
                widened,
                widened_info,
                dst_info,
                resolved_target,
            );
        }

        // `op_bits > dst_bits`: check `dst_info` range at `op_info.ty` before truncating.
        if let Some((lo, hi)) = dst_info.int_range() {
            let oob = if op_info.is_unsigned() {
                let hi_c = self.emit_const(&mut cursor.insts, encode_constant(op_info.ty, hi));
                self.emit_cmp(&mut cursor.insts, CmpOp::UGt, val, hi_c)
            } else {
                let lo_c = self.emit_const(&mut cursor.insts, encode_constant(op_info.ty, lo));
                let hi_c = self.emit_const(&mut cursor.insts, encode_constant(op_info.ty, hi));
                let below = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, val, lo_c);
                let above = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, val, hi_c);
                self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, below, above)
            };
            self.emit_conversion_failure(oob, fail_src, cursor, completed)?;
        }
        let narrowed = self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, val, dst_info.ty);
        Ok(self.canonicalize(&mut cursor.insts, narrowed, dst_info))
    }

    // -----------------------------------------------------------------------
    // Safe float <-> int conversion (recovery, error channel, & trap)
    // -----------------------------------------------------------------------

    /// Round an `f64` value according to `mode` via `__faber_rt_v1_math_f64`
    /// (opcodes `23=floor, 24=ceil, 25=round_ties_even, 26=trunc`).
    fn emit_rounded_f64(
        &mut self,
        insts: &mut Vec<Inst>,
        f64_val: ValId,
        mode: RoundingMode,
    ) -> ValId {
        let op = self.emit_const(insts, Constant::I32(math_f64_rounding_opcode(mode)));
        let imp = self.imports.math_f64();
        self.call_rt_import_val(insts, imp, &[op, f64_val], Ty::F64)
    }

    /// Returns an `i8` flag (`1` when `rounded` is NaN, ±Inf, or outside `dst_info`'s carrier range).
    fn emit_float_to_int_oob(
        &mut self,
        insts: &mut Vec<Inst>,
        rounded: ValId,
        dst_info: ScalarInfo,
    ) -> Option<(ValId, bool)> {
        let (lo, hi_excl, exact) = float_bounds_for_int(dst_info)?;
        let lo_c = self.emit_const(insts, Constant::F64(lo));
        let hi_c = self.emit_const(insts, Constant::F64(hi_excl));
        let ge_lo = self.emit_cmp(insts, CmpOp::FGe, rounded, lo_c);
        let lt_hi = self.emit_cmp(insts, CmpOp::FLt, rounded, hi_c);
        let fits = self.emit_bit(insts, BitOp::And, Ty::I8, ge_lo, lt_hi);
        let one = self.emit_const(insts, Constant::I8(1));
        Some((self.emit_bit(insts, BitOp::Xor, Ty::I8, fits, one), exact))
    }

    /// Convert an in-range rounded `f64` to the destination integer's raw carrier
    /// without canonicalizing, so non-carrier-width bounds checks observe the true value.
    fn emit_in_range_rounded_f64_to_int(
        &mut self,
        insts: &mut Vec<Inst>,
        rounded: ValId,
        dst_info: ScalarInfo,
    ) -> ValId {
        let op = if dst_info.is_signed_int() {
            ConvertOp::FloatToSInt(RoundingMode::Trunc)
        } else {
            ConvertOp::FloatToUInt(RoundingMode::Trunc)
        };
        let carrier = if dst_info.ty.int_bits().unwrap_or(32) < 32 {
            Ty::I32
        } else {
            dst_info.ty
        };
        let wide = self.emit_convert(insts, op, rounded, carrier);
        if carrier == dst_info.ty {
            wide
        } else {
            self.emit_convert(insts, ConvertOp::Trunc, wide, dst_info.ty)
        }
    }

    fn emit_int_range_oob(
        &mut self,
        insts: &mut Vec<Inst>,
        val: ValId,
        dst_info: ScalarInfo,
    ) -> Option<ValId> {
        let (lo, hi) = dst_info.int_range()?;
        let cbits = dst_info.ty.int_bits()?;
        if u32::from(dst_info.bit_width) >= cbits {
            return None;
        }
        let lo_c = self.emit_const(insts, encode_constant(dst_info.ty, lo));
        let hi_c = self.emit_const(insts, encode_constant(dst_info.ty, hi));
        let (lt_op, gt_op) = if dst_info.is_signed_int() {
            (CmpOp::SLt, CmpOp::SGt)
        } else {
            (CmpOp::ULt, CmpOp::UGt)
        };
        let below = self.emit_cmp(insts, lt_op, val, lo_c);
        let above = self.emit_cmp(insts, gt_op, val, hi_c);
        Some(self.emit_bit(insts, BitOp::Or, Ty::I8, below, above))
    }

    pub(crate) fn emit_branch_with_recovery<F>(
        &mut self,
        failed: ValId,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        build_ok: F,
    ) -> Result<(), LowerError>
    where
        F: FnOnce(
            &mut Self,
            &mut BlockCursor,
            &mut Vec<Block>,
        ) -> Result<(LoweredValue, Option<ValId>), LowerError>,
    {
        let (ok_bb, fail_bb, done_bb) =
            (self.alloc_block(), self.alloc_block(), self.alloc_block());
        let saved_vals = cursor.block_vals.clone();
        let next = |id, vals| BlockCursor {
            cur_bb_id: id,
            cur_bb_params: vec![],
            insts: Vec::new(),
            block_vals: vals,
        };
        let cur = std::mem::replace(cursor, next(ok_bb, saved_vals.clone()));
        completed.push(Block {
            id: cur.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur.cur_bb_params,
            insts: cur.insts,
            term: Term::Branch {
                cond: failed,
                then_bb: fail_bb,
                then_args: vec![],
                else_bb: ok_bb,
                else_args: vec![],
            },
        });
        let (ok_val, extra_fail) = build_ok(self, cursor, completed)?;
        if let Some(cond2) = extra_fail {
            let ok2_bb = self.alloc_block();
            let cur2 = std::mem::replace(cursor, next(ok2_bb, saved_vals.clone()));
            completed.push(Block {
                id: cur2.cur_bb_id,
                hint: BlockHint::Normal,
                params: cur2.cur_bb_params,
                insts: cur2.insts,
                term: Term::Branch {
                    cond: cond2,
                    then_bb: fail_bb,
                    then_args: vec![],
                    else_bb: ok2_bb,
                    else_args: vec![],
                },
            });
        }
        self.write_opt_dest(destination, ok_val, cursor, completed)?;
        let ok_done = std::mem::replace(cursor, next(fail_bb, saved_vals.clone()));
        completed.push(Block {
            id: ok_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: ok_done.cur_bb_params,
            insts: ok_done.insts,
            term: Term::Jump {
                target: done_bb,
                args: vec![],
            },
        });
        let fail_term =
            self.emit_recovery_fail_term(destination, conv, dst_repr, done_bb, cursor, completed)?;
        let fail_done = std::mem::replace(cursor, next(done_bb, saved_vals));
        completed.push(Block {
            id: fail_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: fail_done.cur_bb_params,
            insts: fail_done.insts,
            term: fail_term,
        });
        Ok(())
    }

    pub(crate) fn emit_recovery_fail_term(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        dst_repr: &ValueRepr,
        done_bb: BlockId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Term, LowerError> {
        if let Some(rec_bb) = conv.recovery_block {
            Ok(Term::Jump {
                target: self.resolve_block(rec_bb)?,
                args: vec![],
            })
        } else if let Some(rec_op) = &conv.recovery {
            let fb = self.lower_typed_operand(rec_op, cursor, completed, Some(dst_repr))?;
            self.write_opt_dest(destination, fb, cursor, completed)?;
            Ok(Term::Jump {
                target: done_bb,
                args: vec![],
            })
        } else {
            Ok(Term::Jump {
                target: done_bb,
                args: vec![],
            })
        }
    }

    /// Dispatch scalar-to-scalar `lower_convert` cases needing error channels or safe float->int.
    /// Returns `Ok(true)` when it handled the conversion and wrote `destination`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_lower_scalar_convert_checked(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        src: ValId,
        src_info: ScalarInfo,
        dst_info: ScalarInfo,
        resolved_target: TypeId,
        overflow_trap: ScalarOverflowTrap<'_>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        if !src_info.ty.is_float() && !dst_info.ty.is_float() {
            if conv.store.is_none() && self.is_conversion_error_channel() {
                let val = self.lower_explicit_int_convert_to_channel(
                    cursor,
                    completed,
                    src,
                    src_info,
                    dst_info,
                    resolved_target,
                )?;
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(val, dst_info),
                    cursor,
                    completed,
                )?;
                return Ok(true);
            }
            return Ok(false);
        }
        if src_info.ty.is_float()
            && !dst_info.ty.is_float()
            && !matches!(
                self.types.get(resolved_target),
                Type::RangedInt { policy, .. }
                    if *policy != radix_types::IntPolicy::Trapping || conv.store.is_some()
            )
            && matches!(
                dst_info.policy,
                ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned
            )
        {
            self.lower_safe_float_to_trapping_int(
                destination,
                conv,
                src,
                src_info,
                dst_info,
                resolved_target,
                overflow_trap,
                cursor,
                completed,
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Lower `float -> trapping int` with guaranteed safe range checking BEFORE
    /// emitting `FloatToSInt`/`FloatToUInt`, honoring `recovery_block`, `recovery`,
    /// `err_repr`, and `conv.store` exit-70 vs explicit exit-65 semantics.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_safe_float_to_trapping_int(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        src: ValId,
        src_info: ScalarInfo,
        dst_info: ScalarInfo,
        resolved_target: TypeId,
        overflow_trap: ScalarOverflowTrap<'_>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let names = self.param_names(&conv.params)?;
        let mode = rounding_from_params(&names)
            .map_err(|()| refuse("runtime-call-convert", &self.name))?;
        let f64_val = if src_info.ty == Ty::F32 {
            self.emit_convert(&mut cursor.insts, ConvertOp::FloatPromote, src, Ty::F64)
        } else {
            src
        };
        let rounded = self.emit_rounded_f64(&mut cursor.insts, f64_val, mode);
        let Some((oob, exact)) = self.emit_float_to_int_oob(&mut cursor.insts, rounded, dst_info)
        else {
            let raw = self.emit_in_range_rounded_f64_to_int(&mut cursor.insts, rounded, dst_info);
            let val = self.canonicalize(&mut cursor.insts, raw, dst_info);
            return self.write_opt_dest(
                destination,
                LoweredValue::Scalar(val, dst_info),
                cursor,
                completed,
            );
        };
        let ranged_bounds = match *self.types.get(resolved_target) {
            Type::RangedInt {
                policy: radix_types::IntPolicy::Trapping,
                lo,
                hi,
                ..
            } => Some((lo, hi)),
            _ => None,
        };
        let has_recovery = conv.recovery.is_some() || conv.recovery_block.is_some();
        if has_recovery {
            return self.emit_branch_with_recovery(
                oob,
                destination,
                conv,
                &ValueRepr::Scalar(dst_info),
                cursor,
                completed,
                |this, cur, _| {
                    let raw =
                        this.emit_in_range_rounded_f64_to_int(&mut cur.insts, rounded, dst_info);
                    let extra = if let Some((lo, hi)) = ranged_bounds {
                        Some(this.emit_ranged_int_oob(&mut cur.insts, raw, dst_info, lo, hi))
                    } else if !exact {
                        this.emit_int_range_oob(&mut cur.insts, raw, dst_info)
                    } else {
                        None
                    };
                    let val = this.canonicalize(&mut cur.insts, raw, dst_info);
                    Ok((LoweredValue::Scalar(val, dst_info), extra))
                },
            );
        }

        // No recovery: route through store trap (exit 70), error channel, or exit 65 status 7.
        if let ScalarOverflowTrap::Store(_) = overflow_trap {
            let suffix = if let Some(site) = conv.store.as_ref() {
                self.store_trap_suffix(site, resolved_target, dst_info, false)
            } else {
                String::new()
            };
            self.emit_float_store_trap_branch(cursor, completed, oob, src, src_info, &suffix);
        } else {
            self.emit_conversion_failure(
                oob,
                ConversionFailureSource::Fault {
                    variant: "OutOfRange",
                    from: LABEL_FLOAT,
                    to: LABEL_INT,
                    err_msg: None,
                },
                cursor,
                completed,
            )?;
        }
        let raw = self.emit_in_range_rounded_f64_to_int(&mut cursor.insts, rounded, dst_info);
        let secondary_oob = if let Some((lo, hi)) = ranged_bounds {
            Some(self.emit_ranged_int_oob(&mut cursor.insts, raw, dst_info, lo, hi))
        } else if !exact {
            self.emit_int_range_oob(&mut cursor.insts, raw, dst_info)
        } else {
            None
        };
        if let Some(int_oob) = secondary_oob {
            if let ScalarOverflowTrap::Store(_) = overflow_trap {
                self.emit_store_trap_branch(
                    cursor,
                    completed,
                    int_oob,
                    raw,
                    dst_info,
                    overflow_trap,
                );
            } else {
                self.emit_conversion_failure(
                    int_oob,
                    ConversionFailureSource::Fault {
                        variant: "OutOfRange",
                        from: LABEL_FLOAT,
                        to: LABEL_INT,
                        err_msg: None,
                    },
                    cursor,
                    completed,
                )?;
            }
        }
        let val = self.canonicalize(&mut cursor.insts, raw, dst_info);
        self.write_opt_dest(
            destination,
            LoweredValue::Scalar(val, dst_info),
            cursor,
            completed,
        )
    }

    /// Handle float<->int scalar conversions with `recovery` / `recovery_block`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_float_int_convert_with_recovery(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        src: ValId,
        src_info: ScalarInfo,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let target_ty = conv.target_ty.semantic_id();
        let resolved_target = peel_aliases(self.mir_ctx, target_ty).unwrap_or(target_ty);
        if src_info.ty.is_float() && !dst_info.ty.is_float() {
            if let Type::RangedInt { policy, lo, hi, .. } = *self.types.get(resolved_target)
                && policy != radix_types::IntPolicy::Trapping
            {
                let val = self.lower_float_to_ranged_int(
                    cursor,
                    completed,
                    src,
                    src_info,
                    dst_info,
                    policy,
                    lo,
                    hi,
                    resolved_target,
                    conv,
                    ScalarOverflowTrap::ConversionOutOfRange,
                )?;
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(val, dst_info),
                    cursor,
                    completed,
                )?;
                return Ok(true);
            }
            if matches!(
                dst_info.policy,
                ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned
            ) {
                self.lower_safe_float_to_trapping_int(
                    destination,
                    conv,
                    src,
                    src_info,
                    dst_info,
                    resolved_target,
                    ScalarOverflowTrap::ConversionOutOfRange,
                    cursor,
                    completed,
                )?;
                return Ok(true);
            }
            let val = self.emit_scalar_convert(&mut cursor.insts, src, src_info, dst_info, conv)?;
            self.write_opt_dest(
                destination,
                LoweredValue::Scalar(val, dst_info),
                cursor,
                completed,
            )?;
            return Ok(true);
        }
        if !src_info.ty.is_float() && dst_info.ty.is_float() {
            let val = self.emit_scalar_convert(&mut cursor.insts, src, src_info, dst_info, conv)?;
            let f64_val = if dst_info.ty == Ty::F32 {
                self.emit_convert(&mut cursor.insts, ConvertOp::FloatPromote, val, Ty::F64)
            } else {
                val
            };
            if let Some(failed) =
                self.float_policy_or_range_failure(&mut cursor.insts, f64_val, resolved_target)
            {
                self.emit_branch_with_recovery(
                    failed,
                    destination,
                    conv,
                    &ValueRepr::Scalar(dst_info),
                    cursor,
                    completed,
                    |this, cur, _| {
                        let clamped =
                            this.emit_float_policy_clamp(&mut cur.insts, f64_val, resolved_target);
                        let out = if dst_info.ty == Ty::F32 {
                            this.emit_convert(
                                &mut cur.insts,
                                ConvertOp::FloatDemote,
                                clamped,
                                Ty::F32,
                            )
                        } else {
                            clamped
                        };
                        Ok((LoweredValue::Scalar(out, dst_info), None))
                    },
                )?;
                return Ok(true);
            }
            self.write_opt_dest(
                destination,
                LoweredValue::Scalar(val, dst_info),
                cursor,
                completed,
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    // -----------------------------------------------------------------------
    // `via code` Unicode scalar codepoint conversion
    // -----------------------------------------------------------------------

    fn emit_char_code_and_oob(
        &mut self,
        text_ptr: ValId,
        dst_info: ScalarInfo,
        insts: &mut Vec<Inst>,
    ) -> (ValId, Option<ValId>) {
        let imp = self.imports.char_code();
        let code = self.call_rt_import_val(insts, imp, &[text_ptr], Ty::I64);
        let oob_opt = if dst_info.is_unsigned() || dst_info.is_raw_bits() {
            let zero = self.emit_const(insts, Constant::I64(0));
            let neg = self.emit_cmp(insts, CmpOp::SLt, code, zero);
            if dst_info.bit_width < 64
                && let Some((_, hi)) = dst_info.int_range()
            {
                let hi_c = self.emit_const(insts, encode_constant(Ty::I64, hi));
                let above = self.emit_cmp(insts, CmpOp::SGt, code, hi_c);
                Some(self.emit_bit(insts, BitOp::Or, Ty::I8, neg, above))
            } else {
                Some(neg)
            }
        } else if dst_info.bit_width < 64
            && let Some((lo, hi)) = dst_info.int_range()
        {
            let lo_c = self.emit_const(insts, encode_constant(Ty::I64, lo));
            let hi_c = self.emit_const(insts, encode_constant(Ty::I64, hi));
            let below = self.emit_cmp(insts, CmpOp::SLt, code, lo_c);
            let above = self.emit_cmp(insts, CmpOp::SGt, code, hi_c);
            Some(self.emit_bit(insts, BitOp::Or, Ty::I8, below, above))
        } else {
            None
        };
        (code, oob_opt)
    }

    /// Lower `text`/`ascii ↦ <int> via code` using `__faber_rt_v1_char_code`,
    /// rejecting empty or multi-scalar text before invoking `char_code`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_text_via_code_convert(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let text_ptr = self.lower_text_arg(arg, cursor, completed)?;
        let len_imp = self.imports.text_length();
        let len = self.call_rt_import_val(&mut cursor.insts, len_imp, &[text_ptr], Ty::I64);
        let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
        let bad_len = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, len, one);
        let has_recovery = conv.recovery.is_some() || conv.recovery_block.is_some();

        if has_recovery {
            self.emit_branch_with_recovery(
                bad_len,
                destination,
                conv,
                &ValueRepr::Scalar(dst_info),
                cursor,
                completed,
                |this, cur, _| {
                    let (code, oob) =
                        this.emit_char_code_and_oob(text_ptr, dst_info, &mut cur.insts);
                    let val = this.fit_extend(&mut cur.insts, code, i64_info(), dst_info.ty);
                    let val = this.canonicalize(&mut cur.insts, val, dst_info);
                    Ok((LoweredValue::Scalar(val, dst_info), oob))
                },
            )?;
            return Ok(true);
        }

        self.emit_conversion_failure(
            bad_len,
            ConversionFailureSource::Fault {
                variant: "Failed",
                from: LABEL_CHAR,
                to: LABEL_INT,
                err_msg: None,
            },
            cursor,
            completed,
        )?;
        let (code, oob_opt) = self.emit_char_code_and_oob(text_ptr, dst_info, &mut cursor.insts);
        if let Some(oob) = oob_opt {
            self.emit_conversion_failure(
                oob,
                ConversionFailureSource::Fault {
                    variant: "OutOfRange",
                    from: LABEL_CHAR,
                    to: LABEL_INT,
                    err_msg: None,
                },
                cursor,
                completed,
            )?;
        }

        let val = self.fit_extend(&mut cursor.insts, code, i64_info(), dst_info.ty);
        let val = self.canonicalize(&mut cursor.insts, val, dst_info);
        self.write_opt_dest(
            destination,
            LoweredValue::Scalar(val, dst_info),
            cursor,
            completed,
        )?;
        Ok(true)
    }

    /// Lower all `MirIntrinsic::Channel(op)` operations over `faber-rt-v1`.
    pub(crate) fn lower_channel_op_impl(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirSermoOp,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        use radix_runtime_contract::trap::text as trap_text;

        match op {
            MirSermoOp::ReleaseStorage => self.lower_channel_op(op, args, cursor, completed),
            MirSermoOp::DrainCursor => {
                let [cursor_op] = args else {
                    return Err(refuse("runtime-call-channel", &self.name));
                };
                let LoweredValue::RuntimeArray { handle } =
                    self.lower_typed_operand(cursor_op, cursor, completed, None)?
                else {
                    return Err(refuse("runtime-call-channel", &self.name));
                };
                let start = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let end = self.emit_const(&mut cursor.insts, Constant::I64(i64::MAX));
                let mode = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(crate::layout::RT_ARRAY_RANGE_SLICE as i32),
                );
                let imp = self.imports.array_range();
                let copied = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[handle, mode, start, end],
                    Ty::Ptr,
                );
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray { handle: copied },
                    cursor,
                    completed,
                )
            }
            MirSermoOp::SendView => {
                let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
                self.write_opt_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: channel_ptr,
                        kind: HandleKind::Channel,
                    },
                    cursor,
                    completed,
                )
            }
            MirSermoOp::ReceiveView => {
                let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
                let id =
                    self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, channel_ptr, Ty::I64);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let neg = self.emit_tagged(
                    &mut cursor.insts,
                    Ty::I64,
                    Op::IntBin {
                        op: IntBinOp::Sub,
                        lhs: zero,
                        rhs: id,
                    },
                );
                let view_ptr =
                    self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, neg, Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: view_ptr,
                        kind: HandleKind::Channel,
                    },
                    cursor,
                    completed,
                )
            }
            MirSermoOp::Cursor { .. } => {
                let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
                // Preserve the directional channel handle as the cursor carrier (CLIF parity).
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray {
                        handle: channel_ptr,
                    },
                    cursor,
                    completed,
                )
            }
            MirSermoOp::Send => {
                let [recv_op, item_op] = args else {
                    return Err(refuse("runtime-call-channel", &self.name));
                };
                let LoweredValue::Handle {
                    ptr: channel_ptr,
                    kind: HandleKind::Channel,
                } = self.lower_typed_operand(recv_op, cursor, completed, None)?
                else {
                    return Err(refuse("runtime-call-channel", &self.name));
                };
                let item = self.lower_typed_operand(item_op, cursor, completed, None)?;
                let boxed = match item {
                    LoweredValue::Void => self.emit_const(&mut cursor.insts, Constant::NullPtr),
                    other => self.box_to_value(other, &mut cursor.insts)?,
                };
                let imp = self.imports.channel_send();
                let sent =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr, boxed], Ty::I8);
                let open = self.emit_const(&mut cursor.insts, Constant::I8(1));
                let closed = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, sent, open);
                self.emit_message_trap_branch(
                    cursor,
                    completed,
                    closed,
                    trap_text::SERMO_SEND_HALF_CLOSED,
                    TRAP_KIND_PROGRAM_LOGIC,
                    TrapKind::ProgramLogic,
                );
                self.write_opt_dest(destination, LoweredValue::Void, cursor, completed)
            }
            MirSermoOp::Flush => {
                let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
                let imp = self.imports.channel_flush();
                let flushed =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::I8);
                let open = self.emit_const(&mut cursor.insts, Constant::I8(1));
                let closed = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, flushed, open);
                self.emit_message_trap_branch(
                    cursor,
                    completed,
                    closed,
                    trap_text::SERMO_FLUSH_AFTER_CLOSED_SEND_HALF,
                    TRAP_KIND_PROGRAM_LOGIC,
                    TrapKind::ProgramLogic,
                );
                self.write_opt_dest(destination, LoweredValue::Void, cursor, completed)
            }
            MirSermoOp::Finish => {
                let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
                let imp = self.imports.channel_finish();
                let terminal =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::I32);
                let Some(dst_place) = destination else {
                    return Ok(());
                };
                let Some(dst_ty) = self.operand_type_id(&MirOperand::Place(dst_place.clone()))
                else {
                    return Err(refuse("runtime-call-channel", &self.name));
                };
                let dst_repr = crate::layout::classify_repr_with_channels(
                    self.mir_ctx,
                    radix_mir::MirType::semantic(dst_ty),
                    &self.name,
                    self.channel_handles,
                )?;
                let ValueRepr::Physical(layout) = dst_repr else {
                    return Err(refuse("runtime-call-channel", &self.name));
                };
                let AggregateLayoutKind::Enum { variants, .. } = &layout.kind else {
                    return Err(refuse("runtime-call-channel", &self.name));
                };
                if variants.len() < 7 {
                    return Err(refuse("runtime-call-channel", &self.name));
                }
                let done_tag = self.emit_const(&mut cursor.insts, Constant::I32(variants[4].tag));
                let err_tag = self.emit_const(&mut cursor.insts, Constant::I32(variants[5].tag));
                let cancel_tag = self.emit_const(&mut cursor.insts, Constant::I32(variants[6].tag));
                let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let one = self.emit_const(&mut cursor.insts, Constant::I32(1));
                let is_done = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, terminal, zero);
                let is_err = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, terminal, one);
                let err_or_cancel =
                    self.emit_select(&mut cursor.insts, Ty::I32, is_err, err_tag, cancel_tag);
                let tag_val =
                    self.emit_select(&mut cursor.insts, Ty::I32, is_done, done_tag, err_or_cancel);
                let slot = self.alloc_layout_slot(layout.size, layout.align);
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                self.store_through(&mut cursor.insts, addr, tag_val);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Physical {
                        addr,
                        layout,
                        base_place: None,
                    },
                    cursor,
                    completed,
                )
            }
            MirSermoOp::Close => {
                let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
                let imp = self.imports.channel_close();
                let closed =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::I8);
                let info = crate::collections::bool_info();
                let val = self.canonicalize(&mut cursor.insts, closed, info);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(val, info),
                    cursor,
                    completed,
                )
            }
            MirSermoOp::CloseFailed => {
                let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
                let imp = self.imports.channel_close_failed();
                let failed =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::I8);
                let info = crate::collections::bool_info();
                let val = self.canonicalize(&mut cursor.insts, failed, info);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(val, info),
                    cursor,
                    completed,
                )
            }
            MirSermoOp::CloseError => {
                let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
                let imp = self.imports.channel_close_error();
                let ptr = self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Text,
                    },
                    cursor,
                    completed,
                )
            }
            MirSermoOp::Receive { .. } => {
                self.lower_channel_receive(destination, args, cursor, completed)
            }
            _ => Err(refuse("runtime-call-channel", &self.name)),
        }
    }

    fn lower_channel_receive(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
        let Some(dst_place) = destination else {
            let recv_imp = self.imports.channel_receive();
            self.call_rt_import_val(&mut cursor.insts, recv_imp, &[channel_ptr], Ty::Ptr);
            return Ok(());
        };
        let Some(dst_ty) = self.operand_type_id(&MirOperand::Place(dst_place.clone())) else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        let dst_repr = crate::layout::classify_repr_with_channels(
            self.mir_ctx,
            radix_mir::MirType::semantic(dst_ty),
            &self.name,
            self.channel_handles,
        )?;
        let ValueRepr::Physical(opt_layout) = dst_repr else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        let AggregateLayoutKind::Option {
            payload_ty,
            payload_offset,
            payload,
        } = &opt_layout.kind
        else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        let (frame_layout, boxed_frame) = match payload.as_ref() {
            ValueRepr::Physical(l) => (l.clone(), false),
            ValueRepr::Handle(HandleKind::BoxedStruct(def)) => (
                crate::deep_copy::unbox_nominal_for_ty(
                    self.mir_ctx,
                    HandleKind::BoxedStruct(*def),
                    Some(*payload_ty),
                    &self.name,
                    self.channel_handles,
                )?,
                true,
            ),
            _ => return Err(refuse("runtime-call-channel", &self.name)),
        };
        let AggregateLayoutKind::Struct { fields, .. } = &frame_layout.kind else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        let Some(interner) = self.interner else {
            return Err(refuse("runtime-call-channel", &self.name));
        };

        let recv_imp = self.imports.channel_receive();
        let received =
            self.call_rt_import_val(&mut cursor.insts, recv_imp, &[channel_ptr], Ty::Ptr);
        let null_ptr = self.emit_const(&mut cursor.insts, Constant::NullPtr);
        let has_frame = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, received, null_ptr);

        let opt_slot = self.alloc_layout_slot(opt_layout.size, opt_layout.align);
        let opt_addr = self.emit_stack_addr(&mut cursor.insts, opt_slot);
        let present_bb = self.alloc_block();
        let absent_bb = self.alloc_block();
        let join_bb = self.alloc_block();
        let old_id = cursor.cur_bb_id;
        let old_params = std::mem::take(&mut cursor.cur_bb_params);
        let old_insts = std::mem::take(&mut cursor.insts);
        let old_vals = std::mem::take(&mut cursor.block_vals);
        completed.push(Block {
            id: old_id,
            hint: BlockHint::Normal,
            params: old_params,
            insts: old_insts,
            term: Term::Branch {
                cond: has_frame,
                then_bb: present_bb,
                then_args: vec![],
                else_bb: absent_bb,
                else_args: vec![],
            },
        });

        let mut absent_insts = Vec::new();
        let zero_tag = self.emit_const(&mut absent_insts, Constant::I8(0));
        self.store_through(&mut absent_insts, opt_addr, zero_tag);
        completed.push(Block {
            id: absent_bb,
            hint: BlockHint::Normal,
            params: vec![],
            insts: absent_insts,
            term: Term::Jump {
                target: join_bb,
                args: vec![],
            },
        });

        let mut present_cursor = BlockCursor {
            cur_bb_id: present_bb,
            cur_bb_params: Vec::new(),
            insts: Vec::new(),
            block_vals: old_vals.clone(),
        };
        let one_tag = self.emit_const(&mut present_cursor.insts, Constant::I8(1));
        self.store_through(&mut present_cursor.insts, opt_addr, one_tag);
        let pay_slot = self.emit_ptr_offset(&mut present_cursor.insts, opt_addr, *payload_offset);
        let frame_addr = if boxed_frame {
            let sz = self.emit_const(
                &mut present_cursor.insts,
                Constant::I64(frame_layout.size.into()),
            );
            let al = self.emit_const(
                &mut present_cursor.insts,
                Constant::I64(frame_layout.align.max(1).into()),
            );
            let alloc = self.imports.arena_alloc();
            let p = self.call_rt_import_val(&mut present_cursor.insts, alloc, &[sz, al], Ty::Ptr);
            self.store_through(&mut present_cursor.insts, pay_slot, p);
            p
        } else {
            pay_slot
        };
        for field in fields {
            let field_name = interner.resolve(field.name).to_owned();
            let field_addr =
                self.emit_ptr_offset(&mut present_cursor.insts, frame_addr, field.offset);
            match field_name.as_str() {
                "data" => {
                    let val = self.extract_received_present(
                        received,
                        &field.repr,
                        &mut present_cursor,
                        completed,
                    )?;
                    self.store_received_field(field_addr, val, &mut present_cursor.insts);
                }
                "call" => {
                    let imp = self.imports.channel_route();
                    let route_ptr = self.call_rt_import_val(
                        &mut present_cursor.insts,
                        imp,
                        &[channel_ptr],
                        Ty::Ptr,
                    );
                    self.store_through(&mut present_cursor.insts, field_addr, route_ptr);
                }
                "parent_id" => {
                    let imp = self.imports.channel_id();
                    let id_ptr = self.call_rt_import_val(
                        &mut present_cursor.insts,
                        imp,
                        &[channel_ptr],
                        Ty::Ptr,
                    );
                    self.store_through(&mut present_cursor.insts, field_addr, id_ptr);
                }
                "status" => {
                    if let ValueRepr::Physical(status_layout) = &field.repr
                        && let AggregateLayoutKind::Enum { variants, .. } = &status_layout.kind
                        && let Some(item_var) = variants.get(1)
                    {
                        self.store_i32_tag(&mut present_cursor.insts, field_addr, item_var.tag);
                    } else {
                        return Err(refuse("runtime-call-channel", &self.name));
                    }
                }
                _ => {
                    if let ValueRepr::Physical(l) = &field.repr
                        && matches!(l.kind, AggregateLayoutKind::Option { .. })
                    {
                        let zero = self.emit_const(&mut present_cursor.insts, Constant::I8(0));
                        self.store_through(&mut present_cursor.insts, field_addr, zero);
                    } else {
                        return Err(refuse("runtime-call-channel", &self.name));
                    }
                }
            }
        }
        completed.push(Block {
            id: present_cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: present_cursor.cur_bb_params,
            insts: present_cursor.insts,
            term: Term::Jump {
                target: join_bb,
                args: vec![],
            },
        });

        cursor.cur_bb_id = join_bb;
        cursor.cur_bb_params = Vec::new();
        cursor.insts = Vec::new();
        cursor.block_vals = old_vals;
        self.write_opt_dest(
            destination,
            LoweredValue::Physical {
                addr: opt_addr,
                layout: opt_layout,
                base_place: None,
            },
            cursor,
            completed,
        )
    }

    fn store_received_field(&mut self, addr: ValId, val: LoweredValue, insts: &mut Vec<Inst>) {
        match val {
            LoweredValue::Void | LoweredValue::Nil => {}
            LoweredValue::Scalar(v, _) => self.store_through(insts, addr, v),
            LoweredValue::Handle { ptr, .. } => self.store_through(insts, addr, ptr),
            LoweredValue::RuntimeArray { handle } => self.store_through(insts, addr, handle),
            LoweredValue::Physical {
                addr: src, layout, ..
            } => self.emit_mem_copy(insts, addr, src, layout.size),
        }
    }

    fn extract_received_present(
        &mut self,
        present_ptr: ValId,
        target_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        match target_repr {
            ValueRepr::Void => Ok(LoweredValue::Void),
            ValueRepr::Nil => Ok(LoweredValue::Nil),
            ValueRepr::Handle(HandleKind::Value) => Ok(LoweredValue::Handle {
                ptr: present_ptr,
                kind: HandleKind::Value,
            }),
            ValueRepr::Handle(HandleKind::Text) => {
                let empty_id = self.data.intern_text("");
                let empty = self.emit_data_addr(&mut cursor.insts, empty_id);
                let imp = self.imports.value_get_text_or();
                let ptr =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[present_ptr, empty], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Text,
                })
            }
            ValueRepr::Handle(HandleKind::Ascii) => {
                let empty_id = self.data.intern_ascii("");
                let empty = self.emit_data_addr(&mut cursor.insts, empty_id);
                let imp = self.imports.value_get_ascii_or();
                let ptr =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[present_ptr, empty], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Ascii,
                })
            }
            ValueRepr::Handle(HandleKind::Bytes) => {
                let empty_id = self.data.intern_bytes(&[]);
                let empty = self.emit_data_addr(&mut cursor.insts, empty_id);
                let imp = self.imports.value_get_octeti_or();
                let ptr =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[present_ptr, empty], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Bytes,
                })
            }
            ValueRepr::Handle(HandleKind::Map) => {
                let k = self.emit_const(&mut cursor.insts, Constant::I32(VALUE_KIND_TEXT as i32));
                let v = self.emit_const(&mut cursor.insts, Constant::I32(VALUE_KIND_VALOR as i32));
                let m = self.imports.map_new();
                let fb = self.call_rt_import_val(&mut cursor.insts, m, &[k, v], Ty::Ptr);
                let imp = self.imports.value_get_map_or();
                let ptr =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[present_ptr, fb], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Map,
                })
            }
            ValueRepr::RuntimeArray(info) => {
                let fb = self.emit_array_new(&mut cursor.insts, info.value_kind);
                let imp = self.imports.value_get_array_or();
                let handle =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[present_ptr, fb], Ty::Ptr);
                Ok(LoweredValue::RuntimeArray { handle })
            }
            ValueRepr::Scalar(info) => match info.policy {
                ScalarPolicy::Bool => {
                    let fb = self.emit_const(&mut cursor.insts, Constant::I8(0));
                    let imp = self.imports.value_get_i1_or();
                    let v =
                        self.call_rt_import_val(&mut cursor.insts, imp, &[present_ptr, fb], Ty::I8);
                    Ok(LoweredValue::Scalar(
                        self.canonicalize(&mut cursor.insts, v, *info),
                        *info,
                    ))
                }
                ScalarPolicy::Float => {
                    let fb = self.emit_const(&mut cursor.insts, Constant::F64(0.0));
                    let imp = self.imports.value_get_f64_or();
                    let v64 = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[present_ptr, fb],
                        Ty::F64,
                    );
                    let f64_info = ScalarInfo {
                        ty: Ty::F64,
                        policy: ScalarPolicy::Float,
                        bit_width: 64,
                    };
                    let v = self.finish_scalar_to_dst(cursor, completed, v64, f64_info, *info);
                    Ok(LoweredValue::Scalar(v, *info))
                }
                _ => {
                    let fb = self.emit_const(&mut cursor.insts, Constant::I64(0));
                    let imp = self.imports.value_get_i64_or();
                    let v64 = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[present_ptr, fb],
                        Ty::I64,
                    );
                    let v = if info.ty == Ty::I64 {
                        v64
                    } else if info.ty == Ty::I128 {
                        self.fit_extend(&mut cursor.insts, v64, i64_info(), Ty::I128)
                    } else {
                        self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, v64, info.ty)
                    };
                    Ok(LoweredValue::Scalar(
                        self.canonicalize(&mut cursor.insts, v, *info),
                        *info,
                    ))
                }
            },
            ValueRepr::Physical(opt_layout)
                if matches!(opt_layout.kind, AggregateLayoutKind::Option { .. }) =>
            {
                let AggregateLayoutKind::Option {
                    payload_offset,
                    payload,
                    ..
                } = &opt_layout.kind
                else {
                    unreachable!();
                };
                let class =
                    self.emit_const(&mut cursor.insts, Constant::I32(VALOR_CLASS_NIHIL as i32));
                let zero_origin = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let is_imp = self.imports.value_is();
                let is_nil = self.call_rt_import_val(
                    &mut cursor.insts,
                    is_imp,
                    &[present_ptr, class, zero_origin],
                    Ty::I8,
                );
                let slot = self.alloc_layout_slot(opt_layout.size, opt_layout.align);
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                let zero_i8 = self.emit_const(&mut cursor.insts, Constant::I8(0));
                let nil_cond = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, is_nil, zero_i8);
                let nil_bb = self.alloc_block();
                let some_bb = self.alloc_block();
                let join_bb = self.alloc_block();
                let old_id = cursor.cur_bb_id;
                let old_params = std::mem::take(&mut cursor.cur_bb_params);
                let old_insts = std::mem::take(&mut cursor.insts);
                let old_vals = std::mem::take(&mut cursor.block_vals);
                completed.push(Block {
                    id: old_id,
                    hint: BlockHint::Normal,
                    params: old_params,
                    insts: old_insts,
                    term: Term::Branch {
                        cond: nil_cond,
                        then_bb: nil_bb,
                        then_args: vec![],
                        else_bb: some_bb,
                        else_args: vec![],
                    },
                });
                let mut nil_insts = Vec::new();
                let tag0 = self.emit_const(&mut nil_insts, Constant::I8(0));
                self.store_through(&mut nil_insts, addr, tag0);
                completed.push(Block {
                    id: nil_bb,
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: nil_insts,
                    term: Term::Jump {
                        target: join_bb,
                        args: vec![],
                    },
                });
                let mut some_cursor = BlockCursor {
                    cur_bb_id: some_bb,
                    cur_bb_params: Vec::new(),
                    insts: Vec::new(),
                    block_vals: old_vals.clone(),
                };
                let tag1 = self.emit_const(&mut some_cursor.insts, Constant::I8(1));
                self.store_through(&mut some_cursor.insts, addr, tag1);
                let inner_val = self.extract_received_present(
                    present_ptr,
                    payload,
                    &mut some_cursor,
                    completed,
                )?;
                let pay_addr = self.emit_ptr_offset(&mut some_cursor.insts, addr, *payload_offset);
                self.store_received_field(pay_addr, inner_val, &mut some_cursor.insts);
                completed.push(Block {
                    id: some_cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: some_cursor.cur_bb_params,
                    insts: some_cursor.insts,
                    term: Term::Jump {
                        target: join_bb,
                        args: vec![],
                    },
                });
                cursor.cur_bb_id = join_bb;
                cursor.cur_bb_params = Vec::new();
                cursor.insts = Vec::new();
                cursor.block_vals = old_vals;
                Ok(LoweredValue::Physical {
                    addr,
                    layout: opt_layout.clone(),
                    base_place: None,
                })
            }
            _ => Err(refuse("runtime-call-channel", &self.name)),
        }
    }
}

#[cfg(test)]
#[path = "conversion_errors_test.rs"]
mod tests;
