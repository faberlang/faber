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
use radix_abi::{SYMBOL_CHAR_CODE, TRAP_KIND_CONVERSION};
use radix_lir::{
    BitOp, Block, BlockHint, BlockId, CmpOp, Constant, ConvertOp, ImportId, Inst, MemFlags, Op,
    RoundingMode, Term, TrapKind, Ty, ValId,
};
use radix_mir_core::{MirConversion, MirOperand, MirPlace};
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

struct FloatIntBounds {
    lo_cmp: CmpOp,
    lo_val: f64,
    hi_cmp: CmpOp,
    hi_val: f64,
    exact: bool,
}

fn lower_bound_for_int(lo: i128, mode: RoundingMode) -> (CmpOp, f64) {
    #[allow(clippy::cast_precision_loss)]
    let lo_f = lo as f64;
    match mode {
        RoundingMode::Trunc | RoundingMode::Ceil => (CmpOp::FGt, lo_f - 1.0),
        RoundingMode::Floor => (CmpOp::FGe, lo_f),
        RoundingMode::HalfEven => {
            if lo % 2 == 0 {
                (CmpOp::FGe, lo_f - 0.5)
            } else {
                (CmpOp::FGt, lo_f - 0.5)
            }
        }
    }
}

fn upper_bound_for_int(hi: i128, mode: RoundingMode) -> (CmpOp, f64) {
    #[allow(clippy::cast_precision_loss)]
    let hi_f = hi as f64;
    match mode {
        RoundingMode::Trunc | RoundingMode::Floor => (CmpOp::FLt, hi_f + 1.0),
        RoundingMode::Ceil => (CmpOp::FLe, hi_f),
        RoundingMode::HalfEven => {
            if hi % 2 == 0 {
                (CmpOp::FLe, hi_f + 0.5)
            } else {
                (CmpOp::FLt, hi_f + 0.5)
            }
        }
    }
}

fn float_bounds_for_int(dst_info: ScalarInfo, mode: RoundingMode) -> Option<FloatIntBounds> {
    // Returns exact unrounded `f64` acceptance bounds for `round(mode, x) ∈ [lo, hi]`.
    // Handle widths > 52 (especially `u128`, where `int_range()` returns `None`)
    // before calling `int_range()`.
    if dst_info.bit_width <= 52 {
        let (lo, hi) = dst_info.int_range()?;
        let (lo_cmp, lo_val) = lower_bound_for_int(lo, mode);
        let (hi_cmp, hi_val) = upper_bound_for_int(hi, mode);
        return Some(FloatIntBounds {
            lo_cmp,
            lo_val,
            hi_cmp,
            hi_val,
            exact: true,
        });
    }
    // For widths > 52: unsigned targets still have exact `lo = 0`, while signed
    // `i64`/`i128` minimums and all upper limits have `ulp >= 1024 >> 1`, so every
    // `f64` near them is already an exact integer across all four rounding modes.
    let (unsigned_lo_cmp, unsigned_lo_val) = lower_bound_for_int(0, mode);
    let (lo_cmp, lo_val, hi_val, exact) = match (dst_info.is_signed_int(), dst_info.bit_width) {
        (true, 64) => (CmpOp::FGe, F64_MIN_I64, F64_MAX_I64_EXCL, true),
        (false, 64) => (unsigned_lo_cmp, unsigned_lo_val, F64_MAX_U64_EXCL, true),
        (true, 128) => (CmpOp::FGe, F64_MIN_I128, F64_MAX_I128_EXCL, true),
        (false, 128) => (unsigned_lo_cmp, unsigned_lo_val, F64_MAX_U128_EXCL, true),
        (true, w) if w < 64 => (CmpOp::FGe, F64_MIN_I64, F64_MAX_I64_EXCL, false),
        (false, w) if w < 64 => (unsigned_lo_cmp, unsigned_lo_val, F64_MAX_U64_EXCL, false),
        (true, w) if w < 128 => (CmpOp::FGe, F64_MIN_I128, F64_MAX_I128_EXCL, false),
        (false, w) if w < 128 => (unsigned_lo_cmp, unsigned_lo_val, F64_MAX_U128_EXCL, false),
        _ => return None,
    };
    Some(FloatIntBounds {
        lo_cmp,
        lo_val,
        hi_cmp: CmpOp::FLt,
        hi_val,
        exact,
    })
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
            base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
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

    /// Returns an `i8` flag (`1` when `f64_val` is NaN, ±Inf, or rounds under `mode`
    /// outside `dst_info`'s carrier range), plus whether the bound is exact for `dst_info`.
    fn emit_float_to_int_oob(
        &mut self,
        insts: &mut Vec<Inst>,
        f64_val: ValId,
        mode: RoundingMode,
        dst_info: ScalarInfo,
    ) -> Option<(ValId, bool)> {
        let bounds = float_bounds_for_int(dst_info, mode)?;
        let lo_c = self.emit_const(insts, Constant::F64(bounds.lo_val));
        let hi_c = self.emit_const(insts, Constant::F64(bounds.hi_val));
        let lo_ok = self.emit_cmp(insts, bounds.lo_cmp, f64_val, lo_c);
        let hi_ok = self.emit_cmp(insts, bounds.hi_cmp, f64_val, hi_c);
        let fits = self.emit_bit(insts, BitOp::And, Ty::I8, lo_ok, hi_ok);
        let one = self.emit_const(insts, Constant::I8(1));
        Some((
            self.emit_bit(insts, BitOp::Xor, Ty::I8, fits, one),
            bounds.exact,
        ))
    }

    /// Convert an in-range `f64` to the destination integer's raw carrier using `mode`
    /// without canonicalizing, so non-carrier-width bounds checks observe the true value.
    fn emit_in_range_f64_to_int(
        &mut self,
        insts: &mut Vec<Inst>,
        f64_val: ValId,
        mode: RoundingMode,
        dst_info: ScalarInfo,
    ) -> ValId {
        let op = if dst_info.is_signed_int() {
            ConvertOp::FloatToSInt(mode)
        } else {
            ConvertOp::FloatToUInt(mode)
        };
        let carrier = if dst_info.ty.int_bits().unwrap_or(32) < 32 {
            Ty::I32
        } else {
            dst_info.ty
        };
        let wide = self.emit_convert(insts, op, f64_val, carrier);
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
        let Some((oob, exact)) =
            self.emit_float_to_int_oob(&mut cursor.insts, f64_val, mode, dst_info)
        else {
            let raw = self.emit_in_range_f64_to_int(&mut cursor.insts, f64_val, mode, dst_info);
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
                        this.emit_in_range_f64_to_int(&mut cur.insts, f64_val, mode, dst_info);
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
        let raw = self.emit_in_range_f64_to_int(&mut cursor.insts, f64_val, mode, dst_info);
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
}

#[cfg(test)]
#[path = "conversion_errors_test.rs"]
mod tests;
