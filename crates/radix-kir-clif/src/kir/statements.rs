//! Statements: bindings, control flow, stores and faults.

use super::lane::{Cell, Lane, Local};
use super::values::{Val, is_u64};
use super::{impossible, internal, not_yet};
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AtomicRmwOp, BlockArg, InstBuilder, MemFlagsData, types};
use radix_kir::Size;
use radix_kir::ir::{
    AtomicOp, Block as KirBlock, CompareOp, Expr, FaultRecord, Place, Stmt, VarId,
};
use radix_kir::printer::PrintError;
use radix_kir::types::{AccessWidth, ScalarType, Type};
use radix_kir::{
    FAULT_FATAL_ARITHMETIC, FAULT_FATAL_BOUNDS, FAULT_FATAL_CROSS_ENTROPY_ZERO_WEIGHT,
    FAULT_FATAL_GATHER_BOUNDS, FAULT_FATAL_GATHER_SIGNED_BOUNDS,
};

impl Lane<'_, '_> {
    pub fn block(&mut self, block: &KirBlock) -> Result<(), PrintError> {
        let mut iter = block.iter().peekable();
        while let Some(stmt) = iter.next() {
            if self.program.tier == radix_kir::KernelTier::Default
                && let Some(next) = iter.peek()
                && let Some((first, second, input, sine_first)) =
                    radix_kir::ir::adjacent_sincos(stmt, next)
            {
                let x = self.expr(&Expr::Var(input))?;
                if matches!(x.scalar_type(), Some(ScalarType::F32 | ScalarType::F64)) {
                    let (sin, cos) = self.sincos(&x)?;
                    let (a, b) = if sine_first { (sin, cos) } else { (cos, sin) };
                    let a = self.own(a);
                    let b = self.own(b);
                    self.locals.insert(first, Local::Value(a));
                    self.locals.insert(second, Local::Value(b));
                    iter.next();
                    continue;
                }
            }
            self.stmt(stmt)?;
        }
        Ok(())
    }

    fn stmt(&mut self, stmt: &Stmt) -> Result<(), PrintError> {
        match stmt {
            Stmt::Let { var, value } => {
                let value = self.expr(value)?;
                let value = self.own(value);
                self.locals.insert(*var, Local::Value(value));
            }
            Stmt::Var { var, ty } => {
                let vars = self.declare_vars(ty)?;
                if matches!(ty, Type::Record(_) | Type::Decimal128) {
                    // One slot for the local's whole life; assignments copy in.
                    let slot = self.new_slot(ty);
                    self.b.def_var(vars[0], slot);
                }
                self.locals.insert(
                    *var,
                    Local::Var {
                        ty: ty.clone(),
                        vars,
                    },
                );
            }
            Stmt::Assign { var, value } => {
                let value = self.expr(value)?;
                let Some(Local::Var { ty, vars }) = self.locals.get(var) else {
                    return Err(internal(format!(
                        "an assignment to v{}, which is not a mutable local",
                        var.0
                    )));
                };
                let (ty, vars) = (ty.clone(), vars.clone());
                if self.var_words.get(var) == Some(&super::words::Word::Mixed) {
                    return Err(not_yet(
                        "a mutable local joining an unsigned word with a signed word",
                    ));
                }
                if value.is_aggregate() {
                    let slot = self.b.use_var(vars[0]);
                    self.copy_bytes(slot, value.one(), ty.size_bytes());
                } else {
                    let value = self.coerce(value, &ty)?;
                    for (variable, part) in vars.iter().zip(&value.parts) {
                        self.b.def_var(*variable, *part);
                    }
                }
            }
            Stmt::Store {
                target,
                value,
                width,
                policy,
                align: _,
            } => self.store_place(target, value, *width, *policy)?,
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                let cond = self.expr(cond)?;
                let then_label = self.b.create_block();
                let else_label = self.b.create_block();
                let end = self.b.create_block();
                self.b
                    .ins()
                    .brif(cond.one(), then_label, &[], else_label, &[]);
                self.b.switch_to_block(then_label);
                self.block(then_block)?;
                self.b.ins().jump(end, &[]);
                self.b.switch_to_block(else_label);
                self.block(else_block)?;
                self.b.ins().jump(end, &[]);
                self.b.switch_to_block(end);
            }
            Stmt::For {
                var,
                from,
                to,
                step,
                body,
                ..
            } => self.for_loop(*var, from, to, step, body)?,
            Stmt::Loop { body } => {
                let head = self.b.create_block();
                let exit = self.b.create_block();
                self.b.ins().jump(head, &[]);
                self.b.switch_to_block(head);
                self.breaks.push(exit);
                self.block(body)?;
                self.breaks.pop();
                self.b.ins().jump(head, &[]);
                self.b.switch_to_block(exit);
            }
            Stmt::Break => {
                let Some(exit) = self.breaks.last().copied() else {
                    return Err(internal("a break outside a loop"));
                };
                self.b.ins().jump(exit, &[]);
                self.after_exit();
            }
            Stmt::Return => {
                self.b.ins().jump(self.advance, &[]);
                self.after_exit();
            }
            Stmt::Fault(record) => self.fault(record)?,
            Stmt::Barrier => return Err(not_yet("barriers")),
            Stmt::Atomic {
                op,
                target,
                value,
                expected,
                result,
                ..
            } => self.atomic(*op, target, value, expected.as_ref(), *result)?,
            Stmt::Fence { .. } => {
                self.b.ins().fence();
            }
            Stmt::Fold(fold) => self.fold(fold)?,
            Stmt::Scan(_) => return Err(not_yet("scans")),
            Stmt::FragFill { .. }
            | Stmt::FragLoad { .. }
            | Stmt::FragStore { .. }
            | Stmt::TileMma { .. } => return Err(not_yet("matrix fragments")),
            Stmt::Matmul2d { .. } => return Err(not_yet("matmul2d")),
        }
        Ok(())
    }

    /// `For`: a counted loop over `from..to` in steps of `step`. The counter
    /// travels in `from`'s carrier; whatever leaves that carrier is decided
    /// exactly, the way the oracle's saturating index does.
    fn for_loop(
        &mut self,
        var: VarId,
        from: &Expr,
        to: &Expr,
        step: &Size,
        body: &KirBlock,
    ) -> Result<(), PrintError> {
        let from = self.expr(from)?;
        let to = self.expr(to)?;
        let step = self.size(step)?;
        let zero = self.b.ins().iconst(types::I64, 0);
        let stalled = self.b.ins().icmp(IntCC::Equal, step, zero);
        self.fatal_if(stalled, self.fatal_arith);
        let Some(counter_ty) = from.scalar_type() else {
            return Err(internal("a loop whose bounds are not scalars"));
        };
        let head = self.b.create_block();
        let enter = self.b.create_block();
        let exit = self.b.create_block();
        self.b.append_block_param(head, types::I64);
        self.b.ins().jump(head, &[BlockArg::Value(from.one())]);
        self.b.switch_to_block(head);
        let counter = self.b.block_params(head)[0];
        // Bounds of one signedness compare in the carrier; a `u64` bound
        // beside a signed one widens both, as a mixed comparison does.
        let (counter_unsigned, to_unsigned) = (
            is_u64(counter_ty) || self.word(from.one()) == super::words::Word::Unsigned,
            to.scalar_type().is_some_and(is_u64)
                || self.word(to.one()) == super::words::Word::Unsigned,
        );
        let more = if counter_unsigned == to_unsigned {
            let order = if counter_unsigned {
                IntCC::UnsignedLessThan
            } else {
                IntCC::SignedLessThan
            };
            self.b.ins().icmp(order, counter, to.one())
        } else {
            self.mixed_compare(CompareOp::Lt, counter, counter_unsigned, to.one())
        };
        self.b.ins().brif(more, enter, &[], exit, &[]);
        self.b.switch_to_block(enter);
        // The counter starts at `from` and only steps up: it is a nonnegative
        // index-domain word exactly when `from` is (a `u64` counter stays a
        // `u64` pattern).
        let from_word = self.word(from.one());
        let word = if from_word == super::words::Word::Unsigned {
            from_word
        } else if counter_ty == ScalarType::U64 {
            super::words::Word::Unsigned
        } else if from_word.nonneg() {
            super::words::Word::Narrow
        } else {
            super::words::Word::Signed
        };
        let counter = self.mark(counter, word);
        self.locals
            .insert(var, Local::Value(Val::int(counter_ty, counter)));
        self.block(body)?;
        // The step is an unsigned size; the counter stays exact. An increment
        // past the counter's top is past every bound, so it ends the loop (the
        // oracle saturates the index there), never a fatal arithmetic status.
        // EDGE: a signed counter under a `u64` bound above `i64::MAX` ends where
        // its carrier does; no completing run observes the indices past the top.
        let past = if is_u64(counter_ty) {
            let (_, carry) = self.b.ins().uadd_overflow(counter, step);
            carry
        } else {
            // A signed counter leaves `i64` at the top only, so
            // `step > i64::MAX - counter` (both read as unsigned patterns) is
            // the whole 65-bit test.
            let max = self.b.ins().iconst(types::I64, i64::MAX);
            let top = self.b.ins().isub(max, counter);
            self.b.ins().icmp(IntCC::UnsignedGreaterThan, step, top)
        };
        let next = self.b.ins().iadd(counter, step);
        self.b
            .ins()
            .brif(past, exit, &[], head, &[BlockArg::Value(next)]);
        self.b.switch_to_block(exit);
        Ok(())
    }

    /// `Fault`: a fatal class ends the chunk as the same fatal status an
    /// implicit bounds or arithmetic check does; a recoverable site reports
    /// its code in the detail word of a recoverable status.
    fn fault(&mut self, record: &FaultRecord) -> Result<(), PrintError> {
        let fatal = matches!(
            record.code,
            FAULT_FATAL_BOUNDS
                | FAULT_FATAL_ARITHMETIC
                | FAULT_FATAL_GATHER_BOUNDS
                | FAULT_FATAL_GATHER_SIGNED_BOUNDS
                | FAULT_FATAL_CROSS_ENTROPY_ZERO_WEIGHT
        );
        // A fatal class names its reason and its lane in the status; the detail a device
        // record adds (the offending index) has no word here and is not delivered. A
        // recoverable site's detail would be lost the same way, so it is refused.
        if record.detail.is_some() && !fatal {
            // target: the CPU status record has no word for a fault detail
            return Err(impossible(
                "a fault detail value (the CPU status record has no word for it)",
            ));
        }
        match record.code {
            FAULT_FATAL_BOUNDS => {
                self.b.ins().jump(self.fatal_bounds, &[]);
            }
            FAULT_FATAL_ARITHMETIC => {
                self.b.ins().jump(self.fatal_arith, &[]);
            }
            FAULT_FATAL_CROSS_ENTROPY_ZERO_WEIGHT => {
                self.b.ins().jump(self.fatal_cross_entropy_zero_weight, &[]);
            }
            FAULT_FATAL_GATHER_BOUNDS | FAULT_FATAL_GATHER_SIGNED_BOUNDS => {
                self.b.ins().jump(self.fatal_gather, &[]);
            }
            _ => {
                let code = self.b.ins().iconst(types::I64, i64::from(record.code));
                self.b.def_var(self.detail, code);
                self.b.ins().jump(self.recoverable, &[]);
            }
        }
        self.after_exit();
        Ok(())
    }

    /// Native atomic RMW or compare-exchange on a 32- or 64-bit integer cell.
    fn atomic(
        &mut self,
        op: AtomicOp,
        target: &Place,
        value: &Expr,
        expected: Option<&Expr>,
        result: Option<VarId>,
    ) -> Result<(), PrintError> {
        let val = self.expr(value)?;
        let exp = expected.map(|e| self.expr(e)).transpose()?;
        let (addr, cell) = self.cell_address(target, AccessWidth::W1, true)?;
        let Cell::Scalar(scalar) = cell else {
            return Err(impossible("an atomic on a non-scalar cell"));
        };
        let (clif_ty, signed) = match scalar {
            ScalarType::I32 => (types::I32, true),
            ScalarType::U32 => (types::I32, false),
            ScalarType::I64 => (types::I64, true),
            ScalarType::U64 => (types::I64, false),
            _ => {
                return Err(impossible(
                    "an atomic on anything but a 32- or 64-bit integer",
                ));
            }
        };
        let narrow = |this: &mut Self, v: cranelift_codegen::ir::Value| {
            if clif_ty == types::I32 {
                this.b.ins().ireduce(types::I32, v)
            } else {
                v
            }
        };
        let arg = narrow(self, val.one());
        let flags = MemFlagsData::new();
        let old = match op {
            AtomicOp::CompareExchange => {
                let exp_val = exp.ok_or_else(|| impossible("compare-exchange without expected"))?;
                let exp_arg = narrow(self, exp_val.one());
                self.b.ins().atomic_cas(flags, addr, exp_arg, arg)
            }
            _ => {
                let rmw_op = match op {
                    AtomicOp::Add => AtomicRmwOp::Add,
                    AtomicOp::Min if signed => AtomicRmwOp::Smin,
                    AtomicOp::Min => AtomicRmwOp::Umin,
                    AtomicOp::Max if signed => AtomicRmwOp::Smax,
                    AtomicOp::Max => AtomicRmwOp::Umax,
                    AtomicOp::And => AtomicRmwOp::And,
                    AtomicOp::Or => AtomicRmwOp::Or,
                    AtomicOp::Xor => AtomicRmwOp::Xor,
                    AtomicOp::Exchange => AtomicRmwOp::Xchg,
                    AtomicOp::CompareExchange => return Err(impossible("compare-exchange")),
                };
                self.b.ins().atomic_rmw(clif_ty, flags, rmw_op, addr, arg)
            }
        };
        if let Some(var) = result {
            let widened = if clif_ty == types::I32 {
                if signed {
                    self.b.ins().sextend(types::I64, old)
                } else {
                    self.b.ins().uextend(types::I64, old)
                }
            } else {
                old
            };
            self.locals
                .insert(var, Local::Value(Val::int(scalar, widened)));
        }
        Ok(())
    }
}
