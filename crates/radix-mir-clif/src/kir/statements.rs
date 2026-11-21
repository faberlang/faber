//! Statements: bindings, control flow, stores and faults.

use super::expressions::Overflow;
use super::lane::{Lane, Local};
use super::{impossible, internal, not_yet};
use super::values::{Val, is_u64};
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{BlockArg, InstBuilder, types};
use radix_kir::ir::{Block as KirBlock, Stmt};
use radix_kir::printer::PrintError;
use radix_kir::types::Type;

impl Lane<'_, '_> {
    pub fn block(&mut self, block: &KirBlock) -> Result<(), PrintError> {
        for stmt in block {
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
            } => {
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
                let order = if is_u64(counter_ty) {
                    IntCC::UnsignedLessThan
                } else {
                    IntCC::SignedLessThan
                };
                let more = self.b.ins().icmp(order, counter, to.one());
                self.b.ins().brif(more, enter, &[], exit, &[]);
                self.b.switch_to_block(enter);
                self.locals
                    .insert(*var, Local::Value(Val::int(counter_ty, counter)));
                self.block(body)?;
                // The step is an unsigned size; the counter stays exact.
                let next = if is_u64(counter_ty) {
                    let (sum, carry) = self.b.ins().uadd_overflow(counter, step);
                    self.fatal_if(carry, self.fatal_arith);
                    sum
                } else {
                    self.checked(Overflow::Add, counter, step)
                };
                self.b.ins().jump(head, &[BlockArg::Value(next)]);
                self.b.switch_to_block(exit);
            }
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
            Stmt::Fault(record) => {
                let fatal = record.code == radix_kir::FAULT_FATAL_BOUNDS
                    || record.code == radix_kir::FAULT_FATAL_ARITHMETIC;
                // A fatal class names its reason and its lane in the status; the detail a device
                // record adds (the offending index) has no word here and is not delivered. A
                // recoverable site's detail would be lost the same way, so it is refused.
                if record.detail.is_some() && !fatal {
                    // target: the CPU status record has no word for a fault detail
                    return Err(impossible(
                        "a fault detail value (the CPU status record has no word for it)",
                    ));
                }
                // A fatal class has no recoverable site: it ends the chunk as the same
                // fatal status an implicit bounds or arithmetic check does.
                if record.code == radix_kir::FAULT_FATAL_BOUNDS {
                    self.b.ins().jump(self.fatal_bounds, &[]);
                } else if record.code == radix_kir::FAULT_FATAL_ARITHMETIC {
                    self.b.ins().jump(self.fatal_arith, &[]);
                } else {
                    let code = self.b.ins().iconst(types::I64, i64::from(record.code));
                    self.b.def_var(self.detail, code);
                    self.b.ins().jump(self.recoverable, &[]);
                }
                self.after_exit();
            }
            Stmt::Barrier => return Err(not_yet("barriers")),
            Stmt::Atomic { .. } => return Err(not_yet("atomics")),
            Stmt::Fence { .. } => return Err(not_yet("fences")),
            Stmt::Fold(fold) => self.fold(fold)?,
            Stmt::Scan(_) => return Err(not_yet("scans")),
            Stmt::FragFill { .. }
            | Stmt::FragLoad { .. }
            | Stmt::FragStore { .. }
            | Stmt::TileMma { .. } => return Err(not_yet("matrix fragments")),
        }
        Ok(())
    }
}
