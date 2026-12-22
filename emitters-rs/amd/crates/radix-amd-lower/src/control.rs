//! Structured control-flow lowering from KIR to radix-amd CFG + EXEC masks.
use crate::lower::{Context, Kind, Value, refuse, vector};
use radix_amd::ir::{self, Arithmetic, Edge, Inst, Op, Terminator};
use radix_amd::reg::{Access, Bank, Operand, PReg, Register, Special, Type, VReg};
use radix_kir::Size;
use radix_kir::ir::{Block, CompareOp, Expr, Stmt, VarId};
use radix_kir::printer::PrintError;
use radix_kir::uniformity::Uniformity;
use std::collections::BTreeSet;

#[derive(Clone)]
pub(crate) enum LoopFrame {
    Uniform {
        exit_id: ir::BlockId,
        assigned: Vec<VarId>,
    },
    Divergent {
        active: Value,
    },
}

impl Context {
    pub(crate) fn mask_type(&self) -> Type {
        Type::LaneMask {
            words: self.wave_words,
        }
    }

    pub(crate) fn scalar_bool_type(&self) -> Type {
        Type::ScalarBool
    }

    pub(crate) fn scalar32(&self) -> Type {
        Type::Reg {
            bank: Bank::Scalar,
            width: 1,
        }
    }

    pub(crate) fn emit_save_exec(&mut self) -> Value {
        let ty = self.mask_type();
        let dst = Value {
            id: self.next,
            ty,
            kind: Kind::Mask,
        };
        self.next += 1;
        let exec_use = Operand {
            reg: Register::Physical(PReg::Special(Special::Exec)),
            ty,
            access: Access::Use,
            tied: None,
            fixed: None,
            implicit: true,
        };
        self.current_insts.push(Inst {
            op: Op::SaveExec,
            operands: vec![dst.operand(Access::Def), exec_use],
        });
        dst
    }

    pub(crate) fn emit_restore_exec(&mut self, mask: Value) {
        let ty = self.mask_type();
        let exec_def = Operand {
            reg: Register::Physical(PReg::Special(Special::Exec)),
            ty,
            access: Access::Def,
            tied: None,
            fixed: None,
            implicit: true,
        };
        self.current_insts.push(Inst {
            op: Op::RestoreExec,
            operands: vec![mask.operand(Access::Use), exec_def],
        });
    }

    pub(crate) fn emit_mask_and(&mut self, a: Value, b: Value) -> Value {
        let ty = self.mask_type();
        let mut v = self.emit(Op::MaskAnd, ty, &[a, b]);
        v.kind = Kind::Mask;
        v
    }

    pub(crate) fn emit_mask_and_not(&mut self, a: Value, b: Value) -> Value {
        let ty = self.mask_type();
        let mut v = self.emit(Op::MaskAndNot, ty, &[a, b]);
        v.kind = Kind::Mask;
        v
    }

    pub(crate) fn emit_zero_mask(&mut self) -> Value {
        let ty = self.mask_type();
        let mut v = self.emit(Op::Constant(0), ty, &[]);
        v.kind = Kind::Mask;
        v
    }

    pub(crate) fn ensure_alive_initialized(&mut self) -> Value {
        if let Some(v) = self.alive {
            v
        } else {
            let v = self.emit_save_exec();
            self.alive = Some(v);
            v
        }
    }

    pub(crate) fn new_block_id(&mut self) -> ir::BlockId {
        let id = ir::BlockId(self.next_block);
        self.next_block += 1;
        id
    }

    pub(crate) fn finish_block(&mut self, term: Terminator) {
        let insts = std::mem::take(&mut self.current_insts);
        let params = std::mem::take(&mut self.current_params);
        self.blocks.push(ir::Block {
            id: self.current_id,
            params,
            instructions: insts,
            terminator: Some(term),
        });
    }

    pub(crate) fn start_block(&mut self, id: ir::BlockId, params: Vec<ir::Param>) {
        self.current_id = id;
        self.current_params = params;
        self.current_insts.clear();
        self.terminated = false;
    }

    fn fresh_param(&mut self, ty: Type, kind: Kind) -> (ir::Param, Value) {
        let id = self.next;
        self.next += 1;
        let val = Value { id, ty, kind };
        (
            ir::Param {
                reg: Register::Virtual(VReg(id)),
                ty,
            },
            val,
        )
    }

    fn assigned_in_blocks(&self, blocks: &[&Block]) -> Vec<VarId> {
        let mut set = BTreeSet::new();
        for b in blocks {
            collect_assigned(b, &mut set);
        }
        set.into_iter()
            .filter(|v| self.vars.contains_key(v))
            .collect()
    }

    fn snapshot_assigned(&self, assigned: &[VarId]) -> Vec<Operand> {
        let mut args: Vec<Operand> = assigned
            .iter()
            .map(|v| self.vars[v].operand(Access::Use))
            .collect();
        if let Some(alive) = self.alive {
            args.push(alive.operand(Access::Use));
        }
        for frame in &self.loop_stack {
            if let LoopFrame::Divergent { active } = frame {
                args.push(active.operand(Access::Use));
            }
        }
        args
    }

    fn bind_join_params(&mut self, assigned: &[VarId]) -> Vec<ir::Param> {
        let mut params = Vec::new();
        for &v in assigned {
            let cur = self.vars[&v];
            let (op, val) = self.fresh_param(cur.ty, cur.kind);
            params.push(op);
            self.vars.insert(v, val);
        }
        if self.alive.is_some() {
            let (op, val) = self.fresh_param(self.mask_type(), Kind::Mask);
            params.push(op);
            self.alive = Some(val);
        }
        for i in 0..self.loop_stack.len() {
            if matches!(self.loop_stack[i], LoopFrame::Divergent { .. }) {
                let (op, val) = self.fresh_param(
                    Type::LaneMask {
                        words: self.wave_words,
                    },
                    Kind::Mask,
                );
                params.push(op);
                self.loop_stack[i] = LoopFrame::Divergent { active: val };
            }
        }
        params
    }

    fn restore_active_after_divergent(&mut self, saved: Value) {
        let inner = self
            .loop_stack
            .iter()
            .rev()
            .find_map(|f| match f {
                LoopFrame::Divergent { active } => Some(*active),
                LoopFrame::Uniform { .. } => None,
            })
            .or(self.alive);
        let restored = match inner {
            Some(mask) => self.emit_mask_and(saved, mask),
            None => saved,
        };
        self.emit_restore_exec(restored);
    }

    pub(crate) fn lower_block(&mut self, block: &Block) -> Result<(), PrintError> {
        for stmt in block {
            if self.terminated {
                break;
            }
            self.stmt(stmt)?;
        }
        Ok(())
    }

    pub(crate) fn lower_compare(
        &mut self,
        op: CompareOp,
        lhs: &Expr,
        rhs: &Expr,
        uniform: bool,
    ) -> Result<Value, PrintError> {
        let a = self.expr(lhs)?;
        let b = self.expr(rhs)?;
        if a.kind != b.kind {
            return Err(refuse("Compare operand types"));
        }
        let suffix = match a.kind {
            Kind::Index => "u32",
            Kind::Signed => "i32",
            Kind::Float => "f32",
            _ => return Err(refuse("Compare type")),
        };
        let pred = match op {
            CompareOp::Eq => "eq",
            CompareOp::Ne => "ne",
            CompareOp::Lt => "lt",
            CompareOp::Le => "le",
            CompareOp::Gt => "gt",
            CompareOp::Ge => "ge",
        };
        if uniform
            && matches!(
                a.ty,
                Type::Reg {
                    bank: Bank::Scalar,
                    ..
                }
            )
            && matches!(
                b.ty,
                Type::Reg {
                    bank: Bank::Scalar,
                    ..
                }
            )
        {
            let mut v = self.emit(
                Op::Selected(format!("s_cmp_{pred}_{suffix}")),
                self.scalar_bool_type(),
                &[a, b],
            );
            v.kind = Kind::ScalarBool;
            Ok(v)
        } else {
            let mut v = self.emit(
                Op::Selected(format!("v_cmp_{pred}_{suffix}")),
                self.mask_type(),
                &[a, b],
            );
            v.kind = Kind::Mask;
            Ok(v)
        }
    }

    pub(crate) fn lower_if(
        &mut self,
        cond: &Expr,
        then_block: &Block,
        else_block: &Block,
    ) -> Result<(), PrintError> {
        let uniform_cond = self.uniformity.of_expr(cond) == Uniformity::Uniform;
        let cond_val = self.expr(cond)?;

        if uniform_cond && cond_val.kind == Kind::ScalarBool {
            let assigned = self.assigned_in_blocks(&[then_block, else_block]);
            let then_id = self.new_block_id();
            let else_id = self.new_block_id();
            let join_id = self.new_block_id();

            self.finish_block(Terminator::BranchIf {
                condition: cond_val.operand(Access::Use),
                then_edge: Edge {
                    target: then_id,
                    args: vec![],
                },
                else_edge: Edge {
                    target: else_id,
                    args: vec![],
                },
            });

            let entry_vars = self.vars.clone();
            let entry_alive = self.alive;
            let entry_loops = self.loop_stack.clone();

            self.start_block(then_id, vec![]);
            self.lower_block(then_block)?;
            let then_reaches = !self.terminated;
            if then_reaches {
                let args = self.snapshot_assigned(&assigned);
                self.finish_block(Terminator::Branch(Edge {
                    target: join_id,
                    args,
                }));
            }

            self.vars = entry_vars;
            self.alive = entry_alive;
            self.loop_stack = entry_loops;
            self.start_block(else_id, vec![]);
            self.lower_block(else_block)?;
            let else_reaches = !self.terminated;
            if else_reaches {
                let args = self.snapshot_assigned(&assigned);
                self.finish_block(Terminator::Branch(Edge {
                    target: join_id,
                    args,
                }));
            }

            if then_reaches || else_reaches {
                let params = self.bind_join_params(&assigned);
                self.start_block(join_id, params);
            } else {
                self.terminated = true;
            }
            return Ok(());
        }

        // Divergent If
        let cond_mask = if cond_val.kind == Kind::Mask {
            cond_val
        } else {
            return Err(refuse("divergent If condition type"));
        };
        self.ensure_alive_initialized();
        let assigned = self.assigned_in_blocks(&[then_block, else_block]);
        let saved = self.emit_save_exec();
        let then_mask = self.emit_mask_and(saved, cond_mask);
        let else_mask = self.emit_mask_and_not(saved, cond_mask);
        self.emit_restore_exec(then_mask);

        let then_id = self.new_block_id();
        let else_check_id = self.new_block_id();
        let else_id = self.new_block_id();
        let join_id = self.new_block_id();

        let entry_args = self.snapshot_assigned(&assigned);
        self.finish_block(Terminator::BranchExecZero {
            zero: Edge {
                target: else_check_id,
                args: entry_args,
            },
            nonzero: Edge {
                target: then_id,
                args: vec![],
            },
        });

        self.divergent_depth += 1;

        self.start_block(then_id, vec![]);
        self.lower_block(then_block)?;
        let then_args = self.snapshot_assigned(&assigned);
        self.finish_block(Terminator::Branch(Edge {
            target: else_check_id,
            args: then_args,
        }));

        let check_params = self.bind_join_params(&assigned);
        self.start_block(else_check_id, check_params);
        self.emit_restore_exec(else_mask);
        let check_args = self.snapshot_assigned(&assigned);
        self.finish_block(Terminator::BranchExecZero {
            zero: Edge {
                target: join_id,
                args: check_args,
            },
            nonzero: Edge {
                target: else_id,
                args: vec![],
            },
        });

        self.start_block(else_id, vec![]);
        self.lower_block(else_block)?;
        let else_args = self.snapshot_assigned(&assigned);
        self.finish_block(Terminator::Branch(Edge {
            target: join_id,
            args: else_args,
        }));

        self.divergent_depth -= 1;

        let join_params = self.bind_join_params(&assigned);
        self.start_block(join_id, join_params);
        self.restore_active_after_divergent(saved);
        Ok(())
    }

    pub(crate) fn lower_for(
        &mut self,
        var: VarId,
        from: &Expr,
        to: &Expr,
        step: Size,
        body: &Block,
    ) -> Result<(), PrintError> {
        let Size::Literal(step_val) = step else {
            return Err(refuse("dynamic For step"));
        };
        let from_val = self.expr(from)?;
        let to_val = self.expr(to)?;
        if from_val.kind != Kind::Index || to_val.kind != Kind::Index {
            return Err(refuse("For bound type"));
        }
        let uniform_bounds = self.divergent_depth == 0
            && self.uniformity.of_expr(from) == Uniformity::Uniform
            && self.uniformity.of_expr(to) == Uniformity::Uniform
            && matches!(
                from_val.ty,
                Type::Reg {
                    bank: Bank::Scalar,
                    ..
                }
            )
            && matches!(
                to_val.ty,
                Type::Reg {
                    bank: Bank::Scalar,
                    ..
                }
            );

        let assigned = self.assigned_in_blocks(&[body]);
        let header_id = self.new_block_id();
        let body_id = self.new_block_id();
        let exit_id = self.new_block_id();

        if uniform_bounds {
            let mut init_args = vec![from_val.operand(Access::Use)];
            init_args.extend(self.snapshot_assigned(&assigned));
            self.finish_block(Terminator::Branch(Edge {
                target: header_id,
                args: init_args,
            }));

            let (var_op, var_param) = self.fresh_param(self.scalar32(), Kind::Index);
            let mut header_params = vec![var_op];
            header_params.extend(self.bind_join_params(&assigned));
            self.start_block(header_id, header_params);
            self.vars.insert(var, var_param);

            let mut cond = self.emit(
                Op::Selected("s_cmp_lt_u32".into()),
                self.scalar_bool_type(),
                &[var_param, to_val],
            );
            cond.kind = Kind::ScalarBool;
            let exit_args = self.snapshot_assigned(&assigned);
            self.finish_block(Terminator::BranchIf {
                condition: cond.operand(Access::Use),
                then_edge: Edge {
                    target: body_id,
                    args: vec![],
                },
                else_edge: Edge {
                    target: exit_id,
                    args: exit_args,
                },
            });

            self.start_block(body_id, vec![]);
            self.lower_block(body)?;
            if !self.terminated {
                let mut step_reg = self.emit(Op::Constant(step_val), self.scalar32(), &[]);
                step_reg.kind = Kind::Index;
                let mut next_var = self.emit(
                    Op::Arithmetic(Arithmetic::Add),
                    self.scalar32(),
                    &[var_param, step_reg],
                );
                next_var.kind = Kind::Index;
                let mut back_args = vec![next_var.operand(Access::Use)];
                back_args.extend(self.snapshot_assigned(&assigned));
                self.finish_block(Terminator::Branch(Edge {
                    target: header_id,
                    args: back_args,
                }));
            }

            let exit_params = self.bind_join_params(&assigned);
            self.start_block(exit_id, exit_params);
            return Ok(());
        }

        // Divergent For
        self.ensure_alive_initialized();
        let saved = self.emit_save_exec();
        let from_vec = self.promote_to_vector(from_val);
        let to_vec = self.promote_to_vector(to_val);

        let mut init_args = vec![from_vec.operand(Access::Use)];
        init_args.extend(self.snapshot_assigned(&assigned));
        self.finish_block(Terminator::Branch(Edge {
            target: header_id,
            args: init_args,
        }));

        let (var_op, var_param) = self.fresh_param(vector(1), Kind::Index);
        let mut header_params = vec![var_op];
        header_params.extend(self.bind_join_params(&assigned));
        self.start_block(header_id, header_params);
        self.vars.insert(var, var_param);

        let mut cond_mask = self.emit(
            Op::Selected("v_cmp_lt_u32".into()),
            self.mask_type(),
            &[var_param, to_vec],
        );
        cond_mask.kind = Kind::Mask;
        let base_mask = self
            .loop_stack
            .iter()
            .rev()
            .find_map(|f| match f {
                LoopFrame::Divergent { active } => Some(*active),
                LoopFrame::Uniform { .. } => None,
            })
            .or(self.alive)
            .unwrap_or(saved);
        let live_saved = self.emit_mask_and(saved, base_mask);
        let iter_mask = self.emit_mask_and(live_saved, cond_mask);
        self.emit_restore_exec(iter_mask);

        let exit_args = self.snapshot_assigned(&assigned);
        self.finish_block(Terminator::BranchExecZero {
            zero: Edge {
                target: exit_id,
                args: exit_args,
            },
            nonzero: Edge {
                target: body_id,
                args: vec![],
            },
        });

        self.divergent_depth += 1;
        self.start_block(body_id, vec![]);
        self.lower_block(body)?;
        let mut step_reg = self.emit(Op::Constant(step_val), vector(1), &[]);
        step_reg.kind = Kind::Index;
        let mut next_var = self.emit(
            Op::Arithmetic(Arithmetic::Add),
            vector(1),
            &[var_param, step_reg],
        );
        next_var.kind = Kind::Index;
        let mut back_args = vec![next_var.operand(Access::Use)];
        back_args.extend(self.snapshot_assigned(&assigned));
        self.finish_block(Terminator::Branch(Edge {
            target: header_id,
            args: back_args,
        }));
        self.divergent_depth -= 1;

        let exit_params = self.bind_join_params(&assigned);
        self.start_block(exit_id, exit_params);
        self.restore_active_after_divergent(saved);
        Ok(())
    }

    pub(crate) fn lower_loop(&mut self, body: &Block) -> Result<(), PrintError> {
        let uniform_loop =
            self.divergent_depth == 0 && self.uniformity.loop_exit(body) == Uniformity::Uniform;
        let assigned = self.assigned_in_blocks(&[body]);
        let header_id = self.new_block_id();
        let exit_id = self.new_block_id();

        if uniform_loop {
            let init_args = self.snapshot_assigned(&assigned);
            self.finish_block(Terminator::Branch(Edge {
                target: header_id,
                args: init_args,
            }));

            let header_params = self.bind_join_params(&assigned);
            self.start_block(header_id, header_params);
            self.loop_stack.push(LoopFrame::Uniform {
                exit_id,
                assigned: assigned.clone(),
            });
            self.lower_block(body)?;
            self.loop_stack.pop();
            if !self.terminated {
                let back_args = self.snapshot_assigned(&assigned);
                self.finish_block(Terminator::Branch(Edge {
                    target: header_id,
                    args: back_args,
                }));
            }

            let exit_params = self.bind_join_params(&assigned);
            self.start_block(exit_id, exit_params);
            return Ok(());
        }

        // Divergent Loop
        let alive = self.ensure_alive_initialized();
        let saved = self.emit_save_exec();
        let init_active = self.emit_mask_and(saved, alive);

        let mut init_args = vec![init_active.operand(Access::Use)];
        init_args.extend(self.snapshot_assigned(&assigned));
        self.finish_block(Terminator::Branch(Edge {
            target: header_id,
            args: init_args,
        }));

        let (active_op, active_param) = self.fresh_param(self.mask_type(), Kind::Mask);
        let mut header_params = vec![active_op];
        header_params.extend(self.bind_join_params(&assigned));
        self.start_block(header_id, header_params);
        self.emit_restore_exec(active_param);

        self.loop_stack.push(LoopFrame::Divergent {
            active: active_param,
        });
        self.divergent_depth += 1;
        self.lower_block(body)?;
        self.divergent_depth -= 1;
        let Some(LoopFrame::Divergent { active: end_active }) = self.loop_stack.pop() else {
            return Err(PrintError::internal(
                "missing divergent loop frame",
                "radix-amd-lower",
            ));
        };

        self.emit_restore_exec(end_active);
        let exit_args = self.snapshot_assigned(&assigned);
        let mut back_args = vec![end_active.operand(Access::Use)];
        back_args.extend(self.snapshot_assigned(&assigned));
        self.finish_block(Terminator::BranchExecZero {
            zero: Edge {
                target: exit_id,
                args: exit_args,
            },
            nonzero: Edge {
                target: header_id,
                args: back_args,
            },
        });

        let exit_params = self.bind_join_params(&assigned);
        self.start_block(exit_id, exit_params);
        self.restore_active_after_divergent(saved);
        Ok(())
    }

    pub(crate) fn lower_break(&mut self) -> Result<(), PrintError> {
        let Some(top) = self.loop_stack.last().cloned() else {
            return Err(refuse("Break outside loop"));
        };
        match top {
            LoopFrame::Uniform { exit_id, assigned } => {
                let args = self.snapshot_assigned(&assigned);
                self.finish_block(Terminator::Branch(Edge {
                    target: exit_id,
                    args,
                }));
                self.terminated = true;
            }
            LoopFrame::Divergent { active } => {
                let cur = self.emit_save_exec();
                let next_active = self.emit_mask_and_not(active, cur);
                if let Some(LoopFrame::Divergent { active: slot }) = self.loop_stack.last_mut() {
                    *slot = next_active;
                }
                let zero = self.emit_zero_mask();
                self.emit_restore_exec(zero);
            }
        }
        Ok(())
    }

    pub(crate) fn lower_return(&mut self) -> Result<(), PrintError> {
        if self.divergent_depth == 0 {
            self.finish_block(Terminator::Return);
            self.terminated = true;
            return Ok(());
        }
        let alive = self.ensure_alive_initialized();
        let cur = self.emit_save_exec();
        let next_alive = self.emit_mask_and_not(alive, cur);
        self.alive = Some(next_alive);
        for i in 0..self.loop_stack.len() {
            if let LoopFrame::Divergent { active } = self.loop_stack[i] {
                let next = self.emit_mask_and_not(active, cur);
                if let LoopFrame::Divergent { active: slot } = &mut self.loop_stack[i] {
                    *slot = next;
                }
            }
        }
        let zero = self.emit_zero_mask();
        self.emit_restore_exec(zero);
        Ok(())
    }

    pub(crate) fn promote_to_vector(&mut self, v: Value) -> Value {
        if matches!(
            v.ty,
            Type::Reg {
                bank: Bank::Vector,
                ..
            }
        ) {
            return v;
        }
        let ty = self.mask_type();
        let exec_use = Operand {
            reg: Register::Physical(PReg::Special(Special::Exec)),
            ty,
            access: Access::Use,
            tied: None,
            fixed: None,
            implicit: true,
        };
        let dst = Value {
            id: self.next,
            ty: vector(1),
            kind: v.kind,
        };
        self.next += 1;
        self.current_insts.push(Inst {
            op: Op::VMov,
            operands: vec![dst.operand(Access::Def), v.operand(Access::Use), exec_use],
        });
        dst
    }
}

fn collect_assigned(block: &Block, out: &mut BTreeSet<VarId>) {
    for stmt in block {
        match stmt {
            Stmt::Assign { var, .. } => {
                out.insert(*var);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_assigned(then_block, out);
                collect_assigned(else_block, out);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                collect_assigned(body, out);
            }
            _ => {}
        }
    }
}
