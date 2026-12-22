//! Straight-line and structured-control KIR to virtual wavefront IR.
use crate::binding::{self, StageBindingPlan};
use crate::control::LoopFrame;
use radix_amd::ir::{self, AddressSpace, Arithmetic, Completion, Inst, MemoryEffect, Op};
use radix_amd::reg::{Access, Bank, Operand, Type};
use radix_kir::ir::{ArithOp, Axis, Constant, Expr, Place, Stmt, StorePolicy, VarId};
use radix_kir::param::Param;
use radix_kir::printer::{BindingSource, PrintError};
use radix_kir::types::{AccessWidth, ElemType};
use radix_kir::uniformity::{KernelUniformity, Uniformity, analyze_stage};
use radix_kir::{Launch, Program, ScalarType, Size, Target};
use std::collections::BTreeMap;

const PRINTER: &str = "radix-amd-lower";
pub(crate) fn refuse(name: impl Into<String>) -> PrintError {
    PrintError::not_yet(name, PRINTER)
}

/// Lower an admitted program and return its ABI plans and verified virtual module.
pub fn lower(
    program: &Program,
    target: &Target,
) -> Result<(Vec<StageBindingPlan>, ir::Module), PrintError> {
    let plans = binding::plan(program, target)?;
    if target.subgroup_width != 64 {
        return Err(refuse("gfx942 subgroup width"));
    }
    let mut kernels = Vec::new();
    let mut out_plans = Vec::new();
    for (stage_idx, ((plan, _), stage)) in plans.into_iter().zip(&program.stages).enumerate() {
        if stage.launch != Launch::linear(Size::lit(64), Size::lit(1)) {
            return Err(refuse("launch"));
        }
        let kernel = stage.kernel().ok_or_else(|| refuse("kernel stage"))?;
        // Fragment construction necessarily precedes TileMma; report the
        // unsupported operation rather than its setup when it is present.
        if kernel
            .body
            .iter()
            .any(|stmt| matches!(stmt, Stmt::TileMma { .. }))
        {
            return Err(refuse("TileMma"));
        }
        if let Some(bad) = first_unsupported_stmt(&kernel.body) {
            return Err(refuse(statement_name(bad)));
        }
        if !kernel.shared.is_empty() || !kernel.private.is_empty() {
            return Err(refuse("shared or private arrays"));
        }
        let profile = radix_amd::target::TargetProfile::gfx942();
        let mut ctx = Context {
            blocks: Vec::new(),
            current_id: ir::BlockId(0),
            current_params: Vec::new(),
            current_insts: Vec::new(),
            next: 0,
            next_block: 1,
            vars: BTreeMap::new(),
            buffers: BTreeMap::new(),
            contract: program.determinism == radix_kir::program::Determinism::Bounded,
            uniformity: analyze_stage(program, stage_idx),
            wave_words: profile.wave.mask_words(),
            alive: None,
            loop_stack: Vec::new(),
            divergent_depth: 0,
            terminated: false,
        };
        for (param, arg) in kernel.params.iter().zip(&plan.kernargs) {
            let Param::Buffer {
                name,
                elem: ElemType::Value(radix_kir::types::Type::Scalar(ScalarType::F32)),
                ..
            } = param
            else {
                return Err(refuse("parameter type"));
            };
            if !matches!(arg.binding.source, BindingSource::Param(_)) {
                return Err(refuse("parameter binding"));
            }
            let ptr = ctx.emit(Op::KernargPointer { offset: arg.offset }, scalar64(), &[]);
            ctx.buffers.insert(name.clone(), ptr);
        }
        if kernel.params.len() != plan.kernargs.len() {
            return Err(refuse("scratch, constants or fault binding"));
        }
        ctx.lower_block(&kernel.body)?;
        if !ctx.terminated {
            ctx.finish_block(ir::Terminator::Return);
        }
        kernels.push(ir::Kernel {
            name: plan.entry.clone(),
            blocks: ctx.blocks,
        });
        out_plans.push(plan);
    }
    let module = ir::Module {
        stage: ir::Stage::Virtual,
        profile: radix_amd::target::TargetProfile::gfx942(),
        kernels,
    };
    radix_amd::verify::verify(&module)
        .map_err(|error| PrintError::internal(error.to_string(), PRINTER))?;
    Ok((out_plans, module))
}

#[derive(Clone, Copy)]
pub(crate) struct Value {
    pub(crate) id: u32,
    pub(crate) ty: Type,
    pub(crate) kind: Kind,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Index,
    Signed,
    Float,
    Pointer,
    Mask,
    ScalarBool,
}
pub(crate) fn vector(width: u8) -> Type {
    Type::Reg {
        bank: Bank::Vector,
        width,
    }
}
fn scalar64() -> Type {
    Type::Reg {
        bank: Bank::Scalar,
        width: 2,
    }
}
impl Value {
    pub(crate) fn operand(self, access: Access) -> Operand {
        Operand::virtual_reg(self.id, self.ty, access)
    }
}
pub(crate) struct Context {
    pub(crate) blocks: Vec<ir::Block>,
    pub(crate) current_id: ir::BlockId,
    pub(crate) current_params: Vec<ir::Param>,
    pub(crate) current_insts: Vec<Inst>,
    pub(crate) next: u32,
    pub(crate) next_block: u32,
    pub(crate) vars: BTreeMap<VarId, Value>,
    pub(crate) buffers: BTreeMap<String, Value>,
    pub(crate) contract: bool,
    pub(crate) uniformity: KernelUniformity,
    pub(crate) wave_words: u8,
    pub(crate) alive: Option<Value>,
    pub(crate) loop_stack: Vec<LoopFrame>,
    pub(crate) divergent_depth: usize,
    pub(crate) terminated: bool,
}
impl Context {
    pub(crate) fn emit(&mut self, op: Op, ty: Type, inputs: &[Value]) -> Value {
        let value = Value {
            id: self.next,
            ty,
            kind: Kind::Pointer,
        };
        self.next += 1;
        let mut operands = vec![value.operand(Access::Def)];
        operands.extend(inputs.iter().map(|v| v.operand(Access::Use)));
        self.current_insts.push(Inst { op, operands });
        value
    }
    fn address(&mut self, place: &Place) -> Result<Value, PrintError> {
        let Place::Buffer { param, index } = place else {
            return Err(refuse("non-global address"));
        };
        let base = *self
            .buffers
            .get(param)
            .ok_or_else(|| refuse(format!("buffer {param}")))?;
        let idx = self.expr(index)?;
        if idx.kind != Kind::Index {
            return Err(refuse("index type"));
        }
        let idx = self.promote_to_vector(idx);
        let wide = self.emit(Op::ZeroExtend32, vector(2), &[idx]);
        let four = self.emit(Op::Constant(4), vector(2), &[]);
        let bytes = self.emit(Op::Arithmetic(Arithmetic::Mul), vector(2), &[wide, four]);
        Ok(self.emit(Op::GlobalAddress, vector(2), &[base, bytes]))
    }
    pub(crate) fn expr(&mut self, expr: &Expr) -> Result<Value, PrintError> {
        let uniform = self.uniformity.of_expr(expr) == Uniformity::Uniform;
        match expr {
            Expr::Const(Constant::Float {
                ty: ScalarType::F32,
                value,
            }) => {
                let mut v = self.emit(
                    Op::Constant(u64::from((*value as f32).to_bits())),
                    vector(1),
                    &[],
                );
                v.kind = Kind::Float;
                Ok(v)
            }
            Expr::Const(Constant::Int {
                ty: ScalarType::U32,
                value,
            }) => {
                let bits = u32::try_from(*value).map_err(|_| refuse("u32 constant range"))?;
                let ty = if uniform { self.scalar32() } else { vector(1) };
                let mut v = self.emit(Op::Constant(u64::from(bits)), ty, &[]);
                v.kind = Kind::Index;
                Ok(v)
            }
            Expr::Const(Constant::Int {
                ty: ScalarType::I32,
                value,
            }) => {
                let bits = i32::try_from(*value).map_err(|_| refuse("i32 constant range"))?;
                let ty = if uniform { self.scalar32() } else { vector(1) };
                let mut v = self.emit(Op::Constant(u64::from(bits as u32)), ty, &[]);
                v.kind = Kind::Signed;
                Ok(v)
            }
            Expr::ThreadId(Axis::X) => {
                let mut v = self.emit(Op::ThreadIdX, vector(1), &[]);
                v.kind = Kind::Index;
                Ok(v)
            }
            Expr::GroupId(Axis::X) => {
                let mut v = self.emit(Op::GroupIdX, vector(1), &[]);
                v.kind = Kind::Index;
                Ok(v)
            }
            Expr::GroupSize(Axis::X) => {
                let mut v = self.emit(Op::Constant(64), vector(1), &[]);
                v.kind = Kind::Index;
                Ok(v)
            }
            Expr::Var(id) => self
                .vars
                .get(id)
                .copied()
                .ok_or_else(|| refuse("unbound variable")),
            Expr::Compare(op, lhs, rhs) => self.lower_compare(*op, lhs, rhs, uniform),
            Expr::Load {
                from,
                width: AccessWidth::W1,
                ..
            } => {
                let address = self.address(from)?;
                let mut v = self.emit(
                    Op::Memory {
                        space: AddressSpace::Global,
                        effect: MemoryEffect::Read,
                    },
                    vector(1),
                    &[address],
                );
                self.current_insts.push(Inst {
                    op: Op::Wait {
                        completion: Completion::Loads,
                        space: AddressSpace::Global,
                    },
                    operands: vec![],
                });
                v.kind = Kind::Float;
                Ok(v)
            }
            Expr::Arith(op @ (ArithOp::Add | ArithOp::Sub | ArithOp::Mul), a, b) => {
                let a = self.expr(a)?;
                let b = self.expr(b)?;
                if a.kind != b.kind {
                    return Err(refuse("Arith operand types"));
                }
                match a.kind {
                    Kind::Float => {
                        let a = self.promote_to_vector(a);
                        let b = self.promote_to_vector(b);
                        let amd_op = match op {
                            ArithOp::Add => Op::FloatAdd {
                                contract: self.contract,
                            },
                            ArithOp::Sub => Op::Arithmetic(Arithmetic::Sub),
                            ArithOp::Mul => Op::Arithmetic(Arithmetic::FloatMul),
                            other => return Err(refuse(format!("Arith::{other:?}"))),
                        };
                        let mut v = self.emit(amd_op, vector(1), &[a, b]);
                        v.kind = Kind::Float;
                        Ok(v)
                    }
                    Kind::Index | Kind::Signed => {
                        let use_scalar = matches!(
                            a.ty,
                            Type::Reg {
                                bank: Bank::Scalar,
                                ..
                            }
                        ) && matches!(
                            b.ty,
                            Type::Reg {
                                bank: Bank::Scalar,
                                ..
                            }
                        );
                        let (a, b, ty) = if use_scalar {
                            (a, b, self.scalar32())
                        } else {
                            (
                                self.promote_to_vector(a),
                                self.promote_to_vector(b),
                                vector(1),
                            )
                        };
                        let amd_op = match op {
                            ArithOp::Add => Op::Arithmetic(Arithmetic::Add),
                            ArithOp::Sub => Op::Arithmetic(Arithmetic::Sub),
                            ArithOp::Mul => Op::Arithmetic(Arithmetic::Mul),
                            other => return Err(refuse(format!("Arith::{other:?}"))),
                        };
                        let mut v = self.emit(amd_op, ty, &[a, b]);
                        v.kind = a.kind;
                        Ok(v)
                    }
                    _ => Err(refuse("Arith type")),
                }
            }
            Expr::Math { func, .. } => Err(refuse(format!("Math::{func:?}"))),
            Expr::Arith(op, ..) => Err(refuse(format!("Arith::{op:?}"))),
            Expr::Load { .. } => Err(refuse("Load width")),
            other => Err(refuse(format!("expression {other:?}"))),
        }
    }
    pub(crate) fn stmt(&mut self, stmt: &Stmt) -> Result<(), PrintError> {
        match stmt {
            Stmt::Let { var, value } => {
                let v = self.expr(value)?;
                self.vars.insert(*var, v);
                Ok(())
            }
            Stmt::Var { var, ty } => {
                let kind = match ty {
                    radix_kir::types::Type::Scalar(ScalarType::F32) => Kind::Float,
                    radix_kir::types::Type::Scalar(ScalarType::U32) => Kind::Index,
                    radix_kir::types::Type::Scalar(ScalarType::I32) => Kind::Signed,
                    _ => return Err(refuse("Var type")),
                };
                let mut v = self.emit(Op::Constant(0), vector(1), &[]);
                v.kind = kind;
                self.vars.insert(*var, v);
                Ok(())
            }
            Stmt::Assign { var, value } => {
                let Some(existing) = self.vars.get(var).copied() else {
                    return Err(refuse("Assign to undeclared var"));
                };
                let v = self.expr(value)?;
                let v = if matches!(
                    existing.ty,
                    Type::Reg {
                        bank: Bank::Vector,
                        ..
                    }
                ) {
                    self.promote_to_vector(v)
                } else {
                    v
                };
                self.vars.insert(*var, v);
                Ok(())
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => self.lower_if(cond, then_block, else_block),
            Stmt::For {
                var,
                from,
                to,
                step,
                body,
                ..
            } => self.lower_for(*var, from, to, step.clone(), body),
            Stmt::Loop { body } => self.lower_loop(body),
            Stmt::Break => self.lower_break(),
            Stmt::Return => self.lower_return(),
            Stmt::Store {
                target,
                value,
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                ..
            } => {
                let address = self.address(target)?;
                let value = self.expr(value)?;
                if value.kind != Kind::Float {
                    return Err(refuse("Store type"));
                }
                let value = self.promote_to_vector(value);
                self.current_insts.push(Inst {
                    op: Op::Memory {
                        space: AddressSpace::Global,
                        effect: MemoryEffect::Write,
                    },
                    operands: vec![address.operand(Access::Use), value.operand(Access::Use)],
                });
                // Preserve program order for a later read or write that aliases
                // this store, and complete writes before returning.
                self.current_insts.push(Inst {
                    op: Op::Wait {
                        completion: Completion::Stores,
                        space: AddressSpace::Global,
                    },
                    operands: vec![],
                });
                Ok(())
            }
            Stmt::Store { .. } => Err(refuse("Store width or policy")),
            other => Err(refuse(statement_name(other))),
        }
    }
}

fn first_unsupported_stmt(block: &[Stmt]) -> Option<&Stmt> {
    for stmt in block {
        match stmt {
            Stmt::Let { .. }
            | Stmt::Var { .. }
            | Stmt::Assign { .. }
            | Stmt::Store { .. }
            | Stmt::Break
            | Stmt::Return => {}
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(s) = first_unsupported_stmt(then_block)
                    .or_else(|| first_unsupported_stmt(else_block))
                {
                    return Some(s);
                }
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                if let Some(s) = first_unsupported_stmt(body) {
                    return Some(s);
                }
            }
            other => return Some(other),
        }
    }
    None
}

fn statement_name(stmt: &Stmt) -> &'static str {
    match stmt {
        Stmt::If { .. } => "If",
        Stmt::For { .. } => "For",
        Stmt::Loop { .. } => "Loop",
        Stmt::Barrier => "Barrier",
        Stmt::Fold(_) => "Fold",
        Stmt::Fault(_) => "Fault",
        Stmt::Atomic { .. } => "Atomic",
        Stmt::TileMma { .. } => "TileMma",
        Stmt::Matmul2d { .. } => "Matmul2d",
        Stmt::Var { .. } => "Var",
        Stmt::Assign { .. } => "Assign",
        Stmt::Break => "Break",
        Stmt::Return => "Return",
        Stmt::Fence { .. } => "Fence",
        Stmt::Scan(_) => "Scan",
        Stmt::FragFill { .. } => "FragFill",
        Stmt::FragLoad { .. } => "FragLoad",
        Stmt::FragStore { .. } => "FragStore",
        Stmt::Let { .. } => "Let",
        Stmt::Store { .. } => "Store",
    }
}
