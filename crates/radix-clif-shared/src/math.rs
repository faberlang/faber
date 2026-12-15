//! Shared Cranelift lowering for `radix-kir-math` programs.

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{Block, BlockArg, InstBuilder, MemFlagsData, Value, types};
use cranelift_frontend::FunctionBuilder;
use radix_kir_math::ir::{Cmp, Op, Prog, Ty as MathTy, V};

/// Emit an expansion at the current insertion point and return its outputs in order.
pub fn lower_expansion(
    builder: &mut FunctionBuilder<'_>,
    prog: &Prog,
    args: &[Value],
) -> Result<Vec<Value>, String> {
    Expansion { b: builder }.lower(prog, args)
}

struct Expansion<'a, 'b> {
    b: &'a mut FunctionBuilder<'b>,
}

impl Expansion<'_, '_> {
    fn lower(&mut self, prog: &Prog, args: &[Value]) -> Result<Vec<Value>, String> {
        let mut vals: Vec<Value> = Vec::with_capacity(prog.ops.len());
        let mut open: Vec<ClifGuard> = Vec::new();
        for index in 0..prog.ops.len() {
            while let Some(guard) = open.pop_if(|g| g.end == index) {
                self.close_guard(&guard, &mut vals);
            }
            let op = prog.ops[index];
            if let Op::Guard(cond, len) = op {
                let end = index + 1 + len as usize;
                let escaped = escaped_values(prog, index + 1, end);
                let then_block = self.b.create_block();
                let join_block = self.b.create_block();
                let mut skip_args = Vec::with_capacity(escaped.len());
                for &v_idx in &escaped {
                    let ty = clif_ty(prog.tys[v_idx]);
                    self.b.append_block_param(join_block, ty);
                    skip_args.push(BlockArg::Value(self.dummy_value(ty)));
                }
                self.b.ins().brif(
                    vals[cond.0 as usize],
                    then_block,
                    &[],
                    join_block,
                    &skip_args,
                );
                self.b.seal_block(then_block);
                self.b.switch_to_block(then_block);
                open.push(ClifGuard {
                    end,
                    join_block,
                    escaped,
                });
                vals.push(vals[cond.0 as usize]);
                continue;
            }
            let val = self.lower_math_op(prog, index, op, &vals, args)?;
            vals.push(val);
        }
        while let Some(guard) = open.pop() {
            self.close_guard(&guard, &mut vals);
        }
        Ok(prog.outputs.iter().map(|v| vals[v.0 as usize]).collect())
    }

    fn close_guard(&mut self, guard: &ClifGuard, vals: &mut [Value]) {
        let jump_args: Vec<BlockArg> = guard
            .escaped
            .iter()
            .map(|&v_idx| BlockArg::Value(vals[v_idx]))
            .collect();
        self.b.ins().jump(guard.join_block, &jump_args);
        self.b.seal_block(guard.join_block);
        self.b.switch_to_block(guard.join_block);
        let params: Vec<Value> = self.b.block_params(guard.join_block).to_vec();
        for (&v_idx, param) in guard.escaped.iter().zip(params) {
            vals[v_idx] = param;
        }
    }

    fn dummy_value(&mut self, ty: types::Type) -> Value {
        if ty == types::F32 {
            self.b.ins().f32const(0.0)
        } else if ty == types::F64 {
            self.b.ins().f64const(0.0)
        } else {
            self.b.ins().iconst(ty, 0)
        }
    }

    fn lower_math_op(
        &mut self,
        prog: &Prog,
        index: usize,
        op: Op,
        vals: &[Value],
        args: &[Value],
    ) -> Result<Value, String> {
        let ty = prog.tys[index];
        let cty = clif_ty(ty);
        let v = |id: V| vals[id.0 as usize];
        let val = match op {
            Op::Input(n) => args[n as usize],
            Op::ConstFloat(bits) => match ty {
                MathTy::F32 => self.b.ins().f32const(f32::from_bits(bits as u32)),
                _ => self.b.ins().f64const(f64::from_bits(bits)),
            },
            Op::ConstInt(bits) => match ty {
                MathTy::U64 => self.b.ins().iconst(types::I64, bits.cast_signed()),
                _ => self
                    .b
                    .ins()
                    .iconst(types::I32, i64::from((bits as u32).cast_signed())),
            },
            Op::Add(a, b) if ty.is_float() => self.b.ins().fadd(v(a), v(b)),
            Op::Add(a, b) => self.b.ins().iadd(v(a), v(b)),
            Op::Sub(a, b) if ty.is_float() => self.b.ins().fsub(v(a), v(b)),
            Op::Sub(a, b) => self.b.ins().isub(v(a), v(b)),
            Op::Mul(a, b) => self.b.ins().fmul(v(a), v(b)),
            Op::MulLo(a, b) => self.b.ins().imul(v(a), v(b)),
            Op::MulHi(a, b) => self.b.ins().umulhi(v(a), v(b)),
            Op::Div(a, b) => self.b.ins().fdiv(v(a), v(b)),
            Op::Fma(a, b, c) => self.b.ins().fma(v(a), v(b), v(c)),
            Op::Neg(a) if ty.is_float() => self.b.ins().fneg(v(a)),
            Op::Neg(a) => self.b.ins().ineg(v(a)),
            Op::Abs(a) if ty.is_float() => self.b.ins().fabs(v(a)),
            Op::Abs(a) => self.b.ins().iabs(v(a)),
            Op::Sqrt(a) => self.b.ins().sqrt(v(a)),
            Op::RoundEven(a) => self.b.ins().nearest(v(a)),
            Op::And(a, b) => self.b.ins().band(v(a), v(b)),
            Op::Or(a, b) => self.b.ins().bor(v(a), v(b)),
            Op::Xor(a, b) => self.b.ins().bxor(v(a), v(b)),
            Op::Not(a) if ty == MathTy::Bool => {
                let one = self.b.ins().iconst(types::I8, 1);
                self.b.ins().bxor(v(a), one)
            }
            Op::Not(a) => self.b.ins().bnot(v(a)),
            Op::Shl(a, count) => {
                let bits = if ty == MathTy::U64 { 64 } else { 32 };
                let cnt = v(count);
                let ok = self.b.ins().icmp_imm_u(IntCC::UnsignedLessThan, cnt, bits);
                let shift_cnt = if ty == MathTy::U64 {
                    self.b.ins().uextend(types::I64, cnt)
                } else {
                    cnt
                };
                let shifted = self.b.ins().ishl(v(a), shift_cnt);
                let zero = self.b.ins().iconst(cty, 0);
                self.b.ins().select(ok, shifted, zero)
            }
            Op::Shr(a, count) => {
                let bits = if ty == MathTy::U64 { 64 } else { 32 };
                let cnt = v(count);
                let ok = self.b.ins().icmp_imm_u(IntCC::UnsignedLessThan, cnt, bits);
                if ty == MathTy::I32 {
                    let c31 = self.b.ins().iconst(types::I32, 31);
                    let clamped = self.b.ins().select(ok, cnt, c31);
                    self.b.ins().sshr(v(a), clamped)
                } else {
                    let shift_cnt = if ty == MathTy::U64 {
                        self.b.ins().uextend(types::I64, cnt)
                    } else {
                        cnt
                    };
                    let shifted = self.b.ins().ushr(v(a), shift_cnt);
                    let zero = self.b.ins().iconst(cty, 0);
                    self.b.ins().select(ok, shifted, zero)
                }
            }
            Op::Cmp(cmp, a, b) => {
                let op_ty = prog.ty(a);
                if op_ty.is_float() {
                    let cc = match cmp {
                        Cmp::Eq => FloatCC::Equal,
                        Cmp::Ne => FloatCC::NotEqual,
                        Cmp::Lt => FloatCC::LessThan,
                        Cmp::Le => FloatCC::LessThanOrEqual,
                        Cmp::Gt => FloatCC::GreaterThan,
                        Cmp::Ge => FloatCC::GreaterThanOrEqual,
                    };
                    self.b.ins().fcmp(cc, v(a), v(b))
                } else {
                    let signed = op_ty == MathTy::I32;
                    let cc = match (cmp, signed) {
                        (Cmp::Eq, _) => IntCC::Equal,
                        (Cmp::Ne, _) => IntCC::NotEqual,
                        (Cmp::Lt, true) => IntCC::SignedLessThan,
                        (Cmp::Le, true) => IntCC::SignedLessThanOrEqual,
                        (Cmp::Gt, true) => IntCC::SignedGreaterThan,
                        (Cmp::Ge, true) => IntCC::SignedGreaterThanOrEqual,
                        (Cmp::Lt, false) => IntCC::UnsignedLessThan,
                        (Cmp::Le, false) => IntCC::UnsignedLessThanOrEqual,
                        (Cmp::Gt, false) => IntCC::UnsignedGreaterThan,
                        (Cmp::Ge, false) => IntCC::UnsignedGreaterThanOrEqual,
                    };
                    self.b.ins().icmp(cc, v(a), v(b))
                }
            }
            Op::Select(c, a, b) => self.b.ins().select(v(c), v(a), v(b)),
            Op::Convert(a, to) => {
                let from = prog.ty(a);
                let val = v(a);
                match (from, to) {
                    (MathTy::F32 | MathTy::F64, MathTy::I32) => {
                        let rounded = self.b.ins().nearest(val);
                        self.b.ins().fcvt_to_sint_sat(types::I32, rounded)
                    }
                    (MathTy::I32, MathTy::F32 | MathTy::F64) => {
                        self.b.ins().fcvt_from_sint(cty, val)
                    }
                    (MathTy::U32, MathTy::F64) => self.b.ins().fcvt_from_uint(types::F64, val),
                    (MathTy::F32, MathTy::F64) => self.b.ins().fpromote(types::F64, val),
                    (MathTy::F64, MathTy::F32) => self.b.ins().fdemote(types::F32, val),
                    (MathTy::U32, MathTy::U64) => self.b.ins().uextend(types::I64, val),
                    (MathTy::I32, MathTy::U64) => self.b.ins().sextend(types::I64, val),
                    (MathTy::U64, MathTy::U32 | MathTy::I32) => {
                        self.b.ins().ireduce(types::I32, val)
                    }
                    (from, to) => {
                        return Err(format!("unsupported math conversion {from:?} to {to:?}"));
                    }
                }
            }
            Op::Bitcast(a, _) => {
                let from = prog.ty(a);
                if clif_ty(from) == cty {
                    v(a)
                } else {
                    self.b.ins().bitcast(cty, MemFlagsData::new(), v(a))
                }
            }
            Op::Guard(..) => return Err("guard op in math op lowering".to_owned()),
        };
        Ok(val)
    }
}

struct ClifGuard {
    end: usize,
    join_block: Block,
    escaped: Vec<usize>,
}

const fn clif_ty(ty: MathTy) -> types::Type {
    match ty {
        MathTy::F32 => types::F32,
        MathTy::F64 => types::F64,
        MathTy::U32 | MathTy::I32 => types::I32,
        MathTy::U64 => types::I64,
        MathTy::Bool => types::I8,
    }
}

fn op_operands(op: &Op) -> Vec<V> {
    match *op {
        Op::Input(_) | Op::ConstFloat(_) | Op::ConstInt(_) => Vec::new(),
        Op::Neg(a)
        | Op::Abs(a)
        | Op::Sqrt(a)
        | Op::RoundEven(a)
        | Op::Not(a)
        | Op::Convert(a, _)
        | Op::Bitcast(a, _)
        | Op::Guard(a, _) => vec![a],
        Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::Mul(a, b)
        | Op::Div(a, b)
        | Op::MulLo(a, b)
        | Op::MulHi(a, b)
        | Op::And(a, b)
        | Op::Or(a, b)
        | Op::Xor(a, b)
        | Op::Shl(a, b)
        | Op::Shr(a, b)
        | Op::Cmp(_, a, b) => vec![a, b],
        Op::Fma(a, b, c) | Op::Select(a, b, c) => vec![a, b, c],
    }
}

fn escaped_values(prog: &Prog, first: usize, end: usize) -> Vec<usize> {
    (first..end)
        .filter(|&index| {
            if matches!(prog.ops[index], Op::Guard(..)) {
                return false;
            }
            let v = V(u32::try_from(index).unwrap_or(u32::MAX));
            prog.outputs.contains(&v)
                || prog.ops[end..]
                    .iter()
                    .any(|op| op_operands(op).contains(&v))
        })
        .collect()
}
