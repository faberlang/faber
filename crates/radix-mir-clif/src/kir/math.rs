//! `Math` for the Cranelift KIR printer.
//!
//! `abs`, `floor`, `ceil`, `trunc` and `sqrt` are instructions. At
//! `KernelTier::Default`, covered transcendentals (`f32` and the covered `f64`
//! functions) lower through `radix-kir-math` expansions; uncovered `f64`
//! functions and `fmod`/`hypot` call `libm`. Under `Relaxed` and `Unsafe`,
//! `rsqrt` is `1 / sqrt` and transcendentals call the platform `libm`.

use super::internal;
use super::lane::Lane;
use super::values::Val;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{AbiParam, Block, BlockArg, InstBuilder, MemFlagsData, Value, types};
use cranelift_module::{Linkage, Module};
use radix_kir::KernelTier;
use radix_kir::ir::MathFn;
use radix_kir::printer::PrintError;
use radix_kir::types::ScalarType;
use radix_kir_math::Function;
use radix_kir_math::ir::{Cmp, Op, Prog, Ty as MathTy, V};

/// Addresses of the libm functions a kernel body may import.
pub(super) fn libm_symbols() -> Vec<(&'static str, *const u8)> {
    unsafe extern "C" {
        fn exp(x: f64) -> f64;
        fn exp2(x: f64) -> f64;
        fn log(x: f64) -> f64;
        fn log2(x: f64) -> f64;
        fn sin(x: f64) -> f64;
        fn cos(x: f64) -> f64;
        fn tanh(x: f64) -> f64;
        fn pow(x: f64, y: f64) -> f64;
        fn fmod(x: f64, y: f64) -> f64;
        fn atan2(y: f64, x: f64) -> f64;
        fn erf(x: f64) -> f64;
        fn expf(x: f32) -> f32;
        fn exp2f(x: f32) -> f32;
        fn logf(x: f32) -> f32;
        fn log2f(x: f32) -> f32;
        fn sinf(x: f32) -> f32;
        fn cosf(x: f32) -> f32;
        fn tanhf(x: f32) -> f32;
        fn powf(x: f32, y: f32) -> f32;
        fn fmodf(x: f32, y: f32) -> f32;
        fn atan2f(y: f32, x: f32) -> f32;
        fn erff(x: f32) -> f32;
    }
    vec![
        ("exp", exp as *const u8),
        ("exp2", exp2 as *const u8),
        ("log", log as *const u8),
        ("log2", log2 as *const u8),
        ("sin", sin as *const u8),
        ("cos", cos as *const u8),
        ("tanh", tanh as *const u8),
        ("pow", pow as *const u8),
        ("fmod", fmod as *const u8),
        ("atan2", atan2 as *const u8),
        ("erf", erf as *const u8),
        ("expf", expf as *const u8),
        ("exp2f", exp2f as *const u8),
        ("logf", logf as *const u8),
        ("log2f", log2f as *const u8),
        ("sinf", sinf as *const u8),
        ("cosf", cosf as *const u8),
        ("tanhf", tanhf as *const u8),
        ("powf", powf as *const u8),
        ("fmodf", fmodf as *const u8),
        ("atan2f", atan2f as *const u8),
        ("erff", erff as *const u8),
    ]
}

fn expansion_of(func: MathFn) -> Option<Function> {
    match func {
        MathFn::Exp => Some(Function::Exp),
        MathFn::Exp2 => Some(Function::Exp2),
        MathFn::Log => Some(Function::Log),
        MathFn::Log2 => Some(Function::Log2),
        MathFn::Sin => Some(Function::Sin),
        MathFn::Cos => Some(Function::Cos),
        MathFn::Tanh => Some(Function::Tanh),
        MathFn::Erf => Some(Function::Erf),
        MathFn::Pow => Some(Function::Pow),
        MathFn::Rsqrt => Some(Function::Rsqrt),
        MathFn::Atan2 => Some(Function::Atan2),
        _ => None,
    }
}

impl Lane<'_, '_> {
    pub fn math(&mut self, func: MathFn, args: &[Val]) -> Result<Val, PrintError> {
        let Some(ty) = args.first().and_then(Val::scalar_type) else {
            return Err(internal("math on a value that is not a scalar"));
        };
        let x = args[0].one();
        let single = ty == ScalarType::F32;

        if self.program.tier == KernelTier::Default
            && let Some(function) = expansion_of(func)
        {
            let prog = if single {
                Some(function.expand_f32())
            } else {
                function.expand_f64()
            };
            if let Some(prog) = prog {
                let value = self.lower_expansion(&prog, args)?;
                return Ok(Val::scalar(ty, value));
            }
        }

        let value = match func {
            MathFn::Abs => self.b.ins().fabs(x),
            MathFn::Floor => self.b.ins().floor(x),
            MathFn::Ceil => self.b.ins().ceil(x),
            MathFn::Trunc => self.b.ins().trunc(x),
            MathFn::Sqrt => self.b.ins().sqrt(x),
            MathFn::Rsqrt => {
                let root = self.b.ins().sqrt(x);
                let one = if single {
                    self.b.ins().f32const(1.0)
                } else {
                    self.b.ins().f64const(1.0)
                };
                self.b.ins().fdiv(one, root)
            }
            MathFn::Exp => self.libm_call("exp", single, &[x]),
            MathFn::Exp2 => self.libm_call("exp2", single, &[x]),
            MathFn::Log => self.libm_call("log", single, &[x]),
            MathFn::Log2 => self.libm_call("log2", single, &[x]),
            MathFn::Sin => self.libm_call("sin", single, &[x]),
            MathFn::Cos => self.libm_call("cos", single, &[x]),
            MathFn::Tanh => self.libm_call("tanh", single, &[x]),
            MathFn::Pow => self.libm_call("pow", single, &[x, args[1].one()]),
            MathFn::Fmod => self.libm_call("fmod", single, &[x, args[1].one()]),
            MathFn::Atan2 => self.libm_call("atan2", single, &[x, args[1].one()]),
            MathFn::Hypot => self.libm_call("hypot", single, &[x, args[1].one()]),
            MathFn::Erf => self.libm_call("erf", single, &[x]),
        };
        Ok(Val::scalar(ty, value))
    }

    fn lower_expansion(&mut self, prog: &Prog, args: &[Val]) -> Result<Value, PrintError> {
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
        Ok(vals[prog.outputs[0].0 as usize])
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
        args: &[Val],
    ) -> Result<Value, PrintError> {
        let ty = prog.tys[index];
        let cty = clif_ty(ty);
        let v = |id: V| vals[id.0 as usize];
        let val = match op {
            Op::Input(n) => args[n as usize].one(),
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
                        return Err(internal(format!(
                            "unsupported math conversion {from:?} to {to:?}"
                        )));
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
            Op::Guard(..) => return Err(internal("guard op in math op lowering")),
        };
        Ok(val)
    }

    fn libm_call(&mut self, name: &str, single: bool, args: &[Value]) -> Value {
        let symbol = if single {
            format!("{name}f")
        } else {
            name.to_owned()
        };
        let reference = if let Some(reference) = self.libm.get(&symbol) {
            *reference
        } else {
            let ty = if single { types::F32 } else { types::F64 };
            let mut signature = self.module.make_signature();
            for _ in args {
                signature.params.push(AbiParam::new(ty));
            }
            signature.returns.push(AbiParam::new(ty));
            let id = self
                .module
                .declare_function(&symbol, Linkage::Import, &signature)
                .expect("a libm import has one signature");
            let reference = self.module.declare_func_in_func(id, self.b.func);
            self.libm.insert(symbol, reference);
            reference
        };
        let call = self.b.ins().call(reference, args);
        self.b.inst_results(call)[0]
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
