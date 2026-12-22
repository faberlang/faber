//! An expansion from `radix-kir-math` as PTX: one operation, one instruction.
//!
//! The program is exactly rounded throughout (`add.rn`, `fma.rn`, `div.rn`,
//! `sqrt.rn`), so `ptxas` cannot contract it, and no instruction carries
//! `.ftz`, so subnormals are kept at every tier. [`lines`] prints a program on
//! its own, with fresh register names, so a test can run the printed text;
//! [`KernelPrinter::expansion`] prints it inside a kernel, on that kernel's
//! registers.

use crate::kernel::KernelPrinter;
use crate::types::{Ty, Value, double_literal, float_literal};
use radix_kir_math::ir::{Cmp, Op, Prog, Ty as MathTy};

fn ty_of(ty: MathTy) -> Ty {
    match ty {
        MathTy::F32 => Ty::F32,
        MathTy::F64 => Ty::F64,
        MathTy::U32 => Ty::U32,
        MathTy::I32 => Ty::I32,
        MathTy::U64 => Ty::U64,
        MathTy::Bool => Ty::Bool,
    }
}

/// The bit-type suffix of a logic or move instruction on `ty`.
fn bits(ty: Ty) -> &'static str {
    if matches!(ty, Ty::U64 | Ty::F64) {
        "b64"
    } else {
        "b32"
    }
}

/// The PTX text of one operation whose result is `out`, given its operands'
/// registers and types.
fn instruction(prog: &Prog, index: usize, regs: &[Value], out: &Value) -> String {
    let ty = out.ty;
    let reg = |v: radix_kir_math::V| regs[v.0 as usize].reg.as_str();
    let ty_in = |v: radix_kir_math::V| regs[v.0 as usize].ty;
    let o = out.reg.as_str();
    let sfx = ty.suffix();
    match prog.ops[index] {
        Op::Input(_) => unreachable!("inputs are the caller's registers"),
        Op::ConstFloat(bits) => match ty {
            Ty::F32 => format!(
                "mov.f32 {o}, {};",
                float_literal(f32::from_bits(bits as u32))
            ),
            _ => format!("mov.f64 {o}, {};", double_literal(f64::from_bits(bits))),
        },
        Op::ConstInt(bits) => match ty {
            Ty::U64 => format!("mov.u64 {o}, {bits};"),
            Ty::I32 => format!("mov.s32 {o}, {};", (bits as u32).cast_signed()),
            _ => format!("mov.u32 {o}, {};", bits as u32),
        },
        Op::Add(a, b) if ty.is_float() => format!("add.rn.{sfx} {o}, {}, {};", reg(a), reg(b)),
        Op::Sub(a, b) if ty.is_float() => format!("sub.rn.{sfx} {o}, {}, {};", reg(a), reg(b)),
        Op::Add(a, b) => format!("add.{sfx} {o}, {}, {};", reg(a), reg(b)),
        Op::Sub(a, b) => format!("sub.{sfx} {o}, {}, {};", reg(a), reg(b)),
        Op::Mul(a, b) => format!("mul.rn.{sfx} {o}, {}, {};", reg(a), reg(b)),
        Op::Div(a, b) => format!("div.rn.{sfx} {o}, {}, {};", reg(a), reg(b)),
        Op::Fma(a, b, c) => format!("fma.rn.{sfx} {o}, {}, {}, {};", reg(a), reg(b), reg(c)),
        Op::Neg(a) => format!("neg.{sfx} {o}, {};", reg(a)),
        Op::Abs(a) => format!("abs.{sfx} {o}, {};", reg(a)),
        Op::Sqrt(a) => format!("sqrt.rn.{sfx} {o}, {};", reg(a)),
        Op::RoundEven(a) => format!("cvt.rni.{sfx}.{sfx} {o}, {};", reg(a)),
        Op::MulLo(a, b) => format!("mul.lo.{sfx} {o}, {}, {};", reg(a), reg(b)),
        Op::MulHi(a, b) => format!("mul.hi.{sfx} {o}, {}, {};", reg(a), reg(b)),
        Op::And(a, b) if ty == Ty::Bool => format!("and.pred {o}, {}, {};", reg(a), reg(b)),
        Op::Or(a, b) if ty == Ty::Bool => format!("or.pred {o}, {}, {};", reg(a), reg(b)),
        Op::Xor(a, b) if ty == Ty::Bool => format!("xor.pred {o}, {}, {};", reg(a), reg(b)),
        Op::And(a, b) => format!("and.{} {o}, {}, {};", bits(ty), reg(a), reg(b)),
        Op::Or(a, b) => format!("or.{} {o}, {}, {};", bits(ty), reg(a), reg(b)),
        Op::Xor(a, b) => format!("xor.{} {o}, {}, {};", bits(ty), reg(a), reg(b)),
        Op::Not(a) if ty == Ty::Bool => format!("not.pred {o}, {};", reg(a)),
        Op::Not(a) => format!("not.{} {o}, {};", bits(ty), reg(a)),
        Op::Shl(a, n) => format!("shl.{} {o}, {}, {};", bits(ty), reg(a), reg(n)),
        Op::Shr(a, n) => format!("shr.{sfx} {o}, {}, {};", reg(a), reg(n)),
        Op::Cmp(op, a, b) => {
            let a_ty = ty_in(a);
            let name = match (op, a_ty.is_float()) {
                (Cmp::Eq, _) => "eq",
                (Cmp::Ne, true) => "neu",
                (Cmp::Ne, false) => "ne",
                (Cmp::Lt, _) => "lt",
                (Cmp::Le, _) => "le",
                (Cmp::Gt, _) => "gt",
                (Cmp::Ge, _) => "ge",
            };
            format!("setp.{name}.{} {o}, {}, {};", a_ty.suffix(), reg(a), reg(b))
        }
        // PTX has no `selp` on predicates: `b ^ (c & (a ^ b))`.
        Op::Select(c, a, b) if ty == Ty::Bool => format!(
            "xor.pred {o}, {a}, {b};\nand.pred {o}, {o}, {c};\nxor.pred {o}, {o}, {b};",
            a = reg(a),
            b = reg(b),
            c = reg(c)
        ),
        Op::Select(c, a, b) => format!("selp.{sfx} {o}, {}, {}, {};", reg(a), reg(b), reg(c)),
        Op::Convert(a, _) => {
            let from = ty_in(a);
            match (from, ty) {
                (Ty::F32 | Ty::F64, Ty::I32) => {
                    format!("cvt.rni.s32.{} {o}, {};", from.suffix(), reg(a))
                }
                (Ty::I32, Ty::F32) => format!("cvt.rn.f32.s32 {o}, {};", reg(a)),
                (Ty::I32, Ty::F64) => format!("cvt.rn.f64.s32 {o}, {};", reg(a)),
                (Ty::U32, Ty::F64) => format!("cvt.rn.f64.u32 {o}, {};", reg(a)),
                (Ty::F32, Ty::F64) => format!("cvt.f64.f32 {o}, {};", reg(a)),
                (Ty::F64, Ty::F32) => format!("cvt.rn.f32.f64 {o}, {};", reg(a)),
                (Ty::U32, Ty::U64) => format!("cvt.u64.u32 {o}, {};", reg(a)),
                (Ty::I32, Ty::U64) => format!("cvt.s64.s32 {o}, {};", reg(a)),
                (Ty::U64, Ty::U32 | Ty::I32) => format!("cvt.u32.u64 {o}, {};", reg(a)),
                (from, to) => unreachable!("no conversion {from:?} to {to:?}"),
            }
        }
        Op::Bitcast(a, _) => format!("mov.{} {o}, {};", bits(ty), reg(a)),
        Op::Guard(..) => unreachable!("a guard prints as a branch"),
    }
}

/// Lower `prog` onto `inputs`, allocating each result with `fresh` and
/// emitting each instruction with `line`. Returns the output values.
fn lower(
    prog: &Prog,
    inputs: &[Value],
    fresh: &mut dyn FnMut(Ty) -> Value,
    label: &mut dyn FnMut() -> String,
    line: &mut dyn FnMut(String),
) -> Vec<Value> {
    assert_eq!(inputs.len(), prog.inputs.len());
    let mut regs: Vec<Value> = Vec::with_capacity(prog.ops.len());
    // The labels that close open guard blocks: (index of the first operation
    // after the block, label).
    let mut open: Vec<(usize, String)> = Vec::new();
    for (index, op) in prog.ops.iter().enumerate() {
        while let Some(position) = open.iter().position(|(end, _)| *end == index) {
            let (_, name) = open.remove(position);
            line(format!("{name}:"));
        }
        let ty = ty_of(prog.tys[index]);
        let value = match op {
            Op::Guard(cond, len) => {
                let name = label();
                line(format!("@!{} bra {name};", regs[cond.0 as usize].reg));
                open.push((index + 1 + *len as usize, name));
                // A placeholder that nothing reads.
                Value::new(regs[cond.0 as usize].reg.clone(), Ty::Bool)
            }
            Op::Input(n) => inputs[*n as usize].clone(),
            // A word cast between signedness, or a bitcast within one class,
            // is the same register under another type.
            Op::Bitcast(a, _) if regs[a.0 as usize].ty.class() == ty.class() => {
                Value::new(regs[a.0 as usize].reg.clone(), ty)
            }
            _ => {
                let out = fresh(ty);
                for text in instruction(prog, index, &regs, &out).split('\n') {
                    line(text.to_owned());
                }
                out
            }
        };
        regs.push(value);
    }
    for (_, name) in open {
        line(format!("{name}:"));
    }
    prog.outputs
        .iter()
        .map(|v| regs[v.0 as usize].clone())
        .collect()
}

/// The text of `prog` on its own: inputs are `%f1`, `%f2`, ... (or the
/// register class of their type), and every result is a fresh register. The
/// second value is the output registers, in order, with their types. For tests.
pub fn lines(prog: &Prog) -> (Vec<String>, Vec<(String, MathTy)>) {
    let mut counts = [0u32; 6];
    let mut name = move |ty: Ty| -> Value {
        let class = ty.class();
        counts[class.index()] += 1;
        Value::new(format!("{}{}", class.prefix(), counts[class.index()]), ty)
    };
    let inputs: Vec<Value> = prog.inputs.iter().map(|ty| name(ty_of(*ty))).collect();
    let mut text = Vec::new();
    let mut labels = 0;
    let outputs = lower(
        prog,
        &inputs,
        &mut name,
        &mut || {
            labels += 1;
            format!("$L_expand{labels}")
        },
        &mut |l| text.push(l),
    );
    let outputs = outputs
        .into_iter()
        .zip(prog.output_tys())
        .map(|(value, ty)| (value.reg, ty))
        .collect();
    (text, outputs)
}

impl KernelPrinter<'_> {
    /// Print `prog` in this kernel on `inputs`; its results are fresh registers.
    pub(crate) fn expansion(&mut self, prog: &Prog, inputs: &[Value]) -> Vec<Value> {
        let mut text = Vec::new();
        // Allocate through the kernel so names never collide with its own.
        // Labels are the kernel's, so two expansions never share one.
        let guards = prog
            .ops
            .iter()
            .filter(|op| matches!(op, Op::Guard(..)))
            .count();
        let mut labels: Vec<String> = (0..guards).map(|_| self.label()).collect();
        labels.reverse();
        let outputs = lower(
            prog,
            inputs,
            &mut |ty| self.fresh(ty),
            &mut || labels.pop().expect("one label per guard"),
            &mut |l| text.push(l),
        );
        for instruction in text {
            self.line(instruction);
        }
        outputs
    }
}
