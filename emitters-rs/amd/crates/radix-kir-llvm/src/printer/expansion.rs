//! The transcendentals as exactly rounded straight-line LLVM IR, so the AMDGCN printer links no
//! `ROCm` device library for them.
//!
//! A function with an expansion in `radix-kir-math` prints as one `internal` helper function per
//! module (`@kir.math.<function>.<type>`), the expansion's operations one to one: `fadd`, `fmul`,
//! `fdiv`, `llvm.fma`, `llvm.sqrt` and the integer bit operations. No instruction carries a
//! fast-math flag, so nothing contracts, and the kernels' `denormal-fp-math-f32=ieee,ieee`
//! attribute keeps subnormals. The result is the bits the reference evaluator
//! (`radix_kir_math::eval`) produces, at every kernel tier: a tier that permits approximation
//! does not require it.
//!
//! A block the expansion guards (the Payne-Hanek reduction of `sin` and `cos` for a large
//! argument) is a branch around the block, so a lane with a small argument skips it. A value
//! defined inside the block that is read after it (only through a select on the same condition)
//! leaves the block through a phi.
//!
//! `f64` has expansions for `exp`, `exp2`, `log`, `log2`, `rsqrt`, `sin` and `cos`; the other `f64`
//! functions still call ocml.

use super::{
    BTreeSet, Helper, KernelPrinter, MathFn, PrintError, Ty, double_literal, internal, not_yet,
};
use radix_kir_math::Function;
use radix_kir_math::ir::{Cmp, Op, Prog, Ty as MathTy, V};

/// The expansion `func` has, if any.
pub(super) fn function_of(func: MathFn) -> Option<Function> {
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

/// The expansion program of `function` on `ty`, if there is one.
pub(super) fn program(function: Function, ty: Ty) -> Option<Prog> {
    match ty {
        Ty::F32 => Some(function.expand_f32()),
        Ty::F64 => function.expand_f64(),
        _ => None,
    }
}

/// The helper's symbol.
pub(super) fn symbol(function: Function, ty: Ty) -> String {
    format!("@kir.math.{}.{}", function.name(), ty.name())
}

/// The low 32 bits of an expansion constant's bit pattern.
#[allow(
    clippy::cast_possible_truncation,
    reason = "an f32 or word constant is held in the low word"
)]
fn low_word(bits: u64) -> u32 {
    bits as u32
}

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

fn llvm(ty: MathTy) -> &'static str {
    ty_of(ty).llvm()
}

/// The operands of `op`.
fn operands(op: &Op) -> Vec<V> {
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

/// The `declare` lines the helper for `prog` needs.
pub(super) fn declarations(prog: &Prog) -> Vec<String> {
    let mut out = BTreeSet::new();
    for (index, op) in prog.ops.iter().enumerate() {
        let ty = prog.tys[index];
        let (t, n) = (llvm(ty), ty_of(ty).name());
        match op {
            Op::Fma(..) => {
                out.insert(format!("declare {t} @llvm.fma.{n}({t}, {t}, {t})"));
            }
            Op::Abs(_) => {
                out.insert(format!("declare {t} @llvm.fabs.{n}({t})"));
            }
            Op::Sqrt(_) => {
                out.insert(format!("declare {t} @llvm.sqrt.{n}({t})"));
            }
            Op::RoundEven(_) => {
                out.insert(format!("declare {t} @llvm.roundeven.{n}({t})"));
            }
            Op::Convert(a, MathTy::I32) if prog.ty(*a).is_float() => {
                let from = ty_of(prog.ty(*a));
                out.insert(format!(
                    "declare {0} @llvm.roundeven.{1}({0})",
                    from.llvm(),
                    from.name()
                ));
                out.insert(format!(
                    "declare i32 @llvm.fptosi.sat.i32.{}({})",
                    from.name(),
                    from.llvm()
                ));
            }
            _ => {}
        }
    }
    out.into_iter().collect()
}

/// The text of the helper function for `prog`, named `name`, with `attributes` after its
/// parameters.
pub(super) fn function_text(
    prog: &Prog,
    name: &str,
    attributes: &str,
) -> Result<String, PrintError> {
    let mut lines = Lowering::new(prog);
    lines.lower()?;
    let ret = prog.outputs[0];
    let ret_ty = llvm(prog.ty(ret));
    let params = prog
        .inputs
        .iter()
        .enumerate()
        .map(|(n, ty)| format!("{} %a{n}", llvm(*ty)))
        .collect::<Vec<_>>()
        .join(", ");
    let mut text =
        format!("define internal {ret_ty} {name}({params}){attributes} alwaysinline {{\nentry:\n");
    for line in &lines.text {
        text.push_str("  ");
        text.push_str(line);
        text.push('\n');
    }
    text.push_str("  ret ");
    text.push_str(ret_ty);
    text.push(' ');
    text.push_str(&lines.regs[ret.0 as usize]);
    text.push_str("\n}\n");
    Ok(text)
}

/// One open guard block.
struct Guard {
    /// The index of the first operation after the block.
    end: usize,
    /// The index of the first operation in the block.
    first: usize,
    /// The block the guard was evaluated in, and the block of the guarded code.
    before: String,
    join: String,
}

struct Lowering<'a> {
    prog: &'a Prog,
    /// Each operation's result: a register, or a literal for a constant.
    regs: Vec<String>,
    text: Vec<String>,
    /// The label of the basic block being written.
    block: String,
    labels: u32,
}

impl<'a> Lowering<'a> {
    fn new(prog: &'a Prog) -> Self {
        Self {
            prog,
            regs: Vec::with_capacity(prog.ops.len()),
            text: Vec::new(),
            block: "entry".to_owned(),
            labels: 0,
        }
    }

    fn reg(&self, v: V) -> &str {
        &self.regs[v.0 as usize]
    }

    fn lower(&mut self) -> Result<(), PrintError> {
        let mut open: Vec<Guard> = Vec::new();
        for index in 0..self.prog.ops.len() {
            while let Some(guard) = open.pop_if(|guard| guard.end == index) {
                self.close(&guard);
            }
            let op = self.prog.ops[index];
            if let Op::Guard(cond, len) = op {
                self.labels += 1;
                let (body, join) = (
                    format!("guard{}", self.labels),
                    format!("guard{}.end", self.labels),
                );
                let before = self.block.clone();
                self.text.push(format!(
                    "br i1 {}, label %{body}, label %{join}",
                    self.reg(cond)
                ));
                self.text.push(format!("{body}:"));
                self.block.clone_from(&body);
                open.push(Guard {
                    end: index + 1 + len as usize,
                    first: index + 1,
                    before,
                    join,
                });
                // A placeholder nothing reads.
                self.regs.push(self.reg(cond).to_owned());
                continue;
            }
            let reg = self.operation(index, op)?;
            self.regs.push(reg);
        }
        while let Some(guard) = open.pop() {
            self.close(&guard);
        }
        Ok(())
    }

    /// Close `guard`: branch to its join block, and merge each value the block defines that is
    /// read after it.
    fn close(&mut self, guard: &Guard) {
        let inside = std::mem::replace(&mut self.block, guard.join.clone());
        self.text.push(format!("br label %{}", guard.join));
        self.text.push(format!("{}:", guard.join));
        for index in guard.first..guard.end {
            if matches!(self.prog.ops[index], Op::Guard(..)) || !self.read_after(index, guard.end) {
                continue;
            }
            // A constant is its own literal; only a register needs merging.
            if !self.regs[index].starts_with('%') {
                continue;
            }
            let ty = llvm(self.prog.tys[index]);
            let merged = format!("%v{index}.merged{}", guard.end);
            self.text.push(format!(
                "{merged} = phi {ty} [ {}, %{inside} ], [ undef, %{} ]",
                self.regs[index], guard.before
            ));
            self.regs[index] = merged;
        }
    }

    /// Whether operation `index` is read at or after `end`, or is an output.
    fn read_after(&self, index: usize, end: usize) -> bool {
        let v = V(u32::try_from(index).unwrap_or(u32::MAX));
        self.prog.outputs.contains(&v)
            || self.prog.ops[end..]
                .iter()
                .any(|op| operands(op).contains(&v))
    }

    /// The result register or literal of operation `index`, writing its instructions.
    fn operation(&mut self, index: usize, op: Op) -> Result<String, PrintError> {
        let ty = self.prog.tys[index];
        let ty_text = llvm(ty);
        let name = format!("%v{index}");
        let float = ty.is_float();
        let ty_name = ty_of(ty).name();
        let reg = |lowering: &Self, v: V| lowering.reg(v).to_owned();
        let simple = |lowering: &mut Self, text: String| -> Result<String, PrintError> {
            lowering.text.push(format!("{name} = {text}"));
            Ok(name.clone())
        };
        match op {
            Op::Input(k) => Ok(format!("%a{k}")),
            Op::ConstFloat(bits) => Ok(match ty {
                MathTy::F32 => double_literal(f64::from(f32::from_bits(low_word(bits)))),
                _ => double_literal(f64::from_bits(bits)),
            }),
            Op::ConstInt(bits) => Ok(match ty {
                MathTy::U64 => bits.cast_signed().to_string(),
                _ => low_word(bits).cast_signed().to_string(),
            }),
            Op::Add(a, b) => {
                let word = if float { "fadd" } else { "add" };
                let text = format!("{word} {ty_text} {}, {}", reg(self, a), reg(self, b));
                simple(self, text)
            }
            Op::Sub(a, b) => {
                let word = if float { "fsub" } else { "sub" };
                let text = format!("{word} {ty_text} {}, {}", reg(self, a), reg(self, b));
                simple(self, text)
            }
            Op::Mul(a, b) | Op::MulLo(a, b) => {
                let word = if float { "fmul" } else { "mul" };
                let text = format!("{word} {ty_text} {}, {}", reg(self, a), reg(self, b));
                simple(self, text)
            }
            Op::Div(a, b) => {
                let text = format!("fdiv {ty_text} {}, {}", reg(self, a), reg(self, b));
                simple(self, text)
            }
            Op::Fma(a, b, c) => {
                let text = format!(
                    "call {ty_text} @llvm.fma.{ty_name}({ty_text} {}, {ty_text} {}, {ty_text} {})",
                    reg(self, a),
                    reg(self, b),
                    reg(self, c)
                );
                simple(self, text)
            }
            Op::Neg(a) => {
                let text = format!("fneg {ty_text} {}", reg(self, a));
                simple(self, text)
            }
            Op::Abs(a) => {
                let text = format!(
                    "call {ty_text} @llvm.fabs.{ty_name}({ty_text} {})",
                    reg(self, a)
                );
                simple(self, text)
            }
            Op::Sqrt(a) => {
                let text = format!(
                    "call {ty_text} @llvm.sqrt.{ty_name}({ty_text} {})",
                    reg(self, a)
                );
                simple(self, text)
            }
            Op::RoundEven(a) => {
                let text = format!(
                    "call {ty_text} @llvm.roundeven.{ty_name}({ty_text} {})",
                    reg(self, a)
                );
                simple(self, text)
            }
            Op::MulHi(a, b) => {
                let (wide, bits, ext) = if ty == MathTy::U64 {
                    ("i128", 64, "zext")
                } else {
                    ("i64", 32, "zext")
                };
                let (a, b) = (reg(self, a), reg(self, b));
                self.text
                    .push(format!("{name}.a = {ext} {ty_text} {a} to {wide}"));
                self.text
                    .push(format!("{name}.b = {ext} {ty_text} {b} to {wide}"));
                self.text
                    .push(format!("{name}.p = mul {wide} {name}.a, {name}.b"));
                self.text
                    .push(format!("{name}.h = lshr {wide} {name}.p, {bits}"));
                self.text
                    .push(format!("{name} = trunc {wide} {name}.h to {ty_text}"));
                Ok(name)
            }
            Op::And(a, b) => {
                let text = format!("and {ty_text} {}, {}", reg(self, a), reg(self, b));
                simple(self, text)
            }
            Op::Or(a, b) => {
                let text = format!("or {ty_text} {}, {}", reg(self, a), reg(self, b));
                simple(self, text)
            }
            Op::Xor(a, b) => {
                let text = format!("xor {ty_text} {}, {}", reg(self, a), reg(self, b));
                simple(self, text)
            }
            Op::Not(a) => {
                let all = if ty == MathTy::Bool { "true" } else { "-1" };
                let text = format!("xor {ty_text} {}, {all}", reg(self, a));
                simple(self, text)
            }
            Op::Shl(a, count) | Op::Shr(a, count) => {
                let shl = matches!(op, Op::Shl(..));
                let bits = if ty == MathTy::U64 { 64 } else { 32 };
                let count = reg(self, count);
                // The count is a `U32`; a 64-bit value shifts by it widened.
                let count = if ty == MathTy::U64 {
                    self.text
                        .push(format!("{name}.n = zext i32 {count} to i64"));
                    format!("{name}.n")
                } else {
                    count
                };
                self.text
                    .push(format!("{name}.ok = icmp ult {ty_text} {count}, {bits}"));
                let (word, fill) = match (shl, ty) {
                    (true, _) => ("shl", "0"),
                    (false, MathTy::I32) => ("ashr", "31"),
                    (false, _) => ("lshr", "0"),
                };
                self.text.push(format!(
                    "{name}.c = select i1 {name}.ok, {ty_text} {count}, {ty_text} {fill}"
                ));
                let shifted = format!("{word} {ty_text} {}, {name}.c", reg(self, a));
                if ty == MathTy::I32 && !shl {
                    // An oversized count shifts by 31: the sign, which is the result.
                    return simple(self, shifted);
                }
                self.text.push(format!("{name}.s = {shifted}"));
                self.text.push(format!(
                    "{name} = select i1 {name}.ok, {ty_text} {name}.s, {ty_text} 0"
                ));
                Ok(name)
            }
            Op::Cmp(op, a, b) => {
                let operand = self.prog.ty(a);
                let float = operand.is_float();
                let signed = operand == MathTy::I32;
                let (word, predicate) = if float {
                    (
                        "fcmp",
                        match op {
                            Cmp::Eq => "oeq",
                            Cmp::Ne => "une",
                            Cmp::Lt => "olt",
                            Cmp::Le => "ole",
                            Cmp::Gt => "ogt",
                            Cmp::Ge => "oge",
                        },
                    )
                } else {
                    (
                        "icmp",
                        match (op, signed) {
                            (Cmp::Eq, _) => "eq",
                            (Cmp::Ne, _) => "ne",
                            (Cmp::Lt, true) => "slt",
                            (Cmp::Le, true) => "sle",
                            (Cmp::Gt, true) => "sgt",
                            (Cmp::Ge, true) => "sge",
                            (Cmp::Lt, false) => "ult",
                            (Cmp::Le, false) => "ule",
                            (Cmp::Gt, false) => "ugt",
                            (Cmp::Ge, false) => "uge",
                        },
                    )
                };
                let text = format!(
                    "{word} {predicate} {} {}, {}",
                    llvm(operand),
                    reg(self, a),
                    reg(self, b)
                );
                simple(self, text)
            }
            Op::Select(c, a, b) => {
                let text = format!(
                    "select i1 {}, {ty_text} {}, {ty_text} {}",
                    reg(self, c),
                    reg(self, a),
                    reg(self, b)
                );
                simple(self, text)
            }
            Op::Convert(a, to) => self.convert(&name, a, to),
            Op::Bitcast(a, to) => {
                let from = self.prog.ty(a);
                if llvm(from) == llvm(to) {
                    Ok(reg(self, a))
                } else {
                    let text = format!("bitcast {} {} to {}", llvm(from), reg(self, a), llvm(to));
                    simple(self, text)
                }
            }
            Op::Guard(..) => Err(internal("a guard inside an operation")),
        }
    }

    fn convert(&mut self, name: &str, a: V, to: MathTy) -> Result<String, PrintError> {
        let from = self.prog.ty(a);
        let value = self.reg(a).to_owned();
        let (f, t) = (llvm(from), llvm(to));
        let text = match (from, to) {
            (MathTy::F32 | MathTy::F64, MathTy::I32) => {
                let n = ty_of(from).name();
                // Nearest even, saturating, NaN to zero.
                self.text.push(format!(
                    "{name}.r = call {f} @llvm.roundeven.{n}({f} {value})"
                ));
                format!("call i32 @llvm.fptosi.sat.i32.{n}({f} {name}.r)")
            }
            (MathTy::I32, MathTy::F32 | MathTy::F64) => format!("sitofp i32 {value} to {t}"),
            (MathTy::U32, MathTy::F64) => format!("uitofp i32 {value} to double"),
            (MathTy::F32, MathTy::F64) => format!("fpext float {value} to double"),
            (MathTy::F64, MathTy::F32) => format!("fptrunc double {value} to float"),
            (MathTy::U32, MathTy::U64) => format!("zext i32 {value} to i64"),
            (MathTy::I32, MathTy::U64) => format!("sext i32 {value} to i64"),
            (MathTy::U64, MathTy::U32 | MathTy::I32) => format!("trunc i64 {value} to i32"),
            (from, to) => {
                return Err(not_yet(format!(
                    "an expansion conversion from {from:?} to {to:?}"
                )));
            }
        };
        self.text.push(format!("{name} = {text}"));
        Ok(name.to_owned())
    }
}

impl KernelPrinter<'_> {
    /// `function` of `args` (printed operands of one float type) as a call of its helper, when
    /// an expansion exists for the type.
    pub(super) fn expanded(
        &mut self,
        function: Function,
        ty: Ty,
        args: &[(String, Ty)],
    ) -> Option<(String, Ty)> {
        let prog = program(function, ty)?;
        self.module.declarations.extend(declarations(&prog));
        self.module.helpers.insert(Helper::Math(function, ty));
        let llvm = ty.llvm();
        let list = args
            .iter()
            .map(|(text, _)| format!("{llvm} {text}"))
            .collect::<Vec<_>>()
            .join(", ");
        Some(self.bind(&format!("call {llvm} {}({list})", symbol(function, ty)), ty))
    }
}
