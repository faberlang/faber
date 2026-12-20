use radix_kir_math::{Cmp, Function, Op, Prog, Ty, V, circular, f32};

fn fmt_ty(t: Ty) -> &'static str {
    match t {
        Ty::F32 => "F32",
        Ty::F64 => "F64",
        Ty::U32 => "U32",
        Ty::I32 => "I32",
        Ty::U64 => "U64",
        Ty::Bool => "Bool",
    }
}

fn fmt_cmp(c: Cmp) -> &'static str {
    match c {
        Cmp::Eq => "Eq",
        Cmp::Ne => "Ne",
        Cmp::Lt => "Lt",
        Cmp::Le => "Le",
        Cmp::Gt => "Gt",
        Cmp::Ge => "Ge",
    }
}

fn fmt_v(v: V) -> String {
    format!("v{}", v.0)
}

fn fmt_op(op: Op) -> String {
    match op {
        Op::Input(n) => format!("Input({})", n),
        Op::ConstFloat(b) => format!("ConstFloat({:#018x})", b),
        Op::ConstInt(b) => format!("ConstInt({:#018x})", b),
        Op::Add(a, b) => format!("Add({},{})", fmt_v(a), fmt_v(b)),
        Op::Sub(a, b) => format!("Sub({},{})", fmt_v(a), fmt_v(b)),
        Op::Mul(a, b) => format!("Mul({},{})", fmt_v(a), fmt_v(b)),
        Op::Div(a, b) => format!("Div({},{})", fmt_v(a), fmt_v(b)),
        Op::Fma(a, b, c) => format!("Fma({},{},{})", fmt_v(a), fmt_v(b), fmt_v(c)),
        Op::Neg(a) => format!("Neg({})", fmt_v(a)),
        Op::Abs(a) => format!("Abs({})", fmt_v(a)),
        Op::Sqrt(a) => format!("Sqrt({})", fmt_v(a)),
        Op::RoundEven(a) => format!("RoundEven({})", fmt_v(a)),
        Op::MulLo(a, b) => format!("MulLo({},{})", fmt_v(a), fmt_v(b)),
        Op::MulHi(a, b) => format!("MulHi({},{})", fmt_v(a), fmt_v(b)),
        Op::And(a, b) => format!("And({},{})", fmt_v(a), fmt_v(b)),
        Op::Or(a, b) => format!("Or({},{})", fmt_v(a), fmt_v(b)),
        Op::Xor(a, b) => format!("Xor({},{})", fmt_v(a), fmt_v(b)),
        Op::Not(a) => format!("Not({})", fmt_v(a)),
        Op::Shl(a, b) => format!("Shl({},{})", fmt_v(a), fmt_v(b)),
        Op::Shr(a, b) => format!("Shr({},{})", fmt_v(a), fmt_v(b)),
        Op::Cmp(c, a, b) => format!("Cmp({},{},{})", fmt_cmp(c), fmt_v(a), fmt_v(b)),
        Op::Select(c, a, b) => format!("Select({},{},{})", fmt_v(c), fmt_v(a), fmt_v(b)),
        Op::Convert(a, t) => format!("Convert({},{})", fmt_v(a), fmt_ty(t)),
        Op::Bitcast(a, t) => format!("Bitcast({},{})", fmt_v(a), fmt_ty(t)),
        Op::Guard(c, n) => format!("Guard({},{})", fmt_v(c), n),
    }
}

fn dump_prog(label: &str, p: &Prog) {
    let inputs: Vec<&str> = p.inputs.iter().map(|t| fmt_ty(*t)).collect();
    let outputs: Vec<String> = p.outputs.iter().map(|v| fmt_v(*v)).collect();
    let out_tys: Vec<&str> = p.output_tys().into_iter().map(fmt_ty).collect();
    println!("PROG {}", label);
    println!("  inputs: {}", inputs.join(","));
    println!("  outputs: {}", outputs.join(","));
    println!("  output_tys: {}", out_tys.join(","));
    println!("  ops: {}", p.ops.len());
    for (i, op) in p.ops.iter().enumerate() {
        println!("    {}: {} : {}", i, fmt_op(*op), fmt_ty(p.tys[i]));
    }
}

fn main() {
    for f in Function::ALL {
        dump_prog(&format!("f32::{}", f.name()), &f.expand_f32());
    }
    for f in Function::ALL {
        match f.expand_f64() {
            Some(p) => dump_prog(&format!("f64::{}", f.name()), &p),
            None => println!("NONE f64::{}", f.name()),
        }
    }
    dump_prog("f32::sincos", &f32::sincos());
    dump_prog("circular::sincos", &circular::sincos());
}
