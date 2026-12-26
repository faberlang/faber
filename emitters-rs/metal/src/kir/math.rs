//! Math functions and literal helpers for the MSL KIR printer.
//!
//! Exact functions (`fabs`, `floor`, `ceil`, `trunc`, `fmod`, `precise::sqrt`)
//! print directly. Under `Determinism::Deterministic` (and for `erf` at every
//! tier, since MSL has no native `erf`), covered transcendentals print as
//! `radix-kir-math` expansions (`kir_math_<name>`) with `#pragma clang fp
//! contract(off)` so nothing contracts. `hypot` prints as `kir_math_hypot` at
//! every tier (MSL has no native `hypot`), handling `Inf`/`NaN` precedence,
//! overflow-safe scaling, and subnormal inputs. Under `Determinism::Bounded`,
//! `KernelTier::Default` prints native `precise::*` (and `(1.0f / precise::sqrt)`
//! for `rsqrt`), while `Relaxed` and `Unsafe` print native `fast::*`.

use super::*;
use radix_kir_math::Function;
use radix_kir_math::ir::{Cmp, Op, Prog, Ty as MathTy, V};

/// Two-operand hypotenuse `kir_math_hypot(y, x)` matching IEEE-754 / C99 Annex F
/// special-value rules (`hypot(±∞, NaN) == +∞`), overflow-safe scaling via
/// `lo / hi`, and bit-level subnormal pre-scaling so Apple Metal FTZ `f32`
/// arithmetic does not flush subnormal legs to zero.
pub(super) const HYPOT_HELPER: &str = "\
static inline float kir_math_hypot(float y, float x) {\n\
    #pragma clang fp contract(off)\n\
    uint uy = as_type<uint>(y) & 0x7fffffffu;\n\
    uint ux = as_type<uint>(x) & 0x7fffffffu;\n\
    if (uy == 0x7f800000u || ux == 0x7f800000u) { return as_type<float>(0x7f800000u); }\n\
    if (uy > 0x7f800000u || ux > 0x7f800000u) { return as_type<float>(0x7fc00000u); }\n\
    uint uh = (uy >= ux) ? uy : ux;\n\
    uint ul = (uy >= ux) ? ux : uy;\n\
    if (uh == 0u) { return 0.0f; }\n\
    float hi = as_type<float>(uh);\n\
    float lo = as_type<float>(ul);\n\
    float scale = 1.0f;\n\
    // WHY: When `hi < 2^-111`, `lo` may be subnormal and large enough for `(lo/hi)^2` to affect `f32` bits;\n\
    // scaling both legs up by `2^24` keeps all intermediate float divisions and FMAs in normal range.\n\
    if (uh < 0x08000000u) {\n\
        hi = (uh < 0x00800000u) ? (static_cast<float>(uh) * as_type<float>(0x01000000u)) : as_type<float>(uh + 0x0c000000u);\n\
        lo = (ul < 0x00800000u) ? (static_cast<float>(ul) * as_type<float>(0x01000000u)) : as_type<float>(ul + 0x0c000000u);\n\
        scale = as_type<float>(0x33800000u);\n\
    }\n\
    float r = lo / hi;\n\
    return (hi * precise::sqrt(metal::fma(r, r, 1.0f))) * scale;\n\
}\n";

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

impl KernelPrinter<'_> {
    pub(super) fn math(&mut self, func: MathFn, args: &[Expr]) -> Result<(String, Ty), PrintError> {
        if args.len() != func.arity() {
            return Err(internal(format!(
                "{} with {} arguments",
                func.name(),
                args.len()
            )));
        }
        if func == MathFn::PointwiseExtremum {
            if self.tier == KernelTier::Unsafe
                && self.determinism == Determinism::Bounded
                && let Some((a, b, greater, _)) = radix_kir::lane_expr::pointwise_extremum(&args[0])
            {
                let (a, aty) = self.expr(a)?;
                let (b, bty) = self.expr(b)?;
                if aty == Ty::F32 && bty == Ty::F32 {
                    let op = if greater { "fmax" } else { "fmin" };
                    return Ok((format!("{op}({a}, {b})"), Ty::F32));
                }
            }
            return self.expr(&args[0]);
        }
        let mut printed = Vec::with_capacity(args.len());
        for arg in args {
            printed.push(self.expr(arg)?);
        }
        if func == MathFn::Abs && printed[0].1 == Ty::I32 {
            return Ok((format!("abs({})", printed[0].0), Ty::I32));
        }
        if func == MathFn::Ldexp {
            if printed[0].1 != Ty::F32 {
                return Err(internal("ldexp of anything but f32"));
            }
            let clamped = match printed[1].1 {
                Ty::I32 => format!("clamp({}, -2048, 2048)", printed[1].0),
                Ty::U32 => format!("int(min({}, 2048u))", printed[1].0),
                Ty::I64 => format!("int(clamp({}, -2048l, 2048l))", printed[1].0),
                Ty::U64 => format!("int(min({}, 2048ul))", printed[1].0),
                Ty::I16 | Ty::I8 => format!("int({})", printed[1].0),
                Ty::U16 | Ty::U8 => format!("int(min(uint({}), 2048u))", printed[1].0),
                _ => return Err(internal("ldexp exponent is not an integer")),
            };
            return Ok((format!("ldexp({}, {clamped})", printed[0].0), Ty::F32));
        }
        if printed.iter().any(|(_, ty)| *ty != Ty::F32) {
            return Err(internal(format!("{} of anything but f32", func.name())));
        }
        let list = printed
            .iter()
            .map(|(text, _)| text.as_str())
            .collect::<Vec<_>>()
            .join(", ");

        let fast = self.determinism != Determinism::Deterministic
            && matches!(self.tier, KernelTier::Relaxed | KernelTier::Unsafe);

        // Use radix-kir-math expansions under `--deterministic` (and for Erf
        // at any tier, since MSL has no native erf), when the expansion needs
        // no `f64` (MSL has no `double`).
        if let Some(function) = expansion_of(func)
            && (self.determinism == Determinism::Deterministic || func == MathFn::Erf)
            && !function.expand_f32().tys.contains(&MathTy::F64)
        {
            self.helpers.insert(Helper::Math(function));
            return Ok((format!("kir_math_{}({list})", function.name()), Ty::F32));
        }

        if func == MathFn::Hypot {
            self.helpers.insert(Helper::Hypot);
            return Ok((format!("kir_math_hypot({list})"), Ty::F32));
        }

        let namespace = if fast { "fast" } else { "precise" };
        let name = match func {
            // Exact functions need no precision namespace.
            MathFn::Abs => "fabs".to_owned(),
            MathFn::Floor => "floor".to_owned(),
            MathFn::Ceil => "ceil".to_owned(),
            MathFn::Trunc => "trunc".to_owned(),
            MathFn::Fmod => "fmod".to_owned(),
            MathFn::Rsqrt if !fast => {
                return Ok((format!("(1.0f / precise::sqrt({list}))"), Ty::F32));
            }
            MathFn::Sqrt
            | MathFn::Rsqrt
            | MathFn::Exp
            | MathFn::Exp2
            | MathFn::Log
            | MathFn::Log2
            | MathFn::Sin
            | MathFn::Cos
            | MathFn::Tanh
            | MathFn::Pow
            | MathFn::Atan2 => format!("{namespace}::{}", func.name()),
            MathFn::Erf => return Err(internal("erf without expansion")),
            MathFn::Hypot => return Err(internal("hypot handled above")),
            MathFn::SinCos => return Err(internal("sincos needs a pair binding")),
            MathFn::Ldexp => return Err(internal("ldexp handled above")),
            MathFn::PointwiseExtremum => return Err(internal("extremum handled above")),
        };
        Ok((format!("{name}({list})"), Ty::F32))
    }
}

const fn msl_ty(ty: MathTy) -> &'static str {
    match ty {
        MathTy::F32 => "float",
        MathTy::F64 => "double",
        MathTy::U32 => "uint",
        MathTy::I32 => "int",
        MathTy::U64 => "ulong",
        MathTy::Bool => "bool",
    }
}

const fn msl_zero(ty: MathTy) -> &'static str {
    match ty {
        MathTy::F32 => "0.0f",
        MathTy::F64 => "0.0",
        MathTy::U32 => "0u",
        MathTy::I32 => "0",
        MathTy::U64 => "0ul",
        MathTy::Bool => "false",
    }
}

fn msl_int_literal(ty: MathTy, bits: u64) -> String {
    match ty {
        MathTy::U64 => format!("{bits}ul"),
        MathTy::I32 => {
            let signed = (bits as u32).cast_signed();
            if signed == i32::MIN {
                "(-2147483647 - 1)".to_owned()
            } else if signed < 0 {
                format!("({signed})")
            } else {
                signed.to_string()
            }
        }
        _ => format!("{}u", bits as u32),
    }
}

/// Print the `radix-kir-math` `f32` expansion for `function` as a `static inline`
/// MSL helper function (`kir_math_<name>`).
pub(super) fn expansion_helper(function: Function) -> String {
    expansion_helper_program(function.name(), function.expand_f32(), false, false)
}

pub(super) fn sincos_div_helper() -> String {
    expansion_helper_program(
        "sincos_div",
        radix_kir_math::f32::sincos_f32_only(),
        true,
        false,
    )
}

pub(super) fn sincos_pair_helper() -> String {
    expansion_helper_program(
        "sincos_pair",
        radix_kir_math::f32::sincos_f32_only(),
        false,
        true,
    )
}

fn expansion_helper_program(name: &str, prog: Prog, divide: bool, pair: bool) -> String {
    let params = prog
        .inputs
        .iter()
        .enumerate()
        .map(|(n, ty)| format!("{} a{n}", msl_ty(*ty)))
        .collect::<Vec<_>>()
        .join(", ");
    let ret = prog.outputs[0];
    let ret_ty = if pair { "float2" } else { msl_ty(prog.ty(ret)) };

    let mut out = format!(
        "static inline {ret_ty} kir_math_{}({params}) {{\n    {NO_CONTRACTION}\n",
        name
    );

    // Pre-declare variables defined inside guard blocks so they remain in scope
    // at the merge select after the block closes.
    let mut inside_guard = vec![false; prog.ops.len()];
    let mut open_ends: Vec<usize> = Vec::new();
    for (index, op) in prog.ops.iter().enumerate() {
        while open_ends.last() == Some(&index) {
            open_ends.pop();
        }
        if !open_ends.is_empty() && !matches!(op, Op::Input(_) | Op::Guard(..)) {
            inside_guard[index] = true;
            let ty = prog.tys[index];
            out.push_str(&format!(
                "    {} v{index} = {};\n",
                msl_ty(ty),
                msl_zero(ty)
            ));
        }
        if let Op::Guard(_, len) = *op {
            open_ends.push(index + 1 + len as usize);
        }
    }

    let mut regs: Vec<String> = Vec::with_capacity(prog.ops.len());
    let mut open: Vec<usize> = Vec::new();
    for (index, op) in prog.ops.iter().enumerate() {
        while open.last() == Some(&index) {
            open.pop();
            let indent = "    ".repeat(open.len() + 1);
            out.push_str(&format!("{indent}}}\n"));
        }
        let ty = prog.tys[index];
        let indent = "    ".repeat(open.len() + 1);
        if let Op::Guard(cond, len) = *op {
            out.push_str(&format!("{indent}if ({}) {{\n", regs[cond.0 as usize]));
            open.push(index + 1 + len as usize);
            regs.push(regs[cond.0 as usize].clone());
            continue;
        }
        if let Op::Input(n) = *op {
            regs.push(format!("a{n}"));
            continue;
        }
        let expr = msl_op(&prog, index, &regs);
        let name = format!("v{index}");
        if inside_guard[index] {
            out.push_str(&format!("{indent}{name} = {expr};\n"));
        } else {
            out.push_str(&format!("{indent}{} {name} = {expr};\n", msl_ty(ty)));
        }
        regs.push(name);
    }
    while open.pop().is_some() {
        let indent = "    ".repeat(open.len() + 1);
        out.push_str(&format!("{indent}}}\n"));
    }
    if pair {
        out.push_str(&format!(
            "    return float2({}, {});\n}}\n",
            regs[ret.0 as usize], regs[prog.outputs[1].0 as usize]
        ));
    } else if divide {
        out.push_str(&format!(
            "    return {} / {};\n}}\n",
            regs[ret.0 as usize], regs[prog.outputs[1].0 as usize]
        ));
    } else {
        out.push_str(&format!("    return {};\n}}\n", regs[ret.0 as usize]));
    }
    out
}

fn msl_op(prog: &Prog, index: usize, regs: &[String]) -> String {
    let ty = prog.tys[index];
    let r = |v: V| regs[v.0 as usize].as_str();
    match prog.ops[index] {
        Op::Input(_) | Op::Guard(..) => String::new(),
        Op::ConstFloat(bits) => float_literal(f32::from_bits(bits as u32)),
        Op::ConstInt(bits) => msl_int_literal(ty, bits),
        Op::Add(a, b) if ty == MathTy::I32 => {
            format!("as_type<int>(uint({}) + uint({}))", r(a), r(b))
        }
        Op::Sub(a, b) if ty == MathTy::I32 => {
            format!("as_type<int>(uint({}) - uint({}))", r(a), r(b))
        }
        Op::Add(a, b) => format!("({} + {})", r(a), r(b)),
        Op::Sub(a, b) => format!("({} - {})", r(a), r(b)),
        Op::Mul(a, b) => format!("({} * {})", r(a), r(b)),
        Op::MulLo(a, b) if ty == MathTy::I32 => {
            format!("as_type<int>(uint({}) * uint({}))", r(a), r(b))
        }
        Op::MulLo(a, b) => format!("({} * {})", r(a), r(b)),
        Op::MulHi(a, b) if ty == MathTy::U64 => format!("mulhi({}, {})", r(a), r(b)),
        Op::MulHi(a, b) => format!("uint((ulong({}) * ulong({})) >> 32)", r(a), r(b)),
        Op::Div(a, b) => format!("({} / {})", r(a), r(b)),
        Op::Fma(a, b, c) => format!("fma({}, {}, {})", r(a), r(b), r(c)),
        Op::Neg(a) if ty == MathTy::I32 => format!("as_type<int>(0u - uint({}))", r(a)),
        Op::Neg(a) => format!("(-{})", r(a)),
        Op::Abs(a) if ty.is_float() => format!("fabs({})", r(a)),
        Op::Abs(a) => format!("abs({})", r(a)),
        Op::Sqrt(a) => format!("precise::sqrt({})", r(a)),
        Op::RoundEven(a) => format!("rint({})", r(a)),
        Op::And(a, b) if ty == MathTy::Bool => format!("({} && {})", r(a), r(b)),
        Op::Or(a, b) if ty == MathTy::Bool => format!("({} || {})", r(a), r(b)),
        Op::Xor(a, b) if ty == MathTy::Bool => format!("({} != {})", r(a), r(b)),
        Op::And(a, b) => format!("({} & {})", r(a), r(b)),
        Op::Or(a, b) => format!("({} | {})", r(a), r(b)),
        Op::Xor(a, b) => format!("({} ^ {})", r(a), r(b)),
        Op::Not(a) if ty == MathTy::Bool => format!("(!{})", r(a)),
        Op::Not(a) => format!("(~{})", r(a)),
        Op::Shl(a, n) => {
            let width = if ty == MathTy::U64 { 64 } else { 32 };
            match ty {
                MathTy::U64 => format!("({1} < {width}u ? ({0} << ulong({1})) : 0ul)", r(a), r(n)),
                MathTy::I32 => format!(
                    "as_type<int>({1} < {width}u ? (uint({0}) << {1}) : 0u)",
                    r(a),
                    r(n)
                ),
                _ => format!("({1} < {width}u ? ({0} << {1}) : 0u)", r(a), r(n)),
            }
        }
        Op::Shr(a, n) => {
            let width = if ty == MathTy::U64 { 64 } else { 32 };
            match ty {
                MathTy::U64 => format!("({1} < {width}u ? ({0} >> ulong({1})) : 0ul)", r(a), r(n)),
                MathTy::I32 => format!(
                    "({1} < {width}u ? ({0} >> int({1})) : ({0} >> 31))",
                    r(a),
                    r(n)
                ),
                _ => format!("({1} < {width}u ? ({0} >> {1}) : 0u)", r(a), r(n)),
            }
        }
        Op::Cmp(op, a, b) => {
            let sym = match op {
                Cmp::Eq => "==",
                Cmp::Ne => "!=",
                Cmp::Lt => "<",
                Cmp::Le => "<=",
                Cmp::Gt => ">",
                Cmp::Ge => ">=",
            };
            format!("({} {sym} {})", r(a), r(b))
        }
        Op::Select(c, a, b) => format!("({} ? {} : {})", r(c), r(a), r(b)),
        Op::Convert(a, to) => {
            let from = prog.ty(a);
            let val = r(a);
            match (from, to) {
                (MathTy::F32, MathTy::I32) => format!(
                    "(isnan({val}) ? 0 : (rint({val}) >= 2147483648.0f ? 2147483647 : (rint({val}) <= -2147483648.0f ? (-2147483647 - 1) : int(rint({val})))))"
                ),
                (MathTy::I32, MathTy::F32) => format!("float({val})"),
                (MathTy::U32, MathTy::U64) => format!("ulong({val})"),
                (MathTy::I32, MathTy::U64) => format!("ulong(long({val}))"),
                (MathTy::U64, MathTy::U32) => format!("uint({val})"),
                (MathTy::U64, MathTy::I32) => format!("as_type<int>(uint({val}))"),
                (from, to) => format!("/* unsupported conversion {from:?} to {to:?} */"),
            }
        }
        Op::Bitcast(a, to) => format!("as_type<{}>({})", msl_ty(to), r(a)),
    }
}

pub(super) const fn axis_name(axis: Axis) -> &'static str {
    axis.name()
}

/// A float literal that round-trips: the shortest decimal that parses back to
/// the same `f32`, or the bit pattern for a non-finite value.
pub(super) fn float_literal(value: f32) -> String {
    if !value.is_finite() {
        return format!("as_type<float>(0x{:08x}u)", value.to_bits());
    }
    let text = format!("{value:?}");
    let text = if text.contains('.') || text.contains('e') || text.contains("inf") {
        text
    } else {
        format!("{text}.0")
    };
    if value.is_sign_negative() {
        format!("({text}f)")
    } else {
        format!("{text}f")
    }
}
