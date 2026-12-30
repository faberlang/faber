//! `Math` and lane shuffles for the PTX printer.
//!
//! The exact functions print as PTX instructions: `abs`, `floor`, `ceil` and
//! `trunc` (`cvt.rmi`, `cvt.rpi`, `cvt.rzi` of a float to itself) and `sqrt`
//! (`sqrt.rn`, or `sqrt.approx.ftz` of an `f32` under `relaxed`).
//!
//! The transcendentals never link libdevice. At the default tier (and under
//! `Deterministic`) an `f32` function prints as its `radix-kir-math`
//! expansion, a straight-line program of exactly rounded instructions that
//! meets the CUDA Math API's documented maximum error for that function (the
//! bound libdevice documents; `radix_kir_math::bound`). Under `relaxed` and
//! `unsafe` it prints the hardware's approximate instructions: `ex2.approx`,
//! `lg2.approx`, `sin.approx`, `cos.approx`, `tanh.approx` and
//! `rsqrt.approx`, all `.ftz`. A function with no expansion yet is refused by
//! name.

use crate::kernel::KernelPrinter;
use crate::types::{Class, Ty, Value, float_literal};
use crate::{internal, not_yet};
use radix_kir::Expr;
use radix_kir::ir::MathFn;
use radix_kir::printer::PrintError;
use radix_kir_math::Function;

/// The expansion a `MathFn` has, if any.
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

/// Whether PTX has an approximate instruction sequence for `func`; `erf` and
/// `atan2` have none, so they print their expansion at every tier.
fn has_approximate_form(func: MathFn) -> bool {
    !matches!(func, MathFn::Erf | MathFn::Atan2 | MathFn::Hypot)
}

impl KernelPrinter<'_> {
    pub(crate) fn math(&mut self, func: MathFn, args: &[Expr]) -> Result<Value, PrintError> {
        if args.len() != func.arity() {
            return Err(internal(format!(
                "{} with {} arguments",
                func.name(),
                args.len()
            )));
        }
        if func == MathFn::PointwiseExtremum {
            let relaxed = self.tier == radix_kir::KernelTier::Unsafe
                && self.determinism == radix_kir::Determinism::Bounded;
            if let Some((a, b, greater, has_nan_checks)) =
                radix_kir::lane_expr::pointwise_extremum(&args[0])
                && (relaxed
                    || (has_nan_checks && matches!(a, Expr::Var(_)) && matches!(b, Expr::Var(_))))
            {
                let a = self.expr(a)?;
                let b = self.expr(b)?;
                if a.ty == b.ty && relaxed && a.ty == Ty::F64 {
                    // PTX 7.8 has no f64 min/max instruction.
                    let pred = self.reg(Class::Pred);
                    let out = self.fresh(Ty::F64);
                    let cmp = if greater { "gt" } else { "lt" };
                    self.line(format!("setp.{cmp}.f64 {pred}, {}, {};", a.reg, b.reg));
                    self.line(format!(
                        "selp.f64 {}, {}, {}, {pred};",
                        out.reg, a.reg, b.reg
                    ));
                    return Ok(out);
                }
                if a.ty == b.ty && a.ty == Ty::F32 {
                    let out = self.fresh(a.ty);
                    let op = if greater { "max" } else { "min" };
                    let nan = if relaxed { "" } else { ".NaN" };
                    self.line(format!(
                        "{op}{nan}{}.{} {}, {}, {};",
                        if relaxed { self.ftz(a.ty) } else { "" },
                        a.ty.suffix(),
                        out.reg,
                        a.reg,
                        b.reg
                    ));
                    return Ok(out);
                }
            }
            return self.expr(&args[0]);
        }
        if func == MathFn::Fmod {
            let (a, b) = (self.expr(&args[0])?, self.expr(&args[1])?);
            return self.fmod(&a, &b);
        }
        if func == MathFn::Ldexp {
            let (a, k) = (self.expr(&args[0])?, self.expr(&args[1])?);
            return self.ldexp(&a, &k);
        }
        let exact = matches!(
            func,
            MathFn::Abs | MathFn::Floor | MathFn::Ceil | MathFn::Trunc | MathFn::Sqrt
        );
        // Refuse before evaluating anything: a refused function prints nothing.
        let expansion = expansion_of(func);
        if !exact && expansion.is_none() {
            return Err(not_yet(format!(
                "the transcendental `{}` (no expansion yet; libdevice is never called)",
                func.name()
            )));
        }
        let a = self.expr(&args[0])?;
        if !a.ty.is_float() {
            return Err(internal(format!(
                "{} of anything but one float type",
                func.name()
            )));
        }
        if let Some(function) = expansion {
            let mut operands = vec![a];
            for arg in &args[1..] {
                operands.push(self.expr(arg)?);
            }
            return self.transcendental(func, function, &operands);
        }
        let ty = a.ty;
        let out = self.fresh(ty);
        let text = match func {
            MathFn::Abs => format!("abs{}.{}", self.ftz(ty), ty.suffix()),
            MathFn::Floor => format!("cvt.rmi.{0}.{0}", ty.suffix()),
            MathFn::Ceil => format!("cvt.rpi.{0}.{0}", ty.suffix()),
            MathFn::Trunc => format!("cvt.rzi.{0}.{0}", ty.suffix()),
            MathFn::Sqrt if ty == Ty::F32 && self.fast() => "sqrt.approx.ftz.f32".to_owned(),
            MathFn::Sqrt => format!("sqrt.rn.{}", ty.suffix()),
            _ => unreachable!("handled above"),
        };
        self.line(format!("{text} {}, {};", out.reg, a.reg));
        Ok(out)
    }

    /// Single-rounded `ldexp(x, k) = x * 2^k` for `f32` and `f64` with zero libdevice calls.
    ///
    /// Clamps `k` in its own signed/unsigned integer type so wide exponents never wrap, then
    /// factors the clamped shift into up to three normal power-of-two multipliers using the
    /// safe negative step (`emin + M + 1`: `-102` for `f32`, `-969` for `f64`) whenever the
    /// remaining shift falls below `emin`. That guarantees every intermediate product stays
    /// normal whenever the true result is above half of the minimum subnormal, preventing
    /// double rounding across all finite, subnormal, zero, infinite, and NaN inputs.
    fn ldexp(&mut self, x: &Value, k: &Value) -> Result<Value, PrintError> {
        if !x.ty.is_float() {
            return Err(internal("ldexp of anything but a float"));
        }
        let (limit, emin, neg_step, emax, bias, mant_bits) = match x.ty {
            Ty::F32 => (278_i32, -126_i32, -102_i32, 127_i32, 127_i32, 23_u32),
            Ty::F64 => (2099_i32, -1022_i32, -969_i32, 1023_i32, 1023_i32, 52_u32),
            _ => return Err(internal("ldexp supports only f32 and f64")),
        };
        let k_clamped = self.clamp_ldexp_s32(k, limit)?;
        let (k1, rem1) = self.ldexp_split_step(&k_clamped, emin, neg_step, emax);
        let (k2, k3) = self.ldexp_split_step(&rem1, emin, neg_step, emax);
        let x1 = self.ldexp_mul_pow2(x, &k1, bias, mant_bits);
        let x2 = self.ldexp_mul_pow2(&x1, &k2, bias, mant_bits);
        Ok(self.ldexp_mul_pow2(&x2, &k3, bias, mant_bits))
    }

    /// Clamp an integer exponent `k` into `[-limit, limit]` as a 32-bit signed register `%r`.
    fn clamp_ldexp_s32(&mut self, k: &Value, limit: i32) -> Result<String, PrintError> {
        let out = self.reg(Class::Word);
        match k.ty {
            Ty::I32 | Ty::I16 | Ty::I8 => {
                let hi = self.reg(Class::Word);
                self.line(format!("min.s32 {hi}, {}, {limit};", k.reg));
                self.line(format!("max.s32 {out}, {hi}, {};", -limit));
            }
            Ty::U32 | Ty::U16 | Ty::U8 => {
                self.line(format!("min.u32 {out}, {}, {limit};", k.reg));
            }
            Ty::I64 => {
                let hi = self.reg(Class::Double);
                let lo = self.reg(Class::Double);
                self.line(format!("min.s64 {hi}, {}, {limit};", k.reg));
                self.line(format!("max.s64 {lo}, {hi}, {};", -limit));
                self.line(format!("cvt.s32.s64 {out}, {lo};"));
            }
            Ty::U64 => {
                let hi = self.reg(Class::Double);
                self.line(format!("min.u64 {hi}, {}, {limit};", k.reg));
                self.line(format!("cvt.s32.u64 {out}, {hi};"));
            }
            _ => return Err(internal("ldexp exponent is not an integer")),
        }
        Ok(out)
    }

    /// Split `k` into `(step, k - step)` where `step = (k < emin) ? neg_step : min(k, emax)`.
    fn ldexp_split_step(
        &mut self,
        k: &str,
        emin: i32,
        neg_step: i32,
        emax: i32,
    ) -> (String, String) {
        let capped = self.reg(Class::Word);
        self.line(format!("min.s32 {capped}, {k}, {emax};"));
        let too_low = self.reg(Class::Pred);
        self.line(format!("setp.lt.s32 {too_low}, {k}, {emin};"));
        let step = self.reg(Class::Word);
        self.line(format!("selp.s32 {step}, {neg_step}, {capped}, {too_low};"));
        let rem = self.reg(Class::Word);
        self.line(format!("sub.s32 {rem}, {k}, {step};"));
        (step, rem)
    }

    /// Multiply `x` by the normal power of two `2^step` (`step ∈ [emin, emax]`) with round-to-even.
    fn ldexp_mul_pow2(&mut self, x: &Value, step: &str, bias: i32, mant_bits: u32) -> Value {
        let biased = self.reg(Class::Word);
        self.line(format!("add.s32 {biased}, {step}, {bias};"));
        let scale = self.fresh(x.ty);
        if x.ty == Ty::F32 {
            let bits = self.reg(Class::Word);
            self.line(format!("shl.b32 {bits}, {biased}, {mant_bits};"));
            self.line(format!("mov.b32 {}, {bits};", scale.reg));
        } else {
            let wide = self.reg(Class::Double);
            let bits = self.reg(Class::Double);
            self.line(format!("cvt.u64.s32 {wide}, {biased};"));
            self.line(format!("shl.b64 {bits}, {wide}, {mant_bits};"));
            self.line(format!("mov.b64 {}, {bits};", scale.reg));
        }
        let out = self.fresh(x.ty);
        self.line(format!(
            "mul.rn.{} {}, {}, {};",
            x.ty.suffix(),
            out.reg,
            x.reg,
            scale.reg
        ));
        out
    }

    /// `exp(x)` for a single `f32` register, following this kernel's math tier.
    pub(crate) fn exp_f32(&mut self, value: &str) -> Result<String, PrintError> {
        let out = self.transcendental(
            MathFn::Exp,
            Function::Exp,
            &[Value::new(value.to_owned(), Ty::F32)],
        )?;
        Ok(out.reg)
    }

    /// A transcendental of `operands`: the hardware's approximate instruction
    /// under `relaxed` and `unsafe` where PTX has one, the expansion otherwise.
    fn transcendental(
        &mut self,
        func: MathFn,
        function: Function,
        operands: &[Value],
    ) -> Result<Value, PrintError> {
        let wide = operands.iter().all(|v| v.ty == Ty::F64);
        if !wide && operands.iter().any(|v| v.ty != Ty::F32) {
            return Err(internal(format!(
                "{} of operands that are not all f32 or all f64",
                func.name()
            )));
        }
        let program = if wide {
            // PTX has no approximate f64 functions: every tier prints the
            // expansion.
            function.expand_f64().ok_or_else(|| {
                not_yet(format!(
                    "the transcendental `{}` of an f64 (no f64 expansion yet; libdevice is never called)",
                    func.name()
                ))
            })?
        } else if self.fast() && has_approximate_form(func) {
            return Ok(self.approximate(func, operands));
        } else {
            function.expand_f32()
        };
        let mut outputs = self.expansion(&program, operands);
        Ok(outputs.remove(0))
    }

    /// The `relaxed` form of an `f32` transcendental: PTX's approximate
    /// instructions with flush-to-zero.
    fn approximate(&mut self, func: MathFn, operands: &[Value]) -> Value {
        let a = &operands[0];
        let out = self.fresh(Ty::F32);
        match func {
            MathFn::Exp | MathFn::Exp2 => {
                let arg = if func == MathFn::Exp {
                    let scaled = self.fresh(Ty::F32);
                    self.line(format!(
                        "{} {}, {}, {};",
                        self.contractible_op("mul", Ty::F32),
                        scaled.reg,
                        a.reg,
                        float_literal(std::f32::consts::LOG2_E)
                    ));
                    scaled.reg
                } else {
                    a.reg.clone()
                };
                self.line(format!("ex2.approx.ftz.f32 {}, {arg};", out.reg));
            }
            MathFn::Log2 => self.line(format!("lg2.approx.ftz.f32 {}, {};", out.reg, a.reg)),
            MathFn::Log => {
                let log2 = self.fresh(Ty::F32);
                self.line(format!("lg2.approx.ftz.f32 {}, {};", log2.reg, a.reg));
                self.line(format!(
                    "{} {}, {}, {};",
                    self.contractible_op("mul", Ty::F32),
                    out.reg,
                    log2.reg,
                    float_literal(std::f32::consts::LN_2)
                ));
            }
            MathFn::Sin => self.line(format!("sin.approx.ftz.f32 {}, {};", out.reg, a.reg)),
            MathFn::Cos => self.line(format!("cos.approx.ftz.f32 {}, {};", out.reg, a.reg)),
            MathFn::Tanh => self.line(format!("tanh.approx.f32 {}, {};", out.reg, a.reg)),
            MathFn::Rsqrt => self.line(format!("rsqrt.approx.ftz.f32 {}, {};", out.reg, a.reg)),
            MathFn::Pow => {
                // `exp2(y * log2(x))`, as CUDA's `__powf`.
                let log2 = self.fresh(Ty::F32);
                self.line(format!("lg2.approx.ftz.f32 {}, {};", log2.reg, a.reg));
                let product = self.fresh(Ty::F32);
                self.line(format!(
                    "{} {}, {}, {};",
                    self.contractible_op("mul", Ty::F32),
                    product.reg,
                    log2.reg,
                    operands[1].reg
                ));
                self.line(format!("ex2.approx.ftz.f32 {}, {};", out.reg, product.reg));
            }
            _ => unreachable!("only the covered functions reach here"),
        }
        out
    }

    /// One 32-bit word of `bits` moved by `shfl.sync` in `mode` (`down` or
    /// `idx`) with `operand` (the delta or the source lane). Lanes whose
    /// partner is outside the warp read their own value (the clamp is 31).
    pub(crate) fn shfl_word(&mut self, mode: &str, bits: &str, operand: &str) -> String {
        let out = self.reg(Class::Word);
        self.line(format!(
            "shfl.sync.{mode}.b32 {out}, {bits}, {operand}, 31, 0xffffffff;"
        ));
        out
    }

    /// `value` moved across lanes with `transfer`, which maps each 32-bit
    /// word (an `f32` moves as its bits, an `f64` or `u64` as two words).
    pub(crate) fn move_across(
        &mut self,
        value: &Value,
        mut transfer: impl FnMut(&mut Self, &str) -> String,
    ) -> Result<Value, PrintError> {
        match value.ty {
            Ty::I32 | Ty::U32 => {
                let moved = transfer(self, &value.reg);
                Ok(Value::new(moved, value.ty))
            }
            Ty::F32 => {
                let bits = self.reg(Class::Word);
                self.line(format!("mov.b32 {bits}, {};", value.reg));
                let moved = transfer(self, &bits);
                let out = self.fresh(Ty::F32);
                self.line(format!("mov.b32 {}, {moved};", out.reg));
                Ok(out)
            }
            Ty::F64 | Ty::I64 | Ty::U64 => {
                let (low, high) = (self.reg(Class::Word), self.reg(Class::Word));
                self.line(format!("mov.b64 {{{low}, {high}}}, {};", value.reg));
                let moved_low = transfer(self, &low);
                let moved_high = transfer(self, &high);
                let out = self.fresh(value.ty);
                self.line(format!(
                    "mov.b64 {}, {{{moved_low}, {moved_high}}};",
                    out.reg
                ));
                Ok(out)
            }
            Ty::F16 | Ty::Bf16 | Ty::Bool => {
                Err(not_yet("a lane shuffle of a bool, f16 or bf16 value"))
            }
            Ty::I8 | Ty::U8 | Ty::I16 | Ty::U16 => {
                Err(not_yet("a lane shuffle of a narrow integer cell"))
            }
            Ty::Decimal => Err(not_yet("a lane shuffle of a decimal value")),
        }
    }

    /// The value of `value` in lane `lane` of the warp.
    pub(crate) fn shuffle_from(
        &mut self,
        value: &Value,
        lane: &Value,
    ) -> Result<Value, PrintError> {
        if !lane.ty.is_word() {
            return Err(internal(
                "a shuffle source lane that is not a 32-bit integer",
            ));
        }
        let lane = lane.reg.clone();
        self.move_across(value, |printer, bits| printer.shfl_word("idx", bits, &lane))
    }
}
