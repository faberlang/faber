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
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, InstBuilder, Value, types};
use cranelift_module::{Linkage, Module};
use radix_kir::KernelTier;
use radix_kir::ir::MathFn;
use radix_kir::printer::PrintError;
use radix_kir::types::ScalarType;
use radix_kir_math::Function;
use radix_kir_math::ir::Prog;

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
        fn ldexp(x: f64, exp: std::ffi::c_int) -> f64;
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
        #[cfg(not(target_env = "msvc"))]
        fn ldexpf(x: f32, exp: std::ffi::c_int) -> f32;
    }
    #[cfg(target_env = "msvc")]
    unsafe extern "C" fn ldexpf(x: f32, exp: std::ffi::c_int) -> f32 {
        // MSVC UCRT defines `ldexpf` as an inline `<math.h>` wrapper over `ldexp`
        // rather than exporting a symbol; provide the same bridge for the JIT.
        // SAFETY: `ldexp` is a pure C math function taking `(f64, c_int)` and returning `f64`.
        #[allow(clippy::cast_possible_truncation)]
        let result = unsafe { ldexp(f64::from(x), exp) as f32 };
        result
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
        ("ldexp", ldexp as *const u8),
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
        ("ldexpf", ldexpf as *const u8),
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
        if func == MathFn::SinCos {
            let (sine, cosine) = self.sincos(&args[0])?;
            let pair = radix_kir::types::Type::Vector {
                elem: ty,
                width: radix_kir::types::VectorWidth::W2,
            };
            return Ok(self.from_lanes(pair, vec![sine.one(), cosine.one()]));
        }
        if func == MathFn::PointwiseExtremum {
            return Ok(args[0].clone());
        }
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
                let value = self.lower_expansion(&prog, args)?[0];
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
            MathFn::SinCos => return Err(internal("sincos needs a pair result")),
            MathFn::PointwiseExtremum => return Err(internal("extremum handled above")),
            MathFn::Ldexp => {
                let k_ty = args[1]
                    .scalar_type()
                    .ok_or_else(|| internal("ldexp exponent is not a scalar"))?;
                let k_i32 = self.clamp_ldexp_i32(args[1].one(), k_ty)?;
                self.libm_ldexp_call(single, x, k_i32)?
            }
        };
        Ok(Val::scalar(ty, value))
    }

    pub(super) fn sincos(&mut self, value: &Val) -> Result<(Val, Val), PrintError> {
        let ty = value
            .scalar_type()
            .ok_or_else(|| internal("sincos on a non-scalar"))?;
        let prog = match ty {
            ScalarType::F32 => radix_kir_math::f32::sincos(),
            ScalarType::F64 => radix_kir_math::circular::sincos(),
            _ => return Err(internal("sincos on a non-float")),
        };
        let outputs = self.lower_expansion(&prog, std::slice::from_ref(value))?;
        Ok((Val::scalar(ty, outputs[0]), Val::scalar(ty, outputs[1])))
    }

    fn lower_expansion(&mut self, prog: &Prog, args: &[Val]) -> Result<Vec<Value>, PrintError> {
        let args: Vec<_> = args.iter().map(Val::one).collect();
        radix_clif_shared::math::lower_expansion(&mut self.b, prog, &args).map_err(internal)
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

    fn clamp_ldexp_i32(&mut self, value: Value, ty: ScalarType) -> Result<Value, PrintError> {
        match ty {
            ScalarType::I8 | ScalarType::I16 => Ok(self.b.ins().sextend(types::I32, value)),
            ScalarType::U8 | ScalarType::U16 => Ok(self.b.ins().uextend(types::I32, value)),
            ScalarType::I32 => {
                let hi = self.b.ins().iconst(types::I32, 4096);
                let lo = self.b.ins().iconst(types::I32, -4096);
                let gt = self.b.ins().icmp(IntCC::SignedGreaterThan, value, hi);
                let capped = self.b.ins().select(gt, hi, value);
                let lt = self.b.ins().icmp(IntCC::SignedLessThan, capped, lo);
                Ok(self.b.ins().select(lt, lo, capped))
            }
            ScalarType::U32 => {
                let hi = self.b.ins().iconst(types::I32, 4096);
                let gt = self.b.ins().icmp(IntCC::UnsignedGreaterThan, value, hi);
                Ok(self.b.ins().select(gt, hi, value))
            }
            ScalarType::I64 => {
                let hi = self.b.ins().iconst(types::I64, 4096);
                let lo = self.b.ins().iconst(types::I64, -4096);
                let gt = self.b.ins().icmp(IntCC::SignedGreaterThan, value, hi);
                let capped = self.b.ins().select(gt, hi, value);
                let lt = self.b.ins().icmp(IntCC::SignedLessThan, capped, lo);
                let clamped = self.b.ins().select(lt, lo, capped);
                Ok(self.b.ins().ireduce(types::I32, clamped))
            }
            ScalarType::U64 => {
                let hi = self.b.ins().iconst(types::I64, 4096);
                let gt = self.b.ins().icmp(IntCC::UnsignedGreaterThan, value, hi);
                let clamped = self.b.ins().select(gt, hi, value);
                Ok(self.b.ins().ireduce(types::I32, clamped))
            }
            _ => Err(internal("ldexp exponent is not an integer")),
        }
    }

    fn libm_ldexp_call(
        &mut self,
        single: bool,
        x: Value,
        k_i32: Value,
    ) -> Result<Value, PrintError> {
        let symbol = if single { "ldexpf" } else { "ldexp" }.to_owned();
        let reference = if let Some(reference) = self.libm.get(&symbol) {
            *reference
        } else {
            let fty = if single { types::F32 } else { types::F64 };
            let mut signature = self.module.make_signature();
            signature.params.push(AbiParam::new(fty));
            signature.params.push(AbiParam::new(types::I32));
            signature.returns.push(AbiParam::new(fty));
            let id = self
                .module
                .declare_function(&symbol, Linkage::Import, &signature)
                .map_err(|err| {
                    internal(format!("failed to declare libm import `{symbol}`: {err}"))
                })?;
            let reference = self.module.declare_func_in_func(id, self.b.func);
            self.libm.insert(symbol, reference);
            reference
        };
        let call = self.b.ins().call(reference, &[x, k_i32]);
        Ok(self.b.inst_results(call)[0])
    }
}
