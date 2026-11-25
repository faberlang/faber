//! `Math`: the host's exact math (the Cranelift target's `HostExact`).
//!
//! `abs`, `floor`, `ceil`, `trunc` and `sqrt` are instructions; `rsqrt` is
//! `1 / sqrt`; the transcendentals call the platform libm at the value's own
//! precision (`expf` for `f32`, `exp` for `f64`), the functions `std` calls.

use super::internal;
use super::lane::Lane;
use super::values::Val;
use cranelift_codegen::ir::{AbiParam, InstBuilder, types};
use cranelift_module::{Linkage, Module};
use radix_kir::ir::MathFn;
use radix_kir::printer::PrintError;
use radix_kir::types::ScalarType;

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

impl Lane<'_, '_> {
    pub fn math(&mut self, func: MathFn, args: &[Val]) -> Result<Val, PrintError> {
        let Some(ty) = args.first().and_then(Val::scalar_type) else {
            return Err(internal("math on a value that is not a scalar"));
        };
        let x = args[0].one();
        let single = ty == ScalarType::F32;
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

    fn libm_call(
        &mut self,
        name: &str,
        single: bool,
        args: &[cranelift_codegen::ir::Value],
    ) -> cranelift_codegen::ir::Value {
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
