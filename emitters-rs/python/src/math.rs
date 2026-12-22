//! Scalar IEEE math methods on floats (`x.sqrt()`, `x.ln()`, ...).
//!
//! Python's `math` module raises where the reference libm yields an IEEE
//! value: a domain miss is NaN, `ln(0)`/`log10(0)` is `-inf`, and an overflow
//! is `+inf`. One helper maps each function to that behavior; an `f32` result
//! rounds through `_faber_f32`.

use crate::PythonCodegen;
use crate::expr::generate_expr;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirModule};
use radix_types::MirMathFunction;

/// The scalar math function a method call spells, when its receiver is a
/// scalar float.
pub(crate) fn classify(
    codegen: &PythonCodegen<'_>,
    recv_ty: Option<radix_types::TypeId>,
    name: &str,
) -> Option<MirMathFunction> {
    radix_codegen_shared::unsupported::scalar_math(codegen.types, recv_ty, name)
}

/// Emit `_faber_math("name", recv)`, rounding an `f32` result.
pub(crate) fn write(
    codegen: &PythonCodegen<'_>,
    function: MirMathFunction,
    recv: &HirExpression,
    f32: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if f32 {
        writer.write("_faber_f32(");
    }
    writer.write(&format!("_faber_math(\"{}\", ", function.name()));
    generate_expr(codegen, recv, writer)?;
    writer.write(")");
    if f32 {
        writer.write(")");
    }
    Ok(())
}

/// Emit `_faber_atan2(y, x)` / `_faber_hypot(y, x)`, rounding an `f32` result.
pub(crate) fn write_binary_float(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    x: &HirExpression,
    name: &str,
    f32: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if f32 {
        writer.write("_faber_f32(");
    }
    writer.write("_faber_");
    writer.write(name);
    writer.write("(");
    generate_expr(codegen, recv, writer)?;
    writer.write(", ");
    generate_expr(codegen, x, writer)?;
    writer.write(")");
    if f32 {
        writer.write(")");
    }
    Ok(())
}

/// Whether any method call in the unit is a scalar math function.
pub(crate) fn module_uses(codegen: &PythonCodegen<'_>, hir: &HirModule) -> bool {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        found: bool,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::MethodCall(recv, name, _, args, _) = &expr.kind {
                let name = self.codegen.resolve_symbol(*name);
                if (args.is_empty()
                    && (classify(self.codegen, recv.ty, name).is_some()
                        || radix_codegen_shared::unsupported::lifted_tensor_math(
                            self.codegen.types,
                            recv.ty,
                            name,
                        )
                        .is_some()))
                    || (args.len() == 1
                        && (radix_codegen_shared::unsupported::scalar_atan2(
                            self.codegen.types,
                            recv.ty,
                            name,
                        ) || radix_codegen_shared::unsupported::scalar_hypot(
                            self.codegen.types,
                            recv.ty,
                            name,
                        )))
                {
                    self.found = true;
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        found: false,
    };
    finder.visit_program(hir);
    finder.found
}

const HELPER: &str = r#"import math as _faber_math_mod


def _faber_math(name, x, math=_faber_math_mod):
    try:
        if name == "sqrt":
            return math.sqrt(x)
        if name == "rsqrt":
            if x == 0.0:
                return math.copysign(float("inf"), x)
            return 1.0 / math.sqrt(x)
        if name == "exp":
            return math.exp(x)
        if name == "exp2":
            return math.exp2(x)
        if name == "ln":
            return math.log(x)
        if name == "log10":
            return math.log10(x)
        if name == "log2":
            return math.log2(x)
        if name == "expm1":
            return math.expm1(x)
        if name == "log1p":
            return math.log1p(x)
        if name == "sin":
            return math.sin(x)
        if name == "cos":
            return math.cos(x)
        if name == "cbrt":
            return math.cbrt(x)
        if name == "asin":
            return math.asin(x)
        if name == "acos":
            return math.acos(x)
        if name == "atan":
            return math.atan(x)
        if name == "sinh":
            return math.sinh(x)
        if name == "cosh":
            return math.cosh(x)
        if name == "tanh":
            return math.tanh(x)
        if name == "asinh":
            return math.asinh(x)
        if name == "acosh":
            return math.acosh(x)
        if name == "atanh":
            return math.atanh(x)
        return math.tan(x)
    except ValueError:
        if name in ("ln", "log10", "log2") and x == 0.0:
            return float("-inf")
        if name == "log1p" and x == -1.0:
            return float("-inf")
        if name == "atanh" and abs(x) == 1.0:
            return math.copysign(float("inf"), x)
        return float("nan")
    except OverflowError:
        if name == "sinh":
            return math.copysign(float("inf"), x)
        return float("inf")


def _faber_float_pow(base, exponent, math=_faber_math_mod):
    try:
        return math.pow(base, exponent)
    except ValueError:
        if base == 0.0 and exponent < 0.0:
            return math.copysign(float("inf"), base)
        return float("nan")
    except OverflowError:
        return float("inf")


def _faber_atan2(y, x, math=_faber_math_mod):
    return math.atan2(y, x)


def _faber_hypot(y, x, math=_faber_math_mod):
    return math.hypot(y, x)
"#;

/// Emit the scalar math helper when the unit uses it.
pub(crate) fn write_helpers(writer: &mut CodeWriter) {
    for line in HELPER.lines() {
        writer.writeln(line);
    }
    writer.newline();
}

#[cfg(test)]
#[path = "math_test.rs"]
mod math_test;
