//! C expression emission for binary32/binary64 literals, operators, and receiver intrinsics.
//!
//! `expr.rs` supplies analyzed numeric operands and dispatches float operations here, without
//! passing through MIR. Types and method symbols must belong to the emitter's type table and
//! name catalog; callers establish compatible widths, float receivers, and positional arguments.
//! Results pair C text with a float, truth, or integer carrier and sequencing metadata. Explicit
//! conversions live in `conversio.rs`, stores in `expr.rs`, and display in `text.rs` and `stmt.rs`.
//! This module does not typecheck operands or format run-time float output.
//!
//! Basic arithmetic and same-family comparisons use C operators. `runtime/c/faber.h` supplies
//! floored remainder, integer true division, exact integer/float comparisons, saturating rounding,
//! and width-specific value methods. Scalar math calls target libm. The runtime header disables
//! contraction for GCC and Clang; consumers must not enable fast-math and may need to link libm.
//! Cross-platform bit-for-bit libm agreement is not verified. IEEE widths and the default rounding
//! environment are assumptions of the generated program, not checks made by this emitter.
//!
//! Emission mutates pass-local runtime requirements and temporary names, but performs no I/O or
//! tool execution. Unsupported operators, methods, arities, and carriers return `CodegenError`;
//! delegated failures propagate and the caller discards the failed pass. Out-of-range type IDs
//! or symbols can panic in arena lookup. Data-dependent traps and IEEE special results belong to
//! the generated program, not to expression emission.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value, wrap};
use crate::helpers::Helper;
use radix_codegen_shared::CodegenError;
use radix_hir::{HirBinOp, HirCallArg};
use radix_intrinsics::IntrinsicMirKind;
use radix_lexer::Symbol;
use radix_types::{MirCollectionOp, MirMathFunction, TypeId};

/// Spell a binary64 value as a C `double` expression without changing emitter state.
///
/// Finite values use Rust's shortest round-trip debug digits, including the sign of
/// zero. Infinities use GCC/Clang builtins with explicit negation when negative.
/// NaNs use a canonical builtin: their payload and sign are not preserved. Reading
/// finite digits back at binary64 precision relies on the target C compiler.
pub(crate) fn c_double(value: f64) -> String {
    if value.is_nan() {
        "__builtin_nan(\"\")".to_owned()
    } else if value.is_infinite() {
        let inf = "__builtin_inf()";
        if value < 0.0 {
            format!("(-{inf})")
        } else {
            inf.to_owned()
        }
    } else {
        format!("{value:?}")
    }
}

/// Spell a binary32 value as a C `float` expression without first widening its digits.
///
/// Finite debug digits receive an `f` suffix to retain the declared width and signed
/// zero. Special values use the binary32 GCC/Clang builtins; NaN payload and sign are
/// not retained. Target parsing is assumed to round finite literals to binary32.
pub(crate) fn c_float(value: f32) -> String {
    if value.is_nan() {
        "__builtin_nanf(\"\")".to_owned()
    } else if value.is_infinite() {
        let inf = "__builtin_inff()";
        if value < 0.0 {
            format!("(-{inf})")
        } else {
            inf.to_owned()
        }
    } else {
        format!("{value:?}f")
    }
}

pub(crate) fn libm_name(function: MirMathFunction) -> Option<&'static str> {
    Some(match function {
        MirMathFunction::Abs => "fabs",
        MirMathFunction::Sqrt => "sqrt",
        MirMathFunction::Cbrt => "cbrt",
        MirMathFunction::Exp => "exp",
        MirMathFunction::Ln => "log",
        MirMathFunction::Log10 => "log10",
        MirMathFunction::Sin => "sin",
        MirMathFunction::Cos => "cos",
        MirMathFunction::Tan => "tan",
        MirMathFunction::Asin => "asin",
        MirMathFunction::Acos => "acos",
        MirMathFunction::Atan => "atan",
        MirMathFunction::Sinh => "sinh",
        MirMathFunction::Cosh => "cosh",
        MirMathFunction::Tanh => "tanh",
        MirMathFunction::Asinh => "asinh",
        MirMathFunction::Acosh => "acosh",
        MirMathFunction::Atanh => "atanh",
        MirMathFunction::Exp2 => "exp2",
        MirMathFunction::Log2 => "log2",
        MirMathFunction::Expm1 => "expm1",
        MirMathFunction::Log1p => "log1p",
        // Reciprocal square root is composed as `1.0 / sqrt(x)` in `float_math`.
        MirMathFunction::Rsqrt => "sqrt",
        // Sign and mode-independent ties-to-even rounding have no single-argument
        // portable libm entry point (`nearbyint` depends on the ambient rounding mode).
        MirMathFunction::Sign | MirMathFunction::Round => return None,
        MirMathFunction::Floor => "floor",
        MirMathFunction::Ceiling => "ceil",
        MirMathFunction::Truncate => "trunc",
    })
}

impl Emitter<'_> {
    /// Emit a binary64 literal and request float runtime support.
    /// The operand has no integer fold, store proof, or sequencing effect.
    pub(crate) fn float_literal(&mut self, value: f64) -> Operand {
        self.support.need(Helper::Float);
        Operand::new(c_double(value), Value::Float)
    }

    /// Emit an already-rounded binary32 literal and request float runtime support.
    /// Any narrowing from an analyzed binary64 carrier must happen before this call.
    pub(crate) fn float_literal32(&mut self, value: f32) -> Operand {
        self.support.need(Helper::Float);
        Operand::new(c_float(value), Value::Float32)
    }

    /// Negate a float expression, preserving its width and sequencing flag.
    /// The caller must supply a float carrier: this function does not check the tag,
    /// request support, or fold the result as an integer constant.
    pub(crate) fn float_negate(inner: &Operand) -> Operand {
        Operand::new(format!("(-{})", inner.text), inner.value).with_effect(inner.effect)
    }

    /// Emit an admitted float binary operator or integer true division (`÷`).
    ///
    /// Callers provide analyzed numeric operands with compatible float widths; this
    /// routine does not insert general integer-to-float conversions or reject mixed
    /// float widths. Arithmetic uses the float carrier selected from the operands;
    /// comparisons return truth, and integer true division returns binary64. Exact
    /// cross-family equality (`≅` / `≇`) and ordering use integer/float helpers instead
    /// of C's lossy integer promotion. Relative-tolerance equality lives in `expr.rs`.
    /// Binary32 wins if either carrier is binary32; compatibility is an upstream obligation,
    /// not a check here. Narrow-integer true division is rounded by `binary` after this
    /// helper. Most paths sequence operands in supplied order; the
    /// cross-family equality path instead places the integer first, even when it was on the right.
    /// Runtime support and any sequencing prelude are recorded during emission.
    ///
    /// # Errors
    /// Rejects operators outside the float subset and propagates sequencing failures.
    /// A zero integer divisor becomes a runtime trap; float division follows C/IEEE
    /// behavior without a zero guard.
    pub(crate) fn float_binary(
        &mut self,
        op: HirBinOp,
        l: Operand,
        r: Operand,
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::Float);
        let integer = |operand: &Operand| matches!(operand.value, Value::Int | Value::Exact);
        let effect = l.effect || r.effect;
        let is_float = |value: Value| matches!(value, Value::Float | Value::Float32);
        let both_float = is_float(l.value) && is_float(r.value);
        // The result tag follows binary32 if either carrier has that width.
        // Compatible operand widths must already be established by the caller.
        let f32_result = l.value == Value::Float32 || r.value == Value::Float32;
        let float_value = if f32_result {
            Value::Float32
        } else {
            Value::Float
        };
        // The helper's integer-first ABI avoids rounding large integers to binary64 before
        // comparison. This path also passes that order to sequence, rather than retaining the
        // original left/right order when the integer was on the right.
        if matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq) && (integer(&l) || integer(&r))
        {
            self.support.need(Helper::Approx);
            let (exact, float) = if integer(&l) { (l, r) } else { (r, l) };
            let mut operands = [exact, float];
            let prelude = self.sequence(&mut operands)?;
            let [exact, float] = operands;
            let call = format!("faber_int_eq_float({}, {})", exact.text, float.text);
            let text = if op == HirBinOp::ApproxNotEq {
                format!("(!{call})")
            } else {
                call
            };
            return Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect));
        }
        let (call, value): (fn(&str, &str) -> String, Value) = match op {
            // `÷` on integers: both become binary64, and a zero divisor traps.
            HirBinOp::TrueDiv if integer(&l) && integer(&r) => {
                (|a, b| format!("faber_true_div({a}, {b})"), Value::Float)
            }
            HirBinOp::TrueDiv | HirBinOp::Div if both_float => {
                (|a, b| format!("({a} / {b})"), float_value)
            }
            HirBinOp::Add if both_float => (|a, b| format!("({a} + {b})"), float_value),
            HirBinOp::Sub if both_float => (|a, b| format!("({a} - {b})"), float_value),
            HirBinOp::Mul if both_float => (|a, b| format!("({a} * {b})"), float_value),
            HirBinOp::Mod if both_float => {
                (|a, b| format!("faber_fmod_f64({a}, {b})"), float_value)
            }
            HirBinOp::Lt if both_float => (|a, b| format!("({a} < {b})"), Value::Truth),
            HirBinOp::Gt if both_float => (|a, b| format!("({a} > {b})"), Value::Truth),
            HirBinOp::LtEq if both_float => (|a, b| format!("({a} <= {b})"), Value::Truth),
            HirBinOp::GtEq if both_float => (|a, b| format!("({a} >= {b})"), Value::Truth),
            HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq if both_float => {
                (|a, b| format!("({a} == {b})"), Value::Truth)
            }
            HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq if both_float => {
                (|a, b| format!("({a} != {b})"), Value::Truth)
            }

            // An integer against a float compares true values; C would round
            // the integer to binary64 first.
            HirBinOp::Lt if integer(&l) => {
                (|a, b| format!("faber_int_lt_float({a}, {b})"), Value::Truth)
            }
            HirBinOp::Gt if integer(&l) => {
                (|a, b| format!("faber_int_gt_float({a}, {b})"), Value::Truth)
            }
            HirBinOp::LtEq if integer(&l) => {
                (|a, b| format!("faber_int_le_float({a}, {b})"), Value::Truth)
            }
            HirBinOp::GtEq if integer(&l) => {
                (|a, b| format!("faber_int_ge_float({a}, {b})"), Value::Truth)
            }
            HirBinOp::Lt if integer(&r) => {
                (|a, b| format!("faber_int_gt_float({b}, {a})"), Value::Truth)
            }
            HirBinOp::Gt if integer(&r) => {
                (|a, b| format!("faber_int_lt_float({b}, {a})"), Value::Truth)
            }
            HirBinOp::LtEq if integer(&r) => {
                (|a, b| format!("faber_int_ge_float({b}, {a})"), Value::Truth)
            }
            HirBinOp::GtEq if integer(&r) => {
                (|a, b| format!("faber_int_le_float({b}, {a})"), Value::Truth)
            }
            _ => return Err(not_yet("float operation outside the subset")),
        };
        let mut operands = [l, r];
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        let text = call(&l.text, &r.text);
        // Remainder needs the width-specific helper to round its result at binary32.
        // The mixed comparison helpers can instead promote a binary32 input exactly.
        let text = if f32_result {
            text.replace("faber_fmod_f64", "faber_fmod_f32")
        } else {
            text
        };
        // A truth operand carries its own parentheses; the helper calls are
        // wrapped here, the C comparisons already are.
        let text = if value == Value::Truth && text.starts_with("faber_") {
            format!("({text})")
        } else {
            text
        };
        Ok(Operand::new(wrap(&prelude, &text), value).with_effect(effect))
    }

    /// Resolve a float receiver method through the intrinsic catalog and emit its call.
    ///
    /// `receiver_ty` and `method` use this emitter's type/symbol namespaces; the caller
    /// supplies a float carrier at the matching width and normalized positional arguments.
    /// Catalog lookup checks name and arity, but this emitter does not inspect argument names,
    /// spread flags, or access markers: normalization is the caller's responsibility. Rounding
    /// returns `Value::Int`: runtime helpers saturate to signed 64-bit range and map NaN to zero;
    /// nearest uses `rint` (ties-to-even in the default rounding mode). Binary32 rounding widens
    /// exactly to the same double-based helpers. Scalar math, power, approximation, and
    /// float-valued methods keep their own result contracts below.
    ///
    /// # Errors
    /// Rejects an unknown catalog entry, unsupported method kind, wrong argument arity
    /// or carrier in a delegated path, and recursive argument-emission failures.
    ///
    /// # Panics
    /// Panics if `method` is outside the name catalog's interner or intrinsic lookup visits a
    /// type ID outside the emitter's type table.
    pub(crate) fn float_method(
        &mut self,
        receiver: Operand,
        receiver_ty: TypeId,
        method: Symbol,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let name = self.names.resolve_symbol(method).to_owned();
        let is_rounding_glyph = name.starts_with("__faber_glyph_round:");
        let lookup_name = if name == "__faber_glyph_power:direct" {
            "power"
        } else {
            name.strip_prefix("__faber_glyph_round:").unwrap_or(&name)
        };
        let Some(entry) = radix_intrinsics::lookup_method_for_type_id(
            receiver_ty,
            self.types,
            lookup_name,
            args.len(),
        ) else {
            return Err(not_yet("method call"));
        };
        let is32 = receiver.value == Value::Float32;
        let suffix = if is32 { "f32" } else { "f64" };
        let float_value = if is32 { Value::Float32 } else { Value::Float };
        if lookup_name == "power" {
            return Err(not_yet("failable scalar arithmetic method"));
        }
        let mode_and_helper = match entry.mir_kind {
            IntrinsicMirKind::Collection(MirCollectionOp::Floor) => (0, "faber_floor_i64"),
            IntrinsicMirKind::Collection(MirCollectionOp::Ceiling) => (1, "faber_ceil_i64"),
            IntrinsicMirKind::Collection(MirCollectionOp::Round) => (3, "faber_nearest_i64"),
            IntrinsicMirKind::Collection(MirCollectionOp::Truncate) => (2, "faber_trunc_i64"),
            IntrinsicMirKind::Collection(MirCollectionOp::ScalarMath(function)) => {
                return self.float_math(function, &receiver, is32, float_value);
            }
            IntrinsicMirKind::FloatClassification(predicate) => {
                self.support.need(Helper::Float);
                let func = match predicate {
                    radix_types::FloatClassification::Finite => "isfinite",
                    radix_types::FloatClassification::Infinite => "isinf",
                    radix_types::FloatClassification::Nan => "isnan",
                };
                return Ok(
                    Operand::new(format!("({func}({}) != 0)", receiver.text), Value::Truth)
                        .with_effect(receiver.effect),
                );
            }
            IntrinsicMirKind::Collection(MirCollectionOp::Approximate) => {
                return self.float_approx(receiver, args);
            }
            _ => {
                return self.float_value_method(
                    entry.mir_kind,
                    receiver,
                    suffix,
                    float_value,
                    args,
                );
            }
        };
        if is_rounding_glyph {
            self.support.need(Helper::Float);
            self.support.need_ints();
            let effect = receiver.effect;
            Ok(Operand::new(
                format!("{}({})", mode_and_helper.1, receiver.text),
                Value::Int,
            )
            .with_effect(effect))
        } else {
            self.support.need(Helper::Conv);
            self.support.need(Helper::Types);
            self.support.need_ints();
            let slot = format!("faber_r{}", self.temps);
            self.temps += 1;
            let exact = format!("faber_v{}", self.temps);
            self.temps += 1;
            let payload =
                self.text_literal(radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE)?;
            let route =
                self.fault_route_kind(&payload, radix_runtime_contract::trap::TrapKind::Conversion);
            let text = format!(
                "(__extension__ ({{ faber_i128 {exact} = 0; int64_t {slot} = 0; \
                 if (faber_try_float_int((double)({}), {}, INT64_MIN, INT64_MAX, &{exact}) != 0) {{ {route} }} \
                 else {{ {slot} = (int64_t){exact}; }} {slot}; }}))",
                receiver.text, mode_and_helper.0
            );
            Ok(Operand::new(text, Value::Int).with_effect(true))
        }
    }

    /// Map a scalar math operation to libm at the receiver's declared width.
    /// `is32` and `float_value` must agree with the receiver. Includes absolute value,
    /// square/cube root, exponentials, logarithms, and trigonometry. No domain guard is emitted:
    /// domain/range behavior comes from the target libm rather than a Faber trap check. Preserves
    /// the receiver's effect flag, without adding one merely for calling a math function.
    fn float_math(
        &mut self,
        function: MirMathFunction,
        receiver: &Operand,
        is32: bool,
        float_value: Value,
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::Float);
        let Some(base) = libm_name(function) else {
            return Err(not_yet("scalar math function"));
        };
        let call = if is32 {
            format!("{base}f({})", receiver.text)
        } else {
            format!("{base}({})", receiver.text)
        };
        let call = if function == MirMathFunction::Rsqrt {
            format!("(1.0 / {call})")
        } else {
            call
        };
        Ok(Operand::new(call, float_value).with_effect(receiver.effect))
    }

    /// Emit explicit absolute-tolerance comparison, with all three values cast to double.
    /// Unlike `≈`, this uses the supplied tolerance, not a relative scale. Exactly two
    /// arguments are required and both must have integer or float carriers; negative
    /// tolerances and NaNs receive no separate guard. Sequences receiver, other value,
    /// and tolerance in that order when their effect flags require temporaries. Integer values
    /// are deliberately converted to double here; this is not exact cross-family equality.
    ///
    /// # Errors
    /// Rejects arity other than two or a nonnumeric argument. Expression and sequencing errors
    /// propagate; a negative tolerance is left to the emitted comparison, not rejected.
    fn float_approx(
        &mut self,
        receiver: Operand,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let [other, tolerance] = args else {
            return Err(unsupported("approximate comparison arity"));
        };
        let other = self.expr(&other.expr)?;
        let tolerance = self.expr(&tolerance.expr)?;
        let numeric = |operand: &Operand| {
            matches!(
                operand.value,
                Value::Int | Value::Exact | Value::Float | Value::Float32
            )
        };
        if !numeric(&other) || !numeric(&tolerance) {
            return Err(not_yet("approximate comparison of a non-numeric value"));
        }
        self.support.need(Helper::Float);
        let effect = receiver.effect || other.effect || tolerance.effect;
        let mut operands = [receiver, other, tolerance];
        let prelude = self.sequence(&mut operands)?;
        let [receiver, other, tolerance] = operands;
        let call = format!(
            "(fabs((double){} - (double){}) <= (double){})",
            receiver.text, other.text, tolerance.text
        );
        Ok(Operand::new(wrap(&prelude, &call), Value::Truth).with_effect(effect))
    }

    /// Emit `potentia` with one float exponent and a width-specific `pow` wrapper.
    /// `suffix` must be `f32` or `f64` and match `float_value` and the receiver; analysis
    /// must already have reconciled exponent width. No domain guard is emitted; base precedes
    /// exponent in the sequencing list, and both effect flags are retained.
    ///
    /// # Errors
    /// Rejects arity other than one and non-float exponents; propagates expression and sequencing
    /// errors. A mismatched float width is not rejected here.
    #[expect(
        dead_code,
        reason = "failable scalar arithmetic fails closed until error-channel lowering"
    )]
    fn float_power(
        &mut self,
        receiver: Operand,
        suffix: &str,
        float_value: Value,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let [arg] = args else {
            return Err(unsupported("float potentia without one argument"));
        };
        let exponent = self.expr(&arg.expr)?;
        if !matches!(exponent.value, Value::Float | Value::Float32) {
            return Err(not_yet("float potentia exponent that is not a float"));
        }
        self.support.need(Helper::Float);
        let effect = receiver.effect || exponent.effect;
        let mut operands = [receiver, exponent];
        let prelude = self.sequence(&mut operands)?;
        let [base, exponent] = operands;
        let call = format!("faber_pow_{suffix}({}, {})", base.text, exponent.text);
        Ok(Operand::new(wrap(&prelude, &call), float_value).with_effect(effect))
    }

    /// Emit float-valued absolute value, sign, minimum, or maximum via runtime helpers.
    /// The catalog caller establishes arity; `suffix` and `float_value` must match the
    /// receiver width. Min/max require a float argument and sequence it after the receiver.
    /// Runtime helpers propagate NaN, distinguish signed zero for min/max, and map signed
    /// zero to signed one for signum. Effect flags combine receiver and min/max argument;
    /// helper calls do not themselves add an ordering effect.
    ///
    /// # Errors
    /// Rejects unknown kinds, missing min/max arguments, or non-float min/max arguments;
    /// propagates expression and sequencing errors. Extra arguments and width compatibility
    /// are left to the catalog and analyzed caller, respectively.
    fn float_value_method(
        &mut self,
        kind: IntrinsicMirKind,
        receiver: Operand,
        suffix: &str,
        float_value: Value,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::Float);
        let effect = receiver.effect;
        let text = match kind {
            IntrinsicMirKind::Collection(MirCollectionOp::Absolute) => {
                format!("faber_abs_{suffix}({})", receiver.text)
            }
            IntrinsicMirKind::Collection(MirCollectionOp::Signum) => {
                format!("faber_signum_{suffix}({})", receiver.text)
            }
            IntrinsicMirKind::Collection(MirCollectionOp::Minimum | MirCollectionOp::Maximum) => {
                let Some(arg) = args.first() else {
                    return Err(not_yet("float method outside the subset"));
                };
                let helper =
                    if matches!(kind, IntrinsicMirKind::Collection(MirCollectionOp::Minimum)) {
                        "faber_minimum"
                    } else {
                        "faber_maximum"
                    };
                let mut operands = [receiver, self.expr(&arg.expr)?];
                if !matches!(operands[1].value, Value::Float | Value::Float32) {
                    return Err(not_yet("float method argument that is not a float"));
                }
                let prelude = self.sequence(&mut operands)?;
                let [left, right] = operands;
                let effect = effect || right.effect;
                let call = format!("{helper}_{suffix}({}, {})", left.text, right.text);
                return Ok(Operand::new(wrap(&prelude, &call), float_value).with_effect(effect));
            }
            IntrinsicMirKind::Collection(MirCollectionOp::Atan2 | MirCollectionOp::Hypot) => {
                let Some(arg) = args.first() else {
                    return Err(not_yet("float method outside the subset"));
                };
                let mut operands = [receiver, self.expr(&arg.expr)?];
                if !matches!(operands[1].value, Value::Float | Value::Float32) {
                    return Err(not_yet("float method argument that is not a float"));
                }
                self.support.need(Helper::Float);
                let prelude = self.sequence(&mut operands)?;
                let [y, x] = operands;
                let effect = effect || x.effect;
                let name = if matches!(kind, IntrinsicMirKind::Collection(MirCollectionOp::Hypot)) {
                    "hypot"
                } else {
                    "atan2"
                };
                // An `f32` pair computes in double and rounds back, as the runner does.
                let call = if float_value == Value::Float32 {
                    format!("(float){name}((double)({}), (double)({}))", y.text, x.text)
                } else {
                    format!("{name}({}, {})", y.text, x.text)
                };
                return Ok(Operand::new(wrap(&prelude, &call), float_value).with_effect(effect));
            }
            IntrinsicMirKind::Collection(MirCollectionOp::Fma) => {
                let [b_arg, c_arg] = args else {
                    return Err(not_yet("float method outside the subset"));
                };
                let mut operands = [receiver, self.expr(&b_arg.expr)?, self.expr(&c_arg.expr)?];
                if !matches!(operands[1].value, Value::Float | Value::Float32)
                    || !matches!(operands[2].value, Value::Float | Value::Float32)
                {
                    return Err(not_yet("float method argument that is not a float"));
                }
                self.support.need(Helper::Float);
                let prelude = self.sequence(&mut operands)?;
                let [a, b, c] = operands;
                let effect = effect || b.effect || c.effect;
                let call = if float_value == Value::Float32 {
                    format!(
                        "fmaf((float)({}), (float)({}), (float)({}))",
                        a.text, b.text, c.text
                    )
                } else {
                    format!("fma({}, {}, {})", a.text, b.text, c.text)
                };
                return Ok(Operand::new(wrap(&prelude, &call), float_value).with_effect(effect));
            }
            _ => return Err(not_yet("float method outside the subset")),
        };
        Ok(Operand::new(text, float_value).with_effect(effect))
    }
}
