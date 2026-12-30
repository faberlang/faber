//! Runtime intrinsic call dispatch, scalar math functions, and extrema.

use super::convert::RoundMode;
use super::ops::{convert, exact, int_const};
use super::{Body, RangeCheck, Slot, Val};
use crate::LowerError;
use crate::lane::types::{
    Carrier, carrier, half_float_format, impossible, internal, native_fma_carrier, not_yet,
    rounds_f32,
};
use radix_kir::build::expr;
use radix_kir::fold::{Domain, Fold, FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::{CompareOp, Constant, FaultRecord, MathFn, StorePolicy, UnaryOp};
use radix_kir::param::AlignFact;
use radix_kir::size::Size;
use radix_kir::types::AccessWidth;
use radix_kir::{Expr, FAULT_FATAL_ARITHMETIC, Place, ScalarType, Stmt};
use radix_mir::{
    MirCollectionOp, MirConstant, MirIntrinsic, MirOperand, MirPlace, MirPlaceBase, MirRuntimeCall,
    MirShapedCompare, MirType, MirVectorOp,
};
use radix_types::shaped_compare::ShapedCompareBroadcast;
use radix_types::{IndexExpr, MirMathFunction};

/// The variant path of an intrinsic without its operands.
///
/// Math collection ops name their function as the source spells it
/// (`expm1`, `hypot`), not the variant Debug: these strings are the reason a
/// device run refuses, so the operation name must survive to the
/// source-facing diagnostic unchanged.
pub(super) fn intrinsic_name(intrinsic: &MirIntrinsic) -> String {
    if let MirIntrinsic::Collection(op) = intrinsic {
        match op {
            MirCollectionOp::ScalarMath(function) => {
                return format!("scalar math `{}`", function.name());
            }
            MirCollectionOp::TensorMath(function) => {
                return format!("tensor math `{}`", function.name());
            }
            MirCollectionOp::TensorMath2(function) => {
                return format!("tensor math `{}`", function.name());
            }
            MirCollectionOp::Atan2 => return "atan2".to_owned(),
            MirCollectionOp::Hypot => return "hypot".to_owned(),
            MirCollectionOp::Ldexp | MirCollectionOp::TensorLdexp => {
                return "ldexp".to_owned();
            }
            MirCollectionOp::Fma | MirCollectionOp::TensorFma => {
                return "fma".to_owned();
            }
            _ => {}
        }
    }
    let text = format!("{intrinsic:?}");
    let Some(at) = text.find(" {") else {
        return text;
    };
    let head = &text[..at];
    let open = head
        .matches('(')
        .count()
        .saturating_sub(head.matches(')').count());
    format!("{head}{}", ")".repeat(open))
}

impl Body<'_> {
    pub(super) fn runtime_call(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
    ) -> Result<(), LowerError> {
        if !matches!(call.intrinsic, MirIntrinsic::Convert(_))
            && call.args.iter().any(|operand| {
                radix_mir::local_ty::operand_ty(self.function(), operand)
                    .and_then(|ty| crate::lane::types::param_float_format(self.types(), ty))
                    .is_some()
            })
        {
            return Err(not_yet("intrinsic on a parameterized float"));
        }
        match &call.intrinsic {
            MirIntrinsic::Convert(conversion) => {
                let destination =
                    destination.ok_or_else(|| internal("a conversion without a destination"))?;
                self.convert(destination, conversion, &call.args)
            }
            MirIntrinsic::Panic | MirIntrinsic::Abort if destination.is_none() => {
                // The panic or `mori` abort ends the lane through its site; the
                // terminator that follows it is dead.
                let slot = self.checked_slot("a panic")?;
                self.push(Stmt::Fault(FaultRecord {
                    code: slot,
                    detail: None,
                }));
                Ok(())
            }
            MirIntrinsic::Assert if destination.is_none() => {
                // The top-of-kernel checks stay in the device body (a device
                // caller inlines them into its own lane), so the assert keeps
                // its fault site: a false condition ends the lane through it
                // and the host raises the site's message after the launch. A
                // message that is not constant text owns no site (the lane
                // cannot render it) and is refused by name.
                let [condition, ..] = &call.args[..] else {
                    return Err(internal("an assert with no condition"));
                };
                if call.args.len() > 2 {
                    return Err(internal("an assert with more than two arguments"));
                }
                if call.args.len() > 1
                    && !matches!(&call.args[1], MirOperand::Constant(MirConstant::String(_)))
                {
                    return Err(not_yet(
                        "an assert whose failure message is not constant text in a lane body",
                    ));
                }
                let value = self.operand(condition, Some(Carrier::Bool))?;
                if value.carrier != Carrier::Bool {
                    return Err(internal("an assert on a value that is not a flag"));
                }
                let slot = self.checked_slot("an assert")?;
                self.fault_with(expr::not(value.expr), slot, None);
                Ok(())
            }
            MirIntrinsic::Collection(
                op @ (MirCollectionOp::Floor
                | MirCollectionOp::Ceiling
                | MirCollectionOp::Round
                | MirCollectionOp::Truncate),
            ) => self.rounding_intrinsic(destination, *op, &call.args),
            MirIntrinsic::Collection(MirCollectionOp::ScalarMath(function)) => {
                let destination =
                    destination.ok_or_else(|| internal("scalar math without a destination"))?;
                self.scalar_math(destination, *function, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::SinCos) => {
                let destination =
                    destination.ok_or_else(|| internal("sincos without a destination"))?;
                self.scalar_sincos(destination, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::Atan2) => {
                let destination =
                    destination.ok_or_else(|| internal("atan2 without a destination"))?;
                self.atan2(destination, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::Hypot) => {
                let destination =
                    destination.ok_or_else(|| internal("hypot without a destination"))?;
                self.hypot(destination, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::Ldexp) => {
                let destination =
                    destination.ok_or_else(|| internal("ldexp without a destination"))?;
                self.ldexp(destination, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::Fma) => {
                let destination =
                    destination.ok_or_else(|| internal("fma without a destination"))?;
                self.fma(destination, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::Signum) => {
                let destination =
                    destination.ok_or_else(|| internal("sign without a destination"))?;
                self.sign(destination, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::Absolute) => {
                let destination =
                    destination.ok_or_else(|| internal("absolute without a destination"))?;
                self.absolute(destination, &call.args)
            }
            MirIntrinsic::Collection(
                op @ (MirCollectionOp::Maximum | MirCollectionOp::Minimum),
            ) => {
                let destination =
                    destination.ok_or_else(|| internal("an extremum without a destination"))?;
                self.extremum(destination, *op == MirCollectionOp::Maximum, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorFill) => {
                self.tensor_fill(destination, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat) => {
                self.tensor_from_flat(destination, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorReshape) => {
                let destination =
                    destination.ok_or_else(|| internal("a reshape without a destination"))?;
                self.tensor_reshape_view(destination, &call.args, call.return_ty)
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorSliceVectorLoad) => {
                let destination = destination
                    .ok_or_else(|| internal("a tensor slice vector load without a destination"))?;
                self.tensor_slice_vector_load(destination, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorSliceVectorStore) => {
                self.tensor_slice_vector_store(&call.args)
            }
            MirIntrinsic::TensorPermute(map) => {
                let destination =
                    destination.ok_or_else(|| internal("a permute without a destination"))?;
                self.tensor_permute_view(destination, &call.args, call.return_ty, map)
            }
            MirIntrinsic::ShapedCompare(compare) => {
                let destination =
                    destination.ok_or_else(|| internal("shaped compare without a destination"))?;
                self.shaped_compare(destination, *compare, &call.args)
            }
            MirIntrinsic::WordBit(op) => {
                let destination =
                    destination.ok_or_else(|| internal("word bit op without a destination"))?;
                self.word_bit(destination, *op, call.return_ty, &call.args)
            }
            MirIntrinsic::VectorOp(MirVectorOp::IntDot { a_signed, b_signed }) => {
                let [a, b] = &call.args[..] else {
                    return Err(internal("dot4 with other than two arguments"));
                };
                let destination =
                    destination.ok_or_else(|| internal("dot4 without a destination"))?;
                let lanes = |this: &mut Self, operand| -> Result<[Expr; 4], LowerError> {
                    let values: Vec<Expr> = this
                        .vector_operand_width(operand, 4)?
                        .into_iter()
                        .map(|v| v.expr)
                        .collect();
                    values
                        .try_into()
                        .map_err(|_| internal("dot4 operand does not have four lanes"))
                };
                let a = lanes(self, a)?;
                let b = lanes(self, b)?;
                let Expr::IntDot {
                    a,
                    b,
                    acc,
                    a_signed,
                    b_signed,
                } = expr::int_dot_lanes(a, b, *a_signed, *b_signed)
                else {
                    return Err(internal("dot4 builder returned a non-dot expression"));
                };
                // The lane simplifier folds constant bitwise expressions to i64 literals.
                // Retain the packed words' u32 types even when every lane is constant.
                let dot = expr::int_dot(
                    convert(*a, ScalarType::U32),
                    convert(*b, ScalarType::U32),
                    *acc,
                    a_signed,
                    b_signed,
                );
                self.store_place(
                    destination,
                    Val {
                        expr: convert(dot, ScalarType::I64),
                        carrier: Carrier::Int,
                    },
                    RangeCheck::AlreadyInRange,
                )
            }
            other => Err(not_yet(format!(
                "the runtime call {}",
                intrinsic_name(other)
            ))),
        }
    }

    fn rounding_intrinsic(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
    ) -> Result<(), LowerError> {
        let destination = destination.ok_or_else(|| internal("rounding without a destination"))?;
        let [receiver] = args else {
            return Err(internal("rounding with other than one argument"));
        };
        let value = self.operand(receiver, None)?;
        if !value.carrier.is_float() {
            return Err(not_yet("numeric rounding of a value that is not a float"));
        }
        let target_ty = self.place_type(destination)?;
        let mode = match op {
            MirCollectionOp::Floor => RoundMode::Floor,
            MirCollectionOp::Ceiling => RoundMode::Ceil,
            MirCollectionOp::Round => RoundMode::HalfEven,
            MirCollectionOp::Truncate => RoundMode::Trunc,
            _ => return Err(internal("a non-rounding collection op in rounding arm")),
        };
        if matches!(
            self.types().get(target_ty.semantic_id()),
            radix_types::Type::Primitive(radix_types::Primitive::Float)
                | radix_types::Type::SizedNumeric(radix_types::Primitive::Float, _)
                | radix_types::Type::PolicyFloat(..)
                | radix_types::Type::RangedFloat { .. }
        ) {
            let float_ty = if value.carrier == Carrier::F32 {
                ScalarType::F32
            } else {
                ScalarType::F64
            };
            let rounded = self.round_float_val(value, float_ty, mode);
            let result = self.round_result(rounded, target_ty)?;
            let result = self.bind(result);
            return self.store_place(destination, result, RangeCheck::Required);
        }
        self.rounded_float_to_int(
            destination,
            target_ty,
            None,
            mode,
            value,
            FAULT_FATAL_ARITHMETIC,
            false,
        )
    }

    pub(super) fn place_type(&self, place: &MirPlace) -> Result<MirType, LowerError> {
        if let Some(ty) = self.record_field_type(place)? {
            return Ok(ty);
        }
        if !place.projections.is_empty() {
            return Err(not_yet("a call result stored through a projection"));
        }
        Ok(self.slot_of(place)?.1)
    }

    fn eval_scalar_math(
        &mut self,
        function: MirMathFunction,
        value: Val,
        ty: ScalarType,
        carrier: Carrier,
    ) -> Result<Val, LowerError> {
        let flit = |v: f64| Expr::Const(Constant::Float { ty, value: v });
        let x = self.coerce(value, carrier)?;
        let x = self.bind(Val { expr: x, carrier }).expr;
        let expr = match function {
            MirMathFunction::Abs => expr::math1(MathFn::Abs, x),
            MirMathFunction::Sqrt => expr::math1(MathFn::Sqrt, x),
            MirMathFunction::Rsqrt => expr::math1(MathFn::Rsqrt, x),
            MirMathFunction::Exp => expr::math1(MathFn::Exp, x),
            MirMathFunction::Ln => expr::math1(MathFn::Log, x),
            MirMathFunction::Log10 => {
                expr::div(expr::math1(MathFn::Log, x), flit(std::f64::consts::LN_10))
            }
            MirMathFunction::Sin => expr::math1(MathFn::Sin, x),
            MirMathFunction::Cos => expr::math1(MathFn::Cos, x),
            MirMathFunction::Tan => expr::div(
                expr::math1(MathFn::Sin, x.clone()),
                expr::math1(MathFn::Cos, x),
            ),
            MirMathFunction::Atan => expr::math2(MathFn::Atan2, x, flit(1.0)),
            MirMathFunction::Asin => {
                let one_minus = expr::sub(flit(1.0), expr::mul(x.clone(), x.clone()));
                expr::math2(MathFn::Atan2, x, expr::math1(MathFn::Sqrt, one_minus))
            }
            MirMathFunction::Acos => {
                let one_minus = expr::sub(flit(1.0), expr::mul(x.clone(), x.clone()));
                expr::math2(MathFn::Atan2, expr::math1(MathFn::Sqrt, one_minus), x)
            }
            MirMathFunction::Sinh if carrier == Carrier::F32 => {
                // A polynomial avoids cancellation near zero; splitting the
                // exponential keeps the result finite up to the sinh limit.
                let ax = expr::math1(MathFn::Abs, x.clone());
                let x2 = expr::mul(x.clone(), x.clone());
                let poly = expr::mul(
                    x.clone(),
                    expr::add(
                        flit(1.0),
                        expr::mul(
                            x2.clone(),
                            expr::add(
                                flit(1.0 / 6.0),
                                expr::mul(
                                    x2.clone(),
                                    expr::add(
                                        flit(1.0 / 120.0),
                                        expr::mul(
                                            x2.clone(),
                                            expr::add(
                                                flit(1.0 / 5040.0),
                                                expr::mul(
                                                    x2.clone(),
                                                    expr::add(
                                                        flit(1.0 / 362880.0),
                                                        expr::mul(x2, flit(1.0 / 39916800.0)),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                );
                let e = self
                    .bind(Val {
                        expr: expr::math1(MathFn::Exp, expr::mul(ax.clone(), flit(0.5))),
                        carrier,
                    })
                    .expr;
                let magnitude = expr::sub(
                    expr::mul(expr::mul(e.clone(), flit(0.5)), e),
                    expr::mul(flit(0.5), expr::math1(MathFn::Exp, expr::neg(ax.clone()))),
                );
                let signed = expr::select(
                    Expr::compare(CompareOp::Lt, x.clone(), flit(0.0)),
                    expr::neg(magnitude.clone()),
                    magnitude,
                );
                expr::select(Expr::compare(CompareOp::Lt, ax, flit(1.0)), poly, signed)
            }
            MirMathFunction::Cosh if carrier == Carrier::F32 => {
                let ax = expr::math1(MathFn::Abs, x);
                let e = self
                    .bind(Val {
                        expr: expr::math1(MathFn::Exp, expr::mul(ax.clone(), flit(0.5))),
                        carrier,
                    })
                    .expr;
                expr::add(
                    expr::mul(expr::mul(e.clone(), flit(0.5)), e),
                    expr::mul(flit(0.5), expr::math1(MathFn::Exp, expr::neg(ax))),
                )
            }
            MirMathFunction::Sinh => expr::mul(
                flit(0.5),
                expr::sub(
                    expr::math1(MathFn::Exp, x.clone()),
                    expr::math1(MathFn::Exp, expr::neg(x)),
                ),
            ),
            MirMathFunction::Cosh => expr::mul(
                flit(0.5),
                expr::add(
                    expr::math1(MathFn::Exp, x.clone()),
                    expr::math1(MathFn::Exp, expr::neg(x)),
                ),
            ),
            MirMathFunction::Tanh => expr::math1(MathFn::Tanh, x),
            MirMathFunction::Exp2 => expr::math1(MathFn::Exp2, x),
            MirMathFunction::Log2 => expr::math1(MathFn::Log2, x),
            MirMathFunction::Sign => {
                let (bits_ty, sign_mask, one_bits) = match carrier {
                    Carrier::F32 => (ScalarType::U32, 0x8000_0000_i128, 0x3f80_0000_i128),
                    Carrier::F64 => (
                        ScalarType::U64,
                        0x8000_0000_0000_0000_i128,
                        0x3ff0_0000_0000_0000_i128,
                    ),
                    _ => return Err(not_yet("scalar sign over a non-float carrier")),
                };
                let bits = expr::bitcast(x.clone(), bits_ty);
                let signed_one = expr::bitcast(
                    expr::bit_or(
                        expr::bit_and(bits, expr::lit_int(bits_ty, sign_mask)),
                        expr::lit_int(bits_ty, one_bits),
                    ),
                    ty,
                );
                expr::select(expr::eq(x.clone(), x.clone()), signed_one, x)
            }
            MirMathFunction::Floor => {
                self.round_float_val(Val { expr: x, carrier }, ty, RoundMode::Floor)
                    .expr
            }
            MirMathFunction::Ceiling => {
                self.round_float_val(Val { expr: x, carrier }, ty, RoundMode::Ceil)
                    .expr
            }
            MirMathFunction::Round => {
                self.round_float_val(Val { expr: x, carrier }, ty, RoundMode::HalfEven)
                    .expr
            }
            MirMathFunction::Truncate => {
                self.round_float_val(Val { expr: x, carrier }, ty, RoundMode::Trunc)
                    .expr
            }
            // The refusal names the operation as the source spells it
            // (`expm1`), not the Rust variant: it is the reason a device run
            // refuses, so the name must survive to the source-facing
            // diagnostic unchanged.
            unnamed => {
                return Err(not_yet(format!(
                    "the scalar math function `{}` in a lane body",
                    unnamed.name()
                )));
            }
        };
        Ok(Val { expr, carrier })
    }

    fn scalar_math(
        &mut self,
        destination: &MirPlace,
        function: MirMathFunction,
        args: &[MirOperand],
    ) -> Result<(), LowerError> {
        let [operand] = args else {
            return Err(internal("scalar math with other than one argument"));
        };
        let value = self.operand(operand, None)?;
        if matches!(value.carrier, Carrier::D64 | Carrier::Wide)
            && function == MirMathFunction::Sqrt
        {
            let result = self.decimal_sqrt(value)?;
            return self.store_place(destination, result, RangeCheck::Required);
        }
        if !value.carrier.is_float() {
            return Err(not_yet("scalar math of a value that is not a float"));
        }
        let value = self.bind(value);
        let destination_ty = self.place_type(destination)?;
        let narrow = value.carrier == Carrier::F32
            && (rounds_f32(self.types(), destination_ty)
                || half_float_format(self.types(), destination_ty).is_some());
        let computed = match function {
            MirMathFunction::Abs if value.carrier == Carrier::F32 => Val {
                expr: expr::math1(MathFn::Abs, value.expr),
                carrier: Carrier::F32,
            },
            MirMathFunction::Sqrt if narrow => Val {
                expr: expr::math1(MathFn::Sqrt, value.expr),
                carrier: Carrier::F32,
            },
            other if narrow && self.bindings().policy.narrow_f32_transcendentals => {
                // Device kernels round narrow scalar math at its declared width.
                self.eval_scalar_math(other, value, ScalarType::F32, Carrier::F32)?
            }
            other => self.eval_scalar_math(other, value, ScalarType::F64, Carrier::F64)?,
        };
        let result = self.round_result(computed, destination_ty)?;
        let result = self.bind(result);
        self.store_place(destination, result, RangeCheck::Required)
    }

    /// `y.atan2(x)`: the host computes it in binary64 and rounds to the
    /// destination's width, which is what the Cranelift printer prints. A GPU
    /// target has no binary64 math to print for a binary32 pair (Metal has no
    /// binary64; PTX expands `atan2` in binary32), so there the pair stays
    /// binary32 and the printer's `atan2` is within its documented bound of
    /// the host's result.
    fn atan2(&mut self, destination: &MirPlace, args: &[MirOperand]) -> Result<(), LowerError> {
        self.binary_float_math(destination, args, MathFn::Atan2, "atan2")
    }

    /// `y.hypot(x)`: the two-operand hypotenuse. Like `atan2`, the host
    /// computes it in binary64 and rounds to the destination's width; a GPU
    /// target keeps a binary32 pair binary32 within its documented bound.
    fn hypot(&mut self, destination: &MirPlace, args: &[MirOperand]) -> Result<(), LowerError> {
        self.binary_float_math(destination, args, MathFn::Hypot, "hypot")
    }

    /// `x.ldexp(k)`: single-rounded binary exponent scaling where `x` is a binary float and
    /// `k` is a fixed signed or unsigned integer (never converted to float or wrapped to `i32`).
    fn ldexp(&mut self, destination: &MirPlace, args: &[MirOperand]) -> Result<(), LowerError> {
        let [x_op, k_op] = args else {
            return Err(internal("ldexp with other than two arguments"));
        };
        let x = self.operand(x_op, None)?;
        let k = self.operand(k_op, None)?;
        if !x.carrier.is_float() {
            return Err(not_yet("ldexp of a value that is not a float"));
        }
        if !matches!(k.carrier, Carrier::Int | Carrier::UInt) {
            return Err(not_yet("ldexp exponent that is not a fixed integer"));
        }
        let (x, k) = (self.bind(x), self.bind(k));
        let destination_ty = self.place_type(destination)?;
        let narrow = x.carrier == Carrier::F32
            && (rounds_f32(self.types(), destination_ty)
                || half_float_format(self.types(), destination_ty).is_some());
        let computed = if narrow {
            Val {
                expr: expr::math2(MathFn::Ldexp, x.expr, k.expr),
                carrier: Carrier::F32,
            }
        } else {
            let x = self.coerce(x, Carrier::F64)?;
            Val {
                expr: expr::math2(MathFn::Ldexp, x, k.expr),
                carrier: Carrier::F64,
            }
        };
        let result = self.round_result(computed, destination_ty)?;
        let result = self.bind(result);
        self.store_place(destination, result, RangeCheck::Required)
    }

    /// `a.fma(b, c)`: explicitly fused multiply-add lowered to one KIR `Expr::Fma`, never
    /// expanded into separate `Mul` and `Add` and never double-rounded through a wider float.
    fn fma(&mut self, destination: &MirPlace, args: &[MirOperand]) -> Result<(), LowerError> {
        let [a_op, b_op, c_op] = args else {
            return Err(internal("fma with other than three arguments"));
        };
        let destination_ty = self.place_type(destination)?;
        if half_float_format(self.types(), destination_ty) == Some(radix_kir::ir::FloatBits::Half) {
            let a = self.operand(a_op, Some(Carrier::F32))?;
            let b = self.operand(b_op, Some(Carrier::F32))?;
            let c = self.operand(c_op, Some(Carrier::F32))?;
            if [a.carrier, b.carrier, c.carrier] != [Carrier::F32; 3] {
                return Err(not_yet("fma with mixed float widths"));
            }
            let (a, b, c) = (self.bind(a), self.bind(b), self.bind(c));
            let narrow = |v: Val| Box::new(convert(v.expr, ScalarType::F16));
            let result = Val {
                expr: convert(Expr::Fma(narrow(a), narrow(b), narrow(c)), ScalarType::F32),
                carrier: Carrier::F32,
            };
            let result = self.bind(result);
            return self.store_place(destination, result, RangeCheck::Required);
        }
        let Some(fma_carrier) = native_fma_carrier(self.types(), destination_ty) else {
            return Err(not_yet("fma in a narrow float format"));
        };
        let a = self.operand(a_op, Some(fma_carrier))?;
        let b = self.operand(b_op, Some(fma_carrier))?;
        let c = self.operand(c_op, Some(fma_carrier))?;
        if !a.carrier.is_float() || !b.carrier.is_float() || !c.carrier.is_float() {
            return Err(not_yet("fma of a value that is not a float"));
        }
        let (a, b, c) = (self.bind(a), self.bind(b), self.bind(c));
        let computed = match fma_carrier {
            Carrier::F32
                if a.carrier == Carrier::F32
                    && b.carrier == Carrier::F32
                    && c.carrier == Carrier::F32 =>
            {
                Val {
                    expr: Expr::Fma(Box::new(a.expr), Box::new(b.expr), Box::new(c.expr)),
                    carrier: Carrier::F32,
                }
            }
            Carrier::F32 => {
                return Err(not_yet("fma with mixed float widths"));
            }
            Carrier::F64 => {
                let a = self.coerce(a, Carrier::F64)?;
                let b = self.coerce(b, Carrier::F64)?;
                let c = self.coerce(c, Carrier::F64)?;
                Val {
                    expr: Expr::Fma(Box::new(a), Box::new(b), Box::new(c)),
                    carrier: Carrier::F64,
                }
            }
            _ => return Err(not_yet("fma in a narrow float format")),
        };
        let result = self.round_result(computed, destination_ty)?;
        let result = self.bind(result);
        self.store_place(destination, result, RangeCheck::Required)
    }

    /// The shared `atan2`/`hypot` lowering: the host computes it in binary64
    /// and rounds to the destination's width, which is what the Cranelift
    /// printer prints. A GPU target has no binary64 math to print for a
    /// binary32 pair (Metal has no binary64; PTX expands `atan2` in binary32),
    /// so there the pair stays binary32 and the printer's form is within its
    /// documented bound of the host's result.
    fn binary_float_math(
        &mut self,
        destination: &MirPlace,
        args: &[MirOperand],
        func: MathFn,
        name: &str,
    ) -> Result<(), LowerError> {
        let [y, x] = args else {
            return Err(internal(format!("{name} with other than two arguments")));
        };
        let (y, x) = self.peer_operands(y, x)?;
        if !y.carrier.is_float() || !x.carrier.is_float() {
            return Err(not_yet(format!("{name} of a value that is not a float")));
        }
        let (y, x) = (self.bind(y), self.bind(x));
        let destination_ty = self.place_type(destination)?;
        let narrow = y.carrier == Carrier::F32
            && x.carrier == Carrier::F32
            && (rounds_f32(self.types(), destination_ty)
                || half_float_format(self.types(), destination_ty).is_some());
        let computed = if narrow && self.bindings().policy.bounds.has_body_counts() {
            Val {
                expr: expr::math2(func, y.expr, x.expr),
                carrier: Carrier::F32,
            }
        } else {
            let y = self.coerce(y, Carrier::F64)?;
            let x = self.coerce(x, Carrier::F64)?;
            Val {
                expr: expr::math2(func, y, x),
                carrier: Carrier::F64,
            }
        };
        let result = self.round_result(computed, destination_ty)?;
        let result = self.bind(result);
        self.store_place(destination, result, RangeCheck::Required)
    }

    fn sign(&mut self, destination: &MirPlace, args: &[MirOperand]) -> Result<(), LowerError> {
        let [operand] = args else {
            return Err(internal("sign with other than one argument"));
        };
        let value = self.operand(operand, None)?;
        let value = self.bind(value);
        let result = match value.carrier {
            Carrier::F32 | Carrier::F64 => {
                // Copy the sign bit onto 1.0, retaining NaNs rather than turning
                // them into a signed one. In particular, -0.0 maps to -1.0.
                let (bits_ty, float_ty, sign, one) = if value.carrier == Carrier::F32 {
                    (ScalarType::U32, ScalarType::F32, 0x8000_0000, 0x3f80_0000)
                } else {
                    (
                        ScalarType::U64,
                        ScalarType::F64,
                        0x8000_0000_0000_0000,
                        0x3ff0_0000_0000_0000,
                    )
                };
                let bits = expr::bitcast(value.expr.clone(), bits_ty);
                let signed_one = expr::bitcast(
                    expr::bit_or(
                        expr::bit_and(bits, expr::lit_int(bits_ty, sign)),
                        expr::lit_int(bits_ty, one),
                    ),
                    float_ty,
                );
                Val {
                    expr: expr::select(
                        expr::eq(value.expr.clone(), value.expr.clone()),
                        signed_one,
                        value.expr,
                    ),
                    carrier: value.carrier,
                }
            }
            Carrier::Int => Val {
                expr: expr::select(
                    expr::lt(value.expr.clone(), int_const(0)),
                    int_const(-1),
                    expr::select(
                        expr::gt(value.expr, int_const(0)),
                        int_const(1),
                        int_const(0),
                    ),
                ),
                carrier: Carrier::Int,
            },
            Carrier::UInt => Val {
                expr: expr::select(
                    expr::eq(value.expr, expr::lit_u64(0)),
                    expr::lit_u64(0),
                    expr::lit_u64(1),
                ),
                carrier: Carrier::UInt,
            },
            Carrier::Bool => return Err(impossible("the sign of a flag")),
            Carrier::D64 | Carrier::Wide => {
                return Err(not_yet("the sign of a decimal in a lane body"));
            }
        };
        let result = self.bind(result);
        self.store_place(destination, result, RangeCheck::Required)
    }

    fn absolute(&mut self, destination: &MirPlace, args: &[MirOperand]) -> Result<(), LowerError> {
        let [operand] = args else {
            return Err(internal("absolute with other than one argument"));
        };
        let value = self.operand(operand, None)?;
        let value = self.bind(value);
        let result = match value.carrier {
            Carrier::F32 | Carrier::F64 => Val {
                expr: expr::math1(MathFn::Abs, value.expr),
                carrier: value.carrier,
            },
            Carrier::Int => Val {
                expr: expr::select(
                    expr::lt(value.expr.clone(), int_const(0)),
                    Expr::Unary(UnaryOp::Neg, Box::new(value.expr.clone())),
                    value.expr,
                ),
                carrier: Carrier::Int,
            },
            Carrier::UInt => value,
            Carrier::Bool => return Err(impossible("the absolute value of a flag")),
            Carrier::D64 | Carrier::Wide => self.decimal_abs(value)?,
        };
        let result = self.bind(result);
        self.store_place(destination, result, RangeCheck::Required)
    }

    /// The language's scalar extremum. A float result is the IEEE-754
    /// minimum or maximum: a NaN operand gives NaN, and `-0.0` orders below
    /// `0.0`. An integer result takes the second operand only when it beats
    /// the first strictly.
    fn extremum(
        &mut self,
        destination: &MirPlace,
        greater: bool,
        args: &[MirOperand],
    ) -> Result<(), LowerError> {
        let [lhs, rhs] = args else {
            return Err(internal("an extremum with other than two arguments"));
        };
        let (a, b) = self.peer_operands(lhs, rhs)?;
        let (a, b) = (self.bind(a), self.bind(b));
        let beats = if greater {
            CompareOp::Gt
        } else {
            CompareOp::Lt
        };
        let result = if a.carrier.is_float() && b.carrier.is_float() {
            let destination_ty = self.place_type(destination)?;
            self.float_extremum(a, b, greater, beats, destination_ty)?
        } else if a.carrier.is_int() && b.carrier.is_int() {
            self.int_extremum(a, b, beats)?
        } else {
            return Err(not_yet("an extremum of mixed or flag operands"));
        };
        let result = self.bind(result);
        self.store_place(destination, result, RangeCheck::Required)
    }

    fn float_extremum(
        &mut self,
        a: Val,
        b: Val,
        greater: bool,
        beats: CompareOp,
        destination_ty: MirType,
    ) -> Result<Val, LowerError> {
        let want = if rounds_f32(self.types(), destination_ty)
            || half_float_format(self.types(), destination_ty).is_some()
        {
            Carrier::F32
        } else {
            Carrier::F64
        };
        let a = self.coerce(a, want)?;
        let b = self.coerce(b, want)?;
        // The language's scalar extremum is the IEEE-754 minimum/maximum: a
        // NaN operand gives NaN, and `-0.0` orders below `0.0`, so a tie of
        // zeros takes the sign the extremum wants (`a + b` keeps `-0.0` only
        // when both are, which is the maximum; the minimum is its mirror).
        let nan = |e: &Expr| expr::ne(e.clone(), e.clone());
        let zeros = if greater {
            expr::add(a.clone(), b.clone())
        } else {
            expr::neg(expr::add(expr::neg(a.clone()), expr::neg(b.clone())))
        };
        let tie = expr::select(expr::eq(a.clone(), self.zero_of(want)), zeros, a.clone());
        let ordered = expr::select(
            Expr::compare(beats, b.clone(), a.clone()),
            b.clone(),
            expr::select(Expr::compare(beats, a.clone(), b.clone()), a.clone(), tie),
        );
        // Both operands proven finite: the NaN selects have no work and
        // the ordered picks carry the extremum alone. A lifetime-checked
        // trapping read is a finite variable; a float literal is finite when
        // its value is finite on the carrier the extremum evaluates.
        let finite = |e: &Expr| match e {
            Expr::Var(var) => self.facts.finite_vars.contains(var),
            Expr::Const(Constant::Float { ty, value }) => match ty {
                ScalarType::F32 => (*value as f32).is_finite(),
                _ => value.is_finite(),
            },
            _ => false,
        };
        let both_finite = finite(&a) && finite(&b);
        let extremum = if both_finite {
            Val {
                expr: ordered,
                carrier: want,
            }
        } else {
            let numbers = expr::select(nan(&b), b.clone(), ordered);
            Val {
                expr: expr::select(nan(&a), a, numbers),
                carrier: want,
            }
        };
        let extremum = if native_fma_carrier(self.types(), destination_ty).is_some() {
            Val {
                expr: Expr::math(MathFn::PointwiseExtremum, vec![extremum.expr]),
                carrier: extremum.carrier,
            }
        } else {
            extremum
        };
        self.round_result(extremum, destination_ty)
    }

    fn int_extremum(&mut self, a: Val, b: Val, beats: CompareOp) -> Result<Val, LowerError> {
        // A signed and an unsigned value share no carrier that holds both:
        // a literal has taken its peer's already, and any other mix is a
        // form the language's extremum does not write.
        if a.carrier != b.carrier {
            return Err(not_yet("an extremum of signed and unsigned integers"));
        }
        let carrier = a.carrier;
        let b = self.coerce_with(b, carrier, StorePolicy::Plain)?;
        Ok(Val {
            expr: expr::select(Expr::compare(beats, b.clone(), a.expr.clone()), b, a.expr),
            carrier,
        })
    }

    /// Lower an inline `MirIntrinsic::ShapedCompare` inside a lane body directly
    /// to a `Stmt::Fold` (`FoldOp::All`) with broadcast scalars bound in registers
    /// and zero boolean mask allocation.
    fn shaped_compare(
        &mut self,
        destination: &MirPlace,
        compare: MirShapedCompare,
        args: &[MirOperand],
    ) -> Result<(), LowerError> {
        if !self.mode.is_cpu_lane() && !self.bindings().policy.shaped_compare {
            return Err(not_yet("shaped compare on unsupported GPU lane targets"));
        }
        let [left_arg, right_arg] = args else {
            return Err(internal("shaped compare with other than two arguments"));
        };
        let elem_carrier = carrier(self.types(), compare.element)?;
        if elem_carrier == Carrier::F64 && !self.bindings().policy.float64 {
            return Err(not_yet("f64 shaped compare on targets without float64"));
        }
        let (left_shaped, right_shaped) = match compare.broadcast {
            ShapedCompareBroadcast::Shapes => (true, true),
            ShapedCompareBroadcast::ShapeScalar => (true, false),
            ShapedCompareBroadcast::ScalarShape => (false, true),
        };
        let count = self.shaped_compare_count(compare.shape)?;
        let fold_index = self.fresh();
        let index_expr = Expr::Var(fold_index);
        let lhs =
            self.shaped_compare_operand_expr(left_arg, left_shaped, elem_carrier, &index_expr)?;
        let rhs =
            self.shaped_compare_operand_expr(right_arg, right_shaped, elem_carrier, &index_expr)?;
        let cmp_op = crate::shaped_compare::kir_compare_op(compare.op);
        let fold_result = self.fresh();
        self.push(Stmt::Fold(Fold {
            op: FoldOp::All,
            ty: ScalarType::Bool,
            domain: Domain {
                count,
                index: fold_index,
                elem: Box::new(Expr::compare(cmp_op, lhs, rhs)),
            },
            scope: FoldScope::Serial,
            order: FoldOrder::Target,
            result: fold_result,
        }));
        self.store_place(
            destination,
            Val {
                expr: Expr::Var(fold_result),
                carrier: Carrier::Bool,
            },
            RangeCheck::AlreadyInRange,
        )
    }

    fn shaped_compare_count(&self, shape: radix_types::IndexId) -> Result<Size, LowerError> {
        match self.types().get_index(shape) {
            IndexExpr::Literal(n) => Ok(Size::lit(*n)),
            IndexExpr::Tuple(dims) => {
                let mut extents = Vec::with_capacity(dims.len());
                for dim in dims {
                    let IndexExpr::Literal(n) = self.types().get_index(*dim) else {
                        return Err(not_yet("lane shaped compare with symbolic shape"));
                    };
                    extents.push(*n);
                }
                if extents.contains(&0) {
                    return Ok(Size::lit(0));
                }
                let total = extents
                    .into_iter()
                    .try_fold(1u64, |acc, extent| acc.checked_mul(extent))
                    .ok_or_else(|| impossible("shaped compare element count exceeds u64::MAX"))?;
                Ok(Size::lit(total))
            }
            _ => Err(not_yet("lane shaped compare with symbolic shape")),
        }
    }

    fn shaped_compare_operand_expr(
        &mut self,
        operand: &MirOperand,
        is_shaped: bool,
        elem_carrier: Carrier,
        index: &Expr,
    ) -> Result<Expr, LowerError> {
        if !is_shaped {
            let val = self.operand(operand, Some(elem_carrier))?;
            let coerced = self.coerce(val, elem_carrier)?;
            // Bind broadcast scalar once in a local register before the fold.
            return Ok(self
                .bind(Val {
                    expr: coerced,
                    carrier: elem_carrier,
                })
                .expr);
        }
        let place = match operand {
            MirOperand::Place(place) if place.projections.is_empty() => place,
            _ => return Err(not_yet("lane shaped compare over non-place aggregate")),
        };
        let slot = match place.base {
            MirPlaceBase::Local(local) => Slot::Local(local),
            MirPlaceBase::Temp(temp) => Slot::Temp(temp),
        };
        if let Some(private) = self.private.tensors.get(&slot).cloned() {
            let raw = Expr::Load {
                from: Place::Private {
                    array: private.name,
                    index: Box::new(index.clone()),
                },
                width: AccessWidth::W1,
                align: AlignFact::Element,
            };
            let converted = if matches!(private.cell.scalar, ScalarType::F16 | ScalarType::Bf16) {
                convert(raw, ScalarType::F32)
            } else {
                exact(raw, elem_carrier, private.cell.scalar)
            };
            return Ok(converted);
        }
        if let MirPlaceBase::Local(local) = place.base
            && let Some(buffer) = self.bindings().buffers.map.get(&(local, None)).cloned()
        {
            let raw = Expr::Load {
                from: Place::Buffer {
                    param: buffer.name,
                    index: Box::new(index.clone()),
                },
                width: AccessWidth::W1,
                align: AlignFact::Element,
            };
            let converted = if matches!(buffer.cell.scalar, ScalarType::F16 | ScalarType::Bf16) {
                convert(raw, ScalarType::F32)
            } else {
                exact(raw, elem_carrier, buffer.cell.scalar)
            };
            return Ok(converted);
        }
        Err(not_yet(
            "lane shaped compare operand is neither a buffer parameter nor a private tensor",
        ))
    }
}
