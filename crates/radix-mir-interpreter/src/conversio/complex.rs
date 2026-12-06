//! Runtime conversions and `via le|be` byte codecs for `complex<T>` and `list<complex<T>>`.

use super::{Runner, RunnerError, bytes_of_list};
use radix_lexer::{Span, Symbol};
use radix_mir::MirOperand;
use radix_mir_values::{Value, dense::ComplexListCell};
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{BitsWidth, FloatFormat, Primitive, Type, TypeId};
use std::cell::RefCell;
use std::rc::Rc;

impl<H: crate::Host + ?Sized> Runner<'_, H> {
    /// Evaluate `MirIntrinsic::Complex(op)` using the reference `radix_types::complex_math` formulas.
    pub(crate) fn eval_complex(
        &mut self,
        op: radix_types::MirComplexOp,
        args: &[MirOperand],
        return_ty: radix_mir::MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        use radix_types::{MirComplexOp, complex_math};
        let format = self
            .types
            .complex_float_format(return_ty.semantic_id())
            .or_else(|| self.types.binary_float_format(return_ty.semantic_id()))
            .unwrap_or(FloatFormat::F64);
        match op {
            MirComplexOp::Neg
            | MirComplexOp::Conj
            | MirComplexOp::Abs
            | MirComplexOp::Exp
            | MirComplexOp::Ln
            | MirComplexOp::Sqrt
            | MirComplexOp::Sin
            | MirComplexOp::Cos => {
                let [arg] = args else {
                    return Err(RunnerError::internal(span, "unary complex arity"));
                };
                let Value::Complex(re, im) = self.eval_operand(arg, span)? else {
                    return Err(RunnerError::internal(span, "complex operand expected"));
                };
                let z = (re, im);
                match op {
                    MirComplexOp::Neg => {
                        let (r, i) = complex_math::neg(z, format);
                        Ok(Value::Complex(r, i))
                    }
                    MirComplexOp::Conj => {
                        let (r, i) = complex_math::conj(z, format);
                        Ok(Value::Complex(r, i))
                    }
                    MirComplexOp::Abs => Ok(Value::Float(complex_math::abs(z, format))),
                    MirComplexOp::Exp => {
                        let (r, i) = complex_math::exp(z, format);
                        Ok(Value::Complex(r, i))
                    }
                    MirComplexOp::Ln => {
                        let (r, i) = complex_math::ln(z, format);
                        Ok(Value::Complex(r, i))
                    }
                    MirComplexOp::Sqrt => {
                        let (r, i) = complex_math::sqrt(z, format);
                        Ok(Value::Complex(r, i))
                    }
                    MirComplexOp::Sin => {
                        let (r, i) = complex_math::sin(z, format);
                        Ok(Value::Complex(r, i))
                    }
                    MirComplexOp::Cos => {
                        let (r, i) = complex_math::cos(z, format);
                        Ok(Value::Complex(r, i))
                    }
                    _ => Err(RunnerError::internal(span, "unexpected unary complex op")),
                }
            }
            MirComplexOp::Add
            | MirComplexOp::Sub
            | MirComplexOp::Mul
            | MirComplexOp::Div
            | MirComplexOp::Eq
            | MirComplexOp::Ne
            | MirComplexOp::ApproxEq
            | MirComplexOp::ApproxNe => {
                let [lhs_arg, rhs_arg] = args else {
                    return Err(RunnerError::internal(span, "binary complex arity"));
                };
                let Value::Complex(ar, ai) = self.eval_operand(lhs_arg, span)? else {
                    return Err(RunnerError::internal(span, "complex lhs expected"));
                };
                let Value::Complex(br, bi) = self.eval_operand(rhs_arg, span)? else {
                    return Err(RunnerError::internal(span, "complex rhs expected"));
                };
                let a = (ar, ai);
                let b = (br, bi);
                match op {
                    MirComplexOp::Add => {
                        let (r, i) = complex_math::add(a, b, format);
                        Ok(Value::Complex(r, i))
                    }
                    MirComplexOp::Sub => {
                        let (r, i) = complex_math::sub(a, b, format);
                        Ok(Value::Complex(r, i))
                    }
                    MirComplexOp::Mul => {
                        let (r, i) = complex_math::mul(a, b, format);
                        Ok(Value::Complex(r, i))
                    }
                    MirComplexOp::Div => {
                        let (r, i) = complex_math::div(a, b, format);
                        Ok(Value::Complex(r, i))
                    }
                    MirComplexOp::Eq => Ok(Value::Bool(complex_math::eq(a, b))),
                    MirComplexOp::Ne => Ok(Value::Bool(!complex_math::eq(a, b))),
                    MirComplexOp::ApproxEq => {
                        Ok(Value::Bool(complex_math::approx_eq(a, b, 1e-9, 0.0)))
                    }
                    MirComplexOp::ApproxNe => {
                        Ok(Value::Bool(!complex_math::approx_eq(a, b, 1e-9, 0.0)))
                    }
                    _ => Err(RunnerError::internal(span, "unexpected binary complex op")),
                }
            }
        }
    }

    /// Handle all runtime conversions involving `Type::Complex` or `list<complex<T>>`.
    /// Returns `None` when neither source nor target involves complex values.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn convert_complex(
        &mut self,
        value: &Value,
        source_ty: TypeId,
        target_ty: TypeId,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Option<Result<Value, RunnerError>> {
        let src_ty = self.resolve_conversion_target(source_ty);
        let dst_ty = self.resolve_conversion_target(target_ty);
        let src_fmt = self.types.complex_float_format(src_ty);
        let dst_fmt = self.types.complex_float_format(dst_ty);
        let src_list_fmt = self.list_complex_float_format(src_ty);
        let dst_list_fmt = self.list_complex_float_format(dst_ty);

        if src_fmt.is_none()
            && dst_fmt.is_none()
            && src_list_fmt.is_none()
            && dst_list_fmt.is_none()
        {
            return None;
        }

        // 1. Scalar complex-to-complex or float-to-complex cast.
        if let Some(dst_fmt) = dst_fmt {
            match value {
                Value::Complex(re, im) => {
                    let (r, i) = radix_types::complex_math::round_pair(*re, *im, dst_fmt);
                    return Some(Ok(Value::Complex(r, i)));
                }
                Value::Float(x) if src_fmt.is_none() && !self.is_byte_buffer(src_ty) => {
                    let (r, i) = radix_types::complex_math::round_pair(*x, 0.0, dst_fmt);
                    return Some(Ok(Value::Complex(r, i)));
                }
                _ => {}
            }
        }

        // 2. Byte buffer → scalar `complex<T> via le|be`.
        if let Some(dst_fmt) = dst_fmt
            && self.is_byte_buffer(src_ty)
        {
            return Some(self.decode_complex_scalar(value, dst_fmt, params, recovery, span));
        }

        // 3. Scalar `complex<T>` → `list<b8> via le|be`.
        if let Some(src_fmt) = src_fmt
            && self.is_byte_buffer(dst_ty)
        {
            return Some(
                self.encode_complex_scalar(value, src_fmt, dst_ty, params, recovery, span),
            );
        }

        // 4. Byte buffer → `list<complex<T>> via le|be`.
        if let Some(dst_fmt) = dst_list_fmt
            && self.is_byte_buffer(src_ty)
        {
            return Some(self.decode_complex_list(value, dst_fmt, dst_ty, params, recovery, span));
        }

        // 5. `list<complex<T>>` → `list<b8> via le|be`.
        if let Some(src_fmt) = src_list_fmt
            && self.is_byte_buffer(dst_ty)
        {
            return Some(self.encode_complex_list(value, src_fmt, dst_ty, params, recovery, span));
        }

        None
    }

    fn list_complex_float_format(&self, ty: TypeId) -> Option<FloatFormat> {
        let elem = match self.types.get(ty) {
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => *elem,
            _ => return None,
        };
        self.types.complex_float_format(elem)
    }

    fn is_byte_buffer(&self, ty: TypeId) -> bool {
        match self.types.get(ty) {
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => true,
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => {
                matches!(self.types.get(*elem), Type::Bits(BitsWidth::B8))
            }
            _ => false,
        }
    }

    fn complex_big_endian(&self, params: &[Symbol], span: Span) -> Result<bool, RunnerError> {
        for param in params {
            match self.interner.resolve(*param) {
                "be" => return Ok(true),
                "le" => return Ok(false),
                _ => {}
            }
        }
        Err(RunnerError::internal(
            span,
            "complex byte conversion missing le/be hint",
        ))
    }

    fn extract_source_bytes(&self, value: &Value, span: Span) -> Result<Vec<u8>, RunnerError> {
        match value {
            Value::Bytes(bytes) => Ok(bytes.to_vec()),
            Value::Array(cell) => bytes_of_list(&cell.borrow(), span),
            other => Err(RunnerError::internal(
                span,
                format!("complex byte decode expects byte buffer, got {other:?}"),
            )),
        }
    }

    fn wrap_output_bytes(&self, bytes: Vec<u8>, dst_ty: TypeId) -> Value {
        if matches!(
            self.types.get(dst_ty),
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. }
        ) {
            Value::Bytes(bytes.into())
        } else {
            let items: Vec<Value> = bytes
                .into_iter()
                .map(|b| Value::UInt(u64::from(b)))
                .collect();
            Value::Array(Rc::new(RefCell::new(items)))
        }
    }

    fn decode_complex_scalar(
        &mut self,
        value: &Value,
        format: FloatFormat,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let big_endian = self.complex_big_endian(params, span)?;
        let bytes = self.extract_source_bytes(value, span)?;
        let comp_bytes = usize::from(format.total_bits()) / 8;
        let pair_bytes = comp_bytes * 2;
        if comp_bytes == 0 || usize::from(format.total_bits()) % 8 != 0 {
            return Err(RunnerError::internal(
                span,
                "complex byte decode requires byte-aligned component format",
            ));
        }
        if bytes.len() != pair_bytes {
            return self.recover_or_fail(recovery, span, trap_text::BYTES_ENDIAN_WIDTH_MISMATCH);
        }
        let Some(re) = decode_component_bytes(&bytes[..comp_bytes], format, big_endian) else {
            return Err(RunnerError::internal(
                span,
                "complex scalar byte decode component width",
            ));
        };
        let Some(im) = decode_component_bytes(&bytes[comp_bytes..], format, big_endian) else {
            return Err(RunnerError::internal(
                span,
                "complex scalar byte decode component width",
            ));
        };
        Ok(Value::Complex(re, im))
    }

    fn enforce_complex_collection_bounds(
        &mut self,
        value: Value,
        len: usize,
        dst_ty: TypeId,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let mut current = dst_ty;
        while let Type::Alias(_, inner) = self.types.get(current) {
            current = *inner;
        }
        match self.types.get(current).clone() {
            Type::BoundedBytes { capacity } => {
                let radix_types::IndexExpr::Literal(cap) = self.types.get_index(capacity) else {
                    return Err(RunnerError::internal(
                        span,
                        "bounded list<b8> requires a literal capacity",
                    ));
                };
                if (len as u64) > *cap {
                    self.recover_or_fail(recovery, span, trap_text::BYTES_TO_BOUNDED_FAILED)
                } else {
                    Ok(value)
                }
            }
            Type::BoundedArray { capacity, .. } => {
                let radix_types::IndexExpr::Literal(cap) = self.types.get_index(capacity) else {
                    return Err(super::internal_with_legacy_issue(
                        span,
                        "bounded list requires a literal capacity",
                        "runner_bounded_lista_requires_a_literal_capacity".to_owned(),
                    ));
                };
                if (len as u64) > *cap {
                    self.recover_or_fail(recovery, span, trap_text::LIST_TO_BOUNDED_FAILED)
                } else {
                    Ok(value)
                }
            }
            Type::RangedArray { min, max, .. } => {
                let length = len as u64;
                if length < min || max.is_some_and(|hi| length > hi) {
                    self.recover_or_fail(
                        recovery,
                        span,
                        trap_text::conversion_failed("lista", "ranged lista"),
                    )
                } else {
                    Ok(value)
                }
            }
            _ => Ok(value),
        }
    }

    fn encode_complex_scalar(
        &mut self,
        value: &Value,
        format: FloatFormat,
        dst_ty: TypeId,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let big_endian = self.complex_big_endian(params, span)?;
        let Value::Complex(re, im) = value else {
            return Err(RunnerError::internal(
                span,
                "complex byte encode expects complex value",
            ));
        };
        let comp_bytes = usize::from(format.total_bits()) / 8;
        let mut out = Vec::with_capacity(comp_bytes * 2);
        if encode_component_bytes(*re, format, big_endian, &mut out).is_none()
            || encode_component_bytes(*im, format, big_endian, &mut out).is_none()
        {
            return Err(RunnerError::internal(
                span,
                "complex scalar byte encode component width",
            ));
        }
        let len = out.len();
        let wrapped = self.wrap_output_bytes(out, dst_ty);
        self.enforce_complex_collection_bounds(wrapped, len, dst_ty, recovery, span)
    }

    fn decode_complex_list(
        &mut self,
        value: &Value,
        format: FloatFormat,
        dst_ty: TypeId,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let big_endian = self.complex_big_endian(params, span)?;
        let mut bytes = self.extract_source_bytes(value, span)?;
        let comp_bytes = usize::from(format.total_bits()) / 8;
        let pair_bytes = comp_bytes * 2;
        if comp_bytes == 0 || usize::from(format.total_bits()) % 8 != 0 {
            return Err(RunnerError::internal(
                span,
                "complex list byte decode requires byte-aligned component format",
            ));
        }
        if !bytes.len().is_multiple_of(pair_bytes) {
            return self.recover_or_fail(recovery, span, trap_text::BITS_LIST_LENGTH_MISMATCH);
        }
        let len = bytes.len() / pair_bytes;
        if big_endian {
            for component in bytes.chunks_exact_mut(comp_bytes) {
                component.reverse();
            }
        }
        let cell = ComplexListCell::from_le_bytes(format, &bytes).ok_or_else(|| {
            RunnerError::internal(span, "complex list byte decode unsupported carrier")
        })?;
        let list = Value::ComplexList(Rc::new(RefCell::new(cell)));
        self.enforce_complex_collection_bounds(list, len, dst_ty, recovery, span)
    }

    fn encode_complex_list(
        &mut self,
        value: &Value,
        format: FloatFormat,
        dst_ty: TypeId,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let big_endian = self.complex_big_endian(params, span)?;
        if let Value::ComplexList(cell) = value {
            let cell = cell.borrow();
            let layout = cell.layout().ok_or_else(|| {
                RunnerError::internal(span, "complex list byte encode unsupported carrier")
            })?;
            if layout.format() != format {
                return Err(RunnerError::internal(
                    span,
                    "complex list byte encode format mismatch",
                ));
            }
            let mut out = cell
                .bytes()
                .ok_or_else(|| {
                    RunnerError::internal(span, "complex list byte encode missing storage")
                })?
                .to_vec();
            if big_endian {
                for component in out.chunks_exact_mut(layout.component_bytes()) {
                    component.reverse();
                }
            }
            let len = out.len();
            let wrapped = self.wrap_output_bytes(out, dst_ty);
            return self.enforce_complex_collection_bounds(wrapped, len, dst_ty, recovery, span);
        }
        let Value::Array(cell) = value else {
            return Err(RunnerError::internal(
                span,
                "complex list byte encode expects array value",
            ));
        };
        let items = cell.borrow();
        let comp_bytes = usize::from(format.total_bits()) / 8;
        let mut out = Vec::with_capacity(items.len() * comp_bytes * 2);
        for item in items.iter() {
            let Value::Complex(re, im) = item else {
                return Err(RunnerError::internal(
                    span,
                    "complex list element is not a complex value",
                ));
            };
            if encode_component_bytes(*re, format, big_endian, &mut out).is_none()
                || encode_component_bytes(*im, format, big_endian, &mut out).is_none()
            {
                return Err(RunnerError::internal(
                    span,
                    "complex list byte encode component width",
                ));
            }
        }
        drop(items);
        let len = out.len();
        let wrapped = self.wrap_output_bytes(out, dst_ty);
        self.enforce_complex_collection_bounds(wrapped, len, dst_ty, recovery, span)
    }
}

pub(super) fn decode_component_bytes(
    chunk: &[u8],
    format: FloatFormat,
    big_endian: bool,
) -> Option<f64> {
    radix_mir_values::complex_abi::decode_component(chunk, format, big_endian)
}

pub(super) fn encode_component_bytes(
    value: f64,
    format: FloatFormat,
    big_endian: bool,
    out: &mut Vec<u8>,
) -> Option<usize> {
    radix_mir_values::complex_abi::encode_component(value, format, big_endian, out)
}

#[cfg(test)]
#[path = "complex_test.rs"]
mod packed_list_tests;
