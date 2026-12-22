//! Independent, fail-closed evaluator for a small static-shape forward AIR subset.
//!
//! Values are interpreted directly from AIR; this module does not use the
//! production lowering or the StableHLO emitter.
use std::collections::HashMap;

use super::{IndependentReferenceError, not_yet, unsupported};
use crate::nodes::{AirExpr, AirFunction, AirLiteral, AirTensorOp, AirValueId};
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable, i64s_from_literal_index};

type Result<T> = std::result::Result<T, IndependentReferenceError>;

#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    F32(Vec<f32>),
    I32(Vec<i32>),
    F64(Vec<f64>),
    I64(Vec<i64>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Data,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    F32,
    I32,
    F64,
    I64,
}

fn signature(types: &TypeTable, ty: TypeId) -> Result<(Vec<usize>, Kind)> {
    let (element, shape) = match types.get(ty) {
        Type::Tensor(element, shape) => {
            let dims = i64s_from_literal_index(*shape, types)
                .ok_or_else(|| unsupported("dynamic reference shape"))?;
            let dims = dims
                .into_iter()
                .map(usize::try_from)
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|_| unsupported("invalid reference shape"))?;
            (*element, dims)
        }
        _ => (ty, vec![]),
    };
    let kind = match types.get(element) {
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Kind::F32,
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32) => Kind::I32,
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Kind::F64,
        Type::Primitive(Primitive::Int | Primitive::Signed)
        | Type::SizedNumeric(Primitive::Int, NumericWidth::I64) => Kind::I64,
        other => return Err(not_yet(format!("unsupported reference element {other:?}"))),
    };
    Ok((shape, kind))
}

fn validate(t: &Tensor, types: &TypeTable, ty: TypeId) -> Result<()> {
    let (shape, kind) = signature(types, ty)?;
    let len = shape
        .iter()
        .try_fold(1usize, |a, b| a.checked_mul(*b))
        .ok_or_else(|| unsupported("reference shape overflow"))?;
    let matches = match &t.data {
        Data::F32(x) => kind == Kind::F32 && x.len() == len,
        Data::I32(x) => kind == Kind::I32 && x.len() == len,
        Data::F64(x) => kind == Kind::F64 && x.len() == len,
        Data::I64(x) => kind == Kind::I64 && x.len() == len,
    };
    if t.shape != shape || !matches {
        return Err(unsupported("reference tensor signature mismatch"));
    }
    Ok(())
}

fn floats(t: &Tensor) -> Result<&[f32]> {
    match &t.data {
        Data::F32(v) => Ok(v),
        _ => Err(unsupported("expected f32 tensor")),
    }
}
fn indices(t: &Tensor) -> Result<&[i32]> {
    match &t.data {
        Data::I32(v) => Ok(v),
        _ => Err(unsupported("expected i32 tensor")),
    }
}
fn output(shape: Vec<usize>, data: Vec<f32>) -> Tensor {
    Tensor {
        shape,
        data: Data::F32(data),
    }
}

/// Evaluate a single-output AIR function on identically typed and shaped inputs.
/// Unsupported operations and shapes return an error, never a partial result.
pub fn evaluate(function: &AirFunction, types: &TypeTable, inputs: &[Tensor]) -> Result<Tensor> {
    if inputs.len() != function.params.len() {
        return Err(unsupported("reference input count mismatch"));
    }
    let mut values = HashMap::new();
    for (param, value) in function.params.iter().zip(inputs) {
        validate(value, types, param.ty)?;
        values.insert(param.value, value.clone());
    }
    for binding in &function.body.bindings {
        let get = |id: &AirValueId| {
            values
                .get(id)
                .ok_or_else(|| unsupported("unbound reference value"))
        };
        let (shape, kind) = signature(types, binding.ty)?;
        let value = match &binding.expr {
            AirExpr::Copy(id) => get(id)?.clone(),
            AirExpr::Literal(AirLiteral::Float(f)) => Tensor {
                shape: vec![],
                data: match kind {
                    Kind::F32 => Data::F32(vec![*f as f32]),
                    Kind::F64 => Data::F64(vec![*f]),
                    _ => return Err(unsupported("float literal type")),
                },
            },
            AirExpr::Literal(AirLiteral::Int(i)) => Tensor {
                shape: vec![],
                data: match kind {
                    Kind::I32 => Data::I32(vec![
                        i32::try_from(*i)
                            .map_err(|_| unsupported("integer literal out of range"))?,
                    ]),
                    Kind::I64 => Data::I64(vec![*i]),
                    _ => return Err(unsupported("integer literal type")),
                },
            },
            AirExpr::TensorOp { op, args } => {
                let args = args.iter().map(get).collect::<Result<Vec<_>>>()?;
                eval_op(op, &args, shape)?
            }
            expr => return Err(not_yet(format!("forward reference expression {expr:?}"))),
        };
        validate(&value, types, binding.ty)?;
        values.insert(binding.value, value);
    }
    let id = function
        .body
        .result
        .ok_or_else(|| unsupported("missing reference result"))?;
    let result = values
        .get(&id)
        .ok_or_else(|| unsupported("unbound reference result"))?
        .clone();
    validate(&result, types, function.return_ty)?;
    Ok(result)
}

fn eval_op(op: &AirTensorOp, args: &[&Tensor], shape: Vec<usize>) -> Result<Tensor> {
    match (op, args) {
        (AirTensorOp::MatMul, [a, b]) => {
            let ([m, k], [kb, n]) = (a.shape.as_slice(), b.shape.as_slice()) else {
                return Err(unsupported("matmul reference rank"));
            };
            if k != kb || shape != [*m, *n] {
                return Err(unsupported("matmul reference shape"));
            }
            let (a, b) = (floats(a)?, floats(b)?);
            let mut out = vec![
                0.;
                m.checked_mul(*n)
                    .ok_or_else(|| unsupported("matmul size overflow"))?
            ];
            for i in 0..*m {
                for j in 0..*n {
                    for p in 0..*k {
                        out[i * n + j] += a[i * k + p] * b[p * n + j];
                    }
                }
            }
            Ok(output(shape, out))
        }
        (AirTensorOp::Softmax, [a]) => {
            if shape != a.shape {
                return Err(unsupported("softmax reference shape"));
            }
            Ok(output(shape, softmax(a)?))
        }
        (AirTensorOp::CrossEntropy, [a, target]) => {
            if a.shape != target.shape || !(1..=2).contains(&a.shape.len()) || shape != [] {
                return Err(unsupported("cross entropy reference shape"));
            }
            let probs = softmax(a)?;
            let batch = if a.shape.len() == 1 { 1 } else { a.shape[0] };
            if batch == 0 {
                return Err(unsupported("empty cross entropy batch"));
            }
            let sum: f32 = probs
                .iter()
                .zip(floats(target)?)
                .map(|(p, t)| t * (p + 1e-7).ln())
                .sum();
            Ok(output(shape, vec![-sum / batch as f32]))
        }
        (
            AirTensorOp::RmsNorm {
                axis,
                epsilon_bits: Some(bits),
            },
            [a, gamma],
        ) => {
            let axis = usize::try_from(*axis).map_err(|_| unsupported("invalid rms axis"))?;
            let width = *a
                .shape
                .get(axis)
                .ok_or_else(|| unsupported("invalid rms axis"))?;
            if width == 0 || gamma.shape != [width] || shape != a.shape {
                return Err(unsupported("rms reference shape"));
            }
            let stride = a.shape[axis + 1..]
                .iter()
                .try_fold(1usize, |a, b| a.checked_mul(*b))
                .ok_or_else(|| unsupported("rms size overflow"))?;
            let (x, gamma) = (floats(a)?, floats(gamma)?);
            let mut out = vec![0.; x.len()];
            for base in 0..x.len() {
                if (base / stride) % width != 0 {
                    continue;
                }
                let sum: f32 = (0..width)
                    .map(|j| {
                        let v = x[base + j * stride];
                        v * v
                    })
                    .sum();
                let scale = (sum / width as f32 + f64::from_bits(*bits) as f32).sqrt();
                for j in 0..width {
                    out[base + j * stride] = x[base + j * stride] / scale * gamma[j];
                }
            }
            Ok(output(shape, out))
        }
        (AirTensorOp::Add | AirTensorOp::Sub | AirTensorOp::Mul, [a, b]) => {
            if a.shape != b.shape || shape != a.shape {
                return Err(unsupported("elementwise reference shape"));
            }
            let data = floats(a)?
                .iter()
                .zip(floats(b)?)
                .map(|(a, b)| match op {
                    AirTensorOp::Add => a + b,
                    AirTensorOp::Sub => a - b,
                    _ => a * b,
                })
                .collect();
            Ok(output(shape, data))
        }
        (AirTensorOp::Mean, [a]) => {
            let x = floats(a)?;
            if x.is_empty() || !shape.is_empty() {
                return Err(unsupported("mean reference shape"));
            }
            Ok(output(shape, vec![x.iter().sum::<f32>() / x.len() as f32]))
        }
        (AirTensorOp::Gather, [a, ids]) => gather(a, ids, 0, shape),
        (AirTensorOp::IndexedGather { axis }, [a, ids]) => gather(a, ids, *axis as usize, shape),
        _ => Err(not_yet(format!("forward reference tensor op {op:?}"))),
    }
}

fn softmax(a: &Tensor) -> Result<Vec<f32>> {
    if !(1..=2).contains(&a.shape.len()) {
        return Err(unsupported("softmax reference rank"));
    }
    let width = *a.shape.last().ok_or_else(|| unsupported("softmax rank"))?;
    if width == 0 {
        return Err(unsupported("empty softmax row"));
    }
    let mut out = Vec::new();
    for row in floats(a)?.chunks_exact(width) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp = row.iter().map(|x| (x - max).exp()).collect::<Vec<_>>();
        let sum: f32 = exp.iter().sum();
        out.extend(exp.iter().map(|x| x / sum));
    }
    Ok(out)
}

fn gather(a: &Tensor, ids: &Tensor, axis: usize, shape: Vec<usize>) -> Result<Tensor> {
    if a.shape.len() != 2 || ids.shape.len() != 1 || axis > 1 {
        return Err(not_yet("gather reference rank"));
    }
    let mut expected = a.shape.clone();
    expected[axis] = ids.shape[0];
    if shape != expected {
        return Err(unsupported("gather reference shape"));
    }
    let x = floats(a)?;
    let idx = indices(ids)?;
    let mut out = Vec::new();
    for r in 0..shape[0] {
        for c in 0..shape[1] {
            let k = usize::try_from(idx[if axis == 0 { r } else { c }])
                .map_err(|_| unsupported("negative gather index"))?;
            if k >= a.shape[axis] {
                return Err(unsupported("gather index out of range"));
            }
            out.push(if axis == 0 {
                x[k * a.shape[1] + c]
            } else {
                x[r * a.shape[1] + k]
            });
        }
    }
    Ok(output(shape, out))
}
