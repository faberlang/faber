//! Tensor shape descriptor encoding and field-axis projection helpers.
//!
//! Wire format mirrors `crates/radix-mir-clif/src/abi.rs` (`encode_shape_check`/`encode_shape_size`).

use radix_mir_core::{
    MirOperand, MirPlace, MirPlaceBase, MirProjection, MirShapeBinding, MirShapeCheck,
    MirShapeExpr, MirShapeRelation,
};

fn encode_shape_expr(bytes: &mut Vec<u8>, expr: &MirShapeExpr) -> Option<()> {
    match expr {
        MirShapeExpr::Literal(value) => {
            bytes.push(0);
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        MirShapeExpr::ScalarArgument { argument } => {
            bytes.push(1);
            bytes.extend_from_slice(&argument.to_le_bytes());
        }
        MirShapeExpr::TensorAxis { argument, axis } => {
            bytes.push(2);
            bytes.extend_from_slice(&argument.to_le_bytes());
            bytes.extend_from_slice(&axis.to_le_bytes());
        }
        MirShapeExpr::Product(factors) => {
            bytes.push(3);
            let count = u32::try_from(factors.len()).ok()?;
            bytes.extend_from_slice(&count.to_le_bytes());
            for factor in factors {
                encode_shape_expr(bytes, factor)?;
            }
        }
        MirShapeExpr::Affine { base, offset } => {
            bytes.push(4);
            encode_shape_expr(bytes, base)?;
            bytes.extend_from_slice(&offset.to_le_bytes());
        }
        MirShapeExpr::Divide { numerator, divisor } => {
            bytes.push(5);
            encode_shape_expr(bytes, numerator)?;
            bytes.extend_from_slice(&divisor.to_le_bytes());
        }
        MirShapeExpr::TensorFieldAxis { .. } => return None,
    }
    Some(())
}

pub(crate) fn encode_shape_check(check: &MirShapeCheck) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&u32::try_from(check.relations.len()).ok()?.to_le_bytes());
    bytes.extend_from_slice(&u32::try_from(check.size_bindings.len()).ok()?.to_le_bytes());
    for relation in &check.relations {
        encode_shape_expr(&mut bytes, &relation.left)?;
        encode_shape_expr(&mut bytes, &relation.right)?;
    }
    for binding in &check.size_bindings {
        bytes.extend_from_slice(&binding.parameter.to_le_bytes());
        encode_shape_expr(&mut bytes, &binding.witness)?;
    }
    Some(bytes)
}

pub(crate) fn encode_shape_size(expr: &MirShapeExpr) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    encode_shape_expr(&mut bytes, expr)?;
    Some(bytes)
}

struct ShapeOperands<'a> {
    source: &'a [MirOperand],
    keys: Vec<(u32, Vec<radix_lexer::Symbol>)>,
    projected: Vec<MirOperand>,
}

impl ShapeOperands<'_> {
    fn index(&mut self, argument: u32, fields: &[radix_lexer::Symbol]) -> Option<u32> {
        if let Some(pos) = self
            .keys
            .iter()
            .position(|(k, p)| *k == argument && p.as_slice() == fields)
        {
            return u32::try_from(pos).ok();
        }
        let op = self.source.get(usize::try_from(argument).ok()?)?;
        let projected_op = if fields.is_empty() {
            op.clone()
        } else {
            let mut place = match op {
                MirOperand::Place(place) => place.clone(),
                MirOperand::Temp(temp) => MirPlace {
                    base: MirPlaceBase::Temp(*temp),
                    projections: Vec::new(),
                },
                MirOperand::Value(_) | MirOperand::Constant(_) => return None,
            };
            place
                .projections
                .extend(fields.iter().map(|f| MirProjection::Field(*f)));
            MirOperand::Place(place)
        };
        let idx = u32::try_from(self.projected.len()).ok()?;
        self.keys.push((argument, fields.to_vec()));
        self.projected.push(projected_op);
        Some(idx)
    }

    fn rewrite(&mut self, expr: &MirShapeExpr) -> Option<MirShapeExpr> {
        Some(match expr {
            MirShapeExpr::Literal(v) => MirShapeExpr::Literal(*v),
            MirShapeExpr::ScalarArgument { argument } => MirShapeExpr::ScalarArgument {
                argument: self.index(*argument, &[])?,
            },
            MirShapeExpr::TensorAxis { argument, axis } => MirShapeExpr::TensorAxis {
                argument: self.index(*argument, &[])?,
                axis: *axis,
            },
            MirShapeExpr::TensorFieldAxis {
                argument,
                fields,
                axis,
            } => MirShapeExpr::TensorAxis {
                argument: self.index(*argument, fields)?,
                axis: *axis,
            },
            MirShapeExpr::Product(factors) => MirShapeExpr::Product(
                factors
                    .iter()
                    .map(|f| self.rewrite(f))
                    .collect::<Option<Vec<_>>>()?,
            ),
            MirShapeExpr::Affine { base, offset } => MirShapeExpr::Affine {
                base: Box::new(self.rewrite(base)?),
                offset: *offset,
            },
            MirShapeExpr::Divide { numerator, divisor } => MirShapeExpr::Divide {
                numerator: Box::new(self.rewrite(numerator)?),
                divisor: *divisor,
            },
        })
    }
}

pub(crate) fn project_shape_check(
    check: &MirShapeCheck,
    args: &[MirOperand],
) -> Option<(MirShapeCheck, Vec<MirOperand>)> {
    let mut operands = ShapeOperands {
        source: args,
        keys: Vec::new(),
        projected: Vec::new(),
    };
    let relations = check
        .relations
        .iter()
        .map(|r| {
            Some(MirShapeRelation {
                left: operands.rewrite(&r.left)?,
                right: operands.rewrite(&r.right)?,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let size_bindings = check
        .size_bindings
        .iter()
        .map(|b| {
            Some(MirShapeBinding {
                parameter: b.parameter,
                witness: operands.rewrite(&b.witness)?,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some((
        MirShapeCheck {
            relations,
            size_bindings,
        },
        operands.projected,
    ))
}

pub(crate) fn project_shape_size(
    expr: &MirShapeExpr,
    args: &[MirOperand],
) -> Option<(MirShapeExpr, Vec<MirOperand>)> {
    let mut operands = ShapeOperands {
        source: args,
        keys: Vec::new(),
        projected: Vec::new(),
    };
    let expr = operands.rewrite(expr)?;
    Some((expr, operands.projected))
}
