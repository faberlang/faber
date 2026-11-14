//! The operand layout of a row operation's runtime call, by name.
//!
//! A row operation is one collection call whose operands sit at fixed
//! positions. The layout is stated once here, beside the arity table the
//! validator checks (`validate/intrinsic.rs`), and every reader (the plan
//! builder, the KIR recipes, the old emitters) takes operands through
//! [`RowCall`] rather than by index:
//!
//! | Operation | Operands |
//! | --- | --- |
//! | `TensorSoftmax`, `TensorCausalMaskedSoftmax` | `[input]` |
//! | `TensorRmsNorm` | `[input, axis, epsilon, gamma]` |
//! | `TensorLayerNorm` | `[input, axis, epsilon]`, then optional `gamma`, then optional `beta` |

use crate::{MirCollectionOp, MirOperand};

/// The named operands of one row-operation call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowCall<'a> {
    /// The tensor whose rows are normalized.
    pub input: &'a MirOperand,
    /// The normalized axis (normalizations only).
    pub axis: Option<&'a MirOperand>,
    /// The epsilon: a constant, or a scalar local (normalizations only).
    pub epsilon: Option<&'a MirOperand>,
    /// The per-column scale: required by RMS norm, optional for layer norm.
    pub gamma: Option<&'a MirOperand>,
    /// The per-column shift (layer norm only).
    pub beta: Option<&'a MirOperand>,
}

impl<'a> RowCall<'a> {
    /// The named operands of a call to `op` with `args`, or `None` when `op`
    /// is not a row operation or `args` does not have its arity.
    #[must_use]
    pub fn of(op: MirCollectionOp, args: &'a [MirOperand]) -> Option<Self> {
        let plain = |input| Self {
            input,
            axis: None,
            epsilon: None,
            gamma: None,
            beta: None,
        };
        match (op, args) {
            (
                MirCollectionOp::TensorSoftmax | MirCollectionOp::TensorCausalMaskedSoftmax,
                [input],
            ) => Some(plain(input)),
            (MirCollectionOp::TensorRmsNorm, [input, axis, epsilon, gamma]) => Some(Self {
                axis: Some(axis),
                epsilon: Some(epsilon),
                gamma: Some(gamma),
                ..plain(input)
            }),
            (MirCollectionOp::TensorLayerNorm, [input, axis, epsilon, affine @ ..])
                if affine.len() <= 2 =>
            {
                Some(Self {
                    axis: Some(axis),
                    epsilon: Some(epsilon),
                    gamma: affine.first(),
                    beta: affine.get(1),
                    ..plain(input)
                })
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RowCall;
    use crate::{MirCollectionOp, MirConstant, MirOperand};

    fn int(value: i64) -> MirOperand {
        MirOperand::Constant(MirConstant::Int(value))
    }

    #[test]
    fn each_row_operation_names_its_operands_and_refuses_another_arity() {
        let args: Vec<MirOperand> = (0..5).map(int).collect();
        let rms = RowCall::of(MirCollectionOp::TensorRmsNorm, &args[..4]).unwrap();
        assert_eq!(rms.epsilon, Some(&args[2]));
        assert_eq!(rms.gamma, Some(&args[3]));
        assert_eq!(rms.beta, None);
        assert!(RowCall::of(MirCollectionOp::TensorRmsNorm, &args[..3]).is_none());
        let layer = RowCall::of(MirCollectionOp::TensorLayerNorm, &args[..3]).unwrap();
        assert_eq!((layer.gamma, layer.beta), (None, None));
        let affine = RowCall::of(MirCollectionOp::TensorLayerNorm, &args).unwrap();
        assert_eq!(
            (affine.gamma, affine.beta),
            (Some(&args[3]), Some(&args[4]))
        );
        let softmax = RowCall::of(MirCollectionOp::TensorSoftmax, &args[..1]).unwrap();
        assert_eq!(softmax.input, &args[0]);
        assert!(RowCall::of(MirCollectionOp::TensorSoftmax, &args[..2]).is_none());
        assert!(RowCall::of(MirCollectionOp::TensorAdd, &args[..2]).is_none());
    }
}
