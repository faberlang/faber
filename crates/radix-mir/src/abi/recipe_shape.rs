//! Transformer recipe-shape readers shared by the ABI contract and the kernel plan builders.
//!
//! These helpers resolve a transformer recipe's literal or typed operand dimensions and its
//! reduced/selected axis from the first matching MIR call. The same module owns the row-call
//! operand view, epsilon representation, constant-operand lookup, and layer-norm admission those
//! readers use. They are ABI admission: `contract.rs` and the plan builders both derive the same
//! shape facts from one function, so the readers stay with the ABI while the GPU planners move to
//! `radix-kir-lower`.
//!
//! Inputs must describe one function, and every local, temp, and type ID must belong to it and to
//! the supplied validation context. `None` means unsupported operation, absent type facts, a
//! runtime extent where the literal reader needs a value, or a failed rank/const constraint; it
//! does not mean elementwise execution is safe. Call arity must already be validated before these
//! readers index arguments. They walk MIR read-only and perform no I/O or diagnostic emission.

#![allow(private_interfaces)] // Dim stays crate-internal; these readers are shared within MIR.

use crate::tensor_type::Dim;
use crate::{
    MirCollectionOp, MirConstant, MirFunction, MirLayoutKind, MirOperand, MirPlace, MirPlaceBase,
    MirRuntimeCall, MirScalarLayout, MirStatement, MirStatementKind, MirTempId, MirTerminatorKind,
    MirType, MirValidationContext, MirValueKind,
};

/// Read literal tensor dimensions and the recipe axis from the first matching call.
///
/// Sum-axis accepts ranks 1-2 and an in-range integer const axis. Softmax accepts ranks 1-4
/// and selects the last axis. Layer norm and RMS norm accept ranks 1-2 with a last-axis const;
/// only layer norm checks epsilon/affine facts here. `RoPE` accepts ranks 1-2; gather and causal
/// softmax require rank 2. Their additional operand facts are checked by their plan builders.
///
/// Returns `None` for an unsupported operation, absent tensor type, any runtime extent, or a
/// failed rank/const constraint. Call arity must already be validated before indexing args.
pub fn transformer_recipe_shape(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    op: MirCollectionOp,
) -> Option<(Vec<u64>, u64)> {
    match op {
        MirCollectionOp::TensorSumAxis => {
            let args = transformer_statement_args(function, MirCollectionOp::TensorSumAxis)?;
            let dims = transformer_operand_dims(function, &args[0], validation)?;
            let rank = dims.len();
            if rank == 0 || rank > 2 {
                return None;
            }
            let axis = const_non_negative(args.get(1)?)?;
            if axis >= rank as u64 {
                return None;
            }
            Some((dims, axis))
        }
        MirCollectionOp::TensorLogSumExp | MirCollectionOp::TensorLogSumExpVjp => {
            let call = function
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .find_map(|statement| {
                    let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                        return None;
                    };
                    (call.intrinsic == crate::MirIntrinsic::Collection(op)).then_some(call)
                })?;
            let operands = LogSumExpCall::of(op, &call.args)?;
            operands.shape(call.return_ty, validation, |operand| {
                crate::local_ty::operand_ty(function, operand)
            })
        }
        MirCollectionOp::TensorTopk => {
            let call = function
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .find_map(|statement| {
                    let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                        return None;
                    };
                    (call.intrinsic == crate::MirIntrinsic::Collection(op)).then_some(call)
                })?;
            let operands = TopkCall::of(&call.args)?;
            let dims = transformer_operand_dims(function, operands.input, validation)?;
            let axis = usize::try_from(operands.axis).ok()?;
            dims.get(axis)?;
            Some((dims, operands.axis))
        }
        MirCollectionOp::TensorSoftmax => {
            let args = transformer_statement_args(function, MirCollectionOp::TensorSoftmax)?;
            let dims = transformer_operand_dims(function, &args[0], validation)?;
            let rank = dims.len();
            // Rank 1-4: batched softmax carries leading
            // head/query axes over the same last-axis row law; rank 5+
            // stays outside the admitted surface.
            if rank == 0 || rank > 4 {
                return None;
            }
            Some((dims, (rank - 1) as u64))
        }
        MirCollectionOp::TensorLayerNorm => {
            let args = transformer_statement_args(function, MirCollectionOp::TensorLayerNorm)?;
            let dims = transformer_operand_dims(function, &args[0], validation)?;
            let rank = dims.len();
            if rank == 0 || rank > 2 {
                return None;
            }
            let axis = (rank - 1) as u64;
            // The row recipe has only a last-axis width; accepting another axis would
            // give the same launch geometry a different normalization meaning.
            if const_non_negative(args.get(1)?)? != axis {
                return None;
            }
            let typed_dims: Vec<Dim> = dims.iter().copied().map(Dim::Literal).collect();
            layer_norm_const_facts(function, validation, &typed_dims, axis)?;
            Some((dims, axis))
        }
        MirCollectionOp::TensorRmsNorm => {
            // RMSNorm normalizes over the last axis (row-wise,
            // like softmax/layer-norm); the const axis must agree.
            let args = transformer_statement_args(function, MirCollectionOp::TensorRmsNorm)?;
            let dims = transformer_operand_dims(function, &args[0], validation)?;
            let rank = dims.len();
            if rank == 0 || rank > 2 {
                return None;
            }
            let axis = (rank - 1) as u64;
            if const_non_negative(args.get(1)?)? != axis {
                return None;
            }
            Some((dims, axis))
        }
        MirCollectionOp::TensorRope | MirCollectionOp::TensorRopeHalf => {
            // RoPE rotates on the last axis. Pairing is a plan fact
            // (`rotate_half`); the shape contract is shared.
            let args = transformer_statement_args(function, op)?;
            let dims = transformer_operand_dims(function, &args[0], validation)?;
            let rank = dims.len();
            if rank == 0 || rank > 2 {
                return None;
            }
            Some((dims, (rank - 1) as u64))
        }
        MirCollectionOp::TensorCausalMaskedSoftmax => {
            // The causal masked-row softmax consumes a rank-2 causal
            // score matrix `[rows, cols]`.
            let args =
                transformer_statement_args(function, MirCollectionOp::TensorCausalMaskedSoftmax)?;
            let dims = transformer_operand_dims(function, &args[0], validation)?;
            if dims.len() != 2 {
                return None;
            }
            Some((dims, 1))
        }
        MirCollectionOp::TensorCruxEntropia => {
            // Cross-entropy consumes equal-shaped rank-1/rank-2 logits and
            // targets; the last axis is the class row width and the leading
            // axes (rank 2's one axis) are the batch rows. A runtime extent
            // is a launch fact this literal reader does not carry; such a
            // call stays unplanned and fails closed at the plan pass.
            let args = transformer_statement_args(function, MirCollectionOp::TensorCruxEntropia)?;
            let dims = transformer_operand_dims(function, &args[0], validation)?;
            let rank = dims.len();
            if rank == 0 || rank > 2 {
                return None;
            }
            if dims.iter().any(|extent| *extent == 0) {
                return None;
            }
            let targets = transformer_operand_dims(function, args.get(1)?, validation)?;
            if targets != dims {
                return None;
            }
            Some((dims, (rank - 1) as u64))
        }
        MirCollectionOp::TensorCruxEntropiaInteger
        | MirCollectionOp::TensorCruxEntropiaIntegerVjp => {
            let args = transformer_statement_args(function, op)?;
            let vjp = op == MirCollectionOp::TensorCruxEntropiaIntegerVjp;
            let tensor_args = args.get(..args.len().checked_sub(usize::from(vjp))?)?;
            if !matches!(tensor_args.len(), 2 | 3) {
                return None;
            }
            let dims = transformer_operand_dims(function, &tensor_args[0], validation)?;
            let [batch, _classes] = *dims.as_slice() else {
                return None;
            };
            // Zero classes and an empty batch both reach the kernel's faults:
            // an empty batch has a zero total weight, and with no classes every
            // active row's ID is out of range.
            for operand in &tensor_args[1..] {
                if transformer_operand_dims(function, operand, validation)? != [batch] {
                    return None;
                }
            }
            Some((dims, 1))
        }
        MirCollectionOp::TensorGather => {
            // The row-gather table is a rank-2 `[V, D]` tensor; the
            // id count resolves separately from the return-type dims (the
            // shape facts the plan pass cross-checks).
            let args = transformer_statement_args(function, MirCollectionOp::TensorGather)?;
            let dims = transformer_operand_dims(function, &args[0], validation)?;
            if dims.len() != 2 {
                return None;
            }
            Some((dims, 1))
        }
        _ => None,
    }
}

/// Read row-recipe dimensions while retaining `Dim::Runtime` and resolve the last axis.
///
/// Softmax admits ranks 1-4, layer norm/RMS norm ranks 1-2 with an agreeing const axis, RoPE
/// ranks 1-2 over its last axis, and causal softmax rank 2. Layer norm also checks epsilon and
/// affine operands. Other recipes use the literal helper instead. `None` means an unsupported op,
/// unavailable type facts, or a failed rank/const constraint, not an empty shape. Call arity must
/// already be valid; runtime softmax ranks 3-4 are refused later by the public plan constructor.
pub fn transformer_recipe_shape_typed(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    op: MirCollectionOp,
) -> Option<(Vec<Dim>, u64)> {
    match op {
        MirCollectionOp::TensorSoftmax => {
            let args = transformer_statement_args(function, MirCollectionOp::TensorSoftmax)?;
            let dims = transformer_operand_dims_typed(function, &args[0], validation)?;
            let rank = dims.len();
            // Rank 1-4: the same shape surface the literal helper
            // admits.
            if rank == 0 || rank > 4 {
                return None;
            }
            Some((dims, (rank - 1) as u64))
        }
        MirCollectionOp::TensorLayerNorm => {
            let args = transformer_statement_args(function, MirCollectionOp::TensorLayerNorm)?;
            let dims = transformer_operand_dims_typed(function, &args[0], validation)?;
            let rank = dims.len();
            if rank == 0 || rank > 2 {
                return None;
            }
            let axis = (rank - 1) as u64;
            // A runtime extent changes the width's value, not which axis is normalized.
            if const_non_negative(args.get(1)?)? != axis {
                return None;
            }
            layer_norm_const_facts(function, validation, &dims, axis)?;
            Some((dims, axis))
        }
        MirCollectionOp::TensorRmsNorm => {
            // Keep the same last-axis law as the literal RMS norm recipe.
            let args = transformer_statement_args(function, MirCollectionOp::TensorRmsNorm)?;
            let dims = transformer_operand_dims_typed(function, &args[0], validation)?;
            let rank = dims.len();
            if rank == 0 || rank > 2 {
                return None;
            }
            let axis = (rank - 1) as u64;
            if const_non_negative(args.get(1)?)? != axis {
                return None;
            }
            Some((dims, axis))
        }
        MirCollectionOp::TensorRope | MirCollectionOp::TensorRopeHalf => {
            // Keep the literal helper's last-axis law while retaining a
            // launch-bound row width and table extent.
            let args = transformer_statement_args(function, op)?;
            let dims = transformer_operand_dims_typed(function, &args[0], validation)?;
            let rank = dims.len();
            if rank == 0 || rank > 2 {
                return None;
            }
            Some((dims, (rank - 1) as u64))
        }
        MirCollectionOp::TensorCausalMaskedSoftmax => {
            // The causal masked-row softmax consumes a score matrix, or (ranks 3-4)
            // a batch of them over leading head axes; the last axis is the row.
            let args =
                transformer_statement_args(function, MirCollectionOp::TensorCausalMaskedSoftmax)?;
            let dims = transformer_operand_dims_typed(function, &args[0], validation)?;
            if !(2..=4).contains(&dims.len()) {
                return None;
            }
            let axis = (dims.len() - 1) as u64;
            Some((dims, axis))
        }
        _ => None,
    }
}

/// Read a direct nonnegative integer constant as a tensor axis or rotary-embedding fact.
///
/// Negative signed constants, noninteger constants, and every nonconstant operand return
/// `None`. Unlike epsilon resolution, this does not follow a materialized temporary.
pub fn const_non_negative(operand: &MirOperand) -> Option<u64> {
    match operand {
        MirOperand::Constant(MirConstant::Int(value)) => u64::try_from(*value).ok(),
        MirOperand::Constant(MirConstant::UInt(value)) => Some(*value),
        _ => None,
    }
}

/// Borrow args of the first runtime call carrying `op`, in stored block/statement order.
///
/// `None` means no matching runtime call. A present empty argument slice is
/// not rejected; callers requiring operands rely on already-validated arity.
pub fn transformer_statement_args(
    function: &MirFunction,
    op: MirCollectionOp,
) -> Option<&[MirOperand]> {
    for block in &function.blocks {
        for statement in &block.statements {
            if crate::collection_ops::statement_collection_op(statement) != Some(op) {
                continue;
            }
            let MirStatementKind::RuntimeCall {
                call: MirRuntimeCall { args, .. },
                ..
            } = &statement.kind
            else {
                continue;
            };
            return Some(args);
        }
    }
    None
}

/// Resolve literal tensor dimensions for an operand; any runtime extent gives `None`.
///
/// Missing local/temp type facts and nontensor types also return `None`;
/// literal extents, including zero, are copied without validation.
pub fn transformer_operand_dims(
    function: &MirFunction,
    operand: &MirOperand,
    validation: &MirValidationContext<'_>,
) -> Option<Vec<u64>> {
    transformer_operand_dims_typed(function, operand, validation)?
        .into_iter()
        .map(|dim| match dim {
            Dim::Literal(count) => Some(count),
            Dim::Runtime => None,
        })
        .collect()
}

/// Resolve tensor dimensions through local or temporary types, retaining `Dim::Runtime`.
///
/// Nonliteral shape entries are preserved as runtime-classified dimensions, not evaluated;
/// this classification alone does not prove that a launch extent resource exists.
///
/// IDs must belong to `function`, and `validation` must contain its type arena.
/// Missing base types or a failed tensor-type lookup return `None`. This uses
/// the base slot's type, not a separately derived projected-place type. Constants and
/// statement-defined `MirOperand::Value` inputs are not resolved by this helper.
pub fn transformer_operand_dims_typed(
    function: &MirFunction,
    operand: &MirOperand,
    validation: &MirValidationContext<'_>,
) -> Option<Vec<Dim>> {
    // Additive softmax may read an elementwise temporary `(x + mask)`.
    // Its type lives in the temporary table, not the local-only lookup;
    // retain the same typed shape evidence for both operand forms.
    let ty = crate::local_ty::operand_local_ty(function, operand).or_else(|| {
        let temp = match operand {
            MirOperand::Temp(temp) => Some(*temp),
            MirOperand::Place(place) => match place.base {
                MirPlaceBase::Temp(temp) => Some(temp),
                MirPlaceBase::Local(_) => None,
            },
            _ => None,
        }?;
        function
            .temps
            .iter()
            .find(|entry| entry.id == temp)
            .map(|entry| entry.ty)
    })?;
    crate::tensor_type::tensor_dims(ty, validation).ok()
}

/// Named operands shared by MIR validation and the strided KIR recipes.
#[derive(Debug, Clone, Copy)]
pub struct LogSumExpCall<'a> {
    pub input: &'a MirOperand,
    pub upstream: Option<&'a MirOperand>,
    pub axis: u64,
}

impl<'a> LogSumExpCall<'a> {
    /// Read `[input, axis]` or `[input, upstream, axis]`. The axis is never a buffer.
    pub fn of(op: MirCollectionOp, args: &'a [MirOperand]) -> Option<Self> {
        let (input, upstream, axis) = match (op, args) {
            (MirCollectionOp::TensorLogSumExp, [input, axis]) => (input, None, axis),
            (MirCollectionOp::TensorLogSumExpVjp, [input, upstream, axis]) => {
                (input, Some(upstream), axis)
            }
            _ => return None,
        };
        Some(Self {
            input,
            upstream,
            axis: const_non_negative(axis)?,
        })
    }

    /// Require f32 and the exact axis-deleted shape, not just matching counts.
    pub fn shape(
        self,
        result: MirType,
        validation: &MirValidationContext<'_>,
        mut operand_ty: impl FnMut(&MirOperand) -> Option<MirType>,
    ) -> Option<(Vec<u64>, u64)> {
        use radix_types::{NumericWidth, Primitive, Type};
        let dims_of = |ty: MirType| {
            let Type::Tensor(elem, _) = *validation.types.get(ty.semantic_id()) else {
                return None;
            };
            if !matches!(
                validation.types.get(elem),
                Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
            ) {
                return None;
            }
            crate::tensor_type::tensor_literal_dims(ty, validation).ok()
        };
        let dims = dims_of(operand_ty(self.input)?)?;
        let axis = usize::try_from(self.axis).ok()?;
        dims.get(axis)?;
        let mut reduced = dims.clone();
        reduced.remove(axis);
        let result_dims = dims_of(result)?;
        if let Some(upstream) = self.upstream {
            if result_dims != dims || dims_of(operand_ty(upstream)?)? != reduced {
                return None;
            }
        } else if result_dims != reduced {
            return None;
        }
        Some((dims, self.axis))
    }
}

/// Tensor ordering mode, encoded as a constant count at the MIR ABI boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopkSelection {
    /// Fixed-count top-k, including zero.
    Fixed(u64),
    /// Full selected-axis permutation.
    FullAxis,
}

impl TopkSelection {
    /// Decode the full-axis tag or a non-negative fixed count.
    pub fn from_operand(operand: &MirOperand) -> Option<Self> {
        match operand {
            MirOperand::Constant(MirConstant::Int(-1)) => Some(Self::FullAxis),
            _ => const_non_negative(operand).map(Self::Fixed),
        }
    }
}

/// Named operands of a `MirCollectionOp::TensorTopk` call: `[input, k, axis, descending]`.
#[derive(Debug, Clone, Copy)]
pub struct TopkCall<'a> {
    pub input: &'a MirOperand,
    pub selection: TopkSelection,
    pub axis: u64,
    pub descending: bool,
}

impl<'a> TopkCall<'a> {
    /// Parse `[input, k, axis, descending]`; `k = -1` denotes full-axis selection,
    /// while nonnegative counts retain fixed top-k semantics.
    pub fn of(args: &'a [MirOperand]) -> Option<Self> {
        let [input, k, axis, descending] = args else {
            return None;
        };
        let MirOperand::Constant(MirConstant::Bool(descending)) = descending else {
            return None;
        };
        Some(Self {
            input,
            selection: TopkSelection::from_operand(k)?,
            axis: const_non_negative(axis)?,
            descending: *descending,
        })
    }
}

/// The precision a row operation computes in: `f64` for an `f64` tensor, `f32` for every other
/// float element (a narrower element widens to `f32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputePrecision {
    F32,
    F64,
}

/// A normalization's epsilon as the plan holds it.
///
/// A literal is rounded once, to the program's [`ComputePrecision`]: an `f64` program keeps the
/// call's value, an `f32` program holds it rounded to `f32`. Every route reads this value, so
/// routes agree; none rounds it again to a narrower type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanEpsilon {
    /// A scalar MIR operand bound at launch.
    Dynamic,
    /// A literal in `f32`, as bits.
    F32(u32),
    /// A literal in `f64`, as bits.
    F64(u64),
}

impl PlanEpsilon {
    /// The literal `value` in `precision`, rounded once. No admission check: finite and positive
    /// are the recipe's.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "an f32 program computes with the epsilon rounded once to f32"
    )]
    pub fn literal(value: f64, precision: ComputePrecision) -> Self {
        match precision {
            ComputePrecision::F32 => Self::F32((value as f32).to_bits()),
            ComputePrecision::F64 => Self::F64(value.to_bits()),
        }
    }

    /// The literal widened exactly to `f64`, or `None` for a dynamic epsilon.
    #[must_use]
    pub fn value(self) -> Option<f64> {
        match self {
            Self::Dynamic => None,
            Self::F32(bits) => Some(f64::from(f32::from_bits(bits))),
            Self::F64(bits) => Some(f64::from_bits(bits)),
        }
    }

    /// Whether the epsilon is a scalar operand rather than a literal.
    #[must_use]
    pub const fn is_dynamic(self) -> bool {
        matches!(self, Self::Dynamic)
    }
}

/// The cross-entropy recipe's plan epsilon: the literal `1e-7` the plan
/// carries for shape compatibility. The log-softmax computation no longer
/// applies it. The recipe has no dynamic-epsilon form.
pub fn crux_entropia_epsilon() -> f64 {
    1e-7
}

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

/// The precision a row operation computes in, from its receiver's element type: `f64` for an
/// `f64` tensor, `f32` for every other element.
pub fn row_precision(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    receiver: &MirOperand,
) -> ComputePrecision {
    let element = crate::local_ty::operand_ty(function, receiver)
        .and_then(|ty| crate::abi::tensor_element_type(ty, validation))
        .and_then(|element| validation.layouts.layout_for_type(element).ok());
    match element.map(|layout| layout.kind) {
        Some(MirLayoutKind::Scalar(MirScalarLayout::F64)) => ComputePrecision::F64,
        _ => ComputePrecision::F32,
    }
}

/// Resolve a normalization's epsilon operand: a float literal rounded once to the program's
/// precision, or a scalar local (dynamic).
///
/// A literal must be finite and positive after rounding; `allow_zero` also admits a literal
/// zero (layer normalization). A literal that rounds to zero (underflow) or past the finite range
/// is refused, as is a nonliteral operand that is not a scalar local.
pub fn row_epsilon(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    receiver: &MirOperand,
    epsilon: &MirOperand,
    allow_zero: bool,
) -> Option<PlanEpsilon> {
    match literal_const_operand(function, epsilon) {
        Some(MirConstant::Float(value)) => {
            // A zero is one zero, whatever its sign.
            let value = if value == 0.0 { 0.0 } else { value };
            let epsilon =
                PlanEpsilon::literal(value, row_precision(function, validation, receiver));
            let rounded = epsilon.value()?;
            let admitted = rounded.is_finite()
                && if allow_zero {
                    value >= 0.0 && (value == 0.0 || rounded > 0.0)
                } else {
                    rounded > 0.0
                };
            admitted.then_some(epsilon)
        }
        Some(_) => None,
        None => {
            let epsilon_local = crate::read_analysis::operand_local(epsilon)?;
            let epsilon_ty = crate::local_ty::local_ty(function, epsilon_local)?;
            validation
                .layouts
                .layout_for_type(epsilon_ty)
                .is_ok_and(|layout| matches!(layout.kind, MirLayoutKind::Scalar(_)))
                .then_some(PlanEpsilon::Dynamic)
        }
    }
}

/// Resolve layer norm's epsilon and check optional rank-1 affine peers.
///
/// The call must have three to five args. A literal epsilon must be a float, nonnegative,
/// and finite after rounding to the program's precision; positive underflow is refused. A
/// nonliteral epsilon must name a scalar local (dynamic; a literal zero is a literal). Gamma and
/// beta, when present, must have extent-compatible rank-1 types. Returns `None` on any failed
/// fact.
#[allow(private_interfaces)] // Dim stays crate-internal; this helper is shared within MIR.
pub fn layer_norm_const_facts(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    dims: &[Dim],
    axis: u64,
) -> Option<PlanEpsilon> {
    let args = transformer_statement_args(function, MirCollectionOp::TensorLayerNorm)?;
    let epsilon = RowCall::of(MirCollectionOp::TensorLayerNorm, args)?.epsilon?;
    let epsilon = row_epsilon(function, validation, args.first()?, epsilon, true)?;
    let norm_index = usize::try_from(axis)
        .ok()
        .filter(|index| *index < dims.len())?;
    let norm_extent = dims[norm_index];
    for affine in args.iter().skip(3) {
        let affine_ty = crate::local_ty::operand_local_ty(function, affine)?;
        let affine_dims = crate::tensor_type::tensor_dims(affine_ty, validation).ok()?;
        if affine_dims.len() != 1 || !affine_extent_agrees(affine_dims[0], norm_extent) {
            return None;
        }
    }
    Some(epsilon)
}

/// Test whether an affine extent can match the normalization width.
///
/// Literal pairs must be equal. Any affine extent is accepted against a runtime width for
/// launch-time reconciliation; a runtime peer against a literal width is refused.
pub fn affine_extent_agrees(affine: Dim, norm: Dim) -> bool {
    match (affine, norm) {
        (Dim::Literal(affine), Dim::Literal(norm)) => affine == norm,
        (Dim::Literal(_) | Dim::Runtime, Dim::Runtime) => true,
        (Dim::Runtime, Dim::Literal(_)) => false,
    }
}

/// Whether `place` names the whole temporary `temp` (no projections).
fn is_whole_temp_place(place: &MirPlace, temp: MirTempId) -> bool {
    place.projections.is_empty() && place.base == MirPlaceBase::Temp(temp)
}

/// Whether `statement` writes the whole temporary `temp` as a destination
/// (const/non-const `Assign`, call destination, or construct destination).
fn statement_writes_whole_temp(statement: &MirStatement, temp: MirTempId) -> bool {
    match &statement.kind {
        MirStatementKind::Assign { place, .. } => is_whole_temp_place(place, temp),
        MirStatementKind::Call { destination, .. }
        | MirStatementKind::RuntimeCall { destination, .. } => destination
            .as_ref()
            .is_some_and(|place| is_whole_temp_place(place, temp)),
        MirStatementKind::Construct { destination, .. } => is_whole_temp_place(destination, temp),
    }
}

/// Whether `terminator` writes the whole temporary `temp` as a destination
/// or error place. `TryCall` is the only terminator that writes places.
fn terminator_writes_whole_temp(terminator: &MirTerminatorKind, temp: MirTempId) -> bool {
    match terminator {
        MirTerminatorKind::TryCall {
            destination,
            error_place,
            ..
        } => {
            is_whole_temp_place(error_place, temp)
                || destination
                    .as_ref()
                    .is_some_and(|place| is_whole_temp_place(place, temp))
        }
        MirTerminatorKind::Return(_)
        | MirTerminatorKind::ReturnError(_)
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Branch { .. }
        | MirTerminatorKind::Switch { .. }
        | MirTerminatorKind::Unreachable => false,
    }
}

/// Clone a direct constant or the constant assigned to a whole temporary.
///
/// A temporary must have exactly one whole-temp statement writer, a constant `Assign`, and
/// no whole-temp `TryCall` destination/error write anywhere in `function`. Other whole-temp
/// writers, multiple definitions, projected input operands, locals, and unresolved values
/// return `None`; this is not constant folding or expression evaluation.
///
/// The scan does not establish dominance, initialization at the use, or absence of projected
/// writes into the temporary. Callers must already know that the unique whole-temp assignment
/// is the operand's value, as for frontend literal materialization. IDs are function-local.
/// A direct constant is cloned immediately, without inspecting `function`; an otherwise
/// eligible temporary with no writer returns `None`. Only a direct constant RHS is recognized:
/// chains of temporary copies and arithmetic are not followed. All constant kinds are returned
/// as stored; numeric range and operation-specific constraints belong to the caller.
#[must_use]
pub fn literal_const_operand(function: &MirFunction, operand: &MirOperand) -> Option<MirConstant> {
    if let MirOperand::Constant(constant) = operand {
        return Some(constant.clone());
    }
    let temp = match operand {
        MirOperand::Temp(temp) => *temp,
        MirOperand::Place(place) if place.projections.is_empty() => {
            let MirPlaceBase::Temp(temp) = place.base else {
                return None;
            };
            temp
        }
        _ => return None,
    };
    let mut found = None;
    for block in &function.blocks {
        for statement in &block.statements {
            if !statement_writes_whole_temp(statement, temp) {
                continue;
            }
            // Any whole-temp writer must be the one constant assign; a call
            // destination, construct destination, or non-const assign fails
            // closed.
            let MirStatementKind::Assign { value, .. } = &statement.kind else {
                return None;
            };
            let MirValueKind::Operand(MirOperand::Constant(constant)) = &value.kind else {
                return None;
            };
            if found.is_some() {
                return None;
            }
            found = Some(constant);
        }
        if terminator_writes_whole_temp(&block.terminator.kind, temp) {
            return None;
        }
    }
    found.cloned()
}
