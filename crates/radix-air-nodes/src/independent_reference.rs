//! S3-A6 independent reference executor — the equivalence gate's reference.
//!
//! Gate bullets 3–4 (stage-3-delivery.md N3.5) are proven WITHOUT the false
//! `to_mir_program` oracle (`air_to_mir_backward_proof.rs:204-264`, whose
//! witness MIR IS production MIR). This module is the **genuinely independent
//! reference** the re-lowered gate checks the device-path kernel derivation
//! against.
//!
//! INDEPENDENCE CONTRACT: this module re-derives the expected kernel sequence
//! and the expected numeric gradients DIRECTLY from the AIR companion (and
//! primal) body. It must never re-enter the production bridge:
//!
//! - it does NOT call `to_mir_program` / `to_mir_bridge` (in `radix-air`),
//! - it does NOT consult the MIR plan surface (`device_program_plans`,
//!   `kernel_plan`, the faber/Metal/CUDA constructor),
//! - it does NOT construct, validate, or execute MIR at all.
//!
//! The only inputs are the AIR AST (`crate::nodes`) and `radix_types` shape
//! facts. Independence is structural (defect-audit P0-1): this module lives in
//! the `radix-air-nodes` leaf, whose dependency set is `{radix-hir,
//! radix-intrinsics, radix-lexer, radix-types}` only — no dependency path reaches the MIR crate
//! or the production bridge, so re-entering it is an unresolvable-name compile
//! error. The former `reference_never_reenters_to_mir_program` source-scan
//! test was deleted with this extraction: string asserts never enforce
//! architecture.
//!
//! The AIR→collection-op kind table below is a SEPARATE copy of the
//! documented facts (the production table lives in `to_mir.rs::mir_tensor_op`);
//! the reference never consults the production code, so a divergence between
//! the two is exactly what this gate must catch.

// All numeric casts in the reference interpreter are semantic f32/f64
// conversions: the fixture inputs and literals narrow to device (f32)
// precision by design, and the element count is bounded far below the f32
// mantissa width in every exercised shape.
#![expect(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use crate::nodes::{
    AirBinOp, AirExpr, AirFieldKey, AirFunction, AirLiteral, AirTensorOp, AirValueId,
};
use radix_lexer::Interner;
use radix_types::{IndexExpr, NumericWidth, Type, TypeTable, exact_rational::ExactRational};

/// The shape class of an expected kernel unit, re-derived from the AIR tensor
/// op. Elementwise and fill ops become elementwise-style kernels; mean/sum
/// become reduction kernels. This classification is independent of any MIR
/// plan surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelUnitShape {
    Elementwise,
    Reduction,
    Fill,
}

impl KernelUnitShape {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Elementwise => "elementwise",
            Self::Reduction => "reduction",
            Self::Fill => "fill",
        }
    }
}

/// The collection-op kind an expected kernel unit lowers to, re-derived from
/// the AIR tensor op by this module's own static table.
///
/// Labels match the canonical collection-op variant spellings of the MIR
/// program model so the gate test can compare the reference against the
/// production collection-MIR facts by label — but this enum is independent of
/// the MIR crate by construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpectedCollectionOp {
    TensorAdd,
    TensorSub,
    TensorMul,
    TensorDiv,
    TensorNeg,
    /// Production MIR `TensorMath(Abs)` — label is the Debug spelling.
    TensorMathAbs,
    Sum,
    SumAxis,
    TensorMean,
    TensorMax,
    TensorMin,
    TensorMatMul,
    TensorFill,
    TensorReshape,
    TensorExpand,
    TensorTranspose,
    TensorLayerNorm,
    TensorSoftmax,
    TensorCruxEntropia,
    TensorRmsNorm,
    TensorRope,
    TensorGather,
}

impl ExpectedCollectionOp {
    /// Map an AIR tensor op to its collection-op kind. Ops that lower to a
    /// scalar `MirUnOp` (Exp/Log/Relu/Sqrt/Gelu/Tanh) are not collection ops
    /// and return `None`. Abs lowers to MIR `TensorMath(Abs)` and maps to
    /// [`Self::TensorMathAbs`].
    #[must_use]
    pub fn from_tensor_op(op: AirTensorOp) -> Option<Self> {
        match op {
            AirTensorOp::Add => Some(Self::TensorAdd),
            AirTensorOp::Sub => Some(Self::TensorSub),
            AirTensorOp::Mul => Some(Self::TensorMul),
            AirTensorOp::Div => Some(Self::TensorDiv),
            AirTensorOp::Neg => Some(Self::TensorNeg),
            AirTensorOp::Abs => Some(Self::TensorMathAbs),
            AirTensorOp::Sum => Some(Self::Sum),
            AirTensorOp::Mean => Some(Self::TensorMean),
            AirTensorOp::Max => Some(Self::TensorMax),
            AirTensorOp::Min => Some(Self::TensorMin),
            AirTensorOp::MatMul => Some(Self::TensorMatMul),
            AirTensorOp::Fill => Some(Self::TensorFill),
            AirTensorOp::Reshape => Some(Self::TensorReshape),
            AirTensorOp::Expand => Some(Self::TensorExpand),
            AirTensorOp::Cast => None,
            // Stop-gradient is a forward identity with no kernel unit of its own.
            AirTensorOp::Detach => None,
            // Round lowers to TensorMath(Round) in production MIR but is not
            // yet mirrored here; Abs is mapped above as TensorMathAbs.
            AirTensorOp::Round => None,
            AirTensorOp::Transpose => Some(Self::TensorTranspose),
            AirTensorOp::LayerNorm { .. } => Some(Self::TensorLayerNorm),
            AirTensorOp::Softmax => Some(Self::TensorSoftmax),
            AirTensorOp::SumAxis { .. } => Some(Self::SumAxis),
            AirTensorOp::CrossEntropy => Some(Self::TensorCruxEntropia),
            AirTensorOp::CrossEntropyInteger
            | AirTensorOp::CrossEntropyIntegerVjp
            | AirTensorOp::LogSumExp { .. }
            | AirTensorOp::LogSumExpVjp { .. } => None,
            AirTensorOp::RmsNorm { .. } => Some(Self::TensorRmsNorm),
            AirTensorOp::Rope { .. } => Some(Self::TensorRope),
            // Batched attention has no independent scalar reference: its
            // fused target-lane recipe is proven by the device correctness
            // run, not by this layer.
            AirTensorOp::BatchedAttention { .. } => None,
            AirTensorOp::Gather => Some(Self::TensorGather),
            // The static-axis indexed family is AIR-only until its MIR
            // dispatch exists; the bridge refuses it explicitly.
            AirTensorOp::IndexedGather { .. } | AirTensorOp::IndexedScatter { .. } => None,
            // ScatterAdd is an AIR reverse-AD node with no MIR collection
            // contract in this delivery.
            // A serial-combine scan is not a single kernel unit at this
            // reference layer (the combine is a separate AIR function).
            // Unary activation ops lower through the scalar `MirUnOp` path,
            // not a collection runtime call (documented AIR→MIR facts).
            // The lifted mask/select family lowers through MIR `TensorLift`,
            // not a collection runtime call (same documented-fact posture).
            AirTensorOp::Permute(_)
            | AirTensorOp::Concat { .. }
            | AirTensorOp::SliceAxis { .. }
            | AirTensorOp::ScatterAdd
            | AirTensorOp::Scan { .. }
            | AirTensorOp::Exp
            | AirTensorOp::Log
            | AirTensorOp::Relu
            | AirTensorOp::Sqrt
            | AirTensorOp::Gelu
            | AirTensorOp::Tanh
            | AirTensorOp::Lt
            | AirTensorOp::Gt
            | AirTensorOp::LtEq
            | AirTensorOp::GtEq
            | AirTensorOp::Eq
            | AirTensorOp::NotEq
            | AirTensorOp::And
            | AirTensorOp::Or
            | AirTensorOp::Not
            | AirTensorOp::Select => None,
        }
    }

    #[must_use]
    pub fn shape(self) -> KernelUnitShape {
        match self {
            Self::TensorMean | Self::TensorMax | Self::TensorMin | Self::Sum | Self::SumAxis => {
                KernelUnitShape::Reduction
            }
            Self::TensorFill => KernelUnitShape::Fill,
            Self::TensorAdd
            | Self::TensorSub
            | Self::TensorMul
            | Self::TensorDiv
            | Self::TensorNeg
            | Self::TensorMathAbs
            | Self::TensorMatMul
            | Self::TensorReshape
            | Self::TensorExpand
            | Self::TensorTranspose
            | Self::TensorLayerNorm
            | Self::TensorSoftmax
            | Self::TensorCruxEntropia
            | Self::TensorRmsNorm
            | Self::TensorRope
            | Self::TensorGather => KernelUnitShape::Elementwise,
        }
    }

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::TensorAdd => "TensorAdd",
            Self::TensorSub => "TensorSub",
            Self::TensorMul => "TensorMul",
            Self::TensorDiv => "TensorDiv",
            Self::TensorNeg => "TensorNeg",
            // Matches `format!("{:?}", MirCollectionOp::TensorMath(Abs))`.
            Self::TensorMathAbs => "TensorMath(Abs)",
            Self::Sum => "Sum",
            Self::SumAxis => "SumAxis",
            Self::TensorMean => "TensorMean",
            Self::TensorMax => "TensorMax",
            Self::TensorMin => "TensorMin",
            Self::TensorMatMul => "TensorMatMul",
            Self::TensorFill => "TensorFill",
            Self::TensorReshape => "TensorReshape",
            Self::TensorExpand => "TensorExpand",
            Self::TensorTranspose => "TensorTranspose",
            Self::TensorLayerNorm => "TensorLayerNorm",
            Self::TensorSoftmax => "TensorSoftmax",
            Self::TensorCruxEntropia => "TensorCruxEntropia",
            Self::TensorRmsNorm => "TensorRmsNorm",
            Self::TensorRope => "TensorRope",
            Self::TensorGather => "TensorGather",
        }
    }
}

/// Which AIR function a derived kernel unit originates from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OriginFunctionKind {
    Primal,
    Companion,
}

impl OriginFunctionKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Primal => "primal",
            Self::Companion => "companion",
        }
    }
}

/// One expected kernel unit: the independent reference's prediction of what
/// the device path's materializer must derive from the AIR body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelUnitDerivation {
    /// The AIR function this unit originates from.
    pub origin: OriginFunctionKind,
    /// Binding index within that function's body.
    pub binding_index: usize,
    /// The collection-op kind the unit lowers to.
    pub op: ExpectedCollectionOp,
    /// The tensor element count of the unit's operand.
    pub element_count: usize,
}

/// The independent reference's expected kernel sequence for a
/// primal + companion pair, plus the companion's result-tuple contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedKernelSequence {
    /// Kernel units from the primal AIR body (forward), in binding order.
    pub forward_units: Vec<KernelUnitDerivation>,
    /// Kernel units from the companion AIR body, in binding order.
    pub companion_units: Vec<KernelUnitDerivation>,
    /// The companion's result tuple binds this many gradient output slots.
    pub result_tuple_slots: usize,
}

impl ExpectedKernelSequence {
    /// All units in materializer order: forward first, then companion.
    #[must_use]
    pub fn all_units(&self) -> Vec<&KernelUnitDerivation> {
        self.forward_units
            .iter()
            .chain(self.companion_units.iter())
            .collect()
    }

    /// The ordered collection-op labels, for comparison against the
    /// production canonical collection-MIR facts.
    #[must_use]
    pub fn expected_collection_op_labels(&self) -> Vec<&'static str> {
        self.all_units()
            .into_iter()
            .map(|unit| unit.op.label())
            .collect()
    }
}

/// Re-derive the expected kernel sequence from the AIR bodies alone.
///
/// The derivation walks each function's bindings in order and records every
/// tensor op that becomes a collection kernel unit, along with the tensor
/// element count read from the function's first tensor parameter type. The
/// companion's result tuple element count is the gradient output slot count.
#[must_use]
pub fn derive_expected_kernel_sequence(
    primal: &AirFunction,
    companion: &AirFunction,
    types: &TypeTable,
) -> ExpectedKernelSequence {
    let element_count = tensor_element_count(types, primal)
        .or_else(|| tensor_element_count(types, companion))
        .unwrap_or(0);
    let forward_units = derive_units(primal, OriginFunctionKind::Primal, element_count);
    let companion_units = derive_units(companion, OriginFunctionKind::Companion, element_count);
    let result_tuple_slots = result_tuple_slot_count(companion);
    ExpectedKernelSequence {
        forward_units,
        companion_units,
        result_tuple_slots,
    }
}

fn derive_units(
    function: &AirFunction,
    origin: OriginFunctionKind,
    element_count: usize,
) -> Vec<KernelUnitDerivation> {
    function
        .body
        .bindings
        .iter()
        .enumerate()
        .filter_map(|(index, binding)| {
            let AirExpr::TensorOp { op, .. } = &binding.expr else {
                return None;
            };
            let op = ExpectedCollectionOp::from_tensor_op(*op)?;
            Some(KernelUnitDerivation {
                origin,
                binding_index: index,
                op,
                element_count,
            })
        })
        .collect()
}

fn result_tuple_slot_count(function: &AirFunction) -> usize {
    match function.body.bindings.last().map(|binding| &binding.expr) {
        Some(AirExpr::Tuple(elements)) => elements.len(),
        _ => 0,
    }
}

/// Read the tensor element count from a function's first tensor-typed
/// parameter (`tf32[1000]` → `1000`). Returns `None` when the shape is not a
/// compile-time literal (the reference is fail-closed on non-literal shapes).
#[must_use]
fn tensor_element_count(types: &TypeTable, function: &AirFunction) -> Option<usize> {
    function
        .params
        .iter()
        .find_map(|param| match types.get(param.ty) {
            Type::Tensor(_, shape_id) => match types.get_index(*shape_id) {
                IndexExpr::Literal(n) => Some(usize::try_from(*n).ok()?),
                _ => None,
            },
            _ => None,
        })
}

/// Error surfaced when the reference cannot interpret an AIR binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndependentReferenceError {
    pub message: String,
    /// A stable not-yet identity, when the refusal is a gap; `None` for a
    /// permanent unsupported form. The message is rendered prose, so this
    /// crate-internal fact names the class without parsing it.
    pub reason: Option<&'static str>,
}

impl std::fmt::Display for IndependentReferenceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for IndependentReferenceError {}

fn unsupported(feature: impl Into<String>) -> IndependentReferenceError {
    let feature = feature.into();
    IndependentReferenceError {
        message: format!("independent reference: unsupported {feature}"),
        reason: None,
    }
}

/// A valid feature this crate has not implemented yet.
fn not_yet(feature: impl Into<String>) -> IndependentReferenceError {
    IndependentReferenceError {
        reason: Some("independent_reference_not_yet"),
        ..unsupported(feature)
    }
}

/// Re-derive the expected numeric companion gradients in **device (f32)
/// precision** directly from the AIR companion body.
///
/// This is the independent reference's numeric prediction of the device
/// result: the companion semantics (fill/broadcast, scalar division, and
/// elementwise gradient accumulation) evaluated in f32, mirroring the kernel
/// arithmetic the device path must produce. It never enters the production
/// bridge — it is a standalone straight-line interpretation of the AIR body.
///
/// `inputs` holds the concrete values of the selected tensor params (in
/// parameter order); `upstream` is the seed cotangent; `element_count` is the
/// tensor length; `interner` resolves [`AirLiteral::ExactDec`] authored digit
/// text when the caller has it (fold-off AIR keeps exact leaves), and an
/// absent interner keeps those leaves refused fail-closed. The returned
/// vectors follow the companion's result tuple field order. Symbolic exact
/// materializations and arithmetic that exceeds the rational budget are refused.
///
/// # Errors
///
/// Returns [`IndependentReferenceError`] when the companion body contains an
/// AIR expression the reference does not interpret (fail-closed — the gate
/// never silently passes an unsupported shape).
pub fn reference_gradients_f32(
    companion: &AirFunction,
    inputs: &[Vec<f64>],
    upstream: f64,
    element_count: usize,
    interner: Option<&Interner>,
) -> Result<Vec<Vec<f32>>, IndependentReferenceError> {
    use std::collections::HashMap;
    let n = element_count;
    let mut values: HashMap<AirValueId, Vec<f32>> = HashMap::new();
    let mut exact: HashMap<AirValueId, Option<ExactRational>> = HashMap::new();

    // Seed params: selected tensor inputs first, then the upstream cotangent
    // (broadcast).
    let num_selected = inputs.len();
    for (i, data) in inputs.iter().enumerate() {
        let param = companion.params.get(i).ok_or_else(|| {
            unsupported(format!(
                "input {i} has no companion param ({} params)",
                companion.params.len()
            ))
        })?;
        if data.len() != n {
            return Err(unsupported(format!(
                "input {i} has {} values, expected {n}",
                data.len()
            )));
        }
        values.insert(param.value, data.iter().map(|&v| v as f32).collect());
    }
    let upstream_idx = num_selected;
    if let Some(upstream_param) = companion.params.get(upstream_idx) {
        let seed = upstream as f32;
        values.insert(upstream_param.value, vec![seed; n]);
    }

    for (index, binding) in companion.body.bindings.iter().enumerate() {
        let scalar = eval_exact(&binding.expr, &exact, interner, index)?;
        let result = if let AirExpr::Materialize { value, width } = &binding.expr {
            if !matches!(
                width,
                NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::F32 | NumericWidth::F64
            ) {
                return Err(unsupported(format!(
                    "unsupported Materialize width {width:?} at {index}"
                )));
            }
            let rational = exact
                .get(value)
                .ok_or_else(|| {
                    unsupported(format!("Materialize requires an exact scalar at {index}"))
                })?
                .as_ref()
                .ok_or_else(|| unsupported(format!("symbolic exact tree at {index}")))?;
            let rounded = rational
                .round_to_width(*width)
                .ok_or_else(|| unsupported("unsupported materialize width"))?;
            vec![rounded as f32; n]
        } else if let Some(Some(rational)) = &scalar {
            vec![rational.to_f32(); n]
        } else if matches!(scalar, Some(None))
            && !matches!(binding.expr, AirExpr::Literal(AirLiteral::SymConst(_)))
        {
            return Err(unsupported(format!(
                "unrepresentable exact tree at {index}"
            )));
        } else {
            eval_binding(&binding.expr, &values, n, index, interner)?
        };
        if let Some(scalar) = scalar {
            exact.insert(binding.value, scalar);
        } else {
            exact.remove(&binding.value);
        }
        values.insert(binding.value, result);
    }

    // The result binding is the companion's result tuple: extract each
    // field's gradient slice in field order.
    let result_binding = companion
        .body
        .bindings
        .last()
        .ok_or_else(|| unsupported("companion has no bindings"))?;
    let result_vec = values
        .get(&result_binding.value)
        .ok_or_else(|| unsupported("result value not evaluated"))?;
    let mut grads = Vec::with_capacity(num_selected);
    for i in 0..num_selected {
        let slot = slot_range(i, n)
            .and_then(|range| result_vec.get(range))
            .ok_or_else(|| {
                unsupported(format!(
                    "result tuple has no gradient slot {i} ({} values, {n} per slot)",
                    result_vec.len()
                ))
            })?;
        grads.push(slot.to_vec());
    }
    Ok(grads)
}

// Track exact scalar expressions alongside the f32 tensor table. `None` inside
// the map denotes a symbolic or unrepresentable tree that cannot be rounded reliably here.
fn eval_exact(
    expr: &AirExpr,
    exact: &std::collections::HashMap<AirValueId, Option<ExactRational>>,
    interner: Option<&Interner>,
    index: usize,
) -> Result<Option<Option<ExactRational>>, IndependentReferenceError> {
    let value = match expr {
        AirExpr::Literal(AirLiteral::ExactDec(text)) => {
            let interner = interner.ok_or_else(|| {
                unsupported(format!(
                    "exact_dec literal at binding {index} needs an interner"
                ))
            })?;
            Some(Some(
                ExactRational::from_decimal_text(interner.resolve(*text)).ok_or_else(|| {
                    unsupported(format!("invalid or oversized exact decimal at {index}"))
                })?,
            ))
        }
        AirExpr::Literal(AirLiteral::SymConst(_)) => Some(None),
        AirExpr::Literal(AirLiteral::Int(i)) => Some(Some(ExactRational::from_integer(
            radix_types::Magnus::from_i64(*i),
        ))),
        AirExpr::Copy(src) => exact.get(src).cloned(),
        AirExpr::Unary {
            op: crate::nodes::AirUnOp::Neg,
            operand,
        } => exact
            .get(operand)
            .map(|v| v.as_ref().map(ExactRational::neg)),
        AirExpr::Binary { op, lhs, rhs } if exact.contains_key(lhs) && exact.contains_key(rhs) => {
            match (&exact[lhs], &exact[rhs]) {
                (Some(a), Some(b)) => {
                    let result = match op {
                        AirBinOp::Add => a.add(b),
                        AirBinOp::Sub => a.sub(b),
                        AirBinOp::Mul => a.mul(b),
                        AirBinOp::Div => a.div(b),
                        _ => None,
                    };
                    Some(result)
                }
                _ => Some(None),
            }
        }
        _ => None,
    };
    Ok(value)
}

/// The flat range of tuple slot `slot` when every slot is `n` values wide;
/// `None` when the range does not fit in `usize`.
fn slot_range(slot: usize, n: usize) -> Option<std::ops::Range<usize>> {
    let start = slot.checked_mul(n)?;
    Some(start..start.checked_add(n)?)
}

/// Evaluate one companion binding's expression into its flat f32 vector.
///
/// # Errors
///
/// Returns [`IndependentReferenceError`] for an AIR expression the reference
/// does not interpret (fail-closed, mirroring the gate).
fn eval_binding(
    expr: &AirExpr,
    values: &std::collections::HashMap<AirValueId, Vec<f32>>,
    n: usize,
    index: usize,
    interner: Option<&Interner>,
) -> Result<Vec<f32>, IndependentReferenceError> {
    let result = match expr {
        AirExpr::Copy(src) => values
            .get(src)
            .cloned()
            .ok_or_else(|| unsupported(format!("Copy of unbound value {src:?} at {index}")))?,
        AirExpr::Literal(AirLiteral::Int(i)) => vec![(*i) as f32; n],
        AirExpr::Literal(AirLiteral::Float(f)) => vec![*f as f32; n],
        AirExpr::Literal(AirLiteral::SymConst(symbol)) => {
            vec![symbol.host_f64() as f32; n]
        }
        AirExpr::Literal(AirLiteral::Bool(b)) => {
            vec![if *b { 1.0 } else { 0.0 }; n]
        }
        // A null literal and the vacua unit both broadcast a zero vector.
        AirExpr::Literal(AirLiteral::Nil) | AirExpr::Unit => vec![0.0; n],
        // An exact decimal carries authored digit text, so the oracle resolves
        // it through the caller-supplied interner (mirroring the AIR→MIR
        // collapse) and stays fail-closed without an interner or on text that
        // is not a decimal number.
        AirExpr::Literal(AirLiteral::ExactDec(text)) => {
            let Some(interner) = interner else {
                return Err(unsupported(format!(
                    "exact_dec literal at binding {index} (needs an interner to materialize)"
                )));
            };
            let value = ExactRational::from_decimal_text(interner.resolve(*text))
                .ok_or_else(|| unsupported(format!("invalid exact decimal at {index}")))?;
            vec![value.to_f32(); n]
        }
        AirExpr::Literal(_) => {
            return Err(not_yet(format!(
                "literal kind at binding {index} (not Int/Float/Bool/Nil/SymConst)"
            )));
        }
        // The reference is fail-closed on non-literal shapes (it has no
        // type table to resolve a shape-id, so a symbolic shape-size
        // term cannot be interpreted here).
        AirExpr::ShapeSize { .. } => {
            return Err(not_yet(format!(
                "symbolic shape-size term at binding {index}"
            )));
        }
        AirExpr::Unary {
            op: crate::nodes::AirUnOp::Neg,
            operand,
        } => values
            .get(operand)
            .ok_or_else(|| unsupported(format!("unbound operand at {index}")))?
            .iter()
            .map(|v| -v)
            .collect(),
        AirExpr::Unary {
            op: crate::nodes::AirUnOp::Tanh,
            operand,
        } => values
            .get(operand)
            .ok_or_else(|| unsupported(format!("unbound operand at {index}")))?
            .iter()
            .map(|v| v.tanh())
            .collect(),
        AirExpr::Binary { op, lhs, rhs } => {
            let lv = values
                .get(lhs)
                .ok_or_else(|| unsupported(format!("binary lhs {lhs:?} unbound at {index}")))?;
            let rv = values
                .get(rhs)
                .ok_or_else(|| unsupported(format!("binary rhs {rhs:?} unbound at {index}")))?;
            if lv.len() != n || rv.len() != n {
                return Err(unsupported(format!(
                    "binary operands have lengths {} and {}, expected {n} at {index}",
                    lv.len(),
                    rv.len()
                )));
            }
            match op {
                AirBinOp::Div => (0..n).map(|i| lv[i] / rv[i]).collect(),
                AirBinOp::Add => (0..n).map(|i| lv[i] + rv[i]).collect(),
                AirBinOp::Sub => (0..n).map(|i| lv[i] - rv[i]).collect(),
                AirBinOp::Mul => (0..n).map(|i| lv[i] * rv[i]).collect(),
                other => {
                    return Err(not_yet(format!("binary op {other:?} at binding {index}")));
                }
            }
        }
        AirExpr::RoutedContraction { .. } => {
            return Err(not_yet(format!("routed contraction at binding {index}")));
        }
        AirExpr::ScaledContraction { .. } => {
            return Err(not_yet(format!("scaled contraction at binding {index}")));
        }
        AirExpr::TensorOp { op, args } => eval_tensor_op(op, args, values, n, index)?,
        AirExpr::Tuple(elements) => {
            let mut flat = Vec::with_capacity(elements.len() * n);
            for element in elements {
                let v = values.get(element).ok_or_else(|| {
                    unsupported(format!("tuple element {element:?} unbound at {index}"))
                })?;
                flat.extend_from_slice(v);
            }
            flat
        }
        AirExpr::Field { object, field } => {
            let obj = values.get(object).ok_or_else(|| {
                unsupported(format!("field object {object:?} unbound at {index}"))
            })?;
            // The numeric oracle evaluates companion AIR, whose tuple
            // field accesses carry positions; a text field key has no
            // numeric meaning here.
            let AirFieldKey::Position(position) = field else {
                return Err(not_yet(format!(
                    "text field key {field:?} unsupported at {index}"
                )));
            };
            slot_range(*position as usize, n)
                .and_then(|range| obj.get(range))
                .ok_or_else(|| {
                    unsupported(format!(
                        "field position {position} outside object of {} values at {index}",
                        obj.len()
                    ))
                })?
                .to_vec()
        }
        other => return Err(not_yet(format!("expr {other:?} at binding {index}"))),
    };
    Ok(result)
}

/// Evaluate one tensor-op binding into its flat f32 vector.
///
/// # Errors
///
/// Returns [`IndependentReferenceError`] for a tensor op the reference does
/// not interpret (fail-closed, mirroring the gate).
fn eval_tensor_op(
    op: &AirTensorOp,
    args: &[AirValueId],
    values: &std::collections::HashMap<AirValueId, Vec<f32>>,
    n: usize,
    index: usize,
) -> Result<Vec<f32>, IndependentReferenceError> {
    let a = args
        .first()
        .and_then(|arg| values.get(arg))
        .ok_or_else(|| unsupported(format!("tensor arg {args:?} missing or unbound at {index}")))?;
    if a.len() != n {
        return Err(unsupported(format!(
            "tensor arg {args:?} has {} values, expected {n} at {index}",
            a.len()
        )));
    }
    let rhs = || {
        args.get(1).and_then(|arg| values.get(arg)).ok_or_else(|| {
            unsupported(format!("tensor rhs {args:?} missing or unbound at {index}"))
        })
    };
    let result = match op {
        AirTensorOp::Add => {
            let b = rhs()?;
            if b.len() != n {
                return Err(unsupported(format!(
                    "tensor rhs {args:?} has {} values, expected {n} at {index}",
                    b.len()
                )));
            }
            (0..n).map(|i| a[i] + b[i]).collect()
        }
        AirTensorOp::Sub => {
            let b = rhs()?;
            if b.len() != n {
                return Err(unsupported(format!(
                    "tensor rhs {args:?} has {} values, expected {n} at {index}",
                    b.len()
                )));
            }
            (0..n).map(|i| a[i] - b[i]).collect()
        }
        AirTensorOp::Mul => {
            let b = rhs()?;
            if b.len() != n {
                return Err(unsupported(format!(
                    "tensor rhs {args:?} has {} values, expected {n} at {index}",
                    b.len()
                )));
            }
            (0..n).map(|i| a[i] * b[i]).collect()
        }
        AirTensorOp::Div => {
            let b = rhs()?;
            if b.len() != n {
                return Err(unsupported(format!(
                    "tensor rhs {args:?} has {} values, expected {n} at {index}",
                    b.len()
                )));
            }
            (0..n).map(|i| a[i] / b[i]).collect()
        }
        AirTensorOp::Neg => (0..n).map(|i| -a[i]).collect(),
        AirTensorOp::Abs => (0..n).map(|i| a[i].abs()).collect(),
        AirTensorOp::Round => (0..n)
            .map(|i| {
                let floor = a[i].floor();
                match (a[i] - floor).partial_cmp(&0.5) {
                    Some(std::cmp::Ordering::Less) => floor,
                    Some(std::cmp::Ordering::Greater) => floor + 1.0,
                    _ if (floor / 2.0).trunc() == floor / 2.0 => floor,
                    _ => floor + 1.0,
                }
            })
            .collect(),
        AirTensorOp::Detach => a.to_vec(),
        AirTensorOp::Mean => {
            let sum: f32 = a.iter().sum();
            vec![sum / n as f32; n]
        }
        AirTensorOp::Sum => {
            let sum: f32 = a.iter().sum();
            vec![sum; n]
        }
        AirTensorOp::Fill => {
            // Fill(shape_ref, fill_value): broadcast the scalar
            // fill value to the shape. args[0] is the shape
            // reference, args[1] is the scalar.
            let fill_val = if args.len() >= 2 {
                values
                    .get(&args[1])
                    .and_then(|v| v.first())
                    .copied()
                    .ok_or_else(|| {
                        unsupported(format!("fill value {args:?} missing or empty at {index}"))
                    })?
            } else {
                a.first().copied().ok_or_else(|| {
                    unsupported(format!("fill source {args:?} is empty at {index}"))
                })?
            };
            vec![fill_val; n]
        }
        AirTensorOp::Relu => (0..n).map(|i| a[i].max(0.0)).collect(),
        AirTensorOp::Exp => (0..n).map(|i| a[i].exp()).collect(),
        AirTensorOp::Sqrt => (0..n).map(|i| a[i].sqrt()).collect(),
        AirTensorOp::Tanh => (0..n).map(|i| a[i].tanh()).collect(),
        other => {
            return Err(not_yet(format!("tensor op {other:?} at binding {index}")));
        }
    };
    Ok(result)
}

#[cfg(test)]
#[path = "independent_reference_test.rs"]
mod tests;

#[path = "independent_reference_forward.rs"]
pub mod forward;
