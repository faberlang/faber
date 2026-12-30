//! Recipe classification and builders for lowering collection kernels to KIR.
//!
//! [`recipe_of`] selects a family or a named refusal independently of session
//! pass order. Selection does not admit a kernel body: each family validates
//! its own operands and form. [`lower_plan`] lowers gather from a plan alone;
//! other families use emission-carrying session readers.

use crate::CollectionKernelPlan;
use crate::KernelEmission;
use crate::LowerError;
use crate::crux_rows::{CruxRowsSpec, build as build_crux_rows};
use crate::gather::{GatherParam, GatherSpec};
use radix_kir::{KernelTier, Program, Target};

/// The recipe family a kernel unit selects: one variant per spec this crate
/// builds a program from. The contract a vendor-routine provider attaches to:
/// a provider names the variants whose programs it replaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recipe {
    /// Row statistics ([`RowStatSpec`](crate::row_stats::RowStatSpec)): softmax,
    /// causal softmax, RMS norm, layer norm.
    RowStats,
    /// Rotary position embedding ([`RopeSpec`](crate::rope::RopeSpec)).
    Rope,
    /// Table-row gather ([`GatherSpec`](crate::gather::GatherSpec)).
    Gather,
    /// Table-row scatter-add ([`ScatterAddSpec`](crate::scatter_add::ScatterAddSpec)):
    /// independent ID-bounds validation followed by ordered accumulation.
    ScatterAdd,
    /// Indexed gather and deterministic scatter at a static axis.
    Indexed,
    /// Isolated cross-entropy ([`CruxRowsSpec`](crate::crux_rows::CruxRowsSpec)).
    CruxRows,
    /// Fused integer-target cross-entropy, without a dense target.
    IntegerCrossEntropy,
    /// Fused logits-only cotangent of integer-target cross-entropy.
    IntegerCrossEntropyVjp,
    /// Strided log-sum-exp primal.
    LogSumExp,
    /// Strided log-sum-exp VJP.
    LogSumExpVjp,
    /// Per-slice tensor top-k selection producing values and `u32` indices.
    Topk,
    /// Direct and shared-input GEMV ([`GemvSpec`](crate::gemv::GemvSpec)).
    Gemv,
    /// Matrix products ([`ProductSpec`](crate::product::ProductSpec)): the
    /// tiled, one-row, rank-one outer-update and batched forms, including
    /// GEMV-class bodies chosen at launch for runtime-shaped products.
    Product,
    /// Quantized products ([`QuantizedSpec`](crate::quantized::QuantizedSpec)).
    Quantized,
    /// Scans ([`ScanSpec`](crate::scan::ScanSpec)).
    Scan,
    /// Attention ([`AttentionSpec`](crate::attention::AttentionSpec)).
    Attention,
    /// Whole-grid reductions ([`GridReduceSpec`](crate::grid_reduce::GridReduceSpec)).
    Grid,
    /// User lane and tensor-expression kernels, lowered by [`crate::lane`].
    Lane,
}

/// The one recipe `unit` selects, or the one refusal.
///
/// The classification is a pure function of the unit's plan: the same unit
/// classifies the same way whatever order a session visits the families in,
/// so a refusal's reason never depends on pass order. A plan the crate has
/// no recipe for is refused by name ([`LowerError::NotYet`],
/// [`recipe_name`]). Selection does not admit the emitted body: the selected
/// family still checks its form, operands, and target.
pub fn recipe_of(unit: &crate::KernelUnit) -> Result<Recipe, LowerError> {
    recipe_of_plan(&unit.plan)
}

/// The one recipe a plan selects, or the one refusal: [`recipe_of`] on the
/// plan alone.
pub fn recipe_of_plan(plan: &CollectionKernelPlan) -> Result<Recipe, LowerError> {
    Ok(match plan {
        CollectionKernelPlan::RowSoftmax(_)
        | CollectionKernelPlan::CausalMaskedSoftmax(_)
        | CollectionKernelPlan::RmsNormalization(_)
        | CollectionKernelPlan::LayerNormalization(_) => Recipe::RowStats,
        CollectionKernelPlan::Rope(_) => Recipe::Rope,
        CollectionKernelPlan::Gather(_) => Recipe::Gather,
        CollectionKernelPlan::ScatterAdd(_) => Recipe::ScatterAdd,
        CollectionKernelPlan::Indexed(_) => Recipe::Indexed,
        CollectionKernelPlan::CruxEntropia(_) => Recipe::CruxRows,
        CollectionKernelPlan::IntegerCrossEntropy(plan) if plan.vjp => {
            Recipe::IntegerCrossEntropyVjp
        }
        CollectionKernelPlan::IntegerCrossEntropy(_) => Recipe::IntegerCrossEntropy,
        CollectionKernelPlan::LogSumExp(plan) if plan.vjp => Recipe::LogSumExpVjp,
        CollectionKernelPlan::LogSumExp(_) => Recipe::LogSumExp,
        CollectionKernelPlan::Topk(_) => Recipe::Topk,
        CollectionKernelPlan::SharedInputGemv(_) => Recipe::Gemv,
        CollectionKernelPlan::TiledMatMul(mm) if crate::gemv_recipe::admit_plan(mm).is_ok() => {
            Recipe::Gemv
        }
        CollectionKernelPlan::TiledMatMul(_) => Recipe::Product,
        CollectionKernelPlan::QuantizedMatMul(_) => Recipe::Quantized,
        CollectionKernelPlan::Scan { .. } => Recipe::Scan,
        CollectionKernelPlan::BatchedAttention(_) => Recipe::Attention,
        CollectionKernelPlan::GridReduce { .. } | CollectionKernelPlan::DistributedSum(_) => {
            Recipe::Grid
        }
        CollectionKernelPlan::LaneGrid { .. }
        | CollectionKernelPlan::SingleLane
        | CollectionKernelPlan::Elementwise
        | CollectionKernelPlan::Transpose(_)
        | CollectionKernelPlan::Permute(_)
        | CollectionKernelPlan::TreeReduction(_)
        | CollectionKernelPlan::AxisReduction(_) => Recipe::Lane,
        CollectionKernelPlan::GroupedMatMul(_)
        | CollectionKernelPlan::SsmConv1d(_)
        | CollectionKernelPlan::SsmScan(_) => {
            return Err(LowerError::NotYet {
                recipe: recipe_name(plan),
            });
        }
    })
}

/// The name of the recipe a plan selects, as [`LowerError::NotYet`] reports it.
pub fn recipe_name(plan: &CollectionKernelPlan) -> &'static str {
    match plan {
        CollectionKernelPlan::Elementwise => "elementwise",
        CollectionKernelPlan::TiledMatMul(_) => "tiled matmul",
        CollectionKernelPlan::SharedInputGemv(_) => "shared-input gemv",
        CollectionKernelPlan::TreeReduction(_) => "tree reduction",
        CollectionKernelPlan::Transpose(_) => "transpose",
        CollectionKernelPlan::Permute(_) => "permute",
        CollectionKernelPlan::AxisReduction(_) => "axis reduction",
        CollectionKernelPlan::RowSoftmax(_) => "row softmax",
        CollectionKernelPlan::LayerNormalization(_) => "layer normalization",
        CollectionKernelPlan::Gather(_) => "gather",
        CollectionKernelPlan::RmsNormalization(_) => "rms normalization",
        CollectionKernelPlan::Rope(_) => "rope",
        CollectionKernelPlan::CausalMaskedSoftmax(_) => "causal masked softmax",
        CollectionKernelPlan::CruxEntropia(_) => "crux entropia",
        CollectionKernelPlan::IntegerCrossEntropy(plan) if plan.vjp => "integer cross-entropy VJP",
        CollectionKernelPlan::IntegerCrossEntropy(_) => "integer cross-entropy",
        CollectionKernelPlan::LogSumExp(plan) if plan.vjp => "logsumexp VJP",
        CollectionKernelPlan::LogSumExp(_) => "logsumexp",
        CollectionKernelPlan::Topk(_) => "tensor topk",
        CollectionKernelPlan::QuantizedMatMul(_) => "quantized matmul",
        CollectionKernelPlan::GroupedMatMul(_) => "grouped matmul",
        CollectionKernelPlan::ScatterAdd(_) => "scatter add",
        CollectionKernelPlan::Indexed(_) => "indexed gather or scatter",
        CollectionKernelPlan::BatchedAttention(_) => "batched attention",
        CollectionKernelPlan::SsmConv1d(_) => "ssm conv1d",
        CollectionKernelPlan::SsmScan(_) => "ssm scan",
        CollectionKernelPlan::DistributedSum(_) => "distributed sum",
        CollectionKernelPlan::LaneGrid { .. } => "lane grid",
        CollectionKernelPlan::SingleLane => "single lane",
        CollectionKernelPlan::GridReduce { .. } => "grid reduce",
        CollectionKernelPlan::Scan { .. } => "scan",
    }
}

/// Lower `plan` to a KIR program for `target` at `tier`: the entry. It asks
/// the classifier ([`recipe_of_plan`]) which [`Recipe`] the plan selects and
/// lowers the recipes this plan-only entry can. Classifier refusals are passed
/// through unchanged; a selected recipe that requires an emission-carrying
/// session is separately refused by name ([`LowerError::NotYet`],
/// [`recipe_name`]). Neither refusal depends on pass order.
///
/// # Errors
///
/// [`LowerError::NotYet`] for plans without a plan-only recipe. The gather
/// path uses symbolic bindings `b0` (table), `b1` (ids) and `b2` (output),
/// with an `f32` table; device sessions map emitted gather operands through
/// [`gather_operands`] and isolated cross-entropy through
/// [`crux_entropia_operands`]. The cross-entropy recipe requires those actual
/// operands and is not selected by this plan-only entry.
pub fn lower_plan(
    plan: &CollectionKernelPlan,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    let recipe = recipe_of_plan(plan)?;
    if matches!(recipe, Recipe::Gather) {
        let operands = GatherOperands {
            table: 0,
            ids: 1,
            output: 2,
        };
        let elems = std::collections::BTreeMap::from([
            (0, ScalarType::F32),
            (1, ScalarType::U32),
            (2, ScalarType::F32),
        ]);
        return lower_gather_kernel(
            "gather",
            plan,
            &operands,
            &elems,
            target,
            tier,
            Determinism::Bounded,
        )?
        .into_iter()
        .next()
        .ok_or(LowerError::Shape {
            reason: "a gather builder that produced no program",
            class: crate::RefusalClass::Internal,
        });
    }
    Err(LowerError::NotYet {
        recipe: recipe_name(plan),
    })
}

// ---------------------------------------------------------------------------
// Row statistics: plan and operand bindings to a spec
// ---------------------------------------------------------------------------

use crate::kernel_plan::{ComputePrecision, PlanDim, PlanEpsilon, RowOpDims};
use crate::row_stats::{Epsilon, RowKind, RowParam, RowStatSpec, build_classes, loaded};
use radix_kir::{Determinism, ScalarType, Size};

/// The resources a row kernel binds, by MIR binding number, and its epsilon.
/// Every buffer parameter of the KIR programs is named
/// [`buffer_name`]`(binding)`, and a run-time extent is the axis of the input
/// buffer, so the dispatcher resolves every name from the call's own resources
/// and shapes. The input's rank and which axes are run-time are the plan's.
#[derive(Debug, Clone, PartialEq)]
pub struct RowOperands {
    pub input: u32,
    pub output: u32,
    /// The second input of a fused residual addition (`input + rhs`).
    pub residual_rhs: Option<u32>,
    /// The output binding receiving the fused residual sum (`input + rhs`).
    pub residual_output: Option<u32>,
    pub gamma: Option<u32>,
    pub beta: Option<u32>,
    /// The additive mask of a batched softmax.
    pub mask: Option<u32>,
    /// A normalization's epsilon, as the call states it. The plan's own
    /// epsilon is the one the program computes with; this is the call's
    /// statement of it, which the plan must agree with.
    pub epsilon: Option<RowEpsilon>,
}

/// A normalization's epsilon as its call states it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RowEpsilon {
    /// A scalar resource (count one, bound by value).
    Binding(u32),
    /// A constant, as the call states it.
    Literal(f64),
}

/// The KIR name of the resource at MIR `binding`.
pub fn buffer_name(binding: u32) -> String {
    format!("b{binding}")
}

/// The row-statistics spec of a row plan over its operands, each typed by
/// `elems` (MIR binding to element type) and computed under `determinism`.
///
/// # Errors
///
/// [`LowerError::NotYet`] for a plan that is not a row operation or a form
/// the builder does not take yet (a batched softmax without its mask, a
/// literal causal plan with a missing extent); [`LowerError::Shape`] when
/// the operands do not fit the plan.
pub fn row_spec(
    name: &str,
    plan: &CollectionKernelPlan,
    operands: &RowOperands,
    elems: &std::collections::BTreeMap<u32, ScalarType>,
    determinism: Determinism,
) -> Result<RowStatSpec, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let elem = |binding: u32| {
        elems
            .get(&binding)
            .copied()
            .ok_or(shape("a row operand whose element type is not known"))
    };
    let input = buffer_name(operands.input);
    // The input's axes: a literal axis is a literal of the plan, and a run-time
    // axis is the logical extent of the input buffer at that axis.
    let axis_size = |axis: usize, dim: PlanDim| -> Result<Size, LowerError> {
        Ok(match dim {
            PlanDim::Literal(value) => Size::lit(value),
            PlanDim::Runtime => Size::extent(
                &input,
                u8::try_from(axis).map_err(|_| shape("an axis above 255"))?,
            ),
        })
    };
    // The row count, the row width, and the run-time axes the program binds.
    let dims = |dims: &RowOpDims| -> Result<(Size, Size, Vec<u8>), LowerError> {
        Ok(match dims {
            RowOpDims::Literal { rows, width } => (Size::lit(*rows), Size::lit(*width), Vec::new()),
            RowOpDims::Runtime { shape: axes, .. } => {
                let sizes = axes
                    .axes()
                    .iter()
                    .enumerate()
                    .map(|(axis, dim)| axis_size(axis, *dim))
                    .collect::<Result<Vec<_>, _>>()?;
                let (width, leading) =
                    sizes.split_last().ok_or(shape("a row plan with no axes"))?;
                let rows = leading
                    .iter()
                    .cloned()
                    .reduce(Size::times)
                    .unwrap_or_else(|| Size::lit(1));
                let runtime = axes
                    .runtime_axes()
                    .map(|axis| u8::try_from(axis).map_err(|_| shape("an axis above 255")))
                    .collect::<Result<Vec<_>, _>>()?;
                (rows, width.clone(), runtime)
            }
        })
    };
    // The epsilon is the plan's, rounded once to the program's precision: an
    // `f64` program keeps it at `f64`, an `f32` program holds it in `f32`. The
    // call must state the same value, rounded the same way.
    let compute = loaded(elem(operands.input)?)?;
    let epsilon_of = |epsilon: PlanEpsilon| -> Result<Epsilon, LowerError> {
        let disagrees = shape("the plan's epsilon disagrees with the call's");
        match (epsilon, operands.epsilon) {
            (PlanEpsilon::Dynamic, Some(RowEpsilon::Binding(_))) => Ok(Epsilon::Dynamic),
            (PlanEpsilon::F32(_), _) if compute != ScalarType::F32 => Err(shape(
                "the plan's epsilon is in f32 over an operand that is not",
            )),
            (PlanEpsilon::F64(_), _) if compute != ScalarType::F64 => Err(shape(
                "the plan's epsilon is in f64 over an operand that is not",
            )),
            (literal, Some(RowEpsilon::Literal(call))) => {
                let precision = match literal {
                    PlanEpsilon::F64(_) => ComputePrecision::F64,
                    _ => ComputePrecision::F32,
                };
                match literal.value() {
                    Some(value) if PlanEpsilon::literal(call, precision) == literal => {
                        Ok(Epsilon::Literal(value))
                    }
                    _ => Err(disagrees),
                }
            }
            (_, None) => Err(shape("a normalization with no epsilon operand")),
            _ => Err(disagrees),
        }
    };
    let (kind, (rows, width, runtime), epsilon, scale) = match plan {
        CollectionKernelPlan::RowSoftmax(plan) => {
            let mask = match &plan.batched {
                None => None,
                Some(batch) => match (&batch.mask, operands.mask) {
                    (Some(mask), Some(_)) => Some(mask.count),
                    (None, None) => None,
                    _ => return Err(shape("the mask operand does not match the plan")),
                },
            };
            // The fused input scale rides the mask fact: the body computes
            // `scores[k] * scale + mask[k mod count]` on its load.
            let scale = plan
                .batched
                .as_ref()
                .and_then(|batch| batch.mask.as_ref())
                .and_then(|mask| mask.scale)
                .map(|bits| bits.value());
            let dims = match &plan.batched {
                Some(batch) => (Size::lit(batch.batch), Size::lit(batch.width), Vec::new()),
                None => dims(&plan.dims)?,
            };
            (RowKind::Softmax { mask }, dims, None, scale)
        }
        CollectionKernelPlan::CausalMaskedSoftmax(plan) => {
            // The causal matrix is the trailing two axes: the rows are the
            // second-to-last axis, the width the last.
            let matrix_rows = match &plan.dims {
                RowOpDims::Literal { .. } => Size::lit(plan.rows),
                RowOpDims::Runtime { shape: axes, .. } => {
                    let [.., rows, _] = axes.axes() else {
                        return Err(shape("a causal softmax over fewer than two axes"));
                    };
                    axis_size(axes.rank() - 2, *rows)?
                }
            };
            (
                RowKind::CausalSoftmax { matrix_rows },
                dims(&plan.dims)?,
                None,
                None,
            )
        }
        CollectionKernelPlan::RmsNormalization(plan) => (
            RowKind::RmsNorm,
            dims(&plan.dims)?,
            Some(epsilon_of(plan.epsilon)?),
            None,
        ),
        CollectionKernelPlan::LayerNormalization(plan) => (
            RowKind::LayerNorm {
                gamma: operands.gamma.is_some(),
                beta: operands.beta.is_some(),
            },
            dims(&plan.dims)?,
            Some(epsilon_of(plan.epsilon)?),
            None,
        ),
        other => {
            return Err(LowerError::NotYet {
                recipe: recipe_name(other),
            });
        }
    };
    let mut params = vec![RowParam::Input(input.clone(), elem(operands.input)?)];
    match (operands.residual_rhs, operands.residual_output) {
        (Some(rhs), Some(_)) => {
            if !matches!(
                plan,
                CollectionKernelPlan::RmsNormalization(_)
                    | CollectionKernelPlan::LayerNormalization(_)
            ) {
                return Err(shape("residual add is only supported for normalizations"));
            }
            params.push(RowParam::ResidualRhs(buffer_name(rhs), elem(rhs)?));
        }
        (None, None) => {}
        _ => {
            return Err(shape("residual add requires both rhs and residual output"));
        }
    }
    if let Some(mask) = operands.mask {
        params.push(RowParam::Mask(buffer_name(mask), elem(mask)?));
    }
    if let (Some(Epsilon::Dynamic), Some(RowEpsilon::Binding(binding))) =
        (epsilon, operands.epsilon)
    {
        params.push(RowParam::Epsilon(buffer_name(binding), elem(binding)?));
    }
    if let Some(gamma) = operands.gamma {
        params.push(RowParam::Gamma(buffer_name(gamma), elem(gamma)?));
    }
    if let Some(beta) = operands.beta {
        params.push(RowParam::Beta(buffer_name(beta), elem(beta)?));
    }
    params.push(RowParam::Output(
        buffer_name(operands.output),
        elem(operands.output)?,
    ));
    if let Some(res_out) = operands.residual_output {
        params.push(RowParam::ResidualOutput(
            buffer_name(res_out),
            elem(res_out)?,
        ));
    }
    for axis in runtime {
        params.push(RowParam::Extent {
            buffer: input.clone(),
            axis,
        });
    }
    Ok(RowStatSpec {
        name: name.to_owned(),
        kind,
        params,
        rows,
        width,
        epsilon,
        scale,
        determinism,
    })
}

/// Lower a row kernel to its KIR class list (narrow, then standard), its
/// operands typed by `elems`.
///
/// # Errors
///
/// As [`row_spec`] and [`crate::row_stats::build`].
pub fn lower_row_kernel(
    name: &str,
    plan: &CollectionKernelPlan,
    operands: &RowOperands,
    elems: &std::collections::BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Vec<Program>, LowerError> {
    build_classes(
        &row_spec(name, plan, operands, elems, determinism)?,
        target,
        tier,
    )
}

// ---------------------------------------------------------------------------
// Rotary position embedding: plan and operand bindings to a spec
// ---------------------------------------------------------------------------

use crate::rope::{RopeParam, RopeScalar, RopeSpec, build as build_rope};

/// The rotated width or position of a rope call, as the call states it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeOperand {
    /// A scalar resource (count one, bound by value).
    Binding(u32),
    /// A constant, as the call states it.
    Literal(u64),
}

/// The resources a rope kernel binds, by MIR binding number, and the call's
/// position and rotated width. Every buffer parameter of the KIR program is
/// named [`buffer_name`]`(binding)`; a run-time row width is the input's
/// last axis ([`RopeOperands::width_axis`]) and a run-time row count the
/// table's first axis, so the dispatcher resolves every name from the
/// call's own resources and shapes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeOperands {
    pub input: u32,
    pub output: u32,
    /// The interleaved `[rows, dim / 2, 3]` angle table.
    pub table: u32,
    pub pos: RopeOperand,
    pub dim: RopeOperand,
    /// The input's last axis, as the signature's extent resources state it
    /// (the largest axis they name; a run-time width is the last axis). A
    /// literal-width call with no extent resource carries zero.
    pub width_axis: u8,
    /// The table resource's element count as the call carries it (the
    /// run-time marker when the launch binds the shape). A literal plan's
    /// table count is checked against the plan's rows and pairs.
    pub table_count: u64,
}

/// The rotary-embedding spec of a rope plan over its operands, typed by
/// `elems` (MIR binding to element type) and computed under `determinism`.
///
/// The plan and the call must state every scalar the same way: a literal
/// against a bound operand is a disagreement, and so is a literal pair with
/// different values.
///
/// # Errors
///
/// [`LowerError::NotYet`] for a plan that is not a per-row rope operation;
/// [`LowerError::Shape`] when the operands do not fit the plan (a scalar
/// the call states differently, a rotated width that is not positive, even
/// and within the row width, a table whose count does not hold the plan's
/// rows and pairs, or an operand whose element type is not known).
pub fn rope_spec(
    name: &str,
    plan: &CollectionKernelPlan,
    operands: &RopeOperands,
    elems: &std::collections::BTreeMap<u32, ScalarType>,
    determinism: Determinism,
) -> Result<RopeSpec, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let CollectionKernelPlan::Rope(plan) = plan else {
        return Err(LowerError::NotYet {
            recipe: recipe_name(plan),
        });
    };
    if !plan.per_row {
        return Err(LowerError::NotYet {
            recipe: "a single-position rope",
        });
    }
    let elem = |binding: u32| {
        elems
            .get(&binding)
            .copied()
            .ok_or(shape("a rope operand whose element type is not known"))
    };
    let elem_ty = elem(operands.input)?;
    if elem(operands.output)? != elem_ty || elem(operands.table)? != elem_ty {
        return Err(shape("rope operands of different element types"));
    }
    let scalar = |dim: PlanDim,
                  operand: RopeOperand|
     -> Result<(RopeScalar, Option<RopeParam>), LowerError> {
        match (dim, operand) {
            (PlanDim::Literal(value), RopeOperand::Literal(literal)) if value == literal => {
                Ok((RopeScalar::Literal(value), None))
            }
            (PlanDim::Runtime, RopeOperand::Binding(binding)) => {
                let ty = elem(binding)?;
                if !matches!(
                    ty,
                    ScalarType::I32 | ScalarType::I64 | ScalarType::U32 | ScalarType::U64
                ) {
                    return Err(shape("a rope scalar operand that is not an integer"));
                }
                let param_name = buffer_name(binding);
                Ok((
                    RopeScalar::Binding(param_name.clone()),
                    Some(RopeParam::Scalar(param_name, ty)),
                ))
            }
            (PlanDim::Literal(_), RopeOperand::Literal(_)) => {
                Err(shape("the plan's literal scalar and the call's disagree"))
            }
            _ => Err(shape(
                "a plan scalar is a literal and the call's is bound, or the other way",
            )),
        }
    };
    let (pos, pos_param) = scalar(plan.pos, operands.pos)?;
    let (dim, dim_param) = scalar(plan.dim, operands.dim)?;
    let input = buffer_name(operands.input);
    let table_name = buffer_name(operands.table);
    let width = match plan.width {
        PlanDim::Literal(value) => Size::lit(value),
        // The row width is the input's last axis; the plan states it
        // run-time, the signature carries the extent.
        PlanDim::Runtime => Size::extent(&input, operands.width_axis),
    };
    if let (RopeScalar::Literal(dim), Size::Literal(width)) = (&dim, &width)
        && (*dim == 0 || dim % 2 != 0 || *dim > *width)
    {
        return Err(shape(
            "a rotated width that is not positive, even and within the row width",
        ));
    }
    let rows = match plan.rows {
        PlanDim::Literal(value) => Size::lit(value),
        // The table's first axis is the row count.
        PlanDim::Runtime => Size::extent(&table_name, 0),
    };
    // The table the call binds must hold the plan's rows and pairs: a count
    // disagreement is an extent or rank the plan does not describe. The
    // rank itself is the planner's fact (`rope_plan_facts` admits only
    // `[rows, dim / 2, 3]` tables); the lowering can check the count.
    if let (RopeScalar::Literal(dim), Size::Literal(rows)) = (&dim, &rows)
        && operands.table_count != radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT
    {
        let wanted = rows
            .checked_mul(dim / 2)
            .and_then(|product| product.checked_mul(3));
        if wanted != Some(operands.table_count) {
            return Err(shape(
                "the call's table does not hold the plan's rows and pairs",
            ));
        }
    }
    let mut params = vec![
        RopeParam::Input(input, elem_ty),
        RopeParam::Table(table_name, elem_ty),
    ];
    let mut scalar_params: Vec<RopeParam> = [pos_param, dim_param].into_iter().flatten().collect();
    scalar_params.dedup_by(|a, b| match (a, b) {
        (RopeParam::Scalar(a_name, _), RopeParam::Scalar(b_name, _)) => a_name == b_name,
        _ => false,
    });
    params.extend(scalar_params);
    params.push(RopeParam::Output(buffer_name(operands.output), elem_ty));
    let extent_param = |size: &Size| match size {
        Size::Extent { buffer, axis } => Some(RopeParam::Extent {
            buffer: buffer.clone(),
            axis: *axis,
        }),
        _ => None,
    };
    if let Some(param) = extent_param(&width) {
        params.push(param);
    }
    if let Some(param) = extent_param(&rows) {
        params.push(param);
    }
    Ok(RopeSpec {
        name: name.to_owned(),
        rotate_half: plan.rotate_half,
        rows,
        width,
        dim,
        pos,
        params,
        elem: elem_ty,
        determinism,
    })
}

/// Lower a rope kernel to its KIR program, its operands typed by `elems`.
///
/// # Errors
///
/// As [`rope_spec`] and [`crate::rope::build`].
pub fn lower_rope_kernel(
    name: &str,
    plan: &CollectionKernelPlan,
    operands: &RopeOperands,
    elems: &std::collections::BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Vec<Program>, LowerError> {
    build_rope(
        &rope_spec(name, plan, operands, elems, determinism)?,
        target,
        tier,
    )
}

/// The operand bindings of a rope kernel from the body and signature it was
/// emitted from.
///
/// The body must be exactly the rope call into a temp (constants bound to
/// temps for a literal position or rotated width are fine) and the rope
/// result moved unchanged into the output's source local or returned. The
/// call's arguments are `[x, position, dim, table]` (the vocabulary's rope
/// arity): every tensor argument is the kernel's own resource (bound
/// through its source local) and every scalar argument a nonnegative
/// integer constant or such a resource. Anything else in the body is a form
/// this lowering does not take yet, refused by name; it moves with
/// lane-kernel lowering. The call's operation must be the pairing the plan
/// states: `TensorRopeHalf` for `rotate_half`, `TensorRope` otherwise.
///
/// # Errors
///
/// [`LowerError::NotYet`] for a fused form; [`LowerError::Shape`] when the
/// body or signature does not match the plan (a run-time width with no
/// extent resource among them).
pub fn rope_operands(
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
) -> Result<RopeOperands, LowerError> {
    use radix_mir::{MirConstant, MirTerminatorKind, MirValueKind};
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let fused = || LowerError::NotYet {
        recipe: "a rope operation inside a larger kernel body",
    };
    let CollectionKernelPlan::Rope(plan) = plan else {
        return Err(LowerError::NotYet {
            recipe: recipe_name(plan),
        });
    };
    let wanted = if plan.rotate_half {
        MirCollectionOp::TensorRopeHalf
    } else {
        MirCollectionOp::TensorRope
    };
    let [block] = emission.function.blocks.as_slice() else {
        return Err(fused());
    };
    use crate::product_recipe::{Slot, slot_of_operand, slot_of_place};
    // The body, taken apart: constants bound to slots, the rope call, and
    // where the rope result goes. The same shape the row kernels read.
    let mut constants: std::collections::BTreeMap<Slot, &MirConstant> =
        std::collections::BTreeMap::new();
    let mut rope: Option<(Slot, &[MirOperand])> = None;
    let mut moves: Vec<(&MirPlace, &MirOperand)> = Vec::new();
    for statement in &block.statements {
        match &statement.kind {
            MirStatementKind::Assign { place, value } => match &value.kind {
                MirValueKind::Operand(MirOperand::Constant(constant)) => {
                    constants.insert(slot_of_place(place).ok_or_else(fused)?, constant);
                }
                MirValueKind::Operand(operand) => moves.push((place, operand)),
                _ => return Err(fused()),
            },
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call,
            } => {
                let MirIntrinsic::Collection(op) = call.intrinsic else {
                    return Err(fused());
                };
                if op != wanted || rope.is_some() {
                    return Err(fused());
                }
                rope = Some((
                    slot_of_place(destination).ok_or_else(fused)?,
                    call.args.as_slice(),
                ));
            }
            // The returned tuple's assembly is the ABI's output boundary: the kernel's
            // outputs are its resources, and the host reads the tuple from them.
            MirStatementKind::Construct {
                aggregate:
                    radix_mir::MirAggregate {
                        kind: radix_mir::MirAggregateKind::Tuple,
                        ..
                    },
                ..
            } => {}
            _ => return Err(fused()),
        }
    }
    let (result, args) = rope.ok_or(shape("the kernel body holds no rope operation"))?;
    // The argument order is the vocabulary's: [x, position, dim, table].
    let [x, pos, dim, table] = args else {
        return Err(shape("a rope call with another arity"));
    };
    // The result reaches the output unchanged: moved into the output's
    // source local, returned, or written straight into it.
    let reads_result = |operand: &MirOperand| slot_of_operand(operand) == Some(result);
    let output_local = emission.signature.output.source_local;
    let returned = matches!(
        &block.terminator.kind,
        MirTerminatorKind::Return(Some(operand)) if reads_result(operand)
    );
    if !matches!(&block.terminator.kind, MirTerminatorKind::Return(_)) {
        return Err(fused());
    }
    let mut stored = matches!(result, Slot::Local(local) if Some(local) == output_local);
    for (place, operand) in &moves {
        let into_output = matches!(
            place,
            MirPlace { base: MirPlaceBase::Local(local), projections }
                if projections.is_empty() && Some(*local) == output_local
        );
        if !(into_output && reads_result(operand)) {
            return Err(fused());
        }
        stored = true;
    }
    if !(stored || returned) {
        return Err(LowerError::NotYet {
            recipe: "a rope operation whose result does not reach the kernel output unchanged",
        });
    }
    let signature = &emission.signature;
    let resources: Vec<&MirKernelResource> = std::iter::once(&signature.input)
        .chain(&signature.extra_inputs)
        .collect();
    let resource_of = |operand: &MirOperand| -> Result<&MirKernelResource, LowerError> {
        let local = operand_local(operand).ok_or_else(fused)?;
        resources
            .iter()
            .copied()
            .find(|r| {
                r.kind == MirKernelResourceKind::StorageBuffer && r.source_local == Some(local)
            })
            .ok_or_else(fused)
    };
    let input = resource_of(x)?.binding;
    let table_resource = resource_of(table)?;
    let table = table_resource.binding;
    // The position and rotated width: a nonnegative integer constant, or a
    // scalar resource the launch binds by value.
    let scalar_operand = |operand: &MirOperand| -> Result<RopeOperand, LowerError> {
        let constant = match operand {
            MirOperand::Constant(constant) => Some(constant),
            other => slot_of_operand(other).and_then(|slot| constants.get(&slot).copied()),
        };
        match constant {
            Some(MirConstant::Int(value)) if *value >= 0 => u64::try_from(*value)
                .map(RopeOperand::Literal)
                .map_err(|_| shape("a rope scalar constant above 2^64 - 1")),
            Some(MirConstant::UInt(value)) => Ok(RopeOperand::Literal(*value)),
            Some(_) => Err(shape(
                "a rope scalar constant that is not a nonnegative integer",
            )),
            None => Ok(RopeOperand::Binding(resource_of(operand)?.binding)),
        }
    };
    let pos = scalar_operand(pos)?;
    let dim = scalar_operand(dim)?;
    // The input's last axis, as the signature's extent resources state it:
    // a run-time width is the last axis, so it names the largest extent.
    let mut width_axis: Option<u32> = None;
    for resource in &signature.extra_inputs {
        if let MirKernelResourceKind::TensorAxisExtent {
            tensor_binding,
            axis,
        } = resource.kind
            && tensor_binding == input
        {
            match width_axis {
                Some(seen) if axis <= seen => {}
                _ => width_axis = Some(axis),
            }
        }
    }
    if plan.width.literal().is_none() && width_axis.is_none() {
        return Err(shape(
            "a run-time row width with no extent resource in the signature",
        ));
    }
    let width_axis =
        u8::try_from(width_axis.unwrap_or(0)).map_err(|_| shape("an axis above 255"))?;
    Ok(RopeOperands {
        input,
        output: signature.output.binding,
        table,
        pos,
        dim,
        width_axis,
        table_count: table_resource.element_count,
    })
}

// ---------------------------------------------------------------------------
// Row statistics: a kernel's emitted body to its operand bindings
// ---------------------------------------------------------------------------

use radix_mir::{
    MirCollectionOp, MirConstant, MirIntrinsic, MirKernelResource, MirKernelResourceKind,
    MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirStatementKind,
};

// ---------------------------------------------------------------------------
// Table-row gather: plan and operand bindings to a spec
// ---------------------------------------------------------------------------

use crate::gather::build as build_gather;

/// The resources a gather kernel binds, by MIR binding number. Every buffer
/// parameter of the KIR program is named [`buffer_name`]`(binding)`; a
/// run-time table row extent or row width is the table's axis, and a run-time
/// id count the ids' first axis, so the dispatcher resolves every name from
/// the call's own resources and shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatherOperands {
    pub table: u32,
    pub ids: u32,
    pub output: u32,
}

/// The gather spec of a gather plan over its operands, typed by `elems` (MIR
/// binding to element type) and computed under `determinism`.
///
/// The table and the output keep one element type, `f32` or `bf16`, copied
/// from one to the other bit for bit; the ids are `u32`.
///
/// # Errors
///
/// [`LowerError::NotYet`] for a plan that is not a gather, or a table or
/// output whose element type is not `f32` or `bf16`; [`LowerError::Shape`]
/// when an operand's element type is not known, the ids are not `u32`, or the
/// table and output element types differ.
pub fn gather_spec(
    name: &str,
    plan: &CollectionKernelPlan,
    operands: &GatherOperands,
    elems: &std::collections::BTreeMap<u32, ScalarType>,
    determinism: Determinism,
) -> Result<GatherSpec, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let CollectionKernelPlan::Gather(plan) = plan else {
        return Err(LowerError::NotYet {
            recipe: recipe_name(plan),
        });
    };
    let elem = |binding: u32| {
        elems
            .get(&binding)
            .copied()
            .ok_or(shape("a gather operand whose element type is not known"))
    };
    let table_ty = elem(operands.table)?;
    let output_ty = elem(operands.output)?;
    let supported = |ty| matches!(ty, ScalarType::F32 | ScalarType::Bf16);
    if !supported(table_ty) {
        return Err(LowerError::NotYet {
            recipe: "a gather of a table whose element type is not f32 or bf16",
        });
    }
    if !supported(output_ty) {
        return Err(LowerError::NotYet {
            recipe: "a gather into an output whose element type is not f32 or bf16",
        });
    }
    if table_ty != output_ty {
        return Err(shape(
            "a gather table and output of different element types",
        ));
    }
    let ids_type = elem(operands.ids)?;
    if !matches!(ids_type, ScalarType::U32 | ScalarType::I32) {
        return Err(shape("a gather whose ids are not i32 or u32"));
    }
    let table_name = buffer_name(operands.table);
    let ids_name = buffer_name(operands.ids);
    let size = |dim: PlanDim, buffer: &str, axis: u8| match dim {
        PlanDim::Literal(value) => Size::lit(value),
        PlanDim::Runtime => Size::extent(buffer, axis),
    };
    let table_rows = size(plan.table_rows, &table_name, 0);
    let table_cols = size(plan.table_cols, &table_name, 1);
    let id_count = size(plan.id_count, &ids_name, 0);
    let mut params = vec![
        GatherParam::Table(table_name, table_ty),
        match ids_type {
            ScalarType::U32 => GatherParam::Ids(ids_name),
            ScalarType::I32 => GatherParam::SignedIds(ids_name),
            _ => return Err(shape("a gather whose ids are not i32 or u32")),
        },
        GatherParam::Output(buffer_name(operands.output), output_ty),
    ];
    let mut extents: Vec<(String, u8)> = Vec::new();
    for size in [&table_rows, &table_cols, &id_count] {
        if let Size::Extent { buffer, axis } = size
            && !extents
                .iter()
                .any(|(seen, seen_axis)| seen == buffer && seen_axis == axis)
        {
            extents.push((buffer.clone(), *axis));
        }
    }
    params.extend(
        extents
            .into_iter()
            .map(|(buffer, axis)| GatherParam::Extent { buffer, axis }),
    );
    Ok(GatherSpec {
        name: name.to_owned(),
        outer: Size::lit(plan.outer),
        table_rows,
        table_cols,
        id_count,
        params,
        elem: table_ty,
        determinism,
    })
}

/// Lower a gather kernel to its KIR program, its operands typed by `elems`.
///
/// # Errors
///
/// As [`gather_spec`] and [`crate::gather::build`].
pub fn lower_gather_kernel(
    name: &str,
    plan: &CollectionKernelPlan,
    operands: &GatherOperands,
    elems: &std::collections::BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Vec<Program>, LowerError> {
    build_gather(
        &gather_spec(name, plan, operands, elems, determinism)?,
        target,
        tier,
    )
}

/// The operand bindings of a gather kernel from the body and signature it was
/// emitted from.
///
/// The body must be exactly one `TensorGather` collection call `[table, ids]`
/// whose result reaches the output unchanged (written straight into the
/// output's source local, moved into it, or returned). The call's two tensor
/// arguments are the kernel's own storage resources (bound through their
/// source locals). Anything else in the body is a form this lowering does not
/// take yet, refused by name; it moves with lane-kernel lowering.
///
/// # Errors
///
/// [`LowerError::NotYet`] for a fused form; [`LowerError::Shape`] when the
/// body does not hold a gather call of the vocabulary's arity or its result
/// does not reach the output.
pub fn gather_operands(
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
) -> Result<GatherOperands, LowerError> {
    use radix_mir::{MirTerminatorKind, MirValueKind};
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let fused = || LowerError::NotYet {
        recipe: "a gather inside a larger kernel body",
    };
    let CollectionKernelPlan::Gather(gather_plan) = plan else {
        return Err(LowerError::NotYet {
            recipe: recipe_name(plan),
        });
    };
    let [block] = emission.function.blocks.as_slice() else {
        return Err(fused());
    };
    use crate::product_recipe::{Slot, slot_of_operand, slot_of_place};
    // The body, taken apart: the gather call, and where its result goes.
    let mut gather: Option<(Slot, MirCollectionOp, &[MirOperand])> = None;
    let mut moves: Vec<(&MirPlace, &MirOperand)> = Vec::new();
    for statement in &block.statements {
        match &statement.kind {
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call,
            } => {
                let MirIntrinsic::Collection(
                    op @ (MirCollectionOp::TensorGather | MirCollectionOp::TensorIndexedGather),
                ) = call.intrinsic
                else {
                    return Err(fused());
                };
                if gather.is_some() {
                    return Err(fused());
                }
                gather = Some((
                    slot_of_place(destination).ok_or_else(fused)?,
                    op,
                    call.args.as_slice(),
                ));
            }
            MirStatementKind::Assign { place, value } => match &value.kind {
                MirValueKind::Operand(operand) if gather.is_some() => moves.push((place, operand)),
                _ => return Err(fused()),
            },
            // The returned tuple's assembly is the ABI's output boundary.
            MirStatementKind::Construct {
                aggregate:
                    radix_mir::MirAggregate {
                        kind: radix_mir::MirAggregateKind::Tuple,
                        ..
                    },
                ..
            } => {}
            _ => return Err(fused()),
        }
    }
    let (result, op, args) = gather.ok_or(shape("the kernel body holds no gather operation"))?;
    let (table, ids) = match (op, args) {
        (MirCollectionOp::TensorGather, [table, ids]) if gather_plan.axis == 0 => (table, ids),
        (
            MirCollectionOp::TensorIndexedGather,
            [
                table,
                ids,
                MirOperand::Constant(radix_mir::MirConstant::Int(axis)),
            ],
        ) if *axis == i64::from(gather_plan.axis) => (table, ids),
        _ => return Err(shape("a gather call with unsupported axis or arity")),
    };
    // The result reaches the output unchanged.
    let reads_result = |operand: &MirOperand| slot_of_operand(operand) == Some(result);
    let output_local = emission.signature.output.source_local;
    let returned = matches!(
        &block.terminator.kind,
        MirTerminatorKind::Return(Some(operand)) if reads_result(operand)
    );
    if !matches!(&block.terminator.kind, MirTerminatorKind::Return(_)) {
        return Err(fused());
    }
    let mut stored = matches!(result, Slot::Local(local) if Some(local) == output_local);
    for (place, operand) in &moves {
        let into_output = matches!(
            place,
            MirPlace { base: MirPlaceBase::Local(local), projections }
                if projections.is_empty() && Some(*local) == output_local
        );
        if !(into_output && reads_result(operand)) {
            return Err(fused());
        }
        stored = true;
    }
    if !(stored || returned) {
        return Err(LowerError::NotYet {
            recipe: "a gather whose result does not reach the kernel output unchanged",
        });
    }
    let signature = &emission.signature;
    if signature.output.kind != MirKernelResourceKind::StorageBuffer
        || signature.output.role != radix_mir::MirKernelResourceRole::Output
        || signature.output.access != radix_mir::MirKernelResourceAccess::Write
    {
        return Err(fused());
    }
    let resources: Vec<&MirKernelResource> = std::iter::once(&signature.input)
        .chain(&signature.extra_inputs)
        .collect();
    let resource_of = |operand: &MirOperand| -> Result<u32, LowerError> {
        let local = operand_local(operand).ok_or_else(fused)?;
        resources
            .iter()
            .copied()
            .find(|r| {
                r.kind == MirKernelResourceKind::StorageBuffer && r.source_local == Some(local)
            })
            .map(|r| r.binding)
            .ok_or_else(fused)
    };
    let operands = GatherOperands {
        table: resource_of(table)?,
        ids: resource_of(ids)?,
        output: signature.output.binding,
    };
    let has_extent = |tensor_binding, axis| {
        signature.extra_inputs.iter().any(|resource| {
            resource.kind
                == MirKernelResourceKind::TensorAxisExtent {
                    tensor_binding,
                    axis,
                }
        })
    };
    if (gather_plan.table_rows == PlanDim::Runtime && !has_extent(operands.table, 0))
        || (gather_plan.table_cols == PlanDim::Runtime && !has_extent(operands.table, 1))
        || (gather_plan.id_count == PlanDim::Runtime && !has_extent(operands.ids, 0))
    {
        return Err(shape("a run-time gather extent has no signature resource"));
    }
    Ok(operands)
}

// ---------------------------------------------------------------------------
// Table-row scatter-add: plan and operand bindings to a spec
// ---------------------------------------------------------------------------

use crate::kernel_plan::ScatterAddPlan;
use crate::scatter_add::{ScatterAddParam, ScatterAddSpec, build as build_scatter_add};

/// The resources a scatter-add kernel binds, by MIR binding number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScatterAddOperands {
    pub ids: u32,
    pub updates: u32,
    pub output: u32,
}

fn scatter_scalar_matches_layout(scalar: ScalarType, layout: radix_mir::MirScalarLayout) -> bool {
    matches!(
        (scalar, layout),
        (ScalarType::U32, radix_mir::MirScalarLayout::U32)
            | (ScalarType::I32, radix_mir::MirScalarLayout::I32)
            | (ScalarType::F16, radix_mir::MirScalarLayout::F16)
            | (ScalarType::Bf16, radix_mir::MirScalarLayout::Bf16)
            | (ScalarType::F32, radix_mir::MirScalarLayout::F32)
            | (ScalarType::F64, radix_mir::MirScalarLayout::F64)
    )
}

/// Build the [`ScatterAddSpec`] of a validated [`ScatterAddPlan`] over its
/// operands, typed by `elems`.
///
/// # Errors
///
/// Returns [`LowerError::Shape`] when the plan fails validation, any operand
/// element type is missing or disagrees with the plan's carrier layouts, or
/// updates and output have different element types.
pub fn scatter_add_spec(
    name: &str,
    plan: &ScatterAddPlan,
    operands: &ScatterAddOperands,
    elems: &std::collections::BTreeMap<u32, ScalarType>,
    determinism: Determinism,
) -> Result<ScatterAddSpec, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    if !crate::kernel_plan::validate_scatter_add_plan(plan) {
        return Err(shape("scatter-add plan violates shape or layout laws"));
    }
    let elem = |binding: u32| {
        elems.get(&binding).copied().ok_or(shape(
            "a scatter-add operand whose element type is not known",
        ))
    };
    let ids_ty = elem(operands.ids)?;
    let updates_ty = elem(operands.updates)?;
    let output_ty = elem(operands.output)?;
    if !scatter_scalar_matches_layout(ids_ty, plan.ids_layout) {
        return Err(shape(
            "scatter-add ids element type disagrees with plan layout",
        ));
    }
    if !scatter_scalar_matches_layout(updates_ty, plan.element_layout)
        || !scatter_scalar_matches_layout(output_ty, plan.element_layout)
    {
        return Err(shape(
            "scatter-add updates or output element type disagrees with plan layout",
        ));
    }
    if updates_ty != output_ty {
        return Err(shape(
            "a scatter-add updates and output of different element types",
        ));
    }
    let ids_name = buffer_name(operands.ids);
    let updates_name = buffer_name(operands.updates);
    let output_name = buffer_name(operands.output);
    let size = |dim: PlanDim, buffer: &str, axis: u8| match dim {
        PlanDim::Literal(value) => Size::lit(value),
        PlanDim::Runtime => Size::extent(buffer, axis),
    };
    let result_rows = size(plan.result_rows, &output_name, 0);
    let result_cols = size(plan.result_cols, &output_name, 1);
    let id_count = size(plan.id_count, &ids_name, 0);

    let mut params = vec![
        match ids_ty {
            ScalarType::U32 => ScatterAddParam::Ids(ids_name),
            ScalarType::I32 => ScatterAddParam::SignedIds(ids_name),
            _ => return Err(shape("a scatter-add whose ids are not i32 or u32")),
        },
        ScatterAddParam::Updates(updates_name, updates_ty),
        ScatterAddParam::Output(output_name, output_ty),
    ];
    let mut extents: Vec<(String, u8)> = Vec::new();
    for size in [&result_rows, &result_cols, &id_count] {
        if let Size::Extent { buffer, axis } = size
            && !extents
                .iter()
                .any(|(seen, seen_axis)| seen == buffer && seen_axis == axis)
        {
            extents.push((buffer.clone(), *axis));
        }
    }
    params.extend(
        extents
            .into_iter()
            .map(|(buffer, axis)| ScatterAddParam::Extent { buffer, axis }),
    );
    Ok(ScatterAddSpec {
        name: name.to_owned(),
        result_rows,
        result_cols,
        id_count,
        params,
        elem: updates_ty,
        determinism,
    })
}

/// Lower a scatter-add kernel to its two-stage KIR program, its operands typed
/// by `elems`.
///
/// # Errors
///
/// As [`scatter_add_spec`] and [`crate::scatter_add::build`].
pub fn lower_scatter_add_kernel(
    name: &str,
    plan: &ScatterAddPlan,
    operands: &ScatterAddOperands,
    elems: &std::collections::BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Vec<Program>, LowerError> {
    build_scatter_add(
        &scatter_add_spec(name, plan, operands, elems, determinism)?,
        target,
        tier,
    )
}

/// Extract the operand bindings of an isolated `TensorScatterAdd` kernel from
/// its body and signature.
///
/// The body must be a single `TensorScatterAdd` call `[ids, updates]` whose
/// result reaches the kernel output unchanged. Any fused statements or missing
/// run-time extent resources are refused explicitly.
///
/// # Errors
///
/// Returns [`LowerError::NotYet`] for fused bodies or non-isolated outputs, and
/// [`LowerError::Shape`] when the call is absent, has the wrong arity, or lacks
/// a required run-time extent resource.
pub fn scatter_add_operands(
    emission: &KernelEmission,
    plan: &ScatterAddPlan,
) -> Result<ScatterAddOperands, LowerError> {
    use radix_mir::{MirTerminatorKind, MirValueKind};
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let fused = || LowerError::NotYet {
        recipe: "a scatter-add inside a larger kernel body",
    };
    let [block] = emission.function.blocks.as_slice() else {
        return Err(fused());
    };
    use crate::product_recipe::{Slot, slot_of_operand, slot_of_place};
    let mut scatter: Option<(Slot, &[MirOperand])> = None;
    let mut moves: Vec<(&MirPlace, &MirOperand)> = Vec::new();
    for statement in &block.statements {
        match &statement.kind {
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call,
            } => {
                let MirIntrinsic::Collection(MirCollectionOp::TensorScatterAdd) = call.intrinsic
                else {
                    return Err(fused());
                };
                if scatter.is_some() {
                    return Err(fused());
                }
                scatter = Some((
                    slot_of_place(destination).ok_or_else(fused)?,
                    call.args.as_slice(),
                ));
            }
            MirStatementKind::Assign { place, value } => match &value.kind {
                MirValueKind::Operand(operand) if scatter.is_some() => moves.push((place, operand)),
                _ => return Err(fused()),
            },
            MirStatementKind::Construct {
                aggregate:
                    radix_mir::MirAggregate {
                        kind: radix_mir::MirAggregateKind::Tuple,
                        ..
                    },
                ..
            } => {}
            _ => return Err(fused()),
        }
    }
    let (result, args) = scatter.ok_or(shape("the kernel body holds no scatter-add operation"))?;
    let [ids, updates] = args else {
        return Err(shape("a scatter-add call with another arity"));
    };
    let reads_result = |operand: &MirOperand| slot_of_operand(operand) == Some(result);
    let output_local = emission.signature.output.source_local;
    let returned = matches!(
        &block.terminator.kind,
        MirTerminatorKind::Return(Some(operand)) if reads_result(operand)
    );
    if !matches!(&block.terminator.kind, MirTerminatorKind::Return(_)) {
        return Err(fused());
    }
    let mut stored = matches!(result, Slot::Local(local) if Some(local) == output_local);
    for (place, operand) in &moves {
        let into_output = matches!(
            place,
            MirPlace { base: MirPlaceBase::Local(local), projections }
                if projections.is_empty() && Some(*local) == output_local
        );
        if !(into_output && reads_result(operand)) {
            return Err(fused());
        }
        stored = true;
    }
    if !(stored || returned) {
        return Err(LowerError::NotYet {
            recipe: "a scatter-add whose result does not reach the kernel output unchanged",
        });
    }
    let signature = &emission.signature;
    if signature.output.kind != MirKernelResourceKind::StorageBuffer
        || signature.output.role != radix_mir::MirKernelResourceRole::Output
        || signature.output.access != radix_mir::MirKernelResourceAccess::Write
    {
        return Err(fused());
    }
    let resources: Vec<&MirKernelResource> = std::iter::once(&signature.input)
        .chain(&signature.extra_inputs)
        .collect();
    let resource_of = |operand: &MirOperand| -> Result<u32, LowerError> {
        let local = operand_local(operand).ok_or_else(fused)?;
        resources
            .iter()
            .copied()
            .find(|r| {
                r.kind == MirKernelResourceKind::StorageBuffer && r.source_local == Some(local)
            })
            .map(|r| r.binding)
            .ok_or_else(fused)
    };
    let operands = ScatterAddOperands {
        ids: resource_of(ids)?,
        updates: resource_of(updates)?,
        output: signature.output.binding,
    };
    let has_extent = |tensor_binding, axis| {
        signature.extra_inputs.iter().any(|resource| {
            resource.kind
                == MirKernelResourceKind::TensorAxisExtent {
                    tensor_binding,
                    axis,
                }
        })
    };
    if (plan.result_rows == PlanDim::Runtime && !has_extent(operands.output, 0))
        || (plan.result_cols == PlanDim::Runtime && !has_extent(operands.output, 1))
        || (plan.id_count == PlanDim::Runtime && !has_extent(operands.ids, 0))
    {
        return Err(shape(
            "a run-time scatter-add extent has no signature resource",
        ));
    }
    Ok(operands)
}

/// Bind the logits, targets and scalar output of an isolated cross-entropy call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CruxEntropiaOperands {
    pub logits: u32,
    pub targets: u32,
    pub output: u32,
}

/// Extract bindings from an isolated cross-entropy call without admitting it for lowering.
///
/// # Errors
/// Refuses fused bodies and inconsistent signatures or dimensions.
pub fn crux_entropia_operands(
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
) -> Result<CruxEntropiaOperands, LowerError> {
    use radix_mir::{MirTerminatorKind, MirValueKind};
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let fused = || LowerError::NotYet {
        recipe: "a cross-entropy inside a larger kernel body",
    };
    let CollectionKernelPlan::CruxEntropia(crux_plan) = plan else {
        return Err(LowerError::NotYet {
            recipe: recipe_name(plan),
        });
    };
    let [block] = emission.function.blocks.as_slice() else {
        return Err(fused());
    };
    use crate::product_recipe::{Slot, slot_of_operand, slot_of_place};
    // The body, taken apart: the cross-entropy call, and where its result goes.
    let mut cross_entropy: Option<(Slot, &[MirOperand])> = None;
    let mut moves: Vec<(&MirPlace, &MirOperand)> = Vec::new();
    for statement in &block.statements {
        match &statement.kind {
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call,
            } => {
                let MirIntrinsic::Collection(MirCollectionOp::TensorCruxEntropia) = call.intrinsic
                else {
                    return Err(fused());
                };
                if cross_entropy.is_some() {
                    return Err(fused());
                }
                cross_entropy = Some((
                    slot_of_place(destination).ok_or_else(fused)?,
                    call.args.as_slice(),
                ));
            }
            MirStatementKind::Assign { place, value } => match &value.kind {
                MirValueKind::Operand(operand) if cross_entropy.is_some() => {
                    moves.push((place, operand))
                }
                _ => return Err(fused()),
            },
            // Tuple routing is not validated here, so refuse constructions as well.
            _ => return Err(fused()),
        }
    }
    let (result, args) =
        cross_entropy.ok_or(shape("the kernel body holds no cross-entropy operation"))?;

    let [logits, targets] = args else {
        return Err(shape("a cross-entropy call with another arity"));
    };
    // The result reaches the output unchanged.
    let reads_result = |operand: &MirOperand| slot_of_operand(operand) == Some(result);
    let output_local = emission.signature.output.source_local;
    let returned = matches!(
        &block.terminator.kind,
        MirTerminatorKind::Return(Some(operand)) if reads_result(operand)
    );
    if !matches!(&block.terminator.kind, MirTerminatorKind::Return(_)) {
        return Err(fused());
    }
    // A stored result does not justify discarding a different returned value.
    if let MirTerminatorKind::Return(Some(operand)) = &block.terminator.kind {
        let returned_slot = slot_of_operand(operand);
        if !reads_result(operand)
            && !output_local.is_some_and(|local| returned_slot == Some(Slot::Local(local)))
        {
            return Err(fused());
        }
    }
    let mut stored = matches!(result, Slot::Local(local) if Some(local) == output_local);
    for (place, operand) in &moves {
        let into_output = matches!(
            place,
            MirPlace { base: MirPlaceBase::Local(local), projections }
                if projections.is_empty() && Some(*local) == output_local
        );
        if !(into_output && reads_result(operand)) {
            return Err(fused());
        }
        stored = true;
    }
    if !(stored || returned) {
        return Err(LowerError::NotYet {
            recipe: "a cross-entropy whose result does not reach the kernel output unchanged",
        });
    }
    let signature = &emission.signature;
    if signature.output.kind != MirKernelResourceKind::StorageBuffer
        || signature.output.role != radix_mir::MirKernelResourceRole::Output
        || signature.output.access != radix_mir::MirKernelResourceAccess::Write
    {
        return Err(fused());
    }
    let resources: Vec<&MirKernelResource> = std::iter::once(&signature.input)
        .chain(&signature.extra_inputs)
        .collect();
    let resource_of = |operand: &MirOperand| -> Result<u32, LowerError> {
        let local = operand_local(operand).ok_or_else(fused)?;
        resources
            .iter()
            .copied()
            .find(|r| {
                r.kind == MirKernelResourceKind::StorageBuffer && r.source_local == Some(local)
            })
            .map(|r| r.binding)
            .ok_or_else(fused)
    };
    let operands = CruxEntropiaOperands {
        logits: resource_of(logits)?,
        targets: resource_of(targets)?,
        output: signature.output.binding,
    };
    let RowOpDims::Literal { rows, width } = crux_plan.dims else {
        return Err(LowerError::NotYet {
            recipe: "cross-entropy with runtime dimensions",
        });
    };
    let count = rows
        .checked_mul(width)
        .filter(|_| rows > 0 && width > 0)
        .ok_or(shape("invalid cross-entropy dimensions"))?;
    let resource = |binding| resources.iter().copied().find(|r| r.binding == binding);
    if resource(operands.logits).is_none_or(|r| r.element_count != count)
        || resource(operands.targets).is_none_or(|r| r.element_count != count)
        || signature.output.element_count != 1
        || !signature.extra_outputs.is_empty()
    {
        return Err(shape("cross-entropy resource counts do not match the plan"));
    }
    Ok(operands)
}

/// The validated, deliberately narrow scalar consumer of a cross-entropy result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CruxComposedOperands {
    /// The tensor and scalar bindings of the cross-entropy operation.
    pub cross_entropy: CruxEntropiaOperands,
    /// One literal binary operation applied to the reduction result.
    pub tail: crate::reduce_tail::ScalarTailOp,
}

/// Validate a cross-entropy followed by one literal scalar arithmetic consumer.
///
/// The accepted body is one block: the cross-entropy call, then one `f32`
/// binary operation using that result and a finite literal — either written
/// inline or materialized into its own temporary first, as the kernel emitter
/// produces for `return logits.cross_entropy(targets) * 2.0` — with the
/// consumer's result written directly to the scalar output or returned by the
/// terminator. Copies, additional consumers, other calls, control flow and
/// early returns are refused rather than dropped.
pub fn crux_composed_operands(
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
) -> Result<CruxComposedOperands, LowerError> {
    use crate::product_recipe::{Slot, slot_of_operand, slot_of_place};
    use radix_mir::{MirBinOp, MirConstant, MirTerminatorKind, MirValue, MirValueKind};
    let refuse = || LowerError::NotYet {
        recipe: "a cross-entropy with an unsupported scalar consumer",
    };
    let [block] = emission.function.blocks.as_slice() else {
        return Err(refuse());
    };
    if !matches!(block.terminator.kind, MirTerminatorKind::Return(_)) {
        return Err(refuse());
    }
    let Some(first) = block.statements.first() else {
        return Err(refuse());
    };
    let MirStatementKind::RuntimeCall {
        destination: Some(call_destination),
        call,
    } = &first.kind
    else {
        return Err(refuse());
    };
    if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorCruxEntropia) {
        return Err(refuse());
    }
    let Some(result_slot) = slot_of_place(call_destination) else {
        return Err(refuse());
    };
    // The statements after the call: finite literals materialized into their
    // own places, and exactly one binary consumer of the reduction result.
    let mut consumer: Option<(&MirPlace, &MirValue)> = None;
    let mut literals: Vec<(Slot, f64)> = Vec::new();
    for statement in &block.statements[1..] {
        let MirStatementKind::Assign { place, value } = &statement.kind else {
            return Err(refuse());
        };
        match &value.kind {
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(value)))
                if value.is_finite() =>
            {
                let Some(slot) = slot_of_place(place) else {
                    return Err(refuse());
                };
                // Literals must precede the consumer and have their own slot.
                if consumer.is_some()
                    || slot == result_slot
                    || literals.iter().any(|(held, _)| *held == slot)
                {
                    return Err(refuse());
                }
                literals.push((slot, *value));
            }
            MirValueKind::Binary { .. } => {
                if consumer.is_some() {
                    return Err(refuse());
                }
                consumer = Some((place, value));
            }
            _ => return Err(refuse()),
        }
    }
    let Some((consumer_place, consumer_value)) = consumer else {
        return Err(refuse());
    };
    let MirValueKind::Binary { op, lhs, rhs } = &consumer_value.kind else {
        return Err(refuse());
    };
    // One literal for the consumer: an inline constant, or the one place a
    // materialized literal was written to, read exactly once by the consumer.
    let literal_of = |operand: &MirOperand| -> Option<f64> {
        let slot = match operand {
            MirOperand::Temp(temp) => Some(Slot::Temp(*temp)),
            MirOperand::Place(place) => slot_of_place(place),
            MirOperand::Constant(MirConstant::Float(value)) if value.is_finite() => {
                return Some(*value);
            }
            _ => None,
        };
        slot.and_then(|slot| {
            literals
                .iter()
                .find(|(held, _)| *held == slot)
                .map(|(_, value)| *value)
        })
    };
    let reads_result = |operand: &MirOperand| slot_of_operand(operand) == Some(result_slot);
    let (constant, left) = if reads_result(lhs) {
        (rhs, false)
    } else if reads_result(rhs) {
        (lhs, true)
    } else {
        return Err(refuse());
    };
    for (slot, _) in &literals {
        if ![lhs, rhs]
            .iter()
            .any(|operand| slot_of_operand(operand) == Some(*slot))
        {
            return Err(refuse());
        }
    }
    let Some(constant) = literal_of(constant) else {
        return Err(refuse());
    };
    let constant = constant as f32;
    if !constant.is_finite() {
        return Err(refuse());
    }
    let tail = match op {
        MirBinOp::Add => crate::reduce_tail::ScalarTailOp::Add { constant, left },
        MirBinOp::Sub => crate::reduce_tail::ScalarTailOp::Sub { constant, left },
        MirBinOp::Mul => crate::reduce_tail::ScalarTailOp::Mul { constant, left },
        MirBinOp::Div => crate::reduce_tail::ScalarTailOp::Div { constant, left },
        _ => return Err(refuse()),
    };
    let Some(consumer_slot) = slot_of_place(consumer_place) else {
        return Err(refuse());
    };
    if consumer_slot == result_slot || literals.iter().any(|(slot, _)| *slot == consumer_slot) {
        return Err(refuse());
    }
    let output_local = emission.signature.output.source_local;
    if output_local.is_some_and(|output| result_slot == Slot::Local(output)) {
        return Err(refuse());
    }
    // The consumer's result reaches the scalar output: written to the output
    // local, or returned by the terminator.
    let stored = matches!(
        consumer_place,
        MirPlace { base: MirPlaceBase::Local(local), projections }
            if projections.is_empty() && Some(*local) == output_local
    );
    let returned = matches!(
        &block.terminator.kind,
        MirTerminatorKind::Return(Some(operand)) if slot_of_operand(operand) == Some(consumer_slot)
    );
    if !(stored || returned)
        || matches!(&block.terminator.kind, MirTerminatorKind::Return(Some(_))) && !returned
    {
        return Err(refuse());
    }
    // Reuse the isolated-call validator for binding, dimensions, output ABI and
    // epsilon checks: the reduction alone reaches the kernel output.
    let mut isolated = emission.clone();
    let mut reduction = first.clone();
    let MirStatementKind::RuntimeCall { destination, .. } = &mut reduction.kind else {
        return Err(refuse());
    };
    let mut terminator = block.terminator.clone();
    if stored {
        let output = output_local.ok_or_else(refuse)?;
        *destination = Some(MirPlace::local(output));
    } else {
        terminator.kind =
            MirTerminatorKind::Return(Some(MirOperand::Place(call_destination.clone())));
    }
    isolated.function.blocks[0].statements = vec![reduction];
    isolated.function.blocks[0].terminator = terminator;
    let cross_entropy = crux_entropia_operands(&isolated, plan)?;
    Ok(CruxComposedOperands {
        cross_entropy,
        tail,
    })
}

/// Lower an isolated or validated composed cross-entropy body for a device.
/// Unsupported bodies are refused by both validators.
pub fn lower_crux_kernel(
    name: &str,
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
    elems: &std::collections::BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    match crux_entropia_operands(emission, plan) {
        Ok(operands) => {
            lower_crux_entropia_kernel(name, plan, &operands, elems, target, tier, determinism)
        }
        Err(LowerError::NotYet { .. }) => {
            lower_crux_composed_kernel(name, emission, plan, elems, target, tier, determinism)
        }
        Err(error) => Err(error),
    }
}

/// Lower a validated literal scalar consumer after the two cross-entropy
/// reduction stages. Unsupported dataflow is rejected by
/// [`crux_composed_operands`] before any consumer work can be discarded.
pub fn lower_crux_composed_kernel(
    name: &str,
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
    elems: &std::collections::BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    let operands = crux_composed_operands(emission, plan)?;
    let program = lower_crux_entropia_kernel(
        name,
        plan,
        &operands.cross_entropy,
        elems,
        target,
        tier,
        determinism,
    )?;
    crate::reduce_tail::append_scalar_tail(
        program,
        operands.cross_entropy.output,
        operands.tail,
        target,
    )
}

/// Lower an isolated cross-entropy emission to its two-stage scalar program.
///
/// The emission reader has already checked that the storage bindings and
/// element counts agree with the plan. This builder checks the element types,
/// literal dimensions and the fixed recipe epsilon before dispatching to the
/// scalar-output program.
pub fn lower_crux_entropia_kernel(
    name: &str,
    plan: &CollectionKernelPlan,
    operands: &CruxEntropiaOperands,
    elems: &std::collections::BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    use crate::kernel_plan::{ComputePrecision, PlanEpsilon};
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let CollectionKernelPlan::CruxEntropia(plan) = plan else {
        return Err(LowerError::NotYet {
            recipe: recipe_name(plan),
        });
    };
    let elem = |binding| {
        elems.get(&binding).copied().ok_or(shape(
            "a cross-entropy operand whose element type is not known",
        ))
    };
    let logits_ty = elem(operands.logits)?;
    let targets_ty = elem(operands.targets)?;
    let output_ty = elem(operands.output)?;
    if [logits_ty, targets_ty, output_ty]
        .into_iter()
        .any(|ty| ty != ScalarType::F32)
    {
        return Err(LowerError::NotYet {
            recipe: "cross-entropy over non-f32 elements",
        });
    }
    let crate::kernel_plan::RowOpDims::Literal { rows, width } = plan.dims else {
        return Err(LowerError::NotYet {
            recipe: "cross-entropy with runtime dimensions",
        });
    };
    let rows = u32::try_from(rows).map_err(|_| LowerError::Shape {
        reason: "cross-entropy row count exceeds the KIR dimension domain",
        class: crate::RefusalClass::Impossible,
    })?;
    let width = u32::try_from(width).map_err(|_| LowerError::Shape {
        reason: "cross-entropy width exceeds the KIR dimension domain",
        class: crate::RefusalClass::Impossible,
    })?;
    let wanted_epsilon = PlanEpsilon::literal(1e-7, ComputePrecision::F32);
    if plan.epsilon != wanted_epsilon {
        return Err(shape("the cross-entropy epsilon disagrees with its recipe"));
    }
    build_crux_rows(
        &CruxRowsSpec {
            name: name.to_owned(),
            logits: buffer_name(operands.logits),
            targets: buffer_name(operands.targets),
            scratch: format!("{name}.partials"),
            output: buffer_name(operands.output),
            epsilon: plan.epsilon,
            determinism,
            tier,
        },
        rows,
        width,
        target,
    )
}

/// The unprojected local an operand reads, if it reads one.
fn operand_local(operand: &MirOperand) -> Option<MirLocalId> {
    match operand {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(local),
            projections,
        }) if projections.is_empty() => Some(*local),
        _ => None,
    }
}

/// Whether KIR owns the row kernel emitted as `emission` for `plan`: it is a
/// row plan and its body is exactly a row operation (or a form KIR refuses
/// by name, which fails at the call). `false` for any other plan and for a
/// row operation inside a larger body (a fused input, an operation on the
/// result), which keeps its existing emitted body until lane-kernel lowering
/// takes it. A program built with `split_recipes` never has the second kind:
/// the operation on the result is a kernel of its own (see
/// `radix_mir::decompose_kernel_function_split`).
///
/// This is the whole ownership rule, and it does not depend on the device: an
/// image never carries the old body of a kernel KIR owns, so a form the old
/// emitters cannot emit (a layer norm with a run-time epsilon on the CUDA
/// emitter) is admitted, and a device KIR cannot launch it on refuses it by
/// name at the call.
pub fn owns_row_kernel(emission: &KernelEmission, plan: &CollectionKernelPlan) -> bool {
    !matches!(row_operands(emission, plan), Err(LowerError::NotYet { .. }))
}

/// Recognize only literal guards executed unconditionally by the companion.
/// More general guards need a proof relating the two independently lowered bodies.
///
/// The device body carries each guard in one of the two forms the lowering
/// emits for a literal condition: the bare `assert <constant bool>` the source
/// `assert <literal>` lowers to, or the extracted `temp = <constant bool>;
/// assert temp` pair. Both are admitted when the companion asserts the same
/// constant in the same order; the pair's temporary and SSA value must not
/// escape.
fn prelaunch_guard_prefix_len(
    block: &radix_mir::MirBlock,
    prelaunch: Option<&radix_mir::MirFunction>,
) -> usize {
    use radix_mir::{
        MirConstant, MirIntrinsic, MirOperand, MirPlaceBase, MirStatementKind, MirTerminatorKind,
        MirValueKind,
    };
    let Some([host_block]) = prelaunch.map(|f| f.blocks.as_slice()) else {
        return 0;
    };
    if !matches!(host_block.terminator.kind, MirTerminatorKind::Return(None)) {
        return 0;
    }
    if host_block.statements.is_empty() {
        return 0;
    }
    let mut guards: Vec<(radix_mir::MirTempId, radix_mir::MirValueId, usize)> = Vec::new();
    let mut cursor = 0usize;
    for host in &host_block.statements {
        let MirStatementKind::RuntimeCall {
            destination: None,
            call: host,
        } = &host.kind
        else {
            return 0;
        };
        let [MirOperand::Constant(MirConstant::Bool(expected))] = host.args.as_slice() else {
            return 0;
        };
        if !matches!(host.intrinsic, MirIntrinsic::Assert) {
            return 0;
        }
        let Some(first) = block.statements.get(cursor) else {
            return 0;
        };
        // The source form: one assert of the same literal constant.
        if let MirStatementKind::RuntimeCall {
            destination: None,
            call,
        } = &first.kind
            && matches!(call.intrinsic, MirIntrinsic::Assert)
            && matches!(call.args.as_slice(), [MirOperand::Constant(MirConstant::Bool(actual))] if actual == expected)
        {
            cursor += 1;
            continue;
        }
        // The extracted form: a temporary condition then its assert.
        let Some([first, second]) = block.statements.get(cursor..cursor + 2) else {
            return 0;
        };
        let MirStatementKind::Assign { place, value } = &first.kind else {
            return 0;
        };
        let MirPlaceBase::Temp(temp) = place.base else {
            return 0;
        };
        if !place.projections.is_empty()
            || !matches!(&value.kind, MirValueKind::Operand(MirOperand::Constant(MirConstant::Bool(actual))) if actual == expected)
        {
            return 0;
        }
        let MirStatementKind::RuntimeCall {
            destination: None,
            call,
        } = &second.kind
        else {
            return 0;
        };
        if !matches!(call.intrinsic, MirIntrinsic::Assert)
            || !matches!(call.args.as_slice(), [MirOperand::Temp(id)] if *id == temp)
        {
            return 0;
        }
        cursor += 2;
        guards.push((temp, value.id, cursor));
    }
    // No storage or SSA value defined by the skipped assignment may escape
    // into the remaining body, including through a projection or terminator.
    use radix_mir::visit::{MirVisitor, walk_operand, walk_place};
    struct UsesGuard {
        temp: radix_mir::MirTempId,
        value: radix_mir::MirValueId,
        found: bool,
    }
    impl MirVisitor for UsesGuard {
        fn visit_operand(&mut self, operand: &MirOperand) {
            self.found |= matches!(operand, MirOperand::Temp(id) if *id == self.temp)
                || matches!(operand, MirOperand::Value(id) if *id == self.value);
            walk_operand(self, operand);
        }
        fn visit_place(&mut self, place: &radix_mir::MirPlace) {
            self.found |= matches!(place.base, MirPlaceBase::Temp(id) if id == self.temp);
            walk_place(self, place);
        }
    }
    for (temp, value, end) in guards.iter().copied() {
        let mut uses = UsesGuard {
            temp,
            value,
            found: false,
        };
        for statement in &block.statements[end..] {
            uses.visit_stmt(statement);
        }
        uses.visit_terminator(&block.terminator);
        if uses.found {
            return 0;
        }
    }
    cursor
}

/// The operand bindings of a row kernel from the body and signature it was
/// emitted from.
///
/// The body must be exactly a row operation and the moves around it: the
/// one row call into a temp, an optional constant bound to a temp for a
/// literal epsilon, the batched softmax's additive mask (`scores + mask`,
/// scores first as the plan builder reads it) into the call's input temp,
/// and the row result moved unchanged into the output's source local or
/// returned. A literal `assert` guard is skipped only when the host companion executes
/// the same literal check unconditionally before dispatch. Every operand of the call is
/// the kernel's own resource (bound through its source local) or that
/// constant. Anything else in the body (a fused elementwise input, an
/// operation on the result, other control flow) is a form this lowering does
/// not take yet, refused by name; it moves with lane-kernel lowering.
///
/// # Errors
///
/// [`LowerError::NotYet`] for a fused form; [`LowerError::Shape`] when the
/// body or signature does not match the plan.
pub fn row_operands(
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
) -> Result<RowOperands, LowerError> {
    row_operands_with_prelaunch(emission, plan, None)
}

/// [`row_operands`] with the kernel's host prelaunch companion: leading
/// `assert` guards it covers are admitted instead of being refused as a fused
/// body.
///
/// # Errors
///
/// As [`row_operands`].
pub fn row_operands_with_prelaunch(
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
    prelaunch: Option<&radix_mir::MirFunction>,
) -> Result<RowOperands, LowerError> {
    use crate::kernel_plan::RowCall;
    use radix_mir::{MirConstant, MirTerminatorKind, MirValueKind};
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let fused = || LowerError::NotYet {
        recipe: "a row operation inside a larger kernel body",
    };
    let wanted = match plan {
        CollectionKernelPlan::RowSoftmax(_) => MirCollectionOp::TensorSoftmax,
        CollectionKernelPlan::CausalMaskedSoftmax(_) => MirCollectionOp::TensorCausalMaskedSoftmax,
        CollectionKernelPlan::RmsNormalization(_) => MirCollectionOp::TensorRmsNorm,
        CollectionKernelPlan::LayerNormalization(_) => MirCollectionOp::TensorLayerNorm,
        other => {
            return Err(LowerError::NotYet {
                recipe: recipe_name(other),
            });
        }
    };
    let masked = matches!(
        plan,
        CollectionKernelPlan::RowSoftmax(softmax)
            if softmax.batched.as_ref().is_some_and(|b| b.mask.is_some())
    );
    // The scaled idiom's `mul(scores, literal)` is part of the row body; its raw
    // buffer operand is the input the recipe binds.
    let scaled = matches!(
        plan,
        CollectionKernelPlan::RowSoftmax(softmax)
            if softmax
                .batched
                .as_ref()
                .is_some_and(|b| b.mask.as_ref().is_some_and(|mask| mask.scale.is_some()))
    );
    let residual_rms = matches!(plan, CollectionKernelPlan::RmsNormalization(_))
        && emission.signature.extra_outputs.len() == 1;
    if !emission.signature.extra_outputs.is_empty() && !residual_rms {
        return Err(fused());
    }
    let [block] = emission.function.blocks.as_slice() else {
        return Err(fused());
    };
    use crate::product_recipe::{Slot, slot_of_operand, slot_of_place};
    // The body, taken apart: constants bound to slots, the row call, the
    // mask addition (or residual add for add+RMSNorm), and where outputs go.
    // A whole-function body binds each call to a temp and moves it on; a
    // decomposition group writes the call straight into the local.
    let mut constants: std::collections::BTreeMap<Slot, &MirConstant> =
        std::collections::BTreeMap::new();
    let mut row: Option<(Slot, &[MirOperand])> = None;
    let mut add: Option<(Slot, &[MirOperand])> = None;
    let mut mul: Option<(Slot, &[MirOperand])> = None;
    let mut moves: Vec<(&MirPlace, &MirOperand)> = Vec::new();
    let mut tuple_construct: Option<(&MirPlace, &[radix_mir::MirAggregateItem])> = None;
    let skipped = prelaunch_guard_prefix_len(block, prelaunch);
    for statement in &block.statements[..skipped] {
        if let MirStatementKind::Assign { place, value } = &statement.kind
            && let MirValueKind::Operand(MirOperand::Constant(constant)) = &value.kind
            && let Some(slot) = slot_of_place(place)
        {
            constants.insert(slot, constant);
        }
    }
    for statement in &block.statements[skipped..] {
        match &statement.kind {
            MirStatementKind::Assign { place, value } => match &value.kind {
                MirValueKind::Operand(MirOperand::Constant(constant)) => {
                    constants.insert(slot_of_place(place).ok_or_else(fused)?, constant);
                }
                MirValueKind::Operand(operand) => moves.push((place, operand)),
                _ => return Err(fused()),
            },
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call,
            } => {
                let MirIntrinsic::Collection(op) = call.intrinsic else {
                    return Err(fused());
                };
                let slot = if op == wanted {
                    &mut row
                } else if (masked || residual_rms) && op == MirCollectionOp::TensorAdd {
                    &mut add
                } else if scaled && op == MirCollectionOp::TensorMul {
                    &mut mul
                } else {
                    return Err(fused());
                };
                if slot.is_some() {
                    return Err(fused());
                }
                *slot = Some((
                    slot_of_place(destination).ok_or_else(fused)?,
                    call.args.as_slice(),
                ));
            }
            // The returned tuple's assembly is the ABI's output boundary: the kernel's
            // outputs are its resources, and the host reads the tuple from them.
            MirStatementKind::Construct {
                destination,
                aggregate:
                    radix_mir::MirAggregate {
                        kind: radix_mir::MirAggregateKind::Tuple,
                        fields: radix_mir::MirAggregateFields::Ordered(items),
                        ..
                    },
            } => {
                if residual_rms {
                    if tuple_construct.is_some() {
                        return Err(fused());
                    }
                    tuple_construct = Some((destination, items.as_slice()));
                }
            }
            MirStatementKind::Construct {
                aggregate:
                    radix_mir::MirAggregate {
                        kind: radix_mir::MirAggregateKind::Tuple,
                        ..
                    },
                ..
            } if !residual_rms => {}
            _ => return Err(fused()),
        }
    }
    let (result, args) = row.ok_or(shape("the kernel body holds no row operation"))?;
    let call = RowCall::of(wanted, args).ok_or(shape("a row call with another arity"))?;
    if !matches!(&block.terminator.kind, MirTerminatorKind::Return(_)) {
        return Err(fused());
    }
    let signature = &emission.signature;
    let resources: Vec<&MirKernelResource> = std::iter::once(&signature.input)
        .chain(&signature.extra_inputs)
        .collect();
    let resource_of = |operand: &MirOperand| -> Result<&MirKernelResource, LowerError> {
        let local = operand_local(operand).ok_or_else(fused)?;
        resources
            .iter()
            .copied()
            .find(|r| {
                r.kind == MirKernelResourceKind::StorageBuffer && r.source_local == Some(local)
            })
            .ok_or_else(fused)
    };
    let binding_of = |operand: &MirOperand| -> Result<u32, LowerError> {
        resource_of(operand).map(|r| r.binding)
    };
    let reads_result = |operand: &MirOperand| slot_of_operand(operand) == Some(result);
    let (input, output, residual_rhs, residual_output, mask) = if residual_rms {
        let Some((sum, add_args)) = add else {
            return Err(fused());
        };
        let [lhs, rhs] = add_args else {
            return Err(shape("a residual add that is not one addition"));
        };
        let mut res_locals = Vec::new();
        let mut norm_locals = Vec::new();
        if let Slot::Local(local) = sum {
            res_locals.push(local);
        }
        if let Slot::Local(local) = result {
            norm_locals.push(local);
        }
        for (place, operand) in &moves {
            let MirPlace {
                base: MirPlaceBase::Local(local),
                projections,
            } = place
            else {
                return Err(fused());
            };
            if !projections.is_empty() {
                return Err(fused());
            }
            if slot_of_operand(operand) == Some(sum) {
                res_locals.push(*local);
            } else if reads_result(operand) {
                norm_locals.push(*local);
            } else {
                return Err(fused());
            }
        }
        let input_matches_sum = slot_of_operand(call.input).is_some_and(|slot| {
            slot == sum || matches!(slot, Slot::Local(local) if res_locals.contains(&local))
        });
        if !input_matches_sum {
            return Err(fused());
        }
        let out0 = &signature.output;
        let out1 = &signature.extra_outputs[0];
        let is_res = |r: &MirKernelResource| {
            r.kind == MirKernelResourceKind::StorageBuffer
                && r.source_local.is_some_and(|l| res_locals.contains(&l))
        };
        let is_norm = |r: &MirKernelResource| {
            r.kind == MirKernelResourceKind::StorageBuffer
                && r.source_local.is_some_and(|l| norm_locals.contains(&l))
        };
        let (res_out, norm_out) = if is_res(out0) && is_norm(out1) {
            (out0, out1)
        } else if is_norm(out0) && is_res(out1) {
            (out1, out0)
        } else {
            return Err(fused());
        };
        if res_out.binding == norm_out.binding {
            return Err(shape("residual and normalized outputs share a binding"));
        }
        let Some((tuple_dst, items)) = tuple_construct else {
            return Err(fused());
        };
        let returns_tuple = matches!(
            &block.terminator.kind,
            MirTerminatorKind::Return(Some(operand))
                if slot_of_operand(operand).is_some()
                    && slot_of_operand(operand) == slot_of_place(tuple_dst)
        );
        let [item0, item1] = items else {
            return Err(fused());
        };
        let matches_out = |item: &radix_mir::MirAggregateItem,
                           out: &MirKernelResource,
                           origin: Slot,
                           locals: &[radix_mir::MirLocalId]| {
            let radix_mir::MirAggregateItem::Operand(operand) = item else {
                return false;
            };
            slot_of_operand(operand).is_some_and(|slot| {
                slot == origin
                    || matches!(slot, Slot::Local(l) if out.source_local == Some(l) && locals.contains(&l))
            })
        };
        let tuple_matches = if out0.binding == res_out.binding {
            matches_out(item0, out0, sum, &res_locals)
                && matches_out(item1, out1, result, &norm_locals)
        } else {
            matches_out(item0, out0, result, &norm_locals)
                && matches_out(item1, out1, sum, &res_locals)
        };
        if !returns_tuple || !tuple_matches {
            return Err(fused());
        }
        let lhs_res = resource_of(lhs)?;
        let rhs_res = resource_of(rhs)?;
        if lhs_res.element_count != rhs_res.element_count
            || res_out.element_count != lhs_res.element_count
            || norm_out.element_count != lhs_res.element_count
        {
            return Err(fused());
        }
        (
            lhs_res.binding,
            norm_out.binding,
            Some(rhs_res.binding),
            Some(res_out.binding),
            None,
        )
    } else {
        // The result reaches the output unchanged: moved into the output's
        // source local, returned, or written straight into it.
        let output_local = emission.signature.output.source_local;
        let returned = matches!(
            &block.terminator.kind,
            MirTerminatorKind::Return(Some(operand)) if reads_result(operand)
        );
        let mut stored = matches!(result, Slot::Local(local) if Some(local) == output_local);
        for (place, operand) in &moves {
            let into_output = matches!(
                place,
                MirPlace { base: MirPlaceBase::Local(local), projections }
                    if projections.is_empty() && Some(*local) == output_local
            );
            if !(into_output && reads_result(operand)) {
                return Err(fused());
            }
            stored = true;
        }
        if !(stored || returned) {
            return Err(LowerError::NotYet {
                recipe: "a row operation whose result does not reach the kernel output unchanged",
            });
        }
        // The tensor operand, and the additive mask of a batched softmax. The scaled idiom
        // binds the mul's raw buffer operand: the mul's own result is not a resource.
        let (input, mask) = match add {
            Some((sum, add_args)) => {
                if slot_of_operand(call.input) != Some(sum) {
                    return Err(fused());
                }
                let [scores, mask] = add_args else {
                    return Err(shape("an additive mask that is not one addition"));
                };
                let input_operand = if scaled {
                    let Some((product, mul_args)) = mul else {
                        return Err(fused());
                    };
                    if slot_of_operand(scores) != Some(product) {
                        return Err(fused());
                    }
                    scaled_mul_buffer(mul_args, &constants).ok_or_else(fused)?
                } else {
                    scores
                };
                (binding_of(input_operand)?, Some(binding_of(mask)?))
            }
            None if masked => return Err(fused()),
            None => (binding_of(call.input)?, None),
        };
        (input, signature.output.binding, None, None, mask)
    };
    let epsilon = call
        .epsilon
        .map(|operand| -> Result<RowEpsilon, LowerError> {
            let constant = match operand {
                MirOperand::Constant(constant) => Some(constant),
                other => slot_of_operand(other).and_then(|slot| constants.get(&slot).copied()),
            };
            match constant {
                Some(MirConstant::Float(value)) => Ok(RowEpsilon::Literal(*value)),
                Some(_) => Err(shape("an epsilon constant that is not a float")),
                None => Ok(RowEpsilon::Binding(binding_of(operand)?)),
            }
        })
        .transpose()?;
    let gamma = call.gamma.map(binding_of).transpose()?;
    let beta = call.beta.map(binding_of).transpose()?;
    // A run-time axis of the plan is bound by the signature's extent of the
    // input at that axis; the plan states the rank and which axes are
    // run-time, the signature must carry the extents.
    let runtime_dims = match plan {
        CollectionKernelPlan::RowSoftmax(p) => Some(&p.dims),
        CollectionKernelPlan::CausalMaskedSoftmax(p) => Some(&p.dims),
        CollectionKernelPlan::RmsNormalization(p) => Some(&p.dims),
        CollectionKernelPlan::LayerNormalization(p) => Some(&p.dims),
        _ => None,
    }
    .and_then(RowOpDims::shape);
    if let Some(shape_of_plan) = runtime_dims {
        let bound = |axis: u32| {
            signature.extra_inputs.iter().any(|r| {
                r.kind
                    == MirKernelResourceKind::TensorAxisExtent {
                        tensor_binding: input,
                        axis,
                    }
            })
        };
        if !shape_of_plan.runtime_axes().all(bound) {
            return Err(shape(
                "a run-time axis of the plan has no extent resource in the signature",
            ));
        }
    }
    Ok(RowOperands {
        input,
        output,
        residual_rhs,
        residual_output,
        gamma,
        beta,
        mask,
        epsilon,
    })
}

/// The buffer operand of a same-kernel `mul(buffer, literal)` in either argument
/// order; `None` when the args do not fit. A literal named by a place resolves
/// through the body's constant statements, exactly like an epsilon operand does.
fn scaled_mul_buffer<'a>(
    args: &'a [MirOperand],
    constants: &std::collections::BTreeMap<crate::product_recipe::Slot, &MirConstant>,
) -> Option<&'a MirOperand> {
    use crate::product_recipe::slot_of_operand;
    if args.len() != 2 {
        return None;
    }
    let literal = |operand: &MirOperand| -> bool {
        match operand {
            MirOperand::Constant(MirConstant::Float(_)) => true,
            other => slot_of_operand(other)
                .and_then(|slot| constants.get(&slot))
                .is_some_and(|constant| matches!(**constant, MirConstant::Float(_))),
        }
    };
    let buffer = |operand: &MirOperand| -> bool {
        matches!(
            operand,
            MirOperand::Place(place)
                if place.projections.is_empty() && matches!(place.base, MirPlaceBase::Local(_))
        )
    };
    match (
        buffer(&args[0]),
        literal(&args[0]),
        buffer(&args[1]),
        literal(&args[1]),
    ) {
        (true, false, _, true) => Some(&args[0]),
        (_, true, true, false) => Some(&args[1]),
        _ => None,
    }
}

#[cfg(test)]
#[path = "gather_recipe_test.rs"]
mod gather_recipe_test;

#[cfg(test)]
#[path = "recipes_test.rs"]
mod recipes_test;
