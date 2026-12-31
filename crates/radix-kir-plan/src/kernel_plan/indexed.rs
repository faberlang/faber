//! Typed contracts for isolated indexed gather and scatter recipes.

use super::PlanDim;
use radix_kir::ScalarType;
use radix_mir::tensor_type::{Dim, tensor_dims};
use radix_mir::{
    MirCollectionOp, MirConstant, MirFunction, MirIntrinsic, MirLayoutKind, MirOperand,
    MirRuntimeCall, MirScalarLayout, MirType, MirValidationContext,
};

/// Fold selected by the indexed scatter call's compile-time policy operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScatterPolicy {
    Overwrite,
    Sum,
    Product,
    Max,
    Min,
}

/// The recipe's shape relation and, for scatter, explicit update shape and fold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexedMode {
    Gather,
    Scatter {
        updates: Vec<PlanDim>,
        policy: ScatterPolicy,
    },
}

/// Axis, shapes and element carriers taken from the actual MIR operands and result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexedPlan {
    pub axis: u8,
    pub base: Vec<PlanDim>,
    pub id_count: PlanDim,
    pub result: Vec<PlanDim>,
    pub ids: ScalarType,
    pub elem: ScalarType,
    pub mode: IndexedMode,
}

/// The exact MIR call forms: `[base, ids, axis]` and `[dst, ids, updates, axis, policy]`.
#[doc(hidden)]
pub struct IndexedCall<'a> {
    pub base: &'a MirOperand,
    pub ids: &'a MirOperand,
    pub scatter: Option<(&'a MirOperand, ScatterPolicy)>,
    pub axis: u8,
}

impl<'a> IndexedCall<'a> {
    pub fn read(call: &'a MirRuntimeCall) -> Option<Self> {
        let (base, ids, scatter, axis) = match (&call.intrinsic, call.args.as_slice()) {
            (MirIntrinsic::Collection(MirCollectionOp::TensorIndexedGather), [base, ids, axis]) => {
                (base, ids, None, axis)
            }
            (
                MirIntrinsic::Collection(MirCollectionOp::TensorIndexedScatter),
                [
                    base,
                    ids,
                    updates,
                    axis,
                    MirOperand::Constant(MirConstant::Int(policy)),
                ],
            ) => {
                let policy = match policy {
                    0 => ScatterPolicy::Overwrite,
                    1 => ScatterPolicy::Sum,
                    2 => ScatterPolicy::Product,
                    3 => ScatterPolicy::Max,
                    4 => ScatterPolicy::Min,
                    _ => return None,
                };
                (base, ids, Some((updates, policy)), axis)
            }
            _ => return None,
        };
        let MirOperand::Constant(MirConstant::Int(axis)) = axis else {
            return None;
        };
        Some(Self {
            base,
            ids,
            scatter,
            axis: u8::try_from(*axis).ok()?,
        })
    }

    pub fn operands(&self) -> impl Iterator<Item = &'a MirOperand> {
        [self.base, self.ids]
            .into_iter()
            .chain(self.scatter.map(|(updates, _)| updates))
    }

    pub fn plan(
        &self,
        function: &MirFunction,
        result: MirType,
        validation: &MirValidationContext<'_>,
    ) -> Option<IndexedPlan> {
        let ty = |operand| radix_mir::local_ty::operand_ty(function, operand);
        let dims = |ty| {
            Some(
                tensor_dims(ty, validation)
                    .ok()?
                    .into_iter()
                    .map(|dim| match dim {
                        Dim::Literal(n) => PlanDim::Literal(n),
                        Dim::Runtime => PlanDim::Runtime,
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let elem = radix_mir::abi::tensor_element_type(ty(self.base)?, validation)?;
        let [id_count] = dims(ty(self.ids)?)?.try_into().ok()?;
        let ids = tensor_scalar(ty(self.ids)?, validation)?;
        if radix_mir::abi::tensor_element_type(result, validation)? != elem {
            return None;
        }
        let mode = if let Some((updates, policy)) = self.scatter {
            if radix_mir::abi::tensor_element_type(ty(updates)?, validation)? != elem {
                return None;
            }
            IndexedMode::Scatter {
                updates: dims(ty(updates)?)?,
                policy,
            }
        } else {
            IndexedMode::Gather
        };
        let plan = IndexedPlan {
            axis: self.axis,
            base: dims(ty(self.base)?)?,
            id_count,
            result: dims(result)?,
            ids,
            elem: tensor_scalar(ty(self.base)?, validation)?,
            mode,
        };
        plan.valid().then_some(plan)
    }
}

fn tensor_scalar(ty: MirType, validation: &MirValidationContext<'_>) -> Option<ScalarType> {
    let elem = radix_mir::abi::tensor_element_type(ty, validation)?;
    let MirLayoutKind::Scalar(layout) = validation.layouts.layout_for_type(elem).ok()?.kind else {
        return None;
    };
    if layout == MirScalarLayout::D64 {
        return None;
    }
    crate::records::scalar(layout).ok()
}

impl IndexedPlan {
    #[doc(hidden)]
    pub fn valid(&self) -> bool {
        let axis = usize::from(self.axis);
        let agrees = |a: PlanDim, b: PlanDim| a.is_runtime() || b.is_runtime() || a == b;
        let same = |a: &[PlanDim], b: &[PlanDim], replace: bool| {
            a.len() == b.len()
                && a.iter().zip(b).enumerate().all(|(i, (&a, &b))| {
                    agrees(
                        if replace && i == axis {
                            self.id_count
                        } else {
                            a
                        },
                        b,
                    )
                })
        };
        let size_fits = |dim: PlanDim| dim.literal().is_none_or(|n| u32::try_from(n).is_ok());
        axis < self.base.len()
            && self.base.len() <= usize::from(u8::MAX) + 1
            && matches!(self.ids, ScalarType::I32 | ScalarType::U32)
            && self
                .id_count
                .literal()
                .is_none_or(|n| n <= radix_kir::program::INDEX_LIMIT)
            && self.base[axis]
                .literal()
                .is_none_or(|n| n < u64::from(u32::MAX))
            && self.base.iter().chain(&self.result).copied().all(size_fits)
            && !matches!(
                self.elem,
                ScalarType::B8 | ScalarType::B16 | ScalarType::B32 | ScalarType::B64
            )
            && match &self.mode {
                IndexedMode::Gather => same(&self.base, &self.result, true),
                IndexedMode::Scatter { updates, policy } => {
                    same(&self.base, &self.result, false)
                        && same(&self.base, updates, true)
                        && updates.iter().copied().all(size_fits)
                        && (self.elem != ScalarType::Bool || *policy == ScatterPolicy::Overwrite)
                }
            }
    }

    /// The emitted ABI may carry axis channels in addition to the storage
    /// operands. Its storage counts must still describe this typed call.
    #[doc(hidden)]
    pub fn matches_signature(&self, signature: &radix_mir::MirKernelSignature) -> bool {
        use radix_mir::{
            MirKernelResourceAccess as Access, MirKernelResourceKind as Kind,
            MirKernelResourceRole as Role,
        };
        let Some(base) = shape_count(&self.base) else {
            return false;
        };
        let Some(ids) = shape_count(&[self.id_count]) else {
            return false;
        };
        let Some(result) = shape_count(&self.result) else {
            return false;
        };
        let updates = match &self.mode {
            IndexedMode::Gather => None,
            IndexedMode::Scatter { updates, .. } => {
                let Some(count) = shape_count(updates) else {
                    return false;
                };
                Some(count)
            }
        };
        let reads = [base, ids].into_iter().chain(updates);
        let mut inputs = std::iter::once(&signature.input)
            .chain(&signature.extra_inputs)
            .filter(|resource| !matches!(resource.kind, Kind::TensorAxisExtent { .. }));
        let mut output_slot = 0;
        for count in reads {
            let Some(resource) = inputs.next() else {
                return false;
            };
            if resource.group != 0
                || resource.binding != output_slot
                || resource.kind != Kind::StorageBuffer
                || resource.role != Role::Input
                || resource.access != Access::Read
                || resource.element_count != count
            {
                return false;
            }
            output_slot += 1;
        }
        let output = &signature.output;
        inputs.next().is_none()
            && signature.extra_outputs.is_empty()
            && signature.accumulation_buffers.is_empty()
            && output.group == 0
            && output.binding == output_slot
            && output.kind == Kind::StorageBuffer
            && output.role == Role::Output
            && output.access == Access::Write
            && output.element_count == result
    }

    /// Derive the result shape from the actual receiver/destination and ID shape.
    ///
    /// # Errors
    /// Refuses inconsistent shapes or axis/counts outside the kernel index domain.
    pub fn output_shape(&self, base: &[u64], ids: &[u64]) -> Result<Vec<u64>, &'static str> {
        let [count] = ids else {
            return Err("indexed ids must have rank one");
        };
        let axis = usize::from(self.axis);
        if !fits_shape(base, &self.base)
            || axis >= base.len()
            || base[axis] >= u64::from(u32::MAX)
            || math_product(&base[axis + 1..]).is_none()
            || !fits_shape(ids, &[self.id_count])
        {
            return Err("indexed receiver or ids shape disagrees with the plan");
        }
        let mut result = base.to_vec();
        if matches!(self.mode, IndexedMode::Gather) {
            result[axis] = *count;
        }
        if !fits_shape(&result, &self.result) {
            return Err("indexed result shape disagrees with the plan");
        }
        Ok(result)
    }

    /// Check shapes in the recipe's storage binding order (base, ids, optional updates, output).
    ///
    /// # Errors
    /// Refuses any shape mismatch, including shapes with equal flattened counts.
    pub fn check_shapes(&self, shapes: &[&[u64]]) -> Result<(), &'static str> {
        let (base, ids, updates_shape, output) = match (&self.mode, shapes) {
            (IndexedMode::Gather, [base, ids, output]) => (*base, *ids, None, *output),
            (IndexedMode::Scatter { updates, .. }, [base, ids, source, output]) => {
                (*base, *ids, Some((*source, updates.as_slice())), *output)
            }
            _ => return Err("indexed operand shapes are missing"),
        };
        if self.output_shape(base, ids)? != output {
            return Err("indexed output shape differs from the required shape");
        }
        if let Some((source, dims)) = updates_shape {
            let mut expected = base.to_vec();
            expected[usize::from(self.axis)] = ids[0];
            if source != expected || !fits_shape(source, dims) {
                return Err("indexed scatter updates shape differs from the required shape");
            }
        }
        Ok(())
    }
}

fn fits_shape(shape: &[u64], dims: &[PlanDim]) -> bool {
    shape.len() == dims.len()
        && shape.iter().zip(dims).all(|(&n, &expected)| {
            u32::try_from(n).is_ok() && expected.literal().is_none_or(|extent| extent == n)
        })
        && math_product(shape).is_some_and(|count| count <= radix_kir::program::INDEX_LIMIT)
}

fn math_product(shape: &[u64]) -> Option<u64> {
    shape.iter().try_fold(1_u64, |a, &b| a.checked_mul(b))
}

fn shape_count(dims: &[PlanDim]) -> Option<u64> {
    if dims.contains(&PlanDim::Literal(0)) {
        return Some(0);
    }
    if dims.iter().any(|dim| dim.is_runtime()) {
        return Some(radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT);
    }
    dims.iter()
        .try_fold(1_u64, |count, dim| count.checked_mul(dim.literal()?))
        .filter(|&count| count <= radix_kir::program::INDEX_LIMIT)
}
