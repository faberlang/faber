//! Validate declaration-only resident steps without selecting a physical kernel launch.

use std::collections::BTreeSet;

use radix_mir::abi::{
    MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceReflection,
    MirKernelResourceRole, device_view_element_count_from_shape, device_view_element_type,
    reflect_kernel_resource,
};
use radix_mir::device::MirDeviceFunctionMetadataMap;
use radix_mir::validate::{MirCarriedRange, MirCarriedStep};
use radix_mir::{
    MirDeviceRole, MirDeviceViewElement, MirFunction, MirFunctionId, MirFunctionOrigin,
    MirFunctionVisibility, MirKernelShaderStage, MirLayoutKind, MirLocalId, MirTensorViewLayout,
    MirType, MirValidationContext, ValidatedMir,
};
use radix_types::{IndexExpr, IndexId, Primitive, Type, TypeId, TypeTable};

use super::{
    BufferLifetime, DeviceProgramBuildError, DeviceProgramLifetime, DeviceStepSource,
    DeviceTrainingFacts, TrainingLeafPath,
};

/// The source count of a carried step, in the enclosing function's local namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceResidentBound {
    pub step_function: MirFunctionId,
    pub entry: MirFunctionId,
    pub count_local: MirLocalId,
}

impl From<&MirCarriedStep> for DeviceResidentBound {
    fn from(step: &MirCarriedStep) -> Self {
        Self {
            step_function: step.function,
            entry: step.entry,
            count_local: step.bound,
        }
    }
}

/// A distinct tensor resource in a resident step's declaration arena. Its identity is the
/// step function, parameter and complete field path, not the tensor layout. The reflected slot
/// is scoped to this declaration, not a `DeviceProgram` kernel binding or allocated buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidentStepBuffer {
    pub parameter: MirLocalId,
    pub path: TrainingLeafPath,
    pub lifetime: BufferLifetime,
    pub resource: MirKernelResourceReflection,
}

/// A source-bound private step with resolved source parameters and storage declarations.
/// This describes storage requirements, never a schedule, alias, upload or observation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidentStepDeclaration {
    marker: MirCarriedStep,
    sources: Vec<DeviceStepSource>,
    buffers: Vec<ResidentStepBuffer>,
}

impl ResidentStepDeclaration {
    pub fn marker(&self) -> &MirCarriedStep {
        &self.marker
    }

    pub fn sources(&self) -> &[DeviceStepSource] {
        &self.sources
    }

    pub fn buffers(&self) -> &[ResidentStepBuffer] {
        &self.buffers
    }
}

/// Extend ordinary training facts with the extracted steps in a lowered package. No ordinary
/// recognizer is required; the source count always comes from the MIR marker. This does not
/// select any physical kernel. The constructor checks these claims before returning declarations.
pub fn with_resident_carried_facts(
    validated: &ValidatedMir<'_>,
    training: Option<DeviceTrainingFacts>,
) -> Result<Option<DeviceTrainingFacts>, DeviceProgramBuildError> {
    with_scoped_resident_carried_facts(validated, training, None)
}

/// Collect carried facts only for reached enclosing entries when a scope is supplied.
pub fn with_scoped_resident_carried_facts(
    validated: &ValidatedMir<'_>,
    mut training: Option<DeviceTrainingFacts>,
    reached: Option<&std::collections::HashSet<MirFunctionId>>,
) -> Result<Option<DeviceTrainingFacts>, DeviceProgramBuildError> {
    for range in &validated.validation().carried_ranges {
        if reached.is_some_and(|ids| !ids.contains(&range.entry)) {
            continue;
        }
        let Some(marker) = &range.step else { continue };
        let facts = training.get_or_insert_with(DeviceTrainingFacts::default);
        let (function, sources) = signature(validated, range, marker)?;
        facts.resident_bounds.push(marker.into());
        facts.sources.extend(sources);
        for param in persistent_params(function, marker) {
            for leaf in tensor_leaves(param.ty, validated.validation(), marker.function)? {
                facts
                    .persistent_buffers
                    .insert((marker.function, param.local, leaf.path));
            }
        }
    }
    Ok(training)
}

pub(super) fn resolve(
    validated: &ValidatedMir<'_>,
    facts: Option<&DeviceTrainingFacts>,
    lifetime: DeviceProgramLifetime,
    metadata: &MirDeviceFunctionMetadataMap,
    reached: Option<&std::collections::HashSet<MirFunctionId>>,
) -> Result<(Vec<ResidentStepDeclaration>, Option<DeviceTrainingFacts>), DeviceProgramBuildError> {
    let Some(facts) = facts else {
        return Ok((Vec::new(), None));
    };
    for marker in validated
        .validation()
        .carried_ranges
        .iter()
        .filter(|range| reached.is_none_or(|ids| ids.contains(&range.entry)))
        .filter_map(|range| range.step.as_ref())
    {
        let id = marker.function;
        let claimed = !facts.resident_bounds.is_empty()
            || facts
                .persistent_buffers
                .iter()
                .any(|(function, _, _)| *function == id)
            || facts.sources.iter().any(|row| row.step_function == id);
        if claimed
            && !facts
                .resident_bounds
                .iter()
                .any(|row| row.step_function == id)
        {
            return Err(unresolved(id, "resident_step_bound"));
        }
    }
    if facts.resident_bounds.is_empty() {
        return Ok((Vec::new(), None));
    }
    let mut declarations = Vec::new();
    let mut seen = BTreeSet::new();
    for bound in &facts.resident_bounds {
        let id = bound.step_function;
        let mut ranges = validated
            .validation()
            .carried_ranges
            .iter()
            .filter_map(|range| {
                if reached.is_some_and(|ids| !ids.contains(&range.entry)) {
                    return None;
                }
                let marker = range.step.as_ref()?;
                (marker.function == id).then_some((range, marker))
            });
        let (range, marker) = ranges
            .next()
            .ok_or_else(|| unresolved(id, "resident_step_marker"))?;
        if ranges.next().is_some()
            || !seen.insert(id)
            || *bound != DeviceResidentBound::from(marker)
        {
            return Err(unresolved(id, "resident_step_bound"));
        }
        if lifetime != DeviceProgramLifetime::RepeatingStep {
            return Err(unresolved(id, "resident_step_lifetime"));
        }
        if !metadata.get(&id).is_some_and(|row| {
            row.identity.parent == marker.entry
                && row.identity.ordinal != 0
                && row.role == MirDeviceRole::Kernel
                && row.shader_stage == MirKernelShaderStage::Compute
                && row.visibility == MirFunctionVisibility::Private
                && row.origin == MirFunctionOrigin::SyntheticKernelClosure
        }) {
            return Err(unresolved(id, "resident_step_metadata"));
        }
        let (function, sources) = signature(validated, range, marker)?;
        if !facts
            .sources
            .iter()
            .filter(|row| row.step_function == id)
            .eq(&sources)
        {
            return Err(unresolved(id, "resident_step_source"));
        }
        // Admitted range sources are scalar binders. Only state and captures can
        // supply tensor resources; the source rows above are not buffer bindings.
        let mut buffers = Vec::new();
        for param in persistent_params(function, marker) {
            for leaf in tensor_leaves(param.ty, validated.validation(), id)? {
                buffers.push(buffer(
                    validated.validation(),
                    id,
                    param.local,
                    leaf,
                    buffers.len(),
                )?);
            }
        }
        let origins: BTreeSet<_> = buffers
            .iter()
            .map(|buffer| (id, buffer.parameter, buffer.path.clone()))
            .collect();
        if !facts
            .persistent_buffers
            .iter()
            .filter(|(function, _, _)| *function == id)
            .eq(&origins)
        {
            return Err(unresolved(id, "resident_step_persistent_resource"));
        }
        if facts.device_function_ids.contains(&id)
            || facts.trainable.iter().any(|row| row.step_function == id)
            || facts.gradients.iter().any(|row| row.step_function == id)
        {
            return Err(unresolved(id, "resident_step_optimizer_endpoint"));
        }
        declarations.push(ResidentStepDeclaration {
            marker: marker.clone(),
            sources,
            buffers,
        });
    }
    let mut ordinary = facts.clone();
    ordinary.resident_bounds.clear();
    ordinary
        .sources
        .retain(|row| !seen.contains(&row.step_function));
    ordinary
        .persistent_buffers
        .retain(|(id, _, _)| !seen.contains(id));
    Ok((
        declarations,
        (ordinary != DeviceTrainingFacts::default()).then_some(ordinary),
    ))
}

fn unresolved(function: MirFunctionId, issue: &'static str) -> DeviceProgramBuildError {
    DeviceProgramBuildError::UnresolvedResidentStep { function, issue }
}

fn signature<'a>(
    validated: &'a ValidatedMir<'_>,
    range: &MirCarriedRange,
    step: &MirCarriedStep,
) -> Result<(&'a MirFunction, Vec<DeviceStepSource>), DeviceProgramBuildError> {
    let fail = |issue| unresolved(step.function, issue);
    let entry = validated
        .function_by_id(step.entry)
        .ok_or_else(|| fail("resident_step_entry"))?;
    let function = validated
        .function_by_id(step.function)
        .ok_or_else(|| fail("resident_step_function"))?;
    let local = |id| {
        entry
            .locals
            .iter()
            .find(|local| local.id == id)
            .map(|local| local.ty)
    };
    if step.entry != range.entry
        || step.bound != range.bound
        || range.inclusive
        || [range.start, range.state, range.stride, range.counter].contains(&step.bound)
        || !local(step.bound).is_some_and(|ty| integer(ty, validated.validation().types.as_table()))
        || !entry
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| {
                radix_mir::read_analysis::statement_destination_place(statement)
                    .is_some_and(|place| *place == radix_mir::MirPlace::local(step.bound))
            })
    {
        return Err(fail("resident_step_bound"));
    }
    // The lockstep loop has its own exit before the enclosing fold exit.
    if step.innermost_loop != range.counter
        || local(range.counter).is_none()
        || ![range.body, range.latch, range.exit, step.exit]
            .iter()
            .all(|id| entry.blocks.iter().any(|block| block.id == *id))
    {
        return Err(fail("resident_step_control"));
    }
    let types = validated.validation().types.as_table();
    let Some((state, params)) = function.params.split_first() else {
        return Err(fail("resident_step_state"));
    };
    if entry.id == function.id
        || function.source.is_some()
        || function.return_ty != step.state_ty
        || local(range.state) != Some(step.state_ty)
        || !matches!(
            types.get(types.peel_access_marker(step.state_ty.semantic_id()).1),
            Type::Struct(_) | Type::Record(_)
        )
        || state.local != step.state
        || state.ty != step.state_ty
    {
        return Err(fail("resident_step_state"));
    }
    // State, then the binders, the captures and last the stop flag.
    if step.inputs.is_empty() || params.len() != step.inputs.len() + step.captures.len() + 1 {
        return Err(fail("resident_step_signature"));
    }
    let (inputs, rest) = params.split_at(step.inputs.len());
    let (captures, flag) = rest.split_at(step.captures.len());
    let [flag] = flag else {
        return Err(fail("resident_step_signature"));
    };
    if flag.local != step.stop_flag || flag.mode != radix_mir::MirParamMode::MutRef {
        return Err(fail("resident_step_stop_flag"));
    }
    let sources = inputs
        .iter()
        .zip(&step.inputs)
        .enumerate()
        .map(|(index, (param, &input))| {
            if param.local != input || !integer(param.ty, types) {
                return Err(fail("resident_step_source"));
            }
            Ok(DeviceStepSource {
                step_function: step.function,
                source_position: u32::try_from(index + 1)
                    .map_err(|_| fail("resident_step_signature"))?,
                source_local: input,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if !captures.iter().zip(&step.captures).all(|(param, capture)| {
        param.local == capture.param && local(capture.source) == Some(param.ty)
    }) {
        return Err(fail("resident_step_capture"));
    }
    Ok((function, sources))
}

fn integer(ty: MirType, types: &TypeTable) -> bool {
    matches!(
        types.get(types.peel_access_marker(ty.semantic_id()).1),
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
            | Type::SizedNumeric(Primitive::Int, _)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
    )
}

fn persistent_params<'a>(
    function: &'a MirFunction,
    marker: &'a MirCarriedStep,
) -> impl Iterator<Item = &'a radix_mir::MirParam> {
    function
        .params
        .iter()
        .filter(|param| !marker.inputs.contains(&param.local) && param.local != marker.stop_flag)
}

struct TensorLeaf {
    path: TrainingLeafPath,
    ty: MirType,
    shape: IndexId,
}

fn tensor_leaves(
    ty: MirType,
    validation: &MirValidationContext<'_>,
    function: MirFunctionId,
) -> Result<Vec<TensorLeaf>, DeviceProgramBuildError> {
    fn walk(
        ty: TypeId,
        validation: &MirValidationContext<'_>,
        path: &mut TrainingLeafPath,
        ancestors: &mut BTreeSet<u32>,
        leaves: &mut Vec<TensorLeaf>,
    ) -> Result<(), &'static str> {
        let types = validation.types.as_table();
        let ty = types.peel_access_marker(ty).1;
        let mut fields: Vec<_> = match types.get(ty) {
            Type::Tensor(_, shape) => {
                leaves.push(TensorLeaf {
                    path: path.clone(),
                    ty: MirType::semantic(ty),
                    shape: *shape,
                });
                return Ok(());
            }
            Type::Record(fields) => fields
                .iter()
                .map(|(&label, &field)| (label, field))
                .collect(),
            Type::Struct(def) => validation
                .struct_fields
                .get(def)
                .ok_or("resident_step_record_fields")?
                .iter()
                .map(|(&label, field)| (label, field.semantic_id()))
                .collect(),
            Type::Array(_)
            | Type::RangedArray { max: None, .. }
            | Type::Queue(_)
            | Type::Stack(_) => {
                return Err("resident_step_unbounded_trace");
            }
            Type::Applied(..) => return Err("resident_step_applied_field"),
            // Scalars and bounded history remain in the MIR state value. They are not
            // tensor buffers and do not request host observation.
            _ => return Ok(()),
        };
        if !ancestors.insert(ty.0) {
            return Err("resident_step_recursive_record");
        }
        fields.sort_by_key(|(label, _)| label.0);
        for (label, field) in fields {
            path.0.push(label);
            walk(field, validation, path, ancestors, leaves)?;
            path.0.pop();
        }
        ancestors.remove(&ty.0);
        Ok(())
    }
    let mut leaves = Vec::new();
    walk(
        ty.semantic_id(),
        validation,
        &mut TrainingLeafPath::default(),
        &mut BTreeSet::new(),
        &mut leaves,
    )
    .map_err(|issue| unresolved(function, issue))?;
    Ok(leaves)
}

fn buffer(
    validation: &MirValidationContext<'_>,
    function: MirFunctionId,
    parameter: MirLocalId,
    leaf: TensorLeaf,
    slot: usize,
) -> Result<ResidentStepBuffer, DeviceProgramBuildError> {
    let fail = || unresolved(function, "resident_step_tensor_resource");
    let layout = validation
        .layouts
        .layout_for_type(leaf.ty)
        .map_err(|_| fail())?;
    let MirLayoutKind::DeviceView(view) = layout.kind else {
        return Err(fail());
    };
    if view.view != MirTensorViewLayout::Materialized
        || matches!(view.element, MirDeviceViewElement::PackedInt { .. })
    {
        return Err(fail());
    }
    let element_ty = device_view_element_type(leaf.ty, validation, true).map_err(|_| fail())?;
    let element_count =
        device_view_element_count_from_shape(leaf.shape, validation).map_err(|_| fail())?;
    let shape = match validation.types.get_index(leaf.shape) {
        IndexExpr::Literal(dim) => Some(vec![*dim]),
        IndexExpr::Tuple(axes) => axes
            .iter()
            .map(|&axis| match validation.types.get_index(axis) {
                IndexExpr::Literal(dim) => Some(*dim),
                _ => None,
            })
            .collect(),
        _ => None,
    }
    .ok_or_else(fail)?;
    let mut resource = reflect_kernel_resource(
        &MirKernelResource {
            group: 0,
            binding: u32::try_from(slot).map_err(|_| fail())?,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty,
            element_count,
            source_local: Some(parameter),
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        validation,
    )
    .map_err(|_| fail())?;
    resource.shape = Some(shape);
    Ok(ResidentStepBuffer {
        parameter,
        path: leaf.path,
        lifetime: BufferLifetime::PerProgram,
        resource,
    })
}
