//! Shared type layout for generated backward companions.
//!
//! Semantic companion-signature construction and downstream transformations use this
//! description so call sites and generated functions agree on positional arguments:
//!
//! ```text
//! companion(all primal parameters, residual: vacuum, upstream: primal return type)
//!   -> (one gradient slot per differentiable parameter, in declaration order)
//! ```
//!
//! Inputs are types from one [`TypeTable`]; output retains those handles and the table's
//! vacuum handle. Parameter types are forwarded unchanged, including non-tensors. A tensor
//! parameter's slot retains its own type, even when tensor recognition peels an alias or access
//! marker; a record parameter's slot is the record [`RecordLeafSchema::gradient_type`] builds for
//! its selection. Consumers construct the result tuple, including zero/one arity,
//! and choose parameter modes; this module does not construct a function or prove that its
//! body can be differentiated. Invalid handles can panic; no diagnostics or I/O occur here.
//! See `radix-semantic`'s companion-signature pass for signature assembly.

use crate::record_projection::{
    FieldPath, ProjectionError, RecordLeafSchema, RecordProjection, refuse_sparse_leaf,
};
use crate::{DefId, Primitive, Type, TypeId, TypeTable};
use radix_lexer::Interner;

/// Positional type description of a primal function's backward companion.
///
/// All handles belong to the table passed to [`Self::describe`]. Public construction does
/// not enforce that gradient slots correspond to the tensor parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackwardCompanionAbi {
    /// Every primal parameter type in declaration order: the companion's
    /// leading parameters.
    pub primal_params: Vec<TypeId>,
    /// Original parameter types for tensor gradient slots, in declaration order.
    /// Empty means no tensor parameters, requiring an empty result tuple rather than a
    /// scalar result. Even a single slot is represented by a tuple by consumers.
    pub gradient_slots: Vec<TypeId>,
    /// The residual bundle type (the vacuum primitive).
    pub residual: TypeId,
    /// The upstream cotangent type (the primal's return type).
    pub upstream: TypeId,
}

impl BackwardCompanionAbi {
    /// Describe a companion from declaration-ordered primal parameters and return type.
    ///
    /// Copies `params`, plans one slot per parameter with [`gradient_slot`], and uses the
    /// table's vacuum primitive for the residual. `ret` is forwarded as upstream without
    /// inspecting it. A record parameter's slot is its planned `gradient_type`, interned into
    /// `types` when absent.
    ///
    /// # Errors
    /// Returns the [`gradient_slot`] refusal for a record whose shape cannot be planned.
    ///
    /// # Panics
    /// Panics if a parameter or a traversed alias/access payload is outside `types`.
    /// Alias chains used for tensor recognition must terminate.
    pub fn describe(
        params: &[TypeId],
        ret: TypeId,
        types: &mut TypeTable,
        interner: &Interner,
    ) -> Result<Self, ProjectionError> {
        let mut gradient_slots = Vec::with_capacity(params.len());
        for &param in params {
            if let Some(slot) = gradient_slot_type(param, types, interner)? {
                gradient_slots.push(slot);
            }
        }
        let (residual, upstream) = Self::residual_and_upstream(ret, types);
        Ok(Self {
            primal_params: params.to_vec(),
            gradient_slots,
            residual,
            upstream,
        })
    }

    /// The companion's residual bundle type (the vacuum primitive) and
    /// upstream cotangent type (the primal's return type), without laying
    /// the parameter or gradient-slot lists out: callers that read only
    /// these two scalars take this instead of [`Self::describe`] and
    /// allocate nothing.
    #[must_use]
    pub fn residual_and_upstream(ret: TypeId, types: &TypeTable) -> (TypeId, TypeId) {
        (types.primitive(Primitive::Vacuum), ret)
    }
}

/// Whether a primal parameter of type `ty` is differentiated: the companion
/// result tuple carries a gradient slot for it.
///
/// Aliases and at most one access-discipline marker are peeled by
/// [`TypeTable::peel_access_marker`]. Only a resulting `Type::Tensor` counts;
/// tensor-containing records, other carriers, errors, and unresolved types return `false`.
/// This is slot classification, not a general differentiability check.
///
/// [`gradient_slot`] will replace this tensor-only predicate once the signature pass,
/// the MIR driver, linking, the AIR transform and the call graph consume record slots;
/// until then every caller keeps this tensor-only answer.
///
/// # Panics
/// Panics for a handle outside `types`, including a traversed payload. Alias chains must
/// terminate; this routine does not detect cycles.
#[must_use]
pub fn differentiates(ty: TypeId, types: &TypeTable) -> bool {
    let (_, payload) = types.peel_access_marker(ty);
    matches!(types.get(payload), Type::Tensor(_, _))
}

/// The paths a record gradient slot selects, freezes and forwards.
///
/// Paths are lexical and carry source identity from one analyzed record root. Grouping
/// describes the plan's structure only; it supplies no gradient value and proves no AD
/// support or device execution.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GradientPlan {
    /// Selected floating tensor leaves: the slot holds their tensor cotangents.
    pub selected: Vec<FieldPath>,
    /// Unselected floating tensor leaves: the slot holds `nihil`.
    pub frozen: Vec<FieldPath>,
    /// Non-floating leaves: the slot forwards the original type unchanged.
    pub forwarded: Vec<FieldPath>,
}

/// The gradient slot a primal parameter contributes to its backward companion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GradientSlot {
    /// A plain tensor parameter: the slot is the parameter's own type.
    Tensor(TypeId),
    /// A record parameter: the slot is the record built by
    /// [`RecordLeafSchema::gradient_type`] for the plan's selection.
    Record {
        gradient: TypeId,
        plan: GradientPlan,
    },
}

/// Classify one primal parameter's gradient slot, selecting every floating tensor leaf.
///
/// `Ok(None)` keeps [`differentiates`]'s negative answer for a parameter that contributes
/// no slot: not a tensor and not a record. `Ok(Some(GradientSlot::Tensor(ty)))` is exactly
/// the tensor [`differentiates`] accepts.
///
/// # Errors
/// Refuses a record whose shape cannot be planned, including a `Sparsa` leaf, which is
/// reported with the identity `record_gradient_sparse_unsettled` before the schema's
/// generic refusal.
///
/// # Panics
/// Panics for a handle outside `types`; alias chains must terminate.
pub fn gradient_slot(
    ty: TypeId,
    types: &mut TypeTable,
    interner: &Interner,
) -> Result<Option<GradientSlot>, ProjectionError> {
    plan_gradient_slot(ty, None, types, interner)
}

/// Classify one primal parameter's gradient slot with an explicit path selection.
///
/// An empty path names the record root; a selected subtree keeps its tensor leaves while
/// every other floating leaf becomes `nihil`.
///
/// # Errors
/// Refuses unknown, overlapping or nondifferentiable selectors, and a record whose shape
/// cannot be planned.
pub fn gradient_slot_with_selection(
    ty: TypeId,
    paths: &[FieldPath],
    types: &mut TypeTable,
    interner: &Interner,
) -> Result<Option<GradientSlot>, ProjectionError> {
    plan_gradient_slot(ty, Some(paths), types, interner)
}

/// The slot type one primal parameter contributes, planning the default selection.
///
/// `Ok(None)` for a parameter with no slot, `Ok(Some(ty))` for a tensor parameter and for a
/// record parameter's planned `gradient_type`.
///
/// # Errors
/// Returns the [`gradient_slot`] refusal, including `record_gradient_sparse_unsettled`.
///
/// # Panics
/// Panics for a handle outside `types`; alias chains must terminate.
pub fn gradient_slot_type(
    ty: TypeId,
    types: &mut TypeTable,
    interner: &Interner,
) -> Result<Option<TypeId>, ProjectionError> {
    Ok(gradient_slot(ty, types, interner)?.map(|slot| match slot {
        GradientSlot::Tensor(ty) => ty,
        GradientSlot::Record { gradient, .. } => gradient,
    }))
}

/// [`gradient_slot_type`] without interning the planned record gradient.
///
/// For phases that hold an immutable type table, after the signature planner interned the
/// record gradient: a record slot reports its existing `gradient_type`, and `Ok(None)` means
/// either no slot or a record gradient the planner has not interned.
///
/// # Errors
/// Returns the planning refusal, including `record_gradient_sparse_unsettled`.
///
/// # Panics
/// Panics for a handle outside `types`; alias chains must terminate.
pub fn gradient_slot_type_existing(
    ty: TypeId,
    types: &TypeTable,
    interner: &Interner,
) -> Result<Option<TypeId>, ProjectionError> {
    let (_, payload) = types.peel_access_marker(ty);
    if matches!(types.get(payload), Type::Tensor(_, _)) {
        return Ok(Some(ty));
    }
    if !matches!(types.get(payload), Type::Record(_)) {
        return Ok(None);
    }
    refuse_sparse_leaf(payload, types, interner)?;
    let schema = RecordLeafSchema::extract(DefId::INVALID, payload, types, interner)?;
    let selected = match schema.select(&[Vec::new()], types) {
        Ok(all) => all,
        // A record with no floating leaf selects nothing at all.
        Err(ProjectionError::NonDifferentiable { .. }) => schema.select(&[], types)?,
        Err(other) => return Err(other),
    };
    selected.find_gradient_type(types)
}

/// Classify a record slot from the explicit projection that selected its leaves.
///
/// This AIR-facing form needs no interner because the projection retains the schema from
/// which it was selected. The projection must be built from this parameter's record type.
pub fn gradient_slot_for_projection(
    ty: TypeId,
    selection: &RecordProjection,
    types: &TypeTable,
) -> Result<Option<GradientSlot>, ProjectionError> {
    let (_, payload) = types.peel_access_marker(ty);
    if !matches!(types.get(payload), Type::Record(_)) {
        return Ok(None);
    }
    let schema = selection.schema();
    let plan = gradient_plan(schema, selection, types)?;
    let Some(gradient) = selection.find_gradient_type(types)? else {
        return Ok(None);
    };
    Ok(Some(GradientSlot::Record { gradient, plan }))
}

fn plan_gradient_slot(
    ty: TypeId,
    selection: Option<&[FieldPath]>,
    types: &mut TypeTable,
    interner: &Interner,
) -> Result<Option<GradientSlot>, ProjectionError> {
    let (_, payload) = types.peel_access_marker(ty);
    if matches!(types.get(payload), Type::Tensor(_, _)) {
        return Ok(Some(GradientSlot::Tensor(ty)));
    }
    if !matches!(types.get(payload), Type::Record(_)) {
        return Ok(None);
    }
    refuse_sparse_leaf(payload, types, interner)?;
    // The plan describes slot structure, not a source parameter identity; the schema
    // visit still needs a root handle, and this query carries none.
    let schema = RecordLeafSchema::extract(DefId::INVALID, payload, types, interner)?;
    let selected = match selection {
        Some(paths) => schema.select(paths, types)?,
        None => match schema.select(&[Vec::new()], types) {
            Ok(all) => all,
            // A record with no floating leaf selects nothing at all.
            Err(ProjectionError::NonDifferentiable { .. }) => schema.select(&[], types)?,
            Err(other) => return Err(other),
        },
    };
    let plan = gradient_plan(&schema, &selected, types)?;
    let gradient = schema.gradient_type(&selected, types)?;
    Ok(Some(GradientSlot::Record { gradient, plan }))
}

fn gradient_plan(
    schema: &RecordLeafSchema,
    selected: &RecordProjection,
    types: &TypeTable,
) -> Result<GradientPlan, ProjectionError> {
    let mut plan = GradientPlan::default();
    for leaf in schema.leaves() {
        let path = leaf.key.path.clone();
        if leaf.is_floating(types)? {
            if selected
                .leaves()
                .iter()
                .any(|selection| selection.key.path == path)
            {
                plan.selected.push(path);
            } else {
                plan.frozen.push(path);
            }
        } else {
            plan.forwarded.push(path);
        }
    }
    Ok(plan)
}
