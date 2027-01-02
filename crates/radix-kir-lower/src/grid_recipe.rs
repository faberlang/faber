//! Grid reduce: a kernel's emitted body to its operands, and the lowering of
//! its plan to the [`crate::grid_reduce`] program.
//!
//! The forms are the ones the language writes most often: one
//! `reduce via sum | product | max | min | argmax | argmin from <tensor> ...
//! { return <term> }`
//! stored to one constant index of the output tensor, whose term is the
//! source element or a helper that computes on it (branches, arithmetic and
//! calls to other helpers; no captures, no faults); an argmax or argmin is the
//! index of its winner, so its source is rank one; and the same reduction
//! `per [key...]` into a tensor of buckets (sum, product, and float or integer
//! extrema), whose keys are
//! proven to land in their bucket extent. On the CPU a whole grouped result may also be copied
//! to a mutable output, a proven coordinate quotient can select a bucket, and a
//! key that captures the kernel's read-only tensors and scalars computes at
//! run time, its value checked against its bucket extent (a key outside it
//! faults, like an index outside its bucket tensor). An `all` or `any`
//! is a whole-tensor quantifier over a boolean source or boolean term, folded natively as
//! `FoldOp::All`/`FoldOp::Any` (ungrouped only). The body must be exactly that: the
//! extent and `coalesce` temps, the reduction call, optionally the i32
//! conversion of an arg coordinate, the store of its result (or its return),
//! and the return. A term may capture the kernel's tensors and scalars (an
//! ungrouped reduction), and may then fault: its stage has the fault record.
//! A count term is lowered as the indicator `term ? 1 : 0` and summed. A
//! `d64` reduction folds its `i64` mantissa: an exact maximum or minimum
//! (every operand has the same scale), and a sum, which the grid-reduce
//! builder folds as two mantissa words so cancellation stays exact, while a
//! product, an arg extremum and a grouped reduction are refused by name until
//! their exact `d64` forms exist. Other
//! forms (a grouped arg extremum, a grouped term with captures, a reduction
//! inside a larger body) keep their existing body and are refused by name as
//! [`LowerError::NotYet`].
//! Static exact retained-coordinate prefixes are recorded as contiguous-row
//! proofs for later use; they do not change the selected reduction recipe.
//!
//! An empty source is not launched: the dispatcher answers recognized ungrouped forms from their
//! identity or `coalesce` value, and refuses grouped forms without an empty-source fact.

use crate::CollectionKernelPlan;
use crate::KernelEmission;
use crate::LowerError;
use crate::grid_reduce::{
    GridCombine, GridReduceSpec, TERM_VAR_BASE, TermCapture, TermStage, build,
};
use crate::lane::ReduceValue;
use crate::lane::{CapturedKind, captured_kind};
use crate::product_recipe::{Slot, slot_of_operand, slot_of_place};
use crate::recipes::{buffer_name, recipe_name};
use crate::scan::{KEY_VAR_BASE, KEY_VAR_SPAN, KeyAxis, ScanGroup};

#[path = "grid_precondition.rs"]
pub mod precondition;
pub use precondition::{GridPrecondExpr, GridPrecondition, PrecondLogicOp};
use radix_kir::ir::{Constant, FaultRecord, StorePolicy};
use radix_kir::{
    Determinism, Expr, FAULT_FATAL_BOUNDS, FoldOp, KernelTier, Program, ScalarType, Size, Stmt,
    Target, TargetKind, VarId,
};
use radix_mir::{
    MirConstant, MirConversionFlavor, MirFilumForm, MirFunction, MirIntrinsic,
    MirKernelResourceAccess, MirKernelResourceKind, MirLocalId, MirOperand, MirPlace, MirPlaceBase,
    MirProjection, MirReduceOp, MirRuntimeCall, MirStatementKind, MirTerminatorKind,
    MirValidationContext, MirValueKind,
};
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// Follow plain temp/local copies to a recipe result, returning each binding traversed.
///
/// A missing source, projected place, or cycle is not an alias path.
pub(crate) fn alias_chain(
    operand: &MirOperand,
    destination: &MirPlace,
    aliases: &BTreeMap<Slot, MirOperand>,
) -> Option<BTreeSet<Slot>> {
    let mut current = operand;
    let mut followed = BTreeSet::new();
    loop {
        if matches!(
            current,
            MirOperand::Temp(temp)
                if matches!(destination, MirPlace { base: MirPlaceBase::Temp(d), projections } if d == temp && projections.is_empty())
        ) || matches!(current, MirOperand::Place(place) if place == destination)
        {
            return Some(followed);
        }
        let slot = slot_of_operand(current)?;
        if !followed.insert(slot) {
            return None;
        }
        current = aliases.get(&slot)?;
    }
}

pub(crate) fn refuse(recipe: &'static str) -> LowerError {
    LowerError::NotYet { recipe }
}

pub(crate) fn shape(reason: &'static str) -> LowerError {
    LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    }
}

/// An arg coordinate may cross the grid-reduction seam through one plain i32 conversion.
fn is_i32_arg_conversion(
    op: MirReduceOp,
    grouped: bool,
    reduction_result: radix_mir::MirType,
    conversion_call: &MirRuntimeCall,
    context: &MirValidationContext<'_>,
) -> bool {
    let MirIntrinsic::Convert(conversion) = &conversion_call.intrinsic else {
        return false;
    };
    !grouped
        && matches!(op, MirReduceOp::ArgMax | MirReduceOp::ArgMin)
        && matches!(
            conversion.flavor,
            MirConversionFlavor::Cast | MirConversionFlavor::Runtime
        )
        && conversion.source_ty == reduction_result
        && conversion.target_ty == conversion_call.return_ty
        && conversion.store.is_none()
        && conversion.params.is_empty()
        && conversion.recovery.is_none()
        && conversion.recovery_block.is_none()
        && conversion.struct_defaults.is_empty()
        && matches!(conversion_call.args.as_slice(), [_])
        && matches!(
            captured_kind(context, conversion.source_ty),
            Ok(CapturedKind::Scalar(
                ScalarType::I32 | ScalarType::I64 | ScalarType::U32 | ScalarType::U64
            ))
        )
        && matches!(
            captured_kind(context, conversion.target_ty),
            Ok(CapturedKind::Scalar(ScalarType::I32))
        )
}

/// A term that computes, lowered: what the spec carries, minus the types only
/// the dispatcher knows.
#[derive(Debug, Clone, PartialEq)]
pub struct GridTerm {
    pub stage: TermStage,
}

/// The output index a reduction stores its result at, by the kernel's operands.
#[derive(Debug, Clone, PartialEq)]
pub enum OutOperand {
    /// A constant index, in range.
    Const(u64),
    /// A scalar parameter of the kernel, by MIR binding. Unless `proven`, it is
    /// checked against `count`, the output's cell count.
    Param {
        binding: u32,
        proven: bool,
        count: Size,
    },
    /// The result is written to the program-owned fold scratch.
    Scratch,
}

/// The recognized whole-body form or a reduction followed by lane body work.
#[derive(Debug, Clone, PartialEq)]
pub enum GridForm {
    Whole(GridOperands),
    Tail {
        operands: GridOperands,
        at: (usize, usize),
        destination: MirPlace,
    },
}

/// The `(slot, (tensor local, axis))` bindings a body makes from
/// `TensorExtent` values, keyed by the slot each binding writes. `output`
/// names the local whose binding is the kernel's result store rather than an
/// extent binding; `fail` names the error for a binding that is not a whole
/// slot. A binding of a non-local tensor is skipped: no call is ever checked
/// against it.
pub(crate) use radix_kir_builders::helpers::{
    binding_slot, bound_extents, constant_capture_expr, extents_are_the_sources, operand_local,
};

/// The operand bindings of a grid-reduce kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct GridOperands {
    /// Proven contiguous rows selected by an exact retained coordinate prefix.
    pub retained_prefix: Option<RetainedPrefix>,
    /// Concrete source axis extents when statically known.
    pub source_dims: Option<Vec<u64>>,
    /// Whether this reduction requires a defined combination order.
    pub ordered: bool,
    /// The term, when it computes on its element.
    pub term: Option<GridTerm>,
    /// The source reduction omitted a term helper and directly uses the binder.
    pub declared_body: bool,
    /// The bucket keys, when the reduction is grouped: the output is the
    /// tensor of buckets and `out_index` is unused.
    pub group: Option<ScanGroup>,
    /// Constant fallback for an empty grouped extremum bucket.
    pub group_empty: Option<f64>,
    /// What the group keys capture from the kernel (read-only), bound to every
    /// stage that computes a bucket. Shared by all axes: the group expression
    /// captures once and repeats per key.
    pub group_captures: Vec<TermCapture>,
    /// A quotient key proven from a concrete source shape (CPU only).
    pub cpu_only_group_key: bool,
    /// The whole grouped result is copied to a mutable output (CPU only).
    pub cpu_only_group_copy: bool,
    /// The reduced tensor's binding, absent for a virtual domain.
    pub source: Option<u32>,
    /// The reduced tensor holds packable record elements read as a packed byte
    /// buffer (`ElemType::Packed { bits: 8, block: 1 }`) via a scalar `i64`
    /// member projection term.
    pub input_record: bool,
    /// Source-free term and membership over virtual coordinates.
    pub virtual_domain: Option<crate::grid_reduce::VirtualDomain>,
    /// The output tensor's binding.
    pub output: u32,
    pub op: MirReduceOp,
    /// Where the result is stored in the output.
    pub out_index: OutOperand,
    /// How the output tensor's cells take an integer that does not fit them.
    pub output_policy: StorePolicy,
    /// The family of the folded value: a plain number or the stored decimal
    /// `d64`, from the MIR term's type.
    pub value: ReduceValue,
    /// The source's rank.
    pub rank: u8,
    /// How an arg extremum's winner reaches the output: the flat source index, or the winner's
    /// row-major coordinates for a rank-r source whose result is the r-coordinate tuple.
    pub arg_coords: crate::grid_reduce::ArgCoords,
    /// Checked leading preconditions executed in source order before reduction writes.
    pub preconditions: Vec<GridPrecondition>,
}

/// Static shape proof for a grouped reduction; does not select a lowering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetainedPrefix {
    pub dims: Vec<u64>,
    pub retained: usize,
    pub rows: u64,
    pub width: u64,
}

/// Where a statement that only binds a constant or an extent writes: a whole
/// temp or local that is not the output. A write into a part of a tensor, or
/// into the output, is real work the reduction does not carry, so it is not
/// one of these bindings.

/// Whether a value is data the fold carries: a source extent, a constant, or a
/// whole-slot copy of one bound earlier. A typed local of a float literal is
/// the last form: the literal lands in a typed temp and the local copies it.
fn carries_fold_data(value: &MirValueKind, data: &BTreeSet<Slot>) -> bool {
    match value {
        MirValueKind::TensorExtent { .. } => true,
        MirValueKind::Operand(MirOperand::Constant(_)) => true,
        MirValueKind::Operand(operand) => {
            slot_of_operand(operand).is_some_and(|slot| data.contains(&slot))
        }
        _ => false,
    }
}

/// Whether a conversion's destination is exactly one indexed cell of the output tensor.
fn conversion_output_cell(place: &MirPlace, output: Option<MirLocalId>) -> bool {
    !place.projections.is_empty()
        && output.is_some_and(|local| place.base == MirPlaceBase::Local(local))
        && matches!(
            place.projections.as_slice(),
            [MirProjection::Index(_) | MirProjection::ProvenIndex(_)]
        )
}

/// Where a reduction stores its result: the output cell `place` names, or
/// `None` when the place is not the output tensor.
pub(crate) fn output_index_from_place(
    emission: &KernelEmission,
    context: &MirValidationContext<'_>,
    output: &radix_mir::MirKernelResource,
    place: &MirPlace,
    constants: &BTreeMap<Slot, i64>,
    output_local: MirLocalId,
) -> Result<Option<OutOperand>, LowerError> {
    let MirPlace {
        base: MirPlaceBase::Local(local),
        projections,
    } = place
    else {
        return Ok(None);
    };
    if *local != output_local {
        return Ok(None);
    }
    let signature = &emission.signature;
    // An index that is an integer constant, or a slot bound to one.
    let constant_index = |operand: &MirOperand| match operand {
        MirOperand::Constant(MirConstant::Int(index)) => Some(*index),
        other => slot_of_operand(other).and_then(|slot| constants.get(&slot).copied()),
    };
    let index = match projections.as_slice() {
        [MirProjection::ProvenIndex(index)] if constant_index(index).is_some() => {
            OutOperand::Const(
                u64::try_from(constant_index(index).unwrap_or(-1))
                    .map_err(|_| shape("a negative output index"))?,
            )
        }
        // The store has no bounds check on a GPU. An index the checker did not
        // prove stays only when the output's literal cell count proves it;
        // otherwise it is refused by name, not left to the old body, which
        // stores it just as unchecked.
        [MirProjection::Index(index)] if constant_index(index).is_some() => {
            let index = u64::try_from(constant_index(index).unwrap_or(-1))
                .map_err(|_| shape("a negative output index"))?;
            let cells = output.element_count;
            if cells == radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT || index >= cells {
                return Err(shape(
                    "a grid reduction stored at a constant index not proven in range",
                ));
            }
            OutOperand::Const(index)
        }
        // An index the call passes in a scalar parameter.
        [MirProjection::Index(index) | MirProjection::ProvenIndex(index)] => {
            let proven = matches!(projections.as_slice(), [MirProjection::ProvenIndex(_)]);
            let param = operand_local(index)
                .and_then(|local| emission.function.params.iter().find(|p| p.local == local))
                .ok_or(refuse("a grid reduction stored at a computed index"))?;
            if !matches!(
                captured_kind(context, param.ty),
                Ok(CapturedKind::Scalar(
                    ScalarType::I8
                        | ScalarType::I16
                        | ScalarType::I32
                        | ScalarType::I64
                        | ScalarType::U8
                        | ScalarType::U16
                        | ScalarType::U32
                        | ScalarType::U64
                ))
            ) {
                return Err(refuse("a grid reduction stored at a computed index"));
            }
            let resource = signature
                .resources_by_binding()
                .find(|resource| {
                    resource.kind == MirKernelResourceKind::StorageBuffer
                        && resource.source_local == operand_local(index)
                })
                .ok_or(shape("a store index that is not a kernel resource"))?;
            let count = tensor_count(emission, context, output)?;
            OutOperand::Param {
                binding: resource.binding,
                proven,
                count,
            }
        }
        _ => return Err(refuse("a grid reduction stored at a computed index")),
    };
    Ok(Some(index))
}

/// Whether the call's extent operands are the source's own: each the extent of
/// its axis of the local `source` that the body bound, or, for a source of
/// literal shape, integer constants whose product is its `count` of cells.
/// `axis_base` and `extent_count` select the contiguous source axes being folded;
/// `count` must describe that selection, not the entire source.

/// Whether `source` names a direct storage-buffer resource whose element type
/// is a nominal record. Non-record sources return `Ok(None)`; nominal records
/// with unsupported layouts return the lane kernel's named layout refusal.
fn record_source_resource<'a>(
    source: &MirOperand,
    emission: &'a KernelEmission,
    context: &MirValidationContext<'_>,
) -> Result<Option<&'a radix_mir::MirKernelResource>, LowerError> {
    let MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(local),
        projections,
    }) = source
    else {
        return Ok(None);
    };
    if !projections.is_empty() {
        return Ok(None);
    }
    let Some(resource) = std::iter::once(&emission.signature.input)
        .chain(&emission.signature.extra_inputs)
        .find(|r| {
            r.kind == MirKernelResourceKind::StorageBuffer
                && r.source_local == Some(*local)
                && r.class_origin.is_none()
        })
    else {
        return Ok(None);
    };
    if crate::lane::check_record_element(context, resource.element_ty)? {
        Ok(Some(resource))
    } else {
        Ok(None)
    }
}

/// Whether `helper` is a capture-free projection of one scalar `i64` field
/// from its trailing record-row parameter, optionally forwarded through plain
/// whole-slot temp/local copies.
fn is_scalar_i64_record_projection(
    helper: &MirFunction,
    rank: u8,
    context: &MirValidationContext<'_>,
) -> bool {
    let types = context.types.as_table();
    let mut ret = helper.return_ty.semantic_id();
    while let radix_types::Type::Alias(_, inner) = types.get(ret) {
        ret = *inner;
    }
    let exact_i64 = matches!(
        types.get(ret),
        radix_types::Type::Primitive(radix_types::Primitive::Int | radix_types::Primitive::Signed)
            | radix_types::Type::SizedNumeric(
                radix_types::Primitive::Int,
                radix_types::NumericWidth::I64
            )
    );
    if !exact_i64 || helper.params.len() != usize::from(rank) + 1 {
        return false;
    }
    let Some(row_local) = helper.params.last().map(|param| param.local) else {
        return false;
    };
    let [block] = helper.blocks.as_slice() else {
        return false;
    };
    let MirTerminatorKind::Return(Some(returned)) = &block.terminator.kind else {
        return false;
    };
    let mut copies: BTreeMap<Slot, MirOperand> = BTreeMap::new();
    for statement in &block.statements {
        let MirStatementKind::Assign { place, value } = &statement.kind else {
            return false;
        };
        let MirValueKind::Operand(operand) = &value.kind else {
            return false;
        };
        let Some(slot) = slot_of_place(place) else {
            return false;
        };
        if copies.insert(slot, operand.clone()).is_some() {
            return false;
        }
    }
    let mut current = returned;
    let mut seen = BTreeSet::new();
    loop {
        if let MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(local),
            projections,
        }) = current
            && *local == row_local
            && matches!(projections.as_slice(), [MirProjection::Field(_)])
        {
            return true;
        }
        let Some(slot) = slot_of_operand(current) else {
            return false;
        };
        if !seen.insert(slot) {
            return false;
        }
        let Some(next) = copies.get(&slot) else {
            return false;
        };
        current = next;
    }
}

/// Whether `function` is a reduction term that returns its source element:
/// the last parameter (after the coordinates), returned from the one block
/// directly or through a forward def-before-use copy chain of matching type.
pub(crate) fn returns_its_element(function: &MirFunction, rank: u8) -> bool {
    let [block] = function.blocks.as_slice() else {
        return false;
    };
    let Some(element) = function.params.last() else {
        return false;
    };
    if function.params.len() != usize::from(rank) + 1 || function.return_ty != element.ty {
        return false;
    }
    let MirTerminatorKind::Return(Some(returned)) = &block.terminator.kind else {
        return false;
    };
    let slot_ty = |slot| match slot {
        Slot::Temp(id) => function.temps.iter().find(|t| t.id == id).map(|t| t.ty),
        Slot::Local(id) => function.locals.iter().find(|l| l.id == id).map(|l| l.ty),
    };
    let mut written = BTreeSet::new();
    let mut current = Slot::Local(element.local);
    for statement in &block.statements {
        let MirStatementKind::Assign { place, value } = &statement.kind else {
            return false;
        };
        let MirValueKind::Operand(operand) = &value.kind else {
            return false;
        };
        if value.ty != element.ty || slot_of_operand(operand) != Some(current) {
            return false;
        }
        let Some(dest) = slot_of_place(place) else {
            return false;
        };
        if function
            .params
            .iter()
            .any(|param| Slot::Local(param.local) == dest)
            || slot_ty(dest) != Some(element.ty)
            || !written.insert(dest)
        {
            return false;
        }
        current = dest;
    }
    slot_of_operand(returned) == Some(current)
}

/// The cell count of `resource`, as a size: the declared literal, or the
/// product of its run-time extents. KIR binds the extent of any axis of a bound
/// tensor from the call's shapes, so every axis counts, whether or not MIR
/// declared a resource for it.
///
/// # Errors
/// [`LowerError::Unsupported`] for a shape whose axes cannot be counted.
fn tensor_count(
    emission: &KernelEmission,
    context: &MirValidationContext<'_>,
    resource: &radix_mir::MirKernelResource,
) -> Result<Size, LowerError> {
    if resource.element_count != radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT {
        return Ok(Size::lit(resource.element_count));
    }
    let name = buffer_name(resource.binding);
    let rank = crate::lane::tensor_rank(&emission.function, context, resource.source_local)?;
    (0..rank)
        .map(|axis| Size::extent(&name, axis))
        .reduce(Size::times)
        .ok_or(shape("a tensor of rank zero"))
}

/// Tensor fields read through one captured class parameter in a term helper.
fn captured_fields(
    helper: &MirFunction,
    local: MirLocalId,
) -> Option<HashSet<radix_lexer::Symbol>> {
    use radix_mir::visit::MirVisitor;
    struct Fields {
        local: MirLocalId,
        fields: HashSet<radix_lexer::Symbol>,
        whole: bool,
    }
    impl MirVisitor for Fields {
        fn visit_place(&mut self, place: &MirPlace) {
            if place.base == MirPlaceBase::Local(self.local) {
                if let Some(MirProjection::Field(field)) = place.projections.first() {
                    self.fields.insert(*field);
                } else {
                    self.whole = true;
                }
            }
            radix_mir::visit::walk_place(self, place);
        }
    }
    let mut visitor = Fields {
        local,
        fields: HashSet::new(),
        whole: false,
    };
    visitor.visit_function(helper);
    (!visitor.whole).then_some(visitor.fields)
}

/// The kernel parameters a term captures, which lead the helper's parameters:
/// what the terms stage binds for each, and the argument the helper is
/// lowered over. A captured tensor is read-only and must be a resource of the
/// kernel; its cell count is the declared one, or the product of its run-time
/// extents.
pub(crate) fn lower_captures(
    helper: &MirFunction,
    captured: &[MirOperand],
    emission: &KernelEmission,
    context: &MirValidationContext<'_>,
) -> Result<(Vec<TermCapture>, Vec<crate::lane::TermParam>), LowerError> {
    let signature = &emission.signature;
    let mut captures = Vec::with_capacity(captured.len());
    let mut args = Vec::with_capacity(captured.len());
    for (operand, param) in captured.iter().zip(&helper.params) {
        if let MirOperand::Constant(constant) = operand {
            let CapturedKind::Scalar(ty) = captured_kind(context, param.ty).map_err(|_| {
                refuse("a grid reduction term capturing a value of a type KIR does not take")
            })?
            else {
                return Err(shape("a captured constant that is not a scalar"));
            };
            let (expr, scalar) = constant_capture_expr(constant, ty)?;
            args.push(crate::lane::TermParam::Scalar {
                expr,
                scalar: Some(scalar),
            });
            continue;
        }
        let local = operand_local(operand)
            .ok_or(shape("a captured operand that is not a kernel parameter"))?;
        // A class parameter's tensor fields are separate ABI resources. Bind
        // each field to the helper's class parameter instead of treating the
        // containing class as a scalar capture.
        let fields: Vec<_> = signature
            .resources_by_binding()
            .filter(|resource| {
                resource.source_local == Some(local)
                    && resource.kind == MirKernelResourceKind::StorageBuffer
                    && resource.source_field().is_some()
            })
            .collect();
        if !fields.is_empty()
            && captured_kind(context, param.ty).is_err()
            && let Some(used) = captured_fields(helper, param.local)
        {
            let needs_record = used.iter().any(|field| {
                !fields
                    .iter()
                    .any(|resource| resource.source_field() == Some(*field))
            });
            let record = if needs_record {
                let resource = signature
                    .resources_by_binding()
                    .find(|resource| {
                        resource.source_local == Some(local)
                            && matches!(resource.kind, MirKernelResourceKind::StructParam { .. })
                    })
                    .ok_or(refuse(
                        "a grid reduction term capturing an unbound class field",
                    ))?;
                let (param, record) = crate::lane::record_param(context, resource)?;
                let radix_kir::Param::Scalar {
                    name,
                    ty: radix_kir::Type::Record(ty),
                    ..
                } = param
                else {
                    return Err(shape("a record parameter that is not a record"));
                };
                captures.push(TermCapture::Record { name, record: ty });
                Some(record)
            } else {
                None
            };
            let mut field_args = Vec::with_capacity(used.len());
            for resource in fields.into_iter().filter(|resource| {
                resource
                    .source_field()
                    .is_some_and(|field| used.contains(&field))
            }) {
                if resource.access != MirKernelResourceAccess::Read {
                    return Err(refuse(
                        "a grid reduction term capturing a tensor the kernel writes",
                    ));
                }
                let field = resource
                    .source_field()
                    .ok_or(shape("a tensor field without a field name"))?;
                let ty = radix_mir::class_param::resource_tensor_type(
                    Some(local),
                    Some(field),
                    &emission.function,
                    context,
                )
                .ok_or(shape("a tensor field without a type"))?;
                let CapturedKind::Tensor(elem) = captured_kind(context, ty).map_err(|_| {
                    refuse("a grid reduction term capturing a tensor field KIR does not take")
                })?
                else {
                    return Err(shape("a tensor field that is not a tensor"));
                };
                let rank = crate::lane::tensor_field_rank(
                    &emission.function,
                    context,
                    Some(local),
                    Some(field),
                )?;
                let axes: Vec<u8> = (0..rank).collect();
                let name = buffer_name(resource.binding);
                let static_count = (resource.element_count
                    != radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT)
                    .then_some(resource.element_count);
                let static_extents = crate::lane::tensor_static_extents(
                    &emission.function,
                    context,
                    Some(local),
                    Some(field),
                );
                let count = if let Some(count) = static_count {
                    Expr::Const(radix_kir::ir::Constant::Int {
                        ty: ScalarType::I64,
                        value: i128::from(count),
                    })
                } else {
                    axes.iter()
                        .map(|axis| {
                            radix_kir::build::expr::convert(
                                radix_kir::build::expr::extent_of(&name, *axis),
                                ScalarType::I64,
                            )
                        })
                        .reduce(radix_kir::build::expr::mul)
                        .ok_or(shape("a captured tensor of rank zero"))?
                };
                captures.push(TermCapture::Tensor {
                    name: name.clone(),
                    elem,
                    axes: axes.clone(),
                    static_count,
                    static_extents,
                });
                field_args.push((field, name, ty, count, axes));
            }
            args.push(crate::lane::TermParam::TensorFields(record, field_args));
            continue;
        }
        let resource = signature
            .resources_by_binding()
            .find(|resource| {
                matches!(
                    resource.kind,
                    MirKernelResourceKind::StorageBuffer
                        | MirKernelResourceKind::StructParam { .. }
                ) && resource.source_local == Some(local)
            })
            .ok_or(shape("a captured operand that is not a kernel resource"))?;
        let name = buffer_name(resource.binding);
        // A record is one packed parameter of the terms stage, read by field.
        if matches!(resource.kind, MirKernelResourceKind::StructParam { .. }) {
            let (
                radix_kir::Param::Scalar {
                    ty: radix_kir::Type::Record(record),
                    ..
                },
                record_param,
            ) = crate::lane::record_param(context, resource).map_err(|_| {
                refuse("a grid reduction term capturing a record KIR does not take")
            })?
            else {
                return Err(shape("a record parameter that is not a record"));
            };
            captures.push(TermCapture::Record { name, record });
            args.push(crate::lane::TermParam::Record(record_param));
            continue;
        }
        match captured_kind(context, param.ty).map_err(|_| {
            refuse("a grid reduction term capturing a value of a type KIR does not take")
        })? {
            CapturedKind::Scalar(ty) => {
                captures.push(TermCapture::Scalar {
                    name: name.clone(),
                    ty,
                });
                args.push(crate::lane::TermParam::Scalar {
                    expr: radix_kir::build::expr::scalar_of(&name),
                    scalar: Some(ty),
                });
            }
            CapturedKind::Tensor(elem) => {
                if resource.access != MirKernelResourceAccess::Read {
                    return Err(refuse(
                        "a grid reduction term capturing a tensor the kernel writes",
                    ));
                }
                // KIR binds the extent of every axis of a bound tensor from the
                // call's shapes, whether or not MIR declared a resource and
                // whether or not its count is known: a helper generic over the
                // shape reads those extents to linearize an index.
                let rank = crate::lane::tensor_rank(&emission.function, context, Some(local))?;
                let axes: Vec<u8> = (0..rank).collect();
                let static_count = (resource.element_count
                    != radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT)
                    .then_some(resource.element_count);
                let static_extents = crate::lane::tensor_static_extents(
                    &emission.function,
                    context,
                    Some(local),
                    None,
                );
                let count = if let Some(count) = static_count {
                    Expr::Const(radix_kir::ir::Constant::Int {
                        ty: ScalarType::I64,
                        value: i128::from(count),
                    })
                } else {
                    axes.iter()
                        .map(|axis| {
                            radix_kir::build::expr::convert(
                                radix_kir::build::expr::extent_of(&name, *axis),
                                ScalarType::I64,
                            )
                        })
                        .reduce(radix_kir::build::expr::mul)
                        .ok_or(shape("a captured tensor of rank zero"))?
                };
                args.push(crate::lane::TermParam::Tensor {
                    name: name.clone(),
                    count,
                    axes: axes.clone(),
                });
                captures.push(TermCapture::Tensor {
                    name,
                    elem,
                    axes,
                    static_count,
                    static_extents,
                });
            }
        }
    }
    Ok((captures, args))
}

/// A term helper that computes, lowered inline over the element's coordinates
/// and the element.
pub(crate) fn lower_term_helper(
    helper: &MirFunction,
    rank: u8,
    captured: &[MirOperand],
    emission: &KernelEmission,
    functions: &[MirFunction],
    context: &MirValidationContext<'_>,
    op: MirReduceOp,
) -> Result<GridTerm, LowerError> {
    lower_term_helper_at(
        helper,
        rank,
        captured,
        emission,
        functions,
        context,
        op,
        false,
        None,
        TERM_VAR_BASE,
    )
}

#[allow(clippy::too_many_arguments)]
fn lower_term_helper_at(
    helper: &MirFunction,
    rank: u8,
    captured: &[MirOperand],
    emission: &KernelEmission,
    functions: &[MirFunction],
    context: &MirValidationContext<'_>,
    op: MirReduceOp,
    virtual_input: bool,
    record_source: Option<(&str, radix_mir::MirType)>,
    local_base: u32,
) -> Result<GridTerm, LowerError> {
    let count_indicator = op == MirReduceOp::Count;
    if helper.params.len() != captured.len() + usize::from(rank) + 1 {
        return Err(shape(
            "a reduction term that does not take its captures, coordinates and element",
        ));
    }
    let (captures, mut args) = lower_captures(helper, captured, emission, context)?;
    let coords: Vec<VarId> = (0..u32::from(rank))
        .map(|axis| VarId(TERM_VAR_BASE + axis))
        .collect();
    let element = VarId(TERM_VAR_BASE + u32::from(rank));
    args.extend(coords.iter().map(|var| crate::lane::TermParam::Scalar {
        expr: Expr::Var(*var),
        scalar: Some(ScalarType::U64),
    }));
    // A vector element is one variable per lane, each its own cell of the
    // source; a record element passes the flat row index into `RecordCell`;
    // a scalar element is one variable.
    let element_ty = helper
        .params
        .last()
        .ok_or(shape("the term's element parameter is missing"))?
        .ty;
    let vector = if record_source.is_some() {
        None
    } else {
        crate::lane::vector_lanes(context, element_ty)
            .map_err(|_| refuse("a grid reduction over vectors of a lane type KIR does not take"))?
    };
    let element_lanes = vector.map_or(1, |(lanes, _)| lanes);
    match (record_source, vector) {
        (Some((buffer_name, record_ty)), _) => args.push(crate::lane::TermParam::RecordCell {
            buffer_name: buffer_name.to_owned(),
            element_ty: record_ty,
            row: Expr::Var(element),
            in_domain: true,
        }),
        (None, Some((lanes, scalar))) => args.push(crate::lane::TermParam::Vector(
            (0..u32::from(lanes))
                .map(|lane| (Expr::Var(VarId(element.0 + lane)), scalar))
                .collect(),
        )),
        (None, None) => args.push(crate::lane::TermParam::Scalar {
            expr: Expr::Var(element),
            scalar: None,
        }),
    }
    let term = crate::lane::lower_term(
        helper,
        functions,
        &emission.signature,
        context,
        args,
        true,
        local_base + u32::from(rank) + u32::from(element_lanes),
    )
    .map_err(|_| refuse("a grid reduction term the term lowering does not take"))?;
    if term.vars >= KEY_VAR_SPAN {
        return Err(refuse("a grid reduction term that is too large"));
    }
    let value_scalar = if count_indicator {
        if term.scalar != ScalarType::Bool {
            return Err(refuse("a grid count whose term is not boolean"));
        }
        if virtual_input {
            ScalarType::Bool
        } else {
            ScalarType::I64
        }
    } else if matches!(op, MirReduceOp::All | MirReduceOp::Any) {
        // A quantifier folds its boolean term natively; the count's integer
        // indicator select would sum what must conjugate and disjoin.
        if term.scalar != ScalarType::Bool {
            return Err(refuse("a grid all or any whose term is not boolean"));
        }
        ScalarType::Bool
    } else if record_source.is_some() {
        if term.scalar != ScalarType::I64 {
            return Err(refuse(
                "a record-element grid reduction term that is not a scalar i64",
            ));
        }
        ScalarType::I64
    } else {
        if !virtual_input && !matches!(term.scalar, ScalarType::F32 | ScalarType::F64) {
            return Err(refuse("a grid reduction term that is not a float"));
        }
        term.scalar
    };
    let value = if count_indicator && !virtual_input {
        radix_kir::build::expr::select(
            term.value,
            radix_kir::build::expr::lit_int(ScalarType::I64, 1),
            radix_kir::build::expr::lit_int(ScalarType::I64, 0),
        )
    } else {
        term.value
    };
    let element_scalar = match vector {
        Some((_, scalar)) => scalar,
        None => term
            .params
            .get(captured.len() + usize::from(rank))
            .copied()
            .flatten()
            .ok_or(shape("the term's element parameter is missing"))?,
    };
    Ok(GridTerm {
        stage: TermStage {
            coords,
            element,
            element_scalar,
            element_lanes,
            block: term.block,
            value,
            value_scalar,
            captures,
        },
    })
}

/// Concrete source axes, used only to prove a coordinate key in range.
fn source_dimensions(
    emission: &KernelEmission,
    local: MirLocalId,
    context: &MirValidationContext<'_>,
) -> Option<Vec<u64>> {
    let types = context.types.as_table();
    let param = emission.function.params.iter().find(|p| p.local == local)?;
    let radix_types::Type::Tensor(_, shape) = types.get(param.ty.semantic_id()) else {
        return None;
    };
    let axes = match types.get_index(*shape) {
        radix_types::IndexExpr::Tuple(axes) => axes.as_slice(),
        _ => std::slice::from_ref(shape),
    };
    axes.iter()
        .map(|axis| {
            radix_types::evaluate_index_dimension(*axis, types)
                .ok()
                .flatten()
        })
        .collect()
}

/// A coordinate divided by a positive literal is a valid bucket key only if
/// the concrete source axis proves its largest coordinate remains in range.
fn quotient_key(
    function: &MirFunction,
    rank: u8,
    source_dims: Option<&[u64]>,
    extent: u64,
) -> Option<(usize, u64)> {
    let [block] = function.blocks.as_slice() else {
        return None;
    };
    let (copy, statement) = match block.statements.as_slice() {
        [statement] => (None, statement),
        [copy, statement] => (Some(copy), statement),
        _ => return None,
    };
    let MirStatementKind::Assign { place, value } = &statement.kind else {
        return None;
    };
    if !matches!(place.base, MirPlaceBase::Temp(_)) || !place.projections.is_empty() {
        return None;
    }
    let MirValueKind::Binary {
        op: radix_mir::MirBinOp::Div,
        lhs,
        rhs: MirOperand::Constant(MirConstant::Int(divisor)),
    } = &value.kind
    else {
        return None;
    };
    let divisor = u64::try_from(*divisor).ok().filter(|d| *d > 0)?;
    let axis = crate::scan::coordinate_axis_operand(function, rank, copy, lhs)?;
    let dim = *source_dims?.get(axis)?;
    if dim > (i64::MAX as u64) + 1 || (dim > 0 && (dim - 1) / divisor >= extent) {
        return None;
    }
    let MirTerminatorKind::Return(Some(returned)) = &block.terminator.kind else {
        return None;
    };
    let reads_result = match returned {
        MirOperand::Value(id) => *id == value.id,
        _ => slot_of_operand(returned) == slot_of_place(place) && slot_of_place(place).is_some(),
    };
    reads_result.then_some((axis, divisor))
}

/// A refined integer read may introduce one same-typed copy into a temporary.
/// Follow only that identity operation. The caller still needs the concrete
/// source dimension to prove that every coordinate fits the chosen bucket.
fn coordinate_key_axis(function: &MirFunction) -> Option<usize> {
    let [block] = function.blocks.as_slice() else {
        return None;
    };
    let MirTerminatorKind::Return(Some(returned)) = &block.terminator.kind else {
        return None;
    };
    let local = match block.statements.as_slice() {
        [] => operand_local(returned)?,
        [copy] => {
            let MirStatementKind::Assign { place, value } = &copy.kind else {
                return None;
            };
            let MirValueKind::Operand(source) = &value.kind else {
                return None;
            };
            let MirOperand::Temp(temp) = returned else {
                return None;
            };
            let slot = function.temps.iter().find(|slot| slot.id == *temp)?;
            if !place.projections.is_empty()
                || place.base != MirPlaceBase::Temp(*temp)
                || slot.ty != value.ty
                || value.ty != function.return_ty
            {
                return None;
            }
            operand_local(source)?
        }
        _ => return None,
    };
    function
        .params
        .iter()
        .position(|p| p.local == local && p.ty == function.return_ty)
}

/// Prove that each bucket names exactly one contiguous suffix of the source.
fn retained_prefix(
    dims: &[u64],
    group: &radix_mir::MirFilumGroupOp,
    keys: &[MirOperand],
    functions: &[MirFunction],
) -> Option<RetainedPrefix> {
    let retained = group.keys.len();
    if retained == 0
        || retained >= dims.len()
        || dims.contains(&0)
        || dims[..retained]
            .iter()
            .any(|dim| *dim > (i64::MAX as u64) + 1)
        || group.dimensions.as_slice() != &dims[..retained]
        || keys.len() != retained
    {
        return None;
    }
    for (axis, (key, operand)) in group.keys.iter().zip(keys).enumerate() {
        if key.captures != 0 {
            return None;
        }
        let MirOperand::Constant(MirConstant::Function(id)) = operand else {
            return None;
        };
        let function = functions.iter().find(|function| function.id == *id)?;
        if function.params.len() != dims.len() || coordinate_key_axis(function) != Some(axis) {
            return None;
        }
    }
    let rows = dims[..retained]
        .iter()
        .try_fold(1u64, |n, d| n.checked_mul(*d))?;
    let width = dims[retained..]
        .iter()
        .try_fold(1u64, |n, d| n.checked_mul(*d))?;
    rows.checked_mul(width)?;
    Some(RetainedPrefix {
        dims: dims.to_vec(),
        retained,
        rows,
        width,
    })
}

/// The bucket keys of a grouped reduction. A remainder, a proven quotient, or a bare
/// coordinate of a concretely bounded source axis must fit its bucket extent;
/// a key that captures kernel operands (CPU only) lowers its helper inline over
/// the captured parameters and its coordinates, and its value — run-time data —
/// is checked against its bucket extent at run time, faulting like an index
/// outside its bucket tensor when it does not land in it.
/// `keys` are the call's operands after the term: per key, its captures and
/// then its helper.
fn lower_group(
    group: &radix_mir::MirFilumGroupOp,
    mut keys: &[MirOperand],
    rank: u8,
    emission: &KernelEmission,
    functions: &[MirFunction],
    context: &MirValidationContext<'_>,
    source_dims: Option<&[u64]>,
    coordinate_keys: bool,
    cpu_quotient_keys: bool,
) -> Result<(ScanGroup, Vec<TermCapture>, bool), LowerError> {
    if group.keys.len() != group.dimensions.len() || group.keys.is_empty() {
        return Err(shape(
            "a grouped reduction whose keys and dimensions disagree",
        ));
    }
    let mut axes = Vec::with_capacity(group.keys.len());
    let mut captures = Vec::new();
    let mut cpu_only = false;
    for (index, (key, extent)) in group.keys.iter().zip(&group.dimensions).enumerate() {
        let capture_count =
            usize::try_from(key.captures).map_err(|_| shape("too many grouped key captures"))?;
        if keys.len() < capture_count + 1 {
            return Err(shape("a grouped reduction call with another operand list"));
        }
        let (captured, rest) = keys.split_at(capture_count);
        let [
            MirOperand::Constant(MirConstant::Function(helper)),
            rest @ ..,
        ] = rest
        else {
            return Err(shape("a grouped reduction call with another operand list"));
        };
        keys = rest;
        let function = functions
            .iter()
            .find(|function| function.id == *helper)
            .ok_or(shape("the reduction's key helper is not in the program"))?;
        if function.params.len() != capture_count + usize::from(rank) {
            return Err(shape(
                "a key helper that does not take one coordinate per axis",
            ));
        }
        let axis_index = u32::try_from(index).map_err(|_| shape("too many key axes"))?;
        let base = KEY_VAR_BASE + axis_index * KEY_VAR_SPAN;
        let coords: Vec<VarId> = (0..u32::from(rank)).map(|k| VarId(base + k)).collect();
        let value = if capture_count > 0 {
            // The captured operands repeat per axis (they come from the one
            // group expression); a differing axis is a shape error.
            let (key_captures, mut args) = lower_captures(function, captured, emission, context)?;
            if captures.is_empty() {
                captures = key_captures;
            } else if captures != key_captures {
                return Err(shape(
                    "a grouped reduction whose key axes capture other operands",
                ));
            }
            cpu_only = true;
            args.extend(coords.iter().map(|var| crate::lane::TermParam::Scalar {
                expr: Expr::Var(*var),
                scalar: Some(ScalarType::U64),
            }));
            let term = crate::lane::lower_term(
                function,
                functions,
                &emission.signature,
                context,
                args,
                true,
                base + u32::from(rank),
            )
            .map_err(|_| {
                refuse("a grouped grid reduction whose key the term lowering does not take")
            })?;
            if term
                .vars
                .checked_add(1)
                .is_none_or(|used| used >= KEY_VAR_SPAN.saturating_sub(u32::from(rank)))
            {
                return Err(refuse("a grouped grid reduction whose key is too large"));
            }
            if !matches!(
                term.scalar,
                ScalarType::I8
                    | ScalarType::I16
                    | ScalarType::I32
                    | ScalarType::I64
                    | ScalarType::U8
                    | ScalarType::U16
                    | ScalarType::U32
                    | ScalarType::U64
            ) {
                return Err(refuse(
                    "a grouped grid reduction whose key is not an integer",
                ));
            }
            let key_var = VarId(base + u32::from(rank) + term.vars);
            let key = Expr::Var(key_var);
            let out_of_bucket = radix_kir::build::expr::or(
                radix_kir::build::expr::lt(
                    key.clone(),
                    radix_kir::build::expr::lit_int(ScalarType::I64, 0),
                ),
                radix_kir::build::expr::ge(
                    key.clone(),
                    radix_kir::build::expr::lit_int(ScalarType::I64, i128::from(*extent)),
                ),
            );
            let mut block = term.block;
            block.push(Stmt::Let {
                var: key_var,
                value: radix_kir::build::expr::convert(term.value, ScalarType::I64),
            });
            block.push(Stmt::If {
                cond: out_of_bucket,
                then_block: vec![Stmt::Fault(FaultRecord {
                    code: FAULT_FATAL_BOUNDS,
                    detail: Some(key.clone()),
                })],
                else_block: Vec::new(),
            });
            axes.push(KeyAxis {
                min: 0,
                extent: *extent,
                value: key,
                coords,
                block,
            });
            continue;
        } else if let Some(remainder) = crate::scan::remainder_key(function, rank)
            .filter(|key| key.offset == 0 && key.modulus <= *extent)
        {
            remainder.value(&coords)
        } else if let Some((axis, divisor)) = cpu_quotient_keys
            .then(|| quotient_key(function, rank, source_dims, *extent))
            .flatten()
        {
            cpu_only = true;
            radix_kir::build::expr::convert(
                radix_kir::build::expr::div(
                    Expr::Var(coords[axis]),
                    radix_kir::build::expr::lit_u64(divisor),
                ),
                ScalarType::I64,
            )
        } else {
            // A bare coordinate is in range only when the input's concrete
            // axis extent fits this output bucket dimension.
            let Some(axis) = coordinate_key_axis(function).filter(|axis| {
                coordinate_keys
                    && source_dims
                        .and_then(|dims| dims.get(*axis))
                        .is_some_and(|dim| *dim <= *extent)
            }) else {
                return Err(refuse(
                    "a grouped grid reduction whose key is not proven to land in its bucket",
                ));
            };
            radix_kir::build::expr::convert(Expr::Var(coords[axis]), ScalarType::I64)
        };
        axes.push(KeyAxis {
            min: 0,
            extent: *extent,
            value,
            coords,
            block: Vec::new(),
        });
    }
    if !keys.is_empty() {
        return Err(shape("a grouped reduction call with another operand list"));
    }
    Ok((ScanGroup { axes }, captures, cpu_only))
}

/// The operand bindings of a grid-reduce kernel from the body and signature
/// it was emitted from. `functions` are the program's, to read the term and
/// the keys.
///
/// # Errors
///
/// [`LowerError::NotYet`] for a form outside the scope;
/// [`LowerError::Shape`] when the body or signature does not match the plan.
pub fn grid_operands(
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
    functions: &[MirFunction],
    context: &MirValidationContext<'_>,
) -> Result<GridOperands, LowerError> {
    // WHY: callers of this whole-form API keep the old fused refusal; tail analysis errors belong
    // only to `grid_form` and must not change their refusal classification.
    analyze_grid_operands(emission, plan, functions, context)
}

/// Analyze a grid reduction, preserving whole-form precedence over a tail.
pub fn grid_form(
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
    functions: &[MirFunction],
    context: &MirValidationContext<'_>,
) -> Result<GridForm, LowerError> {
    if let CollectionKernelPlan::DistributedSum(_) = plan {
        return crate::distributed_sum::distributed_form(emission, plan, functions, context);
    }
    match analyze_grid_operands(emission, plan, functions, context) {
        Ok(operands) => return Ok(GridForm::Whole(operands)),
        Err(LowerError::NotYet {
            recipe: "a grid reduction inside a larger kernel body",
        }) => {}
        Err(error) => return Err(error),
    }
    let refusal = refuse("a grid reduction inside a larger kernel body");
    let [block, ..] = emission.function.blocks.as_slice() else {
        return Err(refusal);
    };
    if block.id.0 != 0 {
        return Err(refusal);
    }
    let mut reduction = None;
    for (index, statement) in block.statements.iter().enumerate() {
        if let MirStatementKind::RuntimeCall {
            destination: Some(destination),
            call,
        } = &statement.kind
            && matches!(call.intrinsic, MirIntrinsic::ThreadReduce(ref op) if op.form == MirFilumForm::Grid)
            && reduction
                .replace((index, destination.clone(), statement.clone()))
                .is_some()
        {
            return Err(refusal);
        }
    }
    let Some((at, destination, reduce_statement)) = reduction else {
        return Err(refusal);
    };
    // Before the fold, only source extents and constants may be bound: a
    // `coalesce` identity of a maximum or minimum is a float constant, and a
    // typed local of one is a whole-slot copy of the constant's temp.
    let output_local = emission.signature.output.source_local;
    let mut data: BTreeSet<Slot> = BTreeSet::new();
    for statement in &block.statements[..at] {
        let slot = match &statement.kind {
            MirStatementKind::Assign { place, value } => {
                binding_slot(place, output_local).filter(|_| carries_fold_data(&value.kind, &data))
            }
            _ => None,
        };
        let Some(slot) = slot else {
            return Err(refusal);
        };
        data.insert(slot);
    }
    // A subsequent block is also a tail even when block zero has no statements after the call.
    if at + 1 == block.statements.len() && emission.function.blocks.len() == 1 {
        return Err(refusal);
    }
    if !matches!(
        destination.base,
        MirPlaceBase::Local(_) | MirPlaceBase::Temp(_)
    ) || !destination.projections.is_empty()
    {
        return Err(refusal);
    }
    if let MirStatementKind::RuntimeCall { call, .. } = &reduce_statement.kind
        && let MirIntrinsic::ThreadReduce(reduce) = &call.intrinsic
        && (reduce.group.is_some()
            || matches!(reduce.op, MirReduceOp::ArgMax | MirReduceOp::ArgMin))
    {
        return Err(refuse(
            "a grouped or arg grid reduction followed by more body",
        ));
    }
    let mut synthetic = emission.clone();
    let function = &mut synthetic.function;
    let source_block = &function.blocks[0];
    let mut statements = source_block.statements[..at].to_vec();
    statements.push(reduce_statement);
    function.blocks.truncate(1);
    function.blocks[0].statements = statements;
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(destination.clone())));
    let mut operands = analyze_grid_operands(&synthetic, plan, functions, context)?;
    operands.out_index = OutOperand::Scratch;
    Ok(GridForm::Tail {
        operands,
        at: (0, at),
        destination,
    })
}

#[allow(
    clippy::too_many_lines,
    reason = "one body taken apart, in the order it reads"
)]
fn analyze_grid_operands(
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
    functions: &[MirFunction],
    context: &MirValidationContext<'_>,
) -> Result<GridOperands, LowerError> {
    let CollectionKernelPlan::GridReduce {
        group_shape, rank, ..
    } = plan
    else {
        return Err(refuse(recipe_name(plan)));
    };
    let grouped = group_shape.is_some();
    let fused = || refuse("a grid reduction inside a larger kernel body");
    let [block] = emission.function.blocks.as_slice() else {
        return Err(fused());
    };
    // An ungrouped reduction returns a scalar or stores it. A grouped reduction
    // returns its tensor of buckets or copies the whole tensor to an output.
    let returned = match &block.terminator.kind {
        MirTerminatorKind::Return(None) => None,
        MirTerminatorKind::Return(Some(operand)) => Some(operand),
        _ => return Err(fused()),
    };
    // The body, taken apart: extents and the coalesce constant bound to
    // temps, the one reduction call, and the one store of its result. A
    // binding writes a whole temp or local; any other write of a constant is
    // work the reduction does not carry.
    let output_local = emission.signature.output.source_local;
    let extents = bound_extents(block.statements.iter(), output_local, fused)?;
    // The slots that hold fold data: extents and constants, including a typed
    // local that copies the constant's temp. They are not result aliases.
    let mut data: BTreeSet<Slot> = extents.keys().copied().collect();
    // The integer constants the body binds to a slot (a named constant such as
    // an index): the output index may be one.
    let mut constants: BTreeMap<Slot, i64> = BTreeMap::new();
    let mut float_constants: BTreeMap<Slot, f64> = BTreeMap::new();
    let mut call_constants = BTreeMap::new();
    let mut call_int_constants = BTreeMap::new();
    let mut call = None;
    let mut conversion = None;
    // MIR may bind the reduction/conversion result through plain temps or locals; only aliases
    // that are consumed by the final result path are accepted below.
    let mut aliases: BTreeMap<Slot, MirOperand> = BTreeMap::new();
    let mut store = None;
    let mut precond = precondition::PrecondTracker::default();
    for (stmt_index, statement) in block.statements.iter().enumerate() {
        let written = match &statement.kind {
            MirStatementKind::Assign { place, .. } => Some(place),
            MirStatementKind::RuntimeCall { destination, .. }
            | MirStatementKind::Call { destination, .. } => destination.as_ref(),
            MirStatementKind::Construct { destination, .. } => Some(destination),
        };
        precond.on_write(written, output_local, &fused)?;
        if let Some(slot) = written.and_then(|place| binding_slot(place, output_local)) {
            float_constants.remove(&slot);
        }
        match &statement.kind {
            MirStatementKind::Assign { place, value } => match &value.kind {
                // Extent bindings are collected ahead of the loop, by
                // `bound_extents`, which rejects the same forms.
                MirValueKind::TensorExtent { tensor, axis } => {
                    precond.record_extent(place, output_local, tensor, *axis);
                }
                MirValueKind::Operand(MirOperand::Constant(constant)) => {
                    let slot = binding_slot(place, output_local).ok_or_else(fused)?;
                    data.insert(slot);
                    precond.record_constant(stmt_index, place, value, output_local, constant);
                    if let MirConstant::Float(value) = constant {
                        float_constants.insert(slot, *value);
                    }
                    if let MirConstant::Int(value) = constant
                        && constants
                            .insert(slot, *value)
                            .is_some_and(|bound| bound != *value)
                    {
                        // A slot bound to two values is no constant.
                        return Err(fused());
                    }
                }
                MirValueKind::Unary {
                    op: radix_mir::MirUnOp::Neg,
                    operand,
                } => {
                    let value = slot_of_operand(operand)
                        .and_then(|slot| float_constants.get(&slot))
                        .copied()
                        .ok_or_else(fused)?;
                    let slot = binding_slot(place, output_local).ok_or_else(fused)?;
                    data.insert(slot);
                    float_constants.insert(slot, -value);
                }
                MirValueKind::Operand(operand)
                    if !grouped
                        || (matches!(place.base, MirPlaceBase::Local(local) if Some(local) == output_local)
                            && place.projections.is_empty()) =>
                {
                    if matches!(place.base, MirPlaceBase::Local(local) if Some(local) == output_local)
                    {
                        if store.replace((place, operand)).is_some() {
                            return Err(fused());
                        }
                    } else {
                        let slot = binding_slot(place, output_local).ok_or_else(fused)?;
                        if carries_fold_data(&value.kind, &data) {
                            data.insert(slot);
                        } else if aliases.insert(slot, operand.clone()).is_some() {
                            return Err(fused());
                        }
                    }
                }
                _ if grouped
                    && call.is_none()
                    && conversion.is_none()
                    && store.is_none()
                    && aliases.is_empty() =>
                {
                    if !precond
                        .try_record_assign(stmt_index, place, value, emission, context, &fused)?
                    {
                        return Err(fused());
                    }
                }
                _ => return Err(fused()),
            },
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call: runtime,
            } => match &runtime.intrinsic {
                MirIntrinsic::ThreadReduce(_) => {
                    call_constants.clone_from(&float_constants);
                    call_int_constants.clone_from(&constants);
                    if call.replace((destination, runtime)).is_some() {
                        return Err(fused());
                    }
                }
                MirIntrinsic::Convert(_) => {
                    if conversion.replace((destination, runtime)).is_some() {
                        return Err(fused());
                    }
                }
                _ => return Err(fused()),
            },
            MirStatementKind::RuntimeCall {
                destination: None,
                call: runtime,
            } if grouped
                && call.is_none()
                && conversion.is_none()
                && store.is_none()
                && aliases.is_empty()
                && matches!(runtime.intrinsic, MirIntrinsic::Assert) =>
            {
                precond.record_assert(stmt_index, runtime, emission, context, &fused)?;
            }
            _ => return Err(fused()),
        }
    }
    let (destination, call) = call.ok_or(shape("the kernel body holds no reduction"))?;
    let MirIntrinsic::ThreadReduce(reduce) = &call.intrinsic else {
        return Err(fused());
    };
    if reduce.form != MirFilumForm::Grid || reduce.group.is_some() != grouped {
        return Err(fused());
    }
    let op = match (reduce.op, grouped) {
        (MirReduceOp::Sum | MirReduceOp::Product | MirReduceOp::Max | MirReduceOp::Min, _)
        | (MirReduceOp::Count, false)
        | (MirReduceOp::All | MirReduceOp::Any, false)
        | (MirReduceOp::ArgMax | MirReduceOp::ArgMin, false) => reduce.op,
        (MirReduceOp::ArgMax | MirReduceOp::ArgMin, true)
            if reduce.virtual_domain.is_some() || !reduce.ordered =>
        {
            reduce.op
        }
        (MirReduceOp::ArgMax | MirReduceOp::ArgMin, true) => {
            return Err(refuse("a grouped grid reduction of an arg extremum"));
        }
        (MirReduceOp::Count, true) => return Err(refuse("a grouped grid count")),
        (MirReduceOp::All | MirReduceOp::Any, true) => {
            return Err(refuse("a grouped grid all or any"));
        }
    };
    if let Some(domain) = &reduce.virtual_domain {
        if !precond.is_empty() {
            return Err(fused());
        }
        if conversion.is_some() || !reduce.term_body.is_empty() {
            return Err(refuse("virtual grid reduction body"));
        }
        let captures = usize::try_from(
            reduce
                .term_captures
                .ok_or(shape("virtual term helper is missing"))?,
        )
        .map_err(|_| shape("too many virtual captures"))?;
        let predicate_captures = usize::try_from(domain.predicate_captures)
            .map_err(|_| shape("too many predicate captures"))?;
        let prefix = usize::from(domain.has_fallback);
        let group_count = reduce
            .group
            .as_ref()
            .map_or(Some(0usize), |group| {
                group.keys.iter().try_fold(0usize, |n, key| {
                    n.checked_add(usize::try_from(key.captures).ok()?.checked_add(1)?)
                })
            })
            .ok_or(shape("too many virtual group operands"))?;
        if call.args.len() != prefix + captures + group_count + predicate_captures + 2 {
            return Err(shape("virtual reduction helper operands"));
        }
        let MirOperand::Constant(MirConstant::Function(term_id)) = &call.args[prefix + captures]
        else {
            return Err(shape("virtual term helper is missing"));
        };
        let group_start = prefix + captures + 1;
        let predicate_start = group_start + group_count;
        let predicate_at = predicate_start + predicate_captures;
        let MirOperand::Constant(MirConstant::Function(predicate_id)) = &call.args[predicate_at]
        else {
            return Err(shape("virtual predicate helper is missing"));
        };
        let helper = |id| {
            functions
                .iter()
                .find(|function| function.id == id)
                .ok_or(shape("virtual reduction helper is not in the program"))
        };
        let term = lower_term_helper_at(
            helper(*term_id)?,
            *rank,
            &call.args[prefix..prefix + captures],
            emission,
            functions,
            context,
            op,
            true,
            None,
            TERM_VAR_BASE,
        )?
        .stage;
        let fallback = if domain.has_fallback {
            Some(match (&call.args[0], term.value_scalar) {
                (MirOperand::Constant(MirConstant::Int(value)), ty)
                    if matches!(
                        ty,
                        ScalarType::I8
                            | ScalarType::I16
                            | ScalarType::I32
                            | ScalarType::I64
                            | ScalarType::U8
                            | ScalarType::U16
                            | ScalarType::U32
                            | ScalarType::U64
                    ) =>
                {
                    Constant::Int {
                        ty,
                        value: i128::from(*value),
                    }
                }
                (MirOperand::Constant(MirConstant::UInt(value)), ty)
                    if matches!(
                        ty,
                        ScalarType::I8
                            | ScalarType::I16
                            | ScalarType::I32
                            | ScalarType::I64
                            | ScalarType::U8
                            | ScalarType::U16
                            | ScalarType::U32
                            | ScalarType::U64
                    ) =>
                {
                    Constant::Int {
                        ty,
                        value: i128::from(*value),
                    }
                }
                (MirOperand::Constant(MirConstant::Float(value)), ty) if ty.is_float() => {
                    Constant::Float { ty, value: *value }
                }
                _ => return Err(refuse("virtual reduction coalesce literal type")),
            })
        } else {
            None
        };
        let predicate = lower_term_helper_at(
            helper(*predicate_id)?,
            *rank,
            &call.args[predicate_start..predicate_at],
            emission,
            functions,
            context,
            MirReduceOp::All,
            true,
            None,
            TERM_VAR_BASE + KEY_VAR_SPAN,
        )?
        .stage;
        let (group, group_captures, cpu_only_group_key) = if let Some(group) = &reduce.group {
            let (group, captures, cpu_only) = lower_group(
                group,
                &call.args[group_start..predicate_start],
                *rank,
                emission,
                functions,
                context,
                Some(&domain.extents),
                true,
                true,
            )?;
            (Some(group), captures, cpu_only)
        } else {
            (None, Vec::new(), false)
        };
        let value = returned
            .or_else(|| store.map(|(_, value)| value))
            .ok_or(fused())?;
        let used = alias_chain(value, destination, &aliases).ok_or(fused())?;
        if aliases.keys().any(|slot| !used.contains(slot))
            || (returned.is_some() && store.is_some())
        {
            return Err(fused());
        }
        let out_index = if returned.is_some() {
            OutOperand::Const(0)
        } else {
            let (place, _) = store.ok_or(fused())?;
            output_index_from_place(
                emission,
                context,
                &emission.signature.output,
                place,
                &constants,
                output_local.ok_or(shape("the output tensor has no source local"))?,
            )?
            .ok_or(fused())?
        };
        let result_presence = match plan {
            CollectionKernelPlan::GridReduce {
                result_presence, ..
            } => result_presence.clone(),
            _ => None,
        };
        return Ok(GridOperands {
            retained_prefix: None,
            source_dims: None,
            ordered: reduce.ordered,
            declared_body: false,
            term: None,
            group,
            group_empty: None,
            group_captures,
            cpu_only_group_key,
            cpu_only_group_copy: false,
            source: None,
            input_record: false,
            virtual_domain: Some(crate::grid_reduce::VirtualDomain {
                extents: domain.extents.clone(),
                fallback,
                term,
                membership: Some(crate::grid_reduce::VirtualPredicate {
                    block: predicate.block,
                    value: predicate.value,
                    captures: predicate.captures,
                }),
                result_presence,
            }),
            output: emission.signature.output.binding,
            op,
            out_index,
            output_policy: crate::lane::tensor_cell_policy(
                &emission.function,
                context,
                emission.signature.output.source_local,
            )?,
            value: ReduceValue::of(context.types.as_table(), reduce.term_ty),
            rank: *rank,
            arg_coords: crate::grid_reduce::ArgCoords::Flat,
            preconditions: Vec::new(),
        });
    }
    let mut arg_coords = crate::grid_reduce::ArgCoords::Flat;
    if matches!(op, MirReduceOp::ArgMax | MirReduceOp::ArgMin)
        && *rank != 1
        && !(grouped && reduce.virtual_domain.is_none())
    {
        // The winner of a higher-rank source is its row-major coordinate tuple, which the result
        // layout must carry as `rank` cells; the layout rules own the named refusals for a result
        // the kernel ABI does not admit (for example an optional with no scalar or tuple payload).
        let layout = radix_mir::MirKernelResultLayout::for_result_type(
            op,
            usize::from(*rank),
            emission.function.return_ty,
            context,
        )
        .map_err(|refusal| refuse(refusal.issue))?;
        match layout.map(|layout| layout.shape) {
            Some(radix_mir::MirKernelResultShape::Tuple { arity })
                if usize::from(arity) == usize::from(*rank) =>
            {
                arg_coords = crate::grid_reduce::ArgCoords::RowMajor { rank: *rank };
            }
            _ => {
                // The coordinate of a higher rank is a tuple, not a cell.
                return Err(refuse("an arg reduction over a source of rank above one"));
            }
        }
    }
    let conversion_store = conversion
        .map(|(converted, _)| converted)
        .filter(|place| conversion_output_cell(place, output_local));
    if let Some((converted, conversion_call)) = conversion
        && (!is_i32_arg_conversion(op, grouped, call.return_ty, conversion_call, context)
            || (!converted.projections.is_empty() && conversion_store.is_none()))
    {
        return Err(fused());
    }
    if !reduce.term_body.is_empty() {
        return Err(refuse("a grid reduction whose term is a declared body"));
    }
    // The source is followed by extents, optional coalesce, term captures
    // and helper (when present), then each key's captures and helper.
    let rank_usize = usize::from(*rank);
    let Some((source, rest)) = call.args.split_first() else {
        return Err(shape("a reduction call with another operand list"));
    };
    let (term, keys, prefix_len, input_record) = if let Some(captures) = reduce.term_captures {
        let captures = usize::try_from(captures).map_err(|_| shape("too many captures"))?;
        if captures > 0
            && grouped
            && !(op == MirReduceOp::Sum && !reduce.ordered && returned.is_some())
        {
            return Err(refuse("a grouped grid reduction whose term captures"));
        }
        let term_at = rest
            .iter()
            .position(|operand| matches!(operand, MirOperand::Constant(MirConstant::Function(_))))
            .ok_or(shape("a reduction call with no term"))?;
        if !(rank_usize + captures..=rank_usize + captures + 1).contains(&term_at) {
            return Err(shape("a reduction call with another operand list"));
        }
        let MirOperand::Constant(MirConstant::Function(id)) = &rest[term_at] else {
            return Err(shape("a reduction call with no term"));
        };
        let helper = functions
            .iter()
            .find(|function| function.id == *id)
            .ok_or(shape("the reduction's term helper is not in the program"))?;
        let captured = &rest[term_at - captures..term_at];
        let source_record = record_source_resource(source, emission, context)?;
        let (term, input_record) = if let Some(record_resource) = source_record {
            if !grouped || op != MirReduceOp::Sum || reduce.ordered || returned.is_none() {
                return Err(refuse(
                    "a record-element grid reduction that is not a grouped sum",
                ));
            }
            if record_resource.access != MirKernelResourceAccess::Read {
                return Err(refuse("a mutable record-element grid reduction source"));
            }
            if !captured.is_empty() {
                return Err(refuse(
                    "a record-element grouped grid reduction whose term captures",
                ));
            }
            if !is_scalar_i64_record_projection(helper, *rank, context) {
                return Err(refuse(
                    "a record-element grouped grid reduction term that is not a scalar i64 field projection",
                ));
            }
            let buf = buffer_name(record_resource.binding);
            let lowered = lower_term_helper_at(
                helper,
                *rank,
                captured,
                emission,
                functions,
                context,
                reduce.op,
                false,
                Some((&buf, record_resource.element_ty)),
                TERM_VAR_BASE,
            )?;
            if !lowered.stage.captures.is_empty() {
                return Err(refuse(
                    "a record-element grouped grid reduction whose term captures",
                ));
            }
            (Some(lowered), true)
        } else if captured.is_empty() && returns_its_element(helper, *rank) {
            (None, false)
        } else {
            let lowered = lower_term_helper(
                helper, *rank, captured, emission, functions, context, reduce.op,
            )?;
            if grouped
                && !lowered.stage.captures.iter().all(|capture| {
                    matches!(
                        capture,
                        TermCapture::Scalar { .. } | TermCapture::Tensor { .. }
                    )
                })
            {
                return Err(refuse("a grouped grid reduction whose term captures"));
            }
            (Some(lowered), false)
        };
        (term, &rest[term_at + 1..], term_at - captures, input_record)
    } else {
        // A declared identity body has no helper. Only a grouped sum or
        // extremum can derive its term directly from the source element.
        if !grouped
            || !matches!(
                op,
                MirReduceOp::Sum
                    | MirReduceOp::Max
                    | MirReduceOp::Min
                    | MirReduceOp::ArgMax
                    | MirReduceOp::ArgMin
            )
            || reduce.term_result != reduce.term_binder
        {
            return Err(refuse("a grid reduction whose term is a declared body"));
        }
        let key_args = reduce
            .group
            .as_ref()
            .map_or(Some(0usize), |group| {
                group.keys.iter().try_fold(0usize, |n, key| {
                    n.checked_add(usize::try_from(key.captures).ok()?.checked_add(1)?)
                })
            })
            .ok_or(shape("too many grouped key operands"))?;
        let key_start = rest
            .len()
            .checked_sub(key_args)
            .ok_or(shape("a reduction call with another operand list"))?;
        if !(rank_usize..=rank_usize + 1).contains(&key_start) {
            return Err(shape("a reduction call with another operand list"));
        }
        (None, &rest[key_start..], key_start, false)
    };
    if rest.len() < rank_usize {
        return Err(shape("a reduction call with another operand list"));
    }
    if grouped {
        if matches!(op, MirReduceOp::ArgMax | MirReduceOp::ArgMin) {
            if !(rank_usize..=rank_usize + 1).contains(&prefix_len) {
                return Err(shape("a grouped reduction call with another operand list"));
            }
        } else {
            let identities = usize::from(matches!(op, MirReduceOp::Max | MirReduceOp::Min));
            if prefix_len != rank_usize + identities {
                return Err(shape("a grouped reduction call with another operand list"));
            }
        }
    }
    // The fallback is used only for empty buckets, not as a fold seed. A
    // runtime value still needs a binding in the combine stage, so refuse it.
    let group_empty = if grouped && matches!(op, MirReduceOp::Max | MirReduceOp::Min) {
        Some(
            rest.get(rank_usize)
                .and_then(|operand| {
                    constant_group_empty(operand, &call_constants, &call_int_constants)
                })
                .ok_or_else(|| {
                    refuse("a grouped grid extremum with a non-constant empty-bucket value")
                })?,
        )
    } else if grouped
        && matches!(op, MirReduceOp::ArgMax | MirReduceOp::ArgMin)
        && prefix_len == rank_usize + 1
    {
        Some(
            rest.get(rank_usize)
                .and_then(|operand| {
                    constant_group_empty(operand, &call_constants, &call_int_constants)
                })
                .ok_or_else(|| {
                    refuse("a grouped grid extremum with a non-constant empty-bucket value")
                })?,
        )
    } else {
        None
    };

    // The extents are the source's own, one per axis in order: the printed
    // program counts the tensor's true shape, so a call that counts anything
    // else is not this reduction.
    let (source_local, source_field) = match source {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(local),
            projections,
        }) => match projections.as_slice() {
            [] => (*local, None),
            [MirProjection::Field(field)] => (*local, Some(*field)),
            _ => return Err(fused()),
        },
        _ => return Err(fused()),
    };
    let source_resource = std::iter::once(&emission.signature.input)
        .chain(&emission.signature.extra_inputs)
        .find(|r| {
            r.kind == MirKernelResourceKind::StorageBuffer
                && r.source_local == Some(source_local)
                && r.class_origin
                    == source_field.map(radix_mir::abi::MirClassResourceOrigin::TensorField)
        })
        .ok_or_else(fused)?;
    // Dynamic field extents must name the exact same projection, not merely the
    // class local: two fields of one class can have different shapes.
    let field_extents_match = source_field.is_some() && rest[..rank_usize].iter().enumerate().all(|(axis, operand)| {
        let Some(slot) = slot_of_operand(operand) else { return false; };
        let last_write = block.statements.iter().take_while(|statement| {
            !matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::ThreadReduce(_)))
        }).filter(|statement| {
            let place = match &statement.kind {
                MirStatementKind::Assign { place, .. } => Some(place),
                MirStatementKind::RuntimeCall { destination, .. } | MirStatementKind::Call { destination, .. } => destination.as_ref(),
                MirStatementKind::Construct { destination, .. } => Some(destination),
            };
            place.and_then(slot_of_place) == Some(slot)
        }).last();
        matches!(last_write.map(|statement| &statement.kind),
            Some(MirStatementKind::Assign { value: radix_mir::MirValue { kind: MirValueKind::TensorExtent { tensor, axis: actual }, .. }, .. })
            if tensor == source && usize::try_from(*actual).ok() == Some(axis))
    });
    let no_local_extents = BTreeMap::new();
    if !field_extents_match
        && !extents_are_the_sources(
            &rest[..rank_usize],
            if source_field.is_some() {
                &no_local_extents
            } else {
                &extents
            },
            source_local,
            0,
            rank_usize,
            source_resource.element_count,
        )
    {
        return Err(fused());
    }
    if !grouped && !keys.is_empty() {
        return Err(shape("a reduction call with another operand list"));
    }
    if grouped && matches!(op, MirReduceOp::Max | MirReduceOp::Min) && term.is_some() {
        return Err(refuse("a grouped grid extremum with a computed term"));
    }
    if grouped
        && reduce.virtual_domain.is_none()
        && matches!(op, MirReduceOp::ArgMax | MirReduceOp::ArgMin)
        && term.is_some()
    {
        return Err(refuse("a grouped grid reduction of an arg extremum"));
    }
    if reduce.op == MirReduceOp::Count && term.is_none() {
        return Err(refuse("a grid count without a boolean indicator term"));
    }
    let signature = &emission.signature;
    let dims = source_dimensions(emission, source_local, context);
    let retained_prefix = if source_field.is_none()
        && (op == MirReduceOp::Sum
            || (reduce.virtual_domain.is_none()
                && matches!(op, MirReduceOp::ArgMax | MirReduceOp::ArgMin)))
        && !reduce.ordered
        && returned.is_some()
    {
        dims.as_deref()
            .zip(reduce.group.as_ref())
            .and_then(|(dims, group)| {
                let proof = retained_prefix(dims, group, keys, functions)?;
                let arg_ok = !matches!(op, MirReduceOp::ArgMax | MirReduceOp::ArgMin)
                    || (dims.len() == 2 && proof.retained == 1);
                (arg_ok
                    && dims.len() == rank_usize
                    && group_shape.as_deref() == Some(group.dimensions.as_slice())
                    && proof.rows.checked_mul(proof.width) == Some(source_resource.element_count))
                .then_some(proof)
            })
    } else {
        None
    };
    let (group, group_captures, cpu_only_group_key) = match &reduce.group {
        Some(group) => {
            let (group, captures, cpu_only) = lower_group(
                group,
                keys,
                *rank,
                emission,
                functions,
                context,
                dims.as_deref(),
                matches!(
                    op,
                    MirReduceOp::Max | MirReduceOp::Min | MirReduceOp::ArgMax | MirReduceOp::ArgMin
                ) || (op == MirReduceOp::Sum && (term.is_none() || returned.is_some())),
                matches!(op, MirReduceOp::Max | MirReduceOp::Min)
                    || (op == MirReduceOp::Sum && term.is_none()),
            )?;
            (Some(group), captures, cpu_only)
        }
        None => (None, Vec::new(), false),
    };
    let mut used_aliases = BTreeSet::new();
    let is_reduction_result = |operand: &MirOperand| alias_chain(operand, destination, &aliases);
    let is_the_result = |operand: &MirOperand| {
        let Some((converted, conversion_call)) = conversion else {
            return is_reduction_result(operand);
        };
        let [source] = conversion_call.args.as_slice() else {
            return None;
        };
        let mut source_aliases = is_reduction_result(source)?;
        let output_aliases = alias_chain(operand, converted, &aliases)?;
        source_aliases.extend(output_aliases);
        Some(source_aliases)
    };
    if let Some((_, conversion_call)) = conversion {
        let [source] = conversion_call.args.as_slice() else {
            return Err(fused());
        };
        let Some(source_aliases) = is_reduction_result(source) else {
            return Err(fused());
        };
        used_aliases.extend(source_aliases);
    }
    let direct_conversion_value = conversion_store.map(|place| MirOperand::Place(place.clone()));
    let out_value = if let Some(returned) = returned {
        if store.is_some() || conversion_store.is_some() {
            return Err(fused());
        }
        returned
    } else if let Some((_, value)) = store {
        if conversion_store.is_some() {
            return Err(fused());
        }
        value
    } else {
        direct_conversion_value.as_ref().ok_or(fused())?
    };
    let Some(output_aliases) = is_the_result(out_value) else {
        return Err(fused());
    };
    used_aliases.extend(output_aliases);
    if aliases.keys().any(|slot| !used_aliases.contains(slot)) {
        return Err(fused());
    }
    let out_index = if let Some(returned) = returned {
        // A returned result is the whole of the body's output: it stores nothing else.
        if store.is_some() || conversion_store.is_some() || is_the_result(returned).is_none() {
            return Err(fused());
        }
        OutOperand::Const(0)
    } else {
        let (place, value) = match store {
            Some((place, value)) if conversion_store.is_none() => (place, value),
            None => (
                conversion_store.ok_or(fused())?,
                direct_conversion_value.as_ref().ok_or(fused())?,
            ),
            Some(_) => return Err(fused()),
        };
        if is_the_result(value).is_none() {
            return Err(fused());
        }
        let output_local = output_local.ok_or(shape("the output tensor has no source local"))?;
        if grouped {
            // A copy-into form may be replaced by direct bucket writes only when the
            // whole mutable output is exactly the result shape. A projected store or
            // a runtime-sized destination is not this form.
            let count = group_shape
                .as_ref()
                .and_then(|dims| dims.iter().try_fold(1u64, |n, dim| n.checked_mul(*dim)));
            if place.base != MirPlaceBase::Local(output_local)
                || !place.projections.is_empty()
                || signature.output.kind != MirKernelResourceKind::StorageBuffer
                || signature.output.access == MirKernelResourceAccess::Read
                || !emission
                    .function
                    .params
                    .iter()
                    .any(|param| param.local == output_local && param.ty == call.return_ty)
                || count != Some(signature.output.element_count)
            {
                return Err(fused());
            }
            OutOperand::Const(0)
        } else {
            output_index_from_place(
                emission,
                context,
                &signature.output,
                place,
                &constants,
                output_local,
            )?
            .ok_or_else(fused)?
        }
    };
    if !precond.is_empty()
        && (!grouped || op != MirReduceOp::Sum || reduce.ordered || reduce.term_captures.is_some())
    {
        return Err(fused());
    }
    let preconditions = precond.finalize(block, emission, &fused)?;
    let checked_runtime_record_key = input_record
        && !reduce.ordered
        && op == MirReduceOp::Sum
        && returned.is_some()
        && cpu_only_group_key
        && group
            .as_ref()
            .is_some_and(|group| has_single_checked_i32_tensor_key(group, &group_captures));
    if input_record
        && !checked_runtime_record_key
        && (cpu_only_group_key || !group_captures.is_empty() || returned.is_none())
    {
        return Err(refuse(
            "a record-element grouped grid reduction without a proven positional group key",
        ));
    }
    let source_dims = dims.filter(|dims| {
        dims.len() == rank_usize
            && dims.iter().try_fold(1u64, |n, &d| n.checked_mul(d))
                == Some(source_resource.element_count)
    });
    let operands = GridOperands {
        retained_prefix,
        source_dims,
        ordered: reduce.ordered,
        declared_body: reduce.term_captures.is_none(),
        term,
        group,
        group_empty,
        group_captures,
        cpu_only_group_key,
        cpu_only_group_copy: grouped && returned.is_none(),
        source: Some(source_resource.binding),
        input_record,
        virtual_domain: None,
        output: signature.output.binding,
        op,
        out_index,
        output_policy: crate::lane::tensor_cell_policy(
            &emission.function,
            context,
            signature.output.source_local,
        )?,
        value: ReduceValue::of(context.types.as_table(), reduce.term_ty),
        rank: *rank,
        arg_coords,
        preconditions,
    };
    if grouped
        && reduce.virtual_domain.is_none()
        && matches!(op, MirReduceOp::ArgMax | MirReduceOp::ArgMin)
    {
        let scalar_of = |ty: radix_mir::MirType| match captured_kind(context, ty) {
            Ok(CapturedKind::Scalar(scalar)) => Some(scalar),
            _ => None,
        };
        let Some((source_scalar, output_scalar)) =
            scalar_of(source_resource.element_ty).zip(scalar_of(signature.output.element_ty))
        else {
            return Err(refuse("a grouped grid reduction of an arg extremum"));
        };
        let elems = BTreeMap::from([
            (source_resource.binding, source_scalar),
            (signature.output.binding, output_scalar),
        ]);
        if !crate::grid_reduce::arg_rows::is_valid_grouped_arg_operands(&operands, &elems) {
            return Err(refuse("a grouped grid reduction of an arg extremum"));
        }
    }
    Ok(operands)
}

/// Return the distinct source coordinate axes read by a positional
/// single-axis reduction group, in output bucket axis order.
fn positional_axis_coords(
    group: &ScanGroup,
    rank: u8,
    source_dims: Option<&[u64]>,
) -> Option<Vec<usize>> {
    let rank_usize = usize::from(rank);
    let dims = source_dims.filter(|dims| dims.len() == rank_usize)?;
    if rank < 2 || group.axes.len() != rank_usize - 1 {
        return None;
    }
    let mut kept = Vec::with_capacity(group.axes.len());
    let mut seen = BTreeSet::new();
    for axis in &group.axes {
        if axis.min != 0 || !axis.block.is_empty() || axis.coords.len() != rank_usize {
            return None;
        }
        let coord_index = axis.coords.iter().position(|&var| {
            axis.value == radix_kir::build::expr::convert(Expr::Var(var), ScalarType::I64)
        })?;
        if dims[coord_index] != axis.extent || !seen.insert(coord_index) {
            return None;
        }
        kept.push(coord_index);
    }
    Some(kept)
}

/// Whether `group` maps every bucket directly from distinct source
/// coordinate axes covering `rank - 1` axes with matching source extents,
/// without captures, remapping, or modulo/quotient scatter.
fn is_positional_axis_group(group: &ScanGroup, rank: u8, source_dims: Option<&[u64]>) -> bool {
    positional_axis_coords(group, rank, source_dims).is_some()
}

/// Derive the linear bucket traversal plan for an exact CPU `f32` grouped sum,
/// falling back to [`crate::grid_reduce::ExactBucketPlan::FullScan`] for any
/// unproven key.
fn exact_bucket_plan(operands: &GridOperands) -> crate::grid_reduce::ExactBucketPlan {
    use crate::grid_reduce::ExactBucketPlan;
    if operands.ordered
        || operands.op != MirReduceOp::Sum
        || operands.term.is_some()
        || operands.virtual_domain.is_some()
        || operands.input_record
        || operands.cpu_only_group_key
        || !operands.group_captures.is_empty()
    {
        return ExactBucketPlan::FullScan;
    }
    let Some(group) = operands.group.as_ref() else {
        return ExactBucketPlan::FullScan;
    };
    let rank_usize = usize::from(operands.rank);
    // Case A: proven contiguous trailing suffix from `retained_prefix`.
    if let Some(prefix) = operands.retained_prefix.as_ref() {
        let prefix_ok = prefix.dims.len() == rank_usize
            && prefix.retained > 0
            && prefix.retained < prefix.dims.len()
            && !prefix.dims.contains(&0)
            && prefix
                .dims
                .iter()
                .try_fold(1u64, |n, &d| n.checked_mul(d))
                .is_some()
            && prefix.dims[..prefix.retained]
                .iter()
                .try_fold(1u64, |n, &d| n.checked_mul(d))
                == Some(prefix.rows)
            && prefix.dims[prefix.retained..]
                .iter()
                .try_fold(1u64, |n, &d| n.checked_mul(d))
                == Some(prefix.width)
            && group.axes.len() == prefix.retained
            && group.axes.iter().enumerate().all(|(axis_idx, axis)| {
                axis.min == 0
                    && axis.block.is_empty()
                    && axis.coords.len() == rank_usize
                    && axis.extent == prefix.dims[axis_idx]
                    && axis.value
                        == radix_kir::build::expr::convert(
                            Expr::Var(axis.coords[axis_idx]),
                            ScalarType::I64,
                        )
            });
        if prefix_ok {
            return ExactBucketPlan::Contiguous {
                rows: prefix.rows,
                width: prefix.width,
            };
        }
    }
    // Case B: proven positional single-axis reduction (including column sums,
    // rank-3 middle/leading axes, transposed kept axes, and copy-into forms).
    let Some(dims) = operands.source_dims.as_deref() else {
        return ExactBucketPlan::FullScan;
    };
    if dims.contains(&0)
        || dims
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d))
            .is_none()
    {
        return ExactBucketPlan::FullScan;
    }
    let Some(kept_coords) = positional_axis_coords(group, operands.rank, Some(dims)) else {
        return ExactBucketPlan::FullScan;
    };
    if kept_coords.iter().enumerate().all(|(g, &c)| g == c) {
        let Some(rows) = kept_coords
            .iter()
            .try_fold(1u64, |n, &c| n.checked_mul(dims[c]))
        else {
            return ExactBucketPlan::FullScan;
        };
        return ExactBucketPlan::Contiguous {
            rows,
            width: dims[dims.len() - 1],
        };
    }
    let mut src_strides = vec![1u64; dims.len()];
    for m in (0..dims.len().saturating_sub(1)).rev() {
        let Some(next) = src_strides[m + 1].checked_mul(dims[m + 1]) else {
            return ExactBucketPlan::FullScan;
        };
        src_strides[m] = next;
    }
    let Some(reduced_axis) = (0..dims.len()).find(|axis| !kept_coords.contains(axis)) else {
        return ExactBucketPlan::FullScan;
    };
    let kept_dims: Vec<u64> = kept_coords.iter().map(|&c| dims[c]).collect();
    let kept_src_strides: Vec<u64> = kept_coords.iter().map(|&c| src_strides[c]).collect();
    let mut out_strides = vec![1u64; kept_dims.len()];
    for g in (0..kept_dims.len().saturating_sub(1)).rev() {
        let Some(next) = out_strides[g + 1].checked_mul(kept_dims[g + 1]) else {
            return ExactBucketPlan::FullScan;
        };
        out_strides[g] = next;
    }
    ExactBucketPlan::Strided {
        kept_dims,
        kept_src_strides,
        out_strides,
        stride: src_strides[reduced_axis],
        count: dims[reduced_axis],
    }
}

/// Whether `operands` is an unordered, non-virtual, non-record grouped
/// identity sum keyed directly by positional source coordinate axes.
fn is_identity_axis_sum(operands: &GridOperands) -> bool {
    !operands.ordered
        && operands.op == MirReduceOp::Sum
        && operands.term.is_none()
        && operands.virtual_domain.is_none()
        && !operands.input_record
        && !operands.cpu_only_group_key
        && operands.group_captures.is_empty()
        && operands.group.as_ref().is_some_and(|group| {
            is_positional_axis_group(group, operands.rank, operands.source_dims.as_deref())
        })
}

/// Whether a grouped copy-into reduction is a proven plain direct-store `f32`
/// sum that GPU targets lower directly through the staged `build_grouped`
/// program (writing `out` only in `.combine` after `.chunks` completes).
///
/// `analyze_grid_operands` has already verified the body has no trailing work,
/// assigns the whole unprojected mutable output storage buffer of matching
/// tensor type, and has `element_count == product(group_shape)`.
fn is_direct_gpu_grouped_sum_copy(
    operands: &GridOperands,
    elems: &BTreeMap<u32, ScalarType>,
    target: &Target,
) -> bool {
    let Some(source) = operands.source else {
        return false;
    };
    matches!(
        target.kind,
        TargetKind::Metal | TargetKind::Nvptx | TargetKind::Amdgcn(_)
    ) && !operands.ordered
        && operands.cpu_only_group_copy
        && !operands.cpu_only_group_key
        && operands.group.is_some()
        && operands.op == MirReduceOp::Sum
        && operands.term.is_none()
        && operands.group_captures.is_empty()
        && operands.virtual_domain.is_none()
        && matches!(operands.out_index, OutOperand::Const(0))
        && operands.value != ReduceValue::D64
        && elems.get(&source).copied() == Some(ScalarType::F32)
        && elems.get(&operands.output).copied() == Some(ScalarType::F32)
}

fn has_single_checked_i32_tensor_key(group: &ScanGroup, group_captures: &[TermCapture]) -> bool {
    group.axes.len() == 1
        && group.axes[0].min == 0
        && !group.axes[0].block.is_empty()
        && matches!(
            group_captures,
            [TermCapture::Tensor {
                elem: ScalarType::I32,
                ..
            }]
        )
}

/// Whether a grouped reduction uses a single checked runtime `i32` tensor key
/// (`per [keys[i]]`) for an unordered returned `i64` sum on CPU or Metal.
fn is_checked_runtime_i32_key_sum(
    operands: &GridOperands,
    elems: &BTreeMap<u32, ScalarType>,
    target: &Target,
) -> bool {
    let Some(source) = operands.source else {
        return false;
    };
    matches!(target.kind, TargetKind::Cranelift | TargetKind::Metal)
        && operands.cpu_only_group_key
        && !operands.ordered
        && !operands.input_record
        && !operands.cpu_only_group_copy
        && operands.virtual_domain.is_none()
        && operands.op == MirReduceOp::Sum
        && operands.value != ReduceValue::D64
        && operands.term.is_none()
        && elems.get(&source).copied() == Some(ScalarType::I64)
        && elems.get(&operands.output).copied() == Some(ScalarType::I64)
        && operands
            .group
            .as_ref()
            .is_some_and(|group| has_single_checked_i32_tensor_key(group, &operands.group_captures))
}

/// Whether a grouped reduction reads a raw packed record source with a
/// capture-free scalar `i64` member projection term (`let a ∴ a.field`) and a
/// single checked runtime `i32` slot-mapping tensor (`per [slots[i]]`) for an
/// unordered returned `i64` sum on CPU or Metal (`#4955`).
///
/// Kept distinct from [`is_checked_runtime_i32_key_sum`] (`#4953`), which
/// covers fixed-bucket scalar `i64` tensor inputs without a term helper.
fn is_checked_runtime_i32_key_record_sum(
    operands: &GridOperands,
    elems: &BTreeMap<u32, ScalarType>,
    target: &Target,
) -> bool {
    operands.source.is_some()
        && matches!(target.kind, TargetKind::Cranelift | TargetKind::Metal)
        && operands.cpu_only_group_key
        && !operands.ordered
        && operands.input_record
        && !operands.cpu_only_group_copy
        && operands.virtual_domain.is_none()
        && operands.op == MirReduceOp::Sum
        && operands.value != ReduceValue::D64
        && operands.term.as_ref().is_some_and(|term| {
            term.stage.captures.is_empty() && term.stage.value_scalar == ScalarType::I64
        })
        && elems.get(&operands.output).copied() == Some(ScalarType::I64)
        && operands
            .group
            .as_ref()
            .is_some_and(|group| has_single_checked_i32_tensor_key(group, &operands.group_captures))
}

fn constant_group_empty(
    operand: &MirOperand,
    call_constants: &BTreeMap<Slot, f64>,
    call_int_constants: &BTreeMap<Slot, i64>,
) -> Option<f64> {
    match operand {
        MirOperand::Constant(MirConstant::Float(value)) => Some(*value),
        // An integer fallback folds in the integer compute type, so it is read
        // exactly: an `i64`/`u64` literal whose `f64` carrier rounds is not a
        // constant this recipe can bake.
        MirOperand::Constant(MirConstant::Int(value)) => {
            let rounded = *value as f64;
            ((rounded as i128) == i128::from(*value)).then_some(rounded)
        }
        MirOperand::Constant(MirConstant::UInt(value)) => {
            let rounded = *value as f64;
            ((rounded as i128) == *value as i128).then_some(rounded)
        }
        _ => slot_of_operand(operand).and_then(|slot| {
            call_constants.get(&slot).copied().or_else(|| {
                call_int_constants.get(&slot).and_then(|value| {
                    let rounded = *value as f64;
                    ((rounded as i128) == i128::from(*value)).then_some(rounded)
                })
            })
        }),
    }
}

/// The grid-reduce spec of a plan over its operands, each typed by `elems`
/// (MIR binding to element type) and computed under `determinism`.
///
/// # Errors
///
/// [`LowerError::NotYet`] for an element type outside the first scope;
/// [`LowerError::Shape`] when the operands do not fit the plan.
pub fn grid_spec(
    name: &str,
    operands: &GridOperands,
    elems: &BTreeMap<u32, ScalarType>,
    determinism: Determinism,
    target: &Target,
) -> Result<GridReduceSpec, LowerError> {
    if operands.ordered && operands.group.is_some() && operands.cpu_only_group_key {
        return Err(refuse(
            "an ordered thread reduction whose key is not proven to land in its bucket",
        ));
    }
    let direct_gpu_grouped_sum_copy = is_direct_gpu_grouped_sum_copy(operands, elems, target);
    let checked_runtime_i32_key_sum = is_checked_runtime_i32_key_sum(operands, elems, target);
    let checked_runtime_i32_key_record_sum =
        is_checked_runtime_i32_key_record_sum(operands, elems, target);
    if target.kind != radix_kir::TargetKind::Cranelift {
        if operands.cpu_only_group_copy && !direct_gpu_grouped_sum_copy {
            return Err(refuse(
                "a grouped or arg grid reduction followed by more body",
            ));
        }
        if operands.cpu_only_group_key
            && !checked_runtime_i32_key_sum
            && !checked_runtime_i32_key_record_sum
        {
            return Err(refuse(
                "a grouped grid reduction whose key is not proven to land in its bucket",
            ));
        }
        let expected = match operands.op {
            MirReduceOp::Max => Some(f64::NEG_INFINITY),
            MirReduceOp::Min => Some(f64::INFINITY),
            _ => None,
        };
        if !operands.ordered
            && operands.group.is_some()
            && expected.is_some()
            && operands.group_empty.is_some()
            && operands.group_empty != expected
        {
            return Err(refuse(
                "a grouped grid extremum with another empty-bucket value",
            ));
        }
    }
    let elem = |binding: u32| {
        elems
            .get(&binding)
            .copied()
            .ok_or(shape("a reduction operand whose element type is not known"))
    };
    let source = match operands.source {
        Some(_) if operands.input_record => {
            if operands.group.is_none()
                || operands.op != MirReduceOp::Sum
                || operands.ordered
                || operands.cpu_only_group_copy
                || ((operands.cpu_only_group_key || !operands.group_captures.is_empty())
                    && !checked_runtime_i32_key_record_sum)
            {
                return Err(refuse(
                    "a record-element grid reduction that is not a grouped sum with positional or checked i32 tensor keys",
                ));
            }
            let term = operands
                .term
                .as_ref()
                .ok_or(shape("a record-element grid reduction without a term"))?;
            if !term.stage.captures.is_empty() || term.stage.value_scalar != ScalarType::I64 {
                return Err(refuse(
                    "a record-element grouped grid reduction term that is not a capture-free scalar i64",
                ));
            }
            ScalarType::I64
        }
        Some(source) => elem(source)?,
        None => {
            operands
                .virtual_domain
                .as_ref()
                .ok_or(shape("a reduction source is missing"))?
                .term
                .element_scalar
        }
    };
    let metal_identity_axis_sum = target.kind == TargetKind::Metal
        && source == ScalarType::F32
        && !operands.cpu_only_group_copy
        && is_identity_axis_sum(operands)
        && operands.group.as_ref().is_some_and(|group| {
            (operands.rank == 3 && group.axes.len() == 2)
                || (operands.rank == 2 && group.axes.len() == 1)
        });
    // The declared identity form is executable on Metal for rank-two
    // one-axis and rank-three two-axis f32 reductions, and on GPU targets for
    // proven direct-store f32 grouped sums. Other declared sums keep their
    // previous refusal rather than inheriting this path without their coverage.
    if operands.declared_body
        && operands.group.is_some()
        && operands.op == MirReduceOp::Sum
        && target.kind != TargetKind::Cranelift
        && !direct_gpu_grouped_sum_copy
        && !metal_identity_axis_sum
    {
        return Err(refuse("a grid reduction whose term is a declared body"));
    }
    // A `d64` folds as its `i64` mantissa at one scale, so a maximum or a
    // minimum of mantissas is exact and a sum is exact as two mantissa words
    // (the grid-reduce builder splits it). A product overflows the mantissa,
    // an arg extremum and a grouped reduction have no exact `d64` fold yet,
    // and each is refused by name.
    if operands.value == ReduceValue::D64 {
        match operands.op {
            MirReduceOp::Product => return Err(refuse("a grid product over d64 elements")),
            MirReduceOp::ArgMax | MirReduceOp::ArgMin => {
                return Err(refuse("an arg reduction over d64 elements"));
            }
            _ if operands.group.is_some() => {
                return Err(refuse("a grouped grid reduction over d64 elements"));
            }
            MirReduceOp::Sum | MirReduceOp::Max | MirReduceOp::Min => {}
            _ => {}
        }
    }
    // The reduction's elements are the source's cells or, when a term
    // computes, whatever the term returns. The source may be any float or
    // integer cell; the fold runs in `f32`, `f64`, `i64` or `u64`. A quantifier
    // (`all`, `any`) is the one fold over a boolean source.
    let numeric = |ty: ScalarType| {
        matches!(
            ty,
            ScalarType::F32
                | ScalarType::F64
                | ScalarType::I8
                | ScalarType::I16
                | ScalarType::I32
                | ScalarType::I64
                | ScalarType::U8
                | ScalarType::U16
                | ScalarType::U32
                | ScalarType::U64
        )
    };
    // The value a term computes is its result; without one it is the source
    // cell. A quantifier folds a boolean value (a boolean source or a boolean
    // predicate term over any numeric source), so it checks the value, not the
    // source's own type.
    let value = operands.virtual_domain.as_ref().map_or_else(
        || {
            operands
                .term
                .as_ref()
                .map_or(source, |t| t.stage.value_scalar)
        },
        |domain| domain.term.value_scalar,
    );
    let bool_fold = matches!(operands.op, MirReduceOp::All | MirReduceOp::Any);
    if bool_fold {
        if value != ScalarType::Bool {
            return Err(refuse("a grid all or any over non-boolean elements"));
        }
    } else if !numeric(source) {
        return Err(refuse(
            "a grid reduction over elements that are not floats or integers",
        ));
    }
    let mut output_elem = elem(operands.output)?;
    let arg = matches!(operands.op, MirReduceOp::ArgMax | MirReduceOp::ArgMin);
    if matches!(operands.out_index, OutOperand::Scratch) {
        output_elem = value;
    }
    if arg {
        if !matches!(
            output_elem,
            ScalarType::I32 | ScalarType::U32 | ScalarType::I64 | ScalarType::U64
        ) {
            return Err(refuse("an arg reduction stored to a non-integer tensor"));
        }
    } else if bool_fold {
        if output_elem != ScalarType::Bool {
            return Err(refuse(
                "a boolean grid reduction stored to a non-boolean cell",
            ));
        }
    } else {
        // A fold's value stays in its number family: a float sum lands in a
        // float cell and an integer sum in an integer cell.
        if !numeric(output_elem) || value.is_float() != output_elem.is_float() {
            return Err(refuse(
                "a grid reduction stored to a tensor of another number family",
            ));
        }
    }
    if operands.cpu_only_group_key
        && operands.op == MirReduceOp::Sum
        && !checked_runtime_i32_key_sum
        && !checked_runtime_i32_key_record_sum
        && (source != ScalarType::F32 || output_elem != ScalarType::F32 || operands.term.is_some())
    {
        return Err(refuse(
            "a grouped grid reduction whose key is not proven to land in its bucket",
        ));
    }
    if operands.group.is_some()
        && arg
        && operands.virtual_domain.is_none()
        && !crate::grid_reduce::arg_rows::is_valid_grouped_arg_operands(operands, elems)
    {
        return Err(refuse("a grouped grid reduction of an arg extremum"));
    }
    // A grouped extremum folds any number family: a float follows the NaN law
    // (a number beats a NaN) and an integer compares directly, its empty
    // buckets answered from its `coalesce` constant. On a GPU the ordinary
    // grouped recipe still requires its native identity as the fallback.
    if operands.group.is_some() && !arg && output_elem != value {
        return Err(refuse("a grouped grid reduction that widens its buckets"));
    }
    let input = operands.source.map(buffer_name).unwrap_or_default();
    let count = if let Some(domain) = &operands.virtual_domain {
        Size::lit(
            domain
                .extents
                .iter()
                .try_fold(1u64, |n, extent| n.checked_mul(*extent))
                .ok_or(shape("virtual grid reduction extent overflow"))?,
        )
    } else if operands.group.is_some() && arg {
        let prefix = operands
            .retained_prefix
            .as_ref()
            .ok_or_else(|| refuse("a grouped grid reduction of an arg extremum"))?;
        Size::lit(
            prefix
                .rows
                .checked_mul(prefix.width)
                .ok_or_else(|| refuse("a grouped grid reduction of an arg extremum"))?,
        )
    } else {
        (0..operands.rank)
            .map(|axis| Size::extent(&input, axis))
            .reduce(|a, b| Size::Mul(Box::new(a), Box::new(b)))
            .ok_or(shape("a grid reduction over a rank-zero source"))?
    };
    let single_pass_d64_sum = operands.value == ReduceValue::D64 && operands.op == MirReduceOp::Sum;
    let target_supports_last_workgroup = matches!(
        target.kind,
        TargetKind::Metal | TargetKind::Nvptx | TargetKind::Amdgcn(_)
    );
    // A boolean fold keeps the two-stage combine.
    let combine = if operands.virtual_domain.is_none()
        && !operands.ordered
        && determinism != Determinism::Deterministic
        && target.kind != TargetKind::Cranelift
        && operands.group.is_none()
        && !single_pass_d64_sum
        && !bool_fold
        && target_supports_last_workgroup
    {
        GridCombine::LastWorkgroup
    } else {
        GridCombine::TwoStage
    };
    Ok(GridReduceSpec {
        virtual_domain: operands.virtual_domain.clone(),
        ordered: operands.ordered,
        name: name.to_owned(),
        op: match operands.op {
            MirReduceOp::Sum => FoldOp::Sum,
            MirReduceOp::Count if operands.virtual_domain.is_some() => FoldOp::Count,
            MirReduceOp::Count => FoldOp::Sum,
            MirReduceOp::Product => FoldOp::Product,
            MirReduceOp::Max => FoldOp::Max,
            MirReduceOp::Min => FoldOp::Min,
            MirReduceOp::ArgMax => FoldOp::ArgMax,
            MirReduceOp::ArgMin => FoldOp::ArgMin,
            MirReduceOp::All => FoldOp::All,
            MirReduceOp::Any => FoldOp::Any,
        },
        elem: source,
        value: operands.value,
        term: operands.term.as_ref().map(|term| term.stage.clone()),
        group: operands.group.clone(),
        group_empty: operands.group_empty,
        group_captures: operands.group_captures.clone(),
        input,
        output: buffer_name(operands.output),
        output_elem,
        output_policy: if operands.group.is_some() && arg && operands.virtual_domain.is_none() {
            StorePolicy::Plain
        } else {
            operands.output_policy
        },
        out_index: match &operands.out_index {
            OutOperand::Const(index) => crate::grid_reduce::OutIndex::Const(*index),
            OutOperand::Scratch => crate::grid_reduce::OutIndex::Scratch,
            OutOperand::Param {
                binding,
                proven,
                count,
            } => crate::grid_reduce::OutIndex::Param {
                name: buffer_name(*binding),
                ty: elem(*binding)?,
                count: count.clone(),
                proven: *proven,
            },
        },
        arg_coords: operands.arg_coords,
        count,
        determinism,
        combine,
    })
}

/// Lower a grid-reduce kernel to its one class program, its operands typed
/// by `elems`.
///
/// # Errors
///
/// As [`grid_spec`] and [`build`].
pub fn lower_grid_kernel(
    name: &str,
    operands: &GridOperands,
    elems: &BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Vec<Program>, LowerError> {
    let identity_axis_sum = is_identity_axis_sum(operands);
    if !operands.ordered
        && operands.group.is_some()
        && operands.op == MirReduceOp::Sum
        && (identity_axis_sum
            || operands.declared_body
            || operands.cpu_only_group_copy
            || operands.cpu_only_group_key)
    {
        let spec = grid_spec(name, operands, elems, determinism, target)?;
        if target.kind == radix_kir::TargetKind::Cranelift
            && spec.elem == ScalarType::F32
            && spec.output_elem == ScalarType::F32
            && spec.term.is_none()
        {
            let traversal = exact_bucket_plan(operands);
            // Copy destinations and quotient keys without a proven positional
            // traversal fall back to per-bucket rescans; limit their bucket
            // count. Proven positional identity sums walk each element once.
            if matches!(traversal, crate::grid_reduce::ExactBucketPlan::FullScan)
                && (operands.cpu_only_group_copy || operands.cpu_only_group_key)
                && spec
                    .group
                    .as_ref()
                    .and_then(|group| {
                        group
                            .axes
                            .iter()
                            .try_fold(1u64, |n, axis| n.checked_mul(axis.extent))
                    })
                    .is_none_or(|groups| groups > 8)
            {
                return Err(refuse(
                    "an exact grouped sum with too many buckets for CPU rescans",
                ));
            }
            let program = crate::grid_reduce::build_exact_grouped_sum(
                &spec,
                operands.rank,
                target,
                tier,
                operands.cpu_only_group_copy,
                &traversal,
            )?;
            return Ok(vec![precondition::prepend_preconditions(
                program,
                &operands.preconditions,
                elems,
                target,
            )?]);
        }
        if operands.declared_body && target.kind == radix_kir::TargetKind::Cranelift {
            return Err(refuse(
                "a grouped declared sum over elements other than f32",
            ));
        }
    }
    let spec = grid_spec(name, operands, elems, determinism, target)?;
    if operands.group.is_some()
        && matches!(operands.op, MirReduceOp::ArgMax | MirReduceOp::ArgMin)
        && operands.virtual_domain.is_none()
    {
        let prefix = operands
            .retained_prefix
            .as_ref()
            .ok_or_else(|| refuse("a grouped grid reduction of an arg extremum"))?;
        let program = crate::grid_reduce::build_arg_rows(&spec, prefix, target, tier)?;
        return Ok(vec![precondition::prepend_preconditions(
            program,
            &operands.preconditions,
            elems,
            target,
        )?]);
    }
    if operands.retained_prefix.is_some() && operands.virtual_domain.is_none() {
        crate::grid_reduce::check(&spec)?;
    }
    let rows = if matches!(
        target.kind,
        radix_kir::TargetKind::Cranelift | radix_kir::TargetKind::Metal
    ) && !operands.cpu_only_group_copy
        && !operands.cpu_only_group_key
        && operands.virtual_domain.is_none()
    {
        operands
            .retained_prefix
            .as_ref()
            .and_then(|prefix| crate::grid_reduce::build_rows(&spec, prefix, target, tier))
    } else {
        None
    };
    let program = if operands.input_record {
        crate::grid_reduce::build_grouped_record(&spec, target, tier)?
    } else {
        match rows {
            Some(program) => program,
            None => build(&spec, target, tier)?,
        }
    };
    Ok(vec![precondition::prepend_preconditions(
        program,
        &operands.preconditions,
        elems,
        target,
    )?])
}

#[cfg(test)]
#[path = "grid_recipe_test.rs"]
mod tests;

#[cfg(test)]
#[path = "grid_light_axis_test.rs"]
mod light_axis_tests;

#[cfg(test)]
#[path = "grid_half_capture_test.rs"]
mod half_capture_tests;

#[cfg(test)]
#[path = "grid_axis_sum_copy_test.rs"]
mod axis_sum_copy_tests;

#[cfg(test)]
#[path = "grid_precondition_test.rs"]
mod precondition_tests;

#[cfg(test)]
#[path = "grid_identity_sum_test.rs"]
mod identity_sum_tests;
