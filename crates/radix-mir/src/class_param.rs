//! Field-usage analysis for flattened `class` (`Type::Struct`) kernel parameters.
//!
//! Computes, in declaration order, which fields of each class parameter a kernel body reads or
//! writes, separating tensor fields (bound as per-field storage buffers) from uniform scalar/vector
//! fields (packed into uniform bytes). Fields never referenced in the body are excluded so dead-field
//! stripping omits unused buffers and uniform bytes consistently across gate, ABI, KIR lowering, and
//! host dispatch.

use crate::generic::{
    ExistingTypeIndex, MirGenericBindings, MirShapeBindings,
    instantiate_existing_generic_type_with_index, instantiate_generic_type_with_shapes_with_index,
};
use crate::struct_layout::is_tensor_field_type;
use crate::visit::MirVisitor;
use crate::{
    MirFunction, MirIntrinsic, MirLocalId, MirOperand, MirParamMode, MirPlace, MirPlaceBase,
    MirProjection, MirStatement, MirStatementKind, MirTempId, MirType, MirValidationContext,
    MirValueKind,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{AppliedArg, MirCollectionOp, Type, TypeTable};

/// Bound on repetitions of one genus along an applied-class substitution lineage.
/// Distinct genera do not consume each other's budget. This remains a conservative
/// limit: a sufficiently long finite recurrence of one genus can still be refused.
pub const MAX_APPLIED_CLASS_FIELD_SUBSTITUTION_DEPTH: usize = 64;

/// Why applied-class field materialization refused the unit.
///
/// The fixed-point closure terminates only when no substitution reaches a fresh
/// `(def, args)` application. A cyclic applied-class field graph — a generic genus whose
/// field applies its own genus to a compound built from its own parameters — interns a
/// structurally larger application every substitution, so its substitution lineage grows
/// without bound and the closure never empties. The bound refuses such programs with a
/// named diagnostic instead of looping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaterializationLimitError {
    /// The first application whose genus repetition reached the bound.
    pub application: (DefId, Vec<AppliedArg>),
    /// The genus repetition bound that was reached.
    pub limit: usize,
}

impl MaterializationLimitError {
    /// The producer message, restated by the `en` and `la` locale pack issue rows.
    pub fn message(&self) -> String {
        format!(
            "invalid MIR: applied class field materialization limit exceeded ({})",
            self.limit
        )
    }

    /// Stable machine-readable issue; prose never identifies this refusal.
    pub fn issue(&self) -> &'static str {
        "invalid_mir_applied_class_field_materialization_limit_exceeded"
    }
}

/// Every applied class application in `entries`, with aliases peeled.
fn applied_class_applications(
    types: &TypeTable,
    entries: &[Type],
) -> Vec<(DefId, Vec<AppliedArg>)> {
    entries
        .iter()
        .filter_map(|ty| {
            let Type::Applied(base, args) = ty else {
                return None;
            };
            let mut base = *base;
            while let Type::Alias(_, target) = types.get(base) {
                base = *target;
            }
            let Type::Struct(def) = types.get(base) else {
                return None;
            };
            Some((*def, args.clone()))
        })
        .collect()
}

/// Materialize field types for class applications already present in the type table.
///
/// Run after specialization and shape finalization, before constructing immutable validation
/// contexts or layouts. Declaration metadata remains unchanged. Unbound templates are ignored;
/// their concrete applications are handled when they are specialized. Substituting an
/// application's fields can intern further applications (an `Outer<f32>` field of type
/// `Inner<T>` materializes `Inner<f32>`), so each substitution is followed by a scan of the
/// entries it appended: every application reachable from the table has its fields interned,
/// and each distinct application is substituted at most once. Repeated occurrences of a
/// genus on one substitution lineage are bounded by
/// [`MAX_APPLIED_CLASS_FIELD_SUBSTITUTION_DEPTH`]. This catches growing recursive fields,
/// but can still refuse a sufficiently long finite recurrence of the same genus.
///
/// # Errors
/// Returns [`MaterializationLimitError`] when a genus reaches the repetition bound.
pub fn materialize_applied_class_fields(
    types: &mut TypeTable,
    params: &FxHashMap<DefId, Vec<Symbol>>,
    fields: &FxHashMap<DefId, FxHashMap<Symbol, MirType>>,
) -> Result<(), MaterializationLimitError> {
    let index = ExistingTypeIndex::build(types);
    let mut visited: FxHashSet<(DefId, Vec<AppliedArg>)> = FxHashSet::default();
    let mut worklist: Vec<((DefId, Vec<AppliedArg>), Vec<DefId>)> = Vec::new();
    for application in applied_class_applications(types, types.types()) {
        if visited.insert(application.clone()) {
            worklist.push((application, Vec::new()));
        }
    }
    // Process newly discovered applications before unrelated roots or siblings, so a
    // branching recursive lineage reaches the repetition guard without exponential breadth.
    while let Some((application, mut lineage)) = worklist.pop() {
        let (def, args) = application;
        lineage.push(def);
        let (Some(params), Some(fields)) = (params.get(&def), fields.get(&def)) else {
            continue;
        };
        if params.len() != args.len() {
            continue;
        }
        let mut type_bindings = MirGenericBindings::default();
        let mut shape_bindings = MirShapeBindings::default();
        for (param, arg) in params.iter().zip(args) {
            match arg {
                AppliedArg::Type(ty) => {
                    type_bindings.insert(*param, MirType::semantic(ty));
                }
                AppliedArg::Size(size) => {
                    shape_bindings.insert(*param, size);
                }
                AppliedArg::Policy(_) => {}
            }
        }
        let entries_before = types.types().len();
        for field in fields.values() {
            // Unbound template fields cannot yet be materialized; lookup remains fail-closed.
            drop(instantiate_generic_type_with_shapes_with_index(
                types,
                *field,
                &type_bindings,
                &shape_bindings,
                radix_lexer::Span::default(),
                &index,
            ));
        }
        let discovered = applied_class_applications(types, &types.types()[entries_before..]);
        for application in discovered {
            if visited.contains(&application) {
                continue;
            }
            let reentries = lineage.iter().filter(|def| **def == application.0).count();
            if reentries >= MAX_APPLIED_CLASS_FIELD_SUBSTITUTION_DEPTH {
                return Err(MaterializationLimitError {
                    application,
                    limit: MAX_APPLIED_CLASS_FIELD_SUBSTITUTION_DEPTH,
                });
            }
            visited.insert(application.clone());
            worklist.push((application, lineage.clone()));
        }
    }
    Ok(())
}

/// One live `tensor` field of a flattened class kernel parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassTensorFieldUse {
    /// Declared field symbol inside the owning `class`.
    pub field: Symbol,
    /// Declared semantic field type in the function's `MirValidationContext`.
    pub ty: MirType,
    /// Whether the field declaration carries `mut`/`varia`.
    pub declared_mutable: bool,
    /// Whether this kernel parameter permits element writes to this tensor field (`MutRef` param
    /// plus `mut`/`varia` field declaration).
    pub writable: bool,
    /// Whether the kernel body writes through an indexed projection on this tensor field.
    pub written_in_body: bool,
}

/// Live-field summary for one nominal `class` (`Type::Struct`) kernel parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassParamUse {
    /// Function parameter local ID.
    pub param_local: MirLocalId,
    /// Nominal struct definition ID after peeling aliases.
    pub struct_def: DefId,
    /// Parameter passing mode (`MutRef`, `Owned`, etc.).
    pub param_mode: MirParamMode,
    /// Fields read or written anywhere in the function body.
    pub used_fields: FxHashSet<Symbol>,
    /// Fields whose elements or cells appear on an assignment/call write target.
    pub written_fields: FxHashSet<Symbol>,
    /// Whether the whole parameter is used, so every declared field must remain live.
    pub whole_used: bool,
    /// Declaration-ordered live non-tensor fields (scalars, vectors, bounded arrays, nested records).
    pub uniform_fields: Vec<Symbol>,
    /// Declaration-ordered live tensor fields.
    pub tensor_fields: Vec<ClassTensorFieldUse>,
}

impl ClassParamUse {
    /// Find the live tensor-field entry for `field`, if present.
    #[must_use]
    pub fn tensor_field(&self, field: Symbol) -> Option<&ClassTensorFieldUse> {
        self.tensor_fields.iter().find(|entry| entry.field == field)
    }
}

/// Resolve the nominal `DefId` of `ty` after following any `Type::Alias` chain and peeling one
/// specialized application (`Type::Applied` over a nominal class).
#[must_use]
pub fn struct_def_of_type(ty: MirType, validation: &MirValidationContext<'_>) -> Option<DefId> {
    applied_class_of_type(ty, validation).map(|applied| applied.def_id)
}

/// A class type resolved to its nominal definition plus the application's own arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppliedClass<'a> {
    /// Nominal struct definition ID after peeling aliases (and an applied base).
    pub def_id: DefId,
    /// The application's finalized arguments in declaration order; `None` for a plain
    /// `Type::Struct` carrying no arguments.
    pub args: Option<&'a [AppliedArg]>,
}

/// Resolve `ty` to a nominal class and its applied arguments.
///
/// Alias chains are followed, and one generic application is peeled: a `Type::Applied` over a
/// nominal struct yields the definition together with its argument row, while a plain
/// `Type::Struct` yields the definition with `args: None`. Specialized kernel parameters carry
/// their concrete arguments in exactly this shape (`Type::Applied(Struct(def), [..])` survives
/// monomorphization), so this is the entry point for reading per-application field types.
#[must_use]
pub fn applied_class_of_type<'a>(
    ty: MirType,
    validation: &'a MirValidationContext<'_>,
) -> Option<AppliedClass<'a>> {
    let types = validation.types.as_table();
    let mut id = ty.semantic_id();
    while let Type::Alias(_, target) = types.get(id) {
        id = *target;
    }
    if let Type::Applied(base, args) = types.get(id) {
        let mut base_id = *base;
        while let Type::Alias(_, target) = types.get(base_id) {
            base_id = *target;
        }
        return match types.get(base_id) {
            Type::Struct(def_id) => Some(AppliedClass {
                def_id: *def_id,
                args: Some(args),
            }),
            _ => None,
        };
    }
    match types.get(id) {
        Type::Struct(def_id) => Some(AppliedClass {
            def_id: *def_id,
            args: None,
        }),
        _ => None,
    }
}

/// Bind an application's arguments to the class's declared generic parameters.
///
/// `None` means the application cannot be trusted for substitution: missing parameter metadata or
/// an argument count that disagrees with the declaration. An argument-free class binds nothing.
fn applied_class_bindings(
    applied: AppliedClass<'_>,
    validation: &MirValidationContext<'_>,
) -> Option<(MirGenericBindings, MirShapeBindings)> {
    let args = applied.args?;
    let params = validation.struct_type_params.get(&applied.def_id)?;
    if params.len() != args.len() {
        return None;
    }
    let mut type_bindings = MirGenericBindings::default();
    let mut shape_bindings = MirShapeBindings::default();
    for (param, arg) in params.iter().zip(args) {
        match arg {
            AppliedArg::Type(ty) => {
                type_bindings.insert(*param, MirType::semantic(*ty));
            }
            AppliedArg::Size(index) => {
                shape_bindings.insert(*param, *index);
            }
            AppliedArg::Policy(_) => {}
        }
    }
    Some((type_bindings, shape_bindings))
}

/// Substitute one declared field type under an application's own arguments.
///
/// Argument-free classes return the declared type unchanged. Applications substitute through the
/// read-only instantiation helper, so no arena node is added and the declaration-wide
/// `struct_fields` metadata stays exactly as declared: two applications of one class never
/// overwrite each other's field types. `index` must have been built from the same type table.
fn instantiated_field_type(
    applied: AppliedClass<'_>,
    declared: MirType,
    type_bindings: &MirGenericBindings,
    shape_bindings: &MirShapeBindings,
    validation: &MirValidationContext<'_>,
    index: &ExistingTypeIndex,
) -> Option<MirType> {
    if applied.args.is_none() {
        return Some(declared);
    }
    let types = validation.types.as_table();
    instantiate_existing_generic_type_with_index(
        types,
        declared,
        type_bindings,
        shape_bindings,
        radix_lexer::Span::default(),
        index,
    )
    .ok()
}

/// Field type of `field` on the class `applied`, instantiated under the application's own
/// arguments. The declaration-wide `struct_fields` metadata is read, never rewritten.
#[must_use]
pub fn applied_class_field_type(
    applied: AppliedClass<'_>,
    field: Symbol,
    validation: &MirValidationContext<'_>,
) -> Option<MirType> {
    let declared = validation
        .struct_fields
        .get(&applied.def_id)?
        .get(&field)
        .copied()?;
    let (type_bindings, shape_bindings) = match applied_class_bindings(applied, validation) {
        Some(bindings) => bindings,
        // An argument-free class needs no substitution; a failing application fails closed.
        None if applied.args.is_none() => {
            (MirGenericBindings::default(), MirShapeBindings::default())
        }
        None => return None,
    };
    if applied.args.is_none() {
        return Some(declared);
    }
    let index = ExistingTypeIndex::build(validation.types.as_table());
    instantiated_field_type(
        applied,
        declared,
        &type_bindings,
        &shape_bindings,
        validation,
        &index,
    )
}

/// Declaration-ordered `(field, instantiated type)` pairs for `applied`'s instance fields.
///
/// Field symbols and their order come from `struct_field_order`; each type comes from
/// `struct_fields` instantiated under the application's own arguments. `None` when the class has
/// no recorded order or schema metadata. The declaration-wide tables are never rewritten, so
/// every application of one class sees the same declaration metadata with its own types.
#[must_use]
pub fn applied_class_field_types(
    applied: AppliedClass<'_>,
    validation: &MirValidationContext<'_>,
) -> Option<Vec<(Symbol, MirType)>> {
    if applied.args.is_none() {
        let order = validation.struct_field_order.get(&applied.def_id)?;
        let fields = validation.struct_fields.get(&applied.def_id)?;
        return order
            .iter()
            .map(|&field| Some((field, *fields.get(&field)?)))
            .collect();
    }
    let index = ExistingTypeIndex::build(validation.types.as_table());
    applied_class_field_types_with_index(applied, validation, &index)
}

/// Like [`applied_class_field_types`], reusing a caller-held [`ExistingTypeIndex`] for the same
/// type table.
#[must_use]
pub fn applied_class_field_types_with_index(
    applied: AppliedClass<'_>,
    validation: &MirValidationContext<'_>,
    index: &ExistingTypeIndex,
) -> Option<Vec<(Symbol, MirType)>> {
    let order = validation.struct_field_order.get(&applied.def_id)?;
    let (type_bindings, shape_bindings) = match applied_class_bindings(applied, validation) {
        Some(bindings) => bindings,
        // An argument-free class needs no substitution; a failing application fails closed.
        None if applied.args.is_none() => {
            (MirGenericBindings::default(), MirShapeBindings::default())
        }
        None => return None,
    };
    order
        .iter()
        .map(|&field| {
            let declared = validation
                .struct_fields
                .get(&applied.def_id)?
                .get(&field)
                .copied()?;
            let ty = instantiated_field_type(
                applied,
                declared,
                &type_bindings,
                &shape_bindings,
                validation,
                index,
            )?;
            Some((field, ty))
        })
        .collect()
}

/// Resolve the semantic `MirType` of a tensor parameter or class tensor field.
///
/// The field type resolves through [`applied_class_field_type`], so a specialized application of
/// a size-generic class yields the field's instantiated tensor type rather than the declaration's
/// generic placeholder.
#[must_use]
pub fn resource_tensor_type(
    source_local: Option<MirLocalId>,
    source_field: Option<Symbol>,
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Option<MirType> {
    let local = source_local?;
    let param = function.params.iter().find(|param| param.local == local)?;
    match source_field {
        None => Some(param.ty),
        Some(field) => {
            let applied = applied_class_of_type(param.ty, validation)?;
            applied_class_field_type(applied, field, validation)
        }
    }
}

/// Collect live field usage per `Type::Struct` parameter across `function`.
///
/// Tracks copy aliases through MIR `Temp` bindings so both direct `p.field[[i]]` accesses
/// and materialized aliases (including `TensorExtent` and `TensorShift`/`TensorLimes` chains) keep
/// their backing field live and attribute writes accurately.
#[must_use]
pub fn collect_class_param_uses(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> FxHashMap<MirLocalId, ClassParamUse> {
    let mut raw: FxHashMap<MirLocalId, RawUse> = FxHashMap::default();
    for param in &function.params {
        if let Some(struct_def) = struct_def_of_type(param.ty, validation) {
            raw.insert(
                param.local,
                RawUse {
                    struct_def,
                    param_ty: param.ty,
                    param_mode: param.mode,
                    used: FxHashSet::default(),
                    written: FxHashSet::default(),
                    whole_used: false,
                    whole_escaped: false,
                    escaped_fields: FxHashSet::default(),
                },
            );
        }
    }
    if raw.is_empty() {
        return FxHashMap::default();
    }

    let aliases = collect_aliases(function, &raw);
    let mut collector = UsageCollector {
        aliases: &aliases,
        uses: &mut raw,
    };
    collector.visit_function(function);

    raw.into_iter()
        .filter_map(|(param_local, info)| {
            info.finish(param_local, validation)
                .map(|use_info| (param_local, use_info))
        })
        .collect()
}

struct RawUse {
    struct_def: DefId,
    /// The parameter's own type; a specialized application instantiates field types from it.
    param_ty: MirType,
    param_mode: MirParamMode,
    used: FxHashSet<Symbol>,
    written: FxHashSet<Symbol>,
    whole_used: bool,
    whole_escaped: bool,
    escaped_fields: FxHashSet<Symbol>,
}

impl RawUse {
    fn finish(
        self,
        param_local: MirLocalId,
        validation: &MirValidationContext<'_>,
    ) -> Option<ClassParamUse> {
        // A specialized application carries its own field types: instantiate them per
        // application so tensor/uniform classification and the recorded types are the ones
        // the kernel body actually sees, while field identity, order and access stay the
        // declaration's. A plain class keeps its declared types. An application whose
        // argument metadata cannot bind fails closed: the entry is dropped, the parameter
        // falls through to the ordinary buffer path, and the device layout gates refuse it.
        let applied = applied_class_of_type(self.param_ty, validation)
            .filter(|applied| applied.args.is_some());
        let rows: Vec<(Symbol, MirType)> = match applied {
            Some(applied) => applied_class_field_types(applied, validation)?,
            None => match (
                validation.struct_field_order.get(&self.struct_def),
                validation.struct_fields.get(&self.struct_def),
            ) {
                (Some(order), Some(fields)) => order
                    .iter()
                    .filter_map(|name| fields.get(name).map(|ty| (*name, *ty)))
                    .collect(),
                _ => Vec::new(),
            },
        };

        let mut uniform_fields = Vec::new();
        let mut tensor_fields = Vec::new();
        let mut used_fields = self.used;
        let mut written_fields = self.written;

        {
            let mutable_set = validation.mutable_struct_fields.get(&self.struct_def);
            for (name, field_ty) in rows {
                if !self.whole_used && !used_fields.contains(&name) {
                    continue;
                }
                if self.whole_used {
                    used_fields.insert(name);
                }
                if is_tensor_field_type(field_ty, validation) {
                    let declared_mutable = mutable_set.is_some_and(|set| set.contains(&name));
                    if declared_mutable
                        && (self.whole_escaped || self.escaped_fields.contains(&name))
                    {
                        written_fields.insert(name);
                    }
                    let writable = self.param_mode == MirParamMode::MutRef && declared_mutable;
                    let written_in_body = written_fields.contains(&name);
                    tensor_fields.push(ClassTensorFieldUse {
                        field: name,
                        ty: field_ty,
                        declared_mutable,
                        writable,
                        written_in_body,
                    });
                } else {
                    uniform_fields.push(name);
                }
            }
        }

        Some(ClassParamUse {
            param_local,
            struct_def: self.struct_def,
            param_mode: self.param_mode,
            used_fields,
            written_fields,
            whole_used: self.whole_used,
            uniform_fields,
            tensor_fields,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum AliasKey {
    Local(MirLocalId),
    Temp(MirTempId),
}

impl AliasKey {
    const fn of(base: &MirPlaceBase) -> Self {
        match base {
            MirPlaceBase::Local(local) => Self::Local(*local),
            MirPlaceBase::Temp(temp) => Self::Temp(*temp),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClassOrigin {
    Whole(MirLocalId),
    Field(MirLocalId, Symbol),
}

fn collect_aliases(
    function: &MirFunction,
    params: &FxHashMap<MirLocalId, RawUse>,
) -> FxHashMap<AliasKey, ClassOrigin> {
    let mut map: FxHashMap<AliasKey, ClassOrigin> = params
        .keys()
        .map(|&local| (AliasKey::Local(local), ClassOrigin::Whole(local)))
        .collect();
    let pass_limit = function
        .blocks
        .iter()
        .map(|block| block.statements.len())
        .sum::<usize>()
        .saturating_add(1);
    for _ in 0..pass_limit {
        let mut changed = false;
        for block in &function.blocks {
            for stmt in &block.statements {
                if let MirStatementKind::Assign { place, value } = &stmt.kind
                    && place.projections.is_empty()
                    && let MirPlaceBase::Temp(dst_temp) = place.base
                {
                    let resolved = match &value.kind {
                        MirValueKind::Operand(MirOperand::Place(src)) => {
                            match (
                                map.get(&AliasKey::of(&src.base)).copied(),
                                src.projections.as_slice(),
                            ) {
                                (Some(ClassOrigin::Whole(root)), []) => {
                                    Some(ClassOrigin::Whole(root))
                                }
                                (Some(ClassOrigin::Field(root, field)), []) => {
                                    Some(ClassOrigin::Field(root, field))
                                }
                                (Some(ClassOrigin::Whole(root)), [MirProjection::Field(field)]) => {
                                    Some(ClassOrigin::Field(root, *field))
                                }
                                _ => None,
                            }
                        }
                        MirValueKind::Operand(MirOperand::Temp(temp)) => {
                            map.get(&AliasKey::Temp(*temp)).copied()
                        }
                        _ => None,
                    };
                    let key = AliasKey::Temp(dst_temp);
                    if let Some(origin) = resolved
                        && map.get(&key).copied() != Some(origin)
                    {
                        map.insert(key, origin);
                        changed = true;
                    }
                } else if let MirStatementKind::RuntimeCall {
                    call,
                    destination: Some(dst),
                } = &stmt.kind
                    && dst.projections.is_empty()
                    && let MirPlaceBase::Temp(dst_temp) = dst.base
                    && matches!(
                        call.intrinsic,
                        MirIntrinsic::TensorEdgePolicy(_)
                            | MirIntrinsic::Collection(MirCollectionOp::TensorShift)
                    )
                    && let Some(arg) = call.args.first()
                {
                    let resolved = match arg {
                        MirOperand::Place(src) => {
                            match (
                                map.get(&AliasKey::of(&src.base)).copied(),
                                src.projections.as_slice(),
                            ) {
                                (Some(ClassOrigin::Field(root, field)), []) => {
                                    Some(ClassOrigin::Field(root, field))
                                }
                                (Some(ClassOrigin::Whole(root)), [MirProjection::Field(field)]) => {
                                    Some(ClassOrigin::Field(root, *field))
                                }
                                _ => None,
                            }
                        }
                        MirOperand::Temp(temp) => map.get(&AliasKey::Temp(*temp)).copied(),
                        _ => None,
                    };
                    let key = AliasKey::Temp(dst_temp);
                    if let Some(origin @ ClassOrigin::Field(..)) = resolved
                        && map.get(&key).copied() != Some(origin)
                    {
                        map.insert(key, origin);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    map
}

struct UsageCollector<'a> {
    aliases: &'a FxHashMap<AliasKey, ClassOrigin>,
    uses: &'a mut FxHashMap<MirLocalId, RawUse>,
}

impl UsageCollector<'_> {
    fn note_origin(&mut self, origin: ClassOrigin, projections: &[MirProjection], written: bool) {
        match origin {
            ClassOrigin::Field(root, field) => {
                if let Some(entry) = self.uses.get_mut(&root) {
                    entry.used.insert(field);
                    if written {
                        entry.written.insert(field);
                    }
                }
            }
            ClassOrigin::Whole(root) => {
                if let Some(MirProjection::Field(field)) = projections.first() {
                    if let Some(entry) = self.uses.get_mut(&root) {
                        entry.used.insert(*field);
                        if written {
                            entry.written.insert(*field);
                        }
                    }
                } else if let Some(entry) = self.uses.get_mut(&root) {
                    entry.whole_used = true;
                }
            }
        }
    }

    fn note_place(&mut self, place: &MirPlace, written: bool) {
        if let Some(origin) = self.aliases.get(&AliasKey::of(&place.base)).copied() {
            self.note_origin(origin, &place.projections, written);
        }
    }

    fn note_operand(&mut self, operand: &MirOperand, written: bool) {
        match operand {
            MirOperand::Place(place) => self.note_place(place, written),
            MirOperand::Temp(temp) => {
                if let Some(origin) = self.aliases.get(&AliasKey::Temp(*temp)).copied() {
                    self.note_origin(origin, &[], written);
                }
            }
            _ => {}
        }
    }

    fn note_escape(&mut self, operand: &MirOperand) {
        let (origin, projections) = match operand {
            MirOperand::Place(place) => (
                self.aliases.get(&AliasKey::of(&place.base)).copied(),
                place.projections.as_slice(),
            ),
            MirOperand::Temp(temp) => (self.aliases.get(&AliasKey::Temp(*temp)).copied(), &[][..]),
            _ => (None, &[][..]),
        };
        let Some(origin) = origin else {
            return;
        };
        match origin {
            ClassOrigin::Whole(root) => {
                if let Some(MirProjection::Field(field)) = projections.first() {
                    if let Some(entry) = self.uses.get_mut(&root) {
                        entry.used.insert(*field);
                        entry.escaped_fields.insert(*field);
                    }
                } else if let Some(entry) = self.uses.get_mut(&root) {
                    entry.whole_used = true;
                    entry.whole_escaped = true;
                }
            }
            ClassOrigin::Field(root, field) => {
                if let Some(entry) = self.uses.get_mut(&root) {
                    entry.used.insert(field);
                    entry.escaped_fields.insert(field);
                }
            }
        }
    }

    fn note_opaque_args(&mut self, args: &[MirOperand]) {
        for arg in args {
            self.note_escape(arg);
        }
    }

    fn is_alias_binding(&self, operand: &MirOperand) -> bool {
        match operand {
            MirOperand::Place(place) => match (
                self.aliases.get(&AliasKey::of(&place.base)).copied(),
                place.projections.as_slice(),
            ) {
                (Some(ClassOrigin::Whole(_)), [])
                | (Some(ClassOrigin::Field(..)), [])
                | (Some(ClassOrigin::Whole(_)), [MirProjection::Field(_)]) => true,
                _ => false,
            },
            MirOperand::Temp(temp) => self.aliases.contains_key(&AliasKey::Temp(*temp)),
            _ => false,
        }
    }

    fn note_alias_binding(&mut self, operand: &MirOperand) {
        match operand {
            MirOperand::Place(place) => {
                let origin = self.aliases.get(&AliasKey::of(&place.base)).copied();
                if matches!(origin, Some(ClassOrigin::Field(..)))
                    || matches!(
                        (origin, place.projections.as_slice()),
                        (Some(ClassOrigin::Whole(_)), [MirProjection::Field(_)])
                    )
                {
                    self.note_place(place, false);
                }
                for projection in &place.projections {
                    if let MirProjection::Index(index) | MirProjection::ProvenIndex(index) =
                        projection
                    {
                        self.visit_operand(index);
                    }
                }
            }
            MirOperand::Temp(temp)
                if matches!(
                    self.aliases.get(&AliasKey::Temp(*temp)),
                    Some(ClassOrigin::Field(..))
                ) =>
            {
                self.note_operand(operand, false);
            }
            MirOperand::Temp(_) | MirOperand::Value(_) | MirOperand::Constant(_) => {}
        }
    }
}

impl MirVisitor for UsageCollector<'_> {
    fn visit_stmt(&mut self, stmt: &MirStatement) {
        match &stmt.kind {
            MirStatementKind::Assign { place, value } => {
                let is_temp_alias_rhs = place.projections.is_empty()
                    && matches!(place.base, MirPlaceBase::Temp(_))
                    && matches!(&value.kind, MirValueKind::Operand(operand) if self.is_alias_binding(operand));
                if is_temp_alias_rhs {
                    if let MirValueKind::Operand(operand) = &value.kind {
                        self.note_alias_binding(operand);
                    }
                    return;
                }
                self.note_place(place, true);
                for projection in &place.projections {
                    if let MirProjection::Index(op) | MirProjection::ProvenIndex(op) = projection {
                        self.visit_operand(op);
                    }
                }
                self.visit_value(value);
            }
            MirStatementKind::Call {
                callee,
                destination,
                args,
            } => {
                self.visit_callee(callee);
                self.note_opaque_args(args);
                if let Some(dst) = destination {
                    self.note_place(dst, true);
                    for projection in &dst.projections {
                        if let MirProjection::Index(op) | MirProjection::ProvenIndex(op) =
                            projection
                        {
                            self.visit_operand(op);
                        }
                    }
                }
                for arg in args {
                    self.visit_operand(arg);
                }
            }
            MirStatementKind::RuntimeCall { call, destination } => {
                if matches!(
                    call.intrinsic,
                    MirIntrinsic::Collection(
                        MirCollectionOp::TensorSet | MirCollectionOp::TensorCopyInto
                    )
                ) && let Some(receiver) = call.args.first()
                {
                    self.note_operand(receiver, true);
                }
                let is_temp_alias_dst = destination.as_ref().is_some_and(|dst| {
                    dst.projections.is_empty()
                        && matches!(dst.base, MirPlaceBase::Temp(_))
                        && matches!(
                            call.intrinsic,
                            MirIntrinsic::TensorEdgePolicy(_)
                                | MirIntrinsic::Collection(MirCollectionOp::TensorShift)
                        )
                });
                if !is_temp_alias_dst && let Some(dst) = destination {
                    self.note_place(dst, true);
                    for projection in &dst.projections {
                        if let MirProjection::Index(op) | MirProjection::ProvenIndex(op) =
                            projection
                        {
                            self.visit_operand(op);
                        }
                    }
                }
                self.visit_runtime_call(call);
            }
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => {
                self.note_place(destination, true);
                for projection in &destination.projections {
                    if let MirProjection::Index(op) | MirProjection::ProvenIndex(op) = projection {
                        self.visit_operand(op);
                    }
                }
                self.visit_aggregate(aggregate);
            }
        }
    }

    fn visit_operand(&mut self, operand: &MirOperand) {
        let whole = match operand {
            MirOperand::Place(place) if place.projections.is_empty() => {
                self.aliases.get(&AliasKey::of(&place.base))
            }
            MirOperand::Temp(temp) => self.aliases.get(&AliasKey::Temp(*temp)),
            _ => None,
        };
        if matches!(whole, Some(ClassOrigin::Whole(_))) {
            self.note_escape(operand);
        }
        self.note_operand(operand, false);
        crate::visit::walk_operand(self, operand);
    }

    fn visit_place(&mut self, place: &MirPlace) {
        self.note_place(place, false);
        crate::visit::walk_place(self, place);
    }

    fn visit_terminator(&mut self, terminator: &crate::MirTerminator) {
        if let crate::MirTerminatorKind::TryCall { args, .. } = &terminator.kind {
            self.note_opaque_args(args);
        }
        crate::visit::walk_terminator(self, terminator);
    }
}

#[cfg(test)]
#[path = "class_param_test.rs"]
mod class_param_test;
